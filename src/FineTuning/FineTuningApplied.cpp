//
// Created by moinshaikh on 11/10/26.
//
#include <doctest.hpp>
#include <FineTuning/FineTuningApplied.hpp>
#include <FineTuning/RandomSplit.hpp>
#include <FineTuning/SpamDatasets.hpp>
#include <Gpt2Untrained/Tests/MultiHeadLatent/include/gpt2mhl.hpp>
#include <Gpt2Untrained/dataPreparation.hpp>
#include <TrainedGpt/textGeneration/LoadUtil.hpp>
#include <TrainedGpt/generateText.hpp>

#include <string>

#include "TrainedGpt/textGeneration/ModelLoaderFactory.h"

// Greedy decoding, matching the Python generate_text_simple
template <class Model>
torch::Tensor generate_text_simple(Model& model,
                                   torch::Tensor idx,        // [1, seq_len]
                                   int64_t maxNewTokens,
                                   int64_t contextSize)
{
    for (int64_t i = 0; i < maxNewTokens; ++i)
    {
        // Keep only the last context_size tokens
        torch::Tensor idxCond = idx.size(1) <= contextSize
            ? idx
            : idx.narrow(1, idx.size(1) - contextSize, contextSize);
        torch::Tensor logits = model->forward(idxCond);       // [1, T, vocab]

        // Logits for the last position only
        logits = logits.index({torch::indexing::Slice(), -1, torch::indexing::Slice()});

        torch::Tensor nextId = torch::argmax(logits, /*dim=*/-1, /*keepdim=*/true); // [1, 1]
        idx = torch::cat({idx, nextId}, /*dim=*/1);
    }
    return idx;
}

TEST_CASE("FineTuningApplied")
{
    std::string spamDataset = std::string(DATASETS_DIR) + "spam/sms_spam_collection/SMSSpamCollection.tsv";
    csv::CSVFormat format;
    format.delimiter('\t').no_header();
    csv::CSVReader reader(spamDataset, format);

    std::vector<LabelledRow> balanced_df = create_balanced_dataset(reader);

    // balanced classes: ham == spam == num_spam
    size_t num_spam = 0;
    for (const auto& [label, text] : balanced_df)
        if (label == "spam")
            ++num_spam;
    CHECK(num_spam * 2 == balanced_df.size());

    // print balanced_df["Label"].value_counts()
    csv::CSVReader readerForCounts(spamDataset, format);
    //printValueCounts(readerForCounts, "0", "Label");

    // train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    SplitResult split = random_split(balanced_df, 0.7, 0.1);

    std::string dir = std::string(DATASETS_DIR);
    write_csv(split.train, dir + "train.csv");
    write_csv(split.validation, dir + "validation.csv");
    write_csv(split.test, dir + "test.csv");

    // Tokenizer shared with the rest of the pipeline
    PreparedData data(dir + "gpt2.tiktoken");
    auto tokenizer = data.getTokenizer();   // see note below if this is private

    config cfg;  // context_length = 1024 by default

    // Training set: longest length is computed here, then capped at model context length.
    // Sequences longer than context_length cannot be processed by GPT-2 (positional embeddings
    // only cover context_length positions). SpamDataset truncates when maxLength is provided.
    SpamDataset trainSet(dir + "train.csv", tokenizer);
    size_t maxLength = std::min(trainSet.maxLength(), static_cast<size_t>(cfg.context_length));

    // Rebuild all datasets with the capped max_length so long sequences are truncated.
    SpamDataset trainSetCapped(dir + "train.csv", tokenizer, maxLength);
    SpamDataset valSet(dir + "validation.csv", tokenizer, maxLength);
    SpamDataset testSet(dir + "test.csv", tokenizer, maxLength);

    const size_t batchSize = 8;
    const size_t numWorkers = 0;

    torch::manual_seed(123);  // torch.manual_seed(123)

    // shuffle=True, drop_last=True
    auto trainLoader = torch::data::make_data_loader(
        std::move(trainSetCapped).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(true));

    // shuffle=False, drop_last=False
    auto valLoader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        std::move(valSet).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(false));

    auto testLoader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        std::move(testSet).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(false));

    // Check one training batch has the expected shape
    for (auto& batch : *trainLoader)
    {
        auto inputs = batch.data;    // [batch, max_length], kLong
        auto labels = batch.target;  // [batch], kLong
        CHECK(inputs.size(0) == batchSize);
        CHECK(inputs.size(1) == static_cast<int64_t>(maxLength));
        CHECK(labels.size(0) == batchSize);
        break;
    }
}

void checkIds(const torch::Tensor& ids, int vocab, int ctx, const char* where)
{
    auto mx = ids.max().item<int64_t>();
    auto mn = ids.min().item<int64_t>();
    std::cout << where << " shape=" << ids.sizes()
              << " min=" << mn << " max=" << mx
              << " (vocab=" << vocab << ", ctx=" << ctx << ")\n";
    TORCH_CHECK(mn >= 0 && mx < vocab, "token id out of vocab range");
    TORCH_CHECK(ids.size(-1) <= ctx, "sequence longer than context_length");
}

template <typename Model, typename LoaderPtr>
double calc_accuracy_loader(
    LoaderPtr& data_loader,
    Model& model,
    torch::Device device,
    std::optional<std::size_t> num_batches = std::nullopt) {
    model->eval();

    if (!data_loader) {
        return 0.0;
    }

    int64_t correct_predictions = 0;
    int64_t num_examples = 0;

    torch::NoGradGuard no_grad;
    config cfg;
    std::size_t batch_idx = 0;
    for (auto& batch : *data_loader) {
        if (num_batches.has_value() && batch_idx >= *num_batches) {
            break;
        }
        ++batch_idx;

        auto input_batch = batch.data.to(device);
        auto target_batch = batch.target.to(device).view({-1});
        checkIds(input_batch, cfg.vocab_size, cfg.context_length, "val batch");
        auto outputs = model(input_batch);
        if (outputs.dim() < 2 || outputs.size(1) == 0) {
            continue;
        }

        auto logits = outputs.index({
            torch::indexing::Slice(),
            -1,
            torch::indexing::Slice()
        });

        auto predicted_labels = torch::argmax(logits, /*dim=*/-1);

        num_examples += predicted_labels.size(0);
        correct_predictions += (predicted_labels == target_batch)
            .sum().template item<int64_t>();
    }

    return num_examples > 0
        ? static_cast<double>(correct_predictions) / static_cast<double>(num_examples)
        : 0.0;
}

TEST_CASE("GenerateTextViaSpamOrHam")
{
    std::string spamDataset = std::string(DATASETS_DIR) + "spam/sms_spam_collection/SMSSpamCollection.tsv";
    csv::CSVFormat format;
    format.delimiter('\t').no_header();
    csv::CSVReader reader(spamDataset, format);
    config cfg;
    std::vector<LabelledRow> balanced_df = create_balanced_dataset(reader);

    // balanced classes: ham == spam == num_spam
    size_t num_spam = 0;
    for (const auto& [label, text] : balanced_df)
        if (label == "spam")
            ++num_spam;
    CHECK(num_spam * 2 == balanced_df.size());

    // print balanced_df["Label"].value_counts()
    csv::CSVReader readerForCounts(spamDataset, format);
    //printValueCounts(readerForCounts, "0", "Label");

    // train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    SplitResult split = random_split(balanced_df, 0.7, 0.1);

    std::string dir = std::string(DATASETS_DIR);
    write_csv(split.train, dir + "train.csv");
    write_csv(split.validation, dir + "validation.csv");
    write_csv(split.test, dir + "test.csv");

    // Tokenizer shared with the rest of the pipeline
    PreparedData data(dir + "gpt2.tiktoken");
    auto tokenizer = data.getTokenizer();   // see note below if this is private

    // Training set: longest length is computed here, then capped at model context length.
    // Sequences longer than context_length cannot be processed by GPT-2 (positional embeddings
    // only cover context_length positions). SpamDataset truncates when maxLength is provided.
    SpamDataset trainSet(dir + "train.csv", tokenizer);
    size_t maxLength = std::min(trainSet.maxLength(), static_cast<size_t>(cfg.context_length));

    // Rebuild all datasets with the capped max_length so long sequences are truncated.
    SpamDataset trainSetCapped(dir + "train.csv", tokenizer, maxLength);
    SpamDataset valSet(dir + "validation.csv", tokenizer, maxLength);
    SpamDataset testSet(dir + "test.csv", tokenizer, maxLength);

    const size_t batchSize = 8;
    const size_t numWorkers = 0;
    size_t longest = 0;
    std::string longestText;
    for (const auto& [label, text] : split.train)
    {
        auto ids = data.encodeBatch({text});
        auto n = static_cast<size_t>(ids.size(1));
        if (n > longest) { longest = n; longestText = text; }
    }
    std::cout << "true train max tokens=" << longest << "\n";
    std::cout << "rows in split.train=" << split.train.size() << "\n";
    std::cout << "longest row (first 200 chars): " << longestText.substr(0, 200) << "\n";
    torch::manual_seed(123);  // torch.manual_seed(123)

    // shuffle=True, drop_last=True
    auto trainLoader = torch::data::make_data_loader(
        std::move(trainSetCapped).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(true));

    // shuffle=False, drop_last=False
    auto valLoader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        std::move(valSet).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(false));

    auto testLoader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
        std::move(testSet).map(torch::data::transforms::Stack<>()),
        torch::data::DataLoaderOptions()
            .batch_size(batchSize)
            .workers(numWorkers)
            .drop_last(false));


    auto params = gpt2::load_params(dir + "gpt2/gpt2_124M.torchscript");


    cfg.qkv_bias = true;
    cfg.drop_rate = 0.0f;
    cfg.latent_dim = 768;

    // Device selection: use CUDA if available, otherwise CPU — works on both.
    torch::Device device = torch::cuda::is_available()
        ? torch::Device(torch::kCUDA, 0)
        : torch::kCPU;
    std::cout << "Device Name: " << device << "\n";
    gpt2mhl model(cfg);
    model->load_pretrained(params);  // load weights on CPU first
    model->eval();
    model->to(device);               // then move to target device
    torch::NoGradGuard ng;

    // text_1
    std::string text1 = "Every effort moves you";
    auto ids1 = data.textToTokenIds(text1).to(device);
    auto out1 = generate_text_simple(model,
                                     ids1,
                                     15,
                                     cfg.context_length);
    std::cout << data.tokenIdsToText(out1.cpu()) << std::endl;

    // text_2
    std::string text2 =
        "Is the following text 'spam'? Answer with 'yes' or 'no':"
        " 'You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award.'";
    auto ids2 = data.textToTokenIds(text2).to(device);
    auto out2 = generate_text_simple(model,
                                     ids2,
                                     23,
                                     cfg.context_length);
    std::cout << data.tokenIdsToText(out2.cpu())<< std::endl;

    std::cout<<"=============================================================================================="<<"\n";
    std::cout<<"lets print the architecture mhl model"<< "\n";
   // std::cout<<model<< "\n";
    std::cout<<"=============================================================================================="<<"\n";
    //To get the model ready for classification fine-tuning, we first freeze the model, meaning
    //that we make all layers nontrainable:
    for (auto &params : model->parameters()) {
        params.requires_grad_(false);
    }

    torch::manual_seed(123);
    int numClasses {2};

    auto linear = torch::nn::Linear(torch::nn::LinearOptions(cfg.emb_dim,numClasses));
    linear->to(device);
    model->setOutHead(linear);
    model->to(device);

    for (auto &params : model->gettrf_block()->parameters()) {
        params.requires_grad_(true);
    }

    for (auto &params : model->getFinalNorm()->parameters()) {
        params.requires_grad_(true);
    }


   std::vector<std::string> text3 {"do you have time"};
    auto input = data.encodeBatch(text3).to(device);

    std::cout<<input<<"\n";
    std::cout<<input.sizes()<<"\n";

        torch::NoGradGuard noGrad;
        auto output = model(input);
        std::cout<<output<<"\n";
        std::cout<<output.sizes()<<"\n";



    auto last_token_logits = output.index({torch::indexing::Slice(),-1,torch::indexing::Slice()});
    auto probabilities = torch::softmax(last_token_logits,-1);
    auto label = torch::argmax(probabilities);
    std::cout<<label<<"\n";
    std::cout << "train maxLength=" << maxLength << "\n";

    torch::manual_seed(123);
    auto train_accuracy = calc_accuracy_loader(trainLoader, model, device, 10);
    auto val_accuracy = calc_accuracy_loader(valLoader, model, device, 10);
    auto test_accuracy = calc_accuracy_loader(testLoader, model, device, 10);

    std::cout<<"Accuracy trainloader: "<<train_accuracy<<"\n";
    std::cout<<"Accuracy val_loader: "<<val_accuracy<<"\n";
    std::cout<<"Accuracy: testloader: "<<test_accuracy<<"\n";
}

TEST_CASE("RandomSplitTsv")
{
    std::vector<LabelledRow> data(100, {"ham", "x"});
    SplitResult s = random_split(data, 0.7, 0.1);
    CHECK(s.train.size() == 70);
    CHECK(s.validation.size() == 10);
    CHECK(s.test.size() == 20);
}