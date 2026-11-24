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

    // Training set: longest length is computed here
    SpamDataset trainSet(dir + "train.csv", tokenizer);
    size_t maxLength = trainSet.maxLength();

    // Validation and test reuse the training max_length
    SpamDataset valSet(dir + "validation.csv", tokenizer, maxLength);
    SpamDataset testSet(dir + "test.csv", tokenizer, maxLength);

    const size_t batchSize = 8;
    const size_t numWorkers = 0;

    torch::manual_seed(123);  // torch.manual_seed(123)

    // shuffle=True, drop_last=True
    auto trainLoader = torch::data::make_data_loader(
        std::move(trainSet).map(torch::data::transforms::Stack<>()),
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

TEST_CASE("GenerateTextViaSpamOrHam")
{
    std::string dir = std::string(DATASETS_DIR);
    PreparedData data(dir + "gpt2.tiktoken");
    auto params = gpt2::load_params(dir + "gpt2/gpt2_124M.torchscript");

    config cfg;
    cfg.qkv_bias = true;
    cfg.drop_rate = 0.0f;
    cfg.latent_dim = 768;

    gpt2mhl model(cfg);
    model->load_pretrained(params);
    model->eval();
    torch::NoGradGuard ng;

    // text_1
    std::string text1 = "Every effort moves you";
    auto out1 = generate_text_simple(model,
                                     data.textToTokenIds(text1),
                                     15,
                                     cfg.context_length);
    std::cout << data.tokenIdsToText(out1) << std::endl;

    // text_2
    std::string text2 =
        "Is the following text 'spam'? Answer with 'yes' or 'no':"
        " 'You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award.'";
    auto out2 = generate_text_simple(model,
                                     data.textToTokenIds(text2),
                                     23,
                                     cfg.context_length);
    std::cout << data.tokenIdsToText(out2) << std::endl;
}

TEST_CASE("RandomSplitTsv")
{
    std::vector<LabelledRow> data(100, {"ham", "x"});
    SplitResult s = random_split(data, 0.7, 0.1);
    CHECK(s.train.size() == 70);
    CHECK(s.validation.size() == 10);
    CHECK(s.test.size() == 20);
}