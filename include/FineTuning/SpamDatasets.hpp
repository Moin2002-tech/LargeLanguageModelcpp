//
// Created by moinshaikh on 11/24/26.
//
#ifndef LARGELANGUAGEMODELCPP_SPAMDATASET_HPP
#define LARGELANGUAGEMODELCPP_SPAMDATASET_HPP

#include <torch/torch.h>
#include <csv.hpp>
#include "tiktoken.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

class SpamDataset : public torch::data::Dataset<SpamDataset>
{
public:
    // Python: SpamDataset(csv_file, tokenizer, max_length=None, pad_token_id=50256)
    // Pass max_length explicitly for validation/test so they use the training length.
    SpamDataset(const std::string& csvFile,
                std::shared_ptr<tiktoken::Encoding> tokenizer,
                std::optional<size_t> maxLength = std::nullopt,
                int64_t padTokenId = 50256)
    {
        // Pre-tokenize every text
        std::vector<std::vector<int64_t>> encoded;
        csv::CSVReader reader(csvFile);
        for (csv::CSVRow& row : reader)
        {
            labels_.push_back(parseLabel(row["Label"].get<std::string>()));

            const auto ids = tokenizer->encode(row["Text"].get<std::string>());
            encoded.emplace_back(ids.begin(), ids.end());
        }

        // Longest encoded length, unless the caller fixed one
        if (maxLength)
        {
            maxLength_ = *maxLength;
            for (auto& seq : encoded)
                if (seq.size() > maxLength_)
                    seq.resize(maxLength_);      // truncate
        }
        else
        {
            maxLength_ = 0;
            for (const auto& seq : encoded)
                maxLength_ = std::max(maxLength_, seq.size());
        }

        // Pad every sequence to maxLength_, then store as tensors
        inputs_.reserve(encoded.size());
        for (auto& seq : encoded)
        {
            seq.resize(maxLength_, padTokenId);  // pad
            inputs_.push_back(torch::tensor(seq, torch::kLong));
        }
    }

    // Python: __getitem__
    torch::data::Example<> get(size_t index) override
    {
        return {inputs_[index], torch::tensor(labels_[index], torch::kLong)};
    }

    // Python: __len__
    torch::optional<size_t> size() const override
    {
        return labels_.size();
    }

    // Python: self.max_length
    size_t maxLength() const { return maxLength_; }

private:
    // Accepts 0/1 labels, or the "spam"/"ham" strings from the earlier balanced CSV
    static int64_t parseLabel(const std::string& s)
    {
        if (s == "spam") return 1;
        if (s == "ham")  return 0;
        return std::stoll(s);
    }

    std::vector<torch::Tensor> inputs_;
    std::vector<int64_t> labels_;
    size_t maxLength_ = 0;
};

#endif // LARGELANGUAGEMODELCPP_SPAMDATASET_HPP