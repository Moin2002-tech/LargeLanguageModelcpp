//
// Created by moinshaikh on 11/2/26.
//

#ifndef LARGELANGUAGEMODELCPP_FINETUNINGAPPLIED_HPP
#define LARGELANGUAGEMODELCPP_FINETUNINGAPPLIED_HPP

#include<doctest.hpp>
#include<csv.hpp>
#include<algorithm>
#include<vector>
#include<unordered_map>
#include<random>
#include<numeric>
#include<string>
#include<utility>


#include"tsv.hpp"

// pandas equivalent of create_balanced_dataset(df):
//  - keeps every "spam" row
//  - randomly samples num_spam "ham" rows (df.sample(num_spam, random_state=123))
//  - concatenates [ham_subset, spam] like pd.concat
typedef std::pair<std::string, std::string> LabelledRow; // {label, text}

inline static std::vector<LabelledRow> create_balanced_dataset(csv::CSVReader& reader,
                                                        const std::string& label_col = "0",
                                                        const std::string& text_col = "1",
                                                        unsigned seed = 123)
{
    std::vector<LabelledRow> spam;
    std::vector<LabelledRow> ham;

    for (const csv::CSVRow& row : reader)
    {
        csv::CSVError err;
        auto label_field = get_field_by_column(row, label_col, err);
        if (!label_field)
            continue;
        auto text_field = get_field_by_column(row, text_col, err);
        if (!text_field)
            continue;
        const std::string label = std::string(label_field->get<csv::string_view>());
        const std::string text = std::string(text_field->get<csv::string_view>());

        if (label == "spam")
            spam.emplace_back(label, text);
        else if (label == "ham")
            ham.emplace_back(label, text);
    }

    // num_spam = df[df["Label"] == "spam"].shape[0]
    const size_t num_spam = spam.size();

    // ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    // A partial Fisher-Yates shuffle of the first num_spam indices reproduces
    // pandas' seeded sampling (a deterministic subset of the same size).
    if (num_spam < ham.size())
    {
        std::vector<size_t> indices(ham.size());
        std::iota(indices.begin(), indices.end(), 0);

        std::mt19937 rng(seed);
        for (size_t i = 0; i < num_spam; ++i)
        {
            std::uniform_int_distribution<size_t> dist(i, indices.size() - 1);
            std::swap(indices[i], indices[dist(rng)]);
        }

        std::vector<LabelledRow> ham_subset;
        ham_subset.reserve(num_spam);
        for (size_t i = 0; i < num_spam; ++i)
            ham_subset.push_back(std::move(ham[indices[i]]));
        ham = std::move(ham_subset);
    }

    // balanced_df = pd.concat([ham_subset, spam])
    std::vector<LabelledRow> balanced;
    balanced.reserve(ham.size() + spam.size());
    balanced.insert(balanced.end(), ham.begin(), ham.end());
    balanced.insert(balanced.end(), spam.begin(), spam.end());
    return balanced;
}


#endif //LARGELANGUAGEMODELCPP_FINETUNINGAPPLIED_HPP
