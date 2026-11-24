//
// Created by moinshaikh on 11/24/26.
//



#ifndef LARGELANGUAGEMODELCPP_RANDOMSPLIT_HPP
#define LARGELANGUAGEMODELCPP_RANDOMSPLIT_HPP

#include <algorithm>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "FineTuningApplied.hpp" // for LabelledRow

struct SplitResult
{
    std::vector<LabelledRow> train;
    std::vector<LabelledRow> validation;
    std::vector<LabelledRow> test;
};

// C++ equivalent of random_split(df, train_frac, validation_frac).
// Takes the data by value so the caller's vector is left untouched.
inline SplitResult random_split(std::vector<LabelledRow> data,
                                double train_frac,
                                double validation_frac,
                                unsigned seed = 123)
{
    // df.sample(frac=1, random_state=123): shuffle everything
    std::mt19937 rng(seed);
    std::shuffle(data.begin(), data.end(), rng);

    // int(len(df) * frac) truncates, same as static_cast<size_t>
    const size_t n = data.size();
    const size_t train_end = static_cast<size_t>(n * train_frac);
    const size_t validation_end = train_end + static_cast<size_t>(n * validation_frac);

    SplitResult out;
    out.train.assign(data.begin(), data.begin() + train_end);
    out.validation.assign(data.begin() + train_end, data.begin() + validation_end);
    out.test.assign(data.begin() + validation_end, data.end()); // remainder
    return out;
}

// Quote a CSV field the way pandas does: wrap in quotes if it contains
// a comma, quote, or newline, and double any embedded quotes.
inline std::string csv_escape(const std::string& s)
{
    if (s.find_first_of(",\"\n\r") == std::string::npos)
        return s;
    std::string out = "\"";
    for (char c : s)
    {
        if (c == '"')
            out += '"';
        out += c;
    }
    out += '"';
    return out;
}

// df.to_csv(path, index=None)
inline void write_csv(const std::vector<LabelledRow>& rows,
                      const std::string& path,
                      const std::string& label_header = "Label",
                      const std::string& text_header = "Text")
{
    std::ofstream file(path);
    file << label_header << ',' << text_header << '\n';
    for (const auto& [label, text] : rows)
        file << csv_escape(label) << ',' << csv_escape(text) << '\n';
}

#endif // LARGELANGUAGEMODELCPP_RANDOMSPLIT_HPP


