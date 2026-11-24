//
// Created by moinshaikh on 11/1/26.
//
#include<doctest.hpp>
#include<csv.hpp>
#include <algorithm>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>


// Helper: resolve a column identifier (name or numeric index string e.g. "0")
// to a CSVField. Tries index-based access first when the string is a non-negative
// integer, then falls back to name-based access. Returns nullopt if not found.
inline std::optional<csv::CSVField> get_field_by_column(const csv::CSVRow& row,
                                                        const std::string& column,
                                                        csv::CSVError& err)
{
    err.clear();
    // Try index-based access when the column string is a pure non-negative integer
    try
    {
        size_t pos = 0;
        size_t idx = std::stoul(column, &pos);
        if (pos == column.size())
        {
            auto field = row.try_field(idx, err);
            if (!err)
                return field;
        }
    }
    catch (...)
    {
        // Not a valid number, fall through to name-based access
    }
    auto field = row.try_field(column, err);
    if (!err)
        return field;
    return std::nullopt;
}

// pandas: df["Label"].value_counts()
inline void printValueCounts(csv::CSVReader& reader,
                             const std::string& column,   // name, or index as string e.g. "0"
                             const std::string& series_name = "Label")
{
    // 1. count occurrences (pandas excludes NA/empty by default)
    std::unordered_map<std::string, long long> counts;
    for (const csv::CSVRow& row : reader)
    {
        csv::CSVError err;
        auto field = get_field_by_column(row, column, err);
        if (!field)
            continue;
        std::string value = field->get<std::string>();

        if (value.empty())
            continue;
        ++counts[value];
    }

    // 2. descending by count; ties are unordered in pandas, so break by value for determinism

    std::vector<std::pair<std::string, long long>> sorted(counts.begin(), counts.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b)
    {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });

    // 3. pandas-style alignment: index left-padded, counts right-padded
    size_t name_w = 0, count_w = 0;
    for (const auto& [k, v] : sorted)
    {
        name_w = std::max(name_w, k.size());
        count_w = std::max(count_w, std::to_string(v).size());
    }
    for (const auto& [k, v] : sorted)
    {
        std::cout << k << std::string(name_w - k.size(), ' ') << "  "
                  << std::string(count_w - std::to_string(v).size(), ' ') << v << "\n";
    }
    std::cout << "Name: " << series_name << ", dtype: int64\n";
}

TEST_CASE("TestingTSVFIle")
{
    csv::CSVFormat format;
    format.delimiter('\t').no_header();
    csv::CSVReader reader(std::string(DATASETS_DIR) + "spam/sms_spam_collection/SMSSpamCollection.tsv", format);

    printValueCounts(reader, "0", "Label");



}