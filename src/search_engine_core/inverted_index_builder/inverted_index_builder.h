#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/types.h"

namespace fs = std::filesystem;

class InvertedIndexBuilder {
public:
    explicit InvertedIndexBuilder(const std::string &index_dir);
    InvertedIndexBuilder(InvertedIndexBuilder &&other) noexcept;
    ~InvertedIndexBuilder();

    int register_document(
        const std::string &id,
        const std::string &url,
        const std::string &title,
        const std::string &body,
        const std::vector<StemmedToken> &title_tokens,
        const std::vector<StemmedToken> &body_tokens
    );

    void add_token(
        const StemmedToken &token,
        int doc_idx,
        int token_position,
        DocumentField field
    );

    void persist_to_disk();

    size_t estimate_memory_usage() const;

    void reset_builder();

    int get_doc_count() const;

private:
    // token -> index
    std::unordered_map<std::string, int> token_idxs;

    // token_idx -> (doc_id -> positions)
    std::vector<std::unordered_map<int, std::vector<int>>> title_postings;
    std::vector<std::unordered_map<int, std::vector<int>>> body_postings;

    // document storage
    std::ofstream docs_out;
    std::ofstream doc_tokens_out;

    std::vector<std::pair<uint64_t, uint64_t>> doc_offsets;
    std::vector<std::pair<uint64_t, uint64_t>> doc_token_offsets;

    int doc_count = 0;
    fs::path base_dir;

private:
    void write_posting_list(
        std::ofstream &postings,
        const std::unordered_map<int, std::vector<int>> &pl
    );

    void write_string(std::ofstream &out, const std::string &s);

    void write_stemmed_tokens(
        std::ofstream &out,
        const std::vector<StemmedToken> &v
    );
};
