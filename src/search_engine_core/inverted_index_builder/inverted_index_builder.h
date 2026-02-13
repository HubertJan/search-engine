#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/types.h"

using namespace std;
namespace fs = std::filesystem;

class InvertedIndexBuilder {
  public:
    explicit InvertedIndexBuilder(const string &index_dir);
    InvertedIndexBuilder(InvertedIndexBuilder &&other) noexcept;
    ~InvertedIndexBuilder();

    int register_document(
        const string &id,
        const string &url,
        const string &title,
        const string &body,
        const vector<StemmedToken> &title_tokens,
        const vector<StemmedToken> &body_tokens
    );

    void add_token(
        const StemmedToken &token, int doc_idx, int token_position, DocumentField field
    );

    void persist_to_disk();

    size_t estimate_memory_usage() const;

    void reset_builder();

    int get_doc_count() const;

  private:
    // token -> index
    unordered_map<string, int> token_idxs;

    // token_idx -> (doc_id -> positions)
    vector<unordered_map<int, vector<int>>> title_postings;
    vector<unordered_map<int, vector<int>>> body_postings;

    // document storage
    ofstream docs_out;
    ofstream doc_tokens_out;

    vector<pair<uint64_t, uint64_t>> doc_offsets;
    vector<pair<uint64_t, uint64_t>> doc_token_offsets;

    int doc_count = 0;
    fs::path base_dir;

  private:
    void
    write_posting_list(ofstream &postings, const unordered_map<int, vector<int>> &pl);

    void write_string(ofstream &out, const string &s);

    void write_stemmed_tokens(ofstream &out, const vector<StemmedToken> &v);
};
