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
    InvertedIndexBuilder(const string &index_dir);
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
    unordered_map<string, int> token_idxs;
    vector<unordered_map<int, vector<int>>> title_postings;
    vector<unordered_map<int, vector<int>>> body_postings;
    ofstream docs_out;
    vector<pair<uint64_t, uint64_t>> doc_offsets;

    int doc_count = 0;
    fs::path base_dir;

    // Lightweight counters for fast memory estimation
    size_t vocab_count = 0;          // number of unique tokens
    size_t postings_map_entries = 0; // total number of (token -> doc) entries
    size_t positions_count = 0;      // total number of stored positions (ints)
    size_t doc_offsets_count = 0;    // number of documents registered

  private:
    void
    write_posting_list(ofstream &postings, const unordered_map<int, vector<int>> &pl);

    void write_string(ofstream &out, const string &s);

    void write_stemmed_tokens(ofstream &out, const vector<StemmedToken> &v);
};
