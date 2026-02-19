#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/bm25.h"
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

struct PartialIndicesResult {
    vector<string> partial_index_dirs;
    BM25Stats bm25_stats;
    double merge_time;
    double bm25_collection_time;
    double tokenize_time;
    double register_time;
    double add_tokens_time;
    double memory_estimation_time;
    double persist_time;
};

struct TierSplit {
    vector<set<int>> tier_doc_ids;
};

struct IndexBuildResult {
    double total_time;
    double counting_time;
    double tokenization_time;
    double bm25_time;
    double bm25_collection_time;
    double tokenize_time;
    double register_time;
    double add_tokens_time;
    double memory_estimation_time;
    double persist_time;
    double merge_time;
    int num_documents;
    vector<int> tier_doc_counts;
    string index_path;
};

int count_documents(string filename, bool verbose);

PartialIndicesResult build_partial_indices(
    const string &filename,
    const string &index_dir,
    int num_documents,
    size_t max_memory_bytes,
    bool verbose
);

TierSplit determine_tier_splits(
    const BM25Stats &bm25_stats,
    int num_documents,
    const vector<double> &percentiles,
    bool verbose
);

void merge_all_documents(
    const vector<string> &partial_index_dirs,
    const string &index_dir,
    bool verbose
);

void merge_tier_postings(
    const vector<string> &partial_index_dirs,
    const string &tier_dir,
    const set<int> &doc_ids_to_include,
    bool verbose
);

void merge_tiered_indices(
    const vector<string> &partial_index_dirs,
    const string &index_dir,
    const vector<set<int>> &tier_doc_ids,
    bool verbose
);

IndexBuildResult build_tiered_index(
    const string &filename,
    const string &index_dir,
    const vector<double> &percentiles = vector<double>(),
    size_t max_memory_mb = 500,
    bool verbose = false
);
