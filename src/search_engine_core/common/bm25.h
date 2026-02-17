#pragma once

#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <fstream>
#include <cstdint>
#include <unordered_set>
#include <vector>

using namespace std;

struct BM25Stats {
    int total_documents = 0;
    unordered_map<string, int> document_frequency;
    map<int, int> document_lengths;
    // On-disk storage: offsets within `term_freqs_filename` for each document's
    // serialized term frequency map. Term frequency maps are written to a
    // single binary file (`term_freqs_filename`) so we don't keep them in memory.
    unordered_map<int, uint64_t> term_freq_offsets;
    string term_freqs_filename;
    // Output stream used to serialize per-document term frequency maps.
    std::ofstream term_freqs_ofs;
    double avg_document_length = 0.0;

    BM25Stats() = default;
    BM25Stats(const vector<vector<string>> &tokenized_docs);
    BM25Stats(const BM25Stats &other);
    BM25Stats &operator=(const BM25Stats &other);
    ~BM25Stats();

    void set_term_freqs_filename(const string &filename);
    // Add a single document's term-frequency map and metadata. This will
    // serialize the map to the configured `term_freqs_filename` (if set)
    // and update `document_frequency`, `document_lengths` and
    // `term_freq_offsets` accordingly.
    void add_document_term_frequencies(
        int doc_id,
        const unordered_map<string, int> &term_freq_map,
        int doc_length
    );
    unordered_map<string, int> get_term_frequencies_for_doc(int doc_id) const;

    void build(const vector<vector<string>> &tokenized_docs);
    void compute_avg_doc_length();
};

double compute_bm25_score(
    int doc_id,
    const BM25Stats &stats,
    const vector<string> *query = nullptr,
    double k1 = 1.5,
    double b = 0.75
);
