#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

struct BM25Stats {
    int total_documents = 0;
    unordered_map<string, int> document_frequency;
    map<int, int> document_lengths;
    unordered_map<int, uint64_t> term_freq_offsets;
    string term_freqs_filename;
    std::ofstream term_freqs_ofs;
    double avg_document_length = 0.0;

    BM25Stats() = default;
    BM25Stats(const BM25Stats &other);
    BM25Stats &operator=(const BM25Stats &other);
    ~BM25Stats();

    void set_term_freqs_filename(const string &filename);
    void add_document_term_frequencies(
        int doc_id, const unordered_map<string, int> &term_freq_map, int doc_length
    );
    unordered_map<string, int> get_term_frequencies_for_doc(int doc_id) const;
    void compute_avg_doc_length();
};

inline double bm25_term_score(
    int tf, int df, int doc_len, int total_docs, double avg_doc_len, double k1, double b
) {
    double idf = log((total_docs - df + 0.5) / (df + 0.5) + 1.0);
    double norm = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * doc_len / avg_doc_len));
    return idf * norm;
}

double
compute_bm25_score(int doc_id, const BM25Stats &stats, double k1 = 1.5, double b = 0.75);
