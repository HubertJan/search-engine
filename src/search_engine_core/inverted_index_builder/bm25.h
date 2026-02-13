#pragma once
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>

struct BM25Stats {
    int total_documents = 0;
    std::unordered_map<std::string, int> term_doc_freq;
    std::map<int, int> doc_lengths;
    std::map<int, std::unordered_map<std::string, int>> doc_term_freqs;
    double avg_doc_length = 0.0;

    void compute_avg_doc_length();
};

double compute_bm25_score(
    int doc_id,
    const BM25Stats &stats,
    double k1 = 1.2,
    double b = 0.75
);
