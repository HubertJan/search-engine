#pragma once

#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

struct BM25Stats {
    int total_documents = 0;
    unordered_map<string, int> term_doc_freq;
    map<int, int> doc_lengths;
    map<int, unordered_map<string, int>> doc_term_freqs;
    double avg_doc_length = 0.0;

    BM25Stats() = default;
    BM25Stats(const vector<vector<string>> &tokenized_docs);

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
