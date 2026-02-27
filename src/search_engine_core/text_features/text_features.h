#pragma once

#include <string>
#include <vector>

using namespace std;

vector<double> get_bm25_scores(
    const vector<string> &tokenized_query,
    const vector<vector<string>> &tokenized_texts,
    double k1 = 1.5,
    double b = 0.75
);

vector<int> get_num_matched_terms(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
);

vector<double> get_frac_matched_terms(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
);

vector<double> get_first_occurrence(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
);

vector<int> get_exact_phrase_match(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
);

vector<int> get_bigram_coverage(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
);
