#pragma once

#include <string>
#include <vector>

#include "../common/types.h"
#include "../inverted_index/inverted_index.h"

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

struct TextFeatureResults {
    vector<double> bm25_url, bm25_title, bm25_body;
    vector<int> num_matched_terms;
    vector<double> frac_matched_terms;
    vector<double> first_occurrence_title, first_occurrence_body;
    vector<int> exact_phrase_match;
    vector<int> bigram_coverage;
    vector<double> tfidf_cosine;
    vector<double> url_depth;
    vector<double> len_title, len_body;
};

TextFeatureResults compute_text_features(
    const vector<string> &tokenized_query,
    const vector<const Document *> &docs,
    const vector<vector<string>> &tokenized_urls,
    double bm25_k1 = 1.5,
    double bm25_b = 0.75
);

TextFeatureResults compute_text_features_by_idx(
    InvertedIndex &index,
    const vector<int> &doc_idxs,
    const string &raw_query,
    double bm25_k1 = 1.5,
    double bm25_b = 0.75
);
