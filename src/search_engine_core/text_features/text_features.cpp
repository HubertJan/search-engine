#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "../common/bm25.h"
#include "text_features.h"

using namespace std;

vector<double> get_bm25_scores(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    BM25Stats stats(tokenized_texts);

    vector<double> scores(tokenized_texts.size());
    for (int i = 0; i < tokenized_texts.size(); ++i) {
        scores[i] = compute_bm25_score(i, stats, &tokenized_query);
    }

    return scores;
}

vector<int> get_num_matched_terms(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    unordered_set<string> qset(tokenized_query.begin(), tokenized_query.end());
    vector<int> result;

    for (size_t i = 0; i < tokenized_texts.size(); ++i) {
        unordered_set<string> matched;

        for (const auto &t : tokenized_texts[i])
            if (qset.count(t))
                matched.insert(t);

        result.push_back((int)matched.size());
    }

    return result;
}

vector<double> get_frac_matched_terms(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    vector<double> result;
    int qsize = tokenized_query.size();

    if (qsize == 0)
        return vector<double>(tokenized_texts.size(), 0.0);

    auto counts = get_num_matched_terms(tokenized_query, tokenized_texts);

    for (int c : counts)
        result.push_back((double)c / qsize);

    return result;
}

vector<double> get_first_occurrence(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    unordered_set<string> qset(tokenized_query.begin(), tokenized_query.end());
    vector<double> result;

    for (const auto &tokenized_text : tokenized_texts) {
        if (tokenized_text.empty()) {
            result.push_back(-1);
            continue;
        }

        int idx = -1;
        for (size_t i = 0; i < tokenized_text.size(); ++i) {
            if (qset.count(tokenized_text[i])) {
                idx = (int)i;
                break;
            }
        }

        if (idx == -1)
            result.push_back(-1);
        else
            result.push_back((double)idx / tokenized_text.size());
    }

    return result;
}

vector<int> get_exact_phrase_match(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    vector<int> result;
    int qlen = tokenized_query.size();

    for (const auto &tokenized_text : tokenized_texts) {
        if (qlen == 0 || qlen > (int)tokenized_text.size()) {
            result.push_back(0);
            continue;
        }

        int found = 0;
        for (size_t i = 0; i + qlen <= tokenized_text.size(); ++i) {
            if (equal(
                    tokenized_query.begin(),
                    tokenized_query.end(),
                    tokenized_text.begin() + i
                )) {
                found = 1;
                break;
            }
        }
        result.push_back(found);
    }

    return result;
}

vector<int> get_bigram_coverage(
    const vector<string> &tokenized_query, const vector<vector<string>> &tokenized_texts
) {
    vector<int> result;

    if (tokenized_query.size() < 2)
        return vector<int>(tokenized_texts.size(), 0);

    unordered_set<string> query_bigrams;
    for (size_t i = 0; i + 1 < tokenized_query.size(); ++i)
        query_bigrams.insert(tokenized_query[i] + "\t" + tokenized_query[i + 1]);

    for (const auto &tokenized_text : tokenized_texts) {
        if (tokenized_text.size() < 2) {
            result.push_back(0);
            continue;
        }

        unordered_set<string> doc_bigrams;
        for (size_t i = 0; i + 1 < tokenized_text.size(); ++i)
            doc_bigrams.insert(tokenized_text[i] + "\t" + tokenized_text[i + 1]);

        int count = 0;
        for (const auto &bg : query_bigrams)
            if (doc_bigrams.count(bg))
                count++;

        result.push_back(count);
    }

    return result;
}
