#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

#include "../common/bm25.h"
#include "../tokenizer/tokenizer.h"
#include "text_features.h"

using namespace std;

vector<double> get_bm25_scores(
    const vector<string> &query,
    const vector<vector<string>> &documents,
    double k1,
    double b
) {
    int num_docs = documents.size();
    vector<double> scores(num_docs, 0.0);

    if (query.empty() || num_docs == 0)
        return scores;

    unordered_set<string> query_set(query.begin(), query.end());

    vector<int> doc_lens(num_docs);
    long long total_length = 0;
    unordered_map<string, int> df;

    for (int i = 0; i < num_docs; ++i) {
        const auto &doc = documents[i];
        doc_lens[i] = doc.size();
        total_length += doc_lens[i];

        unordered_set<string> seen;
        for (const auto &term : doc) {
            if (query_set.count(term) && !seen.count(term)) {
                df[term]++;
                seen.insert(term);
            }
        }
    }

    double avg_dl = total_length > 0 ? static_cast<double>(total_length) / num_docs : 0.0;

    for (int i = 0; i < num_docs; ++i) {
        const auto &doc = documents[i];

        unordered_map<string, int> tf;
        for (const auto &term : doc) {
            if (query_set.count(term))
                tf[term]++;
        }

        double score = 0.0;
        for (const auto &entry : tf) {
            auto df_it = df.find(entry.first);
            if (df_it == df.end())
                continue;
            score += bm25_term_score(
                entry.second, df_it->second, doc_lens[i], num_docs, avg_dl, k1, b
            );
        }
        scores[i] = score;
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

// Single-pass BM25 helper over stemmed-token vectors.
// Templated on DocType so it works with both Document and FeatureDocument.
template<typename DocType>
static void bm25_stemmed_tokens(
    const unordered_set<string> &qset,
    const vector<const DocType *> &docs,
    bool use_body,
    int n,
    double k1,
    double b,
    vector<double> &out_scores,
    vector<double> *out_first_occ
) {
    vector<unordered_map<string, int>> tfs(n);
    vector<int> lens(n);
    long long total_len = 0;
    unordered_map<string, int> df;

    for (int i = 0; i < n; ++i) {
        const auto &toks = use_body ? docs[i]->body_tokens : docs[i]->title_tokens;
        lens[i] = static_cast<int>(toks.size());
        total_len += lens[i];

        unordered_set<string> seen;
        bool found_first = false;
        for (size_t j = 0; j < toks.size(); ++j) {
            const string &s = toks[j].stemmed;
            if (qset.count(s)) {
                tfs[i][s]++;
                if (seen.insert(s).second)
                    df[s]++;
                if (out_first_occ && !found_first) {
                    (*out_first_occ)[i] = static_cast<double>(j) / toks.size();
                    found_first = true;
                }
            }
        }
    }

    double avg_dl = total_len > 0 ? static_cast<double>(total_len) / n : 0.0;
    for (int i = 0; i < n; ++i) {
        double score = 0.0;
        for (const auto &e : tfs[i]) {
            auto it = df.find(e.first);
            if (it != df.end())
                score += bm25_term_score(e.second, it->second, lens[i], n, avg_dl, k1, b);
        }
        out_scores[i] = score;
    }
}

// Single-pass BM25 helper over plain string vectors (for URL tokens).
static void bm25_string_tokens(
    const unordered_set<string> &qset,
    const vector<vector<string>> &token_lists,
    int n,
    double k1,
    double b,
    vector<double> &out_scores
) {
    vector<unordered_map<string, int>> tfs(n);
    vector<int> lens(n);
    long long total_len = 0;
    unordered_map<string, int> df;

    for (int i = 0; i < n; ++i) {
        const auto &toks = token_lists[i];
        lens[i] = static_cast<int>(toks.size());
        total_len += lens[i];

        unordered_set<string> seen;
        for (const auto &s : toks) {
            if (qset.count(s)) {
                tfs[i][s]++;
                if (seen.insert(s).second)
                    df[s]++;
            }
        }
    }

    double avg_dl = total_len > 0 ? static_cast<double>(total_len) / n : 0.0;
    for (int i = 0; i < n; ++i) {
        double score = 0.0;
        for (const auto &e : tfs[i]) {
            auto it = df.find(e.first);
            if (it != df.end())
                score += bm25_term_score(e.second, it->second, lens[i], n, avg_dl, k1, b);
        }
        out_scores[i] = score;
    }
}

template<typename DocType>
static TextFeatureResults compute_text_features_core(
    const vector<string> &query,
    const vector<const DocType *> &docs,
    const vector<vector<string>> &tokenized_urls,
    double bm25_k1,
    double bm25_b
) {
    int n = static_cast<int>(docs.size());
    TextFeatureResults r;
    r.bm25_url.assign(n, 0.0);
    r.bm25_title.assign(n, 0.0);
    r.bm25_body.assign(n, 0.0);
    r.num_matched_terms.assign(n, 0);
    r.frac_matched_terms.assign(n, 0.0);
    r.first_occurrence_title.assign(n, -1.0);
    r.first_occurrence_body.assign(n, -1.0);
    r.exact_phrase_match.assign(n, 0);
    r.bigram_coverage.assign(n, 0);
    r.tfidf_cosine.assign(n, 0.0);
    r.url_depth.assign(n, 0.0);
    r.len_title.assign(n, 0.0);
    r.len_body.assign(n, 0.0);

    if (n == 0 || query.empty())
        return r;

    unordered_set<string> qset(query.begin(), query.end());
    int qlen = static_cast<int>(query.size());

    bm25_stemmed_tokens(
        qset, docs, false, n, bm25_k1, bm25_b, r.bm25_title, &r.first_occurrence_title
    );
    bm25_stemmed_tokens(
        qset, docs, true, n, bm25_k1, bm25_b, r.bm25_body, &r.first_occurrence_body
    );

    int url_n = static_cast<int>(tokenized_urls.size());
    if (url_n >= n)
        bm25_string_tokens(qset, tokenized_urls, n, bm25_k1, bm25_b, r.bm25_url);

    unordered_set<string> query_bigrams;
    for (size_t i = 0; i + 1 < query.size(); ++i)
        query_bigrams.insert(query[i] + "\t" + query[i + 1]);

    for (int i = 0; i < n; ++i) {
        const auto &tt = docs[i]->title_tokens;
        const auto &bt = docs[i]->body_tokens;
        size_t combined_len = tt.size() + bt.size();

        r.len_title[i] = static_cast<double>(tt.size());
        r.len_body[i] = static_cast<double>(bt.size());

        unordered_set<string> matched;
        for (const auto &t : tt)
            if (qset.count(t.stemmed))
                matched.insert(t.stemmed);
        for (const auto &t : bt)
            if (qset.count(t.stemmed))
                matched.insert(t.stemmed);
        r.num_matched_terms[i] = static_cast<int>(matched.size());
        r.frac_matched_terms[i] =
            qlen > 0 ? static_cast<double>(matched.size()) / qlen : 0.0;

        if (combined_len == 0)
            continue;

        vector<const string *> combined(combined_len);
        for (size_t j = 0; j < tt.size(); ++j)
            combined[j] = &tt[j].stemmed;
        for (size_t j = 0; j < bt.size(); ++j)
            combined[tt.size() + j] = &bt[j].stemmed;

        if (qlen > 0 && static_cast<size_t>(qlen) <= combined_len) {
            for (size_t j = 0; j + qlen <= combined_len; ++j) {
                bool match = true;
                for (int k = 0; k < qlen; ++k) {
                    if (*combined[j + k] != query[k]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    r.exact_phrase_match[i] = 1;
                    break;
                }
            }
        }

        if (!query_bigrams.empty() && combined_len >= 2) {
            unordered_set<string> doc_bigrams;
            for (size_t j = 0; j + 1 < combined_len; ++j)
                doc_bigrams.insert(*combined[j] + "\t" + *combined[j + 1]);
            int count = 0;
            for (const auto &bg : query_bigrams)
                if (doc_bigrams.count(bg))
                    count++;
            r.bigram_coverage[i] = count;
        }
    }

    // TF-IDF cosine similarity (sklearn-compatible: smooth IDF, L2-normalized vectors).
    {
        vector<unordered_map<string, int>> doc_tfs(n);
        unordered_map<string, int> df;

        for (int i = 0; i < n; ++i) {
            const auto &tt = docs[i]->title_tokens;
            const auto &bt = docs[i]->body_tokens;
            unordered_set<string> seen_in_doc;
            for (const auto &t : tt) {
                doc_tfs[i][t.stemmed]++;
                if (seen_in_doc.insert(t.stemmed).second)
                    df[t.stemmed]++;
            }
            for (const auto &t : bt) {
                doc_tfs[i][t.stemmed]++;
                if (seen_in_doc.insert(t.stemmed).second)
                    df[t.stemmed]++;
            }
        }

        auto idf = [&](const string &term) -> double {
            auto it = df.find(term);
            int d = (it != df.end()) ? it->second : 0;
            return log(static_cast<double>(1 + n) / static_cast<double>(1 + d)) + 1.0;
        };

        unordered_map<string, int> query_tf;
        for (const auto &t : query)
            query_tf[t]++;

        double query_norm_sq = 0.0;
        for (const auto &e : query_tf) {
            double w = e.second * idf(e.first);
            query_norm_sq += w * w;
        }
        double query_norm = sqrt(query_norm_sq);

        r.tfidf_cosine.resize(n, 0.0);

        if (query_norm != 0.0) {
            for (int i = 0; i < n; ++i) {
                double doc_norm_sq = 0.0;
                for (const auto &e : doc_tfs[i]) {
                    double w = e.second * idf(e.first);
                    doc_norm_sq += w * w;
                }
                double doc_norm = sqrt(doc_norm_sq);
                if (doc_norm == 0.0)
                    continue;

                double dot = 0.0;
                for (const auto &e : query_tf) {
                    auto it = doc_tfs[i].find(e.first);
                    if (it == doc_tfs[i].end())
                        continue;
                    double qw = e.second * idf(e.first);
                    double dw = it->second * idf(e.first);
                    dot += qw * dw;
                }

                r.tfidf_cosine[i] = dot / (query_norm * doc_norm);
            }
        }
    }

    return r;
}

TextFeatureResults compute_text_features(
    const vector<string> &query,
    const vector<const Document *> &docs,
    const vector<vector<string>> &tokenized_urls,
    double bm25_k1,
    double bm25_b
) {
    return compute_text_features_core(query, docs, tokenized_urls, bm25_k1, bm25_b);
}

TextFeatureResults compute_text_features_by_idx(
    InvertedIndex &index,
    const vector<int> &doc_idxs,
    const string &raw_query,
    double bm25_k1,
    double bm25_b
) {
    int n = static_cast<int>(doc_idxs.size());

    Tokenizer tokenizer;
    auto query_tokens = tokenizer.tokenize(raw_query);
    vector<string> tokenized_query;
    tokenized_query.reserve(query_tokens.size());
    for (const auto &t : query_tokens)
        tokenized_query.push_back(t.stemmed);

    vector<FeatureDocument> feat_docs;
    feat_docs.reserve(n);
    for (int idx : doc_idxs) {
        auto opt = index.get_document_for_features(idx);
        if (opt)
            feat_docs.push_back(std::move(*opt));
        else
            feat_docs.push_back(FeatureDocument{"", {}, {}});
    }

    vector<const FeatureDocument *> doc_ptrs(n);
    vector<vector<string>> tokenized_urls(n);
    for (int i = 0; i < n; ++i) {
        doc_ptrs[i] = &feat_docs[i];
        auto url_tokens = tokenizer.tokenize(feat_docs[i].url);
        tokenized_urls[i].reserve(url_tokens.size());
        for (const auto &t : url_tokens)
            tokenized_urls[i].push_back(t.stemmed);
    }

    auto r = compute_text_features_core(
        tokenized_query, doc_ptrs, tokenized_urls, bm25_k1, bm25_b
    );

    for (int i = 0; i < n; ++i) {
        long count = 0;
        for (char c : feat_docs[i].url)
            if (c == '/')
                count++;
        r.url_depth[i] = static_cast<double>(count);
    }

    return r;
}
