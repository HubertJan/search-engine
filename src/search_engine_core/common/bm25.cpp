#include "bm25.h"

using namespace std;

BM25Stats::BM25Stats(const vector<vector<string>> &texts) {
    total_documents = texts.size();
    term_doc_freq.clear();
    doc_lengths.clear();
    doc_term_freqs.clear();

    long long total_length = 0;

    for (size_t doc_id = 0; doc_id < texts.size(); ++doc_id) {
        const auto &doc = texts[doc_id];
        int doc_len = doc.size();

        doc_lengths[doc_id] = doc_len;
        total_length += doc_len;

        unordered_map<string, int> tf;
        unordered_set<string> seen;

        for (const auto &term : doc) {
            tf[term]++;
            seen.insert(term);
        }

        doc_term_freqs[doc_id] = std::move(tf);

        for (const auto &term : seen) {
            term_doc_freq[term]++;
        }
    }

    compute_avg_doc_length();
}

void BM25Stats::compute_avg_doc_length() {
    if (total_documents == 0) {
        avg_doc_length = 0.0;
        return;
    }
    long long total_length = 0;
    for (const auto &p : doc_lengths) {
        total_length += p.second;
    }
    avg_doc_length = static_cast<double>(total_length) / total_documents;
}

inline double bm25_term_score(
    int tf, int df, int doc_len, int total_docs, double avg_doc_len, double k1, double b
) {
    double idf = log((total_docs - df + 0.5) / (df + 0.5) + 1.0);
    double norm = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * doc_len / avg_doc_len));
    return idf * norm;
}

double compute_bm25_score(
    int doc_id, const BM25Stats &stats, const vector<string> *query, double k1, double b
) {
    auto it = stats.doc_term_freqs.find(doc_id);
    if (it == stats.doc_term_freqs.end())
        return 0.0;

    const auto &term_freqs = it->second;
    int doc_len = stats.doc_lengths.at(doc_id);

    double score = 0.0;

    if (query) {
        for (const auto &term : *query) {
            auto tf_it = term_freqs.find(term);
            if (tf_it == term_freqs.end())
                continue;
            score += bm25_term_score(
                tf_it->second,
                stats.term_doc_freq.at(term),
                doc_len,
                stats.total_documents,
                stats.avg_doc_length,
                k1,
                b
            );
        }
    } else {
        for (const auto &entry : term_freqs) {
            score += bm25_term_score(
                entry.second,
                stats.term_doc_freq.at(entry.first),
                doc_len,
                stats.total_documents,
                stats.avg_doc_length,
                k1,
                b
            );
        }
    }

    return score;
}
