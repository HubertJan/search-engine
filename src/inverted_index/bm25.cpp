#include <cmath>
#include <map>
#include <string>
#include <unordered_map>

using namespace std;

// Structure to hold BM25 statistics
struct BM25Stats {
    int total_documents = 0;
    unordered_map<string, int> term_doc_freq; // df(t)
    map<int, int> doc_lengths;                // document ID -> length
    map<int, unordered_map<string, int>>
        doc_term_freqs; // doc ID -> (term -> tf)
    double avg_doc_length = 0.0;

    void compute_avg_doc_length() {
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
};

// Compute BM25 score for a document
double compute_bm25_score(
    int doc_id,
    const BM25Stats &stats,
    double k1 = 1.2,
    double b = 0.75
) {
    double score = 0.0;
    int doc_length = stats.doc_lengths.at(doc_id);

    auto it = stats.doc_term_freqs.find(doc_id);
    if (it == stats.doc_term_freqs.end())
        return 0.0;

    const auto &term_freqs = it->second;

    for (const auto &entry : term_freqs) {
        const string &term = entry.first;
        int tf = entry.second;
        int df = stats.term_doc_freq.at(term);

        // IDF calculation
        double idf = log((stats.total_documents - df + 0.5) / (df + 0.5) + 1.0);

        // BM25 formula
        double norm =
            tf * (k1 + 1.0) /
            (tf + k1 * (1.0 - b + b * doc_length / stats.avg_doc_length));

        score += idf * norm;
    }

    return score;
}
