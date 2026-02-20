#include "bm25.h"

using namespace std;
#include <fstream>

BM25Stats::BM25Stats(const vector<vector<string>> &texts) {
    total_documents = texts.size();
    document_frequency.clear();
    document_lengths.clear();
    term_freq_offsets.clear();
    term_freqs_filename = "";

    long long total_length = 0;

    // Create a temporary in-process file to store serialized per-document
    // term-frequency maps. Caller may override `term_freqs_filename` later
    // (e.g., the index builder will set a persistent path).
    string tmp_filename = "bm25_term_freqs.bin";
    ofstream ofs(tmp_filename, ios::binary | ios::trunc);
    if (ofs.is_open()) {
        term_freqs_filename = tmp_filename;

        for (size_t doc_id = 0; doc_id < texts.size(); ++doc_id) {
            const auto &doc = texts[doc_id];
            int doc_len = doc.size();

            document_lengths[doc_id] = doc_len;
            total_length += doc_len;

            unordered_map<string, int> tf;
            unordered_set<string> seen;

            for (const auto &term : doc) {
                tf[term]++;
                seen.insert(term);
            }

            // Record offset
            uint64_t offset = static_cast<uint64_t>(ofs.tellp());
            term_freq_offsets[static_cast<int>(doc_id)] = offset;

            // Serialize: num_entries (uint32), then repeated [len(uint32), bytes, int32
            // freq]
            uint32_t num_entries = static_cast<uint32_t>(tf.size());
            ofs.write(reinterpret_cast<const char *>(&num_entries), sizeof(num_entries));
            for (const auto &p : tf) {
                uint32_t slen = static_cast<uint32_t>(p.first.size());
                ofs.write(reinterpret_cast<const char *>(&slen), sizeof(slen));
                ofs.write(p.first.data(), slen);
                int32_t freq = static_cast<int32_t>(p.second);
                ofs.write(reinterpret_cast<const char *>(&freq), sizeof(freq));
            }

            for (const auto &term : seen) {
                document_frequency[term]++;
            }
        }

        ofs.close();
    } else {
        // Fallback: populate in-memory structures without term file
        for (size_t doc_id = 0; doc_id < texts.size(); ++doc_id) {
            const auto &doc = texts[doc_id];
            int doc_len = doc.size();
            document_lengths[doc_id] = doc_len;
            total_length += doc_len;

            unordered_map<string, int> tf;
            unordered_set<string> seen;
            for (const auto &term : doc) {
                tf[term]++;
                seen.insert(term);
            }
            // store into temporary offsets map as 0 to indicate unavailable
            term_freq_offsets[static_cast<int>(doc_id)] = 0;
            for (const auto &term : seen)
                document_frequency[term]++;
        }
    }

    compute_avg_doc_length();
}

void BM25Stats::set_term_freqs_filename(const string &filename) {
    term_freqs_filename = filename;
    // Open output stream for serializing per-document term-frequency maps.
    if (term_freqs_ofs.is_open())
        term_freqs_ofs.close();
    term_freqs_ofs.open(term_freqs_filename, ios::binary | ios::trunc);
}

BM25Stats::~BM25Stats() {
    if (term_freqs_ofs.is_open())
        term_freqs_ofs.close();
}

BM25Stats::BM25Stats(const BM25Stats &other) {
    total_documents = other.total_documents;
    document_frequency = other.document_frequency;
    document_lengths = other.document_lengths;
    term_freq_offsets = other.term_freq_offsets;
    term_freqs_filename = other.term_freqs_filename;
    // Do NOT copy or open the ofstream in a copy; leave it closed.
    avg_document_length = other.avg_document_length;
}

BM25Stats &BM25Stats::operator=(const BM25Stats &other) {
    if (this == &other)
        return *this;
    total_documents = other.total_documents;
    document_frequency = other.document_frequency;
    document_lengths = other.document_lengths;
    term_freq_offsets = other.term_freq_offsets;
    term_freqs_filename = other.term_freqs_filename;
    // Do NOT copy or open the ofstream in assignment; ensure local stream is closed.
    if (term_freqs_ofs.is_open())
        term_freqs_ofs.close();
    avg_document_length = other.avg_document_length;
    return *this;
}

void BM25Stats::add_document_term_frequencies(
    int doc_id, const unordered_map<string, int> &term_freq_map, int doc_length
) {
    // Always update lengths and total length accounting will be handled
    // when compute_avg_doc_length() is called.
    document_lengths[doc_id] = doc_length;

    // Update collection-level document frequency (count of documents
    // containing the term).
    for (const auto &entry : term_freq_map) {
        document_frequency[entry.first]++;
    }

    // Serialize this document's term-frequency map into the shared file
    if (term_freqs_ofs.is_open()) {
        uint64_t offset = static_cast<uint64_t>(term_freqs_ofs.tellp());
        term_freq_offsets[doc_id] = offset;

        uint32_t num_entries = static_cast<uint32_t>(term_freq_map.size());
        term_freqs_ofs.write(
            reinterpret_cast<const char *>(&num_entries), sizeof(num_entries)
        );
        for (const auto &p : term_freq_map) {
            uint32_t slen = static_cast<uint32_t>(p.first.size());
            term_freqs_ofs.write(reinterpret_cast<const char *>(&slen), sizeof(slen));
            term_freqs_ofs.write(p.first.data(), slen);
            int32_t freq = static_cast<int32_t>(p.second);
            term_freqs_ofs.write(reinterpret_cast<const char *>(&freq), sizeof(freq));
        }
    } else {
        // If file couldn't be opened, record offset as 0 to indicate
        // term frequencies are unavailable on-disk for this doc.
        term_freq_offsets[doc_id] = 0;
    }
}

unordered_map<string, int> BM25Stats::get_term_frequencies_for_doc(int doc_id) const {
    unordered_map<string, int> result;
    auto it = term_freq_offsets.find(doc_id);
    if (it == term_freq_offsets.end())
        return result;
    if (term_freqs_filename.empty())
        return result;

    uint64_t offset = it->second;
    ifstream ifs(term_freqs_filename, ios::binary);
    if (!ifs.is_open())
        return result;

    ifs.seekg(0, ios::end);
    uint64_t file_len = static_cast<uint64_t>(ifs.tellg());
    if (offset >= file_len)
        return result;
    ifs.seekg(static_cast<std::streamoff>(offset), ios::beg);

    uint32_t num_entries = 0;
    ifs.read(reinterpret_cast<char *>(&num_entries), sizeof(num_entries));
    for (uint32_t i = 0; i < num_entries; ++i) {
        uint32_t slen = 0;
        ifs.read(reinterpret_cast<char *>(&slen), sizeof(slen));
        string term;
        term.resize(slen);
        ifs.read(&term[0], slen);
        int32_t freq = 0;
        ifs.read(reinterpret_cast<char *>(&freq), sizeof(freq));
        result[term] = static_cast<int>(freq);
    }

    return result;
}

void BM25Stats::compute_avg_doc_length() {
    if (total_documents == 0) {
        avg_document_length = 0.0;
        return;
    }
    long long total_length = 0;
    for (const auto &p : document_lengths) {
        total_length += p.second;
    }
    avg_document_length = static_cast<double>(total_length) / total_documents;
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
    // Ensure we have an offset for this document
    if (stats.term_freq_offsets.find(doc_id) == stats.term_freq_offsets.end())
        return 0.0;
    // Term frequencies are stored on-disk; read per-document map when needed.
    const auto term_freqs = stats.get_term_frequencies_for_doc(doc_id);
    if (term_freqs.empty())
        return 0.0;
    int doc_len = stats.document_lengths.at(doc_id);

    double score = 0.0;

    if (query) {
        for (const auto &term : *query) {
            auto tf_it = term_freqs.find(term);
            if (tf_it == term_freqs.end())
                continue;
            score += bm25_term_score(
                tf_it->second,
                stats.document_frequency.at(term),
                doc_len,
                stats.total_documents,
                stats.avg_document_length,
                k1,
                b
            );
        }
    } else {
        for (const auto &entry : term_freqs) {
            const auto &term_index = entry.first;
            const auto term_frequency_in_document = entry.second;
            auto df_it = stats.document_frequency.find(term_index);
            if (df_it == stats.document_frequency.end())
                continue;
            score += bm25_term_score(
                term_frequency_in_document,
                df_it->second,
                doc_len,
                stats.total_documents,
                stats.avg_document_length,
                k1,
                b
            );
        }
    }

    return score;
}
