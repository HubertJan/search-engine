#include "bm25.h"

#include <fstream>

using namespace std;

void BM25Stats::set_term_freqs_filename(const string &filename) {
    term_freqs_filename = filename;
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
    if (term_freqs_ofs.is_open())
        term_freqs_ofs.close();
    avg_document_length = other.avg_document_length;
    return *this;
}

void BM25Stats::add_document_term_frequencies(
    int doc_id, const unordered_map<string, int> &term_freq_map, int doc_length
) {
    document_lengths[doc_id] = doc_length;

    for (const auto &entry : term_freq_map)
        document_frequency[entry.first]++;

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
    for (const auto &p : document_lengths)
        total_length += p.second;
    avg_document_length = static_cast<double>(total_length) / total_documents;
}

double compute_bm25_score(int doc_id, const BM25Stats &stats, double k1, double b) {
    if (stats.term_freq_offsets.find(doc_id) == stats.term_freq_offsets.end())
        return 0.0;

    const auto term_freqs = stats.get_term_frequencies_for_doc(doc_id);
    if (term_freqs.empty())
        return 0.0;

    int doc_len = stats.document_lengths.at(doc_id);
    double score = 0.0;

    for (const auto &entry : term_freqs) {
        auto df_it = stats.document_frequency.find(entry.first);
        if (df_it == stats.document_frequency.end())
            continue;
        score += bm25_term_score(
            entry.second,
            df_it->second,
            doc_len,
            stats.total_documents,
            stats.avg_document_length,
            k1,
            b
        );
    }

    return score;
}
