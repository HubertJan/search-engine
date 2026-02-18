#include <algorithm>
#include <iostream>
#include <stdexcept>

#include "inverted_index_builder.h"

using namespace std;

InvertedIndexBuilder::InvertedIndexBuilder(const string &index_dir) {
    base_dir = index_dir;
    fs::create_directories(base_dir);

    docs_out.open(base_dir / "documents.bin", ios::binary);
    if (!docs_out.is_open()) {
        cerr << "Failed to open documents.bin for writing in index dir: " << index_dir
             << "\n";
        throw runtime_error("failed to open documents.bin");
    }
}

InvertedIndexBuilder::InvertedIndexBuilder(InvertedIndexBuilder &&other) noexcept {
    token_idxs = move(other.token_idxs);
    title_postings = move(other.title_postings);
    body_postings = move(other.body_postings);
    doc_offsets = move(other.doc_offsets);
    doc_count = other.doc_count;
    base_dir = move(other.base_dir);
    docs_out = move(other.docs_out);
    // move lightweight counters
    vocab_count = other.vocab_count;
    postings_map_entries = other.postings_map_entries;
    positions_count = other.positions_count;
    doc_offsets_count = other.doc_offsets_count;
}

InvertedIndexBuilder::~InvertedIndexBuilder() {
    if (docs_out.is_open())
        docs_out.close();
}

int InvertedIndexBuilder::register_document(
    const string &id,
    const string &url,
    const string &title,
    const string &body,
    const vector<StemmedToken> &title_tokens,
    const vector<StemmedToken> &body_tokens
) {
    uint64_t doc_start = docs_out.tellp();
    write_string(docs_out, id);
    write_string(docs_out, url);
    write_string(docs_out, title);
    write_string(docs_out, body);
    write_stemmed_tokens(docs_out, title_tokens);
    write_stemmed_tokens(docs_out, body_tokens);
    uint64_t doc_end = docs_out.tellp();

    doc_offsets.emplace_back(doc_start, doc_end - doc_start);

    doc_offsets_count++;
    return doc_count++;
}

void InvertedIndexBuilder::add_token(
    const StemmedToken &token, int doc_idx, int token_position, DocumentField field
) {
    auto it = token_idxs.find(token.stemmed);
    int token_idx;

    if (it == token_idxs.end()) {
        token_idx = token_idxs.size();
        token_idxs[token.stemmed] = token_idx;
        title_postings.emplace_back();
        body_postings.emplace_back();
        vocab_count = token_idxs.size();
    } else {
        token_idx = it->second;
    }

    auto &pl = (field == DocumentField::TITLE) ? title_postings[token_idx]
                                               : body_postings[token_idx];
    auto it2 = pl.find(doc_idx);
    if (it2 == pl.end()) {
        // new posting entry for this doc
        pl[doc_idx] = vector<int>();
        postings_map_entries++;
    }
    pl[doc_idx].push_back(token_position);
    positions_count++;
}

void InvertedIndexBuilder::persist_to_disk() {
    // Sort by token string so dictionary and postings are written in token order.
    vector<pair<string, int>> sorted_tokens(token_idxs.begin(), token_idxs.end());
    sort(
        sorted_tokens.begin(),
        sorted_tokens.end(),
        [](const pair<string, int> &a, const pair<string, int> &b) {
            return a.first < b.first;
        }
    );

    vector<pair<string, ByteRange>> dictionary;
    dictionary.reserve(sorted_tokens.size());

    ofstream postings(base_dir / "postings.bin", ios::binary);
    if (!postings.is_open()) {
        cerr << "Failed to open postings.bin for writing\n";
        throw runtime_error("failed to open postings.bin");
    }

    for (const auto &p : sorted_tokens) {
        const string &token = p.first;
        int idx = p.second;

        uint64_t start = postings.tellp();
        write_posting_list(postings, title_postings[idx]);
        write_posting_list(postings, body_postings[idx]);
        uint64_t end = postings.tellp();

        dictionary.emplace_back(token, ByteRange{start, end - start});
    }
    postings.close();

    ofstream dict_out(base_dir / "tokens.idx", ios::binary);
    if (!dict_out.is_open()) {
        cerr << "Failed to open tokens.idx for writing\n";
        throw runtime_error("failed to open tokens.idx");
    }

    uint32_t N = static_cast<uint32_t>(dictionary.size());
    dict_out.write((char *)&N, sizeof(N));

    for (const auto &p : dictionary) {
        const string &token = p.first;
        const auto &meta = p.second;

        uint16_t len = static_cast<uint16_t>(token.size());
        dict_out.write((char *)&len, sizeof(len));
        dict_out.write(token.data(), len);
        dict_out.write((char *)&meta.offset, sizeof(meta.offset));
        dict_out.write((char *)&meta.length, sizeof(meta.length));
    }
    dict_out.close();

    ofstream docsidx(base_dir / "documents.idx", ios::binary);
    uint32_t D = doc_offsets.size();
    docsidx.write((char *)&D, sizeof(D));
    for (const auto &p : doc_offsets) {
        docsidx.write((char *)&p.first, sizeof(p.first));
        docsidx.write((char *)&p.second, sizeof(p.second));
    }
}

size_t InvertedIndexBuilder::estimate_memory_usage() const {
    // Fast O(1) estimation using lightweight counters.
    // Use conservative constants for overheads so estimate grows linearly
    // with data inserted without scanning containers.
    const size_t AVG_TOKEN_STR_OVERHEAD = 24; // estimated average string storage
    const size_t MAP_ENTRY_OVERHEAD = 24;     // unordered_map entry overhead estimate
    const size_t VECTOR_OVERHEAD = 24;        // vector object overhead estimate

    size_t total = 0;

    total += vocab_count * (AVG_TOKEN_STR_OVERHEAD + MAP_ENTRY_OVERHEAD);
    total += postings_map_entries * VECTOR_OVERHEAD;
    total += positions_count * sizeof(int);
    total += doc_offsets_count * sizeof(pair<uint64_t, uint64_t>);

    return total;
}

void InvertedIndexBuilder::reset_builder() {
    token_idxs.clear();
    title_postings.clear();
    body_postings.clear();
    doc_offsets.clear();
    doc_count = 0;
    vocab_count = 0;
    postings_map_entries = 0;
    positions_count = 0;
    doc_offsets_count = 0;
}

int InvertedIndexBuilder::get_doc_count() const {
    return doc_count;
}

void InvertedIndexBuilder::write_posting_list(
    ofstream &postings, const unordered_map<int, vector<int>> &pl
) {
    // Sort by doc ID so posting lists are written in doc order.
    vector<pair<int, vector<int>>> entries(pl.begin(), pl.end());
    sort(
        entries.begin(),
        entries.end(),
        [](const pair<int, vector<int>> &a, const pair<int, vector<int>> &b) {
            return a.first < b.first;
        }
    );

    int32_t size = static_cast<int32_t>(entries.size());
    postings.write((char *)&size, sizeof(size));

    for (const auto &entry : entries) {
        int32_t docid = entry.first;
        int32_t count = static_cast<int32_t>(entry.second.size());

        postings.write((char *)&docid, sizeof(docid));
        postings.write((char *)&count, sizeof(count));
        postings.write((char *)entry.second.data(), count * sizeof(int32_t));
    }
}

void InvertedIndexBuilder::write_string(ofstream &out, const string &s) {
    uint32_t len = s.size();
    out.write((char *)&len, sizeof(len));
    if (len)
        out.write(s.data(), len);
}

void InvertedIndexBuilder::write_stemmed_tokens(
    ofstream &out, const vector<StemmedToken> &v
) {
    uint32_t count = v.size();
    out.write((char *)&count, sizeof(count));

    for (const auto &t : v) {
        uint32_t stem_len = t.stemmed.size();
        out.write((char *)&stem_len, sizeof(stem_len));
        if (stem_len)
            out.write(t.stemmed.data(), stem_len);

        out.write((char *)&t.start, sizeof(t.start));
        out.write((char *)&t.end, sizeof(t.end));
    }
}
