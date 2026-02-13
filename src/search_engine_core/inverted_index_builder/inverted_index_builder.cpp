#include <algorithm>
#include <iostream>
#include <stdexcept>

#include "inverted_index_builder.h"

using namespace std;

InvertedIndexBuilder::InvertedIndexBuilder(const string &index_dir) {
    base_dir = index_dir;
    fs::create_directories(base_dir);

    docs_out.open(base_dir / "documents.bin", ios::binary);
    doc_tokens_out.open(base_dir / "document_tokens.bin", ios::binary);

    if (!docs_out.is_open()) {
        cerr << "Failed to open documents.bin for writing in index dir: "
             << index_dir << "\n";
        throw runtime_error("failed to open documents.bin");
    }

    if (!doc_tokens_out.is_open()) {
        cerr << "Failed to open document_tokens.bin for writing in index dir: "
             << index_dir << "\n";
        throw runtime_error("failed to open document_tokens.bin");
    }
}

InvertedIndexBuilder::InvertedIndexBuilder(InvertedIndexBuilder &&other) noexcept {
    token_idxs = move(other.token_idxs);
    title_postings = move(other.title_postings);
    body_postings = move(other.body_postings);
    doc_offsets = move(other.doc_offsets);
    doc_token_offsets = move(other.doc_token_offsets);
    doc_count = other.doc_count;
    base_dir = move(other.base_dir);

    docs_out = move(other.docs_out);
    doc_tokens_out = move(other.doc_tokens_out);
}

InvertedIndexBuilder::~InvertedIndexBuilder() {
    if (docs_out.is_open())
        docs_out.close();
    if (doc_tokens_out.is_open())
        doc_tokens_out.close();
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
    uint64_t doc_end = docs_out.tellp();
    doc_offsets.emplace_back(doc_start, doc_end - doc_start);

    uint64_t token_start = doc_tokens_out.tellp();
    write_stemmed_tokens(doc_tokens_out, title_tokens);
    write_stemmed_tokens(doc_tokens_out, body_tokens);
    uint64_t token_end = doc_tokens_out.tellp();
    doc_token_offsets.emplace_back(token_start, token_end - token_start);

    return doc_count++;
}

void InvertedIndexBuilder::add_token(
    const StemmedToken &token,
    int doc_idx,
    int token_position,
    DocumentField field
) {
    auto it = token_idxs.find(token.stemmed);
    int token_idx;

    if (it == token_idxs.end()) {
        token_idx = token_idxs.size();
        token_idxs[token.stemmed] = token_idx;
        title_postings.emplace_back();
        body_postings.emplace_back();
    } else {
        token_idx = it->second;
    }

    if (field == DocumentField::TITLE) {
        title_postings[token_idx][doc_idx].push_back(token_position);
    } else {
        body_postings[token_idx][doc_idx].push_back(token_position);
    }
}

void InvertedIndexBuilder::persist_to_disk() {
    unordered_map<string, ByteRange> dictionary;

    ofstream postings(base_dir / "postings.bin", ios::binary);
    if (!postings.is_open()) {
        cerr << "Failed to open postings.bin for writing\n";
        throw runtime_error("failed to open postings.bin");
    }

    for (const auto &p : token_idxs) {
        uint64_t start = postings.tellp();
        int idx = p.second;

        write_posting_list(postings, title_postings[idx]);
        write_posting_list(postings, body_postings[idx]);

        uint64_t end = postings.tellp();
        dictionary[p.first] = {start, end - start};
    }
    postings.close();

    ofstream dict_out(base_dir / "tokens.idx", ios::binary);
    if (!dict_out.is_open()) {
        cerr << "Failed to open tokens.idx for writing\n";
        throw runtime_error("failed to open tokens.idx");
    }

    uint32_t N = dictionary.size();
    dict_out.write((char *)&N, sizeof(N));

    for (const auto &p : dictionary) {
        const string &token = p.first;
        const auto &meta = p.second;

        uint16_t len = token.size();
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

    ofstream doctokensidx(base_dir / "document_tokens.idx", ios::binary);
    uint32_t DT = doc_token_offsets.size();
    doctokensidx.write((char *)&DT, sizeof(DT));
    for (const auto &p : doc_token_offsets) {
        doctokensidx.write((char *)&p.first, sizeof(p.first));
        doctokensidx.write((char *)&p.second, sizeof(p.second));
    }
}

size_t InvertedIndexBuilder::estimate_memory_usage() const {
    size_t total = 0;

    total += token_idxs.size() * (sizeof(string) + sizeof(int) + 32);
    for (const auto &p : token_idxs) {
        total += p.first.capacity();
    }

    for (const auto &pl : title_postings) {
        total += pl.size() * (sizeof(int) + sizeof(vector<int>) + 32);
        for (const auto &entry : pl) {
            total += entry.second.capacity() * sizeof(int);
        }
    }

    for (const auto &pl : body_postings) {
        total += pl.size() * (sizeof(int) + sizeof(vector<int>) + 32);
        for (const auto &entry : pl) {
            total += entry.second.capacity() * sizeof(int);
        }
    }

    total += doc_offsets.capacity() * sizeof(pair<uint64_t, uint64_t>);
    total += doc_token_offsets.capacity() * sizeof(pair<uint64_t, uint64_t>);

    return total;
}

void InvertedIndexBuilder::reset_builder() {
    token_idxs.clear();
    title_postings.clear();
    body_postings.clear();
    doc_offsets.clear();
    doc_token_offsets.clear();
    doc_count = 0;
}

int InvertedIndexBuilder::get_doc_count() const {
    return doc_count;
}

void InvertedIndexBuilder::write_posting_list(
    ofstream &postings,
    const unordered_map<int, vector<int>> &pl
) {
    int32_t size = static_cast<int32_t>(pl.size());
    postings.write((char *)&size, sizeof(size));

    for (const auto &entry : pl) {
        int32_t docid = entry.first;
        int32_t count = entry.second.size();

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
    ofstream &out,
    const vector<StemmedToken> &v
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
