#include <stdexcept>

#include "inverted_index.h"

using namespace std;
using filesystem::path;

InvertedIndex::InvertedIndex(const string &index_dir) : base_dir(index_dir) {
    load_token_index();
    load_index("documents.idx", document_ranges);
    load_index("document_tokens.idx", document_token_ranges);

    postings_in.open(base_dir / "postings.bin", ios::binary);
    document_tokens_in.open(base_dir / "document_tokens.bin", ios::binary);
    documents_in.open(base_dir / "documents.bin", ios::binary);

    if (!postings_in || !document_tokens_in || !documents_in)
        throw runtime_error("Cannot open one or more binary data files");
}

size_t InvertedIndex::document_count() const {
    return document_ranges.size();
}

optional<PostingLists> InvertedIndex::get_postings(const string &token) {
    auto it = token_ranges.find(token);
    if (it == token_ranges.end())
        return nullopt;

    postings_in.seekg(it->second.offset);

    return PostingLists{read_posting_list(postings_in), read_posting_list(postings_in)};
}

optional<DocumentTokens> InvertedIndex::get_document_tokens(int docid) {
    if (docid < 0 || docid >= static_cast<int>(document_token_ranges.size()))
        return nullopt;

    const auto &r = document_token_ranges[docid];
    document_tokens_in.seekg(r.offset);

    return DocumentTokens{
        read_tokens(document_tokens_in), read_tokens(document_tokens_in)
    };
}

optional<Document> InvertedIndex::get_document(int docid) {
    if (docid < 0 || docid >= static_cast<int>(document_ranges.size()))
        return nullopt;

    const auto &r = document_ranges[docid];
    documents_in.seekg(r.offset);

    auto tokens_opt = get_document_tokens(docid);
    if (!tokens_opt)
        return nullopt;

    return Document{
        read_string(documents_in),
        read_string(documents_in),
        read_string(documents_in),
        read_string(documents_in),
        (*tokens_opt).title_tokens,
        (*tokens_opt).body_tokens
    };
}

vector<int32_t> InvertedIndex::read_int_vector(istream &in, size_t count) {
    vector<int32_t> vec(count);
    if (count)
        in.read(reinterpret_cast<char *>(vec.data()), count * sizeof(int32_t));
    return vec;
}

void InvertedIndex::load_token_index() {
    ifstream in(base_dir / "tokens.idx", ios::binary);
    if (!in)
        throw runtime_error("Cannot open tokens.idx");

    uint32_t N;
    in.read(reinterpret_cast<char *>(&N), sizeof(N));

    for (uint32_t i = 0; i < N; ++i) {
        uint16_t len;
        in.read(reinterpret_cast<char *>(&len), sizeof(len));

        string token(len, '\0');
        in.read(token.data(), len);

        ByteRange r;
        in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
        in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));

        token_ranges.emplace(move(token), r);
    }
}

void InvertedIndex::load_index(const string &filename, vector<ByteRange> &ranges) {
    ifstream in(base_dir / filename, ios::binary);
    if (!in)
        throw runtime_error("Cannot open " + filename);

    uint32_t count;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));
    ranges.resize(count);

    for (auto &r : ranges) {
        in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
        in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));
    }
}

unordered_map<int, vector<int>> InvertedIndex::read_posting_list(ifstream &in) {
    unordered_map<int, vector<int>> pl;

    int32_t doc_count;
    in.read(reinterpret_cast<char *>(&doc_count), sizeof(doc_count));

    for (int32_t i = 0; i < doc_count; ++i) {
        int32_t docid, pos_count;
        in.read(reinterpret_cast<char *>(&docid), sizeof(docid));
        in.read(reinterpret_cast<char *>(&pos_count), sizeof(pos_count));

        pl[docid] = read_int_vector(in, pos_count);
    }

    return pl;
}

string InvertedIndex::read_string(ifstream &in) {
    uint32_t len;
    in.read(reinterpret_cast<char *>(&len), sizeof(len));

    if (len == 0)
        return {};

    string s(len, '\0');
    in.read(s.data(), len);
    return s;
}

vector<StemmedToken> InvertedIndex::read_tokens(ifstream &in) {
    uint32_t count;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));

    vector<StemmedToken> tokens(count);

    for (auto &t : tokens) {
        uint32_t stem_len;
        in.read(reinterpret_cast<char *>(&stem_len), sizeof(stem_len));

        t.stemmed.resize(stem_len);
        if (stem_len)
            in.read(t.stemmed.data(), stem_len);

        in.read(reinterpret_cast<char *>(&t.start), sizeof(t.start));
        in.read(reinterpret_cast<char *>(&t.end), sizeof(t.end));
    }

    return tokens;
}
