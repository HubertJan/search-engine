#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "types.h"

using namespace std;
using std::filesystem::path;

enum class DocumentField { TITLE, BODY };

struct TokenMeta {
    uint64_t offset;
    uint64_t length;
};

struct Document {
    string id;
    string url;
    string title;
    string body;
    vector<TokenTriple> title_tokens;
    vector<TokenTriple> body_tokens;

    Document(const string& id, const string& url, const string& title, const string& body)
        : id(id), url(url), title(title), body(body), title_tokens(vector<TokenTriple>()), body_tokens(vector<TokenTriple>()) {}
};


void write_token_triples(ofstream& out, const vector<TokenTriple>& v) {
    uint32_t count = static_cast<uint32_t>(v.size());
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    for (const auto& t : v) {
        uint32_t stem_len = static_cast<uint32_t>(t.stemmed.size());
        out.write(reinterpret_cast<const char*>(&stem_len), sizeof(stem_len));
        if (stem_len) out.write(t.stemmed.data(), stem_len);

        uint64_t start = t.start;
        uint64_t end = t.end;
        out.write(reinterpret_cast<const char*>(&start), sizeof(start));
        out.write(reinterpret_cast<const char*>(&end), sizeof(end));
    }
}

class InvertedIndex {
private:
    unordered_map<string, int> token_idxs;
    vector<unordered_map<int, vector<int>>> title_postings;
    vector<unordered_map<int, vector<int>>> body_postings;
    vector<Document> documents;

    void write_posting_list(ofstream& postings, const unordered_map<int, vector<int>>& pl) {
        int32_t size = static_cast<int32_t>(pl.size());
        postings.write((char*)&size, sizeof(size));

        for (const auto& entry : pl) {
            int32_t docid = entry.first;
            const auto& positions = entry.second;
            int32_t count = static_cast<int32_t>(positions.size());

            postings.write((char*)&docid, sizeof(docid));
            postings.write((char*)&count, sizeof(count));
            postings.write((char*)positions.data(), count * sizeof(int32_t));
        }
    }

    void write_string(ofstream& out, const string& s) {
        uint32_t len = static_cast<uint32_t>(s.size());
        out.write((char*)&len, sizeof(len));
        if (len) out.write(s.data(), len);
    }

public:
    void add_token(const TokenTriple& token, int doc_idx, int token_position, DocumentField field) {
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
            documents[doc_idx].title_tokens.push_back(token);
        } else {
            body_postings[token_idx][doc_idx].push_back(token_position);
            documents[doc_idx].body_tokens.push_back(token);
        }
    }

    void register_document(const string& id, const string& url, const string& title) {
        documents.emplace_back(id, url, title);
    }

    void persist_to_disk(string index_dir) {
        path base = index_dir;
        std::filesystem::create_directories(base);

        unordered_map<string, TokenMeta> dictionary;

        ofstream postings(base / "postings.bin", ios::binary);
        for (const auto& p : token_idxs) {
            uint64_t start = postings.tellp();

            const int idx = p.second;
            write_posting_list(postings, title_postings[idx]);
            write_posting_list(postings, body_postings[idx]);

            uint64_t end = postings.tellp();
            dictionary[p.first] = {start, end - start};
        }
        postings.close();

        ofstream dict_out(base / "tokens.idx", ios::binary);
        uint32_t N = dictionary.size();
        dict_out.write((char*)&N, sizeof(N));

        for (const auto& p : dictionary) {
            const string& token = p.first;
            const auto& meta = p.second;

            uint16_t len = token.size();
            dict_out.write((char*)&len, sizeof(len));
            dict_out.write(token.data(), len);
            dict_out.write((char*)&meta.offset, sizeof(meta.offset));
            dict_out.write((char*)&meta.length, sizeof(meta.length));
        }
        dict_out.close();

        ofstream docs(base / "documents.bin", ios::binary);
        vector<pair<uint64_t, uint64_t>> doc_offsets;
        for (auto& doc : documents) {
        for (auto& doc : documents) {
            uint64_t start = docs.tellp();

            write_string(docs, doc.id);
            write_string(docs, doc.url);
            write_string(docs, doc.title);
            write_string(docs, doc.body);
            write_token_triples(docs, doc.title_tokens);
            write_token_triples(docs, doc.body_tokens);

            uint64_t end = docs.tellp();
            doc_offsets.emplace_back(start, end - start);
        }
        docs.close();

        ofstream docsidx(base / "documents.idx", ios::binary);
        uint32_t D = doc_offsets.size();
        docsidx.write((char*)&D, sizeof(D));
        for (const auto& p : doc_offsets) {
            docsidx.write((char*)&p.first, sizeof(p.first));
            docsidx.write((char*)&p.second, sizeof(p.second));
        }
        docsidx.close();
    }
};