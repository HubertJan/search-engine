#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <fstream>
#include <cstdint>
#include <iostream>


using namespace std;

enum class DocumentField {
    TITLE,
    BODY
};

struct TokenMeta {
    uint64_t offset;
    uint64_t length;
};

class InvertedIndex {
    private:
        unordered_map<string, int> token_idxs;
        vector<unordered_map<int, vector<int>>> title_postings;
        vector<unordered_map<int, vector<int>>> body_postings;
        vector<unordered_set<int>> documents;
        vector<string> urls;
        vector<string> titles;

    public:
        InvertedIndex() {
            this->token_idxs = unordered_map<string, int>();
            this->title_postings = vector<unordered_map<int, vector<int>>>();
            this->body_postings = vector<unordered_map<int, vector<int>>>();
            this->documents = vector<unordered_set<int>>();
            this->urls = vector<string>();
            this->titles = vector<string>();
        }

        void add_token(const string& token, int doc_idx, int token_position, DocumentField field) {
            int token_idx;
            auto it = token_idxs.find(token);
            if (it == token_idxs.end()) {
                token_idx = token_idxs.size();
                token_idxs[token] = token_idx;

                title_postings.emplace_back();
                body_postings.emplace_back();
                documents.emplace_back();
            } else {
                token_idx = it->second;
            }

            documents[token_idx].insert(doc_idx);
            body_postings[token_idx][doc_idx].push_back(token_position);

            if (field == DocumentField::TITLE) {
                title_postings[token_idx][doc_idx].push_back(token_position);
            } else {
                body_postings[token_idx][doc_idx].push_back(token_position);
            }
        }

        void register_document(int document_idx, const string& title, const string& url) {
            this->titles.push_back(title);
            this->urls.push_back(url);
        }

        void persist_to_disk() {
            unordered_map<string, TokenMeta> dictionary;
            ofstream postings("postings.bin", ios::binary);

            for (auto &p : token_idxs) {
                string token = p.first;
                int idx = p.second;

                uint64_t start = postings.tellp();

                // Write title postings
                auto &tp = title_postings[idx];
                int32_t tp_size = tp.size();
                postings.write((char*)&tp_size, sizeof(tp_size));

                for (auto &entry : tp) {
                    int32_t docid = entry.first;
                    auto &pos = entry.second;
                    int32_t count = pos.size();

                    postings.write((char*)&docid, sizeof(docid));
                    postings.write((char*)&count, sizeof(count));
                    postings.write((char*)pos.data(), count * sizeof(int32_t));
                }

                // Write body postings
                auto &bp = body_postings[idx];
                int32_t bp_size = bp.size();
                postings.write((char*)&bp_size, sizeof(bp_size));

                for (auto &entry : bp) {
                    int32_t docid = entry.first;
                    auto &pos = entry.second;
                    int32_t count = pos.size();

                    postings.write((char*)&docid, sizeof(docid));
                    postings.write((char*)&count, sizeof(count));
                    postings.write((char*)pos.data(), count * sizeof(int32_t));
                }

                uint64_t end = postings.tellp();

                dictionary[token] = {start, end - start};
            }

            postings.close();
        }
};
