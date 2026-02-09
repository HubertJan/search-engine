#pragma once
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

#include "types.h"

class IndexBuilder {
private:
    std::filesystem::path base_dir;

    struct TokenInfo {
        std::unordered_map<int, std::vector<int>> title_postings;
        std::unordered_map<int, std::vector<int>> body_postings;
    };

    std::vector<Document> documents;
    std::vector<DocumentTokens> doc_tokens;
    std::unordered_map<std::string, TokenInfo> token_index;

public:
    IndexBuilder(const std::string& index_dir) : base_dir(index_dir) {
        std::filesystem::create_directories(base_dir);
    }

    int register_document(const std::string& id, const std::string& url,
                          const std::string& title, const std::string& body,
                          const std::vector<StemmedToken>& title_tokens,
                          const std::vector<StemmedToken>& body_tokens) {
        documents.push_back({id, url, title, body});
        doc_tokens.push_back({title_tokens, body_tokens});
        return documents.size() - 1;
    }

    void add_token(const StemmedToken& token, int docid, int position, DocumentField field) {
        auto& entry = token_index[token.stemmed];
        if (field == DocumentField::TITLE) {
            entry.title_postings[docid].push_back(position);
        } else {
            entry.body_postings[docid].push_back(position);
        }
    }

    void persist_to_disk() {
        // Write documents.bin and document ranges
        std::ofstream docs_out(base_dir / "documents.bin", std::ios::binary);
        std::ofstream docs_idx(base_dir / "documents.idx", std::ios::binary);

        std::vector<ByteRange> document_ranges;
        for (const auto& doc : documents) {
            ByteRange r;
            r.offset = docs_out.tellp();
            
            auto write_string = [&](const std::string& s) {
                uint32_t len = s.size();
                docs_out.write(reinterpret_cast<const char*>(&len), sizeof(len));
                if (len) docs_out.write(s.data(), len);
            };

            write_string(doc.id);
            write_string(doc.url);
            write_string(doc.title);
            write_string(doc.body);

            r.length = static_cast<uint64_t>(docs_out.tellp()) - r.offset;
            document_ranges.push_back(r);
        }

        uint32_t doc_count = document_ranges.size();
        docs_idx.write(reinterpret_cast<const char*>(&doc_count), sizeof(doc_count));
        for (const auto& r : document_ranges) {
            docs_idx.write(reinterpret_cast<const char*>(&r.offset), sizeof(r.offset));
            docs_idx.write(reinterpret_cast<const char*>(&r.length), sizeof(r.length));
        }

        // Write document tokens
        std::ofstream doc_tokens_out(base_dir / "document_tokens.bin", std::ios::binary);
        std::ofstream doc_tokens_idx(base_dir / "document_tokens.idx", std::ios::binary);
        std::vector<ByteRange> doc_token_ranges;

        for (const auto& dt : doc_tokens) {
            ByteRange r;
            r.offset = doc_tokens_out.tellp();

            auto write_tokens = [&](const std::vector<StemmedToken>& tokens) {
                uint32_t count = tokens.size();
                doc_tokens_out.write(reinterpret_cast<const char*>(&count), sizeof(count));
                for (const auto& t : tokens) {
                    uint32_t len = t.stemmed.size();
                    doc_tokens_out.write(reinterpret_cast<const char*>(&len), sizeof(len));
                    if (len) doc_tokens_out.write(t.stemmed.data(), len);
                    doc_tokens_out.write(reinterpret_cast<const char*>(&t.start), sizeof(t.start));
                    doc_tokens_out.write(reinterpret_cast<const char*>(&t.end), sizeof(t.end));
                }
            };

            write_tokens(dt.title_tokens);
            write_tokens(dt.body_tokens);

            r.length = static_cast<uint64_t>(doc_tokens_out.tellp()) - r.offset;
            doc_token_ranges.push_back(r);
        }

        uint32_t dt_count = doc_token_ranges.size();
        doc_tokens_idx.write(reinterpret_cast<const char*>(&dt_count), sizeof(dt_count));
        for (const auto& r : doc_token_ranges) {
            doc_tokens_idx.write(reinterpret_cast<const char*>(&r.offset), sizeof(r.offset));
            doc_tokens_idx.write(reinterpret_cast<const char*>(&r.length), sizeof(r.length));
        }

        // Write postings
        std::ofstream postings_out(base_dir / "postings.bin", std::ios::binary);
        std::ofstream tokens_idx(base_dir / "tokens.idx", std::ios::binary);

        uint32_t token_count = token_index.size();
        tokens_idx.write(reinterpret_cast<const char*>(&token_count), sizeof(token_count));

        for (auto& [token, info] : token_index) {
            uint16_t len = token.size();
            tokens_idx.write(reinterpret_cast<const char*>(&len), sizeof(len));
            tokens_idx.write(token.data(), len);

            ByteRange r;
            r.offset = postings_out.tellp();

            auto write_postings = [&](const std::unordered_map<int, std::vector<int>>& postings) {
                int32_t doc_count = postings.size();
                postings_out.write(reinterpret_cast<const char*>(&doc_count), sizeof(doc_count));
                for (auto& [docid, positions] : postings) {
                    int32_t pos_count = positions.size();
                    postings_out.write(reinterpret_cast<const char*>(&docid), sizeof(docid));
                    postings_out.write(reinterpret_cast<const char*>(&pos_count), sizeof(pos_count));
                    if (pos_count) postings_out.write(reinterpret_cast<const char*>(positions.data()), pos_count * sizeof(int32_t));
                }
            };

            write_postings(info.title_postings);
            write_postings(info.body_postings);

            r.length = static_cast<uint64_t>(postings_out.tellp()) - r.offset;
            tokens_idx.write(reinterpret_cast<const char*>(&r.offset), sizeof(r.offset));
            tokens_idx.write(reinterpret_cast<const char*>(&r.length), sizeof(r.length));
        }
    }
};
