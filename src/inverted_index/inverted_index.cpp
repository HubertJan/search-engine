#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "types.h"

using std::filesystem::path;

class InvertedIndex {
  private:
    path base_dir;
    std::unordered_map<std::string, ByteRange> token_ranges;
    std::vector<ByteRange> document_token_ranges;
    std::vector<ByteRange> document_ranges;

    std::ifstream postings_in;
    std::ifstream document_tokens_in;
    std::ifstream documents_in;

    template <typename T>
    std::vector<T> read_vector(std::istream &in, size_t count) {
        std::vector<T> vec(count);
        if (count)
            in.read(reinterpret_cast<char *>(vec.data()), count * sizeof(T));
        return vec;
    }

    void load_token_index() {
        std::ifstream in(base_dir / "tokens.idx", std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open tokens.idx");

        uint32_t N;
        in.read(reinterpret_cast<char *>(&N), sizeof(N));

        for (uint32_t i = 0; i < N; ++i) {
            uint16_t len;
            in.read(reinterpret_cast<char *>(&len), sizeof(len));

            std::string token(len, '\0');
            in.read(token.data(), len);

            ByteRange r;
            in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
            in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));

            token_ranges.emplace(std::move(token), r);
        }
    }

    void
    load_index(const std::string &filename, std::vector<ByteRange> &ranges) {
        std::ifstream in(base_dir / filename, std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open " + filename);

        uint32_t count;
        in.read(reinterpret_cast<char *>(&count), sizeof(count));
        ranges.resize(count);

        for (auto &r : ranges) {
            in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
            in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));
        }
    }

    std::unordered_map<int, std::vector<int>>
    read_posting_list(std::ifstream &in) {
        std::unordered_map<int, std::vector<int>> pl;
        int32_t doc_count;
        in.read(reinterpret_cast<char *>(&doc_count), sizeof(doc_count));

        for (int32_t i = 0; i < doc_count; ++i) {
            int32_t docid, pos_count;
            in.read(reinterpret_cast<char *>(&docid), sizeof(docid));
            in.read(reinterpret_cast<char *>(&pos_count), sizeof(pos_count));
            pl[docid] = read_vector<int32_t>(in, pos_count);
        }

        return pl;
    }

    std::string read_string(std::ifstream &in) {
        uint32_t len;
        in.read(reinterpret_cast<char *>(&len), sizeof(len));
        if (len == 0)
            return {};
        std::string s(len, '\0');
        in.read(s.data(), len);
        return s;
    }

    std::vector<StemmedToken> read_tokens(std::ifstream &in) {
        uint32_t count;
        in.read(reinterpret_cast<char *>(&count), sizeof(count));
        std::vector<StemmedToken> tokens(count);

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

  public:
    InvertedIndex(const std::string &index_dir) : base_dir(index_dir) {
        load_token_index();
        load_index("documents.idx", document_ranges);
        load_index("document_tokens.idx", document_token_ranges);

        postings_in.open(base_dir / "postings.bin", std::ios::binary);
        document_tokens_in.open(
            base_dir / "document_tokens.bin", std::ios::binary
        );
        documents_in.open(base_dir / "documents.bin", std::ios::binary);

        if (!postings_in || !document_tokens_in || !documents_in)
            throw std::runtime_error(
                "Cannot open one or more binary data files"
            );
    }

    size_t document_count() const {
        return document_ranges.size();
    }

    std::optional<PostingLists> get_postings(const std::string &token) {
        auto it = token_ranges.find(token);
        if (it == token_ranges.end())
            return std::nullopt;

        postings_in.seekg(it->second.offset);
        return PostingLists{
            read_posting_list(postings_in), read_posting_list(postings_in)
        };
    }

    std::optional<DocumentTokens> get_document_tokens(int docid) {
        if (docid < 0 || docid >= (int)document_token_ranges.size())
            return std::nullopt;

        const auto &r = document_token_ranges[docid];
        document_tokens_in.seekg(r.offset);

        return DocumentTokens{
            read_tokens(document_tokens_in), read_tokens(document_tokens_in)
        };
    }

    std::optional<Document> get_document(int docid) {
        if (docid < 0 || docid >= (int)document_ranges.size())
            return std::nullopt;

        const auto &r = document_ranges[docid];
        documents_in.seekg(r.offset);

        return Document{
            read_string(documents_in),
            read_string(documents_in),
            read_string(documents_in),
            read_string(documents_in)
        };
    }
};


int main(int argc, char* argv[]) {
    using clock = std::chrono::steady_clock;
    using ms = std::chrono::milliseconds;

    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <index directory> <token>" << "\n";
        return 1;
    }

    std::string index_dir = argv[1];
    std::string token = argv[2];

    // --- Measure index creation ---
    auto t_index_start = clock::now();
    InvertedIndex index(index_dir);
    auto t_index_end = clock::now();

    // --- Measure query serving ---
    auto t_query_start = clock::now();

    auto postings_opt = index.get_postings(token);

    if (postings_opt) {
        PostingLists& postings = *postings_opt;
        for (auto& [docid, positions] : postings.title) {
            auto doc_opt = index.get_document(docid);
            if (doc_opt) {
                Document& doc = *doc_opt;
                std::cout << doc.title << "\n";
            }
        }
        for (auto& [docid, positions] : postings.body) {
            auto doc_opt = index.get_document(docid);
            if (doc_opt) {
                Document& doc = *doc_opt;
                std::cout << doc.title << "\n";
            }
        }
    } else {
        std::cout << "Token not in index.\n";
    }

    auto t_query_end = clock::now();

    // --- Print results ---
    auto index_time = std::chrono::duration_cast<ms>(t_index_end - t_index_start).count();
    auto query_time = std::chrono::duration_cast<ms>(t_query_end - t_query_start).count();

    std::cout << "\n=== Timing ===\n";
    std::cout << "Index creation: " << index_time << " ms\n";
    std::cout << "Query serving:  " << query_time << " ms\n";

    return 0;
}
