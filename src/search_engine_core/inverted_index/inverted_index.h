#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/types.h"

class InvertedIndex {
public:
    explicit InvertedIndex(const std::string& index_dir);

    size_t document_count() const;

    std::optional<PostingLists> get_postings(const std::string& token);
    std::optional<DocumentTokens> get_document_tokens(int docid);
    std::optional<Document> get_document(int docid);

private:
    using path = std::filesystem::path;

    path base_dir;

    std::unordered_map<std::string, ByteRange> token_ranges;
    std::vector<ByteRange> document_token_ranges;
    std::vector<ByteRange> document_ranges;

    std::ifstream postings_in;
    std::ifstream document_tokens_in;
    std::ifstream documents_in;

    // Index loading
    void load_token_index();
    void load_index(const std::string& filename, std::vector<ByteRange>& ranges);

    // Binary readers
    std::vector<int32_t> read_int_vector(std::istream& in, size_t count);
    std::unordered_map<int, std::vector<int>> read_posting_list(std::ifstream& in);
    std::string read_string(std::ifstream& in);
    std::vector<StemmedToken> read_tokens(std::ifstream& in);
};
