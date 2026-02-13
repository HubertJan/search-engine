#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/types.h"

using namespace std;

class InvertedIndex {
  public:
    explicit InvertedIndex(const string &index_dir);

    size_t document_count() const;

    optional<PostingLists> get_postings(const string &token);
    optional<DocumentTokens> get_document_tokens(int docid);
    optional<Document> get_document(int docid);

  private:
    using path = filesystem::path;

    path base_dir;

    unordered_map<string, ByteRange> token_ranges;
    vector<ByteRange> document_token_ranges;
    vector<ByteRange> document_ranges;

    ifstream postings_in;
    ifstream document_tokens_in;
    ifstream documents_in;

    // Index loading
    void load_token_index();
    void load_index(const string &filename, vector<ByteRange> &ranges);

    // Binary readers
    vector<int32_t> read_int_vector(istream &in, size_t count);
    unordered_map<int, vector<int>> read_posting_list(ifstream &in);
    string read_string(ifstream &in);
    vector<StemmedToken> read_tokens(ifstream &in);
};
