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
using path = std::filesystem::path;

class InvertedIndex {
  public:
    InvertedIndex(const string &index_dir);

    size_t num_documents() const;
    size_t vocab_size() const;
    bool contains(const string &token) const;

    optional<PostingLists> get_postings(const string &token);
    optional<Document> get_document(int docid);

  private:
    path base_dir;

    unordered_map<string, ByteRange> token_ranges;
    vector<ByteRange> document_ranges;

    ifstream postings_in;
    ifstream documents_in;

    void load_token_index();
    void load_index(const string &filename, vector<ByteRange> &ranges);

    vector<int32_t> read_int_vector(istream &in, size_t count);
    unordered_map<int, vector<int>> read_posting_list(ifstream &in);
    string read_string(ifstream &in);
    vector<StemmedToken> read_tokens(ifstream &in);
};
