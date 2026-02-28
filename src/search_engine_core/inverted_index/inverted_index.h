#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../common/types.h"

using namespace std;
using path = std::filesystem::path;

class InvertedIndex {
  public:
    InvertedIndex(const string &index_dir);

    size_t num_tiers() const;
    size_t num_documents() const;
    size_t vocab_size() const;
    size_t get_vocab_size(const int tier) const;
    bool contains(const string &token, const int tier = -1) const;

    optional<PostingLists> get_postings(const string &token, const int tier);
    optional<Document> get_document(int docid);
    optional<FeatureDocument> get_document_for_features(int docid);

  private:
    path base_dir;

    vector<vector<pair<string, ByteRange>>> tiered_token_ranges;
    vector<ByteRange> document_ranges;

    vector<ifstream> postings_in;
    ifstream documents_in;

    void load_token_index(vector<vector<pair<string, ByteRange>>> &tiered_token_ranges);
    void load_document_index(vector<ByteRange> &document_ranges);

    vector<filesystem::path> get_tier_dirs(const filesystem::path &index_dir);
    vector<int32_t> read_int_vector(istream &in, size_t count);
    unordered_map<int, vector<int>> read_posting_list(ifstream &in);
    string read_string(ifstream &in);
    void skip_string(ifstream &in);
    vector<StemmedToken> read_tokens(ifstream &in);
};
