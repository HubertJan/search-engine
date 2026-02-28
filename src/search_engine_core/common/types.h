#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

enum class DocumentField { TITLE, BODY };

struct ByteRange {
    uint64_t offset;
    uint64_t length;
};

struct StemmedToken {
    string stemmed;
    size_t start;
    size_t end;
};

struct PostingLists {
    unordered_map<int, vector<int>> title;
    unordered_map<int, vector<int>> body;
};

struct RestartEntry {
    uint32_t buf_offset;
    uint32_t value_index;
    string full_string;
};

struct TierTokenIndex {
    uint32_t N;
    uint32_t K;
    vector<RestartEntry> restarts;
    vector<char> buf;
    vector<ByteRange> values;
};

struct Document {
    string id;
    string url;
    string title;
    string body;
    vector<StemmedToken> title_tokens;
    vector<StemmedToken> body_tokens;

    Document(
        const string &id,
        const string &url,
        const string &title,
        const string &body,
        const vector<StemmedToken> &title_tokens,
        const vector<StemmedToken> &body_tokens
    )
        : id(id), url(url), title(title), body(body), title_tokens(title_tokens),
          body_tokens(body_tokens) {
    }
};
