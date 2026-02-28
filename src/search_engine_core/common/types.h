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

struct FeatureDocument {
    string url;
    vector<StemmedToken> title_tokens;
    vector<StemmedToken> body_tokens;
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
