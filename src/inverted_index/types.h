#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

enum class DocumentField { TITLE, BODY };

struct ByteRange {
    uint64_t offset;
    uint64_t length;
};

struct StemmedToken {
    std::string stemmed;
    std::size_t start;
    std::size_t end;
};

struct PostingLists {
    std::unordered_map<int, std::vector<int>> title;
    std::unordered_map<int, std::vector<int>> body;
};

struct DocumentTokens {
    std::vector<StemmedToken> title_tokens;
    std::vector<StemmedToken> body_tokens;
};
struct Document {
    std::string id;
    std::string url;
    std::string title;
    std::string body;

    Document(
        const std::string &id,
        const std::string &url,
        const std::string &title,
        const std::string &body
    )
        : id(id), url(url), title(title), body(body) {
    }
};
