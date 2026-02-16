#include <cctype>
#include <stdexcept>
#include <unordered_set>

#include "tokenizer.h"

using namespace std;

const unordered_set<string> STOPWORDS = {
    "a",    "an",   "and",  "are",  "as",   "at",    "be",   "but",   "by",
    "for",  "if",   "in",   "into", "is",   "it",    "no",   "not",   "of",
    "on",   "or",   "such", "that", "the",  "their", "then", "there", "these",
    "they", "this", "to",   "was",  "will", "with"
};

const unordered_set<char> SUPPORTED_CHARS = {'_', '-', '+'};

Tokenizer::Tokenizer() {
    stemmer = sb_stemmer_new("english", nullptr);
    if (!stemmer) {
        throw runtime_error("Failed to initialize Snowball stemmer");
    }
}

Tokenizer::~Tokenizer() {
    sb_stemmer_delete(stemmer);
}

vector<StemmedToken> Tokenizer::tokenize(const string &input) const {
    const size_t input_length = input.size();
    vector<StemmedToken> tokens;

    size_t i = 0;
    while (i < input_length) {
        while (i < input_length && isTokenSeparator(input[i]))
            i++;
        const size_t start = i;

        while (i < input_length && !isTokenSeparator(input[i]))
            i++;
        const size_t end = i;

        if (start == end)
            continue;

        string token = input.substr(start, end - start);
        removeNonAlnumAndLowercase(token);

        if (token.empty())
            continue;
        if (STOPWORDS.contains(token))
            continue;

        const sb_symbol *stemmed = sb_stemmer_stem(
            stemmer, reinterpret_cast<const sb_symbol *>(token.data()), token.size()
        );
        if (!stemmed || sb_stemmer_length(stemmer) == 0)
            continue;

        tokens.push_back(
            {string(reinterpret_cast<const char *>(stemmed), sb_stemmer_length(stemmer)),
             start,
             end}
        );
    }

    return tokens;
}

void Tokenizer::removeNonAlnumAndLowercase(string &str) const {
    size_t dst = 0;
    for (unsigned char c : str) {
        if (isalnum(c)) {
            str[dst++] = tolower(c);
        }
    }
    str.resize(dst);
}

bool Tokenizer::isAscii(unsigned char c) const {
    return c < 128;
}

bool Tokenizer::isTokenSeparator(unsigned char c) const {
    if (c >= '0' && c <= '9')
        return false;
    if (c >= 'a' && c <= 'z')
        return false;
    if (c >= 'A' && c <= 'Z')
        return false;
    if (SUPPORTED_CHARS.count(c))
        return false;
    return true;
}
