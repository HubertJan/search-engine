#include <cctype>
#include <libstemmer.h>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "types.h"

const std::unordered_set<std::string> STOPWORDS = {
    "a",    "an",   "and",  "are",  "as",   "at",    "be",   "but",   "by",
    "for",  "if",   "in",   "into", "is",   "it",    "no",   "not",   "of",
    "on",   "or",   "such", "that", "the",  "their", "then", "there", "these",
    "they", "this", "to",   "was",  "will", "with"
};

const std::unordered_set<char> SUPPORTED_CHARS = {'_', '-', '+'};

class SETokenizer {
  public:
    SETokenizer() {
        stemmer = sb_stemmer_new("english", nullptr);
        if (!stemmer) {
            throw std::runtime_error("Failed to initialize Snowball stemmer");
        }
    }

    ~SETokenizer() {
        sb_stemmer_delete(stemmer);
    }

    std::vector<StemmedToken> tokenize(const std::string &input) const {
        const std::string text = strip_non_ascii(input);
        const size_t input_length = text.size();
        std::vector<StemmedToken> tokens;

        size_t i = 0;
        while (i < input_length) {
            // Find word start
            while (i < input_length && isTokenSeparator(text[i]))
                i++;
            const size_t start = i;

            // Find word end
            while (i < input_length && !isTokenSeparator(text[i]))
                i++;
            const size_t end = i;

            if (start == end)
                continue;

            // Extract and normalize word
            std::string token = text.substr(start, end - start);
            removeNonAlnumAndLowercase(token);

            // Remove stopwords
            if (token.empty())
                continue;
            if (STOPWORDS.find(token) != STOPWORDS.end())
                continue;

            // Stem the token
            const sb_symbol *stemmed = sb_stemmer_stem(
                stemmer,
                reinterpret_cast<const sb_symbol *>(token.data()),
                token.size()
            );
            if (!stemmed || sb_stemmer_length(stemmer) == 0)
                continue;

            tokens.push_back(
                {std::string(
                     reinterpret_cast<const char *>(stemmed),
                     sb_stemmer_length(stemmer)
                 ),
                 start,
                 end}
            );
        }

        return tokens;
    }

  private:
    sb_stemmer *stemmer;

    void removeNonAlnumAndLowercase(std::string &str) const {
        size_t dst = 0;
        for (unsigned char c : str) {
            if (std::isalnum(c)) {
                str[dst++] = std::tolower(c);
            }
        }
        str.resize(dst);
    }

    bool isAscii(unsigned char c) const {
        return c < 128;
    }

    bool isTokenSeparator(unsigned char c) const {
        if (std::isalnum(c))
            return false;
        if (SUPPORTED_CHARS.count(c))
            return false;
        return true;
    }

    std::string strip_non_ascii(const std::string &input) const {
        std::string out;
        out.reserve(input.size());

        for (size_t i = 0; i < input.size();) {
            unsigned char c = input[i];

            if (isAscii(c)) {
                out.push_back(c);
                i++;
            } else {
                size_t char_len = 1;
                if ((c & 0xE0) == 0xC0)
                    char_len = 2;
                else if ((c & 0xF0) == 0xE0)
                    char_len = 3;
                else if ((c & 0xF8) == 0xF0)
                    char_len = 4;
                out.push_back(' ');
                i += char_len;
            }
        }

        return out;
    }
};
