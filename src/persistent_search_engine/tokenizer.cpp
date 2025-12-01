#include <CLucene.h>
#include <libstemmer.h>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
#include <locale>
#include <codecvt>

using namespace std;
using namespace lucene::util;
using namespace lucene::analysis;
using namespace lucene::analysis::standard;

class SETokenizer {
public:
    sb_stemmer* stemmer;
    StandardAnalyzer analyzer;

    SETokenizer() {
        this->stemmer = sb_stemmer_new("english", NULL);
    };

    ~SETokenizer() {
        sb_stemmer_delete(this->stemmer);
    }

    vector<pair<string, string>> tokenize(const string& text) {
        vector<pair<string, string>> tokens;
        tokens.reserve(32);

        std::basic_string<TCHAR> wtext;
        wtext.reserve(text.size());
        for (unsigned char c : text)
            wtext.push_back((TCHAR)c);

        StringReader reader(wtext.c_str(), (int32_t)wtext.size());

        TokenStream* tokenStream = analyzer.reusableTokenStream(NULL, &reader);
        tokenStream->reset();

        Token token;
        while (tokenStream->next(&token)) {
            const TCHAR* tbuf = token.termBuffer();
            const size_t tlen = token.termLength();
            string utf8token = tchar_to_utf8(tbuf, tlen);

            size_t start = (size_t)token.startOffset();
            size_t end = (size_t)token.endOffset();
            string original;
            if (start <= text.size() && end <= text.size() && end >= start) {
                original = text.substr(start, end - start);
            } else {
                original = utf8token;
            }

            const sb_symbol* stem = sb_stemmer_stem(
                stemmer,
                reinterpret_cast<const sb_symbol*>(utf8token.data()),
                utf8token.size()
            );

            string stemmed;
            if (stem)
                stemmed = reinterpret_cast<const char*>(stem);
            else
                stemmed = utf8token;

            tokens.emplace_back(std::move(original), std::move(stemmed));
        }

        tokenStream->close();
        return tokens;
    }

private:
    static inline string tchar_to_utf8(const TCHAR* t, size_t len) {
        if (sizeof(TCHAR) == sizeof(char)) {
            return string(reinterpret_cast<const char*>(t), reinterpret_cast<const char*>(t) + len);
        } else {
            wstring w(t, t + len);
            std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
            return conv.to_bytes(w);
        }
    }
};
