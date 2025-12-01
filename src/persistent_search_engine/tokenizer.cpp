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
        stemmer = sb_stemmer_new("english", NULL);
    }

    ~SETokenizer() {
        sb_stemmer_delete(stemmer);
    }

    vector<string> tokenize(const string& text) {
        vector<string> tokens;
        tokens.reserve(32);

        basic_string<TCHAR> wtext;
        wtext.reserve(text.size());
        for (unsigned char c : text)
            wtext.push_back((TCHAR)c);

        StringReader reader(wtext.c_str(), (int32_t)wtext.size());
        TokenStream* tokenStream = analyzer.reusableTokenStream(NULL, &reader);
        tokenStream->reset();

        Token token;
        string utf8token;
        utf8token.reserve(32);

        while (tokenStream->next(&token)) {
            const TCHAR* tbuf = token.termBuffer();
            const size_t tlen = token.termLength();

            utf8token = tchar_to_utf8(tbuf, tlen);
            const sb_symbol* stem = sb_stemmer_stem(
                stemmer,
                reinterpret_cast<const sb_symbol*>(utf8token.data()),
                utf8token.size()
            );

            if (stem) {
                tokens.emplace_back(reinterpret_cast<const char*>(stem));
            } else {
                tokens.emplace_back(utf8token);
            }
        }

        tokenStream->close();
        return tokens;
    }

private:
    static inline string tchar_to_utf8(const TCHAR* t, size_t len) {
        if (sizeof(TCHAR) == 1) {
            // narrow build — direct copy
            return string(reinterpret_cast<const char*>(t), len);
        }

        bool all_ascii = true;
        for (size_t i = 0; i < len; ++i) {
            if (t[i] > 0x7F) { all_ascii = false; break; }
        }
        if (all_ascii) {
            string s;
            s.resize(len);
            for (size_t i = 0; i < len; ++i) s[i] = static_cast<char>(t[i]);
            return s;
        }

        std::wstring w(t, t + len);
        std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
        return conv.to_bytes(w);
    }
};
