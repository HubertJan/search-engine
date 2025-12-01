#include <fstream>
#include <iostream>
#include <libstemmer.h>
#include <string>
#include <vector>
#include <locale>
#include <codecvt>

#include <CLucene.h>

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

        wstring wtext;
        wtext.reserve(text.size());
        for (unsigned char c : text)
            wtext.push_back((wchar_t)c);

        StringReader reader(wtext.c_str(), (int32_t)wtext.size());
        TokenStream* tokenStream = analyzer.reusableTokenStream(NULL, &reader);

        tokenStream->reset(); // reset before reuse
        Token token;

        while (tokenStream->next(&token)) {
            const TCHAR* tbuf = token.termBuffer();
            size_t tlen = token.termLength();

            wstring wtoken(tbuf, tlen);
            wstring_convert<codecvt_utf8_utf16<wchar_t>> convert;
            string utf8token = convert.to_bytes(wtoken);

            string original = text.substr(token.startOffset(),
                                        token.endOffset() - token.startOffset());

            string stemmed;
            const sb_symbol* stem = sb_stemmer_stem(
                stemmer,
                reinterpret_cast<const sb_symbol*>(utf8token.data()),
                utf8token.size()
            );

            if (stem)
                stemmed = reinterpret_cast<const char*>(stem);
            else
                stemmed = utf8token;

            tokens.emplace_back(original, stemmed);
        }

        tokenStream->close();
        return tokens;
    }
};
