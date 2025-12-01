#include <CLucene.h>
#include <CLucene.h>
#include <libstemmer.h>
#include <fstream>
#include <vector>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
#include <iostream>
#include <locale>
#include <codecvt>

#include "types.h"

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

    vector<TokenTriple> tokenize(const string& text) {
        vector<TokenTriple> tokens;
        tokens.reserve(32);

        std::basic_string<TCHAR> wtext;

        // ==================
        // THE FIX
        // ==================
        if (sizeof(TCHAR) == sizeof(char)) {
            // TCHAR is char, assume CLucene is in UTF-8 mode.
            // Just copy the string.
            wtext = reinterpret_cast<const TCHAR*>(text.c_str());
        } else {
            // TCHAR is wchar_t. We MUST convert UTF-8 string to wstring correctly.
            try {
                std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> conv;
                wtext = conv.from_bytes(text);
            } catch (const std::range_error& e) {
                // Handle a potentially invalid UTF-8 input string
                std::cerr << "UTF-8 conversion error: " << e.what() << std::endl;
                // You might want to return here or use a fallback
                // For this example, we'll just use an empty string.
                wtext = L""; 
            }
        }
        // ==================
        // END OF FIX
        // ==================


        StringReader reader(wtext.c_str(), (int32_t)wtext.size());
        TokenStream* tokenStream = analyzer.reusableTokenStream(NULL, &reader);
        tokenStream->reset();

        Token token;
        while (tokenStream->next(&token)) {
            int start = token.startOffset();
            int end   = token.endOffset();

            // Convert the token to UTF-8
            const TCHAR* tbuf = token.termBuffer();
            size_t tlen       = token.termLength();
            string utf8token  = tchar_to_utf8(tbuf, tlen);
            
            const sb_symbol* stem = sb_stemmer_stem(
                stemmer,
                reinterpret_cast<const sb_symbol*>(utf8token.data()),
                utf8token.size()
            );

            string stemmed = stem
                ? reinterpret_cast<const char*>(stem)
                : utf8token;

            tokens.push_back({ std::move(stemmed), static_cast<uint64_t>(start), static_cast<uint64_t>(end) });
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
