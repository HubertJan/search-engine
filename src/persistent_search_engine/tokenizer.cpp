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
using namespace lucene::util;
using namespace lucene::analysis;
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
        
        vector<string> tokenize(const string& text) {
            vector<string> tokens;
            tokens.reserve(32);

            std::wstring wtext;
            wtext.reserve(text.size());
            for (unsigned char c : text)
                wtext.push_back((wchar_t)c);
            StringReader reader(wtext.c_str(), (int32_t)wtext.size());

            TokenStream* tokenStream =
                analyzer.reusableTokenStream(NULL, &reader);

            tokenStream->reset();   // reset before reuse

            // Temporary buffer reused for each token
            std::string tmp;

            Token token;
            while (tokenStream->next(&token)) {
                const TCHAR* tbuf = token.termBuffer();
                size_t tlen       = token.termLength();

                // Convert UTF-16 (TCHAR*) → UTF-8 string
                std::wstring wtoken(tbuf, tlen);
                std::string utf8token;

                // Simple conversion for ASCII-only input:
                

                std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> convert;
                utf8token = convert.to_bytes(wtoken);

                // Now stem
                const sb_symbol* stem = sb_stemmer_stem(
                    stemmer,
                    reinterpret_cast<const sb_symbol*>(utf8token.data()),
                    utf8token.size());

                if (stem)
                    tokens.emplace_back(reinterpret_cast<const char*>(stem));
                else
                    tokens.emplace_back(utf8token);
            }

            tokenStream->close(); // this is all you need

            return tokens;
        }




    private:
        static basic_string<TCHAR> to_wstring(const string& s) {
            return basic_string<TCHAR>(s.begin(), s.end());
        }

        static inline string to_utf8(const TCHAR* t, size_t len) {
            return string(t, t + len);
        }
};
