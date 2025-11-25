#include <CLucene.h>
#include <libstemmer.h>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>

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
            tokens.reserve(32); // avoid reallocations for small texts

            // --- Fast wchar conversion (ASCII-safe) ---
            std::wstring wtext;
            wtext.reserve(text.size());
            for (unsigned char c : text)
                wtext.push_back((wchar_t)c);

            // --- Reusable Reader & TokenStream ---
            StringReader reader(wtext.c_str(), (int32_t)wtext.size());

            TokenStream* tokenStream =
                analyzer.reusableTokenStream(NULL, &reader);

            tokenStream->reset();   // reset before reuse

            // Temporary buffer reused for each token
            std::string tmp;

            Token token;
            while (tokenStream->next(&token)) {
                const char* buf =
                    reinterpret_cast<const char*>(token.termBuffer());
                const size_t len = token.termLength();

                tmp.assign(buf, len);

                // --- Stem using libstemmer ---
                const sb_symbol* stem = sb_stemmer_stem(
                    stemmer,
                    reinterpret_cast<const sb_symbol*>(tmp.data()),
                    tmp.size()
                );

                if (stem) {
                    tokens.emplace_back(reinterpret_cast<const char*>(stem));
                } else {
                    tokens.emplace_back(tmp); // fallback
                }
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
