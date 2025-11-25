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
            wstring wtext = this->to_wstring(text);
            Reader* reader = new StringReader(wtext.c_str(), (int32_t)wtext.size());
            TokenStream* tokenStream = this->analyzer.tokenStream(NULL, reader);
            
            Token token;
            while (tokenStream->next(&token)) {
                const TCHAR* buf = token.termBuffer();
                size_t len = token.termLength();
                std::string utf8 = to_utf8(buf, len);
                const sb_symbol* stem = sb_stemmer_stem(this->stemmer, (const sb_symbol*)utf8.c_str(), utf8.size());
                string final = stem ? string((const char*)stem) : utf8;
                tokens.push_back(final);
            }

            tokenStream->close();
            _CLDELETE(tokenStream);
            _CLDELETE(reader);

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
