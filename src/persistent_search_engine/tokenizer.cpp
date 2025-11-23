#include <CLucene.h>
#include <libstemmer.h>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>

using namespace std;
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
                const TCHAR* term = token.termBuffer();
                string utf8 = this->to_utf8(term);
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
        static wstring to_wstring(const string& str) {
            wstring ws;
            ws.reserve(str.size());
        
            for (size_t i = 0; i < str.size(); ++i)
                ws.push_back((unsigned char)str[i]);
        
            return ws;
        }

        static string to_utf8(const TCHAR* ws) {
            string result;
            while (*ws)
                result.push_back((char)*ws++);
            return result;
        }
};
