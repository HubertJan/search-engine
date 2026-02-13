#pragma once

#include <libstemmer.h>
#include <string>
#include <vector>

#include "../common/types.h"

using namespace std;

class Tokenizer {
  public:
    Tokenizer();
    ~Tokenizer();

    vector<StemmedToken> tokenize(const string &input) const;

  private:
    sb_stemmer *stemmer;

    void removeNonAlnumAndLowercase(string &str) const;
    bool isAscii(unsigned char c) const;
    bool isTokenSeparator(unsigned char c) const;
};
