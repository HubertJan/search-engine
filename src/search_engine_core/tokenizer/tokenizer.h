#pragma once

#include <libstemmer.h>
#include <string>
#include <vector>

#include "../common/types.h"

class Tokenizer {
  public:
    Tokenizer();
    ~Tokenizer();

    std::vector<StemmedToken> tokenize(const std::string &input) const;

  private:
    sb_stemmer *stemmer;

    void removeNonAlnumAndLowercase(std::string &str) const;
    bool isAscii(unsigned char c) const;
    bool isTokenSeparator(unsigned char c) const;
};
