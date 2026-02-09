#pragma once
#include <string>

struct StemmedToken {
    std::string stemmed;
    std::size_t start;
    std::size_t end;
};
