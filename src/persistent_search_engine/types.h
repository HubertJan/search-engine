#pragma once
#include <string>
#include <cstdint>

struct TokenTriple {
    std::string stemmed;
    uint64_t start;
    uint64_t end;
};
