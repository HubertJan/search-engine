#ifndef SNIPPETER_H
#define SNIPPETER_H

#include <string>
#include <vector>
#include <set>

#include "../common/types.h"
#include "../tokenizer/tokenizer.h"

struct WindowRanking {
    int query_occurrences;
    int length;
    bool sentence_start;
    int asymmetry;

    bool operator<(const WindowRanking &other) const;
};

class Snippeter {
public:
    Snippeter(
        const std::vector<std::string> &queries,
        size_t window_size = 250,
        const std::string &highlight_start = "[bold yellow]",
        const std::string &highlight_end = "[/bold yellow]"
    );

    std::string get_highlighted_title(const Document &doc);
    std::string get_highlighted_snippet(const Document &doc);

private:
    Tokenizer tokenizer;
    size_t window_size;
    std::string highlight_start;
    std::string highlight_end;
    std::vector<std::vector<std::string>> stemmed_queries;

    std::pair<std::string, std::vector<StemmedToken>>
    get_snippet(const std::string &body,
                const std::vector<StemmedToken> &body_tokens);

    std::vector<std::vector<StemmedToken>>
    get_body_windows(const std::vector<StemmedToken> &body_tokens);

    std::vector<size_t>
    find_query_matches(const std::vector<StemmedToken> &tokens,
                       const std::vector<std::string> &query);

    WindowRanking
    rank_window(const std::string &body,
                const std::vector<StemmedToken> &window_tokens);

    std::string
    highlight_string(const std::string &input,
                     const std::vector<StemmedToken> &input_tokens);
};

#endif
