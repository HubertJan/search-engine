#pragma once

#include <set>
#include <string>
#include <vector>

#include "../common/types.h"
#include "../tokenizer/tokenizer.h"

using namespace std;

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
        const vector<string> &queries,
        size_t window_size = 250,
        const string &highlight_start = "[bold yellow]",
        const string &highlight_end = "[/bold yellow]"
    );

    string get_highlighted_snippet(
        const string &input, const vector<StemmedToken> &input_tokens
    );

  private:
    Tokenizer tokenizer;
    size_t window_size;
    string highlight_start;
    string highlight_end;
    vector<vector<string>> stemmed_queries;

    pair<string, vector<StemmedToken>>
    get_snippet(const string &input, const vector<StemmedToken> &input_tokens);

    vector<size_t>
    find_query_matches(const vector<StemmedToken> &tokens, const vector<string> &query);

    WindowRanking
    rank_window(const string &window, const vector<StemmedToken> &window_tokens);

    string
    highlight_string(const string &input, const vector<StemmedToken> &input_tokens);
};
