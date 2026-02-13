#include <algorithm>
#include <cmath>
#include <memory>

#include "../tokenizer/tokenizer.h"
#include "snippeter.h"

using namespace std;

bool WindowRanking::operator<(const WindowRanking &other) const {
    if (query_occurrences != other.query_occurrences)
        return query_occurrences < other.query_occurrences;
    if (length != other.length)
        return length < other.length;
    if (sentence_start != other.sentence_start)
        return sentence_start < other.sentence_start;
    return asymmetry > other.asymmetry;
}

Snippeter::Snippeter(
    const vector<string> &queries,
    size_t window_size,
    const string &highlight_start,
    const string &highlight_end
)
    : window_size(window_size), highlight_start(highlight_start),
      highlight_end(highlight_end) {

    stemmed_queries.reserve(queries.size());

    for (const auto &query : queries) {
        vector<string> stemmed_query;
        for (const auto &token : tokenizer.tokenize(query))
            stemmed_query.push_back(token.stemmed);
        stemmed_queries.emplace_back(move(stemmed_query));
    }
}

string Snippeter::get_highlighted_title(const Document &doc) {
    string truncated = doc.title;
    if (truncated.size() > window_size) {
        truncated.resize(window_size);
        truncated += "...";
    }
    return highlight_string(truncated, doc.title_tokens);
}

string Snippeter::get_highlighted_snippet(const Document &doc) {
    auto [snippet, tokens] = get_snippet(doc.body, doc.body_tokens);
    if (tokens.empty())
        return snippet;

    string prefix;
    if (tokens.front().start != doc.body_tokens.front().start)
        prefix = "...";

    string postfix;
    if (tokens.back().end != doc.body_tokens.back().end)
        postfix = "...";

    string highlighted = highlight_string(snippet, tokens);
    return prefix + highlighted + postfix;
}

pair<string, vector<StemmedToken>>
Snippeter::get_snippet(const string &body, const vector<StemmedToken> &body_tokens) {
    auto windows = get_body_windows(body_tokens);
    if (windows.empty())
        return {"", {}};

    const auto &best_window_tokens = *max_element(
        windows.begin(),
        windows.end(),
        [&](const vector<StemmedToken> &a, const vector<StemmedToken> &b) {
            return rank_window(body, a) < rank_window(body, b);
        }
    );

    string best_window = body.substr(
        best_window_tokens.front().start,
        best_window_tokens.back().end - best_window_tokens.front().start
    );

    return {best_window, best_window_tokens};
}

vector<vector<StemmedToken>>
Snippeter::get_body_windows(const vector<StemmedToken> &body_tokens) {
    vector<vector<StemmedToken>> windows;
    if (body_tokens.empty())
        return windows;

    if (body_tokens.back().end <= static_cast<int>(window_size)) {
        windows.push_back(body_tokens);
        return windows;
    }

    for (size_t start_idx = 0; start_idx < body_tokens.size(); ++start_idx) {
        size_t end_idx = start_idx;
        for (size_t i = start_idx + 1; i < body_tokens.size(); ++i) {
            if (body_tokens[i].end - body_tokens[start_idx].start >
                static_cast<int>(window_size))
                break;
            end_idx = i;
        }
        windows.emplace_back(
            body_tokens.begin() + start_idx, body_tokens.begin() + end_idx + 1
        );
    }

    return windows;
}

vector<size_t> Snippeter::find_query_matches(
    const vector<StemmedToken> &tokens, const vector<string> &query
) {
    vector<size_t> indices;
    size_t q_len = query.size();
    if (q_len == 0 || q_len > tokens.size())
        return indices;

    for (size_t i = 0; i <= tokens.size() - q_len; ++i) {
        bool match = true;
        for (size_t j = 0; j < q_len; ++j) {
            if (tokens[i + j].stemmed != query[j]) {
                match = false;
                break;
            }
        }
        if (match)
            indices.push_back(i);
    }

    return indices;
}

WindowRanking
Snippeter::rank_window(const string &body, const vector<StemmedToken> &window_tokens) {
    int window_start = window_tokens.front().start;
    int window_end = window_tokens.back().end;
    int window_len = window_end - window_start;

    int occurrences = 0;
    vector<int> first_positions;
    vector<int> last_positions;

    for (const auto &query : stemmed_queries) {
        auto indices = find_query_matches(window_tokens, query);
        if (!indices.empty()) {
            int first = window_tokens[indices.front()].start;
            int last = window_tokens[indices.back() + query.size() - 1].end;
            first_positions.push_back(first);
            last_positions.push_back(last);
            occurrences += indices.size();
        }
    }

    bool sentence_start = false;
    if (window_start == 0) {
        sentence_start = true;
    } else if (window_start >= 2) {
        string prefix = body.substr(window_start - 2, 2);
        sentence_start = prefix.find_first_of(".?!:-") != string::npos;
    }

    int asymmetry = window_size;
    if (!first_positions.empty()) {
        int left_gap =
            *min_element(first_positions.begin(), first_positions.end()) - window_start;
        int right_gap =
            window_end - *max_element(last_positions.begin(), last_positions.end());
        asymmetry = abs(left_gap - right_gap);
    }

    return WindowRanking{occurrences, window_len, sentence_start, asymmetry};
}

string Snippeter::highlight_string(
    const string &input, const vector<StemmedToken> &input_tokens
) {
    if (input_tokens.empty())
        return input;

    int offset = input_tokens.front().start;
    set<const StemmedToken *> highlight_tokens;

    for (const auto &query : stemmed_queries) {
        auto indices = find_query_matches(input_tokens, query);
        for (size_t i : indices) {
            for (size_t j = 0; j < query.size(); ++j)
                highlight_tokens.insert(&input_tokens[i + j]);
        }
    }

    string result = input;
    vector<const StemmedToken *> sorted_tokens(
        highlight_tokens.begin(), highlight_tokens.end()
    );

    sort(
        sorted_tokens.begin(),
        sorted_tokens.end(),
        [](const StemmedToken *a, const StemmedToken *b) { return a->start > b->start; }
    );

    for (const StemmedToken *token : sorted_tokens) {
        result.insert(token->end - offset, highlight_end);
        result.insert(token->start - offset, highlight_start);
    }

    return result;
}
