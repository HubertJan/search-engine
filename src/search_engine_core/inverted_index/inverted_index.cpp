#include <algorithm>
#include <filesystem>
#include <unordered_set>

#include "inverted_index.h"

using namespace std;
using filesystem::path;

InvertedIndex::InvertedIndex(const string &index_dir) : base_dir(index_dir) {
    load_token_index(tiered_token_ranges);
    load_document_index(document_ranges);

    for (const auto &dir : get_tier_dirs(index_dir)) {
        postings_in.emplace_back(dir / "postings.bin", ios::binary);
    }
    documents_in.open(base_dir / "documents.bin", ios::binary);

    if (postings_in.empty() || !documents_in)
        throw runtime_error("Cannot open one or more binary data files");
}

size_t InvertedIndex::num_tiers() const {
    return tiered_token_ranges.size();
}

size_t InvertedIndex::num_documents() const {
    return document_ranges.size();
}

size_t InvertedIndex::vocab_size() const {
    unordered_set<string> result;
    for (const auto &token_ranges : tiered_token_ranges) {
        for (const auto &[key, value] : token_ranges) {
            result.insert(key);
        }
    }
    return result.size();
}

size_t InvertedIndex::get_vocab_size(const int tier) const {
    return tiered_token_ranges[tier].size();
}

bool InvertedIndex::contains(const string &token, const int tier) const {
    auto token_contains = [&](const vector<pair<string, ByteRange>> &tr) {
        auto it = lower_bound(
            tr.begin(), tr.end(), token, [](const auto &entry, const string &t) {
                return entry.first < t;
            }
        );
        return it != tr.end() && it->first == token;
    };

    if (tier >= 0)
        return token_contains(tiered_token_ranges[tier]);

    for (const auto &token_ranges : tiered_token_ranges) {
        if (token_contains(token_ranges))
            return true;
    }
    return false;
}

optional<PostingLists> InvertedIndex::get_postings(const string &token, const int tier) {
    const auto &tr = tiered_token_ranges[tier];
    auto it =
        lower_bound(tr.begin(), tr.end(), token, [](const auto &entry, const string &t) {
            return entry.first < t;
        });
    if (it == tr.end() || it->first != token)
        return PostingLists();

    postings_in[tier].seekg(it->second.offset);

    return PostingLists{
        read_posting_list(postings_in[tier]), read_posting_list(postings_in[tier])
    };
}

optional<FeatureDocument> InvertedIndex::get_document_for_features(int docid) {
    if (docid < 0 || docid >= static_cast<int>(document_ranges.size()))
        return nullopt;

    const auto &r = document_ranges[docid];
    documents_in.seekg(r.offset);

    skip_string(documents_in);                       // id
    string url = read_string(documents_in);          // url
    skip_string(documents_in);                       // title text
    skip_string(documents_in);                       // body text
    auto title_tokens = read_tokens(documents_in);   // title_tokens
    auto body_tokens = read_tokens(documents_in);    // body_tokens

    return FeatureDocument{
        std::move(url),
        std::move(title_tokens),
        std::move(body_tokens)
    };
}

optional<Document> InvertedIndex::get_document(int docid) {
    if (docid < 0 || docid >= static_cast<int>(document_ranges.size()))
        return nullopt;

    const auto &r = document_ranges[docid];
    documents_in.seekg(r.offset);

    return Document{
        read_string(documents_in),
        read_string(documents_in),
        read_string(documents_in),
        read_string(documents_in),
        read_tokens(documents_in),
        read_tokens(documents_in)
    };
}

vector<int32_t> InvertedIndex::read_int_vector(istream &in, size_t count) {
    vector<int32_t> vec(count);
    if (count)
        in.read(reinterpret_cast<char *>(vec.data()), count * sizeof(int32_t));
    return vec;
}

void InvertedIndex::load_token_index(
    std::vector<std::vector<std::pair<std::string, ByteRange>>> &tiered_token_ranges
) {
    const auto tier_dirs = get_tier_dirs(base_dir);

    tiered_token_ranges.clear();
    tiered_token_ranges.reserve(tier_dirs.size());

    for (const auto &dir : tier_dirs) {
        ifstream in(dir / "tokens.idx", std::ios::binary);
        if (!in)
            throw runtime_error("Cannot open " + (dir / "tokens.idx").string());

        uint32_t N;
        in.read(reinterpret_cast<char *>(&N), sizeof(N));

        auto &token_ranges = tiered_token_ranges.emplace_back();
        token_ranges.reserve(N);

        for (uint32_t i = 0; i < N; ++i) {
            uint16_t len;
            in.read(reinterpret_cast<char *>(&len), sizeof(len));

            string token(len, '\0');
            in.read(token.data(), len);

            ByteRange r;
            in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
            in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));

            token_ranges.emplace_back(std::move(token), r);
        }

        sort(token_ranges.begin(), token_ranges.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
    }
}

void InvertedIndex::load_document_index(vector<ByteRange> &document_ranges) {
    ifstream in(base_dir / "documents.idx", ios::binary);
    if (!in)
        throw runtime_error("Cannot open documents.idx");

    uint32_t count;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));
    document_ranges.resize(count);

    for (auto &r : document_ranges) {
        in.read(reinterpret_cast<char *>(&r.offset), sizeof(r.offset));
        in.read(reinterpret_cast<char *>(&r.length), sizeof(r.length));
    }
}

vector<filesystem::path> InvertedIndex::get_tier_dirs(const filesystem::path &index_dir) {
    vector<filesystem::path> result;

    for (const auto &entry : filesystem::directory_iterator(index_dir)) {
        if (!entry.is_directory())
            continue;

        auto name = entry.path().filename().string();
        if (name.rfind("tier_", 0) == 0) {
            result.push_back(entry.path());
        }
    }

    sort(
        result.begin(),
        result.end(),
        [](const filesystem::path &a, const filesystem::path &b) {
            return stoi(a.filename().string().substr(5)) <
                   stoi(b.filename().string().substr(5));
        }
    );

    return result;
}

unordered_map<int, vector<int>> InvertedIndex::read_posting_list(ifstream &in) {
    unordered_map<int, vector<int>> pl;

    int32_t doc_count;
    in.read(reinterpret_cast<char *>(&doc_count), sizeof(doc_count));

    for (int32_t i = 0; i < doc_count; ++i) {
        int32_t docid, pos_count;
        in.read(reinterpret_cast<char *>(&docid), sizeof(docid));
        in.read(reinterpret_cast<char *>(&pos_count), sizeof(pos_count));

        pl[docid] = read_int_vector(in, pos_count);
    }

    return pl;
}

void InvertedIndex::skip_string(ifstream &in) {
    uint32_t len;
    in.read(reinterpret_cast<char *>(&len), sizeof(len));
    if (len > 0)
        in.seekg(len, ios::cur);
}

string InvertedIndex::read_string(ifstream &in) {
    uint32_t len;
    in.read(reinterpret_cast<char *>(&len), sizeof(len));

    if (len == 0)
        return {};

    string s(len, '\0');
    in.read(s.data(), len);
    return s;
}

vector<StemmedToken> InvertedIndex::read_tokens(ifstream &in) {
    uint32_t count;
    in.read(reinterpret_cast<char *>(&count), sizeof(count));

    vector<StemmedToken> tokens(count);

    for (auto &t : tokens) {
        uint32_t stem_len;
        in.read(reinterpret_cast<char *>(&stem_len), sizeof(stem_len));

        t.stemmed.resize(stem_len);
        if (stem_len)
            in.read(t.stemmed.data(), stem_len);

        in.read(reinterpret_cast<char *>(&t.start), sizeof(t.start));
        in.read(reinterpret_cast<char *>(&t.end), sizeof(t.end));
    }

    return tokens;
}
