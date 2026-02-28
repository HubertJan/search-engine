#include <algorithm>
#include <filesystem>
#include <unordered_set>

#include "inverted_index.h"

using namespace std;
using filesystem::path;

InvertedIndex::InvertedIndex(const string &index_dir) : base_dir(index_dir) {
    load_token_index(tiered_token_indices);
    load_document_index(document_ranges);

    for (const auto &dir : get_tier_dirs(index_dir)) {
        postings_in.emplace_back(dir / "postings.bin", ios::binary);
    }
    documents_in.open(base_dir / "documents.bin", ios::binary);

    if (postings_in.empty() || !documents_in)
        throw runtime_error("Cannot open one or more binary data files");
}

size_t InvertedIndex::num_tiers() const {
    return tiered_token_indices.size();
}

size_t InvertedIndex::num_documents() const {
    return document_ranges.size();
}

size_t InvertedIndex::vocab_size() const {
    unordered_set<string> result;
    for (const auto &idx : tiered_token_indices) {
        const char *ptr = idx.buf.data();
        const char *end = ptr + idx.buf.size();
        string current;
        uint32_t ordinal = 0;
        size_t restart_i = 0;

        while (ordinal < idx.N && ptr + 2 <= end) {
            if (restart_i < idx.restarts.size() &&
                ordinal == idx.restarts[restart_i].value_index) {
                current = idx.restarts[restart_i].full_string;
                restart_i++;
                ptr += 2 + static_cast<uint8_t>(*(ptr + 1));
            } else {
                uint8_t prefix_len = static_cast<uint8_t>(*ptr++);
                uint8_t suffix_len = static_cast<uint8_t>(*ptr++);
                current.resize(prefix_len);
                current.append(ptr, suffix_len);
                ptr += suffix_len;
            }
            result.insert(current);
            ordinal++;
        }
    }
    return result.size();
}

size_t InvertedIndex::get_vocab_size(const int tier) const {
    return tiered_token_indices[tier].N;
}

bool InvertedIndex::contains(const string &token, const int tier) const {
    if (tier >= 0)
        return lookup_token(tiered_token_indices[tier], token).has_value();

    for (const auto &idx : tiered_token_indices) {
        if (lookup_token(idx, token).has_value())
            return true;
    }
    return false;
}

optional<PostingLists> InvertedIndex::get_postings(const string &token, const int tier) {
    auto range = lookup_token(tiered_token_indices[tier], token);
    if (!range.has_value())
        return PostingLists();

    postings_in[tier].seekg(range->offset);

    return PostingLists{
        read_posting_list(postings_in[tier]), read_posting_list(postings_in[tier])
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

optional<ByteRange>
InvertedIndex::lookup_token(const TierTokenIndex &idx, const string &query) const {
    if (idx.restarts.empty())
        return nullopt;

    // Binary search: find the last restart with full_string <= query
    auto it = upper_bound(
        idx.restarts.begin(), idx.restarts.end(), query,
        [](const string &q, const RestartEntry &entry) {
            return q < entry.full_string;
        }
    );

    if (it == idx.restarts.begin())
        return nullopt;
    --it;

    const char *ptr = idx.buf.data() + it->buf_offset;
    const char *buf_end = idx.buf.data() + idx.buf.size();
    uint32_t ordinal = it->value_index;
    string current = it->full_string;

    // The restart entry itself corresponds to the first token of this block
    if (current == query)
        return idx.values[ordinal];

    // Skip past the restart entry's encoded bytes in the buffer
    ptr += 2 + static_cast<uint8_t>(*(idx.buf.data() + it->buf_offset + 1));
    ordinal++;

    uint32_t block_end = it->value_index + idx.K;
    if (block_end > idx.N)
        block_end = idx.N;

    while (ordinal < block_end && ptr + 2 <= buf_end) {
        uint8_t prefix_len = static_cast<uint8_t>(*ptr++);
        uint8_t suffix_len = static_cast<uint8_t>(*ptr++);
        current.resize(prefix_len);
        current.append(ptr, suffix_len);
        ptr += suffix_len;

        if (current == query)
            return idx.values[ordinal];
        if (current > query)
            return nullopt;

        ordinal++;
    }

    return nullopt;
}

void InvertedIndex::load_token_index(vector<TierTokenIndex> &tiered_token_indices) {
    const auto tier_dirs = get_tier_dirs(base_dir);

    tiered_token_indices.clear();
    tiered_token_indices.reserve(tier_dirs.size());

    for (const auto &dir : tier_dirs) {
        ifstream in(dir / "tokens.idx", std::ios::binary);
        if (!in)
            throw runtime_error("Cannot open " + (dir / "tokens.idx").string());

        auto &idx = tiered_token_indices.emplace_back();

        in.read(reinterpret_cast<char *>(&idx.N), sizeof(idx.N));
        in.read(reinterpret_cast<char *>(&idx.K), sizeof(idx.K));
        uint32_t R;
        in.read(reinterpret_cast<char *>(&R), sizeof(R));

        idx.restarts.resize(R);
        for (uint32_t i = 0; i < R; ++i) {
            in.read(reinterpret_cast<char *>(&idx.restarts[i].buf_offset),
                    sizeof(idx.restarts[i].buf_offset));
            in.read(reinterpret_cast<char *>(&idx.restarts[i].value_index),
                    sizeof(idx.restarts[i].value_index));
            uint16_t str_len;
            in.read(reinterpret_cast<char *>(&str_len), sizeof(str_len));
            idx.restarts[i].full_string.resize(str_len);
            in.read(idx.restarts[i].full_string.data(), str_len);
        }

        uint64_t buf_size;
        in.read(reinterpret_cast<char *>(&buf_size), sizeof(buf_size));
        idx.buf.resize(buf_size);
        if (buf_size)
            in.read(idx.buf.data(), static_cast<streamsize>(buf_size));

        idx.values.resize(idx.N);
        if (idx.N)
            in.read(reinterpret_cast<char *>(idx.values.data()),
                    idx.N * sizeof(ByteRange));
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
