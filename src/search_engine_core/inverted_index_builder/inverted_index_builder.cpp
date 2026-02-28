#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/bm25.h"
#include "../common/progress.h"
#include "../common/types.h"
#include "../tokenizer/tokenizer.h"
#include "inverted_index_builder.h"

using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

namespace {

// K-way merge of sorted lists (docid, positions); output only docids in
// doc_ids_to_include.
vector<pair<int32_t, vector<int32_t>>> kway_merge_posting_lists(
    const vector<vector<pair<int32_t, vector<int32_t>>>> &lists,
    const set<int> &doc_ids_to_include
) {
    vector<pair<int32_t, vector<int32_t>>> out;
    if (lists.empty())
        return out;

    using HeapEntry = pair<int32_t, pair<size_t, size_t>>;
    priority_queue<HeapEntry, vector<HeapEntry>, greater<HeapEntry>> heap;

    for (size_t list_idx = 0; list_idx < lists.size(); list_idx++) {
        if (!lists[list_idx].empty()) {
            heap.push({lists[list_idx][0].first, {list_idx, 0}});
        }
    }

    while (!heap.empty()) {
        size_t list_idx = heap.top().second.first;
        size_t elem_idx = heap.top().second.second;
        heap.pop();

        const auto &entry = lists[list_idx][elem_idx];
        if (doc_ids_to_include.find(entry.first) != doc_ids_to_include.end()) {
            out.push_back(entry);
        }

        if (elem_idx + 1 < lists[list_idx].size()) {
            heap.push({lists[list_idx][elem_idx + 1].first, {list_idx, elem_idx + 1}});
        }
    }
    return out;
}

} // namespace

InvertedIndexBuilder::InvertedIndexBuilder(const string &index_dir) {
    base_dir = index_dir;
    fs::create_directories(base_dir);

    docs_out.open(base_dir / "documents.bin", ios::binary);
    if (!docs_out.is_open()) {
        cerr << "Failed to open documents.bin for writing in index dir: " << index_dir
             << "\n";
        throw runtime_error("failed to open documents.bin");
    }
}

InvertedIndexBuilder::InvertedIndexBuilder(InvertedIndexBuilder &&other) noexcept {
    token_idxs = move(other.token_idxs);
    title_postings = move(other.title_postings);
    body_postings = move(other.body_postings);
    doc_offsets = move(other.doc_offsets);
    doc_count = other.doc_count;
    base_dir = move(other.base_dir);
    docs_out = move(other.docs_out);
    // move lightweight counters
    vocab_count = other.vocab_count;
    postings_map_entries = other.postings_map_entries;
    positions_count = other.positions_count;
    doc_offsets_count = other.doc_offsets_count;
}

InvertedIndexBuilder::~InvertedIndexBuilder() {
    if (docs_out.is_open())
        docs_out.close();
}

int InvertedIndexBuilder::register_document(
    const string &id,
    const string &url,
    const string &title,
    const string &body,
    const vector<StemmedToken> &title_tokens,
    const vector<StemmedToken> &body_tokens
) {
    uint64_t doc_start = docs_out.tellp();
    write_string(docs_out, id);
    write_string(docs_out, url);
    write_string(docs_out, title);
    write_string(docs_out, body);
    write_stemmed_tokens(docs_out, title_tokens);
    write_stemmed_tokens(docs_out, body_tokens);
    uint64_t doc_end = docs_out.tellp();

    doc_offsets.emplace_back(doc_start, doc_end - doc_start);

    doc_offsets_count++;
    return doc_count++;
}

void InvertedIndexBuilder::add_token(
    const StemmedToken &token, int doc_idx, int token_position, DocumentField field
) {
    auto it = token_idxs.find(token.stemmed);
    int token_idx;

    if (it == token_idxs.end()) {
        token_idx = token_idxs.size();
        token_idxs[token.stemmed] = token_idx;
        title_postings.emplace_back();
        body_postings.emplace_back();
        vocab_count = token_idxs.size();
    } else {
        token_idx = it->second;
    }

    auto &pl = (field == DocumentField::TITLE) ? title_postings[token_idx]
                                               : body_postings[token_idx];
    auto it2 = pl.find(doc_idx);
    if (it2 == pl.end()) {
        // new posting entry for this doc
        pl[doc_idx] = vector<int>();
        postings_map_entries++;
    }
    pl[doc_idx].push_back(token_position);
    positions_count++;
}

void InvertedIndexBuilder::persist_to_disk() {
    // Sort by token string so dictionary and postings are written in token order.
    vector<pair<string, int>> sorted_tokens(token_idxs.begin(), token_idxs.end());
    sort(
        sorted_tokens.begin(),
        sorted_tokens.end(),
        [](const pair<string, int> &a, const pair<string, int> &b) {
            return a.first < b.first;
        }
    );

    vector<pair<string, ByteRange>> dictionary;
    dictionary.reserve(sorted_tokens.size());

    ofstream postings(base_dir / "postings.bin", ios::binary);
    if (!postings.is_open()) {
        cerr << "Failed to open postings.bin for writing\n";
        throw runtime_error("failed to open postings.bin");
    }

    for (const auto &p : sorted_tokens) {
        const string &token = p.first;
        int idx = p.second;

        uint64_t start = postings.tellp();
        write_posting_list(postings, title_postings[idx]);
        write_posting_list(postings, body_postings[idx]);
        uint64_t end = postings.tellp();

        dictionary.emplace_back(token, ByteRange{start, end - start});
    }
    postings.close();

    ofstream dict_out(base_dir / "tokens.idx", ios::binary);
    if (!dict_out.is_open()) {
        cerr << "Failed to open tokens.idx for writing\n";
        throw runtime_error("failed to open tokens.idx");
    }

    uint32_t N = static_cast<uint32_t>(dictionary.size());
    dict_out.write((char *)&N, sizeof(N));

    for (const auto &p : dictionary) {
        const string &token = p.first;
        const auto &meta = p.second;

        uint16_t len = static_cast<uint16_t>(token.size());
        dict_out.write((char *)&len, sizeof(len));
        dict_out.write(token.data(), len);
        dict_out.write((char *)&meta.offset, sizeof(meta.offset));
        dict_out.write((char *)&meta.length, sizeof(meta.length));
    }
    dict_out.close();

    ofstream docsidx(base_dir / "documents.idx", ios::binary);
    uint32_t D = doc_offsets.size();
    docsidx.write((char *)&D, sizeof(D));
    for (const auto &p : doc_offsets) {
        docsidx.write((char *)&p.first, sizeof(p.first));
        docsidx.write((char *)&p.second, sizeof(p.second));
    }
}

size_t InvertedIndexBuilder::estimate_memory_usage() const {
    // Fast O(1) estimation using lightweight counters.
    // Use conservative constants for overheads so estimate grows linearly
    // with data inserted without scanning containers.
    const size_t AVG_TOKEN_STR_OVERHEAD = 24; // estimated average string storage
    const size_t MAP_ENTRY_OVERHEAD = 24;     // unordered_map entry overhead estimate
    const size_t VECTOR_OVERHEAD = 24;        // vector object overhead estimate

    size_t total = 0;

    total += vocab_count * (AVG_TOKEN_STR_OVERHEAD + MAP_ENTRY_OVERHEAD);
    total += postings_map_entries * VECTOR_OVERHEAD;
    total += positions_count * sizeof(int);
    total += doc_offsets_count * sizeof(pair<uint64_t, uint64_t>);

    return total;
}

void InvertedIndexBuilder::reset_builder() {
    token_idxs.clear();
    title_postings.clear();
    body_postings.clear();
    doc_offsets.clear();
    doc_count = 0;
    vocab_count = 0;
    postings_map_entries = 0;
    positions_count = 0;
    doc_offsets_count = 0;
}

int InvertedIndexBuilder::get_doc_count() const {
    return doc_count;
}

void InvertedIndexBuilder::write_posting_list(
    ofstream &postings, const unordered_map<int, vector<int>> &pl
) {
    // Sort by doc ID so posting lists are written in doc order.
    vector<pair<int, vector<int>>> entries(pl.begin(), pl.end());
    sort(
        entries.begin(),
        entries.end(),
        [](const pair<int, vector<int>> &a, const pair<int, vector<int>> &b) {
            return a.first < b.first;
        }
    );

    int32_t size = static_cast<int32_t>(entries.size());
    postings.write((char *)&size, sizeof(size));

    for (const auto &entry : entries) {
        int32_t docid = entry.first;
        int32_t count = static_cast<int32_t>(entry.second.size());

        postings.write((char *)&docid, sizeof(docid));
        postings.write((char *)&count, sizeof(count));
        postings.write((char *)entry.second.data(), count * sizeof(int32_t));
    }
}

void InvertedIndexBuilder::write_string(ofstream &out, const string &s) {
    uint32_t len = s.size();
    out.write((char *)&len, sizeof(len));
    if (len)
        out.write(s.data(), len);
}

void InvertedIndexBuilder::write_stemmed_tokens(
    ofstream &out, const vector<StemmedToken> &v
) {
    uint32_t count = v.size();
    out.write((char *)&count, sizeof(count));

    for (const auto &t : v) {
        uint32_t stem_len = t.stemmed.size();
        out.write((char *)&stem_len, sizeof(stem_len));
        if (stem_len)
            out.write(t.stemmed.data(), stem_len);

        out.write((char *)&t.start, sizeof(t.start));
        out.write((char *)&t.end, sizeof(t.end));
    }
}

// --- Free functions (index build pipeline) ---

int count_documents(string filename, bool verbose) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }

    string line;
    int document_count = 0;
    auto start_time = high_resolution_clock::now();

    while (getline(file, line)) {
        ++document_count;
        if (verbose && document_count % 10000 == 0) {
            auto end_time = high_resolution_clock::now();
            double elapsed =
                duration_cast<duration<double>>(end_time - start_time).count();
            cout << "Counted " << document_count << " documents in " << elapsed << " s\r"
                 << flush;
        }
    }

    file.close();

    return document_count;
}

PartialIndicesResult build_partial_indices(
    const string &filename,
    const string &index_dir,
    int num_documents,
    size_t max_memory_bytes,
    bool verbose
) {
    ifstream file(filename);
    if (!file.is_open()) {
        throw runtime_error("Failed to open file: " + filename);
    }

    vector<string> partial_index_dirs;
    int partial_index_count = 0;
    int document_idx = 0;
    string line;

    Tokenizer tokenizer = Tokenizer();
    BM25Stats bm25_stats;
    bm25_stats.total_documents = num_documents;

    string bm25_term_freqs_path = index_dir + "/.temp/bm25_term_freqs.bin";
    bm25_stats.set_term_freqs_filename(bm25_term_freqs_path);

    fs::create_directories(index_dir + "/.temp");

    string current_partial_dir =
        index_dir + "/.temp/partial_" + to_string(partial_index_count);
    auto inverted_index = make_unique<InvertedIndexBuilder>(current_partial_dir);

    Progress progress(num_documents, "Tokenizing documents", verbose);

    double bm25_collection_time = 0.0;
    double tokenize_time = 0.0;
    double register_time = 0.0;
    double add_tokens_time = 0.0;
    double memory_estimation_time = 0.0;
    double persist_time = 0.0;

    while (getline(file, line)) {
        stringstream ss(line);
        string doc_id, url, title, body;
        getline(ss, doc_id, '\t');
        getline(ss, url, '\t');
        getline(ss, title, '\t');
        getline(ss, body, '\t');

        auto t_start = high_resolution_clock::now();
        vector<StemmedToken> title_tokens = tokenizer.tokenize(title);
        vector<StemmedToken> body_tokens = tokenizer.tokenize(body);
        auto t_end = high_resolution_clock::now();
        tokenize_time += duration_cast<duration<double>>(t_end - t_start).count();

        auto r_start = high_resolution_clock::now();
        int doc_index = inverted_index->register_document(
            doc_id, url, title, body, title_tokens, body_tokens
        );
        auto r_end = high_resolution_clock::now();
        register_time += duration_cast<duration<double>>(r_end - r_start).count();

        auto bm25_start = high_resolution_clock::now();
        unordered_map<string, int> term_freq_map;
        int doc_length = title_tokens.size() + body_tokens.size();
        for (const StemmedToken &t : title_tokens) {
            term_freq_map[t.stemmed]++;
        }
        for (const StemmedToken &t : body_tokens) {
            term_freq_map[t.stemmed]++;
        }

        bm25_stats.add_document_term_frequencies(document_idx, term_freq_map, doc_length);
        auto bm25_end = high_resolution_clock::now();
        bm25_collection_time +=
            duration_cast<duration<double>>(bm25_end - bm25_start).count();

        auto a_start = high_resolution_clock::now();
        int token_position = 0;
        for (const StemmedToken &t : title_tokens)
            inverted_index->add_token(
                t, doc_index, token_position++, DocumentField::TITLE
            );

        token_position = 0;
        for (const StemmedToken &t : body_tokens)
            inverted_index->add_token(
                t, doc_index, token_position++, DocumentField::BODY
            );
        auto a_end = high_resolution_clock::now();
        add_tokens_time += duration_cast<duration<double>>(a_end - a_start).count();

        progress.update();
        document_idx++;

        auto m_start = high_resolution_clock::now();
        size_t current_memory = inverted_index->estimate_memory_usage();
        auto m_end = high_resolution_clock::now();
        memory_estimation_time +=
            duration_cast<duration<double>>(m_end - m_start).count();
        if (current_memory >= max_memory_bytes) {
            if (verbose) {
                cout << "\nMemory limit reached (" << (current_memory / (1024 * 1024))
                     << " MB). " << "Writing partial index " << partial_index_count
                     << " with " << inverted_index->get_doc_count() << " documents..."
                     << endl;
            }

            auto p_start = high_resolution_clock::now();
            inverted_index->persist_to_disk();
            auto p_end = high_resolution_clock::now();
            persist_time += duration_cast<duration<double>>(p_end - p_start).count();
            partial_index_dirs.push_back(current_partial_dir);

            partial_index_count++;
            current_partial_dir =
                index_dir + "/.temp/partial_" + to_string(partial_index_count);
            inverted_index = make_unique<InvertedIndexBuilder>(current_partial_dir);
        }
    }

    if (inverted_index->get_doc_count() > 0) {
        if (verbose) {
            cout << "\nWriting final partial index " << partial_index_count << " with "
                 << inverted_index->get_doc_count() << " documents..." << endl;
        }
        auto p_start = high_resolution_clock::now();
        inverted_index->persist_to_disk();
        auto p_end = high_resolution_clock::now();
        persist_time += duration_cast<duration<double>>(p_end - p_start).count();
        partial_index_dirs.push_back(current_partial_dir);
    }

    file.close();

    return {
        partial_index_dirs,
        bm25_stats,
        0.0,
        bm25_collection_time,
        tokenize_time,
        register_time,
        add_tokens_time,
        memory_estimation_time,
        persist_time
    };
}

TierSplit determine_tier_splits(
    const BM25Stats &bm25_stats,
    int num_documents,
    const vector<double> &percentiles,
    bool verbose
) {
    if (!percentiles.empty()) {
        for (size_t i = 0; i < percentiles.size(); i++) {
            if (percentiles[i] <= 0.0 || percentiles[i] >= 1.0) {
                throw invalid_argument("Percentiles must be between 0 and 1 (exclusive)");
            }
            if (i > 0 && percentiles[i] <= percentiles[i - 1]) {
                throw invalid_argument("Percentiles must be in strictly ascending order");
            }
        }
    }

    if (verbose) {
        cout << "\nComputing BM25 scores for tiered indexing..." << endl;
    }

    BM25Stats stats_copy = bm25_stats;
    stats_copy.compute_avg_doc_length();

    if (verbose) {
        cout << "Average document length: " << stats_copy.avg_document_length << endl;
    }

    vector<pair<int, double>> doc_scores;
    for (int doc_id = 0; doc_id < num_documents; doc_id++) {
        double score = compute_bm25_score(doc_id, stats_copy);
        doc_scores.emplace_back(doc_id, score);
    }

    sort(
        doc_scores.begin(),
        doc_scores.end(),
        [](const pair<int, double> &a, const pair<int, double> &b) {
            return a.second > b.second;
        }
    );

    vector<int> tier_boundaries;
    tier_boundaries.push_back(0);

    for (double percentile : percentiles) {
        int boundary = max(1, static_cast<int>(num_documents * percentile));
        tier_boundaries.push_back(boundary);
    }
    tier_boundaries.push_back(num_documents);

    size_t num_tiers = tier_boundaries.size() - 1;
    vector<set<int>> tier_doc_ids(num_tiers);

    for (size_t tier = 0; tier < num_tiers; tier++) {
        int start = tier_boundaries[tier];
        int end = tier_boundaries[tier + 1];

        for (int i = start; i < end; i++) {
            tier_doc_ids[tier].insert(doc_scores[i].first);
        }
    }

    if (verbose) {
        cout << "BM25 computation complete." << endl;
        cout << "Created " << num_tiers << " tier(s):" << endl;
        for (size_t i = 0; i < num_tiers; i++) {
            cout << "  Tier " << (i + 1) << ": " << tier_doc_ids[i].size()
                 << " documents";
            if (i < percentiles.size()) {
                cout << " (top " << (percentiles[i] * 100) << "%)";
            } else if (i == percentiles.size() && !percentiles.empty()) {
                cout << " (remaining)";
            }
            cout << endl;
        }
    }

    return {tier_doc_ids};
}

void merge_all_documents(
    const vector<string> &partial_index_dirs, const string &index_dir, bool verbose
) {
    if (verbose) {
        cout << "\nMerging documents from " << partial_index_dirs.size()
             << " partial indices..." << endl;
    }

    fs::create_directories(index_dir);

    ofstream final_docs_bin(index_dir + "/documents.bin", ios::binary);
    ofstream final_docs_idx(index_dir + "/documents.idx", ios::binary);

    vector<pair<uint64_t, uint64_t>> all_doc_offsets;
    uint32_t total_docs = 0;

    for (const auto &partial_dir : partial_index_dirs) {
        ifstream docs_bin(partial_dir + "/documents.bin", ios::binary);
        ifstream docs_idx(partial_dir + "/documents.idx", ios::binary);

        if (!docs_bin.is_open() || !docs_idx.is_open()) {
            cerr << "Failed to open documents from " << partial_dir << endl;
            continue;
        }

        uint32_t num_docs;
        docs_idx.read((char *)&num_docs, sizeof(num_docs));

        vector<pair<uint64_t, uint64_t>> offsets(num_docs);
        for (uint32_t i = 0; i < num_docs; i++) {
            docs_idx.read((char *)&offsets[i].first, sizeof(uint64_t));
            docs_idx.read((char *)&offsets[i].second, sizeof(uint64_t));
        }

        uint64_t current_pos = final_docs_bin.tellp();

        for (size_t i = 0; i < offsets.size(); i++) {
            const auto &offset = offsets[i];
            docs_bin.seekg(offset.first);
            vector<char> buffer(offset.second);
            docs_bin.read(buffer.data(), offset.second);
            final_docs_bin.write(buffer.data(), offset.second);

            all_doc_offsets.emplace_back(current_pos, offset.second);
            current_pos += offset.second;
            total_docs++;
        }

        docs_bin.close();
        docs_idx.close();
    }

    final_docs_idx.write((char *)&total_docs, sizeof(total_docs));
    for (const auto &offset : all_doc_offsets) {
        final_docs_idx.write((char *)&offset.first, sizeof(uint64_t));
        final_docs_idx.write((char *)&offset.second, sizeof(uint64_t));
    }
    final_docs_bin.close();
    final_docs_idx.close();

    if (verbose) {
        cout << "Merged " << total_docs << " documents into " << index_dir << endl;
    }
}

void merge_tier_postings(
    const vector<string> &partial_index_dirs,
    const string &tier_dir,
    const set<int> &doc_ids_to_include,
    bool verbose
) {
    if (verbose) {
        cout << "Merging postings (" << doc_ids_to_include.size() << " documents)..."
             << endl;
    }

    fs::create_directories(tier_dir);

    vector<uint32_t> partial_doc_counts(partial_index_dirs.size());

    struct TokenCursor {
        string token;
        uint64_t offset;
        uint64_t length;
        size_t partial_idx;
        size_t cursor_pos;
        uint32_t total_tokens;
    };

    vector<TokenCursor> cursors;
    vector<ifstream> token_files(partial_index_dirs.size());
    vector<ifstream> posting_files(partial_index_dirs.size());

    for (size_t idx = 0; idx < partial_index_dirs.size(); idx++) {
        const auto &partial_dir = partial_index_dirs[idx];

        ifstream docs_idx(partial_dir + "/documents.idx", ios::binary);
        docs_idx.read((char *)&partial_doc_counts[idx], sizeof(uint32_t));
        docs_idx.close();

        token_files[idx].open(partial_dir + "/tokens.idx", ios::binary);
        if (!token_files[idx].is_open()) {
            cerr << "Failed to open tokens.idx from " << partial_dir << endl;
            continue;
        }

        uint32_t num_tokens;
        token_files[idx].read((char *)&num_tokens, sizeof(num_tokens));

        if (num_tokens == 0) {
            token_files[idx].close();
            continue;
        }

        uint16_t token_len;
        token_files[idx].read((char *)&token_len, sizeof(token_len));
        string token(token_len, ' ');
        token_files[idx].read(&token[0], token_len);
        uint64_t offset, length;
        token_files[idx].read((char *)&offset, sizeof(offset));
        token_files[idx].read((char *)&length, sizeof(length));

        cursors.push_back({move(token), offset, length, idx, 0, num_tokens});
        posting_files[idx].open(partial_dir + "/postings.bin", ios::binary);
    }

    ofstream final_postings(tier_dir + "/postings.bin", ios::binary);

    vector<char> fc_buf;
    vector<RestartEntry> fc_restarts;
    vector<ByteRange> fc_values;
    string prev_token;
    uint32_t token_ordinal = 0;
    const uint32_t K = 16;

    while (!cursors.empty()) {
        string min_token = cursors[0].token;
        for (const auto &c : cursors) {
            if (c.token < min_token)
                min_token = c.token;
        }

        vector<size_t> matching;
        for (size_t i = 0; i < cursors.size(); i++) {
            if (cursors[i].token == min_token)
                matching.push_back(i);
        }

        vector<vector<pair<int32_t, vector<int32_t>>>> title_lists;
        vector<vector<pair<int32_t, vector<int32_t>>>> body_lists;
        title_lists.reserve(matching.size());
        body_lists.reserve(matching.size());

        for (size_t cursor_idx : matching) {
            const auto &cur = cursors[cursor_idx];
            size_t pi = cur.partial_idx;

            int doc_offset = 0;
            for (size_t j = 0; j < pi; j++) {
                doc_offset += partial_doc_counts[j];
            }

            posting_files[pi].seekg(cur.offset);

            int32_t title_size;
            posting_files[pi].read((char *)&title_size, sizeof(title_size));
            vector<pair<int32_t, vector<int32_t>>> title_list;
            title_list.reserve(static_cast<size_t>(max(0, title_size)));
            for (int32_t i = 0; i < title_size; i++) {
                int32_t docid, count;
                posting_files[pi].read((char *)&docid, sizeof(docid));
                posting_files[pi].read((char *)&count, sizeof(count));
                vector<int32_t> positions(count);
                posting_files[pi].read((char *)positions.data(), count * sizeof(int32_t));
                title_list.emplace_back(docid + doc_offset, move(positions));
            }

            int32_t body_size;
            posting_files[pi].read((char *)&body_size, sizeof(body_size));
            vector<pair<int32_t, vector<int32_t>>> body_list;
            body_list.reserve(static_cast<size_t>(max(0, body_size)));
            for (int32_t i = 0; i < body_size; i++) {
                int32_t docid, count;
                posting_files[pi].read((char *)&docid, sizeof(docid));
                posting_files[pi].read((char *)&count, sizeof(count));
                vector<int32_t> positions(count);
                posting_files[pi].read((char *)positions.data(), count * sizeof(int32_t));
                body_list.emplace_back(docid + doc_offset, move(positions));
            }

            title_lists.push_back(move(title_list));
            body_lists.push_back(move(body_list));
        }

        vector<pair<int32_t, vector<int32_t>>> merged_title =
            kway_merge_posting_lists(title_lists, doc_ids_to_include);
        vector<pair<int32_t, vector<int32_t>>> merged_body =
            kway_merge_posting_lists(body_lists, doc_ids_to_include);

        if (!merged_title.empty() || !merged_body.empty()) {
            uint64_t posting_start = final_postings.tellp();

            int32_t title_size = static_cast<int32_t>(merged_title.size());
            final_postings.write((char *)&title_size, sizeof(title_size));
            for (const auto &p : merged_title) {
                int32_t docid = p.first;
                int32_t count = static_cast<int32_t>(p.second.size());
                final_postings.write((char *)&docid, sizeof(docid));
                final_postings.write((char *)&count, sizeof(count));
                final_postings.write((char *)p.second.data(), count * sizeof(int32_t));
            }

            int32_t body_size = static_cast<int32_t>(merged_body.size());
            final_postings.write((char *)&body_size, sizeof(body_size));
            for (const auto &p : merged_body) {
                int32_t docid = p.first;
                int32_t count = static_cast<int32_t>(p.second.size());
                final_postings.write((char *)&docid, sizeof(docid));
                final_postings.write((char *)&count, sizeof(count));
                final_postings.write((char *)p.second.data(), count * sizeof(int32_t));
            }

            uint64_t posting_end = final_postings.tellp();

            ByteRange range{posting_start, posting_end - posting_start};

            if (token_ordinal % K == 0) {
                fc_restarts.push_back({
                    static_cast<uint32_t>(fc_buf.size()),
                    static_cast<uint32_t>(fc_values.size()),
                    min_token
                });
                uint8_t prefix_len = 0;
                uint8_t suffix_len = static_cast<uint8_t>(min_token.size());
                fc_buf.push_back(static_cast<char>(prefix_len));
                fc_buf.push_back(static_cast<char>(suffix_len));
                fc_buf.insert(fc_buf.end(), min_token.begin(), min_token.end());
            } else {
                size_t common = 0;
                size_t max_common = min(prev_token.size(), min_token.size());
                while (common < max_common && prev_token[common] == min_token[common])
                    ++common;
                uint8_t prefix_len = static_cast<uint8_t>(common);
                uint8_t suffix_len =
                    static_cast<uint8_t>(min_token.size() - common);
                fc_buf.push_back(static_cast<char>(prefix_len));
                fc_buf.push_back(static_cast<char>(suffix_len));
                fc_buf.insert(
                    fc_buf.end(), min_token.begin() + common, min_token.end()
                );
            }

            fc_values.push_back(range);
            prev_token = min_token;
            token_ordinal++;
        }

        vector<TokenCursor> new_cursors;
        for (size_t i = 0; i < cursors.size(); i++) {
            bool was_matched = false;
            for (size_t m : matching) {
                if (m == i) {
                    was_matched = true;
                    break;
                }
            }

            if (was_matched) {
                TokenCursor c = cursors[i];
                c.cursor_pos++;

                if (c.cursor_pos < c.total_tokens) {
                    size_t pi = c.partial_idx;
                    uint16_t token_len;
                    token_files[pi].read((char *)&token_len, sizeof(token_len));
                    string token(token_len, ' ');
                    token_files[pi].read(&token[0], token_len);
                    uint64_t offset, length;
                    token_files[pi].read((char *)&offset, sizeof(offset));
                    token_files[pi].read((char *)&length, sizeof(length));
                    c.token = move(token);
                    c.offset = offset;
                    c.length = length;
                    new_cursors.push_back(move(c));
                }
            } else {
                new_cursors.push_back(move(cursors[i]));
            }
        }
        cursors = move(new_cursors);
    }

    for (auto &f : posting_files) {
        if (f.is_open())
            f.close();
    }
    for (auto &f : token_files) {
        if (f.is_open())
            f.close();
    }
    final_postings.close();

    ofstream final_tokens_idx(tier_dir + "/tokens.idx", ios::binary);
    uint32_t N = static_cast<uint32_t>(fc_values.size());
    uint32_t R = static_cast<uint32_t>(fc_restarts.size());
    final_tokens_idx.write((char *)&N, sizeof(N));
    final_tokens_idx.write((char *)&K, sizeof(K));
    final_tokens_idx.write((char *)&R, sizeof(R));

    for (const auto &entry : fc_restarts) {
        final_tokens_idx.write((char *)&entry.buf_offset, sizeof(entry.buf_offset));
        final_tokens_idx.write((char *)&entry.value_index, sizeof(entry.value_index));
        uint16_t str_len = static_cast<uint16_t>(entry.full_string.size());
        final_tokens_idx.write((char *)&str_len, sizeof(str_len));
        final_tokens_idx.write(entry.full_string.data(), str_len);
    }

    uint64_t buf_size = fc_buf.size();
    final_tokens_idx.write((char *)&buf_size, sizeof(buf_size));
    final_tokens_idx.write(fc_buf.data(), static_cast<streamsize>(buf_size));

    final_tokens_idx.write(
        (char *)fc_values.data(), N * sizeof(ByteRange)
    );
    final_tokens_idx.close();

    if (verbose) {
        cout << "Tier postings written to " << tier_dir << endl;
        cout << "Unique tokens in tier: " << N << endl;
    }
}

void merge_tiered_indices(
    const vector<string> &partial_index_dirs,
    const string &index_dir,
    const vector<set<int>> &tier_doc_ids,
    bool verbose
) {
    if (partial_index_dirs.empty()) {
        return;
    }

    size_t num_tiers = tier_doc_ids.size();

    if (verbose) {
        cout << "\nMerging " << partial_index_dirs.size()
             << " partial indices into unified index with " << num_tiers << " tier(s)..."
             << endl;
    }

    merge_all_documents(partial_index_dirs, index_dir, verbose);

    for (size_t tier = 0; tier < num_tiers; tier++) {
        string tier_dir = index_dir + "/tier_" + to_string(tier + 1);
        if (verbose) {
            cout << "\nMerging tier " << (tier + 1) << "..." << endl;
        }
        merge_tier_postings(partial_index_dirs, tier_dir, tier_doc_ids[tier], verbose);
    }

    fs::remove_all(index_dir + "/.temp");
    if (verbose) {
        cout << "Cleaned up partial indices." << endl;
    }
}

IndexBuildResult build_tiered_index(
    const string &filename,
    const string &index_dir,
    const vector<double> &percentiles,
    size_t max_memory_mb,
    bool verbose
) {
    size_t max_memory_bytes = max_memory_mb * 1024 * 1024;

    if (verbose) {
        cout << "Building index with memory limit: " << max_memory_mb << " MB" << endl;
        if (percentiles.empty()) {
            cout << "Creating single-tier index (no percentile splits)" << endl;
        } else {
            cout << "Creating " << (percentiles.size() + 1)
                 << "-tier index with percentiles: [";
            for (size_t i = 0; i < percentiles.size(); i++) {
                cout << (percentiles[i] * 100) << "%";
                if (i < percentiles.size() - 1)
                    cout << ", ";
            }
            cout << "]" << endl;
        }
    }

    auto counting_start_time = high_resolution_clock::now();
    int num_documents = count_documents(filename, verbose);
    auto counting_end_time = high_resolution_clock::now();
    double counting_total_time =
        duration_cast<duration<double>>(counting_end_time - counting_start_time).count();

    auto tokenization_start_time = high_resolution_clock::now();
    auto partial_result = build_partial_indices(
        filename, index_dir, num_documents, max_memory_bytes, verbose
    );
    auto tokenization_end_time = high_resolution_clock::now();
    double tokenization_time =
        duration_cast<duration<double>>(tokenization_end_time - tokenization_start_time)
            .count();

    double bm25_collection_time = partial_result.bm25_collection_time;
    double tokenize_time = partial_result.tokenize_time;
    double register_time = partial_result.register_time;
    double add_tokens_time = partial_result.add_tokens_time;
    double memory_estimation_time = partial_result.memory_estimation_time;
    double persist_time = partial_result.persist_time;

    auto bm25_start_time = high_resolution_clock::now();
    auto tier_split = determine_tier_splits(
        partial_result.bm25_stats, num_documents, percentiles, verbose
    );
    auto bm25_end_time = high_resolution_clock::now();
    double bm25_time =
        duration_cast<duration<double>>(bm25_end_time - bm25_start_time).count();

    auto merge_start_time = high_resolution_clock::now();
    merge_tiered_indices(
        partial_result.partial_index_dirs, index_dir, tier_split.tier_doc_ids, verbose
    );
    auto merge_end_time = high_resolution_clock::now();
    double merge_time =
        duration_cast<duration<double>>(merge_end_time - merge_start_time).count();

    double total_time = counting_total_time + tokenization_time + bm25_time + merge_time;

    if (verbose) {
        cout << "\nTotal time taken: " << total_time << " s" << endl;
        cout << "-> Counting:      " << counting_total_time << " s" << endl;
        cout << "-> Tokenization:  " << tokenization_time << " s" << endl;
        cout << "-> BM25 Scoring:  " << bm25_time << " s" << endl;
        if (merge_time > 0) {
            cout << "-> Merging:       " << merge_time << " s" << endl;
        }

        cout << "\nUnified index created successfully at " << index_dir << endl;
        cout << "Tiers: " << tier_split.tier_doc_ids.size() << endl;
    }

    IndexBuildResult result;
    result.total_time = total_time;
    result.counting_time = counting_total_time;
    result.tokenization_time = tokenization_time;
    result.bm25_time = bm25_time;
    result.bm25_collection_time = bm25_collection_time;
    result.tokenize_time = tokenize_time;
    result.register_time = register_time;
    result.add_tokens_time = add_tokens_time;
    result.memory_estimation_time = memory_estimation_time;
    result.persist_time = persist_time;
    result.merge_time = merge_time;
    result.num_documents = num_documents;
    result.index_path = index_dir;

    for (size_t i = 0; i < tier_split.tier_doc_ids.size(); i++) {
        result.tier_doc_counts.push_back(static_cast<int>(tier_split.tier_doc_ids[i].size(
        )));
    }

    return result;
}
