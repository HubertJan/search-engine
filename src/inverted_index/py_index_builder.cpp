#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bm25.cpp"
#include "inverted_index_builder.cpp"
#include "progress.h"
#include "tokenizer.cpp"
#include "types.h"

using namespace std;
using namespace std::chrono;
namespace py = pybind11;
namespace fs = std::filesystem;

// Implementations of functions from build_inverted_index.cpp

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
            cout << "Counted " << document_count << " documents in " << elapsed
                 << " s\r" << flush;
        }
    }

    file.close();
    return document_count;
}

struct PartialIndicesResult {
    vector<string> partial_index_dirs;
    BM25Stats bm25_stats;
};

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

    SETokenizer tokenizer = SETokenizer();
    BM25Stats bm25_stats;
    bm25_stats.total_documents = num_documents;

    // Create index directory structure
    fs::create_directories(index_dir + "/.temp");

    string current_partial_dir =
        index_dir + "/.temp/partial_" + to_string(partial_index_count);
    auto inverted_index =
        make_unique<InvertedIndexBuilder>(current_partial_dir);

    Progress progress(num_documents, "Tokenizing documents", verbose);

    while (getline(file, line)) {
        stringstream ss(line);
        string doc_id, url, title, body;
        getline(ss, doc_id, '\t');
        getline(ss, url, '\t');
        getline(ss, title, '\t');
        getline(ss, body, '\t');

        vector<StemmedToken> title_tokens = tokenizer.tokenize(title);
        vector<StemmedToken> body_tokens = tokenizer.tokenize(body);

        int doc_index = inverted_index->register_document(
            doc_id, url, title, body, title_tokens, body_tokens
        );

        // Collect BM25 statistics
        unordered_map<string, int> term_freq_map;
        int doc_length = title_tokens.size() + body_tokens.size();
        bm25_stats.doc_lengths[document_idx] = doc_length;

        // Count term frequencies
        for (const StemmedToken &t : title_tokens) {
            term_freq_map[t.stemmed]++;
        }
        for (const StemmedToken &t : body_tokens) {
            term_freq_map[t.stemmed]++;
        }

        // Update global term document frequencies
        for (const auto &entry : term_freq_map) {
            bm25_stats.term_doc_freq[entry.first]++;
        }
        bm25_stats.doc_term_freqs[document_idx] = term_freq_map;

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

        progress.update();
        document_idx++;

        // Check memory usage
        size_t current_memory = inverted_index->estimate_memory_usage();
        if (current_memory >= max_memory_bytes) {
            if (verbose) {
                cout << "\nMemory limit reached ("
                     << (current_memory / (1024 * 1024)) << " MB). "
                     << "Writing partial index " << partial_index_count
                     << " with " << inverted_index->get_doc_count()
                     << " documents..." << endl;
            }

            inverted_index->persist_to_disk();
            partial_index_dirs.push_back(current_partial_dir);

            // Create new index for next batch
            partial_index_count++;
            current_partial_dir =
                index_dir + "/.temp/partial_" + to_string(partial_index_count);
            inverted_index =
                make_unique<InvertedIndexBuilder>(current_partial_dir);
        }
    }

    // Persist final partial index if it has documents
    if (inverted_index->get_doc_count() > 0) {
        if (verbose) {
            cout << "\nWriting final partial index " << partial_index_count
                 << " with " << inverted_index->get_doc_count()
                 << " documents..." << endl;
        }
        inverted_index->persist_to_disk();
        partial_index_dirs.push_back(current_partial_dir);
    }

    file.close();

    return {partial_index_dirs, bm25_stats};
}

struct TierSplit {
    vector<set<int>> tier_doc_ids; // One set per tier
};

TierSplit determine_tier_splits(
    const BM25Stats &bm25_stats,
    int num_documents,
    const vector<double> &percentiles,
    bool verbose
) {
    // Validate percentiles
    if (!percentiles.empty()) {
        for (size_t i = 0; i < percentiles.size(); i++) {
            if (percentiles[i] <= 0.0 || percentiles[i] >= 1.0) {
                throw invalid_argument(
                    "Percentiles must be between 0 and 1 (exclusive)"
                );
            }
            if (i > 0 && percentiles[i] <= percentiles[i - 1]) {
                throw invalid_argument(
                    "Percentiles must be in strictly ascending order"
                );
            }
        }
    }

    if (verbose) {
        cout << "\nComputing BM25 scores for tiered indexing..." << endl;
    }

    BM25Stats stats_copy = bm25_stats;
    stats_copy.compute_avg_doc_length();

    if (verbose) {
        cout << "Average document length: " << stats_copy.avg_doc_length
             << endl;
    }

    vector<pair<int, double>> doc_scores; // (doc_id, bm25_score)
    for (int doc_id = 0; doc_id < num_documents; doc_id++) {
        double score = compute_bm25_score(doc_id, stats_copy);
        doc_scores.emplace_back(doc_id, score);
    }

    // Sort by BM25 score (descending)
    sort(
        doc_scores.begin(),
        doc_scores.end(),
        [](const pair<int, double> &a, const pair<int, double> &b) {
            return a.second > b.second;
        }
    );

    // Determine tier boundaries based on percentiles
    vector<int> tier_boundaries;
    tier_boundaries.push_back(0); // Start of first tier

    for (double percentile : percentiles) {
        int boundary = max(1, static_cast<int>(num_documents * percentile));
        tier_boundaries.push_back(boundary);
    }
    tier_boundaries.push_back(num_documents); // End of last tier

    // Create tiers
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

void merge_indices(
    const vector<string> &partial_index_dirs,
    const string &final_index_dir,
    const set<int> &doc_ids_to_include,
    bool verbose
); // Forward declaration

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
        if (partial_index_dirs.size() > 1) {
            cout << "\nCreated " << partial_index_dirs.size()
                 << " partial indices. Starting merge into " << num_tiers
                 << " tier(s)..." << endl;
        } else {
            cout << "\nOnly one partial index created. Splitting into "
                 << num_tiers << " tier(s)..." << endl;
        }
    }

    // Merge each tier
    for (size_t tier = 0; tier < num_tiers; tier++) {
        string tier_index_dir = index_dir + "/tier_" + to_string(tier + 1);
        if (verbose) {
            cout << "\nMerging tier " << (tier + 1) << "..." << endl;
        }
        merge_indices(
            partial_index_dirs, tier_index_dir, tier_doc_ids[tier], verbose
        );
    }

    // Clean up temporary directory
    fs::remove_all(index_dir + "/.temp");
    if (verbose) {
        cout << "Cleaned up partial indices." << endl;
    }
}

void merge_indices(
    const vector<string> &partial_index_dirs,
    const string &final_index_dir,
    const set<int> &doc_ids_to_include,
    bool verbose
) {
    if (verbose) {
        cout << "\nMerging " << partial_index_dirs.size()
             << " partial indices..." << endl;
        cout << "Including " << doc_ids_to_include.size() << " documents"
             << endl;
    }

    std::filesystem::create_directory(final_index_dir);

    // Merge documents
    ofstream final_docs_bin(final_index_dir + "/documents.bin", ios::binary);
    ofstream final_docs_idx(final_index_dir + "/documents.idx", ios::binary);

    vector<pair<uint64_t, uint64_t>> all_doc_offsets;
    uint32_t total_docs = 0;
    int cumulative_doc_id = 0;

    // Merge document tokens
    ofstream final_doc_tokens_bin(
        final_index_dir + "/document_tokens.bin", ios::binary
    );
    ofstream final_doc_tokens_idx(
        final_index_dir + "/document_tokens.idx", ios::binary
    );

    vector<pair<uint64_t, uint64_t>> all_doc_token_offsets;
    uint32_t total_doc_tokens = 0;

    for (const auto &partial_dir : partial_index_dirs) {
        ifstream docs_bin(partial_dir + "/documents.bin", ios::binary);
        ifstream docs_idx(partial_dir + "/documents.idx", ios::binary);

        if (!docs_bin.is_open() || !docs_idx.is_open()) {
            cerr << "Failed to open documents from " << partial_dir << endl;
            continue;
        }

        ifstream doc_tokens_bin(
            partial_dir + "/document_tokens.bin", ios::binary
        );
        ifstream doc_tokens_idx(
            partial_dir + "/document_tokens.idx", ios::binary
        );

        if (!doc_tokens_bin.is_open() || !doc_tokens_idx.is_open()) {
            cerr << "Failed to open document_tokens from " << partial_dir
                 << endl;
            continue;
        }

        // Read document offsets
        uint32_t num_docs;
        docs_idx.read((char *)&num_docs, sizeof(num_docs));

        vector<pair<uint64_t, uint64_t>> offsets(num_docs);
        for (uint32_t i = 0; i < num_docs; i++) {
            docs_idx.read((char *)&offsets[i].first, sizeof(uint64_t));
            docs_idx.read((char *)&offsets[i].second, sizeof(uint64_t));
        }

        // Read document token offsets
        uint32_t num_doc_tokens;
        doc_tokens_idx.read((char *)&num_doc_tokens, sizeof(num_doc_tokens));

        vector<pair<uint64_t, uint64_t>> token_offsets(num_doc_tokens);
        for (uint32_t i = 0; i < num_doc_tokens; i++) {
            doc_tokens_idx.read(
                (char *)&token_offsets[i].first, sizeof(uint64_t)
            );
            doc_tokens_idx.read(
                (char *)&token_offsets[i].second, sizeof(uint64_t)
            );
        }

        // Copy document data and update offsets (only for included docs)
        uint64_t current_pos = final_docs_bin.tellp();
        uint64_t current_token_pos = final_doc_tokens_bin.tellp();

        for (size_t i = 0; i < offsets.size(); i++) {
            int global_doc_id = cumulative_doc_id + static_cast<int>(i);
            if (doc_ids_to_include.find(global_doc_id) !=
                doc_ids_to_include.end()) {
                // Copy document metadata
                const auto &offset = offsets[i];
                docs_bin.seekg(offset.first);
                vector<char> buffer(offset.second);
                docs_bin.read(buffer.data(), offset.second);
                final_docs_bin.write(buffer.data(), offset.second);

                all_doc_offsets.emplace_back(current_pos, offset.second);
                current_pos += offset.second;
                total_docs++;

                // Copy document tokens
                const auto &token_offset = token_offsets[i];
                doc_tokens_bin.seekg(token_offset.first);
                vector<char> token_buffer(token_offset.second);
                doc_tokens_bin.read(token_buffer.data(), token_offset.second);
                final_doc_tokens_bin.write(
                    token_buffer.data(), token_offset.second
                );

                all_doc_token_offsets.emplace_back(
                    current_token_pos, token_offset.second
                );
                current_token_pos += token_offset.second;
                total_doc_tokens++;
            }
        }

        cumulative_doc_id += num_docs;
        docs_bin.close();
        docs_idx.close();
        doc_tokens_bin.close();
        doc_tokens_idx.close();
    }

    // Write final documents index
    final_docs_idx.write((char *)&total_docs, sizeof(total_docs));
    for (const auto &offset : all_doc_offsets) {
        final_docs_idx.write((char *)&offset.first, sizeof(uint64_t));
        final_docs_idx.write((char *)&offset.second, sizeof(uint64_t));
    }
    final_docs_bin.close();
    final_docs_idx.close();

    // Write final document tokens index
    final_doc_tokens_idx.write(
        (char *)&total_doc_tokens, sizeof(total_doc_tokens)
    );
    for (const auto &offset : all_doc_token_offsets) {
        final_doc_tokens_idx.write((char *)&offset.first, sizeof(uint64_t));
        final_doc_tokens_idx.write((char *)&offset.second, sizeof(uint64_t));
    }
    final_doc_tokens_bin.close();
    final_doc_tokens_idx.close();

    // K-way merge for postings using cursors for each partial index
    struct TokenCursor {
        string token;
        uint64_t offset;
        uint64_t length;
        size_t partial_idx;
        size_t cursor_pos;
        size_t total_tokens;
    };

    // Initialize cursors for each partial index
    vector<TokenCursor> cursors;
    vector<uint32_t> partial_doc_counts(partial_index_dirs.size());
    vector<ifstream> posting_files(partial_index_dirs.size());
    vector<ifstream> token_files(partial_index_dirs.size());

    // Load initial state for each partial index
    for (size_t idx = 0; idx < partial_index_dirs.size(); idx++) {
        const auto &partial_dir = partial_index_dirs[idx];

        // Read doc count
        ifstream docs_idx(partial_dir + "/documents.idx", ios::binary);
        docs_idx.read((char *)&partial_doc_counts[idx], sizeof(uint32_t));
        docs_idx.close();

        // Open tokens index file and keep it open
        token_files[idx].open(partial_dir + "/tokens.idx", ios::binary);
        if (!token_files[idx].is_open()) {
            cerr << "Failed to open tokens.idx from " << partial_dir << endl;
            continue;
        }

        uint32_t num_tokens;
        token_files[idx].read((char *)&num_tokens, sizeof(num_tokens));

        if (num_tokens > 0) {
            // Read first token
            uint16_t token_len;
            token_files[idx].read((char *)&token_len, sizeof(token_len));

            string token(token_len, ' ');
            token_files[idx].read(&token[0], token_len);

            uint64_t offset, length;
            token_files[idx].read((char *)&offset, sizeof(offset));
            token_files[idx].read((char *)&length, sizeof(length));

            cursors.push_back({token, offset, length, idx, 0, num_tokens});
        }

        // Open posting file once
        posting_files[idx].open(partial_dir + "/postings.bin", ios::binary);
    }

    // Prepare output files
    ofstream final_postings(final_index_dir + "/postings.bin", ios::binary);
    ofstream final_tokens_idx(final_index_dir + "/tokens.idx", ios::binary);

    uint32_t num_unique_tokens = 0;
    size_t tokens_count_pos = final_tokens_idx.tellp();
    final_tokens_idx.write(
        (char *)&num_unique_tokens, sizeof(num_unique_tokens)
    );

    // K-way merge: process tokens in sorted order
    while (!cursors.empty()) {
        // Find minimum token across all cursors
        string min_token = cursors[0].token;
        for (const auto &cursor : cursors) {
            if (cursor.token < min_token) {
                min_token = cursor.token;
            }
        }

        // Collect all cursors with this token
        vector<size_t> matching_cursors;
        for (size_t i = 0; i < cursors.size(); i++) {
            if (cursors[i].token == min_token) {
                matching_cursors.push_back(i);
            }
        }

        // Merge postings from all matching cursors
        unordered_map<int32_t, vector<int32_t>> merged_title;
        unordered_map<int32_t, vector<int32_t>> merged_body;

        for (size_t cursor_idx : matching_cursors) {
            const auto &cursor = cursors[cursor_idx];
            size_t pi = cursor.partial_idx;

            // Calculate cumulative doc offset for this partial index
            int doc_offset = 0;
            for (size_t j = 0; j < pi; j++) {
                doc_offset += partial_doc_counts[j];
            }

            // Read postings from the stored offset
            posting_files[pi].seekg(cursor.offset);

            // Read title postings
            int32_t title_size;
            posting_files[pi].read((char *)&title_size, sizeof(title_size));
            for (int32_t i = 0; i < title_size; i++) {
                int32_t docid, count;
                posting_files[pi].read((char *)&docid, sizeof(docid));
                posting_files[pi].read((char *)&count, sizeof(count));

                vector<int32_t> positions(count);
                posting_files[pi].read(
                    (char *)positions.data(), count * sizeof(int32_t)
                );

                int32_t adjusted_docid = docid + doc_offset;
                if (doc_ids_to_include.find(adjusted_docid) !=
                    doc_ids_to_include.end()) {
                    merged_title[adjusted_docid] = positions;
                }
            }

            // Read body postings
            int32_t body_size;
            posting_files[pi].read((char *)&body_size, sizeof(body_size));
            for (int32_t i = 0; i < body_size; i++) {
                int32_t docid, count;
                posting_files[pi].read((char *)&docid, sizeof(docid));
                posting_files[pi].read((char *)&count, sizeof(count));

                vector<int32_t> positions(count);
                posting_files[pi].read(
                    (char *)positions.data(), count * sizeof(int32_t)
                );

                int32_t adjusted_docid = docid + doc_offset;
                if (doc_ids_to_include.find(adjusted_docid) !=
                    doc_ids_to_include.end()) {
                    merged_body[adjusted_docid] = positions;
                }
            }
        }

        // Only write token if it has postings in included documents
        if (!merged_title.empty() || !merged_body.empty()) {
            uint64_t posting_start = final_postings.tellp();

            // Write merged title postings
            int32_t title_size = static_cast<int32_t>(merged_title.size());
            final_postings.write((char *)&title_size, sizeof(title_size));
            for (const auto &p : merged_title) {
                int32_t docid = p.first;
                int32_t count = static_cast<int32_t>(p.second.size());
                final_postings.write((char *)&docid, sizeof(docid));
                final_postings.write((char *)&count, sizeof(count));
                final_postings.write(
                    (char *)p.second.data(), count * sizeof(int32_t)
                );
            }

            // Write merged body postings
            int32_t body_size = static_cast<int32_t>(merged_body.size());
            final_postings.write((char *)&body_size, sizeof(body_size));
            for (const auto &p : merged_body) {
                int32_t docid = p.first;
                int32_t count = static_cast<int32_t>(p.second.size());
                final_postings.write((char *)&docid, sizeof(docid));
                final_postings.write((char *)&count, sizeof(count));
                final_postings.write(
                    (char *)p.second.data(), count * sizeof(int32_t)
                );
            }

            uint64_t posting_end = final_postings.tellp();

            // Write token to index
            uint16_t token_len = static_cast<uint16_t>(min_token.size());
            final_tokens_idx.write((char *)&token_len, sizeof(token_len));
            final_tokens_idx.write(min_token.data(), token_len);
            final_tokens_idx.write(
                (char *)&posting_start, sizeof(posting_start)
            );
            uint64_t posting_length = posting_end - posting_start;
            final_tokens_idx.write(
                (char *)&posting_length, sizeof(posting_length)
            );

            num_unique_tokens++;
        }

        // Advance cursors that matched and remove exhausted ones
        vector<TokenCursor> new_cursors;
        for (size_t i = 0; i < cursors.size(); i++) {
            bool was_matched = false;
            for (size_t match_idx : matching_cursors) {
                if (match_idx == i) {
                    was_matched = true;
                    break;
                }
            }

            if (was_matched) {
                // Advance this cursor by reading next token
                auto &cursor = cursors[i];
                cursor.cursor_pos++;

                if (cursor.cursor_pos < cursor.total_tokens) {
                    // Read next token sequentially from already-open file
                    size_t pi = cursor.partial_idx;

                    uint16_t token_len;
                    token_files[pi].read((char *)&token_len, sizeof(token_len));

                    string token(token_len, ' ');
                    token_files[pi].read(&token[0], token_len);

                    uint64_t offset, length;
                    token_files[pi].read((char *)&offset, sizeof(offset));
                    token_files[pi].read((char *)&length, sizeof(length));

                    cursor.token = token;
                    cursor.offset = offset;
                    cursor.length = length;

                    new_cursors.push_back(cursor);
                }
                // If cursor exhausted, don't add it to new_cursors
            } else {
                // Keep non-matched cursors as-is
                new_cursors.push_back(cursors[i]);
            }
        }

        // Clear merged data to free memory
        merged_title.clear();
        merged_body.clear();

        cursors = new_cursors;
    }

    // Update token count
    final_tokens_idx.seekp(tokens_count_pos);
    final_tokens_idx.write(
        (char *)&num_unique_tokens, sizeof(num_unique_tokens)
    );

    // Close all files
    for (auto &f : posting_files) {
        if (f.is_open()) {
            f.close();
        }
    }
    for (auto &f : token_files) {
        if (f.is_open()) {
            f.close();
        }
    }
    final_postings.close();
    final_tokens_idx.close();

    if (verbose) {
        cout << "Merge complete! Final index written to " << final_index_dir
             << endl;
        cout << "Total unique tokens: " << num_unique_tokens << endl;
    }
}

// Python-friendly wrapper function
struct IndexBuildResult {
    double total_time;
    double counting_time;
    double tokenization_time;
    double bm25_time;
    double merge_time;
    int num_documents;
    vector<int> tier_doc_counts;
    vector<string> tier_paths;
};

IndexBuildResult build_tiered_index(
    const string &filename,
    const string &index_dir,
    const vector<double> &percentiles = vector<double>(),
    size_t max_memory_mb = 500,
    bool verbose = false
) {
    size_t max_memory_bytes = max_memory_mb * 1024 * 1024;

    if (verbose) {
        cout << "Building index with memory limit: " << max_memory_mb << " MB"
             << endl;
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

    // Count documents
    auto counting_start_time = high_resolution_clock::now();
    int num_documents = count_documents(filename, verbose);
    auto counting_end_time = high_resolution_clock::now();
    double counting_total_time =
        duration_cast<duration<double>>(counting_end_time - counting_start_time)
            .count();

    // Build partial indices
    auto tokenization_start_time = high_resolution_clock::now();
    auto partial_result = build_partial_indices(
        filename, index_dir, num_documents, max_memory_bytes, verbose
    );
    auto tokenization_end_time = high_resolution_clock::now();
    double tokenization_time =
        duration_cast<duration<double>>(
            tokenization_end_time - tokenization_start_time
        )
            .count();

    // Determine tier splits based on BM25 scores
    auto bm25_start_time = high_resolution_clock::now();
    auto tier_split = determine_tier_splits(
        partial_result.bm25_stats, num_documents, percentiles, verbose
    );
    auto bm25_end_time = high_resolution_clock::now();
    double bm25_time =
        duration_cast<duration<double>>(bm25_end_time - bm25_start_time)
            .count();

    // Merge partial indices into tiered indices
    auto merge_start_time = high_resolution_clock::now();
    merge_tiered_indices(
        partial_result.partial_index_dirs,
        index_dir,
        tier_split.tier_doc_ids,
        verbose
    );
    auto merge_end_time = high_resolution_clock::now();
    double merge_time =
        duration_cast<duration<double>>(merge_end_time - merge_start_time)
            .count();

    auto total_time =
        counting_total_time + tokenization_time + bm25_time + merge_time;

    if (verbose) {
        cout << "\nTotal time taken: " << total_time << " s" << endl;
        cout << "-> Counting:      " << counting_total_time << " s" << endl;
        cout << "-> Tokenization:  " << tokenization_time << " s" << endl;
        cout << "-> BM25 Scoring:  " << bm25_time << " s" << endl;
        if (merge_time > 0) {
            cout << "-> Merging:       " << merge_time << " s" << endl;
        }

        cout << "\nTiered index created successfully!" << endl;
        for (size_t i = 0; i < tier_split.tier_doc_ids.size(); i++) {
            cout << "Tier " << (i + 1) << ": " << index_dir << "/tier_"
                 << (i + 1) << endl;
        }
    }

    IndexBuildResult result;
    result.total_time = total_time;
    result.counting_time = counting_total_time;
    result.tokenization_time = tokenization_time;
    result.bm25_time = bm25_time;
    result.merge_time = merge_time;
    result.num_documents = num_documents;

    for (size_t i = 0; i < tier_split.tier_doc_ids.size(); i++) {
        result.tier_doc_counts.push_back(
            static_cast<int>(tier_split.tier_doc_ids[i].size())
        );
        result.tier_paths.push_back(index_dir + "/tier_" + to_string(i + 1));
    }

    return result;
}

PYBIND11_MODULE(se_index_builder, m) {
    m.doc() = "Python bindings for building tiered inverted indices";

    py::class_<IndexBuildResult>(m, "IndexBuildResult")
        .def(py::init<>())
        .def_readonly("total_time", &IndexBuildResult::total_time)
        .def_readonly("counting_time", &IndexBuildResult::counting_time)
        .def_readonly("tokenization_time", &IndexBuildResult::tokenization_time)
        .def_readonly("bm25_time", &IndexBuildResult::bm25_time)
        .def_readonly("merge_time", &IndexBuildResult::merge_time)
        .def_readonly("num_documents", &IndexBuildResult::num_documents)
        .def_readonly("tier_doc_counts", &IndexBuildResult::tier_doc_counts)
        .def_readonly("tier_paths", &IndexBuildResult::tier_paths)
        .def("__repr__", [](const IndexBuildResult &r) {
            string repr =
                "<IndexBuildResult total_time=" + std::to_string(r.total_time) +
                "s documents=" + std::to_string(r.num_documents) +
                " tiers=" + std::to_string(r.tier_paths.size());
            for (size_t i = 0; i < r.tier_doc_counts.size(); i++) {
                repr += " tier" + std::to_string(i + 1) + "=" +
                        std::to_string(r.tier_doc_counts[i]);
            }
            repr += ">";
            return repr;
        });

    m.def(
        "build_tiered_index",
        &build_tiered_index,
        py::arg("filename"),
        py::arg("index_dir"),
        py::arg("percentiles") = vector<double>(),
        py::arg("max_memory_mb") = 500,
        py::arg("verbose") = false,
        R"pbdoc(
            Build a tiered inverted index from a TSV file.

            Args:
                filename: Path to the input TSV file with documents (format: doc_id\turl\ttitle\tbody)
                index_dir: Directory where the index will be created (will create tier_1/, tier_2/, etc. subdirectories)
                percentiles: List of percentile thresholds in ascending order (e.g., [0.01, 0.1] for top 1%, next 9%, rest).
                            Empty list (default) creates a single tier with all documents.
                max_memory_mb: Maximum memory to use before writing partial indices (default: 500 MB)
                verbose: Enable verbose output (default: False)

            Returns:
                IndexBuildResult with timing statistics and index paths

            Raises:
                ValueError: If percentiles are not in strictly ascending order or not between 0 and 1

            Examples:
                >>> # Single tier (all documents)
                >>> result = build_tiered_index("data.tsv", "my_index")
                >>> print(result.tier_paths)  # ['my_index/tier_1']
                
                >>> # Two tiers (top 1% and rest)
                >>> result = build_tiered_index("data.tsv", "my_index", percentiles=[0.01])
                >>> print(result.tier_paths)  # ['my_index/tier_1', 'my_index/tier_2']
                
                >>> # Three tiers (top 1%, next 9%, rest)
                >>> result = build_tiered_index("data.tsv", "my_index", percentiles=[0.01, 0.1])
                >>> print(result.tier_paths)  # ['my_index/tier_1', 'my_index/tier_2', 'my_index/tier_3']
          )pbdoc"
    );
}
