#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "inverted_index_builder.cpp"
#include "progress.h"
#include "tokenizer.cpp"
#include "types.h"

using namespace std;
using namespace std::chrono;
namespace fs = std::filesystem;

int count_documents(
    string filename,
    high_resolution_clock::time_point start_time
) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }

    string line;
    int document_count = 0;
    while (getline(file, line)) {
        ++document_count;
        if (document_count % 10000 == 0) {
            auto current_time = high_resolution_clock::now();
            double elapsed_seconds =
                duration_cast<duration<double>>(current_time - start_time)
                    .count();
            double docs_per_sec = document_count / elapsed_seconds;

            cout << "\rCounting documents... (" << document_count
                 << " counted, " << docs_per_sec << " docs/s)" << flush;
        }
    }

    file.close();
    auto end_time = high_resolution_clock::now();
    double total_time =
        duration_cast<duration<double>>(end_time - start_time).count();
    double final_rate = document_count / total_time;

    cout << "\rCounting documents... (" << document_count << " counted, "
         << final_rate << " docs/s)\n";

    return document_count;
}

InvertedIndex create_index(
    ifstream &file,
    int num_documents,
    high_resolution_clock::time_point start_time,
    const string &index_dir
) {
    int document_idx = 0;
    string line;
    InvertedIndex inverted_index(index_dir);
    SETokenizer tokenizer = SETokenizer();

    Progress progress(num_documents, "Tokenizing documents");

    while (getline(file, line)) {
        stringstream ss(line);
        string doc_id, url, title, body;
        getline(ss, doc_id, '\t');
        getline(ss, url, '\t');
        getline(ss, title, '\t');
        getline(ss, body, '\t');

        vector<StemmedToken> title_tokens = tokenizer.tokenize(title);
        vector<StemmedToken> body_tokens = tokenizer.tokenize(body);

        int doc_index = inverted_index.register_document(
            doc_id, url, title, body, title_tokens, body_tokens
        );

        int token_position = 0;
        for (const StemmedToken &t : title_tokens)
            inverted_index.add_token(
                t, doc_index, token_position++, DocumentField::TITLE
            );

        token_position = 0;
        for (const StemmedToken &t : body_tokens)
            inverted_index.add_token(
                t, doc_index, token_position++, DocumentField::BODY
            );

        progress.update();
    }

    return inverted_index;
}

void merge_indices(
    const vector<string> &partial_index_dirs,
    const string &final_index_dir
) {
    cout << "\nMerging " << partial_index_dirs.size() << " partial indices..."
         << endl;

    fs::create_directories(final_index_dir);

    // Merge documents
    ofstream final_docs_bin(final_index_dir + "/documents.bin", ios::binary);
    ofstream final_docs_idx(final_index_dir + "/documents.idx", ios::binary);

    vector<pair<uint64_t, uint64_t>> all_doc_offsets;
    uint32_t total_docs = 0;

    for (const auto &partial_dir : partial_index_dirs) {
        ifstream docs_bin(partial_dir + "/documents.bin", ios::binary);
        ifstream docs_idx(partial_dir + "/documents.idx", ios::binary);

        if (!docs_bin.is_open() || !docs_idx.is_open()) {
            cerr << "Failed to open documents from " << partial_dir << endl;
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

        // Copy document data and update offsets
        uint64_t current_pos = final_docs_bin.tellp();
        for (const auto &offset : offsets) {
            docs_bin.seekg(offset.first);
            vector<char> buffer(offset.second);
            docs_bin.read(buffer.data(), offset.second);
            final_docs_bin.write(buffer.data(), offset.second);

            all_doc_offsets.emplace_back(current_pos, offset.second);
            current_pos += offset.second;
        }

        total_docs += num_docs;
        docs_bin.close();
        docs_idx.close();
    }

    // Write final documents index
    final_docs_idx.write((char *)&total_docs, sizeof(total_docs));
    for (const auto &offset : all_doc_offsets) {
        final_docs_idx.write((char *)&offset.first, sizeof(uint64_t));
        final_docs_idx.write((char *)&offset.second, sizeof(uint64_t));
    }
    final_docs_bin.close();
    final_docs_idx.close();

    // Merge postings lists
    unordered_map<string, vector<pair<int, string>>> token_to_partial_indices;

    // Read all token dictionaries
    int doc_offset = 0;
    for (size_t idx = 0; idx < partial_index_dirs.size(); idx++) {
        const auto &partial_dir = partial_index_dirs[idx];
        ifstream tokens_idx(partial_dir + "/tokens.idx", ios::binary);

        if (!tokens_idx.is_open()) {
            cerr << "Failed to open tokens.idx from " << partial_dir << endl;
            continue;
        }

        uint32_t num_tokens;
        tokens_idx.read((char *)&num_tokens, sizeof(num_tokens));

        for (uint32_t i = 0; i < num_tokens; i++) {
            uint16_t token_len;
            tokens_idx.read((char *)&token_len, sizeof(token_len));

            string token(token_len, ' ');
            tokens_idx.read(&token[0], token_len);

            uint64_t offset, length;
            tokens_idx.read((char *)&offset, sizeof(offset));
            tokens_idx.read((char *)&length, sizeof(length));

            token_to_partial_indices[token].emplace_back(idx, partial_dir);
        }

        tokens_idx.close();
    }

    // Merge postings for each token
    ofstream final_postings(final_index_dir + "/postings.bin", ios::binary);
    ofstream final_tokens_idx(final_index_dir + "/tokens.idx", ios::binary);

    uint32_t num_unique_tokens = token_to_partial_indices.size();
    final_tokens_idx.write(
        (char *)&num_unique_tokens, sizeof(num_unique_tokens)
    );

    for (const auto &entry : token_to_partial_indices) {
        const string &token = entry.first;
        const auto &partial_info = entry.second;

        uint64_t posting_start = final_postings.tellp();

        // Merge title postings
        unordered_map<int32_t, vector<int32_t>> merged_title;
        // Merge body postings
        unordered_map<int32_t, vector<int32_t>> merged_body;

        int cumulative_doc_offset = 0;
        for (size_t pi = 0; pi < partial_index_dirs.size(); pi++) {
            // Get doc count for this partial index
            ifstream docs_idx(
                partial_index_dirs[pi] + "/documents.idx", ios::binary
            );
            uint32_t num_docs;
            docs_idx.read((char *)&num_docs, sizeof(num_docs));
            docs_idx.close();

            // Check if this token exists in this partial index
            bool found = false;
            for (const auto &p : partial_info) {
                if (p.first == static_cast<int>(pi)) {
                    found = true;
                    break;
                }
            }

            if (found) {
                // Read postings from this partial index
                ifstream tokens_idx(
                    partial_index_dirs[pi] + "/tokens.idx", ios::binary
                );
                ifstream postings(
                    partial_index_dirs[pi] + "/postings.bin", ios::binary
                );

                uint32_t num_tokens;
                tokens_idx.read((char *)&num_tokens, sizeof(num_tokens));

                uint64_t target_offset = 0;
                bool token_found = false;

                for (uint32_t i = 0; i < num_tokens; i++) {
                    uint16_t token_len;
                    tokens_idx.read((char *)&token_len, sizeof(token_len));

                    string current_token(token_len, ' ');
                    tokens_idx.read(&current_token[0], token_len);

                    uint64_t offset, length;
                    tokens_idx.read((char *)&offset, sizeof(offset));
                    tokens_idx.read((char *)&length, sizeof(length));

                    if (current_token == token) {
                        target_offset = offset;
                        token_found = true;
                        break;
                    }
                }

                if (token_found) {
                    postings.seekg(target_offset);

                    // Read title postings
                    int32_t title_size;
                    postings.read((char *)&title_size, sizeof(title_size));
                    for (int32_t i = 0; i < title_size; i++) {
                        int32_t docid, count;
                        postings.read((char *)&docid, sizeof(docid));
                        postings.read((char *)&count, sizeof(count));

                        vector<int32_t> positions(count);
                        postings.read(
                            (char *)positions.data(), count * sizeof(int32_t)
                        );

                        int32_t adjusted_docid = docid + cumulative_doc_offset;
                        merged_title[adjusted_docid] = positions;
                    }

                    // Read body postings
                    int32_t body_size;
                    postings.read((char *)&body_size, sizeof(body_size));
                    for (int32_t i = 0; i < body_size; i++) {
                        int32_t docid, count;
                        postings.read((char *)&docid, sizeof(docid));
                        postings.read((char *)&count, sizeof(count));

                        vector<int32_t> positions(count);
                        postings.read(
                            (char *)positions.data(), count * sizeof(int32_t)
                        );

                        int32_t adjusted_docid = docid + cumulative_doc_offset;
                        merged_body[adjusted_docid] = positions;
                    }
                }

                tokens_idx.close();
                postings.close();
            }

            cumulative_doc_offset += num_docs;
        }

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
        uint16_t token_len = static_cast<uint16_t>(token.size());
        final_tokens_idx.write((char *)&token_len, sizeof(token_len));
        final_tokens_idx.write(token.data(), token_len);
        final_tokens_idx.write((char *)&posting_start, sizeof(posting_start));
        uint64_t posting_length = posting_end - posting_start;
        final_tokens_idx.write((char *)&posting_length, sizeof(posting_length));
    }

    final_postings.close();
    final_tokens_idx.close();

    cout << "Merge complete! Final index written to " << final_index_dir
         << endl;
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <filename> <index directory> "
             << "[max_memory_mb]\n";
        return 1;
    }
    string filename = argv[1];
    string index_dir = argv[2];

    // Default to 500MB, or use provided value
    size_t max_memory_bytes = 500 * 1024 * 1024;
    if (argc >= 4) {
        max_memory_bytes = static_cast<size_t>(stoi(argv[3])) * 1024 * 1024;
    }

    cout << "Building index with memory limit: "
         << (max_memory_bytes / (1024 * 1024)) << " MB" << endl;

    auto counting_start_time = high_resolution_clock::now();
    int num_documents = count_documents(filename, counting_start_time);
    auto counting_end_time = high_resolution_clock::now();
    double counting_total_time =
        duration_cast<duration<double>>(counting_end_time - counting_start_time)
            .count();

    // Build partial indices
    auto tokenization_start_time = high_resolution_clock::now();

    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }

    vector<string> partial_index_dirs;
    int partial_index_count = 0;
    int document_idx = 0;
    string line;

    SETokenizer tokenizer = SETokenizer();

    string current_partial_dir =
        index_dir + "_partial_" + to_string(partial_index_count);
    auto inverted_index = make_unique<InvertedIndex>(current_partial_dir);

    Progress progress(num_documents, "Tokenizing documents");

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
            cout << "\nMemory limit reached ("
                 << (current_memory / (1024 * 1024)) << " MB). "
                 << "Writing partial index " << partial_index_count << " with "
                 << inverted_index->get_doc_count() << " documents..." << endl;

            inverted_index->persist_to_disk();
            partial_index_dirs.push_back(current_partial_dir);

            // Create new index for next batch
            partial_index_count++;
            current_partial_dir =
                index_dir + "_partial_" + to_string(partial_index_count);
            inverted_index = make_unique<InvertedIndex>(current_partial_dir);
        }
    }

    // Persist final partial index if it has documents
    if (inverted_index->get_doc_count() > 0) {
        cout << "\nWriting final partial index " << partial_index_count
             << " with " << inverted_index->get_doc_count() << " documents..."
             << endl;
        inverted_index->persist_to_disk();
        partial_index_dirs.push_back(current_partial_dir);
    }

    file.close();

    auto tokenization_end_time = high_resolution_clock::now();
    double tokenization_total_time =
        duration_cast<duration<double>>(
            tokenization_end_time - tokenization_start_time
        )
            .count();

    // Merge partial indices if we created more than one
    double merge_time = 0.0;
    if (partial_index_dirs.size() > 1) {
        cout << "\nCreated " << partial_index_dirs.size()
             << " partial indices. Starting merge..." << endl;

        auto merge_start_time = high_resolution_clock::now();
        merge_indices(partial_index_dirs, index_dir);
        auto merge_end_time = high_resolution_clock::now();
        merge_time =
            duration_cast<duration<double>>(merge_end_time - merge_start_time)
                .count();

        // Clean up partial indices
        for (const auto &partial_dir : partial_index_dirs) {
            fs::remove_all(partial_dir);
        }
        cout << "Cleaned up partial indices." << endl;
    } else if (partial_index_dirs.size() == 1) {
        // Just rename the single partial index to final index
        cout << "\nOnly one partial index created. Renaming to final index..."
             << endl;
        fs::rename(partial_index_dirs[0], index_dir);
    }

    auto total_time =
        counting_total_time + tokenization_total_time + merge_time;

    cout << "\nTotal time taken: " << total_time << " s" << endl;
    cout << "-> Counting:      " << counting_total_time << " s" << endl;
    cout << "-> Tokenization:  " << tokenization_total_time << " s" << endl;
    if (merge_time > 0) {
        cout << "-> Merging:       " << merge_time << " s" << endl;
    }

    return 0;
}
