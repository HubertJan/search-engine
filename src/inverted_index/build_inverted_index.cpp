#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "inverted_index.cpp"
#include "progress.h"
#include "tokenizer.cpp"
#include "types.h"

using namespace std;
using namespace std::chrono;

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

int main(int argc, char *argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <filename> <index directory> "
             << "\n";
        return 1;
    }
    string filename = argv[1];
    string index_dir = argv[2];

    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }

    auto counting_start_time = high_resolution_clock::now();
    int num_documents = count_documents(filename, counting_start_time);
    auto counting_end_time = high_resolution_clock::now();
    double counting_total_time =
        duration_cast<duration<double>>(counting_end_time - counting_start_time)
            .count();

    auto tokenization_start_time = high_resolution_clock::now();
    InvertedIndex inverted_index =
        create_index(file, num_documents, tokenization_start_time, index_dir);
    auto tokenization_end_time = high_resolution_clock::now();
    double tokenization_total_time =
        duration_cast<duration<double>>(
            tokenization_end_time - tokenization_start_time
        )
            .count();

    auto total_time = counting_total_time + tokenization_total_time;

    cout << "Total time taken: " << total_time << " s" << endl;
    cout << "-> Counting:      " << counting_total_time << " s" << endl;
    cout << "-> Tokenization:  " << tokenization_total_time << " s" << endl;

    file.close();

    inverted_index.persist_to_disk();

    return 0;
}
