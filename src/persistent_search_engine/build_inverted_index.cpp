#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "inverted_index.cpp"
#include "tokenizer.cpp"
#include "types.h"

using namespace std;
using namespace std::chrono;

int count_documents(string filename, high_resolution_clock::time_point start_time) {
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
            double elapsed_seconds = duration_cast<duration<double>>(current_time - start_time).count();
            double docs_per_sec = document_count / elapsed_seconds;

            cout << "\rCounting documents... (" << document_count << " counted, "
                 << docs_per_sec << " docs/s)" << flush;
        }
    }

    file.close();
    auto end_time = high_resolution_clock::now();
    double total_time = duration_cast<duration<double>>(end_time - start_time).count();
    double final_rate = document_count / total_time;

    cout << "\rCounting documents... (" << document_count << " counted, "
         << final_rate << " docs/s)\n";

    return document_count;
}

InvertedIndex create_index(ifstream &file, int num_documents, high_resolution_clock::time_point start_time) {
    int document_idx = 0;
    int token_position = 0;
    string line;
    InvertedIndex inverted_index = InvertedIndex();
    SETokenizer tokenizer = SETokenizer();

    while (getline(file, line)) {
        stringstream ss(line);
        string doc_id, url, title, body;
        getline(ss, doc_id, '\t');
        getline(ss, url, '\t');
        getline(ss, title, '\t');
        getline(ss, body, '\t');
        
        inverted_index.register_document(doc_id, url, title);
        
        token_position = 0;
        vector<TokenTriple> title_tokens = tokenizer.tokenize(title);
        for (TokenTriple title_token : title_tokens) {
            inverted_index.add_token(
                title_token,
                document_idx,
                token_position++,
                DocumentField::TITLE
            );
        };
        
        token_position = 0;
        vector<TokenTriple> body_tokens = tokenizer.tokenize(body);
        for (TokenTriple body_token : body_tokens) {
            inverted_index.add_token(
                body_token,
                document_idx,
                token_position++,
                DocumentField::BODY
            );
        };
        
        int update_interval = max(1, num_documents / 10000);
        if (document_idx % update_interval == 0 || document_idx == num_documents) {
            float progress = (float)document_idx * 100 / num_documents;

            auto current_time = high_resolution_clock::now();
            double elapsed_seconds = duration_cast<duration<double>>(current_time - start_time).count();
            double docs_per_sec = document_idx / max(elapsed_seconds, 1e-6);

            int elapsed_hours = int(elapsed_seconds / 3600);
            elapsed_seconds -= elapsed_hours * 3600;
            int elapsed_minutes = elapsed_seconds / 60;
            elapsed_seconds -= elapsed_minutes * 60;
            int remaining_seconds = int((num_documents - document_idx) / docs_per_sec);
            int remaining_hours = int(remaining_seconds / 3600);
            remaining_seconds -= remaining_hours * 3600;
            int remaining_minutes = remaining_seconds / 60;
            remaining_seconds -= remaining_minutes * 60;

            cout << "\r" << string(100, ' ') << "\r";
            cout << "\rTokenizing documents... ("
                 << fixed << setprecision(2)
                 << progress << "% done, "
                 << docs_per_sec << " docs/s, "
                 << setw(2) << setfill('0') << elapsed_hours << ":"
                 << setw(2) << setfill('0') << elapsed_minutes << ":"
                 << setw(2) << setfill('0') << int(elapsed_seconds) << " running, "
                 << setw(2) << setfill('0') << remaining_hours << ":"
                 << setw(2) << setfill('0') << remaining_minutes << ":"
                 << setw(2) << setfill('0') << remaining_seconds
                 << " remaining)" << flush;
        }
        document_idx++;
    }
    cout << "\n";

    return inverted_index;
}



int main(int argc, char* argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <filename> <index directory> " << "\n";
        return 1;
    }
    string filename = argv[1];
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }
    
    auto counting_start_time = high_resolution_clock::now();
    int num_documents = count_documents(filename, counting_start_time);
    auto counting_end_time = high_resolution_clock::now();
    double counting_total_time = duration_cast<duration<double>>(counting_end_time - counting_start_time).count();

    auto tokenization_start_time = high_resolution_clock::now();
    InvertedIndex inverted_index = create_index(file, num_documents, tokenization_start_time);
    auto tokenization_end_time = high_resolution_clock::now();
    double tokenization_total_time = duration_cast<duration<double>>(tokenization_end_time - tokenization_start_time).count();

    file.close();
    
    cout << "Writing Index to Disk..." << endl;
    auto saving_start_time = high_resolution_clock::now();
    inverted_index.persist_to_disk(argv[2]);
    auto saving_end_time = high_resolution_clock::now();
    double saving_total_time = duration_cast<duration<double>>(saving_end_time - saving_start_time).count();
    
    auto total_time = counting_total_time + tokenization_total_time + saving_total_time;

    cout << "Total time taken:   " << total_time << " s" << endl;
    cout << "-> Counting:        " << counting_total_time << " s" << endl;
    cout << "-> Tokenization:    " << tokenization_total_time << " s" << endl;
    cout << "-> Writing to Disk: " << saving_total_time << " s" << endl;

    return 0;
}
