#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include "tokenizer.cpp"
#include "inverted_index.cpp"

using namespace std;


int count_documents(string filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }
    
    int document_count = 0;
    string line;
    while (getline(file, line))
        ++document_count;
    file.close();

    return document_count;
}


int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <filename>\n";
        return 1;
    }
    string filename = argv[1];

    cout << "Counting documents..." << endl;
    int num_documents = count_documents(filename);

    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Failed to open file.\n";
        return 1;
    }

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
        
        inverted_index.register_document(document_idx, title, url);
        
        token_position = 0;
        vector<string> title_tokens = tokenizer.tokenize(title);
        for (string title_token : title_tokens) {
            inverted_index.add_token(
                title_token,
                document_idx,
                token_position++,
                DocumentField::TITLE
            );
        };
        
        token_position = 0;
        vector<string> body_tokens = tokenizer.tokenize(body);
        for (string body_token : body_tokens) {
            inverted_index.add_token(
                body_token,
                document_idx,
                token_position++,
                DocumentField::BODY
            );
        };
        
        if (document_idx % (num_documents / 10000) == 0) {
            float progress = (float) document_idx * 100 / num_documents;
            progress = round(progress * 100.0) / 100.0;
            cout << "\rTokenizing " << num_documents << " documents... (" << progress << "% done)" << std::flush;
        }

        document_idx++;
    }

    cout << "\rTokenizing " << num_documents << " documents... (100.00% done)\n" << std::flush;
    file.close();

    return 0;
}
