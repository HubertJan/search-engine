import multiprocessing

import spacy

from search_engine.tokenization import process_and_write

ORIGINAL_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"
TOKENIZED_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"


def main():
    process_and_write(
        input_path=ORIGINAL_FILE,
        output_path=TOKENIZED_FILE,
        nlp=spacy.load("en_core_web_sm", disable=["parser", "ner"]),
        max_docs=100000,
        batch_size=200,
        n_process=multiprocessing.cpu_count(),
    )


if __name__ == "__main__":
    main()
