import multiprocessing
from tqdm import tqdm
import json
import spacy

ORIGINAL_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"
TOKENIZED_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"

def iter_docs(file_path, max_docs=None):
    with open(file_path, "r", encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            if max_docs is not None and doc_idx >= max_docs:
                break
            row = line.rstrip("\n").split("\t", 3)
            if len(row) != 4:
                continue
            yield row[2], (row[0], row[1], "title")
            yield row[3], (row[0], row[1], "body")


def process_and_write(input_path, output_path, nlp, max_docs=None, batch_size=100, n_process=4):
    """Stream through TSV file, tokenize title and body, and write JSONL."""
    docs_by_id = {}

    with open(output_path, "w", encoding="utf-8") as out_f:
        docs = list(iter_docs(ORIGINAL_FILE, max_docs=max_docs))
        for doc, (doc_id, url, field) in tqdm(
            nlp.pipe(
                docs,
                as_tuples=True,
                batch_size=batch_size,
                n_process=n_process,
            ),
            desc="Processing",
            total=max_docs*2
        ):
            tokens = [token.lemma_.lower() for token in doc if not token.is_stop and token.is_alpha]
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {"id": doc_id, "url": url, "title": None, "body": None}
            docs_by_id[doc_id][field] = tokens

            doc_data = docs_by_id[doc_id]
            if doc_data["title"] is not None and doc_data["body"] is not None:
                json.dump(doc_data, out_f, ensure_ascii=False)
                out_f.write("\n")
                del docs_by_id[doc_id]


def count_samples(input_file):
    with open(input_file, "r", encoding="utf-8") as f:
        lines = len(f.readlines())
    return lines


if __name__ == "__main__":
    # num_samples = count_samples(ORIGINAL_FILE)
    process_and_write(
        input_path=ORIGINAL_FILE,
        output_path=TOKENIZED_FILE,
        nlp=spacy.load("en_core_web_sm", disable=["parser", "ner"]),
        batch_size=50,
        max_docs=3213835,
        n_process=32
    )
