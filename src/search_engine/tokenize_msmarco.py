import multiprocessing
from tqdm import tqdm
from enum import StrEnum
import json
import spacy

ORIGINAL_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"
TOKENIZED_FILE = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"

class DocumentField(StrEnum):
    TITLE = "title"
    BODY = "body"


def iter_docs(file_path, max_docs=None):
    with open(file_path, "r", encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            if max_docs is not None and doc_idx >= max_docs:
                break
            row = line.rstrip("\n").split("\t", 3)
            if len(row) != 4:
                continue
            yield row[2], (row[0], row[1], DocumentField.TITLE)
            yield row[3], (row[0], row[1], DocumentField.BODY)


def process_and_write(input_path, output_path, nlp, max_docs=None, batch_size=100, n_process=4):
    """Stream through TSV file, tokenize title and body, and write JSONL."""
    docs_by_id = {}

    with open(output_path, "w", encoding="utf-8") as out_f:
        for doc, (doc_id, url, field) in tqdm(
            nlp.pipe(
                iter_docs(input_path, max_docs=max_docs),
                as_tuples=True,
                batch_size=batch_size,
                n_process=n_process,
            ),
            desc="Processing",
            total=max_docs
        ):
            tokens = [token.lemma_.lower() for token in doc if not token.is_stop and token.is_alpha]
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {"id": doc_id, "url": url, "title": None, "body": None}
            docs_by_id[doc_id][field.value] = tokens

            doc_data = docs_by_id[doc_id]
            if doc_data["title"] is not None and doc_data["body"] is not None:
                json.dump(doc_data, out_f, ensure_ascii=False)
                out_f.write("\n")
                del docs_by_id[doc_id]


process_and_write(
    input_path=ORIGINAL_FILE,
    output_path=TOKENIZED_FILE,
    nlp=spacy.load("en_core_web_sm", disable=["parser", "ner"]),
    max_docs=100000,
    batch_size=200,
    n_process=multiprocessing.cpu_count()
)
