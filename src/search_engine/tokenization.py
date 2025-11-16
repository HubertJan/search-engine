import json
import multiprocessing
from enum import StrEnum

import spacy
from tqdm import tqdm


def setup_nlp():
    nlp = spacy.load("en_core_web_sm")
    nlp.remove_pipe("lemmatizer")
    nlp.add_pipe("lemmatizer", config={"mode": "lookup"})
    nlp.initialize()

    return nlp


nlp = setup_nlp()


BATCH_SIZE = 1
NUM_PROCESSES = multiprocessing.cpu_count()


class DocumentField(StrEnum):
    TITLE = "title"
    BODY = "body"

    def to_int(self) -> int:
        match self:
            case DocumentField.TITLE:
                return 0
            case DocumentField.BODY:
                return 1


def tokenize_and_save(
    input_path,
    output_path,
    nlp,
    max_docs=None,
    batch_size=100,
    n_process=4,
):
    """Stream through TSV file, tokenize title and body, and write JSONL."""
    docs_by_id = {}

    with open(output_path, "w", encoding="utf-8") as out_f:
        for doc, result in tqdm(
            nlp.pipe(
                iter_docs(input_path, max_docs=max_docs),
                as_tuples=True,
                batch_size=batch_size,
                n_process=n_process,
            ),
            desc="Processing",
            total=max_docs,
        ):
            (doc_id, url, field) = result
            tokens = [
                token.lemma_.lower()
                for token in doc
                if not token.is_stop and token.is_alpha
            ]
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "id": doc_id,
                    "url": url,
                    "title": None,
                    "body": None,
                }
            docs_by_id[doc_id][field.value] = tokens

            doc_data = docs_by_id[doc_id]
            if doc_data["title"] is not None and doc_data["body"] is not None:
                json.dump(doc_data, out_f, ensure_ascii=False)
                out_f.write("\n")
                del docs_by_id[doc_id]


def iter_docs(file_path: str, max_docs: int | None = None):
    with open(file_path, "r", encoding="utf-8") as file:
        for doc_idx, line in enumerate(file):
            if max_docs is not None and doc_idx >= max_docs:
                break
            row = line.rstrip("\n").split("\t", 3)
            if len(row) != 4:
                continue
            yield row[2], (row[0], row[1], DocumentField.TITLE)
            yield row[3], (row[0], row[1], DocumentField.BODY)


def iter_tokenized_docs(file_path: str, document_limit: int | None = None):
    total_texts = (document_limit * 2) if document_limit is not None else None
    with tqdm(total=total_texts, desc="Tokenizing texts", unit="str") as pbar:
        for doc, (doc_idx, _, field) in nlp.pipe(
            iter_docs(file_path, max_docs=document_limit),
            as_tuples=True,
            batch_size=BATCH_SIZE,
            n_process=NUM_PROCESSES,
        ):
            for offset, token in enumerate(doc):
                if not token.is_stop and token.is_alpha:
                    yield doc_idx, field, offset, token.lemma_

            pbar.update(1)


def tokenize_with_lemmas(text: str) -> list[str]:
    return [text_token.lemma_ for text_token in nlp(text)]
