from collections import defaultdict
from typing import Self

from search_engine.tokenization import DocumentField, iter_tokenized_docs

FILENAME = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"
NUM_ARTICLES = 100000


class Document:
    def __init__(self, title: str, url: str):
        self.title = title
        self.url = url


class InvertedIndex:
    def __init__(
        self,
    ):
        self.token_idxs: dict[str, int] = {}
        self.title_postings: list[dict[int, list[int]]] = []
        self.body_postings: list[dict[int, list[int]]] = []
        self.documents: list[Document] = []


    @classmethod
    def from_file(
        cls,
        file_path: str,
        document_limit: int | None = None,
    ) -> Self:
        inverted_index = cls()
        inverted_index.build_from_file(
            file_path,
            document_limit,
        )
        return inverted_index


    def build_from_file(self, file_path: str, document_limit: int | None):
        for doc_idx, field, token_position, token in iter_tokenized_docs(
            file_path, document_limit
        ):
            self._add_token(
                token=token,
                document_idx=doc_idx,
                token_position=token_position,
                document_field=field,
            )

        with open(file_path, "r", encoding="utf-8") as file:
            for doc_idx, line in enumerate(file):
                if document_limit is not None and doc_idx >= document_limit:
                    break
                row = line.rstrip("\n").split("\t", 3)
                if len(row) != 4:
                    continue
                self.documents.append(Document(title=row[2], url=row[1]))


    def _add_token(
        self,
        token: str,
        document_idx: int,
        token_position: int,
        document_field: DocumentField,
    ) -> None:
        token_idx = self.token_idxs.get(token)
        if token_idx is None:
            token_idx = len(self.token_idxs)
            self.token_idxs[token] = token_idx
            self.title_postings.append(defaultdict(list))
            self.body_postings.append(defaultdict(list))

        if document_field == DocumentField.TITLE:
            self.title_postings[token_idx][document_idx].append(token_position)
        else:
            self.body_postings[token_idx][document_idx].append(token_position)
