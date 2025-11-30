from collections import defaultdict
from dataclasses import dataclass
from typing import Self

from search_engine.tokenization import DocumentField, iter_tokenized_docs


@dataclass
class Document:
    id: str
    url: str
    title: str
    body: str


class InvertedIndex:
    def __init__(self):
        self.tokens: set[str] = set()
        self.title_postings: dict[str, dict[int, list[int]]] = {}
        self.body_postings: dict[str, dict[int, list[int]]] = {}
        self.documents: list[Document] = []

    def get_postings(self, token: str) -> dict[int, list[int]]:
        title_post = self.title_postings.get(token, {})
        body_post = self.body_postings.get(token, {})
        return title_post, body_post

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
        self.tokens.add(token)
        if document_field == DocumentField.TITLE and token not in self.title_postings:
            self.title_postings[token] = defaultdict(list)
        if document_field == DocumentField.BODY and token not in self.body_postings:
            self.body_postings[token] = defaultdict(list)

        if document_field == DocumentField.TITLE:
            self.title_postings[token][document_idx].append(token_position)
        else:
            self.body_postings[token][document_idx].append(token_position)
