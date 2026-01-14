from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import Self


@dataclass
class Document:
    id: str
    url: str
    title: str
    body: str


class DocumentField(StrEnum):
    TITLE = "title"
    BODY = "body"

    def to_int(self) -> int:
        match self:
            case DocumentField.TITLE:
                return 0
            case DocumentField.BODY:
                return 1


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
