import heapq
import json
from collections import defaultdict
from typing import Self
from warnings import deprecated

from tqdm import tqdm

from search_engine.tokenization import DocumentField, iter_tokenized_docs

FILENAME = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"
NUM_ARTICLES = 100000


class InvertedIndex:
    def __init__(
        self,
    ):
        self.token_idxs: dict[str, int] = {}
        self.title_postings: list[dict[int, list[int]]] = []
        self.body_postings: list[dict[int, list[int]]] = []
        self.documents: list[list[int]] = []
        self.document_frequencies: list[int] = []
        self.docu: list[set[int]] = []
        self.urls: list[str] = []
        self.titles: list[str] = []

    @classmethod
    def from_tokenized_file(
        cls,
        file_path: str,
        document_limit: int | None = None,
    ) -> Self:
        inverted_index = cls()
        inverted_index.build_from_tokenized_file(
            file_path,
            document_limit,
        )
        return inverted_index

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
        self._compute_frequencies()

        with open(file_path, "r", encoding="utf-8") as file:
            for doc_idx, line in enumerate(file):
                if document_limit is not None and doc_idx >= document_limit:
                    break
                row = line.rstrip("\n").split("\t", 3)
                if len(row) != 4:
                    continue
                self.urls.append(row[1])
                self.titles.append(row[2])

    def build_from_tokenized_file(
        self,
        file_path: str,
        document_limit: int | None,
    ):
        with open(file_path, "r", encoding="utf-8") as file:
            for document_idx, line in tqdm(enumerate(file), total=document_limit):
                if document_limit and document_idx >= document_limit:
                    break
                record = json.loads(line)
                for token_pos, title_token in enumerate(record["title"]):
                    self._add_token(
                        token=title_token,
                        document_idx=document_idx,
                        token_position=token_pos,
                        document_field=DocumentField.TITLE,
                    )
                for token_pos, body_token in enumerate(record["body"]):
                    self._add_token(
                        token=body_token,
                        document_idx=document_idx,
                        token_position=token_pos,
                        document_field=DocumentField.BODY,
                    )
                self.urls.append(record["url"])
                self.titles.append(record["title"])
            self._compute_frequencies()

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
            self.documents.append(list())
            self.docu.append(set())

        self.docu[token_idx].add(document_idx)
        if document_field == DocumentField.TITLE:
            self.title_postings[token_idx][document_idx].append(token_position)
        else:
            self.body_postings[token_idx][document_idx].append(token_position)

    def _compute_frequencies(self):
        for i, d in enumerate(self.docu):
            self.documents[i] = list(d)

    @deprecated("Use search from search module instead.")
    def search(self, keywords: list[str]) -> list[int]:
        count_tracker = CountTracker()
        searched_idxs = list()
        tokenized_keywords = [self.token_idxs[keyword] for keyword in keywords]

        for keyword in tokenized_keywords:
            count_tracker.add(
                keyword,
                len(self.documents[keyword]),
            )

        while count_tracker.get_smallest():
            document_idxs = [
                self.documents[keyword][keyword_idx]
                for keyword, keyword_idx in count_tracker.counts.items()
            ]
            if all(document_idx == document_idxs[0] for document_idx in document_idxs):
                searched_idxs.append(document_idxs[0])
                count_tracker.increase_all()
            else:
                count_tracker.increase_smallest()

        return searched_idxs
