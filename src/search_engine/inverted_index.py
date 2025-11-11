import heapq
import json
import multiprocessing
from collections import defaultdict
from enum import StrEnum
from typing import Self

import spacy
from tqdm import tqdm

FILENAME = "/sc/home/julian.berg/search-engine/msmarco-docs-tokenized.jsonl"
NUM_ARTICLES = 100000


class CountTracker:
    def __init__(self):
        self.counts = {}
        self.max_counts = {}
        self.min_heap = []
        self.active = set()

    def add(self, key, max_count):
        if key in self.counts:
            raise ValueError(f"Index '{key}' already exists.")
        self.counts[key] = 0
        self.max_counts[key] = max_count
        heapq.heappush(self.min_heap, (0, key))
        if max_count > 0:
            self.active.add(key)

    def _clean_heap(self):
        while self.min_heap:
            count, key = self.min_heap[0]
            if self.counts[key] != count or key not in self.active:
                heapq.heappop(self.min_heap)
            else:
                break

    def get_smallest(self):
        self._clean_heap()
        if not self.min_heap:
            return None
        return self.min_heap[0][1]

    def increase_smallest(self):
        key = self.get_smallest()
        if key is None:
            return None
        self.counts[key] += 1
        if self.counts[key] >= self.max_counts[key]:
            self.active.discard(key)
        heapq.heappush(self.min_heap, (self.counts[key], key))
        return key

    def increase_all(self):
        changed = False
        for key in list(self.active):
            if self.counts[key] < self.max_counts[key]:
                self.counts[key] += 1
                changed = True
                if self.counts[key] >= self.max_counts[key]:
                    self.active.discard(key)
                heapq.heappush(self.min_heap, (self.counts[key], key))
        if not changed:
            self.min_heap.clear()
        return changed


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
    def __init__(
        self,
    ):
        self.token_idxs: dict[str, int] = {}
        self.title_postings: list[dict[int, list[int]]] = []
        self.body_postings: list[dict[int, list[int]]] = []
        self.documents: list[set[int]] = []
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
        self._load_urls(
            file_path,
            document_limit,
        )
        self._load_titles(
            file_path,
            document_limit,
        )

    def build_from_tokenized_file(self, file_path: str, document_limit: int | None):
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
            self._compute_frequencies()
            self._load_urls_from_tokenized_file(file_path, document_limit)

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

    def _load_urls(self, file_path: str, document_limit: int | None):
        with open(file_path, "r", encoding="utf-8") as file:
            for doc_idx, line in enumerate(file):
                if document_limit is not None and doc_idx >= document_limit:
                    break
                row = line.rstrip("\n").split("\t", 3)
                if len(row) != 4:
                    continue
                self.urls.append(row[1])

    def _load_titles(self, file_path: str, document_limit: int | None):
        with open(file_path, "r", encoding="utf-8") as file:
            for doc_idx, line in enumerate(file):
                if document_limit is not None and doc_idx >= document_limit:
                    break
                row = line.rstrip("\n").split("\t", 3)
                if len(row) != 4:
                    continue
                self.titles.append(row[2])

    def _load_titles_from_tokenized_file(
        self, file_path: str, document_limit: int | None
    ):
        with open(file_path, "r", encoding="utf-8") as file:
            for document_idx, line in enumerate(file):
                if document_limit and document_idx >= document_limit:
                    break
                record = json.loads(line)
                self.titles.append(record["title"])

    def _load_urls_from_tokenized_file(
        self, file_path: str, document_limit: int | None
    ):
        with open(file_path, "r", encoding="utf-8") as file:
            for document_idx, line in enumerate(file):
                if document_limit and document_idx >= document_limit:
                    break
                record = json.loads(line)
                self.urls.append(record["url"])

    def search(self, keywords: list[str]) -> list[int]:
        count_tracker = CountTracker()
        searched_idxs = list()

        for i, keyword in enumerate(keywords):
            keywords[i] = self.token_idxs[keyword]

        for keyword in keywords:
            count_tracker.add(keyword, len(self.documents[keyword]))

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


nlp = spacy.load(name="en_core_web_sm", disable=["parser", "ner"])


BATCH_SIZE = 1
NUM_PROCESSES = multiprocessing.cpu_count()


def iter_docs(file_path: str, max_docs: int | None = None):
    with open(file_path, "r", encoding="utf-8") as file:
        for doc_idx, line in enumerate(file):
            if max_docs is not None and doc_idx >= max_docs:
                break
            row = line.rstrip("\n").split("\t", 3)
            if len(row) != 4:
                continue
            yield row[2], (doc_idx, DocumentField.TITLE)
            yield row[3], (doc_idx, DocumentField.BODY)


def iter_tokenized_docs(file_path: str, document_limit: int | None = None):
    total_texts = (document_limit * 2) if document_limit is not None else None
    with tqdm(total=total_texts, desc="Tokenizing texts", unit="str") as pbar:
        for doc, (doc_idx, field) in nlp.pipe(
            iter_docs(file_path, max_docs=document_limit),
            as_tuples=True,
            batch_size=BATCH_SIZE,
            n_process=NUM_PROCESSES,
        ):
            for offset, token in enumerate(doc):
                if not token.is_stop and token.is_alpha:
                    yield doc_idx, field, offset, token.lemma_.lower()

            pbar.update(1)


def main():
    inverted_index = InvertedIndex.from_tokenized_file(
        file_path=FILENAME,
        document_limit=NUM_ARTICLES,
    )

    for i in inverted_index.search(["area"]):
        print(inverted_index.urls[i])


if __name__ == "__main__":
    main()
