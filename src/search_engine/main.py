import heapq
from collections import defaultdict
from enum import StrEnum

import spacy
from tqdm import tqdm

FILENAME = "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"
NUM_ARTICLES = 100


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


class InvertedIndex:
    postings: dict[str, list[tuple[int, int, DocumentField]]] = defaultdict(list)
    documents: dict[str, list[int]] = defaultdict(list)
    term_frequencies: dict[str, dict[int, int]] = defaultdict(
        lambda: defaultdict(lambda: 0)
    )
    document_frequencies: dict[str, int] = defaultdict(lambda: 0)

    def add_token(
        self,
        token: str,
        document_idx: int,
        token_idx: int,
        document_field: DocumentField,
        is_new_document: bool,
    ) -> None:
        self.postings[token].append((document_idx, token_idx, document_field))
        self.term_frequencies[token][document_idx] += 1
        if is_new_document:
            self.document_frequencies[token] += 1
            self.documents[token].append(document_idx)

    def search(self, keywords: list[str]) -> list[int]:
        count_tracker = CountTracker()
        searched_idxs = list()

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


nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def tokenize_and_normalize(text: str) -> list[str]:
    doc = nlp(text)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space
    ]
    return tokens


def main() -> None:
    documents = list()
    inverted_index = InvertedIndex()

    with open(FILENAME, "r", encoding="utf-8") as file:
        for document_idx, line in tqdm(enumerate(file), total=NUM_ARTICLES):
            if not line:
                continue
            row = line.split("\t", 3)
            documents.append(row)

            if document_idx > NUM_ARTICLES:
                break

            tokenized_title = tokenize_and_normalize(row[2])
            seen_tokens = set()
            for token_idx, token in enumerate(tokenized_title):
                inverted_index.add_token(
                    token=token,
                    document_idx=document_idx,
                    token_idx=token_idx,
                    document_field=DocumentField.TITLE,
                    is_new_document=token not in seen_tokens,
                )
                seen_tokens.add(token)
            tokenized_body = tokenize_and_normalize(row[3])
            if document_idx == 0:
                print(tokenized_body)
            for token_idx, token in enumerate(tokenized_body):
                inverted_index.add_token(
                    token=token,
                    document_idx=document_idx,
                    token_idx=token_idx,
                    document_field=DocumentField.BODY,
                    is_new_document=token not in seen_tokens,
                )
                seen_tokens.add(token)

    print(inverted_index.search(["star"]))


main()
