import heapq

import multiprocessing
from enum import StrEnum

import spacy
from tqdm import tqdm

FILENAME = "/sc/home/julian.berg/search-engine/msmarco-docs.tsv"
NUM_ARTICLES = 10000
BATCH_SIZE = 50
NUM_PROCESSES = multiprocessing.cpu_count()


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
    def __init__(self):
        self.token_idxs: dict[str, int] = {}
        self.postings_doc_idxs: list[list[int]] = []
        self.postings_positions: list[list[int]] = []
        self.postings_fields: list[list[DocumentField]] = []
        self.documents: list[list[int]] = []
        self.document_frequencies: list[int] = []

    def add_token(
        self,
        token: str,
        document_idx: int,
        token_postion: int,
        document_field: DocumentField,
        is_new_document: bool,
    ) -> None:
        token_idxs = self.token_idxs
        postings_doc_idxs = self.postings_doc_idxs
        postings_positions = self.postings_positions
        postings_fields = self.postings_fields
        documents = self.documents
        document_frequencies = self.document_frequencies

        token_idx = self.token_idxs.get(token)
        if token_idx is None:
            token_idx = len(self.token_idxs)
            token_idxs[token] = token_idx
            postings_doc_idxs.append([])
            postings_positions.append([])
            postings_fields.append([])
            documents.append([])
            document_frequencies.append(0)

        postings_doc_idxs[token_idx].append(document_idx)
        postings_positions[token_idx].append(token_postion)
        postings_fields[token_idx].append(document_field)

        if is_new_document:
            document_frequencies[token_idx] += 1
            documents[token_idx].append(document_idx)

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


def tokenize_and_normalize_docs(texts: list[str]):
    tokenized_texts = []
    for doc in tqdm(
        nlp.pipe(texts, batch_size=BATCH_SIZE, n_process=NUM_PROCESSES),
        desc="Tokenize documents",
        total=NUM_ARTICLES,
    ):
        tokens = [
            token.lemma_.lower()
            for token in doc
            if not token.is_stop and token.is_alpha
        ]
        tokenized_texts.append(tokens)
    return tokenized_texts


def main() -> None:
    documents = []
    inverted_index = InvertedIndex()
    seen_tokens = set()

    with open(FILENAME, "r", encoding="utf-8") as file:
        for document_idx, line in enumerate(
            tqdm(file, desc="Reading documents", total=NUM_ARTICLES)
        ):
            if not line.strip():
                continue
            row = line.strip().split("\t", 3)
            if len(row) != 4:
                continue
            documents.append(row)
            if document_idx + 1 >= NUM_ARTICLES:
                break

    bodies = [row[3] for row in documents]
    titles = [row[2] for row in documents]

    body_tokens = tokenize_and_normalize_docs(bodies)
    title_tokens = tokenize_and_normalize_docs(titles)

    for bt in body_tokens:
        for token_postion, token in enumerate(bt):
            inverted_index.add_token(
                token=token,
                document_idx=0,  # document_idx,
                token_postion=token_postion,
                document_field=DocumentField.TITLE,
                is_new_document=token not in seen_tokens,
            )
            seen_tokens.add(token)

    for tt in title_tokens:
        for token_postion, token in enumerate(tt):
            inverted_index.add_token(
                token=token,
                document_idx=0,  # document_idx,
                token_postion=token_postion,
                document_field=DocumentField.BODY,
                is_new_document=token not in seen_tokens,
            )
            seen_tokens.add(token)

    # print(inverted_index.search(["star"]))

main()
