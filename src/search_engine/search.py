from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from heapq import merge as heapq_merge
from typing import NewType, Self

from search_engine.query_parser import AndNode, Node, NotNode, OrNode, TextNode
from search_engine_core import Document, InvertedIndex, Tokenizer

DocumentIndex = NewType("DocumentIndex", int)
TitlePosition = NewType("TitlePosition", int)
BodyPosition = NewType("BodyPosition", int)
Token = NewType("Token", str)


def _merge_unique(a: list, b: list) -> list:
    """Merge two sorted lists into a sorted list with duplicates removed."""
    merged = list(heapq_merge(a, b))
    if not merged:
        return merged
    result = [merged[0]]
    for v in merged[1:]:
        if v != result[-1]:
            result.append(v)
    return result


@dataclass
class TokenPostings:
    title_postings: dict[str, list[Document]] = field(default_factory=dict)
    body_postings: dict[str, list[Document]] = field(default_factory=dict)


class DocumentField(StrEnum):
    TITLE = "title"
    BODY = "body"

    def to_int(self) -> int:
        match self:
            case DocumentField.TITLE:
                return 0
            case DocumentField.BODY:
                return 1


class DocumentSet:
    documents: dict[DocumentIndex, tuple[list[TitlePosition], list[BodyPosition]]]
    exclusion_sets: list[set[DocumentIndex]]
    inverted_index: InvertedIndex | None
    tier: int

    def __init__(
        self,
        documents: dict[DocumentIndex, tuple[list[TitlePosition], list[BodyPosition]]]
        | None = None,
        exclusion_sets: list[set[DocumentIndex]] | None = None,
        inverted_index: InvertedIndex | None = None,
        tier: int = -1,
    ) -> None:
        self.documents = documents if documents is not None else dict()
        self.exclusion_sets = exclusion_sets if exclusion_sets is not None else []
        self.inverted_index = inverted_index
        self.tier = tier

    @classmethod
    def from_text(
        cls,
        text: str,
        inverted_index: InvertedIndex,
        tier: int,
        candidate_docs: set | None = None,
    ) -> Self:
        tokens = [token.stemmed for token in Tokenizer().tokenize(text)]
        if len(tokens) == 1:
            token = tokens[0]
            if not inverted_index.contains(token, tier):
                return cls(inverted_index=inverted_index)
            postings = defaultdict(lambda: ([], []))
            posting_lists = inverted_index.get_postings(token, tier)
            if candidate_docs is not None:
                for doc_idx in candidate_docs:
                    if doc_idx in posting_lists.title:
                        postings[doc_idx][0].extend(posting_lists.title[doc_idx])
                    if doc_idx in posting_lists.body:
                        postings[doc_idx][1].extend(posting_lists.body[doc_idx])
            else:
                for doc_idx, positions in posting_lists.title.items():
                    postings[doc_idx][0].extend(positions)
                for doc_idx, positions in posting_lists.body.items():
                    postings[doc_idx][1].extend(positions)
            return cls(documents=postings, inverted_index=inverted_index)
        else:
            if not all(inverted_index.contains(token, tier) for token in tokens):
                return cls(inverted_index=inverted_index)

            posting_cache = TokenPostings()
            for token in tokens:
                posting_lists = inverted_index.get_postings(token, tier)
                posting_cache.title_postings[token] = posting_lists.title
                posting_cache.body_postings[token] = posting_lists.body

            title_sets = [set(posting_cache.title_postings[t].keys()) for t in tokens]
            body_sets = [set(posting_cache.body_postings[t].keys()) for t in tokens]
            if not title_sets:
                return cls(inverted_index=inverted_index)
            doc_idxs = set.intersection(*title_sets) | set.intersection(*body_sets)
            if candidate_docs is not None:
                doc_idxs &= candidate_docs
            postings = defaultdict(lambda: ([], []))
            for doc_idx in doc_idxs:
                for field, doc_postings in [
                    (DocumentField.BODY, posting_cache.body_postings),
                    (DocumentField.TITLE, posting_cache.title_postings),
                ]:
                    token_positions = len(tokens) * [0]
                    while True:
                        token_doc_positions = [
                            doc_postings[token][doc_idx][position]
                            if doc_idx in doc_postings[token]
                            and position < len(doc_postings[token][doc_idx])
                            else -1
                            for (token, position) in zip(tokens, token_positions)
                        ]
                        if -1 in token_doc_positions:
                            break

                        if all(
                            token_doc_positions[i] + 1 == token_doc_positions[i + 1]
                            for i in range(len(token_doc_positions) - 1)
                        ):
                            for token, position in zip(tokens, token_doc_positions):
                                assert position != -1
                                postings[doc_idx][field.to_int()].append(position)
                        min_position_token_idx = token_doc_positions.index(
                            min(token_doc_positions)
                        )
                        token_positions[min_position_token_idx] += 1
            return cls(documents=postings, inverted_index=inverted_index)

    def intersect(self, other: Self) -> Self:
        all_matched_postings = defaultdict(lambda: ([], []))
        for doc_idx in list(self.documents.keys()):
            if doc_idx not in other.documents:
                continue
            first_positions_title, first_positions_body = self.documents[doc_idx]
            second_positions_title, second_positions_body = other.documents[doc_idx]
            all_matched_postings[doc_idx] = (
                list(heapq_merge(first_positions_title, second_positions_title)),
                list(heapq_merge(first_positions_body, second_positions_body)),
            )

        additional_documents: defaultdict[
            DocumentIndex, tuple[list[TitlePosition], list[BodyPosition]]
        ] = defaultdict(lambda: ([], []))
        for documents, exclusion_sets in [
            (self.documents, other.exclusion_sets),
            (other.documents, self.exclusion_sets),
        ]:
            for doc_idx in documents.keys():
                # If already matched by intersection, skip
                if doc_idx in all_matched_postings:
                    continue

                for exclusion_set in exclusion_sets:
                    if doc_idx in exclusion_set:
                        continue
                    additional_documents[doc_idx] = (
                        list(heapq_merge(additional_documents[doc_idx][0], documents[doc_idx][0])),
                        list(heapq_merge(additional_documents[doc_idx][1], documents[doc_idx][1])),
                    )
                    break

        return self.__class__(
            {**all_matched_postings, **additional_documents},
            [
                exclusion_set | other_exclusion_set
                for exclusion_set in self.exclusion_sets
                for other_exclusion_set in other.exclusion_sets
            ],
            self.inverted_index,
        )

    def union(self, other: Self) -> Self:
        all_matched_postings = defaultdict(lambda: ([], []))

        for doc_idx, positions in self.documents.items():
            all_matched_postings[doc_idx] = (
                positions[0],
                positions[1],
            )

        for doc_idx, (title_positions, body_positions) in other.documents.items():
            if doc_idx in all_matched_postings:
                existing_title, existing_body = all_matched_postings[doc_idx]
                all_matched_postings[doc_idx] = (
                    _merge_unique(existing_title, title_positions),
                    _merge_unique(existing_body, body_positions),
                )
            else:
                all_matched_postings[doc_idx] = (
                    title_positions,
                    body_positions,
                )

        return self.__class__(
            all_matched_postings,
            self.exclusion_sets + other.exclusion_sets,
            self.inverted_index,
        )

    def materialize(
        self,
    ) -> dict[str, tuple[list[TitlePosition], list[BodyPosition]]]:
        if len(self.exclusion_sets) > 0:
            raise RuntimeError(
                "Cannot materialize DocumentSet with non-empty exclusion sets"
            )
        # Convert document indices to document IDs
        if self.inverted_index is None:
            # If no index reference, return as-is (shouldn't happen in normal use)
            return self.documents

        result = {}
        for doc_idx, positions in self.documents.items():
            doc = self.inverted_index.get_document(doc_idx)
            result[doc.id] = positions
        return result


def _search_single_index(
    inverted_index: InvertedIndex,
    query: Node,
    tier: int,
    candidate_docs: set | None = None,
) -> DocumentSet:
    match query:
        case AndNode(first_term=first_node, second_term=second_node):
            first_postings = _search_single_index(
                inverted_index, first_node, tier, candidate_docs
            )
            if not first_postings.documents and not first_postings.exclusion_sets:
                return first_postings
            if not first_postings.exclusion_sets:
                right_candidates = set(first_postings.documents.keys())
            else:
                right_candidates = candidate_docs
            second_postings = _search_single_index(
                inverted_index, second_node, tier, right_candidates
            )
            return first_postings.intersect(second_postings)

        case OrNode(first_term=first_node, second_term=second_node):
            first_postings = _search_single_index(
                inverted_index, first_node, tier, candidate_docs
            )
            second_postings = _search_single_index(
                inverted_index, second_node, tier, candidate_docs
            )
            return first_postings.union(second_postings)

        case TextNode(text=text):
            return DocumentSet.from_text(text, inverted_index, tier, candidate_docs)

        case NotNode(node=inner_node):
            inner_postings = _search_single_index(
                inverted_index, inner_node, tier, candidate_docs
            )
            return DocumentSet(
                documents={},
                exclusion_sets=[set(inner_postings.documents.keys())],
                inverted_index=inverted_index,
                tier=tier,
            )

    raise NotImplementedError()


def search(
    inverted_index: InvertedIndex, query: Node, min_results: int = 0
) -> DocumentSet:
    """Tiered search across multiple inverted indices.

    Search each index in order and union results until at least `min_results`
    documents are available or indices are exhausted.
    """
    if inverted_index.num_tiers == 0:
        return DocumentSet(inverted_index=None)

    # Search first index, then progressively search next tiers if needed
    accumulated: DocumentSet | None = None
    for tier in range(inverted_index.num_tiers):
        current = _search_single_index(inverted_index, query, tier)
        if accumulated is None:
            accumulated = current
        else:
            accumulated = accumulated.union(current)

        # Prefer the first tier
        accumulated.inverted_index = inverted_index
        accumulated.tier = 0

        if min_results <= 0 or len(accumulated.documents) >= min_results:
            break

    return accumulated if accumulated is not None else DocumentSet(inverted_index=None)
