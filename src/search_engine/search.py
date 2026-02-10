from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NewType, Self

from inverted_index.se_tokenizer import SETokenizer

from search_engine.inverted_index import Document, InvertedIndex
from search_engine.query_parser import AndNode, Node, NotNode, OrNode, TextNode

DocumentIndex = NewType("DocumentIndex", int)
TitlePosition = NewType("TitlePosition", int)
BodyPosition = NewType("BodyPosition", int)
Token = NewType("Token", str)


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

    def __init__(
        self,
        documents: dict[DocumentIndex, tuple[list[TitlePosition], list[BodyPosition]]]
        | None = None,
        exclusion_sets: list[set[DocumentIndex]] | None = None,
        inverted_index: InvertedIndex | None = None,
    ) -> None:
        self.documents = documents if documents is not None else dict()
        self.exclusion_sets = exclusion_sets if exclusion_sets is not None else []
        self.inverted_index = inverted_index

    @classmethod
    def from_text(cls, text: str, inverted_index: InvertedIndex) -> Self:
        tokens = [token.stemmed for token in SETokenizer().tokenize(text)]
        if len(tokens) == 1:
            token = tokens[0]
            if token not in inverted_index.tokens:
                return cls(inverted_index=inverted_index)
            postings = defaultdict(lambda: ([], []))
            title_postings, body_postings = inverted_index.get_postings(token)
            for doc_idx, positions in title_postings.items():
                for pos in positions:
                    postings[doc_idx][DocumentField.TITLE.to_int()].append(pos)
            for doc_idx, positions in body_postings.items():
                for pos in positions:
                    postings[doc_idx][DocumentField.BODY.to_int()].append(pos)
            return cls(documents=postings, inverted_index=inverted_index)
        else:
            if any(token not in inverted_index.tokens for token in tokens):
                return cls(inverted_index=inverted_index)

            posting_cache = TokenPostings()
            for token in tokens:
                title_postings, body_postings = inverted_index.get_postings(token)
                posting_cache.title_postings[token] = title_postings
                posting_cache.body_postings[token] = body_postings

            doc_idxs = {
                doc
                for token in tokens
                for doc in (
                    list(posting_cache.body_postings[token].keys())
                    + list(posting_cache.title_postings[token].keys())
                )
            }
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
                sorted(first_positions_title + second_positions_title),
                sorted(first_positions_body + second_positions_body),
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
                    break

                for exclusion_set in exclusion_sets:
                    if doc_idx in exclusion_set:
                        continue
                    additional_documents[doc_idx] = (
                        sorted(
                            additional_documents[doc_idx][0] + documents[doc_idx][0]
                        ),
                        sorted(
                            additional_documents[doc_idx][1] + documents[doc_idx][1]
                        ),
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
                    sorted(
                        set(existing_title + title_positions),
                    ),
                    sorted(
                        set(existing_body + body_positions),
                    ),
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


def search(inverted_index: InvertedIndex, query: Node) -> DocumentSet:
    match query:
        case AndNode(first_term=first_node, second_term=second_node):
            first_postings = search(inverted_index, first_node)
            second_postings = search(inverted_index, second_node)

            return first_postings.intersect(second_postings)

        case OrNode(first_term=first_node, second_term=second_node):
            first_postings = search(inverted_index, first_node)
            second_postings = search(inverted_index, second_node)

            return first_postings.union(second_postings)

        case TextNode(text=text):
            return DocumentSet.from_text(text, inverted_index)

        case NotNode(node=inner_node):
            inner_postings = search(inverted_index, inner_node)
            return DocumentSet(
                documents={},
                exclusion_sets=[set(inner_postings.documents.keys())],
                inverted_index=inverted_index,
            )

    raise NotImplementedError()
