from collections import defaultdict
from dataclasses import dataclass

import spacy

from search_engine.inverted_index import DocumentField, InvertedIndex
from search_engine.query_parser import AndNode, Node, OrNode, TextNode


@dataclass
class Posting:
    document_idx: int
    position: int
    field: DocumentField


nlp = spacy.load(name="en_core_web_sm", disable=["parser", "ner"])


def search(
    inverted_index: InvertedIndex, query: Node
) -> dict[int, tuple[list[int], list[int]]]:
    match query:
        case AndNode(first_term=first_node, second_term=second_node):
            first_postings = search(inverted_index, first_node)
            second_postings = search(inverted_index, second_node)
            all_matched_postings = defaultdict(lambda: ([], []))
            for doc_idx in list(first_postings.keys()):
                if doc_idx not in second_postings:
                    continue
                first_positions_title, first_positions_body = first_postings[doc_idx]
                second_positions_title, second_positions_body = second_postings[doc_idx]
                all_matched_postings[doc_idx] = (
                    first_positions_title + second_positions_title,
                    first_positions_body + second_positions_body,
                )
            return all_matched_postings

        case OrNode(first_term=first_node, second_term=second_node):
            first_postings = search(inverted_index, first_node)
            second_postings = search(inverted_index, second_node)
            all_matched_postings = defaultdict(lambda: ([], []))

            for doc_idx, positions in first_postings.items():
                all_matched_postings[doc_idx] = (
                    positions[0],
                    positions[1],
                )

            for doc_idx, (title_positions, body_positions) in second_postings.items():
                if doc_idx in all_matched_postings:
                    existing_title, existing_body = all_matched_postings[doc_idx]
                    all_matched_postings[doc_idx] = (
                        sorted(set(existing_title + title_positions)),
                        sorted(set(existing_body + body_positions)),
                    )
                else:
                    all_matched_postings[doc_idx] = (
                        title_positions,
                        body_positions,
                    )

            return all_matched_postings

        case TextNode(text=text):
            # TODO: Avoid splitting for phrase search
            tokens = [nlp(text=text)[0] for text in text.split()]
            if len(tokens) == 1:
                token = tokens[0].lemma_.lower()
                token_idx = inverted_index.token_idxs.get(token, -1)
                if token_idx == -1:
                    return {}
                postings = defaultdict(lambda: ([], []))
                title_postings = inverted_index.title_postings[token_idx]
                body_postings = inverted_index.body_postings[token_idx]
                for doc_idx, positions in title_postings.items():
                    for pos in positions:
                        postings[doc_idx][DocumentField.TITLE.to_int()].append(pos)
                for doc_idx, positions in body_postings.items():
                    for pos in positions:
                        postings[doc_idx][DocumentField.BODY.to_int()].append(pos)
                return postings
            else:
                tokens = [token.lemma_.lower() for token in tokens]
                token_idxs = [
                    inverted_index.token_idxs.get(token, -1) for token in tokens
                ]
                if any(token_idx == -1 for token_idx in token_idxs):
                    return {}

                doc_idxs = set([
                    doc
                    for token_idx in token_idxs
                    for doc in inverted_index.documents[token_idx]
                ])
                postings = defaultdict(lambda: ([], []))
                for doc_idx in doc_idxs:
                    token_idx_positions = [0 for token_idx in token_idxs]
                    while True:
                        token_doc_positions = [
                            inverted_index.title_postings[token_idx][doc_idx][position]
                            if position
                            < len(inverted_index.title_postings[token_idx][doc_idx])
                            else -1
                            for (token_idx, position) in zip(
                                token_idxs, token_idx_positions
                            )
                        ]
                        if -1 in token_doc_positions:
                            break

                        if all(
                            token_doc_positions[i] + 1 == token_doc_positions[i + 1]
                            for i in range(len(token_doc_positions) - 1)
                        ):
                            for token_idx, position in zip(
                                token_idxs, token_doc_positions
                            ):
                                assert position != -1
                                postings[doc_idx][DocumentField.TITLE.to_int()].append(
                                    position
                                )
                        min_position_token_idx = token_doc_positions.index(
                            min(token_doc_positions)
                        )
                        token_idx_positions[min_position_token_idx] += 1
                return postings

    raise NotImplementedError()
