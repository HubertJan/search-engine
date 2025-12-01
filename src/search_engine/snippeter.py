from enum import StrEnum
import re

from search_engine.persistent_inverted_index import Document
from search_engine.query_parser import Node, TextNode
from search_engine.tokenization import tokenize


class EndType(StrEnum):
    COMPLETE = ""
    INCOMPLETE = "..."


def collect_texts(node: Node) -> list[str]:
    texts = []

    if isinstance(node, TextNode):
        texts.append(node.text)

    for value in node.__dict__.values():
        if isinstance(value, Node):
            texts.extend(collect_texts(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, Node):
                    texts.extend(collect_texts(item))

    return texts


class Snippeter:
    def __init__(self, query: Node):
        self.raw_terms: list[str] = collect_texts(query)
        self.tokenized_terms: list[list[str]] = [
            tokenize(text)
            for text in self.raw_terms
        ]

    def get_highlighted_title(self, doc: Document):
        return self.highlight_string(doc.title, doc.title_tokens)

    def get_highlighted_snippet(self, doc: Document):
        window, snippet_offset = self.get_snippet(doc.body, doc.body_tokens)
        snippet = self.highlight_string(window[0], doc.body_tokens, snippet_offset)
        return f"{window[1]}{snippet}{window[2]}"


    def get_snippet(self, body: str, target_tokens: list[str, int, int]) -> str:
        windows, window_starts = self.get_body_windows(body)
        search_terms = [term[0] for term in self.tokenized_terms]
        body_phrases = [
            body[target_token[1]:target_token[2]]
            for target_token in target_tokens
            if target_token[0] in search_terms
        ]
        rankings = [self.score_windows(window[0], body_phrases) for window in windows]
        max_window_index = rankings.index(max(rankings, key=lambda x: (x[0], x[1], -x[2])))
        return windows[max_window_index], window_starts[max_window_index]


    @staticmethod
    def score_windows(window: str, phrases: list[str]):
        total = 0
        last_pos = -1

        for phrase in phrases:
            if not phrase:
                continue
            total += window.count(phrase)
            pos = window.rfind(phrase)
            if pos > last_pos:
                last_pos = pos

        return (len(window), total, last_pos)


    @staticmethod
    def get_body_windows(body: str, window_size: int = 250):
        n = len(body)
        if n == 0:
            return []
        if n <= window_size:
            return [body]

        starts = [m.start() for m in re.finditer(r'(?:(?<=\s)|^)\S', body)]

        windows = []
        snippet_start = EndType.COMPLETE
        for s in starts:
            end = s + window_size
            if end < n:
                windows.append((body[s:end], snippet_start, EndType.INCOMPLETE))
            else:
                windows.append((body[s:n], snippet_start, EndType.COMPLETE))
            snippet_start = EndType.INCOMPLETE

        return windows, [s for s in starts]


    def highlight_string(self, string: str, target_tokens: list[str, int, int], offset: int = 0):
        highlight_tokens = set()
        for tokenized_term in self.tokenized_terms:
            if len(tokenized_term) == 1:
                highlight_tokens.update({
                    (word_start-offset, word_end-offset)
                    for stemmed_token, word_start, word_end in target_tokens
                    if stemmed_token in tokenized_term
                })
            else:
                term_len = len(tokenized_term)
                target_len = len(target_tokens)

                for i in range(target_len - term_len + 1):
                    if [token[0] for token in target_tokens[i:i + term_len]] == tokenized_term:
                        highlight_tokens.update({
                            (word_start-offset, word_end-offset)
                            for _, word_start, word_end in target_tokens[i:i + term_len]
                        })

        highlight_tokens = [
            highlight_token
            for highlight_token in highlight_tokens
            if highlight_token[0] >= 0 and highlight_token[1] < 250 
        ]


        for start, end in sorted(highlight_tokens, key=lambda x: x[0], reverse=True):
            string = string[:end] + "[/bold yellow]" + string[end:]
            string = string[:start] + "[bold yellow]" + string[start:]

        return string
