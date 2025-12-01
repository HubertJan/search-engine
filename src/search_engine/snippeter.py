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
        return ""
        window = self.get_snippet(doc.body, doc.body_tokens)
        snippet = f"{window[1]}{window[0]}{window[2]}"
        return self.highlight_string(snippet, doc.body_tokens)


    def get_snippet(self, body: str, target_tokens: dict[str, list[str]]) -> str:
        windows = self.get_body_windows(body)
        counts = []

        search_words: list[str] = []
        for search_phrase in self.tokenized_terms:
            for stem in search_phrase:
                forms = target_tokens.get(stem, [])
                if stem not in forms:
                    forms = forms + [stem]
                search_words.extend(forms)

        search_words = list(dict.fromkeys(search_words))

        for window in windows:
            counts.append(self.score_windows(window[0], search_words))

        max_window_index = counts.index(max(counts, key=lambda x: (x[0], x[1], -x[2])))
        return windows[max_window_index]


    @staticmethod
    def score_windows(window: str, tokens: list[str]):
        total = 0
        last_pos = -1
        lw = window.lower()

        for token in tokens:
            if not token:
                continue
            pat = r'\b' + re.escape(token.lower()) + r'\b'
            matches = list(re.finditer(pat, lw))
            if matches:
                total += len(matches)
                last_pos = max(last_pos, matches[-1].start())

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

        return windows


    def highlight_string(self, string: str, target_tokens: list[str, str]):
        highlight_tokens = set()
        for tokenized_term in self.tokenized_terms:
            if len(tokenized_term) > 0:
                highlight_tokens.update({
                    orig_word
                    for stemmed_token, orig_word in target_tokens
                    if stemmed_token in tokenized_term
                })

        for orig_word in highlight_tokens:
            string = string.replace(orig_word, f"[bold yellow]{orig_word}[/bold yellow]")

        return string
