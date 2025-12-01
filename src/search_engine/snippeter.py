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


    def highlight_string(self, title: str, target_tokens: dict[str, list[str]]):
        for search_token in self.tokenized_terms:
            if len(search_token) > 1:
                groups = [
                    '(?:' + '|'.join(map(re.escape, target_tokens.get(tok, [tok]))) + ')'
                    for tok in search_token
                ]

                pattern = r'\b' + r'.{0,5}'.join(groups) + r'\b'
                title = re.sub(
                    pattern,
                    lambda m: f"[bold yellow]{m.group(0)}[/bold yellow]",
                    title,
                    flags=re.IGNORECASE
                )
                continue

            token = search_token[0]
            if token in target_tokens:
                parts = re.split(
                    r'(\[bold yellow\].*?\[/bold yellow\])',
                    title,
                    flags=re.IGNORECASE
                )
                for i, part in enumerate(parts):
                    if part.startswith('[bold yellow]'):
                        continue
                    for orig in target_tokens[token]:
                        parts[i] = re.sub(
                            r'\b' + re.escape(orig) + r'\b',
                            lambda m: f"[bold yellow]{m.group(0)}[/bold yellow]",
                            parts[i],
                            flags=re.IGNORECASE
                        )
                title = ''.join(parts)

        return title
