from search_engine.persistent_inverted_index import Document
from search_engine.query_parser import Node, TextNode
from search_engine.tokenization import tokenize
import re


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

    def get_highlighted_title(self, document: Document):
        title = document.title
        for search_token in self.tokenized_terms:
            if len(search_token) > 1:
                pattern = r"\b" + r"\s+".join(re.escape(t) for t in search_token) + r"\b"
                title = re.sub(pattern,
                               lambda m: f"[bold yellow]{m.group(0)}[/bold yellow]",
                               title,
                               flags=re.IGNORECASE)
                continue

            # single-token (original behavior)
            tok = search_token[0]
            if tok in document.title_tokens.keys():
                for bold_text in document.title_tokens[tok]:
                    title = title.replace(bold_text, f"[bold yellow]{bold_text}[/bold yellow]")
        return title
