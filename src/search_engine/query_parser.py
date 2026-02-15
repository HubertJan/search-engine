from abc import ABC
from typing import Any, Self

from pyparsing import (
    abstractmethod,
    Forward,
    Group,
    infixNotation,
    opAssoc,
    QuotedString,
    Suppress,
    Word,
    ZeroOrMore,
)

unicode_printables = "".join(chr(c) for c in range(65536) if not chr(c).isspace())


class Node(ABC):
    def __eq__(self, other: object) -> bool:
        return isinstance(other, self.__class__) and self.__dict__ == other.__dict__

    def __repr__(self) -> str:
        class_name = self.__class__.__name__
        attrs = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"{class_name}({attrs})"

    @classmethod
    def group(cls, expr):
        def group_action(original_string: str, l, tokens):  # noqa: E741
            try:
                lst = tokens[0].asList()
            except (IndexError, AttributeError):
                lst = tokens
            return [cls.from_tokens(lst)]

        return Group(expr).setParseAction(group_action)

    @classmethod
    @abstractmethod
    def from_tokens(cls, tokens: list[Any]) -> Self:
        pass


class TextNode(Node):
    def __init__(self, text: str):
        self.text = text

    @classmethod
    def from_tokens(cls, tokens: list[Any]) -> Self:
        return cls(tokens[0])


class BinaryNode(Node):
    def __init__(self, first_term: Node, second_term: Node):
        self.first_term = first_term
        self.second_term = second_term

    @classmethod
    def from_tokens(cls, tokens: list[Any]) -> Self:
        return cls(tokens[0], tokens[2])


class AndNode(BinaryNode):
    pass


class OrNode(BinaryNode):
    pass


class NotNode(Node):
    def __init__(self, node: Node):
        self.node = node

    @classmethod
    def from_tokens(cls, tokens: list[Any]) -> Self:
        return cls(tokens[1])


expression = Forward()
parenthesized_expression = Forward()

word_chars = (
    unicode_printables.replace("()", "")
    .replace("&", "")
    .replace("-", "")
    .replace('"', "")
)
word = TextNode.group(Word(word_chars))
exact = TextNode.group(QuotedString('"', unquoteResults=True, escChar="\\"))

bracket_expr = Suppress("(") + parenthesized_expression + Suppress(")")

base_atom = exact | word | bracket_expr


def make_binary_chain(tokens, node_class):
    result = tokens[0]
    for i in range(1, len(tokens), 2):
        result = node_class(result, tokens[i + 1])
    return result


def make_not_node(tokens):
    return NotNode(tokens[1])


def make_implicit_and(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    for token in tokens[1:]:
        result = AndNode(result, token)
    return result


def make_implicit_or(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    for token in tokens[1:]:
        result = OrNode(result, token)
    return result


explicit_expr = infixNotation(
    base_atom,
    [
        ("&", 2, opAssoc.LEFT, lambda t: make_binary_chain(t[0], AndNode)),
        ("-", 1, opAssoc.RIGHT, lambda t: make_not_node(t[0])),
        ("NOT", 1, opAssoc.RIGHT, lambda t: make_not_node(t[0])),
        ("AND", 2, opAssoc.LEFT, lambda t: make_binary_chain(t[0], AndNode)),
        ("OR", 2, opAssoc.LEFT, lambda t: make_binary_chain(t[0], OrNode)),
    ],
)

implicit_and_expr = (explicit_expr + ZeroOrMore(explicit_expr)).setParseAction(
    make_implicit_and
)

parenthesized_expression <<= implicit_and_expr
expression <<= implicit_and_expr
content = expression


def parse_query(query: str) -> Node:
    ast = content.parseString(query)
    assert len(ast) == 1
    node = ast[0]
    assert isinstance(node, Node)
    return node


def collect_search_terms(node: Node) -> list[str]:
    search_terms = []

    if isinstance(node, TextNode):
        search_terms.append(node.text)

    for value in node.__dict__.values():
        if isinstance(value, Node):
            search_terms.extend(collect_search_terms(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, Node):
                    search_terms.extend(collect_search_terms(item))

    return search_terms
