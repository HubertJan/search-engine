from abc import ABC
from typing import Any, Self

from pyparsing import (
    Forward,
    Group,
    Literal,
    QuotedString,
    Suppress,
    Word,
    ZeroOrMore,
    abstractmethod,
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
    """Node representing logical NOT operation."""

    def __init__(self, operand: Node):
        self.operand = operand

    @classmethod
    def from_tokens(cls, tokens: list[Any]) -> "NotNode":
        return cls(tokens[0])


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
not_expr = NotNode.group(Suppress("-") + (exact | word | bracket_expr))

atom = not_expr | exact | word | bracket_expr

high_and_term = atom + ZeroOrMore(Literal("&") + atom)


def make_and_chain(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    i = 1
    while i < len(tokens):
        if tokens[i] == "&":
            result = AndNode(result, tokens[i + 1])
            i += 2
        else:
            i += 1
    return result


high_and_expr = high_and_term.copy().setParseAction(make_and_chain)

med_and_term = high_and_expr + ZeroOrMore(Literal("AND") + high_and_expr)


def make_and_chain_keyword(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    i = 1
    while i < len(tokens):
        if tokens[i] == "AND":
            result = AndNode(result, tokens[i + 1])
            i += 2
        else:
            i += 1
    return result


med_and_expr = med_and_term.copy().setParseAction(make_and_chain_keyword)


def make_implicit_and(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    for token in tokens[1:]:
        result = AndNode(result, token)
    return result


implicit_and_in_parens = (med_and_expr + ZeroOrMore(med_and_expr)).setParseAction(
    make_implicit_and
)

or_term_in_parens = implicit_and_in_parens + ZeroOrMore(
    Literal("OR") + implicit_and_in_parens
)


def make_or_chain(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    i = 1
    while i < len(tokens):
        if tokens[i] == "OR":
            result = OrNode(result, tokens[i + 1])
            i += 2
        else:
            i += 1
    return result


or_expr_in_parens = or_term_in_parens.copy().setParseAction(make_or_chain)

parenthesized_expression <<= or_expr_in_parens

or_term = med_and_expr + ZeroOrMore(Literal("OR") + med_and_expr)
or_expr = or_term.copy().setParseAction(make_or_chain)


def make_implicit_or(tokens):
    if len(tokens) == 1:
        return tokens[0]
    result = tokens[0]
    for token in tokens[1:]:
        result = OrNode(result, token)
    return result


implicit_or_expr = (or_expr + ZeroOrMore(or_expr)).setParseAction(make_implicit_or)

expression <<= implicit_or_expr

content = expression
