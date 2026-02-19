import pytest

from search_engine.query_parser import (
    AndNode,
    NotNode,
    OrNode,
    TextNode,
    collect_search_terms,
    content,
    exact,
    parse_query,
    word,
)


def test_word():
    assert word == "john"
    assert word != "john taylor"


def test_exact():
    assert exact == '"john taylor"'
    assert exact == r'"John said \"Hello world\""'
    assert exact != "john"


def test_and_query():
    ast = content.parseString("john AND doe")
    assert ast[0] == AndNode(TextNode("john"), TextNode("doe"))


def test_or_query():
    ast = content.parseString("john OR doe")
    assert ast[0] == OrNode(TextNode("john"), TextNode("doe"))


def test_implicit_or_query():
    ast = content.parseString("john doe")
    assert ast[0] == AndNode(TextNode("john"), TextNode("doe"))


def test_parentheses_with_three_terms():
    query = '(analytics -"old data" & performance)'

    ast = content.parseString(query)

    expected = AndNode(
        TextNode("analytics"),
        AndNode(NotNode(TextNode("old data")), TextNode("performance")),
    )

    assert ast[0] == expected


def test_complex_boolean_with_parentheses_and_negation():
    query = 'emotion & happy OR (sadness -depression) -"freud"'

    ast = content.parseString(query)

    expected = AndNode(
        OrNode(
            AndNode(TextNode("emotion"), TextNode("happy")),
            AndNode(TextNode("sadness"), NotNode(TextNode("depression"))),
        ),
        NotNode(TextNode("freud")),
    )

    assert ast[0] == expected


def test_parse_query_simple_word():
    assert parse_query("hello") == TextNode("hello")


def test_parse_query_and_operator():
    assert parse_query("a AND b") == AndNode(TextNode("a"), TextNode("b"))


def test_parse_query_complex():
    expected = AndNode(
        OrNode(
            AndNode(TextNode("emotion"), TextNode("happy")),
            AndNode(TextNode("sadness"), NotNode(TextNode("depression"))),
        ),
        NotNode(TextNode("freud")),
    )
    assert parse_query('emotion & happy OR (sadness -depression) -"freud"') == expected


def test_collect_search_terms_single():
    assert collect_search_terms(TextNode("x")) == ["x"]


def test_collect_search_terms_nested():
    node = AndNode(
        first_term=TextNode("a"),
        second_term=OrNode(
            first_term=TextNode("b"),
            second_term=TextNode("c"),
        ),
    )
    terms = collect_search_terms(node)
    assert set(terms) == {"a", "b", "c"}
    assert len(terms) == 3


def test_collect_search_terms_empty_not():
    node = NotNode(node=TextNode("excluded"))
    assert collect_search_terms(node) == ["excluded"]


def test_parse_query_empty_string_raises():
    with pytest.raises(Exception):
        parse_query("")
