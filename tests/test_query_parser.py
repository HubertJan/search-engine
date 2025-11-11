from search_engine.query_parser import (
    AndNode,
    NotNode,
    OrNode,
    TextNode,
    content,
    exact,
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


def test_and_not():
    query = "president AND NOT cat"

    ast = content.parseString(query)

    expected = AndNode(
        OrNode(
            AndNode(TextNode("emotion"), TextNode("happy")),
            AndNode(TextNode("sadness"), NotNode(TextNode("depression"))),
        ),
        NotNode(TextNode("freud")),
    )

    assert ast[0] == expected
