import search_engine.search as search
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import AndNode, OrNode, TextNode


def test_simple_search():
    query = TextNode(text="example")
    inverted_index = InvertedIndex("tiny.txt")
    result = search.search(inverted_index, query)
    assert result == {8: ([], [284, 3240]), 16: ([], [63, 186])}


def test_and_search():
    query = AndNode(
        first_term=TextNode(text="hot"),
        second_term=TextNode(text="glowing"),
    )
    inverted_index = InvertedIndex("tiny.txt")
    result = search.search(inverted_index, query)
    assert result == {0: ([1, 2], [5, 6])}


def test_or_search():
    query = OrNode(
        first_term=TextNode(text="Science"),
        second_term=TextNode(text="Growth"),
    )
    inverted_index = InvertedIndex("tiny.txt")
    result = search.search(inverted_index, query)
    assert result == {
        0: ([], [0]),
        10: ([], [1046]),
        13: ([], [151]),
        1: ([], [5]),
        15: ([], [98, 342, 535, 570, 633, 721, 753]),
    }


def test_phrase_search():
    query = TextNode(text="hot glowing")
    inverted_index = InvertedIndex("tiny.txt")
    result = search.search(inverted_index, query)
    assert result == {0: ([1], []), 1: ([2], [])}
