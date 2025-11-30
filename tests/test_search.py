import pytest

import search_engine.search as search
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import AndNode, NotNode, OrNode, TextNode


@pytest.fixture(scope="module")
def inverted_index():
    return InvertedIndex.from_file(file_path="data/tiny.txt")


def test_simple_search(inverted_index):
    query = TextNode(text="example")
    result = search.search(inverted_index, query)
    assert result.materialize() == {8: ([], [285, 3241]), 16: ([], [64, 187])}


def test_and_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="hot"),
        second_term=TextNode(text="glowing"),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {0: ([2, 3], [6, 7])}


def test_or_search(inverted_index):
    query = OrNode(
        first_term=TextNode(text="Science"),
        second_term=TextNode(text="Growth"),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        0: ([], [1]),
        10: ([], [1047]),
        13: ([], [152]),
        1: ([], [6]),
        15: ([], [99, 343, 536, 571, 634, 722, 754]),
    }


def test_phrase_search(inverted_index):
    query = TextNode(text="hot glowing")
    result = search.search(inverted_index, query)
    assert result.materialize() == {0: ([2, 3], [6, 7])}


def test_not_search(inverted_index):
    query = NotNode(
        node=TextNode(text="physics"),
    )
    result = search.search(inverted_index, query)
    with pytest.raises(RuntimeError):
        result.materialize()


def test_and_not_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="science"),
        second_term=NotNode(
            node=TextNode(text="physics"),
        ),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        10: ([], [1047]),
        13: ([], [152]),
    }


def test_and_two_nots_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="science"),
        second_term=AndNode(
            NotNode(
                node=TextNode(text="physics"),
            ),
            NotNode(
                node=TextNode(text="Zendesk"),
            ),
        ),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        13: ([], [152]),
    }


def test_and_two_nots_or_one_not_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="science"),
        second_term=OrNode(
            first_term=AndNode(
                NotNode(
                    node=TextNode(text="physics"),
                ),
                NotNode(
                    node=TextNode(text="Zendesk"),
                ),
            ),
            second_term=NotNode(
                node=TextNode(text="physics"),
            ),
        ),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        10: ([], [1047]),
        13: ([], [152]),
    }


def test_or_two_nots_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="science"),
        second_term=OrNode(
            NotNode(
                node=TextNode(text="physics"),
            ),
            NotNode(
                node=TextNode(text="Zendesk"),
            ),
        ),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        0: ([], [1]),
        10: ([], [1047]),
        13: ([], [152]),
    }
