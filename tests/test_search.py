import pytest

import search_engine.search as search
from inverted_index import build_tiered_index
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import AndNode, NotNode, OrNode, TextNode


@pytest.fixture(scope="module")
def inverted_index():
    result = build_tiered_index(
        filename="/Users/huberttomaszczak/Documents/GitHub/search-engine/data/tiny.txt",
        index_dir="/Users/huberttomaszczak/Documents/GitHub/search-engine/data/tiny_index_cpp",
        percentiles=[],
        verbose=False,
    )
    assert len(result.tier_paths) == 1
    tier_path = result.tier_paths[0]
    return InvertedIndex.from_directory(index_directory=tier_path)


def test_simple_search(inverted_index):
    query = TextNode(text="Pressphoto")
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        "D2147834": ([], [30]),
    }


def test_and_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="hot"),
        second_term=TextNode(text="glowing"),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {"D1555982": ([0, 1], [3, 4])}


def test_or_search(inverted_index):
    query = OrNode(
        first_term=TextNode(text="Science"),
        second_term=TextNode(text="Humanities"),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        "D1555982": ([], [0]),
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }


def test_phrase_search(inverted_index):
    query = TextNode(text="eight year")
    result = search.search(inverted_index, query)
    assert result.materialize() == {}


def test_not_search(inverted_index):
    query = NotNode(
        node=TextNode(text="example"),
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
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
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
        "D62203  ": ([], [103]),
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
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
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
        "D1555982": ([], [0]),
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }
