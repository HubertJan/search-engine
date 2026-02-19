"""Tests for boolean search operators (AND, OR, NOT, phrase) on tiny and testing indices."""

import pytest

import search_engine.search as search
from search_engine.query_parser import AndNode, NotNode, OrNode, TextNode
from search_engine_core import InvertedIndex


# ---- Tests using tiny_index (from test_search.py) ----


def test_single_term_search(tiny_index: InvertedIndex):
    query = TextNode(text="Pressphoto")
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D2147834": ([], [30]),
    }


def test_and_operator(tiny_index: InvertedIndex):
    query = AndNode(
        first_term=TextNode(text="hot"),
        second_term=TextNode(text="glowing"),
    )
    result = search.search(tiny_index, query)
    assert result.materialize() == {"D1555982": ([0, 1], [3, 4])}


def test_or_operator(tiny_index: InvertedIndex):
    query = OrNode(
        first_term=TextNode(text="Science"),
        second_term=TextNode(text="Humanities"),
    )
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D1555982": ([], [0]),
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }


def test_phrase_search(tiny_index: InvertedIndex):
    query = TextNode(text="eight year")
    result = search.search(tiny_index, query)
    assert result.materialize() == {}


def test_not_operator_alone_raises(tiny_index: InvertedIndex):
    query = NotNode(
        node=TextNode(text="example"),
    )
    result = search.search(tiny_index, query)
    with pytest.raises(RuntimeError):
        result.materialize()


def test_and_not_operator(tiny_index: InvertedIndex):
    query = AndNode(
        first_term=TextNode(text="science"),
        second_term=NotNode(
            node=TextNode(text="physics"),
        ),
    )
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }


def test_and_two_nots(tiny_index: InvertedIndex):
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
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D62203  ": ([], [103]),
    }


def test_nested_and_or_not(tiny_index: InvertedIndex):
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
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }


def test_or_two_nots(tiny_index: InvertedIndex):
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
    result = search.search(tiny_index, query)
    assert result.materialize() == {
        "D1555982": ([], [0]),
        "D2342771": ([], [644]),
        "D62203  ": ([], [103]),
    }


@pytest.mark.parametrize(
    "query,expected_doc_id,test_description",
    [
        (TextNode(text="Dubai"), "D2147834", "Dubai search"),
        (TextNode(text="Roosevelt"), "D1311240", "Roosevelt search"),
        (TextNode(text="Swedish"), "D1050302", "Swedish search"),
        (
            AndNode(
                first_term=TextNode(text="customer"),
                second_term=TextNode(text="service"),
            ),
            "D2342771",
            "customer AND service",
        ),
        (TextNode(text="lice"), "D1359209", "lice search"),
        (TextNode(text="concrete"), "D3085586", "concrete search"),
        (
            AndNode(
                first_term=TextNode(text="tower"),
                second_term=TextNode(text="building"),
            ),
            "D2147834",
            "tower AND building",
        ),
        (
            OrNode(
                first_term=TextNode(text="World"),
                second_term=TextNode(text="War"),
            ),
            "D1311240",
            "World OR War",
        ),
    ],
)
def test_parametrized_queries(
    tiny_index: InvertedIndex, query, expected_doc_id, test_description
):
    result = search.search(tiny_index, query)
    materialized = result.materialize()
    assert expected_doc_id in materialized, f"{test_description} failed"


# ---- Tests using testing_index (from test_toy_search.py) ----


def test_single_term_dog(testing_index: InvertedIndex):
    query = TextNode(text="dog")
    result = search.search(testing_index, query)
    assert result.materialize() == {
        "D1": ([], [0]),
        "D4": ([], [1]),
        "D6": ([], [0]),
        "D7": ([], [0, 1]),
        "D8": ([], [0]),
        "D10": ([], [1]),
        "D13": ([], [2]),
        "D15": ([], [1]),
        "D16": ([], [1, 2]),
        "D17": ([], [1]),
        "D19": ([], [2]),
        "D21": ([], [0]),
        "D22": ([], [0, 2]),
        "D23": ([], [0]),
        "D24": ([], [0, 1]),
        "D25": ([], [0, 1, 2]),
        "D26": ([], [0, 1]),
        "D27": ([], [0]),
        "D28": ([], [0, 2]),
        "D29": ([], [0]),
        "D31": ([], [2]),
        "D33": ([], [1]),
        "D34": ([], [1, 2]),
        "D35": ([], [1]),
        "D37": ([], [2]),
    }


def test_single_term_bites(testing_index: InvertedIndex):
    query = TextNode(text="bites")
    result = search.search(testing_index, query)
    assert result.materialize() == {
        "D2": ([], [0]),
        "D5": ([], [1]),
        "D8": ([], [1]),
        "D9": ([], [0]),
        "D10": ([], [0]),
        "D11": ([], [0, 1]),
        "D14": ([], [2]),
        "D17": ([], [2]),
        "D18": ([], [1]),
        "D19": ([], [1]),
        "D20": ([], [1, 2]),
        "D23": ([], [2]),
        "D26": ([], [2]),
        "D27": ([], [1]),
        "D28": ([], [1]),
        "D29": ([], [1, 2]),
        "D30": ([], [0]),
        "D31": ([], [0]),
        "D32": ([], [0, 2]),
        "D33": ([], [0]),
        "D34": ([], [0]),
        "D35": ([], [0, 2]),
        "D36": ([], [0, 1]),
        "D37": ([], [0, 1]),
        "D38": ([], [0, 1, 2]),
    }


def test_two_term_and(testing_index: InvertedIndex):
    query = AndNode(
        first_term=TextNode(text="dog"),
        second_term=TextNode(text="bites"),
    )
    result = search.search(testing_index, query)
    assert result.materialize() == {
        "D8": ([], [0, 1]),
        "D10": ([], [0, 1]),
        "D17": ([], [1, 2]),
        "D19": ([], [1, 2]),
        "D23": ([], [0, 2]),
        "D26": ([], [0, 1, 2]),
        "D27": ([], [0, 1]),
        "D28": ([], [0, 1, 2]),
        "D29": ([], [0, 1, 2]),
        "D31": ([], [0, 2]),
        "D33": ([], [0, 1]),
        "D34": ([], [0, 1, 2]),
        "D35": ([], [0, 1, 2]),
        "D37": ([], [0, 1, 2]),
    }


def test_three_term_nested_and(testing_index: InvertedIndex):
    query = AndNode(
        first_term=TextNode(text="cat"),
        second_term=AndNode(
            first_term=TextNode(text="dog"),
            second_term=TextNode(text="bites"),
        ),
    )
    result = search.search(testing_index, query)
    assert result.materialize() == {
        "D17": ([], [0, 1, 2]),
        "D19": ([], [0, 1, 2]),
        "D23": ([], [0, 1, 2]),
        "D27": ([], [0, 1, 2]),
        "D31": ([], [0, 1, 2]),
        "D33": ([], [0, 1, 2]),
    }
