from pathlib import Path
import pytest

import search_engine.search as search
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import AndNode, TextNode
from search_engine_core import build_tiered_index

@pytest.fixture(scope="module")
def inverted_index():
    result = build_tiered_index(
        filename=str(Path(__file__).parent / "data" / "testing.tsv"),
        index_dir=str(Path(__file__).parents[1] / "indexes" / "test_index"),
        percentiles=[],
        verbose=False,
    )
    assert len(result.tier_paths) == 1
    tier_path = result.tier_paths[0]
    return InvertedIndex.from_directory(index_dir=tier_path)


def test_dog_search(inverted_index):
    query = TextNode(text="dog")
    result = search.search(inverted_index, query)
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


def test_bites_search(inverted_index):
    query = TextNode(text="bites")
    result = search.search(inverted_index, query)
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


def test_dog_and_bite_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="dog"),
        second_term=TextNode(text="bites"),
    )
    result = search.search(inverted_index, query)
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


def test_cat_dog_bite_search(inverted_index):
    query = AndNode(
        first_term=TextNode(text="cat"),
        second_term=AndNode(
            first_term=TextNode(text="dog"),
            second_term=TextNode(text="bites"),
        ),
    )
    result = search.search(inverted_index, query)
    assert result.materialize() == {
        "D17": ([], [0, 1, 2]),
        "D19": ([], [0, 1, 2]),
        "D23": ([], [0, 1, 2]),
        "D27": ([], [0, 1, 2]),
        "D31": ([], [0, 1, 2]),
        "D33": ([], [0, 1, 2]),
    }
