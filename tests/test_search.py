import pytest

import search_engine.search as search
from inverted_index import build_tiered_index
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import AndNode, NotNode, OrNode, TextNode


@pytest.fixture(scope="module")
def inverted_index() -> InvertedIndex:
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
def test_search_queries(inverted_index, query, expected_doc_id, test_description):
    """Parameterized test for various search queries"""
    result = search.search(inverted_index, query)
    materialized = result.materialize()
    assert expected_doc_id in materialized, f"{test_description} failed"


@pytest.mark.parametrize(
    "search_term,expected_doc_id,expected_title_substr,expected_body_substr",
    argvalues=[
        ("Dubai", "D2147834", "Dubai", "Burj Khalifa"),
        ("Roosevelt", "D1311240", "Roosevelt", "World War"),
        ("Zendesk", "D2342771", "customer service", "Zendesk"),
        ("lice", "D1359209", "Lice", "lice"),
        ("Concrete", "D3085586", "Concrete", "concrete"),
        ("Physics", "D1555982", "stars", "Physics"),
    ],
)
def test_document_content_matches(
    inverted_index: InvertedIndex,
    search_term,
    expected_doc_id,
    expected_title_substr,
    expected_body_substr,
):
    """Verify document title and body contain expected text"""
    # Search for the term to get document indices
    query = TextNode(text=search_term)
    result = search.search(inverted_index, query)

    # Get the documents with their integer indices before materialization
    found_doc = None
    for doc_idx in result.documents.keys():
        doc = inverted_index.get_document(doc_idx)
        if doc.id == expected_doc_id:
            found_doc = doc
            break

    assert found_doc is not None, (
        f"Document {expected_doc_id} not found in search results"
    )

    assert expected_title_substr.lower() in found_doc.title.lower(), (
        f"Expected '{expected_title_substr}' in title, got: {found_doc.title}"
    )
    assert expected_body_substr.lower() in found_doc.body.lower(), (
        f"Expected '{expected_body_substr}' in body"
    )
