import pytest

import search_engine.search as search
from inverted_index import build_tiered_index
from search_engine.inverted_index import InvertedIndex
from search_engine.query_parser import TextNode


@pytest.fixture(scope="module")
def inverted_index() -> InvertedIndex:
    result = build_tiered_index(
        filename="/Users/huberttomaszczak/Documents/GitHub/search-engine/data/small.txt",
        index_dir="/Users/huberttomaszczak/Documents/GitHub/search-engine/data/small_test_index",
        percentiles=[],
        verbose=False,
    )
    assert len(result.tier_paths) == 1
    tier_path = result.tier_paths[0]
    return InvertedIndex.from_directory(index_directory=tier_path)


def test_celtic_search_finds_all_documents(inverted_index):
    """Test that searching for 'celtic' returns all 4 expected documents"""
    query = TextNode(text="celtic")
    result = search.search(inverted_index, query)
    materialized = result.materialize()

    # Expected document IDs that contain "celtic"
    expected_docs = {"D1907339", "D2580791", "D322949", "D574800"}

    # Get actual document IDs from search results
    actual_docs = set(materialized.keys())

    # Check that all expected documents are found
    assert expected_docs.issubset(actual_docs), (
        f"Missing documents: {expected_docs - actual_docs}. Found: {actual_docs}"
    )

    # Verify we found exactly the expected documents (no extras)
    assert actual_docs == expected_docs, (
        f"Expected exactly {expected_docs}, but got {actual_docs}"
    )

    print(
        f"✓ Found all {len(expected_docs)} documents containing 'celtic': {sorted(expected_docs)}"
    )


def test_celtic_case_insensitive(inverted_index):
    """Test that 'celtic' search is case-insensitive"""
    queries = [
        TextNode(text="celtic"),
        TextNode(text="Celtic"),
        TextNode(text="CELTIC"),
    ]

    expected_docs = {"D1907339", "D2580791", "D322949", "D574800"}

    for query in queries:
        result = search.search(inverted_index, query)
        materialized = result.materialize()
        actual_docs = set(materialized.keys())

        assert actual_docs == expected_docs, (
            f"Query '{query.text}' returned {actual_docs}, expected {expected_docs}"
        )

    print("✓ Celtic search is case-insensitive")


def test_celtic_documents_have_correct_content(inverted_index):
    """Verify that documents found for 'celtic' actually contain the term"""
    query = TextNode(text="celtic")
    result = search.search(inverted_index, query)

    for doc_idx in result.documents.keys():
        doc = inverted_index.get_document(doc_idx)

        # Check that 'celtic' appears in either title or body (case-insensitive)
        combined_text = (doc.title + " " + doc.body).lower()
        assert "celtic" in combined_text, (
            f"Document {doc.id} does not contain 'celtic' in title or body"
        )

    print("✓ All celtic documents contain the search term")


def test_celtic_documents_have_correct_titles(inverted_index):
    """Verify that documents containing 'celtic' have the expected titles"""
    query = TextNode(text="celtic")
    result = search.search(inverted_index, query)

    # Expected titles for each document ID
    expected_titles = {
        "D1907339": "Caesar's Legion",
        "D2580791": "Middle Ages",
        "D322949": "Cornish people granted minority status within UK",
        "D574800": "The Meaning of Celtic Knots",
    }

    # Build a mapping of doc_id to actual title
    actual_titles = {}
    for doc_idx in result.documents.keys():
        doc = inverted_index.get_document(doc_idx)
        actual_titles[doc.id] = doc.title

    # Verify all expected documents were found
    assert set(actual_titles.keys()) == set(expected_titles.keys()), (
        f"Document ID mismatch. Expected: {set(expected_titles.keys())}, "
        f"Got: {set(actual_titles.keys())}"
    )

    # Verify titles match
    for doc_id, expected_title in expected_titles.items():
        actual_title = actual_titles[doc_id]
        assert actual_title == expected_title, (
            f"Title mismatch for {doc_id}. "
            f"Expected: '{expected_title}', Got: '{actual_title}'"
        )

    print("✓ All celtic documents have correct titles")
