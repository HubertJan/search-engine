"""Tests for search retrieval and document content (small index + content verification)."""

import pytest

import search_engine.search as search
from search_engine.query_parser import AndNode, OrNode, TextNode
from search_engine_core import InvertedIndex


# ---- Tests using small_index (celtic / small.tsv) ----


def test_search_finds_all_expected_documents(small_index: InvertedIndex):
    query = TextNode(text="celtic")
    result = search.search(small_index, query)
    materialized = result.materialize()
    expected_docs = {"D1907339", "D2580791", "D322949", "D574800"}
    actual_docs = set(materialized.keys())
    assert expected_docs.issubset(actual_docs), (
        f"Missing documents: {expected_docs - actual_docs}. Found: {actual_docs}"
    )
    assert actual_docs == expected_docs, (
        f"Expected exactly {expected_docs}, but got {actual_docs}"
    )


def test_search_is_case_insensitive(small_index: InvertedIndex):
    queries = [
        TextNode(text="celtic"),
        TextNode(text="Celtic"),
        TextNode(text="CELTIC"),
    ]
    expected_docs = {"D1907339", "D2580791", "D322949", "D574800"}
    for query in queries:
        result = search.search(small_index, query)
        materialized = result.materialize()
        actual_docs = set(materialized.keys())
        assert actual_docs == expected_docs, (
            f"Query '{query.text}' returned {actual_docs}, expected {expected_docs}"
        )


def test_search_documents_contain_query_term(small_index: InvertedIndex):
    query = TextNode(text="celtic")
    result = search.search(small_index, query)
    for doc_idx in result.documents.keys():
        doc = small_index.get_document(doc_idx)
        combined_text = (doc.title + " " + doc.body).lower()
        assert "celtic" in combined_text, (
            f"Document {doc.id} does not contain 'celtic' in title or body"
        )


def test_search_documents_have_correct_titles(small_index: InvertedIndex):
    query = TextNode(text="celtic")
    result = search.search(small_index, query)
    expected_titles = {
        "D1907339": "Caesar's Legion",
        "D2580791": "Middle Ages",
        "D322949": "Cornish people granted minority status within UK",
        "D574800": "The Meaning of Celtic Knots",
    }
    actual_titles = {}
    for doc_idx in result.documents.keys():
        doc = small_index.get_document(doc_idx)
        actual_titles[doc.id] = doc.title
    assert set(actual_titles.keys()) == set(expected_titles.keys()), (
        f"Document ID mismatch. Expected: {set(expected_titles.keys())}, "
        f"Got: {set(actual_titles.keys())}"
    )
    for doc_id, expected_title in expected_titles.items():
        assert actual_titles[doc_id] == expected_title, (
            f"Title mismatch for {doc_id}. "
            f"Expected: '{expected_title}', Got: '{actual_titles[doc_id]}'"
        )


# ---- Document content matches (using tiny_index from test_search.py) ----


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
    tiny_index: InvertedIndex,
    search_term,
    expected_doc_id,
    expected_title_substr,
    expected_body_substr,
):
    query = TextNode(text=search_term)
    result = search.search(tiny_index, query)
    found_doc = None
    for doc_idx in result.documents.keys():
        doc = tiny_index.get_document(doc_idx)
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
