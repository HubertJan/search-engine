"""Test search against the MS MARCO two-tier index (normal/keyword search)."""

import random
from pathlib import Path

import pytest

import search_engine.search as search_engine
from search_engine.query_parser import parse_query
from search_engine_core import InvertedIndex, build_tiered_index

MSMARCO_INDEX_PATH = Path(
    "/sc/projects/sci-herbrich/chair/lora-bp/search_engine/msmarco_docs_index"
)
SMALL_TSV_PATH = Path(__file__).resolve().parent / "data" / "small.tsv"
MSMARCO_5M_TSV_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark_datasets"
    / "msmarco-docs-5M.tsv"
)


def _find_tier_for_document(index: InvertedIndex, doc_id: int) -> int | None:
    """Return the tier that contains this document (doc appears in at least one posting list)."""
    doc = index.get_document(doc_id)
    if doc is None:
        return None
    tokens = [t.stemmed for t in doc.title_tokens] + [
        t.stemmed for t in doc.body_tokens
    ]
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        for tier in range(index.num_tiers):
            pl = index.get_postings(token, tier)
            if pl is None:
                continue
            if doc_id in pl.title or doc_id in pl.body:
                return tier
    return None


def _check_document_posting_consistency(index: InvertedIndex, doc_id: int) -> None:
    """
    For the given document, find its tier and assert that every token stored in the
    document appears in that tier's posting list for that token (with this doc_id).
    """
    doc = index.get_document(doc_id)
    if doc is None:
        raise ValueError(f"Document {doc_id} not found")
    tier = _find_tier_for_document(index, doc_id)
    if tier is None:
        raise AssertionError(
            f"Document {doc_id} has no tier: none of its tokens appear in any tier's postings"
        )
    tokens = [t.stemmed for t in doc.title_tokens] + [
        t.stemmed for t in doc.body_tokens
    ]
    seen: set[str] = set()
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        if not index.contains(token, tier):
            raise AssertionError(
                f"Document {doc_id} (tier {tier}): token {token!r} is in the document "
                f"but not in tier {tier}'s vocabulary"
            )
        pl = index.get_postings(token, tier)
        if pl is None:
            raise AssertionError(
                f"Document {doc_id} (tier {tier}): token {token!r} has no postings in tier {tier}"
            )
        if doc_id not in pl.title and doc_id not in pl.body:
            raise AssertionError(
                f"Document {doc_id} (tier {tier}): token {token!r} is in the document "
                f"but doc_id {doc_id} is not in the posting list for that token in tier {tier}"
            )


@pytest.fixture(scope="module")
def msmarco_index() -> InvertedIndex:
    if not MSMARCO_INDEX_PATH.exists():
        pytest.skip(f"Index not found: {MSMARCO_INDEX_PATH}")
    return InvertedIndex(str(MSMARCO_INDEX_PATH))


def test_celtic_knots_returns_at_least_one_result(msmarco_index: InvertedIndex) -> None:
    """Query 'celtic knots' using normal search (as in search.py) returns at least one result."""
    query = parse_query("celtic knots")
    document_set = search_engine.search(
        msmarco_index,
        query,
        min_results=1,
    )
    assert len(document_set.documents) >= 1, (
        "Expected at least one result for query 'celtic knots'"
    )


def test_posting_consistency_dynamic_index_small_tsv(tmp_path: Path) -> None:
    """Build index from small.tsv and verify one document: every token appears in its tier's postings."""
    if not SMALL_TSV_PATH.exists():
        pytest.skip(f"Dataset not found: {SMALL_TSV_PATH}")
    build_tiered_index(
        str(SMALL_TSV_PATH),
        str(tmp_path),
        percentiles=[0.1],
        max_memory_mb=500,
        verbose=False,
    )
    index = InvertedIndex(str(tmp_path))
    assert index.num_documents > 0
    doc_id = 0
    _check_document_posting_consistency(index, doc_id)


def test_posting_consistency_msmarco_one_document(msmarco_index: InvertedIndex) -> None:
    """For the pre-built two-tier MS MARCO index, pick one document and verify all its tokens are in the postings.
    Note: Indices built with the old merge (duplicate token bug) will fail until rebuilt."""
    doc_id = 0
    _check_document_posting_consistency(msmarco_index, doc_id)


def test_merge_consistency_5m_random_document(tmp_path: Path) -> None:
    """Build index from msmarco-docs-5M.tsv with 1MB limit (forces multiple partial indices to merge),
    then check that a random document's tokens all appear in the corresponding posting lists."""
    if not MSMARCO_5M_TSV_PATH.exists():
        pytest.skip(f"Dataset not found: {MSMARCO_5M_TSV_PATH}")

    build_tiered_index(
        str(MSMARCO_5M_TSV_PATH),
        str(tmp_path),
        percentiles=[],  # single tier
        max_memory_mb=1,
        verbose=False,
    )

    index = InvertedIndex(str(tmp_path))
    assert index.num_documents > 0

    random.seed(42)
    doc_id = random.randint(0, index.num_documents - 1)

    _check_document_posting_consistency(index, doc_id)
