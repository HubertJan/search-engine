"""Performance tests for search queries (marked with @pytest.mark.perf)."""

import time
from pathlib import Path

import pytest

import search_engine.search as search
from search_engine.query_parser import AndNode, TextNode
from search_engine_core import InvertedIndex, build_tiered_index

TESTS_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = TESTS_DIR / "data" / "benchmark_datasets"


def _timed_search(search_fn, rounds: int = 5):
    """Run search_fn multiple times and return min time in seconds."""
    min_time = float("inf")
    for _ in range(rounds):
        start = time.perf_counter()
        search_fn()
        elapsed = time.perf_counter() - start
        min_time = min(min_time, elapsed)
    return min_time


@pytest.mark.perf
def test_single_term_search_latency(small_index: InvertedIndex):
    query = TextNode(text="celtic")
    def run():
        result = search.search(small_index, query)
        result.materialize()
    _timed_search(run)
    assert small_index.num_documents > 0


@pytest.mark.perf
def test_boolean_query_search_latency(small_index: InvertedIndex):
    query = AndNode(
        first_term=TextNode(text="celtic"),
        second_term=TextNode(text="knots"),
    )
    def run():
        result = search.search(small_index, query)
        result.materialize()
    _timed_search(run)


@pytest.mark.perf
@pytest.mark.parametrize(
    "tsv_name",
    [
        "msmarco-docs-1M.tsv",
        "msmarco-docs-5M.tsv",
        "msmarco-docs-10M.tsv",
    ],
)
def test_search_latency_scaling(tmp_path: Path, tsv_name: str):
    """Build index from benchmark dataset, then measure query latency."""
    tsv_path = BENCHMARK_DIR / tsv_name
    index_dir = tmp_path / f"index_{tsv_path.stem}"
    build_tiered_index(
        filename=str(tsv_path),
        index_dir=str(index_dir),
        percentiles=[],
        verbose=False,
    )
    index = InvertedIndex(str(index_dir))
    query = TextNode(text="the")
    def run():
        result = search.search(index, query)
        result.materialize()
    _timed_search(run)
    assert index.num_documents > 0
