"""Shared test fixtures and path constants.

Resource availability:
- tests/data/* (tiny.tsv, testing.tsv, small.tsv, benchmark_datasets/*.tsv) are
  committed to the repo and always available.
- MSMARCO_INDEX_PATH is external/env-specific (too large for git); the msmarco_index
  fixture skips when the path does not exist.
"""

from pathlib import Path

import pytest

from search_engine_core import InvertedIndex, build_tiered_index

# Data paths (always available, committed to repo)
TESTS_DIR = Path(__file__).resolve().parent
TINY_TSV = TESTS_DIR / "data" / "tiny.tsv"
TESTING_TSV = TESTS_DIR / "data" / "testing.tsv"
SMALL_TSV = TESTS_DIR / "data" / "small.tsv"
BENCHMARK_DIR = TESTS_DIR / "data" / "benchmark_datasets"

# External path (env-specific, NOT in repo; skip tests when missing)
MSMARCO_INDEX_PATH = Path(
    "/sc/projects/sci-herbrich/chair/lora-bp/search_engine/msmarco_docs_index"
)


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        'perf: marks performance/benchmark tests (deselect with \'-m "not perf")\'',
    )


@pytest.fixture(scope="module")
def tiny_index(tmp_path_factory: pytest.TempPathFactory) -> InvertedIndex:
    """Index built from tiny.tsv (20 docs)."""
    index_dir = tmp_path_factory.mktemp("tiny_index")
    result = build_tiered_index(
        filename=str(TINY_TSV),
        index_dir=str(index_dir),
        percentiles=[],
        verbose=False,
    )
    return InvertedIndex(result.index_path)


@pytest.fixture(scope="module")
def testing_index(tmp_path_factory: pytest.TempPathFactory) -> InvertedIndex:
    """Index built from testing.tsv (39 docs)."""
    index_dir = tmp_path_factory.mktemp("testing_index")
    result = build_tiered_index(
        filename=str(TESTING_TSV),
        index_dir=str(index_dir),
        percentiles=[],
        verbose=False,
    )
    return InvertedIndex(result.index_path)


@pytest.fixture(scope="module")
def small_index(tmp_path_factory: pytest.TempPathFactory) -> InvertedIndex:
    """Index built from small.tsv (499 docs)."""
    index_dir = tmp_path_factory.mktemp("small_index")
    result = build_tiered_index(
        filename=str(SMALL_TSV),
        index_dir=str(index_dir),
        percentiles=[],
        verbose=False,
    )
    return InvertedIndex(result.index_path)


@pytest.fixture(scope="module")
def msmarco_index() -> InvertedIndex:
    """Pre-built MS MARCO index. Skips when path is not available (env-specific)."""
    if not MSMARCO_INDEX_PATH.exists():
        pytest.skip(f"MS MARCO index not found: {MSMARCO_INDEX_PATH}")
    return InvertedIndex(str(MSMARCO_INDEX_PATH))
