"""Performance tests for index building (marked with @pytest.mark.perf)."""

from pathlib import Path

import pytest

from search_engine_core import build_tiered_index

TESTS_DIR = Path(__file__).resolve().parent
SMALL_TSV = TESTS_DIR / "data" / "small.tsv"
BENCHMARK_DIR = TESTS_DIR / "data" / "benchmark_datasets"


@pytest.mark.perf
def test_small_index_is_fast(benchmark, tmp_path: Path):
    def build():
        return build_tiered_index(
            filename=str(SMALL_TSV),
            index_dir=str(tmp_path / "index"),
            percentiles=[],
            verbose=False,
        )

    result = benchmark(build)
    assert result is not None
    assert result.num_documents > 0
    assert benchmark.stats["mean"] < 2.0


@pytest.mark.perf
@pytest.mark.parametrize(
    "tsv_name",
    [
        "msmarco-docs-1M.tsv",
        "msmarco-docs-5M.tsv",
        "msmarco-docs-10M.tsv",
        "msmarco-docs-20M.tsv",
        "msmarco-docs-40M.tsv",
    ],
)
def test_benchmark_datasets_index_build(benchmark, tmp_path: Path, tsv_name: str):
    tsv_path = BENCHMARK_DIR / tsv_name
    result = benchmark(
        lambda: build_tiered_index(
            filename=str(tsv_path),
            index_dir=str(tmp_path / f"index_{tsv_path.stem}"),
            percentiles=[],
            verbose=False,
        )
    )
    assert result is not None
    assert result.num_documents > 0


@pytest.mark.perf
def test_indexing_phase_breakdown(tmp_path: Path):
    """Build index and assert total_time is positive and phase times are consistent."""
    result = build_tiered_index(
        filename=str(SMALL_TSV),
        index_dir=str(tmp_path / "phase_index"),
        percentiles=[],
        verbose=False,
    )
    assert result.total_time > 0
    phase_times = [
        result.counting_time,
        result.tokenization_time,
        result.bm25_time,
        result.bm25_collection_time,
        result.merge_time,
        result.tokenize_time,
        result.register_time,
        result.add_tokens_time,
        result.memory_estimation_time,
        result.persist_time,
    ]
    assert all(t >= 0 for t in phase_times)
    assert result.total_time >= max(phase_times)


@pytest.mark.perf
def test_indexing_scaling_sub_quadratic(tmp_path: Path):
    """Indexing time for 10M docs should be less than 15x the time for 1M (sub-quadratic scaling)."""
    path_1m = BENCHMARK_DIR / "msmarco-docs-1M.tsv"
    path_10m = BENCHMARK_DIR / "msmarco-docs-10M.tsv"
    result_1m = build_tiered_index(
        filename=str(path_1m),
        index_dir=str(tmp_path / "index_1m"),
        percentiles=[],
        verbose=False,
    )
    result_10m = build_tiered_index(
        filename=str(path_10m),
        index_dir=str(tmp_path / "index_10m"),
        percentiles=[],
        verbose=False,
    )
    assert result_1m.total_time > 0 and result_10m.total_time > 0
    # Allow up to 15x to account for variance and small datasets
    assert result_10m.total_time < 10 * result_1m.total_time, (
        f"10M indexing took {result_10m.total_time:.1f}s, "
        f"expected < 10 * {result_1m.total_time:.1f}s (sub-quadratic scaling)"
    )
