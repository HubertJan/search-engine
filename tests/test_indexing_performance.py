from pathlib import Path

import pytest

from search_engine_core import build_tiered_index


@pytest.mark.perf
def test_small_index_is_fast(
    benchmark,
    tmp_path: Path,
):
    result = benchmark(
        lambda: build_tiered_index(
            filename=str(Path(__file__).parent / "data" / "small.tsv"),
            index_dir=str(tmp_path / "index"),
            percentiles=[],
            verbose=False,
        )
    )

    assert result is not None

    assert benchmark.stats["min"] < 1.5


@pytest.mark.perf
@pytest.mark.parametrize(
    "tsv_path",
    [
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-1M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-5M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-10M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-20M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-40M.tsv",
    ],
)
def test_benchmark_datasets_index_build(benchmark, tmp_path: Path, tsv_path):
    """Benchmark building tiered indices for all .tsv files in benchmark_datasets."""
    result = benchmark(
        lambda: build_tiered_index(
            filename=str(tsv_path),
            index_dir=str(tmp_path / f"index_{Path(tsv_path).stem}"),
            percentiles=[],
            verbose=False,
        )
    )
    assert result is not None


@pytest.mark.perf
@pytest.mark.parametrize(
    "tsv_path",
    [
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-1M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-5M.tsv",
        Path(__file__).parent / "data" / "benchmark_datasets" / "msmarco-docs-10M.tsv",
    ],
)
def test_runtime_per_section(tmp_path: Path, tsv_path, capsys):
    """Benchmark building tiered indices for all .tsv files in benchmark_datasets."""
    result = build_tiered_index(
        filename=str(tsv_path),
        index_dir=str(tmp_path / f"index_{Path(tsv_path).stem}"),
        percentiles=[],
        verbose=False,
    )
    with capsys.disabled():
        print(
            f"Time taken for {tsv_path.name}: {result.total_time:.2f} seconds\n"
            f"Time taken for counting: {result.counting_time:.2f} seconds\n"
            f"Time taken for BM25 collection: {result.bm25_collection_time:.2f} seconds\n"
            f"Time taken for BM25: {result.bm25_time:.2f} seconds\n"
            f"Time taken for tokenization: {result.tokenization_time:.2f} seconds\n"
            f"Time taken for merging: {result.merge_time:.2f} seconds\n"
            f"Time taken for tokenizing: {result.tokenize_time:.2f} seconds\n"
            f"Time taken for registering: {result.register_time:.2f} seconds\n"
            f"Time taken for adding tokens: {result.add_tokens_time:.2f} seconds\n"
            f"Time taken for memory estimation: {result.memory_estimation_time:.2f} seconds\n"
            f"Time taken for persisting: {result.persist_time:.2f} seconds\n"
        )
