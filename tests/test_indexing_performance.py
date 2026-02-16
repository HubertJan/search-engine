from pathlib import Path

import pytest

from search_engine_core import build_tiered_index

import glob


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
        str(p)
        for p in sorted(
            glob.glob(
                str(Path(__file__).parent / "data" / "benchmark_datasets" / "*.tsv")
            )
        )
    ],
)
def test_benchmark_datasets_index_build(benchmark, tmp_path: Path, tsv_path):
    """Benchmark building tiered indices for all .tsv files in benchmark_datasets."""
    result = benchmark(
        lambda: build_tiered_index(
            filename=tsv_path,
            index_dir=str(tmp_path / f"index_{Path(tsv_path).stem}"),
            percentiles=[],
            verbose=False,
        )
    )
    assert result is not None
