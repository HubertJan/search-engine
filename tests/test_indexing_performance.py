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
