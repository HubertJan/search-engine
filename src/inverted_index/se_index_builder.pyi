"""Type stubs for se_index_builder C++ extension module."""

from typing import List

class IndexBuildResult:
    """Result object containing statistics and paths from index building."""

    total_time: float
    counting_time: float
    tokenization_time: float
    bm25_time: float
    merge_time: float
    num_documents: int
    tier_doc_counts: List[int]
    tier_paths: List[str]

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

def build_tiered_index(
    filename: str,
    index_dir: str,
    percentiles: List[float] = [],
    max_memory_mb: int = 500,
    verbose: bool = False,
) -> IndexBuildResult:
    """
    Build a tiered inverted index from a TSV file.

    Args:
        filename: Path to the input TSV file with documents (format: doc_id\\turl\\ttitle\\tbody)
        index_dir: Directory where the index will be created (will create tier_1/, tier_2/, etc. subdirectories)
        percentiles: List of percentile thresholds in ascending order (e.g., [0.01, 0.1] for top 1%, next 9%, rest).
                    Empty list (default) creates a single tier with all documents.
        max_memory_mb: Maximum memory to use before writing partial indices (default: 500 MB)
        verbose: Enable verbose output (default: False)

    Returns:
        IndexBuildResult with timing statistics and index paths

    Raises:
        ValueError: If percentiles are not in strictly ascending order or not between 0 and 1

    Examples:
        >>> # Single tier (all documents)
        >>> result = build_tiered_index("data.tsv", "my_index")
        >>> print(result.tier_paths)  # ['my_index/tier_1']

        >>> # Two tiers (top 1% and rest)
        >>> result = build_tiered_index("data.tsv", "my_index", percentiles=[0.01])
        >>> print(result.tier_paths)  # ['my_index/tier_1', 'my_index/tier_2']

        >>> # Three tiers (top 1%, next 9%, rest)
        >>> result = build_tiered_index("data.tsv", "my_index", percentiles=[0.01, 0.1])
        >>> print(result.tier_paths)  # ['my_index/tier_1', 'my_index/tier_2', 'my_index/tier_3']
    """
    ...
