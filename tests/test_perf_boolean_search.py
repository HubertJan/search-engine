"""Performance benchmarks for boolean search query complexity scaling.

All tests use the pre-built MS MARCO index (skipped when unavailable) and are
measured exclusively via pytest-benchmark. No timing thresholds are asserted;
tests only record measurements.

Benchmark categories:
  1. AND-chain scaling (1–8 terms)
  2. OR-chain scaling (1–8 terms)
  3. NOT exclusion scaling (1–5 NOT clauses combined with an anchor AND)
  4. Mixed boolean complexity (6 progressively complex ASTs)
  5. Nesting depth scaling (left-nested AND trees, depth 1–6)
  6. Single-term frequency impact (common → rare terms)
  7. Common vs uncommon AND queries
  8. Tier traversal pressure (min_results=0 vs min_results=10_000)
"""

from __future__ import annotations

import pytest

import search_engine.search as search_module
from search_engine.query_parser import AndNode, NotNode, OrNode, TextNode, Node
from search_engine_core import InvertedIndex

# ---------------------------------------------------------------------------
# Terms chosen to span a wide range of posting-list sizes in the MSMARCO corpus
# ---------------------------------------------------------------------------

# Very high-frequency terms — large posting lists, almost certainly in tier 0
COMMON_TERMS = ["government", "health", "system", "world", "people"]

# Moderate-frequency terms
MODERATE_TERMS = ["hospital", "algorithm", "protein", "climate", "network"]

# Low-frequency / rare terms — tiny posting lists, likely retrieved only from
# deeper tiers when min_results forces tier escalation
RARE_TERMS = ["mitochondria", "xylophone", "porcupine", "mnemonic", "trapezoid"]

# Ordered term list used for scaling tests (from most to least common)
SCALING_TERMS = ["water", "health", "system", "human", "world", "food", "energy", "public"]


# ---------------------------------------------------------------------------
# Helper constructors
# ---------------------------------------------------------------------------

def _build_and_chain(terms: list[str]) -> Node:
    """Left-associative AND tree: AND(AND(AND(A, B), C), D), …"""
    assert len(terms) >= 1
    result: Node = TextNode(text=terms[0])
    for term in terms[1:]:
        result = AndNode(first_term=result, second_term=TextNode(text=term))
    return result


def _build_or_chain(terms: list[str]) -> Node:
    """Left-associative OR tree: OR(OR(OR(A, B), C), D), …"""
    assert len(terms) >= 1
    result: Node = TextNode(text=terms[0])
    for term in terms[1:]:
        result = OrNode(first_term=result, second_term=TextNode(text=term))
    return result


def _run_search(index: InvertedIndex, query: Node, min_results: int = 0) -> list[int]:
    """Execute boolean search and materialise document keys — mirrors _boolean_search."""
    document_set = search_module.search(index, query, min_results=min_results)
    return list(document_set.documents.keys())


# ---------------------------------------------------------------------------
# 1. AND-chain scaling
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize("num_terms", [1, 2, 3, 4, 5, 6, 7, 8])
def test_and_chain_scaling(benchmark, msmarco_index: InvertedIndex, num_terms: int):
    """Measure search latency as the AND chain grows from 1 to 8 terms.

    Each additional term narrows the result set by one more intersection step,
    exercising DocumentSet.intersect() repeatedly.
    """
    terms = SCALING_TERMS[:num_terms]
    query = _build_and_chain(terms)

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 2. OR-chain scaling
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize("num_terms", [1, 2, 3, 4, 5, 6, 7, 8])
def test_or_chain_scaling(benchmark, msmarco_index: InvertedIndex, num_terms: int):
    """Measure search latency as the OR chain grows from 1 to 8 terms.

    Each additional term widens the result set via DocumentSet.union(),
    which grows the internal documents dict progressively.
    """
    terms = SCALING_TERMS[:num_terms]
    query = _build_or_chain(terms)

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 3. NOT exclusion scaling
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize("num_nots", [1, 2, 3, 4, 5])
def test_not_exclusion_scaling(benchmark, msmarco_index: InvertedIndex, num_nots: int):
    """Measure overhead of accumulating NOT exclusion sets.

    The query has an anchor AND term plus 1–5 NOT clauses:
      anchor AND (NOT term1) AND (NOT term2) …

    Each NOT creates an exclusion_set that is carried through subsequent
    intersections, exercising the exclusion-set merging path in DocumentSet.intersect().
    """
    anchor: Node = TextNode(text="government")
    # Wrap anchor in an AND with each NOT clause
    query: Node = anchor
    not_terms = SCALING_TERMS[:num_nots]
    for term in not_terms:
        query = AndNode(
            first_term=query,
            second_term=NotNode(node=TextNode(text=term)),
        )

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 4. Mixed boolean complexity
# ---------------------------------------------------------------------------

def _make_mixed_queries() -> list[tuple[str, Node]]:
    """Return (label, query_ast) pairs of increasing structural complexity."""
    A, B, C, D, E, F = (TextNode(text=t) for t in ["water", "health", "system", "human", "world", "food"])
    return [
        ("L1_single",   A),
        ("L2_and2",     AndNode(A, B)),
        ("L3_and_or",   OrNode(AndNode(A, B), C)),
        ("L4_two_ands", OrNode(AndNode(A, B), AndNode(C, D))),
        ("L5_nested",   AndNode(OrNode(AndNode(A, B), AndNode(C, D)), E)),
        ("L6_with_not", AndNode(OrNode(AndNode(A, B), AndNode(C, NotNode(D))), OrNode(E, F))),
    ]


_MIXED_QUERIES = _make_mixed_queries()


@pytest.mark.perf
@pytest.mark.parametrize(
    "label,query",
    [(label, q) for label, q in _MIXED_QUERIES],
    ids=[label for label, _ in _MIXED_QUERIES],
)
def test_mixed_boolean_scaling(
    benchmark, msmarco_index: InvertedIndex, label: str, query: Node
):
    """Measure latency as boolean query structure grows from a single term to a
    deeply mixed AST with AND, OR, and NOT operators."""
    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 5. Nesting depth scaling
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize("depth", [1, 2, 3, 4, 5, 6])
def test_nesting_depth_scaling(benchmark, msmarco_index: InvertedIndex, depth: int):
    """Measure the overhead of recursive AST traversal as nesting depth increases.

    Builds a fully left-nested AND tree of the given depth using the first
    `depth+1` terms from SCALING_TERMS:
      depth=1 → TextNode(A)
      depth=2 → AND(A, B)
      depth=3 → AND(AND(A, B), C)
      …

    Unlike AND-chain scaling (same structure), this test isolates the depth of
    the recursion stack in _search_single_index.
    """
    terms = SCALING_TERMS[: depth + 1]
    query = _build_and_chain(terms)

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 6. Single-term frequency impact
# ---------------------------------------------------------------------------

_FREQUENCY_PARAMS = (
    [(t, "common") for t in COMMON_TERMS]
    + [(t, "moderate") for t in MODERATE_TERMS]
    + [(t, "rare") for t in RARE_TERMS]
)


@pytest.mark.perf
@pytest.mark.parametrize(
    "term,category",
    _FREQUENCY_PARAMS,
    ids=[f"{cat}_{term}" for term, cat in _FREQUENCY_PARAMS],
)
def test_term_frequency_impact(
    benchmark, msmarco_index: InvertedIndex, term: str, category: str
):
    """Measure how posting-list size affects single-term search latency.

    Common terms produce very large posting lists (mostly tier-0 hits), while
    rare terms produce tiny posting lists that may require tier escalation.
    """
    query = TextNode(text=term)

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 7. Common-term AND queries vs rare-term AND queries
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize(
    "terms,label",
    [
        (COMMON_TERMS[:2],   "common_2"),
        (COMMON_TERMS,       "common_5"),
        (MODERATE_TERMS[:2], "moderate_2"),
        (MODERATE_TERMS,     "moderate_5"),
        (RARE_TERMS[:2],     "rare_2"),
        (RARE_TERMS,         "rare_5"),
    ],
    ids=["common_2", "common_5", "moderate_2", "moderate_5", "rare_2", "rare_5"],
)
def test_common_vs_rare_and_query(
    benchmark, msmarco_index: InvertedIndex, terms: list[str], label: str
):
    """Compare AND-query cost when all terms are common vs all terms are rare.

    Intersecting large posting lists (common terms) requires scanning more
    entries per call to DocumentSet.intersect() than intersecting small lists
    (rare terms), even though the final result set is smaller for common terms.
    """
    query = _build_and_chain(terms)

    result = benchmark(_run_search, msmarco_index, query)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 8. Tier traversal pressure
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize(
    "min_results,label",
    [
        (0,      "no_min"),
        (100,    "min_100"),
        (1_000,  "min_1000"),
        (10_000, "min_10000"),
    ],
    ids=["no_min", "min_100", "min_1000", "min_10000"],
)
def test_tier_traversal_pressure(
    benchmark, msmarco_index: InvertedIndex, min_results: int, label: str
):
    """Measure how forcing deeper tier traversal affects search latency.

    With min_results=0 the search returns as soon as tier 0 is exhausted.
    Higher min_results values force the engine to union results from
    additional tiers, exercising the tiered loop in search().

    Uses a moderately common term so that tier 0 alone yields results but
    may not satisfy large min_results thresholds.
    """
    query = TextNode(text="hospital")

    result = benchmark(_run_search, msmarco_index, query, min_results)

    assert isinstance(result, list)


# ---------------------------------------------------------------------------
# 9. Tier traversal pressure with rare terms
# ---------------------------------------------------------------------------

@pytest.mark.perf
@pytest.mark.parametrize(
    "term,label",
    [
        ("government", "tier0_dominant"),   # very common: results saturate tier 0
        ("mitochondria", "rare_term"),       # rare: forces tier escalation even for min_results=1
    ],
    ids=["tier0_dominant", "rare_term"],
)
def test_common_vs_rare_tier_escalation(
    benchmark, msmarco_index: InvertedIndex, term: str, label: str
):
    """Compare tier-escalation behaviour between a term that saturates tier 0
    and a rare term that must pull results from deeper tiers.

    Both queries use min_results=50 so that the engine attempts tier escalation
    when tier 0 yields fewer than 50 results.
    """
    query = TextNode(text=term)

    result = benchmark(_run_search, msmarco_index, query, 50)

    assert isinstance(result, list)
