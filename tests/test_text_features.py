"""Tests for search_engine_core text feature functions (BM25, term matching, etc.)."""

import pytest

from search_engine_core import (
    get_bigram_coverage,
    get_bm25_scores,
    get_exact_phrase_match,
    get_first_occurrence,
    get_frac_matched_terms,
    get_num_matched_terms,
)


def test_get_bm25_scores():
    query = ["hello", "world"]
    texts = [
        ["hello", "world", "test"],
        ["foo", "bar"],
        ["hello"],
        [],
    ]
    scores = get_bm25_scores(query, texts)
    assert len(scores) == len(texts)
    assert all(isinstance(s, (int, float)) for s in scores)
    assert scores[0] > 0
    assert scores[1] == 0
    assert scores[2] >= 0
    assert scores[3] == 0


def test_get_num_matched_terms():
    query = ["a", "b", "c"]
    texts = [
        ["a", "b", "c"],
        ["a", "b"],
        ["a"],
        [],
    ]
    counts = get_num_matched_terms(query, texts)
    assert counts == [3, 2, 1, 0]


def test_get_frac_matched_terms():
    query = ["a", "b"]
    texts = [
        ["a", "b", "c"],
        ["a"],
        [],
    ]
    fracs = get_frac_matched_terms(query, texts)
    assert len(fracs) == 3
    assert fracs[0] == 1.0
    assert 0 < fracs[1] <= 1.0
    assert fracs[2] == 0.0


def test_get_first_occurrence():
    query = ["x", "y"]
    texts = [
        ["a", "x", "b", "y", "c"],
        ["x"],
        ["y", "y"],
        [],
    ]
    firsts = get_first_occurrence(query, texts)
    assert len(firsts) == len(texts)
    assert all(isinstance(f, (int, float)) for f in firsts)


def test_get_exact_phrase_match():
    query = ["hello", "world"]
    texts = [
        ["hello", "world", "extra"],
        ["hello", "foo", "world"],
        ["world", "hello"],
        [],
    ]
    matches = get_exact_phrase_match(query, texts)
    assert len(matches) == len(texts)
    assert all(isinstance(m, int) for m in matches)
    assert matches[0] == 1
    assert matches[1] == 0
    assert matches[2] == 0
    assert matches[3] == 0


def test_get_bigram_coverage():
    query = ["a", "b", "c"]
    texts = [
        ["a", "b", "c", "d"],
        ["a", "b"],
        ["b", "c"],
        ["a", "c"],
        [],
    ]
    coverage = get_bigram_coverage(query, texts)
    assert len(coverage) == len(texts)
    assert all(isinstance(c, int) for c in coverage)
    assert coverage[0] >= 2
    assert coverage[1] >= 1
    assert coverage[2] >= 1
    assert coverage[3] >= 0
    assert coverage[4] == 0
