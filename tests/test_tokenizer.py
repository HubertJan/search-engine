"""Tests for search_engine_core.Tokenizer."""

import pytest

from search_engine_core import Tokenizer


def test_tokenize_single_word():
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("hello")
    assert len(tokens) == 1
    assert tokens[0].stemmed
    assert isinstance(tokens[0].stemmed, str)


def test_tokenize_sentence():
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("the quick brown fox")
    assert len(tokens) >= 1
    for t in tokens:
        assert t.stemmed
        assert isinstance(t.start, int)
        assert isinstance(t.end, int)
        assert t.start >= 0
        assert t.end >= t.start


def test_tokenize_empty_string():
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("")
    assert tokens == []


def test_tokenize_case_insensitive():
    tokenizer = Tokenizer()
    lower_tokens = tokenizer.tokenize("hello")
    upper_tokens = tokenizer.tokenize("Hello")
    assert len(lower_tokens) == 1
    assert len(upper_tokens) == 1
    assert lower_tokens[0].stemmed == upper_tokens[0].stemmed


def test_tokenize_punctuation():
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("hello, world!")
    assert len(tokens) >= 1
    for t in tokens:
        assert isinstance(t.stemmed, str)
        assert len(t.stemmed) >= 1


def test_stemmed_token_positions():
    tokenizer = Tokenizer()
    text = "one two three"
    tokens = tokenizer.tokenize(text)
    assert len(tokens) >= 1
    for t in tokens:
        assert 0 <= t.start <= t.end <= len(text), (
            f"Invalid positions start={t.start} end={t.end} for text length {len(text)}"
        )
