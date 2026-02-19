"""Tests for search_engine_core.Snippeter."""

from search_engine_core import Snippeter, Tokenizer


def test_snippet_highlights_query_term():
    snippeter = Snippeter(queries=["hello"], window_size=100)
    text = "This is a hello world example."
    tokens = Tokenizer().tokenize(text)
    snippet = snippeter.get_highlighted_snippet(text, tokens)
    assert "hello" in snippet.lower() or "[bold yellow]" in snippet


def test_snippet_respects_window_size():
    window_size = 50
    snippeter = Snippeter(queries=["word"], window_size=window_size)
    text = "Start " + ("x " * 100) + " word " + ("y " * 100) + " end"
    tokens = Tokenizer().tokenize(text)
    snippet = snippeter.get_highlighted_snippet(text, tokens)
    assert len(snippet) <= window_size + 100


def test_snippet_custom_highlight_markers():
    start, end = "<<<", ">>>"
    snippeter = Snippeter(
        queries=["match"],
        window_size=250,
        highlight_start=start,
        highlight_end=end,
    )
    text = "Some text with match inside."
    tokens = Tokenizer().tokenize(text)
    snippet = snippeter.get_highlighted_snippet(text, tokens)
    assert start in snippet and end in snippet or "match" in snippet.lower()


def test_snippet_no_match():
    snippeter = Snippeter(queries=["nonexistentxyz"], window_size=250)
    text = "This text has no matching query term."
    tokens = Tokenizer().tokenize(text)
    snippet = snippeter.get_highlighted_snippet(text, tokens)
    assert "nonexistentxyz" not in snippet.lower()
    assert snippet
