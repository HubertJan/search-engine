"""
Wrapper module for the C++ inverted index implementation.
Provides a Python-compatible API around the C++ se_inverted_index module.
"""

from dataclasses import dataclass
from typing import Self

from search_engine_core import (
    InvertedIndex as CppInvertedIndex,
    Document, DocumentTokens, PostingLists
)


class InvertedIndex:
    """Python wrapper around the C++ InvertedIndex with compatible API."""

    def __init__(self):
        self._cpp_index: CppInvertedIndex | None = None
        self._tokens_cache: _TokenChecker | None = None

    @property
    def num_documents(self) -> int:
        """Get the total number of documents in the index."""
        if self._cpp_index is None:
            return 0
        return self._cpp_index.document_count()

    @property
    def tokens(self) -> dict[str, bool]:
        """
        Lazy token existence check.
        Returns a dict-like object that supports 'in' operator.
        """
        if self._tokens_cache is None:
            self._tokens_cache = _TokenChecker(self._cpp_index)
        return self._tokens_cache

    @classmethod
    def from_directory(cls, index_directory: str) -> Self:
        """Load inverted index from directory (C++ implementation)."""
        inverted_index = cls()
        inverted_index._cpp_index = CppInvertedIndex(index_directory)
        return inverted_index

    def get_postings(self, token: str) -> tuple[dict, dict]:
        """
        Get posting lists for a token.
        Returns a tuple of (title_postings, body_postings).
        """
        if self._cpp_index is None:
            return {}, {}

        result = self._cpp_index.get_postings(token)
        if result is None:
            return {}, {}

        return result.title, result.body

    def get_document(self, doc_idx) -> Document:
        """
        Get document by index.
        doc_idx must be integer index.
        """
        if self._cpp_index is None:
            raise IndexError("Index not loaded")

        if doc_idx < 0 or doc_idx >= self.num_documents:
            raise IndexError("doc_idx out of range")

        # Fetch document text
        cpp_doc = self._cpp_index.get_document(doc_idx)
        if cpp_doc is None:
            raise IndexError(f"Document {doc_idx} not found")

        return cpp_doc


class _TokenChecker:
    """Helper class that implements dict-like 'in' operator for token checking."""

    def __init__(self, cpp_index):
        self._cpp_index = cpp_index

    def __contains__(self, token: str) -> bool:
        """Check if a token exists in the index."""
        if self._cpp_index is None:
            return False
        result = self._cpp_index.get_postings(token)
        return result is not None
