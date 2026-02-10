"""
Wrapper module for the C++ inverted index implementation.
Provides a Python-compatible API around the C++ se_inverted_index module.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Self

from inverted_index.se_inverted_index import InvertedIndex as CppInvertedIndex
from inverted_index.se_tokenizer import SETokenizer


@dataclass
class Document:
    """Document with tokenized fields for snippeting."""
    id: str
    url: str
    title: str
    body: str
    title_tokens: list[tuple[str, int, int]]
    body_tokens: list[tuple[str, int, int]]


class InvertedIndex:
    """Python wrapper around the C++ InvertedIndex with compatible API."""
    
    def __init__(self):
        self._cpp_index = None
        self._tokens_cache = None
        
        # For backward compatibility with in-memory Python index
        self._python_mode = False
        self._python_tokens = None
        self._python_title_postings = None
        self._python_body_postings = None
        self._python_documents = None

    @property
    def num_documents(self) -> int:
        """Get the total number of documents in the index."""
        if self._python_mode:
            return len(self._python_documents)
        if self._cpp_index is None:
            return 0
        return self._cpp_index.document_count()

    @property
    def tokens(self) -> dict[str, bool]:
        """
        Lazy token existence check.
        Returns a dict-like object that supports 'in' operator.
        """
        if self._python_mode:
            return self._python_tokens
        if self._tokens_cache is None:
            self._tokens_cache = _TokenChecker(self._cpp_index)
        return self._tokens_cache

    @classmethod
    def from_directory(cls, index_directory: str) -> Self:
        """Load inverted index from directory (C++ implementation)."""
        inverted_index = cls()
        inverted_index._cpp_index = CppInvertedIndex(index_directory)
        return inverted_index

    @classmethod
    def from_file(cls, file_path: str, document_limit: int | None = None) -> Self:
        """
        Build inverted index from TSV file (Python implementation for backward compatibility).
        This is used for tests and builds an in-memory index.
        """
        inverted_index = cls()
        inverted_index._python_mode = True
        inverted_index._python_tokens = set()
        inverted_index._python_title_postings = {}
        inverted_index._python_body_postings = {}
        inverted_index._python_documents = {}
        
        tokenizer = SETokenizer()
        
        with open(file_path, "r", encoding="utf-8") as file:
            for doc_idx, line in enumerate(file):
                if document_limit is not None and doc_idx >= document_limit:
                    break
                
                row = line.rstrip("\n").split("\t")
                if len(row) < 4:
                    continue
                
                doc_id, url, title, body = row[0], row[1], row[2], row[3]
                
                # Tokenize title and body
                title_tokens = tokenizer.tokenize(title)
                body_tokens = tokenizer.tokenize(body)
                
                # Store document
                inverted_index._python_documents[doc_id] = Document(
                    id=doc_id,
                    url=url,
                    title=title,
                    body=body,
                    title_tokens=[(t.stemmed, t.start, t.end) for t in title_tokens],
                    body_tokens=[(t.stemmed, t.start, t.end) for t in body_tokens],
                )
                
                # Add title tokens to index
                for position, token in enumerate(title_tokens):
                    inverted_index._python_tokens.add(token.stemmed)
                    if token.stemmed not in inverted_index._python_title_postings:
                        inverted_index._python_title_postings[token.stemmed] = defaultdict(list)
                    inverted_index._python_title_postings[token.stemmed][doc_id].append(position)
                
                # Add body tokens to index
                for position, token in enumerate(body_tokens):
                    inverted_index._python_tokens.add(token.stemmed)
                    if token.stemmed not in inverted_index._python_body_postings:
                        inverted_index._python_body_postings[token.stemmed] = defaultdict(list)
                    inverted_index._python_body_postings[token.stemmed][doc_id].append(position)
        
        return inverted_index

    def get_postings(self, token: str) -> tuple[dict, dict]:
        """
        Get posting lists for a token.
        Returns a tuple of (title_postings, body_postings).
        """
        if self._python_mode:
            title_postings = self._python_title_postings.get(token, {})
            body_postings = self._python_body_postings.get(token, {})
            return title_postings, body_postings
        
        if self._cpp_index is None:
            return {}, {}
        
        result = self._cpp_index.get_postings(token)
        if result is None:
            return {}, {}
        
        return result.title, result.body

    def get_document(self, doc_idx) -> Document:
        """
        Get document by index or ID.
        For Python mode: doc_idx can be string doc ID
        For C++ mode: doc_idx must be integer index
        """
        if self._python_mode:
            if doc_idx in self._python_documents:
                return self._python_documents[doc_idx]
            raise IndexError(f"Document {doc_idx} not found")
        
        if self._cpp_index is None:
            raise IndexError("Index not loaded")
        
        if doc_idx < 0 or doc_idx >= self.num_documents:
            raise IndexError("doc_idx out of range")
        
        # Fetch document text
        cpp_doc = self._cpp_index.get_document(doc_idx)
        if cpp_doc is None:
            raise IndexError(f"Document {doc_idx} not found")
        
        # Fetch document tokens
        doc_tokens = self._cpp_index.get_document_tokens(doc_idx)
        if doc_tokens is None:
            # If tokens not available, return empty lists
            title_tokens = []
            body_tokens = []
        else:
            # Convert C++ StemmedToken objects to tuples
            title_tokens = [
                (token.stemmed, token.start, token.end)
                for token in doc_tokens.title_tokens
            ]
            body_tokens = [
                (token.stemmed, token.start, token.end)
                for token in doc_tokens.body_tokens
            ]
        
        return Document(
            id=cpp_doc.id,
            url=cpp_doc.url,
            title=cpp_doc.title,
            body=cpp_doc.body,
            title_tokens=title_tokens,
            body_tokens=body_tokens,
        )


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
