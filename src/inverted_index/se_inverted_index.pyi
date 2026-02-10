"""Type stubs for se_inverted_index C++ extension module."""

from typing import Dict, List, Optional

from .se_tokenizer import StemmedToken

class PostingLists:
    """Posting lists for title and body fields."""

    title: Dict[int, List[int]]
    body: Dict[int, List[int]]

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

class DocumentTokens:
    """Tokens extracted from a document's title and body."""

    title_tokens: List[StemmedToken]
    body_tokens: List[StemmedToken]

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

class Document:
    """A document with metadata and content."""

    id: str
    url: str
    title: str
    body: str

    def __init__(self, id: str, url: str, title: str, body: str) -> None: ...
    def __repr__(self) -> str: ...

class InvertedIndex:
    """An inverted index for efficient document search."""

    def __init__(self, index_dir: str) -> None:
        """Initialize InvertedIndex from the given index directory.

        Args:
            index_dir: Path to the directory containing index files
        """
        ...

    def document_count(self) -> int:
        """Get the total number of documents in the index."""
        ...

    def get_postings(self, token: str) -> Optional[PostingLists]:
        """Get posting lists for a given token.

        Args:
            token: The token to look up

        Returns:
            PostingLists if token exists, None otherwise
        """
        ...

    def get_document_tokens(self, docid: int) -> Optional[DocumentTokens]:
        """Get tokens for a document by ID.

        Args:
            docid: The document ID

        Returns:
            DocumentTokens if document exists, None otherwise
        """
        ...

    def get_document(self, docid: int) -> Optional[Document]:
        """Get document by ID.

        Args:
            docid: The document ID

        Returns:
            Document if exists, None otherwise
        """
        ...

    def __repr__(self) -> str: ...
