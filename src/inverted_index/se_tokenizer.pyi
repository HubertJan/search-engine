"""Type stubs for se_tokenizer C++ extension module."""

from typing import List

class StemmedToken:
    """A token with its stemmed form and position in the original text."""

    stemmed: str
    start: int
    end: int

    def __init__(self) -> None: ...
    def __repr__(self) -> str: ...

class SETokenizer:
    """Tokenizer for search engine text processing."""

    def __init__(self) -> None: ...
    def tokenize(self, text: str) -> List[StemmedToken]:
        """Tokenize and stem the input text.

        Args:
            text: The text to tokenize

        Returns:
            List of stemmed tokens with position information
        """
        ...
