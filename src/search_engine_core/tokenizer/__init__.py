# tokenizer subpackage shim
"""
Python subpackage exposing Tokenizer API.
This is a tiny shim that re-exports items from the compiled extension.
"""
from typing import TYPE_CHECKING

from .._core import Tokenizer, StemmedToken  # re-export actual classes from the extension

__all__ = ["Tokenizer", "StemmedToken"]

if TYPE_CHECKING:
    # Helpful for static type checkers: point them to your .pyi stubs if needed.
    from .. import tokenizer as _t  # no-op at runtime; a type-checker will pick up .pyi files
