"""Guillotine - an ultra-fast Rust BPE tokenizer.

The `Tokenizer` class is implemented in Rust (the `_guillotine` extension) and
re-exported here so `from guillotine import Tokenizer` works.
"""

from ._guillotine import Tokenizer

__all__ = ["Tokenizer"]
