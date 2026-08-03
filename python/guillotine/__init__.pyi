from typing import Callable, Optional

class Tokenizer:
    """A trained byte-pair-encoding tokenizer (implemented in Rust)."""

    @staticmethod
    def train(
        text: str,
        vocab_size: int,
        progress: Optional[Callable[[int, int], object]] = ...,
    ) -> "Tokenizer":
        """Train a tokenizer on `text` up to `vocab_size` tokens.

        `progress`, if given, is called as `progress(step, total)` (throttled).
        """
        ...

    def encode(self, text: str) -> list[int]:
        """Encode a string into token ids (single-threaded)."""
        ...

    def encode_parallel(self, text: str) -> list[int]:
        """Encode one large string in parallel. Same ids as `encode`."""
        ...

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode many strings in parallel (releases the GIL)."""
        ...

    def encode_u16_bytes(self, text: str) -> bytes:
        """Encode `text` as little-endian uint16 bytes. Requires vocab_size <= 65536."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back into a string."""
        ...

    def save(self, path: str) -> None:
        """Serialize to a JSON file."""
        ...

    @staticmethod
    def load(path: str) -> "Tokenizer":
        """Load a tokenizer from a JSON file produced by `save`."""
        ...

    @property
    def vocab_size(self) -> int: ...
    @property
    def pattern(self) -> str: ...
    def merges_list(self) -> list[tuple[int, int, int]]: ...
    def __repr__(self) -> str: ...
