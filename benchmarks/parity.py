"""Build a tiktoken encoder from a Guillotine-trained vocabulary, and assert parity.

This is the methodological hinge of the encode benchmark. tiktoken can't be
*trained*, but it can *load* an arbitrary byte-level BPE via `mergeable_ranks`
(a `dict[bytes, int]`). Guillotine is itself a raw-byte BPE whose token id equals
its merge rank, so its vocabulary maps onto tiktoken's ranks 1:1 - and both use
the same `fancy-regex` engine with the same GPT-2 pattern for pre-tokenization.

So we can hand tiktoken *exactly* the merges Guillotine learned, verify the two
produce identical token ids, and only then time them. Without this gate we'd be
comparing two different vocabularies and the throughput numbers would be
meaningless.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_tiktoken(tok, tmp_path: str = "/tmp/guillotine_parity.json"):
    """Return a `tiktoken.Encoding` carrying `tok`'s exact merges + pattern.

    `tok` is a `guillotine.Tokenizer`. We round-trip through its JSON `save`
    format (the authoritative source of the id -> bytes mapping) rather than
    reconstructing merges by hand.
    """
    import tiktoken

    tok.save(tmp_path)
    data = json.loads(Path(tmp_path).read_text(encoding="utf-8"))
    mergeable_ranks = {bytes.fromhex(h): int(sid) for sid, h in data["vocab"].items()}
    return tiktoken.Encoding(
        name="guillotine_parity",
        pat_str=data["pattern"],
        mergeable_ranks=mergeable_ranks,
        special_tokens={},
    )


def check_parity(tok, enc, probes) -> None:
    """Assert Guillotine and the tiktoken encoder agree on every probe (same ids)."""
    for s in probes:
        g = tok.encode(s)
        t = enc.encode_ordinary(s)
        if g != t:
            raise AssertionError(
                f"parity mismatch on {s!r}\n  guillotine={g}\n  tiktoken  ={t}"
            )


if __name__ == "__main__":
    # Quick self-check on a small in-line corpus.
    import guillotine

    from common import PROBES

    SAMPLE = (Path(__file__).read_text() * 4)  # this file, repeated - varied enough
    tok = guillotine.Tokenizer.train(SAMPLE, 1024)
    enc = build_tiktoken(tok)
    check_parity(tok, enc, PROBES)
    print(f"parity OK on {len(PROBES)} probes (vocab_size={tok.vocab_size})")
