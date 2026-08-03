"""Parity gate: Guillotine and a tiktoken encoder built from its merges must agree.

This is the invariant the encode benchmark relies on - given the *same*
vocabulary (Guillotine's raw-byte merges loaded into tiktoken via
`mergeable_ranks`, with the same GPT-2 pattern), both encoders emit identical
token ids. If this ever breaks, the encode numbers are comparing two different
things and must not be trusted.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))

guillotine = pytest.importorskip("guillotine", reason="extension not built (maturin develop)")
pytest.importorskip("tiktoken", reason="tiktoken not installed (pip install '.[bench]')")

from parity import build_tiktoken, check_parity  # noqa: E402
from common import PROBES  # noqa: E402

SAMPLE = """
pub fn main() {
    let xs: Vec<u32> = (0..10).collect();
    println!("{:?}", xs);
}
// it's a comment with don't/can't and numbers 12345 + 0xFF_u8
const GREETING: &str = "héllo, wörld, 你好";
The quick brown fox jumps over the lazy dog, again and again and again.
"""


@pytest.mark.parametrize("vocab_size", [384, 512, 1024])
def test_encode_parity_with_tiktoken(vocab_size):
    tok = guillotine.Tokenizer.train(SAMPLE, vocab_size)
    enc = build_tiktoken(tok)
    check_parity(tok, enc, PROBES)  # raises on any mismatch


def test_decode_roundtrip():
    tok = guillotine.Tokenizer.train(SAMPLE, 512)
    for s in PROBES:
        assert tok.decode(tok.encode(s)) == s, f"round-trip failed on {s!r}"


def test_train_compresses():
    tok = guillotine.Tokenizer.train(SAMPLE, 512)
    assert 256 < tok.vocab_size <= 512
    assert len(tok.encode(SAMPLE)) < len(SAMPLE.encode("utf-8"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
