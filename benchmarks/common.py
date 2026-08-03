"""Shared benchmark plumbing: timing, throughput stats, corpus loading.

The rules of the harness live here so every bench applies them identically:
a warm-up pass (never timed), N timed repetitions, and results reported as a
**median with an inter-quartile range** rather than a single mean - one slow run
(GC, a page fault) shouldn't move the headline number.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def timed(fn, *, warmup: int = 1, reps: int = 5) -> list[float]:
    """Run `fn` `warmup` times (discarded), then `reps` times, returning seconds."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def throughput(times: list[float], nbytes: int) -> dict:
    """Summarize timings as MB/s (median + IQR) over a payload of `nbytes`."""
    t = np.asarray(times, dtype=float)
    mbps = (nbytes / 1e6) / t
    return {
        "reps": int(t.size),
        "median_s": float(np.median(t)),
        "mbps_median": float(np.median(mbps)),
        "mbps_q1": float(np.percentile(mbps, 25)),
        "mbps_q3": float(np.percentile(mbps, 75)),
    }


def load_corpus(name: str) -> tuple[str, int]:
    """Read `data/<name>` and return (text, byte_count). Fails loudly if missing."""
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(
            f"corpus {path} not found - run `python benchmarks/fetch_corpus.py` first"
        )
    data = path.read_bytes()
    return data.decode("utf-8", errors="replace"), len(data)


# A small but varied probe set (keywords, contractions, unicode, mixed whitespace),
# reused by the parity gate - the same spirit as the original tokenizer test.
PROBES = [
    "pub fn main() {}",
    "let mut x: Vec<u32> = Vec::new();",
    "    indented\n\t\ttabs   and   spaces",
    "don't can't it's we're",
    "0xFF 123 4_096 3.14",
    "The quick brown fox jumps over the lazy dog.",
    "héllo wörld 你好 🦀",
    "a",
]
