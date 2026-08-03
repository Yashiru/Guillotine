<div align="center">
  <img src="assets/logo.png" alt="Guillotine logo" width="200">
  <h1>🔪 Guillotine</h1>
</div>

An ultra-fast **byte-pair-encoding tokenizer** written from scratch in Rust, with
Python bindings via [PyO3](https://pyo3.rs) - and a rigorous benchmark harness
that pits it against the two Rust heavyweights of the field, **OpenAI tiktoken**
and **HuggingFace `tokenizers`**.

GPT-2 style: text is split with a regex, then BPE merges are learned *inside*
each chunk (they never cross a chunk boundary). A trained tokenizer is fully
described by its `merges` and `vocab`, serialized to a single JSON file. Because
Guillotine operates on **raw bytes**, its vocabulary maps 1:1 onto tiktoken's
`mergeable_ranks` - which is what lets the encode benchmark compare the two on an
*identical* vocabulary (see [Methodology](#methodology)).

```python
from guillotine import Tokenizer

tok = Tokenizer.train(text, vocab_size=16384)
ids = tok.encode("pub fn main() {}")
tok.encode_batch(list_of_strings)              # parallel (rayon, GIL released)
tok.save("tok.json"); Tokenizer.load("tok.json")
```

## Architecture

A Cargo workspace that keeps the engine independent of its bindings:

```
crates/guillotine-core/   pure-Rust engine (no PyO3): pre_tokenizer, trainer,
                          model (encode/decode), vocab, serialization, error
crates/guillotine-py/     thin PyO3 layer: #[pyclass] Tokenizer over the core
python/guillotine/        Python package (re-exports Tokenizer) + type stubs (.pyi)
benchmarks/ , tests/      Python benchmark harness + parity gate
```

`guillotine-core` is a normal, testable, publishable Rust crate (`cargo test`,
`cargo bench` with criterion); `guillotine-py` only handles the GIL, threading,
the bulk `u16` path, and error translation. Errors are typed (`thiserror`); the
pre-tokenizer's regex is per-instance, so a tokenizer loaded with a custom pattern
encodes with that pattern.

## Build

```bash
uv venv && uv pip install -e '.[bench]'        # bench deps: tiktoken, tokenizers, datasets, …
uv run maturin develop --release               # compile the Rust extension into the venv
uv run pytest tests/ -q                         # parity gate
cargo test --workspace                          # Rust unit/integration tests
```

## Benchmarks

Two axes, chosen to be honest about each library's remit:

- **Training throughput** - Guillotine vs HuggingFace `tokenizers`. tiktoken has
  no training path (it ships a frozen vocabulary), so it sits this one out by
  design. Both learn a byte-level BPE to the same `vocab_size` on the same
  corpus, pinned to **one thread** (`RAYON_NUM_THREADS=1`).
- **Encode throughput** - Guillotine vs tiktoken vs HF, **single-threaded**
  (`encode` / `encode_ordinary`, not the batch paths). Guillotine and tiktoken run
  on an **identical vocabulary** (parity-gated); HF uses its own byte-level vocab.

### Methodology

The numbers only mean something if the setups are comparable, so the harness
enforces:

- **Parity before timing.** For the encode axis we train Guillotine, load its
  *exact* merges into tiktoken via `mergeable_ranks` + the same GPT-2 `pat_str`,
  and assert both emit identical token ids on probes **and** a held-out slice
  before either is timed ([`benchmarks/parity.py`](benchmarks/parity.py)). Both
  libraries pre-tokenize with the same `fancy-regex` engine, so parity is exact.
- **Held-out corpus.** Encoding is measured on text disjoint from the training
  slice, so nothing is memorized.
- **Median + IQR, not mean.** A warm-up pass is discarded, then N reps; the
  headline is the median with inter-quartile whiskers (one GC pause shouldn't
  move it).
- **Honest single-thread.** Guillotine's `train` and `encode` are single-threaded;
  HF is pinned to one thread to match. Each training run is a fresh subprocess so
  `ru_maxrss` reflects that one run's peak.

### Results

Corpus: a 40 MB slice of WikiText-103-raw (train) / 6 MB held-out, single core,
at realistic vocab sizes (16 k up to GPT-2's 50257 and GPT-4 / cl100k's 100256).
Reproduce with the commands under [Reproduce](#reproduce).

**Training** - Guillotine stays ahead of single-thread HF at every vocabulary
size, with a throughput curve that stays flat all the way to 100 k and an order
of magnitude less memory.

![training throughput](benchmarks/results/train.png)

| vocab | Guillotine | HF `tokenizers` | peak RSS (G / HF) |
|-------:|-----------:|----------------:|:------------------|
|  16384 | **6.5 MB/s** | 4.6 MB/s | **168 MB** / 3277 MB |
|  32768 | **6.1 MB/s** | 4.5 MB/s | **168 MB** / 3277 MB |
|  50257 | **6.1 MB/s** | 4.5 MB/s | **168 MB** / 3277 MB |
| 100256 | **6.1 MB/s** | 4.4 MB/s | **168 MB** / 3277 MB |

The memory gap (~20× at 100 k) comes from the [incremental
index](#implementation-notes): Guillotine never holds the corpus as a token
stream, only unique chunks and their pair counts.

**Optimization - linear scan → lazy max-heap.** Picking the most frequent pair
each merge used to be a full linear scan over every distinct pair, so training
degraded steeply as the vocabulary grew. A lazy-deletion max-heap (pop the best
pair, skip stale-count entries) replaces it - and learns **byte-for-byte
identical merges** (verified by diffing every merge; the heap's tie-break
reproduces the old argmax exactly, so the parity gate still holds). The flat
curve above is the payoff: on an 8 MB slice the old scan fell from 7.3 to 2.3
MB/s between 8 k and 32 k vocab, while the heap holds ~6 MB/s all the way to
100 k. Below ~13 k merges the scan's lighter bookkeeping still wins; past that
the heap pulls steadily ahead.

**Encode** - three backends, one thread, encoding the same held-out corpus.
Guillotine and tiktoken run on an **identical vocabulary** (Guillotine's merges
loaded into tiktoken, parity-gated); HF uses its own byte-level vocab of the same
size.

![encode throughput](benchmarks/results/encode.png)

| vocab | Guillotine | tiktoken | HF `tokenizers` |
|-------:|-----------:|---------:|----------------:|
|  16384 | **56.7 MB/s** | 33.3 MB/s | 3.4 MB/s |
|  50257 | **59.4 MB/s** | 33.9 MB/s | 3.0 MB/s |
| 100256 | **54.7 MB/s** | 31.5 MB/s | 3.1 MB/s |

**Guillotine is now ~1.7× faster than tiktoken on single-thread encode**, and
still **byte-for-byte identical** (the parity gate runs on every measurement). The
lever was the [pre-tokenizer](#implementation-notes): swapping `fancy-regex` (which
the GPT-2 lookahead forces into a slow backtracking engine) for the DFA-backed
`regex` crate on a lookahead-free pattern, with an exact whitespace fixup. That
took encode from ~24 to ~57 MB/s. `encode_parallel` (split one string at safe
boundaries, encode blocks with rayon) reaches ~145 MB/s. **HF is slowest here**
because encoding one large string on one thread is not its fast path; it is built
for parallel `encode_batch`.

### Reproduce

```bash
uv run python benchmarks/fetch_corpus.py \
    --config wikitext-103-raw-v1 --train-mb 40 --heldout-mb 6
uv run python benchmarks/bench_train.py  --vocab-sizes 16384 32768 50257 100256 --reps 3
uv run python benchmarks/bench_encode.py --vocab-sizes 16384 32768 50257 100256 --reps 5
uv run python benchmarks/plot.py
```

## Implementation notes

- **Pre-tokenization** is the throughput bottleneck, so the default GPT-2 pattern
  runs on the fast [`regex`](https://docs.rs/regex) crate (DFA/NFA) rather than
  [`fancy-regex`](https://docs.rs/fancy-regex), whose backtracking engine the
  lookahead `\s+(?!\S)` forces. The lookahead is dropped (`\s+`) and reproduced
  **exactly** by a small boundary fixup: a whitespace run before a non-space keeps
  all but its last char together, and the last char joins the next token if it is a
  literal space or stands alone otherwise. Custom patterns fall back to
  `fancy-regex`. (This is the change that overtook tiktoken on single-thread encode.)
- **Training** keeps a global adjacent-pair count plus an index of which chunks
  contain each pair, so a merge only rescans the affected chunks - not the corpus.
  The best pair each merge is popped from a **lazy-deletion max-heap** (updated
  counts are pushed; stale pops are discarded), which keeps throughput flat as the
  vocabulary grows instead of degrading like the old per-merge linear scan.
- **Encoding** takes a whole-chunk fast path first (a pre-token equal to a vocab
  entry -> one id, no BPE); otherwise it merges over a linked list with cached
  pair ranks (only the two neighbours of a merge are re-looked-up), reusing
  thread-local scratch buffers across calls and an `FxHashMap` for lookups.
  `encode_batch` runs strings in parallel; `encode_parallel` splits one large
  string at safe whitespace boundaries and encodes the blocks in parallel (same
  ids as `encode`). Both release the GIL.
- **On-disk format** is a single JSON file (`pattern`, `merges`, `vocab` as hex),
  loadable back into an identical tokenizer.

## Provenance

Extracted (with history) from the `tokenizer-rs/` sub-component of my
[rust-gpt](https://github.com/Yashiru/rust-gpt) project, where it began life as
an optional accelerator for a pure-Python BPE.
