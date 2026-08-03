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

## Build

```bash
uv venv && uv pip install -e '.[bench]'        # bench deps: tiktoken, tokenizers, datasets, …
uv run maturin develop --release               # compile the Rust extension into the venv
uv run pytest tests/ -q                         # parity gate
```

## Benchmarks

Two axes, chosen to be honest about each library's remit:

- **Training throughput** - Guillotine vs HuggingFace `tokenizers`. tiktoken has
  no training path (it ships a frozen vocabulary), so it sits this one out by
  design. Both learn a byte-level BPE to the same `vocab_size` on the same
  corpus, pinned to **one thread** (`RAYON_NUM_THREADS=1`).
- **Encode throughput** - Guillotine vs tiktoken, on an **identical vocabulary**
  and **single-threaded** (`encode` / `encode_ordinary`, not the batch paths).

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

Corpus: an 8 MB slice of WikiText-2-raw (train) / 2 MB held-out, single core.
Reproduce with the commands under [Reproduce](#reproduce).

**Training** - Guillotine stays ahead of single-thread HF at every vocabulary
size, with a nearly flat throughput curve and an order of magnitude less memory.

![training throughput](benchmarks/results/train.png)

| vocab | Guillotine | HF `tokenizers` | peak RSS (G / HF) |
|------:|-----------:|----------------:|:------------------|
|  8192 | **4.7 MB/s** | 4.3 MB/s | **63 MB** / 661 MB |
| 16384 | **4.6 MB/s** | 4.3 MB/s | **63 MB** / 661 MB |
| 32768 | **4.5 MB/s** | 4.1 MB/s | **63 MB** / 661 MB |

The memory gap (~10×) comes from the [incremental index](#implementation-notes):
Guillotine never holds the corpus as a token stream, only unique chunks and their
pair counts.

**Optimization - linear scan → lazy max-heap.** Picking the most frequent pair
each merge used to be a full linear scan over every distinct pair, so training
degraded steeply as the vocabulary grew. Replacing it with a lazy-deletion
max-heap (pop the best pair, skip entries whose count is stale) flattens that
curve - and learns **byte-for-byte identical merges** (verified by diffing all
16,128 merges; the heap's tie-break reproduces the old argmax exactly, so the
parity gate still holds).

| vocab | linear scan | lazy heap |
|------:|------------:|----------:|
|  8192 | 7.3 MB/s | 4.7 MB/s |
| 16384 | 4.2 MB/s | 4.6 MB/s |
| 32768 | 2.3 MB/s | **4.5 MB/s** |

The scan is cheaper below ~13 k merges (little bookkeeping), but its per-merge
cost grows with the vocabulary while the heap's does not - so the heap is ~2×
faster by 32 k and pulls further ahead toward production vocab sizes (50 k-100 k).

**Encode** - tiktoken wins here, and that's the useful finding.

![encode throughput](benchmarks/results/encode.png)

| | Guillotine | tiktoken |
|-|-----------:|---------:|
| single-thread | 15.2 MB/s | **33.9 MB/s** |

Same ids, ~2.2× slower: tiktoken's `byte_pair_merge` amortizes the
lowest-rank-pair search, while Guillotine's `encode_chunk` still rescans the pair
list each step. Now that training uses a heap, **this is the main remaining
target** - a priority queue over ranks per chunk - and the parity gate means it
can be chased without silently changing outputs.

### Reproduce

```bash
uv run python benchmarks/fetch_corpus.py \
    --config wikitext-2-raw-v1 --train-mb 8 --heldout-mb 2   # or wikitext-103 for bigger runs
uv run python benchmarks/bench_train.py --vocab-sizes 8192 16384 32768 --reps 3
uv run python benchmarks/bench_encode.py --vocab 16384
uv run python benchmarks/plot.py
```

## Implementation notes

- **Pre-tokenization** uses [`fancy-regex`](https://docs.rs/fancy-regex) because
  the GPT-2 pattern contains a lookahead (`\s+(?!\S)`) the standard `regex` crate
  rejects. tiktoken uses the same crate, so pre-tokenization matches exactly.
- **Training** keeps a global adjacent-pair count plus an index of which chunks
  contain each pair, so a merge only rescans the affected chunks - not the corpus.
  The best pair each merge is popped from a **lazy-deletion max-heap** (updated
  counts are pushed; stale pops are discarded), which keeps throughput flat as the
  vocabulary grows instead of degrading like the old per-merge linear scan.
- **Encoding** repeatedly merges the present pair with the lowest rank; batch
  encoding is parallelized with rayon and releases the GIL.
- **On-disk format** is a single JSON file (`pattern`, `merges`, `vocab` as hex),
  loadable back into an identical tokenizer.

## Provenance

Extracted (with history) from the `tokenizer-rs/` sub-component of my
[rust-gpt](https://github.com/Yashiru/rust-gpt) project, where it began life as
an optional accelerator for a pure-Python BPE.
