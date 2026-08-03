"""Encode benchmark: Guillotine vs tiktoken vs HuggingFace tokenizers, single-thread.

Swept over realistic vocab sizes (up to GPT-4 / cl100k scale). For each size:

  - Guillotine is trained, and its *exact* merges are loaded into tiktoken via
    `mergeable_ranks` + the same GPT-2 pattern. Those two are gated on parity
    (identical ids) so they are compared on an **identical vocabulary** - the
    honest "who encodes the same thing faster" comparison.
  - HF trains its own byte-level BPE to the same vocab size (its **own**
    vocabulary, labelled as such) - the realistic as-shipped encoder.

All three encode the same held-out corpus on one thread; the metric is MB/s of
input (median + IQR), which is comparable no matter how many tokens each
vocabulary emits.
"""

from __future__ import annotations

import os

os.environ.setdefault("RAYON_NUM_THREADS", "1")  # keep HF (and tiktoken) single-threaded

import argparse
import json

from common import PROBES, RESULTS_DIR, load_corpus, throughput, timed
from parity import build_tiktoken, check_parity


def train_hf(text: str, vocab_size: int):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[],
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tk.train_from_iterator([text], trainer=trainer)
    return tk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[16384, 32768, 50257, 100256])
    ap.add_argument("--train-corpus", default="train.txt")
    ap.add_argument("--encode-corpus", default="heldout.txt")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    import guillotine

    train_text, _ = load_corpus(args.train_corpus)
    enc_text, nbytes = load_corpus(args.encode_corpus)

    results = {"axis": "encode", "corpus": args.encode_corpus, "corpus_mb": nbytes / 1e6,
               "runs": []}
    for vocab_size in args.vocab_sizes:
        print(f"\n=== vocab {vocab_size} ===")
        print("  training guillotine + building tiktoken (identical merges) …")
        tok = guillotine.Tokenizer.train(train_text, vocab_size)
        enc = build_tiktoken(tok)
        check_parity(tok, enc, PROBES)
        slice_ = enc_text[:20000]
        if tok.encode(slice_) != enc.encode_ordinary(slice_):
            raise AssertionError("parity mismatch on held-out slice - refusing to benchmark")

        print("  training HF (own byte-level vocab) …")
        hf = train_hf(train_text, vocab_size)

        backends = {
            "guillotine": lambda: tok.encode(enc_text),
            "tiktoken": lambda: enc.encode_ordinary(enc_text),
            "hf": lambda: hf.encode(enc_text).ids,
        }
        ntokens = {"guillotine": len(tok.encode(enc_text)), "hf": len(hf.encode(enc_text).ids)}
        for name, fn in backends.items():
            times = timed(fn, warmup=args.warmup, reps=args.reps)
            summary = throughput(times, nbytes)
            summary.update(backend=name, vocab_size=vocab_size,
                           bytes_per_token=(nbytes / ntokens[name]) if name in ntokens else None)
            results["runs"].append(summary)
            print(f"  {name:>10s}  {summary['mbps_median']:6.2f} MB/s  "
                  f"(IQR {summary['mbps_q1']:.2f}-{summary['mbps_q3']:.2f})")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "encode.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {RESULTS_DIR / 'encode.json'}")


if __name__ == "__main__":
    main()
