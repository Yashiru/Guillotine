"""Encode benchmark: Guillotine vs tiktoken, single-threaded, identical vocabulary.

We train Guillotine on `train.txt`, hand the *exact* merges to tiktoken
(`parity.build_tiktoken`), and gate on parity - both must emit identical ids on
the probe set before anything is timed. Then each encodes the held-out corpus on
one thread (`encode` / `encode_ordinary`, not the batch/parallel paths), reported
as MB/s and tokens/s with a median + IQR.

Because the vocabulary is identical and parity is proven, the only thing left
varying is the encode implementation itself - which is exactly what we want to
measure.
"""

from __future__ import annotations

import argparse
import json

from common import PROBES, RESULTS_DIR, load_corpus, throughput
from parity import build_tiktoken, check_parity


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--train-corpus", default="train.txt")
    ap.add_argument("--encode-corpus", default="heldout.txt")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    import guillotine

    train_text, _ = load_corpus(args.train_corpus)
    enc_text, nbytes = load_corpus(args.encode_corpus)

    print(f"training guillotine (vocab={args.vocab}) on {args.train_corpus} …")
    tok = guillotine.Tokenizer.train(train_text, args.vocab)
    enc = build_tiktoken(tok)

    print("checking parity (guillotine ids == tiktoken ids) …")
    check_parity(tok, enc, PROBES)
    # Also parity-check on a real slice of the encode corpus, not just tiny probes.
    slice_ = enc_text[:20000]
    if tok.encode(slice_) != enc.encode_ordinary(slice_):
        raise AssertionError("parity mismatch on held-out slice - refusing to benchmark")
    ntok = len(tok.encode(enc_text))
    print(f"parity OK - encoding {nbytes/1e6:.1f} MB -> {ntok} tokens "
          f"({nbytes/ntok:.2f} bytes/token)\n")

    from common import timed

    backends = {
        "guillotine": lambda: tok.encode(enc_text),
        "tiktoken": lambda: enc.encode_ordinary(enc_text),
    }

    results = {"axis": "encode", "corpus": args.encode_corpus, "corpus_mb": nbytes / 1e6,
               "vocab_size": tok.vocab_size, "tokens": ntok, "runs": []}
    for name, fn in backends.items():
        times = timed(fn, warmup=args.warmup, reps=args.reps)
        summary = throughput(times, nbytes)
        summary.update(backend=name, tokens_per_s_median=ntok / summary["median_s"])
        results["runs"].append(summary)
        print(f"{name:>10s}  {summary['mbps_median']:6.2f} MB/s  "
              f"(IQR {summary['mbps_q1']:.2f}-{summary['mbps_q3']:.2f})  "
              f"{summary['tokens_per_s_median']/1e6:.2f} Mtok/s")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "encode.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {RESULTS_DIR / 'encode.json'}")


if __name__ == "__main__":
    main()
