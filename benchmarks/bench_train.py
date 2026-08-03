"""Training benchmark: Guillotine vs HuggingFace `tokenizers`, single-threaded.

Both learn a byte-level BPE to the *same* vocab size on the *same* corpus; we
report throughput (MB/s) and peak RSS. tiktoken is absent by design - it ships a
frozen vocabulary and has no training path, so it can't take part in this axis.

Each (backend, vocab_size) training runs in a **fresh subprocess** (`--worker`)
so `getrusage(RUSAGE_SELF).ru_maxrss` reflects that one run's peak, not a
high-water mark polluted by earlier runs. HF is pinned to one thread with
`RAYON_NUM_THREADS=1` so the comparison is genuinely single-core - Guillotine's
`train` is single-threaded too.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

from common import RESULTS_DIR, load_corpus, throughput


def _peak_rss_mb() -> float:
    # ru_maxrss is kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _train_guillotine(text: str, vocab_size: int) -> int:
    import guillotine

    tok = guillotine.Tokenizer.train(text, vocab_size)
    return tok.vocab_size


def _train_hf(text: str, vocab_size: int) -> int:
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
    return tk.get_vocab_size()


TRAINERS = {"guillotine": _train_guillotine, "hf": _train_hf}


def run_worker(backend: str, vocab_size: int, corpus: str) -> None:
    """One training run; prints a JSON line with wall-time, MB/s and peak RSS."""
    text, nbytes = load_corpus(corpus)
    base_rss = _peak_rss_mb()
    t0 = time.perf_counter()
    achieved = TRAINERS[backend](text, vocab_size)
    dt = time.perf_counter() - t0
    print(json.dumps({
        "backend": backend,
        "vocab_size": vocab_size,
        "achieved_vocab": achieved,
        "seconds": dt,
        "mbps": (nbytes / 1e6) / dt,
        "peak_rss_mb": _peak_rss_mb() - base_rss,
    }))


def _spawn(backend: str, vocab_size: int, corpus: str) -> dict:
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    out = subprocess.run(
        [sys.executable, __file__, "--worker", backend,
         "--vocab", str(vocab_size), "--corpus", corpus],
        capture_output=True, text=True, env=env, cwd=os.path.dirname(__file__),
    )
    if out.returncode != 0:
        raise RuntimeError(f"{backend} worker failed:\n{out.stderr}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", choices=list(TRAINERS))
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--corpus", default="train.txt")
    ap.add_argument("--vocab-sizes", type=int, nargs="+", default=[8192, 16384])
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    if args.worker:
        run_worker(args.worker, args.vocab, args.corpus)
        return

    _, nbytes = load_corpus(args.corpus)
    results = {"axis": "train", "corpus": args.corpus, "corpus_mb": nbytes / 1e6,
               "reps": args.reps, "runs": []}
    for vocab_size in args.vocab_sizes:
        for backend in TRAINERS:
            samples = [_spawn(backend, vocab_size, args.corpus) for _ in range(args.reps)]
            times = [s["seconds"] for s in samples]
            summary = throughput(times, nbytes)
            summary.update(
                backend=backend, vocab_size=vocab_size,
                peak_rss_mb=max(s["peak_rss_mb"] for s in samples),
                achieved_vocab=samples[-1]["achieved_vocab"],
            )
            results["runs"].append(summary)
            print(f"{backend:>10s}  vocab={vocab_size:<6d}  "
                  f"{summary['mbps_median']:6.2f} MB/s  "
                  f"(IQR {summary['mbps_q1']:.2f}-{summary['mbps_q3']:.2f})  "
                  f"peak {summary['peak_rss_mb']:.0f} MB")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "train.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {RESULTS_DIR / 'train.json'}")


if __name__ == "__main__":
    main()
