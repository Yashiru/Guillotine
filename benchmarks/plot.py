"""Render the benchmark JSON into bar charts (median height, IQR whiskers).

    python benchmarks/plot.py            # reads results/{train,encode}.json -> PNGs
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS_DIR  # noqa: E402

COLORS = {"guillotine": "#c0392b", "hf": "#f39c12", "tiktoken": "#2c3e50"}
LABELS = {"guillotine": "Guillotine", "hf": "HF tokenizers", "tiktoken": "tiktoken"}


def _bars(ax, rows, group_key, title):
    """One grouped bar chart; whiskers are the IQR of MB/s across reps."""
    backends = sorted({r["backend"] for r in rows}, key=lambda b: b != "guillotine")
    groups = sorted({r[group_key] for r in rows})
    width = 0.8 / len(backends)
    for i, backend in enumerate(backends):
        xs, ys, lo, hi = [], [], [], []
        for j, g in enumerate(groups):
            r = next((r for r in rows if r["backend"] == backend and r[group_key] == g), None)
            if r is None:
                continue
            xs.append(j + i * width)
            ys.append(r["mbps_median"])
            lo.append(r["mbps_median"] - r["mbps_q1"])
            hi.append(r["mbps_q3"] - r["mbps_median"])
        ax.bar(xs, ys, width, yerr=[lo, hi], capsize=3,
               color=COLORS.get(backend, "#888"), label=LABELS.get(backend, backend))
    ax.set_xticks([j + width * (len(backends) - 1) / 2 for j in range(len(groups))])
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_ylabel("MB/s (higher is better)")
    ax.set_title(title)
    ax.legend()


def main() -> None:
    train_path = RESULTS_DIR / "train.json"
    if train_path.exists():
        data = json.loads(train_path.read_text())
        fig, ax = plt.subplots(figsize=(7, 4.5))
        _bars(ax, data["runs"], "vocab_size",
              f"Training throughput ({data['corpus_mb']:.0f} MB, single-thread)")
        ax.set_xlabel("vocab_size")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "train.png", dpi=130)
        print(f"wrote {RESULTS_DIR / 'train.png'}")

    encode_path = RESULTS_DIR / "encode.json"
    if encode_path.exists():
        data = json.loads(encode_path.read_text())
        for r in data["runs"]:
            r["_x"] = "encode"
        fig, ax = plt.subplots(figsize=(5, 4.5))
        _bars(ax, [{**r, "grp": "encode"} for r in data["runs"]], "grp",
              f"Encode throughput ({data['corpus_mb']:.0f} MB held-out, "
              f"vocab={data['vocab_size']}, identical merges)")
        ax.set_xlabel("")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "encode.png", dpi=130)
        print(f"wrote {RESULTS_DIR / 'encode.png'}")


if __name__ == "__main__":
    main()
