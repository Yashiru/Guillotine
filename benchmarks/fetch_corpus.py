"""Download a fixed public corpus and split it into disjoint train / held-out files.

Default source is WikiText (via `datasets`) - public and reproducible. Rows are
streamed and concatenated until each target size is reached; the held-out slice
starts *after* the train slice, so the encode benchmark always runs on text the
tokenizer was never trained on. Output is cached under `data/`, so re-running is
a no-op unless `--force` is passed.

    python benchmarks/fetch_corpus.py                       # 20 MB train / 4 MB held-out
    python benchmarks/fetch_corpus.py --config wikitext-2-raw-v1 --train-mb 8 --heldout-mb 2
"""

from __future__ import annotations

import argparse

from common import DATA_DIR


def _stream_rows(dataset: str, config: str):
    from datasets import load_dataset

    # Streaming avoids caching the full parquet locally and sidesteps a URI-parse
    # incompatibility some datasets/huggingface_hub combos hit on canonical names.
    ds = load_dataset(dataset, config, split="train", streaming=True)
    for row in ds:
        text = row["text"]
        if text and text.strip():
            yield text


def _fill(rows, train_bytes: int, heldout_bytes: int) -> tuple[bytes, bytes]:
    """Consume `rows` into a train buffer, then a held-out buffer (disjoint)."""
    train, held = bytearray(), bytearray()
    for text in rows:
        chunk = text.encode("utf-8")
        if len(train) < train_bytes:
            train += chunk
        elif len(held) < heldout_bytes:
            held += chunk
        else:
            break
    return bytes(train), bytes(held)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="Salesforce/wikitext")
    ap.add_argument("--config", default="wikitext-103-raw-v1")
    ap.add_argument("--train-mb", type=float, default=20.0)
    ap.add_argument("--heldout-mb", type=float, default=4.0)
    ap.add_argument("--force", action="store_true", help="re-fetch even if cached")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    train_path, held_path = DATA_DIR / "train.txt", DATA_DIR / "heldout.txt"
    if train_path.exists() and held_path.exists() and not args.force:
        print(f"cached: {train_path} ({train_path.stat().st_size/1e6:.1f} MB), "
              f"{held_path} ({held_path.stat().st_size/1e6:.1f} MB) - use --force to refetch")
        return

    print(f"streaming {args.dataset}/{args.config} …")
    train, held = _fill(
        _stream_rows(args.dataset, args.config),
        int(args.train_mb * 1e6),
        int(args.heldout_mb * 1e6),
    )
    train_path.write_bytes(train)
    held_path.write_bytes(held)
    print(f"wrote {train_path} ({len(train)/1e6:.1f} MB) and "
          f"{held_path} ({len(held)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
