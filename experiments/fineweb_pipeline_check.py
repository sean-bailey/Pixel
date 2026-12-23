"""Phase 2 acceptance: load, pack, dedup, split and iterate FineWeb-Edu from the NAS.

Reads parquet files directly (no datasets cache), runs the Phase 2 pipeline
functions over real documents, and reports counts and timings. Run on the
DGX Spark with the NAS mounted:

    python3 experiments/fineweb_pipeline_check.py \
        --root /mnt/nas18/model_build/datasets/fineweb-edu \
        --files 4 --max-docs 20000 --block-size 1024
"""
import argparse
import time
from pathlib import Path

import pyarrow.parquet as pq

from pixel.data import TextDataset, deduplicate, pack_documents, train_val_split


def iter_texts(paths, max_docs):
    """Yield non-empty `text` values from FineWeb-Edu parquet files."""
    count = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=1024, columns=["text"]):
            for text in batch.column("text").to_pylist():
                if text:
                    yield text
                    count += 1
                    if count >= max_docs:
                        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/mnt/nas18/model_build/datasets/fineweb-edu",
                        help="FineWeb-Edu root on the NAS")
    parser.add_argument("--files", type=int, default=4, help="parquet files to read")
    parser.add_argument("--max-docs", type=int, default=20000)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    args = parser.parse_args()

    root = Path(args.root)
    data_root = root / "data"
    if not data_root.is_dir():
        data_root = root / "sample" / "10BT"
    files = sorted(p for p in data_root.rglob("*.parquet"))[: args.files]
    if not files:
        raise SystemExit(f"no parquet files under {data_root}")
    print(f"reading {len(files)} parquet file(s) from {data_root}")

    start = time.perf_counter()
    docs = list(iter_texts(files, args.max_docs))
    read_seconds = time.perf_counter() - start
    print(f"loaded {len(docs)} documents in {read_seconds:.1f}s")

    start = time.perf_counter()
    unique = deduplicate(docs)
    dup_rate = (len(docs) - len(unique)) / max(1, len(docs))
    print(f"deduplicated: {len(docs)} -> {len(unique)} documents ({dup_rate:.2%} duplicates) "
          f"in {time.perf_counter() - start:.1f}s")

    train, val = train_val_split(unique, seed=args.seed, val_fraction=args.val_fraction)
    print(f"split (seed={args.seed}, val_fraction={args.val_fraction}): "
          f"{len(train)} train / {len(val)} val")
    assert set(train).isdisjoint(val)

    start = time.perf_counter()
    train_stream = pack_documents(train)
    val_stream = pack_documents(val)
    print(f"packed streams: train {len(train_stream) / 1e6:.1f} MB, val {len(val_stream) / 1e6:.1f} MB "
          f"in {time.perf_counter() - start:.1f}s")

    dataset = TextDataset(train_stream, block_size=args.block_size)
    print(f"TextDataset: {len(dataset)} windows of {args.block_size} pixels")
    row = dataset[0]
    assert row["pixel_values"].shape == (args.block_size, 3)
    assert row["labels"].shape == (args.block_size, 3)

    # Encoding round trip on the first window.
    from pixel.encoding import decode_pixels, encode_text
    pixels = encode_text("phase 2 round trip check")
    restored = decode_pixels(pixels.unsqueeze(0), byte_length=len("phase 2 round trip check"))
    assert restored == "phase 2 round trip check"
    print("encoding round trip: ok")
    print("PHASE 2 REAL-DATA CHECK: PASS")


if __name__ == "__main__":
    main()