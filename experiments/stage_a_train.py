"""Stage A launcher: pretrain a Pixel LM on FineWeb-Edu from the NAS.

Loads documents from FineWeb-Edu parquet files, deduplicates, splits, packs
into a byte stream (cached on local NVMe), and trains with the Phase 4 stack
(cosine + warmup, 8-bit AdamW by default, bf16 on CUDA).

Debug run (10BT sample):

    ~/pixel-venv/bin/python experiments/stage_a_train.py \
        --root /mnt/nas18/model_build/datasets/fineweb-edu/sample/10BT \
        --files 8 --max_docs 200000 --steps 100 --block_size 1024 \
        --output_dir ~/pixel-runs/stage-a-debug

Pretrain run (recorded subset of the full corpus):

    ~/pixel-venv/bin/python experiments/stage_a_train.py \
        --root /mnt/nas18/model_build/datasets/fineweb-edu \
        --files 64 --max_docs 2000000 --steps 2000 \
        --output_dir ~/pixel-runs/stage-a-pretrain
"""
import argparse
import time
from pathlib import Path

import torch
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.data import deduplicate, pack_documents, train_val_split
from pixel.trainer import resolve_precision, training_args


def iter_texts(paths, max_docs):
    """Yield non-empty `text` values from FineWeb-Edu parquet files."""
    import pyarrow.parquet as pq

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


def build_streams(root, files, max_docs, cache_dir, seed, val_fraction, block_size):
    """Load → dedup → split → pack, caching the packed streams as raw bytes."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tag = f"{root.name}-f{files}-d{max_docs}-s{seed}"
    train_path = cache / f"{tag}-train.bin"
    val_path = cache / f"{tag}-val.bin"
    if train_path.exists() and val_path.exists():
        print(f"using cached streams {train_path} / {val_path}")
    else:
        # Full-corpus roots keep parquet under data/; sample roots (10BT,
        # 100BT, 350BT) hold parquet files directly.
        data_root = Path(root)
        if (data_root / "data").is_dir():
            data_root = data_root / "data"
        paths = sorted(p for p in data_root.rglob("*.parquet"))[:files]
        if not paths:
            raise SystemExit(f"no parquet files under {data_root}")
        t0 = time.perf_counter()
        docs = list(iter_texts(paths, max_docs))
        print(f"loaded {len(docs)} documents in {time.perf_counter() - t0:.1f}s")
        unique = deduplicate(docs)
        print(f"deduplicated: {len(docs)} -> {len(unique)}")
        train_docs, val_docs = train_val_split(unique, seed=seed, val_fraction=val_fraction)
        train_path.write_bytes(pack_documents(train_docs))
        val_path.write_bytes(pack_documents(val_docs))
        print(f"packed: train {train_path.stat().st_size / 1e6:.1f} MB, "
              f"val {val_path.stat().st_size / 1e6:.1f} MB")
    return (TextDataset(train_path.read_bytes(), block_size=block_size),
            TextDataset(val_path.read_bytes(), block_size=block_size))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="FineWeb-Edu root (NAS)")
    parser.add_argument("--files", type=int, default=8, help="parquet files to read")
    parser.add_argument("--max_docs", type=int, default=200000)
    parser.add_argument("--cache_dir", default="~/pixel-data")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_fraction", type=float, default=0.001)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    # 8B GOAL target (plan §9.1): measured on the cleared Spark at
    # 39.4 GiB peak with 8-bit AdamW + gradient checkpointing (118 GiB
    # available). The earlier 3.44B downscale (3072/28/24/6/10752) was only
    # needed while services consumed ~87 GB; it remains a tested fallback.
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv_heads", type=int, default=8)
    parser.add_argument("--intermediate_size", type=int, default=14336)
    parser.add_argument("--optimizer", default="adamw_bnb_8bit",
                        choices=["adamw_bnb_8bit", "adafactor"])
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mem_floor_gib", type=float, default=4.0,
                        help="abort if system available memory drops below this")
    args = parser.parse_args()

    from pixel.trainer import install_memory_watchdog
    install_memory_watchdog(floor_gib=args.mem_floor_gib)

    set_seed(args.seed)
    register_auto_classes()
    train_dataset, eval_dataset = build_streams(
        Path(args.root).expanduser(), args.files, args.max_docs,
        Path(args.cache_dir).expanduser(), args.seed, args.val_fraction,
        args.block_size)
    print(f"train windows: {len(train_dataset)}, val windows: {len(eval_dataset)}")

    config = PixelConfig(hidden_size=args.hidden_size, num_hidden_layers=args.layers,
                         num_attention_heads=args.heads,
                         num_key_value_heads=args.kv_heads,
                         intermediate_size=args.intermediate_size,
                         max_position_embeddings=args.block_size)
    print(f"model params: {PixelConfig.param_count(config):,}")

    use_cuda = not args.cpu and torch.cuda.is_available()
    if use_cuda:
        # Build directly on CUDA in bf16: a CPU fp32 build would spike unified
        # memory by ~28 GB before the transfer (the Spark cannot afford it).
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            model = PixelForCausalLM(config)
        torch.set_default_dtype(torch.float32)
    else:
        model = PixelForCausalLM(config)
    precision = resolve_precision(use_cuda)
    kwargs = dict(
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=10,
        seed=args.seed,
        use_cpu=args.cpu,
        dataloader_pin_memory=use_cuda,
        gradient_checkpointing=True,
        report_to="none",
        **precision,
    )
    if args.optimizer == "adamw_bnb_8bit" and use_cuda:
        kwargs["optim"] = "adamw_bnb_8bit"
    args_train = training_args(str(Path(args.output_dir).expanduser()), **kwargs)
    trainer = PixelTrainer(model=model, args=args_train,
                           train_dataset=train_dataset, eval_dataset=eval_dataset)
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=args.resume)
    elapsed = time.perf_counter() - t0
    trainer.save_model(str(Path(args.output_dir).expanduser()))
    bytes_seen = args.steps * args.batch_size * args.grad_accum * args.block_size * 3
    print(f"Saved to {args.output_dir} in {elapsed / 60:.1f} min "
          f"({bytes_seen / elapsed / 1e6:.2f} Mbytes/s, {trainer.state.global_step} steps)")


if __name__ == "__main__":
    main()