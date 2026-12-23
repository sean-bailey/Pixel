"""Stage C: UltraChat supervised fine-tuning with prompt masking.

Renders each conversation in the model's chat format, scores ONLY assistant
content bytes (prompt bytes carry label -100 but remain available as
conditioning), and fine-tunes a Stage A checkpoint with 8-bit AdamW.

    ~/pixel-venv/bin/python experiments/stage_c_sft.py \
        --data "/mnt/nas18/model_build/datasets/ultrachat_200k/data/*.parquet" \
        --checkpoint ~/pixel-runs/stage-a-pretrain \
        --output_dir ~/pixel-runs/stage-c-sft \
        --steps 500 --block_size 1024 --batch_size 1 --grad_accum 8
"""
import argparse
import glob
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import set_seed

from pixel import PixelForCausalLM, PixelTrainer, register_auto_classes
from pixel.trainer import install_memory_watchdog, training_args


def render_conversation(messages):
    """Render {role, content} messages into (text, byte-mask).

    Format matches the model's chat template: ``role: content`` per turn plus
    a trailing ``assistant: `` so generation continuations align. The mask
    marks exactly the assistant content bytes (per UTF-8 byte).
    """
    text = bytearray()
    mask = bytearray()

    def add(chunk, scored):
        raw = chunk.encode("utf-8")
        text.extend(raw)
        mask.extend(bytes([1 if scored else 0]) * len(raw))

    for message in messages:
        role = message["role"]
        add(f"{role}: ", False)
        add(message["content"], role == "assistant")
        add("\n", False)
    add("assistant: ", False)
    return text.decode("utf-8"), bytes(mask)


def build_sft_sample(messages, block_size):
    """One fixed [block_size, 3] pixel/label pair; assistant bytes scored."""
    _, mask = render_conversation(messages)
    if not any(mask):
        raise ValueError("conversation has no assistant content to score")
    raw = render_conversation(messages)[0].encode("utf-8")
    mask = bytearray(mask)
    # Keep the TAIL of over-long conversations so assistant content survives.
    limit = block_size * 3
    if len(raw) > limit:
        raw = raw[-limit:]
        mask = mask[-limit:]
    if not any(mask):
        raise ValueError("truncation removed all assistant content")
    length = len(raw)
    pixels = torch.zeros(limit, dtype=torch.float32)
    labels = torch.full((limit,), -100, dtype=torch.long)
    values = torch.tensor(list(raw), dtype=torch.float32)
    pixels[:length] = values
    keep = torch.tensor(mask, dtype=torch.bool)
    labels[:length] = torch.where(keep, values.long(), torch.tensor(-100))
    return {"pixel_values": pixels.view(block_size, 3),
            "labels": labels.view(block_size, 3)}


class SFTDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def load_conversations(pattern, max_conversations, seed):
    """Read `messages` lists from UltraChat parquet shards."""
    import pyarrow.parquet as pq

    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no parquet files match {pattern}")
    conversations = []
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256, columns=["messages"]):
            for row in batch.column("messages").to_pylist():
                if row and all(m.get("content") for m in row):
                    conversations.append(row)
                    if len(conversations) >= max_conversations:
                        random.Random(seed).shuffle(conversations)
                        return conversations
    random.Random(seed).shuffle(conversations)
    return conversations


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="glob for UltraChat parquet shards")
    parser.add_argument("--checkpoint", required=True, help="Stage A checkpoint directory")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_conversations", type=int, default=8000)
    parser.add_argument("--val_fraction", type=float, default=0.02)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=250)
    parser.add_argument("--mem_floor_gib", type=float, default=10.0)
    args = parser.parse_args()

    install_memory_watchdog(floor_gib=args.mem_floor_gib)
    set_seed(args.seed)
    register_auto_classes()

    conversations = load_conversations(args.data, args.max_conversations, args.seed)
    print(f"loaded {len(conversations)} conversations")
    samples, skipped = [], 0
    for messages in conversations:
        try:
            samples.append(build_sft_sample(messages, args.block_size))
        except ValueError:
            skipped += 1
    print(f"built {len(samples)} samples ({skipped} skipped: no scoreable assistant bytes)")
    n_val = max(1, int(len(samples) * args.val_fraction))
    val, train = samples[:n_val], samples[n_val:]
    print(f"split: {len(train)} train / {len(val)} val")

    model = PixelForCausalLM.from_pretrained(args.checkpoint)
    model = model.to("cuda", torch.bfloat16)
    model.gradient_checkpointing = True

    args_train = training_args(
        str(Path(args.output_dir).expanduser()),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_steps=10,
        seed=args.seed,
        bf16=True,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        report_to="none",
        optim="adamw_bnb_8bit",
    )
    trainer = PixelTrainer(model=model, args=args_train,
                           train_dataset=SFTDataset(train), eval_dataset=SFTDataset(val))
    trainer.train()
    trainer.save_model(str(Path(args.output_dir).expanduser()))
    print(f"Saved SFT checkpoint to {args.output_dir} "
          f"(optimizer steps: {trainer.state.global_step})")


if __name__ == "__main__":
    main()