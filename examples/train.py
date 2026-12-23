import argparse
from pathlib import Path

import torch
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.data import pack_documents, train_val_split
from pixel.trainer import resolve_precision, training_args


def main():
    parser = argparse.ArgumentParser(description="Train a tokenizer-free RGB Pixel causal LM")
    parser.add_argument("--text", required=True, type=Path, help="UTF-8 text file (one document per line)")
    parser.add_argument("--output_dir", default="./pixel-checkpoint")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None, help="Window stride in pixels (default: block_size - 1)")
    parser.add_argument("--hidden_size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--kv_heads", type=int, default=None, help="GQA key/value heads (default: full MHA)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max_steps", type=int, default=-1, help="Override epochs with a step budget")
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--val_fraction", type=float, default=0.0,
                        help="Hold out this fraction of documents for eval (0 disables)")
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--resume", default=None, help="Checkpoint directory to resume from")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--report_to", default="none", help="wandb, tensorboard, or none")
    args = parser.parse_args()

    set_seed(args.seed)
    register_auto_classes()
    config = PixelConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        intermediate_size=4 * args.hidden_size,
        max_position_embeddings=args.block_size,
    )
    train_dataset = None
    eval_dataset = None
    if args.val_fraction > 0:
        docs = [line for line in args.text.read_text(encoding="utf-8").splitlines() if line]
        train_docs, val_docs = train_val_split(docs, seed=args.seed, val_fraction=args.val_fraction)
        train_dataset = TextDataset(pack_documents(train_docs), args.block_size, stride=args.stride)
        eval_dataset = TextDataset(pack_documents(val_docs), args.block_size, stride=args.stride)
    if train_dataset is None:
        train_dataset = TextDataset(args.text, args.block_size, stride=args.stride)

    model = PixelForCausalLM(config)
    use_cuda = not args.cpu and torch.cuda.is_available()
    precision = resolve_precision(use_cuda)
    args_train = training_args(
        args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        seed=args.seed,
        use_cpu=args.cpu,
        dataloader_pin_memory=use_cuda,
        report_to=args.report_to,
        gradient_checkpointing=args.gradient_checkpointing,
        **precision,
    )
    trainer = PixelTrainer(model=model, args=args_train,
                           train_dataset=train_dataset, eval_dataset=eval_dataset)
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output_dir)
    print(f"Saved checkpoint to {args.output_dir} (optimizer steps: {trainer.state.global_step})")


if __name__ == "__main__":
    main()