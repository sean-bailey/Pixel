"""Phase 6 memory proof: 8B forward/backward on the DGX Spark.

Builds the GOAL target config (hidden=4096, layers=32, heads=32, kv_heads=8,
intermediate=14336) in bf16 on CUDA, runs forward/backward with gradient
checkpointing and 8-bit AdamW, and reports peak memory and step time.

    PIXEL_SCALE_TEST=1 ~/pixel-venv/bin/python experiments/scale_check.py \
        --steps 5 --batch_size 1 --block_size 1024
"""
import argparse
import time

import torch

from pixel import PixelConfig, PixelForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing",
                        action="store_false")
    parser.add_argument("--optimizer", default="adamw_bnb_8bit",
                        choices=["adamw_bnb_8bit", "adafactor", "adamw"])
    parser.add_argument("--mem_floor_gib", type=float, default=4.0,
                        help="abort if system available memory drops below this")
    parser.add_argument("--cuda_frac", type=float, default=0.22,
                        help="cap CUDA allocator at this fraction of total memory "
                             "(0 disables; 0.22 of 128 GB ~ 28 GiB)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (run on the DGX Spark)")

    # Defence in depth: a previous 8B run exhausted unified memory and hung
    # the machine (cgroup MemoryMax does not reliably account for CUDA driver
    # allocations). Cap the allocator AND watch system memory; abort the
    # process — never the machine.
    from pixel.trainer import install_memory_watchdog
    install_memory_watchdog(floor_gib=args.mem_floor_gib)
    if args.cuda_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.cuda_frac)
    config = PixelConfig(hidden_size=4096, num_hidden_layers=32,
                         num_attention_heads=32, num_key_value_heads=8,
                         intermediate_size=14336,
                         max_position_embeddings=args.block_size)
    params = PixelConfig.param_count(config)
    print(f"config param count: {params:,}")

    # Build directly on CUDA in bf16: a CPU fp32 build would spike unified
    # memory by ~28 GB before the transfer, which the Spark cannot afford.
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = PixelForCausalLM(config)
    torch.set_default_dtype(torch.float32)
    model.gradient_checkpointing = args.gradient_checkpointing
    model.train()
    weight_gib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    print(f"bf16 weights: {weight_gib:.1f} GiB")

    if args.optimizer == "adamw_bnb_8bit":
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=3e-4,
                                            betas=(0.9, 0.95), weight_decay=0.01)
            print("optimizer: bitsandbytes AdamW8bit")
        except Exception as exc:  # pragma: no cover
            print(f"bitsandbytes unavailable ({exc}); falling back to fused AdamW")
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4,
                                          betas=(0.9, 0.95), weight_decay=0.01,
                                          fused=True)
    elif args.optimizer == "adafactor":
        optimizer = torch.optim.Adafactor(model.parameters(), lr=3e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4,
                                      betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    optimizer_cls = optimizer

    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(0, 256, (args.batch_size, args.block_size, 3), device="cuda")
    losses, times = [], []
    for step in range(args.steps):
        start = time.perf_counter()
        out = model(pixel_values=x, labels=x)
        out.loss.backward()
        optimizer_cls.step()
        optimizer_cls.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        losses.append(out.loss.item())
        times.append(elapsed)
        print(f"step {step + 1}: loss {out.loss.item():.4f} in {elapsed:.2f}s "
              f"(peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")

    peak = torch.cuda.max_memory_allocated() / 2**30
    steady = torch.cuda.memory_allocated() / 2**30
    print(f"\nSUMMARY steps={args.steps} batch={args.batch_size} "
          f"block={args.block_size} optimizer={args.optimizer} "
          f"grad_ckpt={args.gradient_checkpointing}")
    print(f"first loss {losses[0]:.4f} -> last loss {losses[-1]:.4f}")
    print(f"peak memory {peak:.1f} GiB (steady {steady:.1f} GiB)")
    print(f"mean step time {sum(times) / len(times):.2f}s "
          f"({args.batch_size * args.block_size * 3 / (sum(times) / len(times)) / 1e6:.2f} Mbytes/s)")


if __name__ == "__main__":
    main()