"""Phase 0 baseline report (plan section 3, step 3).

Prints the default config's field set, parameter count, and a forward/backward
smoke time. Run from the repo root: python3 experiments/baseline.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pixel import PixelConfig, PixelForCausalLM


def main():
    cfg = PixelConfig()
    print("config fields:")
    for key, value in sorted(cfg.to_dict().items()):
        print(f"  {key} = {value!r}")

    model = PixelForCausalLM(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nparameter count (default toy config): {total:,}")

    torch.manual_seed(0)
    x = torch.randint(0, 256, (2, 128, 3)).float()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    # Warmup.
    for _ in range(3):
        opt.zero_grad()
        model(pixel_values=x, labels=x).loss.backward()
        opt.step()
    start = time.perf_counter()
    steps = 10
    for _ in range(steps):
        opt.zero_grad()
        model(pixel_values=x, labels=x).loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start
    print(f"forward/backward smoke: {elapsed / steps * 1000:.1f} ms/step "
          f"(batch=2, seq=128 pixels, cpu)")
    print(f"device: {next(model.parameters()).device}")


if __name__ == "__main__":
    main()