"""Final verification: AutoModelForCausalLM load + held-out loss + generations.

Runs the GOAL's "Done When" checks against a trained checkpoint on the Spark:

    PYTHONPATH=. ~/pixel-venv/bin/python experiments/final_check.py \
        --model ~/pixel-runs/stage-c-sft \
        --val /home/seanbailey/pixel-data/10BT-f8-d200000-s42-val.bin

Loads via AutoConfig/AutoModelForCausalLM (trust the registered auto classes),
reports the parameter count, evaluates held-out loss on the packed val stream,
and generates continuations for three fixed prompts (raw + chat mode).
"""
import argparse
import json
import math
from pathlib import Path

import torch

from pixel import PixelForCausalLM, register_auto_classes

PROMPTS = [
    "The capital of France is",
    "Water boils at sea level when its temperature reaches",
    "In a small village, the children played",
]


def heldout_loss(model, val_path, block_size, max_windows, device):
    """Mean per-byte NLL over packed val windows (same metric as training)."""
    raw = Path(val_path).read_bytes()
    stride = block_size - 1
    n = min(max_windows, max(0, (len(raw) // 3 - block_size) // stride + 1))
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(n):
            start = i * stride * 3
            chunk = raw[start:start + block_size * 3]
            if len(chunk) < block_size * 3:
                break
            pixels = torch.tensor(list(chunk), dtype=torch.float32)
            pixels = pixels.view(1, block_size, 3).to(device)
            out = model(pixel_values=pixels, labels=pixels.long())
            total += out.loss.item()
            count += 1
    return total / max(1, count), count


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--val", default=None, help="packed val stream (.bin)")
    parser.add_argument("--max_val_windows", type=int, default=32)
    parser.add_argument("--max_new_pixels", type=int, default=96)
    parser.add_argument("--chat", action="store_true",
                        help="wrap prompts in the model chat template")
    parser.add_argument("--json", default=None, help="write results JSON here")
    args = parser.parse_args()

    register_auto_classes()
    from transformers import AutoConfig, AutoModelForCausalLM

    model_dir = str(Path(args.model).expanduser())
    config = AutoConfig.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {type(model).__name__} from {model_dir}")
    print(f"config: hidden {config.hidden_size}, layers {config.num_hidden_layers}, "
          f"heads {config.num_attention_heads}, kv_heads {config.num_key_value_heads}")
    print(f"parameters: {n_params:,}")

    results = {"model": model_dir, "parameters": n_params}

    if args.val:
        loss, count = heldout_loss(model, args.val, 1024, args.max_val_windows, "cuda")
        results["heldout_loss_per_byte"] = loss
        results["heldout_bits_per_byte"] = loss / math.log(2)
        results["heldout_windows"] = count
        print(f"held-out loss: {loss:.4f} nats/byte over {count} windows "
              f"({loss / math.log(2):.3f} bits/byte)")

    generations = []
    for prompt in PROMPTS:
        if args.chat:
            text = model.format_chat([{"role": "user", "content": prompt}])
        else:
            text = prompt
        decoded = model.generate_text(text, max_new_pixels=args.max_new_pixels,
                                      do_sample=False, trim_padding=True)
        generations.append({"prompt": prompt, "output": decoded})
        print(f"\nprompt: {prompt!r}\noutput: {decoded!r}")
    results["generations"] = generations

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()