# Pixel

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and models the resulting `[batch, sequence, 3]` tensor with a causal neural network. It does not use a learned BPE/WordPiece vocabulary. Recovering the exact bytes after padding requires the original byte length. Packing alone does not compress the text.

## What's in this revision

- Each Transformer block uses causal PyTorch scaled-dot-product attention (SDPA).
- At position $t$, the model predicts pixel $t+1$. Green conditions on the target red, and blue on the target red and green. Training, likelihood evaluation and sequential generation use this ordering.
- Generation exposes greedy or sampled decoding, temperature, and top-k controls and restores the model's prior train/eval mode.
- The final partial RGB triplet can supply one or two real target bytes. The dataset uses `-100` labels for padded bytes. With the default stride of `block_size - 1`, adjacent windows share a context pixel and every byte after the first three is scored once.
- Tests cover UTF-8 round trips, causal prefix invariance, generation, checkpoint round trips, and data collation.

## Install

```bash
pip install -e .
pip install -e ".[train,dev]"
```

## Train

```bash
python examples/train.py --text data.txt --output_dir ./pixel-checkpoint \
  --block_size 256 --batch_size 8 --hidden_size 384 --layers 6 --heads 6
```

The CLI uses `PixelTrainer`, passes `--seed` to model initialization and data sampling, and supports `--gradient_checkpointing`. CI exercises an optimizer update and checkpoint reload. The benchmark uses an explicit AdamW loop to preserve the original experiment protocol.

For a smaller GPU, reduce `--block_size`, `--hidden_size`, `--layers`, or `--batch_size`. On NVIDIA GPUs the trainer uses BF16 with native support and FP16 otherwise. CPU training uses FP32.

## Generate

```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello" \
  --max_new_pixels 64 --temperature 0.8 --top_k 40
```

Use `--greedy` for deterministic argmax decoding. Text continuation preserves prompt bytes, including the known channels in an incomplete last triplet. For a one- or two-byte prompt, a zero RGB context supplies the first prediction. The optional `--trim_padding` strips trailing NULs from the generated continuation only.

For exact codec round trips, keep the encoded byte length, including genuine trailing NUL characters.

```python
from pixel import encode_text, decode_pixels
pixels, length = encode_text("A\0", return_length=True)
assert decode_pixels(pixels, byte_length=length) == "A\0"
```

## Hugging Face compatibility

`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. The model takes `pixel_values` with shape `[batch, sequence, 3]` and requires no tokenizer or `input_ids`. Labels accept integer byte values and the ignore index `-100`. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process. When loading the original MultiheadAttention checkpoints, `PixelForCausalLM.from_pretrained()` maps QKV/output weights and biases and both LayerNorms to the SDPA block. The new red/green conditioning tables start at zero to preserve the original channel probabilities. A missing legacy weight causes an error. Saving the converted model writes the current format.

## Conditional RGB benchmark

We trained a 150,528-parameter Pixel model on 448 synthetic English sentences and evaluated it on 64 unseen combinations of the same words. Seeds 7, 17 and 27 each ran for 300 AdamW updates with batch size 32 and learning rate 0.002. The CPU used float32 and two threads. Each sentence contributed the same 45 target bytes.

![Held-out bits per byte and greedy six-byte suffix accuracy for the corrected RGB model over 300 updates](experiments/conditional_rgb_benchmark.png)

| Held-out metric, averaged across seeds | Before training | After 300 updates | Earlier PR revision at 300 updates |
| --- | ---: | ---: | ---: |
| Loss returned by `forward` (bits/byte) | 8.038 | 0.412 | 0.657 |
| Loss from the generator’s conditional probabilities (bits/byte) | 8.038 | 0.412 | 0.701 |
| Greedy six-byte suffix exact match | 0.0% | 41.1% | 12.5% |

The scorer independently sums the red, green-given-red and blue-given-red-and-green log probabilities in float64. The largest discrepancy from `forward` over all validation batches, checkpoints and seeds was **7.2e-07 bits/byte** (tolerance $10^{-5}$). Greedy generation starts from the same 42-byte prompt. At step 300, the three seeds completed **3/64, 36/64 and 40/64** suffixes exactly. The lines show means and the shaded bands span the observed seeds.

[Measured revision](https://github.com/Summer110622/Pixel/tree/153e8b9d398474c85d2f1f1b3a7dd33166d0077a) · [CPU run](https://github.com/Summer110622/Pixel/actions/runs/48540745136) · [Per-seed measurements](experiments/conditional_rgb_benchmark.json) · [Earlier measurements](https://github.com/Summer110622/Pixel/blob/7b68fc4fe3e860d58f495223d8b2610cf177c254/experiments/conditional_rgb_benchmark.json)

### Matched-parameter RGB, byte and BPE comparison

All three models trained on the same sentences and the same minibatches per seed. The scripts measure trainable parameters and choose the baseline feed-forward widths to match RGB. The largest model was 0.086% larger than the smallest. Each method scores bytes 4–48 and generates a six-byte ending from the same 42-byte prefix. For BPE, loss scores the canonical tokenization and greedy output is decoded to bytes for comparison.

![Three-seed held-out loss and greedy six-byte suffix accuracy for RGB, byte and BPE models](experiments/conditional_rgb_comparison.png)

| Prediction unit | Trainable parameters | Final bits/byte ↓ | Exact six-byte suffix ↑ |
| --- | ---: | ---: | ---: |
| RGB | 150,528 | 0.412 | 41.1% |
| Byte | 150,644 | 0.220 | 100.0% |
| BPE | 150,515 | 0.211 | 100.0% |

[Paired measurements](experiments/conditional_rgb_comparison.json) · [Comparison code](experiments/compare_training.py). Results describe this single English template. The runs match update counts and parameter budgets. They do not measure relative speed, equal wall-clock compute, GPU performance or general language ability.

Run these commands from the repository root to reproduce both experiments.

```bash
python -m pip install -e '.[bench]'
mkdir -p results
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > results/conditional_rgb_benchmark.json
python -m experiments.plot_conditional_benchmark results/conditional_rgb_benchmark.json results/conditional_rgb_benchmark.png
python -m experiments.compare_training --steps 300 --seeds 7 17 27 --output-dir results
```

## Full-parity project: training results (DGX Spark)

This repository was used to train a decoder-only Pixel LM from scratch on an
NVIDIA DGX Spark (GB10, 128 GB unified memory, aarch64). Full measurements,
incident history and decisions are recorded in
[`full_parity_project_plan.md`](full_parity_project_plan.md); the numbers
below are the summary.

**Model.** 8B GOAL config: hidden 4096, 32 layers, 32 heads, 8 KV heads
(GQA), intermediate 14336 = **6,984,848,128 parameters**, with RoPE, RMSNorm,
SwiGLU and grouped-query causal SDPA. Pre-modernization checkpoints remain
loadable through the preserved `PixelLegacyForCausalLM` (strict key-based
dispatch; legacy migration is covered by `tests/test_legacy_checkpoint.py`).

**Memory proof.** With bf16 weights, 8-bit AdamW (bitsandbytes) and gradient
checkpointing, the 8B model peaks at **39.4 GiB** (batch 1, block 512) — the
larger 3.44B fallback config is pinned in the tests but was not needed after
the machine was cleared.

**Stage A — FineWeb-Edu pretraining.** On a recorded 10BT-sample subset
(8 parquet files, 200k documents, packed byte streams), a 100-step debug run
passed the sanity gate: loss fell from 8.06 (random init) to **3.57 by step
30** and **3.04 by step 100** (eval 3.014), at ~9.8 s/step. The full
**2,000-step pretrain** took 5 h 51 m on the Spark: eval loss fell
**2.571 → 1.806** (2.60 bits/byte) with no overfitting at 0.05 epochs.

**Stage C — UltraChat SFT.** 500 steps (1 h 32 m) on 7,840 UltraChat
conversations with **assistant-only loss masking**: eval loss **1.651**.
The final checkpoint (NAS:
`model_build/checkpoints/pixel-8b-stage-c-sft/`) loads via
`AutoModelForCausalLM.from_pretrained` at 6,984,848,128 parameters with a
held-out **2.63 bits/byte** on the FineWeb-Edu val stream. Greedy
continuations are grammatical English-shaped text and chat-mode outputs
follow the assistant turn structure, but repetition loops and the absence
of factual knowledge (≈12–16M training tokens) are expected at this scale —
see plan §9.2 for the three recorded prompts and outputs.

**Matched-budget parity (toy scale, Phase 7).** On Spark, 300-step runs with
matched parameter budgets (~165k): RGB **0.301 bits/byte** mean held-out vs
byte 0.215 and BPE 0.208; greedy exact six-byte suffix 20/64/64 vs 64/64 vs
64/64; per-run wall clock 8.7–9.3 s (RGB) vs 11.0–11.2 s (byte) vs 8.4–8.9 s
(BPE). The RGB factorization trains slightly slower per step than byte/BPE at
this scale; the gap is documented honestly in plan §10.1 rather than tuned
away.

**Caveats.** These runs demonstrate that the pixel architecture trains a
functional LM end-to-end through the Hugging Face stack
(`AutoModelForCausalLM`, `save_pretrained`/`from_pretrained`, `generate`,
chat template). They are not evidence of parity with tokenized LLMs at scale:
the pretraining is short (thousands of steps, not full epochs) and the toy
parity experiment shows a real held-out-loss gap versus byte/BPE baselines.
Multimodal support (ViT encoder + projector, `image_split` insertion,
causality-proven) is structurally tested but the shipped checkpoints are
text-only; the COYO alignment stage was intentionally skipped.

## Stage 2 — scale-parity verdict: does Pixel win at 8B?

The headline question: at ~7.0B parameters, does the tokenizer-free RGB-pixel
factorization match or beat byte-level and 32k-BPE baselines on real web text,
under **two** fair comparisons — equal training *steps* and equal *wall
clock*? All three arms share one backbone family, one recorded FineWeb-Edu
training slice, identical held-out byte streams, and bits/byte normalization
(BPE loss scored by original bytes). Full measurements, commands, seeds and
timestamps: [`full_parity_project_plan.md`](full_parity_project_plan.md) §10.2.

**Verdict: Pixel loses the dual-matched comparison at 8B.** On held-out loss
it is last in both fair comparisons. This negative result is the intended
outcome of the experiment — delivered as a straight measurement, not tuned.

| comparison | FineWeb bpb (byte / BPE / pixel) | winner |
| --- | --- | --- |
| equal steps (2,000, 2 seeds) | **2.04** / 2.31 / 2.60 | byte |
| equal wall clock (~4 h, 2 seeds) | 2.59 / **2.50** / 2.79 | bpe ≈ byte (tie) |

At equal steps byte also leads the greedy six-byte suffix metric (5.2% vs
pixel 3.8% vs BPE 0.1%). At equal wall clock the suffix metric inverts —
pixel 2.5% > byte 1.3% > BPE 0.0%, consistent across both seeds — but pixel
still trails on loss, and the suffix gap is small in absolute terms (31 vs 16
vs 0 of 1,258 windows). Every arm degenerates into repetition loops at this
budget (≈0.05 epochs); none produces coherent text.

**Throughput.** Pixel is ~2.7× faster per step than byte (9.8 vs 26.4 s/step —
3 bytes packed per pixel vs 3,072 tokens), but slower than BPE (7.2 s/step).
The speed advantage is real only relative to byte and does not convert into a
loss win at matched wall clock.

**Scaling probe (pixel arm, equal 2,000 steps).** Loss is essentially flat
from 1B to 8B — 2.62 / 2.56 / 2.60 FineWeb bpb for 1B / 3.44B / 8B — so at
this step budget the 8B model cannot leverage its extra capacity. Every
Stage-2 result is a verdict at *this scale and budget*, not a claim that the
pixel architecture is fundamentally worse.

**Limitations.** Two seeds; one ~952 MB corpus slice (≈0.05 epochs); one
hardware platform (DGX Spark, GB10); the probe's 8B point is eval-recovered.
Sub-0.1 bpb differences (e.g. BPE-vs-byte at wall clock) are explicitly ties.

Checkpoints and per-run artifacts: NAS
`model_build/checkpoints/scale-parity/` (14 runs). Harness:
[`experiments/scale_parity.py`](experiments/scale_parity.py) (three arms,
parameter solver, shared metric suite, `--sample` generation); tests in
[`tests/test_scale_parity.py`](tests/test_scale_parity.py).

## Evaluation and interpretation

The repository includes controlled synthetic held-out experiments in `experiments/`. These are correctness and methodology demonstrations, not evidence of broad language understanding or superiority to byte/BPE baselines. For claims about efficiency, compare models at matched parameter counts **and** matched wall-clock update time, report multiple paired seeds, and include actual validation BPB and hardware/software metadata.

An RGB pixel has $256^3=2^{24}$ possible states. A sequence of $N$ pixels has $2^{24N}$ possible states, i.e. a finite representational capacity of $24N$ bits. This is a cardinality result, not proof of semantic compression, improved learning, or performance scaling.

## Research caveat

RGB byte packing groups three UTF-8 bytes. Retain the original byte length to distinguish padding from a genuine trailing zero byte. It removes subword tokenization but does not reduce the underlying byte information. Conditional channel prediction is a different probabilistic factorization of the same byte stream; any quality or speed improvement must be measured empirically.

## License

MIT. See [LICENSE](LICENSE).
