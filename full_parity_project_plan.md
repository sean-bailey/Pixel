# Pixel → 8B Full-Parity Project Plan

**Goal.** Turn this repository — a tokenizer-free RGB-pixel research framework — into a fully
functioning, transformers-style 8B multimodal model that *performs like* a Qwen/Gemma model:
consumes text and images, outputs text, trains on consumer-class GPUs, and loads/generates
through the `transformers` line (`save_pretrained` / `from_pretrained` / `generate` /
`AutoModelForCausalLM`).

**Mission constraint.** The RGB-pixel packing (3 bytes → 1 position) is the repo's one real
speed claim. That claim is *structural* (fewer positions → less attention FLOPs), not
semantic. It must be preserved, and it must be *measured*, not assumed.

**Non-goals.** This plan does not build the model or promise a leaderboard rank. It defines
what must change, what data must be used, and what tests and a real training run must prove.

**Hardware assumption.** Training happens on an **NVIDIA DGX Spark (GB10)** — a 20-core Arm CPU
(10× Cortex-X925 + 10× Cortex-A725) with a Blackwell GPU (6,144 CUDA cores) and **128 GB of
coherent unified LPDDR5x memory** (or 64 GB in the lower-cost variant) at 273 GB/s. The pixel
architecture is expected to train faster because it packs 3 bytes into 1 position (fewer
positions → less attention FLOPs and less activation memory). That claim is structural, not
semantic, and it is *measured* in Phase 7, not assumed.

**Training requirement.** The engineer must not just modify code — they must run the tests,
then actually train the model on the DGX Spark and report the results. The plan is not
complete until a real training run has been executed and recorded.

---

## 1. What "full parity" means (acceptance definition)

An 8B Pixel-format model reaches **full parity** when ALL of the following are true:

1. **Same functional surface as Qwen/Gemma.** Consumes text (RGB pixels) and images
   (vision encoder + projector), outputs text (RGB pixels → decoded UTF-8). No learned
   subword vocabulary anywhere in the text path.
2. **Transformers-native.** A `PreTrainedModel` subclass, registered with `AutoConfig` /
   `AutoModelForCausalLM`, saved and loaded via `save_pretrained()` / `from_pretrained()`,
   and usable through `transformers` `pipeline`/`generate`.
3. **Trainable from scratch** on consumer-class GPUs with a real training loop (schedule,
   accumulation, mixed precision, eval, resume, logging).
4. **8B-class parameter count** (~8B trainable parameters, excluding tokenizer-free RGB
   heads, which are small).
5. **Measured, not claimed.** Throughput (bytes/sec, tokens/sec), held-out loss, and
   generation quality are reported against a matched-budget reference, not asserted.

Explicitly **not** required for parity: byte-identical output to Qwen/Gemma, a learned BPE
vocabulary, or a specific leaderboard rank.

---

## 2. What the repo gives us today (ground truth)

Keep. Do not rewrite.

- `pixel/encoding.py` — `Text2PixelColor` / `PixelColor2Text`: UTF-8 → NUL-padded RGB
  `[N,3]` uint8 tensor; lossless round trip via explicit `byte_length`. Correct and tested.
- `pixel/data.py` — `TextDataset` (windowed RGB windows, stride = block_size - 1 default,
  `pad_final`, `-100` masking) + `PixelDataCollator`. Works, but is **not** corpus-aware
  (no document packing, no BOS/EOS, no dedup, no train/val split, no streaming).
- `pixel/modeling_pixel.py` — `PixelForCausalLM`: pre-norm causal Transformer with fused
  SDPA, learned position embeddings, LayerNorm, GELU MLP, conditional R→G→B factorization
  (`condition_r` / `condition_g`), 3×256 output heads, causal prefix invariance, greedy/
  sampled generation. **Core innovation (RGB packing + conditional heads) — keep.**
- `pixel/configuration_pixel.py` — `PixelConfig`. Minimal. Missing RoPE, RMSNorm, GQA, SwiGLU.
- `pixel/trainer.py` — `PixelTrainer` (HF `Trainer` subclass) + `register_auto_classes`.
  No schedule, no accumulation, no eval, no resume.
- `pixel/legacy.py` — strict legacy checkpoint loading. Keep (extend, don't break).
- `pixel/__init__.py` — exports. Extend, don't break.
- `examples/train.py`, `examples/generate.py` — skeleton CLIs. Not production.
- Tests (`tests/`) — 8 files, all passing, focused on the toy task. Extend.

Change. Do not keep as-is.

- **Position embeddings → RoPE** (learned embeddings cap at `max_position_embeddings`,
  no long-context extrapolation; Qwen/Gemma use RoPE).
- **LayerNorm → RMSNorm** (standard; slightly cheaper; Qwen/Gemma use RMSNorm).
- **GELU MLP → SwiGLU** (standard; Qwen/Gemma use SwiGLU; better quality at matched budget).
- **Full attention → GQA** (`num_key_value_heads < num_attention_heads`; Qwen/Gemma use GQA;
  critical for 8B KV-cache and memory).
- **Learned-position + LayerNorm + GELU → modern stack**, keeping RGB packing + conditional
  R→G→B factorization + causal SDPA.

Do not keep as the final answer.

- The toy 2-layer/64-hidden benchmark config is a *test*, not a *target*. An 8B model needs
  a config that yields ~8B trainable parameters (see Phase 6).
- `experiments/train_transformer.py` (303k-param smoke test) is a *regression check*,
  not a deliverable.

---

## 2.5 Data sources

The data sources are defined below. The primary corpora are **already downloaded to the NAS**
(verified 2026-12-22 — see §2.5.8): FineWeb-Edu 4.1 TB and UltraChat 200k. The engineer must
verify them and record the exact subset and the train/val split **before** writing any code.
The plan does not prescribe a size.

### 2.5.1 Pre-training corpus (text) — primary

**FineWeb** (`HuggingFaceFW/fineweb`) — ~18.5T tokens of cleaned, deduplicated English web
data from CommonCrawl (ODC-By 1.0). This is the recommended default. It is the largest
open, high-quality pre-training corpus and the closest public analogue to the data behind
Qwen/Gemma. The engineer should stream or subsample — do not download the full 45 TB.

**FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`) — ~1.3T tokens of high-quality educational
subset (ODC-By 1.0). Good for a smaller budget or a focused run.

**RedPajama-Data-1T** (`togethercomputer/RedPajama-Data-1T`) — ~1.2T tokens, Apache-2.0-ish,
covering CommonCrawl (878B), C4 (175B), GitHub (59B), Books (26B), ArXiv (28B), Wikipedia
(24B), StackExchange (20B). The closest open replication of the LLaMA recipe.

> **Status (2026-12-22): DROPPED.** The NAS copy is scripts + URL lists only (no corpus data
> — the HF repo ships that way by design; the real corpus is a separate multi-TB Common
> Crawl fetch). FineWeb-Edu (4.1 TB, on the NAS) already exceeds the plan's needs. Do NOT
> point training code at `model_build/datasets/RedPajama-Data-1T/`.

### 2.5.2 Post-training / instruction data (text)

**Tulu 3 SFT mixture** (`allenai/tulu-3-sft-mixture`) — ~939k curated English instruction
examples (Apache-2.0). Was the recommended default; **not downloaded** — UltraChat (below)
is the approved substitute and is on the NAS.

**UltraChat** (`HuggingFaceH4/ultrachat_200k`) — 200k multi-turn dialogue examples (English).
**On the NAS, complete (1.5 GB, 8 parquet shards — verified 2026-12-22).** This is the
Stage C instruction dataset.

### 2.5.3 Image-text pairs (multimodal)

**COYO-700M** (`kakaobrain/coyo-700m`) — ~747M image-text pairs (CC-BY / ODC-By). The
recommended default for the vision encoder + projector.

> **Status (2026-12-22): NOT on the NAS.** This is the only remaining download (~50M-pair
> subsample, ~25–50 GB; command in §2.5.7). Required only for Stage B (image-text
> alignment); the text POC (Stages A + C) proceeds without it.

**LAION-400M** (`laion/laion-400m`) — 400M CLIP-filtered image-text pairs (CC-BY-4.0). A
good alternative if the engineer wants CLIP-quality filtering.

### 2.5.4 Code (optional, for parity with Qwen/Gemma)

**GitHub subset of RedPajama-Data-1T** — ~59B tokens of open-source code. Use if the
engineer wants the model to handle code as well as prose. The Pile's GitHub slice is
similar in spirit. (Same drop as above: the NAS RedPajama copy has no data. Optional for
the POC; source separately if code capability is wanted.)

### 2.5.5 What to NOT use

- Do not use a learned BPE vocabulary as a *fallback* tokenizer for the text path — the
  whole point of Pixel is tokenizer-free RGB packing. The vision encoder is the one
  standard component; the text path stays tokenizer-free.
- Do not use the toy synthetic corpus (8 colors × 8 animals × 8 items) as the training
  corpus — that is a regression test, not a deliverable.

### 2.5.6 How to load

Use the `datasets` library (`load_dataset`) or a streaming approach. Do **not** download the
full FineWeb (45 TB). The engineer picks a subsample sized to the DGX Spark's memory and
storage budget — e.g. a few GB of FineWeb for a focused run, or a larger subset for a
near-full pre-training run. Record the exact dataset, subsample, and split in this doc.

**Junior engineer note.** The data is already on the NAS (FineWeb-Edu 4.1 TB + UltraChat
1.5 GB — verified 2026-12-22, see §2.5.8). Verify it is readable and record the split
BEFORE writing any code. The plan is not complete until a real training run has been
executed and recorded. Do not start Phase 1 until the data is verified and the split is
recorded.

### 2.5.7 NAS storage budget (10 TB) and download commands

The NAS has ~10 TB of spare capacity. The tiered cut below fits within that budget with
headroom. Text corpora are cheap; image corpora are expensive — subsample images.

**Tier 1 — must-have (pre-training + instruction):**

| Dataset | Est. size | Action |
|---------|-----------|--------|
| FineWeb-Edu (~1.3T tokens) | ~2–4 TB | Download fully. Highest-quality small corpus. |
| Tulu 3 SFT mixture (~939k) | ~2–4 GB | Download fully. Small, high value. |

**Tier 2 — recommended (diversity + images):**

| Dataset | Est. size | Action |
|---------|-----------|--------|
| RedPajama-Data-1T (~1.2T tokens) | ~3–5 TB | Download fully. Broader diversity. |
| COYO-700M subsample (~50M pairs) | ~25–50 GB | Subsample with `--include`. Do NOT grab all 747M. |

**Tier 3 — optional (alternatives):**

| Dataset | Est. size | Action |
|---------|-----------|--------|
| UltraChat (200k) | ~1–2 GB | Download fully. |
| LAION-400M subsample (~50M) | ~25–50 GB | Alternative to COYO; pick one, not both. |

**Total: ~5–8 TB** — fits in 10 TB with headroom.

> **Update (2026-12-22):** the actual NAS state was inspected and verified — see §2.5.8.
> RedPajama-Data-1T turned out to be scripts-only (no corpus), and no image-text pairs
> (COYO/LAION) are on the NAS yet. The tier table above is the original plan; §2.5.8 is
> the ground truth.

**Download status (verified 2026-12-22 — full detail in §2.5.8).** The NAS is
`smb://192.168.0.115/18TB` (share name `18TB`); data lives under `model_build/datasets/`.

- DONE: FineWeb-Edu (4.1 TB, 110 snapshots, verified) and UltraChat 200k (1.5 GB, verified).
- DROPPED: RedPajama-Data-1T (scripts only, no corpus) and Tulu 3 (substituted by UltraChat).
- REMAINING: the COYO-700M subsample for Stage B (~25–50 GB) — the only download left.

```bash
# Mount the share (macOS; on the DGX Spark use cifs-utils + fstab — see §12.5.0).
# It prompts for the password — never write the password into any file in the repo.
mount_smbfs '//shareuser@192.168.0.115/18TB' /mnt/nas18

# The only remaining download — run on the Spark or any machine with the NAS mounted.
# Inspect the file structure first to pick the right --include pattern:
hf datasets ls kakaobrain/coyo-700m --repo-type dataset
hf download kakaobrain/coyo-700m --repo-type dataset \
  --local-dir /mnt/nas18/model_build/datasets/coyo-700m --include "data/*"
```

Do NOT re-download FineWeb-Edu or UltraChat — they are already on the NAS.

Notes:
- Use `--local-dir` so files land on the NAS, not the local cache.
- All of these are public; no `--token` needed unless the NAS requires auth.
- Do NOT download full FineWeb (45 TB) or full COYO-700M (747M pairs).
- The sizes above are estimates from public docs, not measurements. Verify with
  `hf datasets ls` before committing.
- The training code reads the parquet files directly from the NAS mount (e.g.
  `/mnt/nas18/model_build/datasets/fineweb-edu/data/`) or uses
  `datasets.load_dataset(..., cache_dir=...)`.

### 2.5.8 Actual NAS state (verified 2026-12-22)

The NAS is `smb://192.168.0.115/18TB` (share name `18TB`, NTFS). The collected data lives
under `model_build/datasets/`. Verified by mounting the share and inspecting every folder:

| Path | Size | Status | Plan role |
|------|------|--------|-----------|
| `model_build/datasets/fineweb-edu/data/` | 4.1 TB | **Complete.** 110 CC-MAIN snapshots (2013-20 → 2025-26), 2,410 parquet files, `PAR1` magic verified on first/last snapshot, zero files < 1 MB. | Stage A primary corpus (Tier 1) |
| `model_build/datasets/fineweb-edu/sample/10BT/` | 27 GB | Complete | Pipeline debugging / fast iteration |
| `model_build/datasets/fineweb-edu/sample/100BT/` | 267 GB | Complete | Medium-scale experiments |
| `model_build/datasets/fineweb-edu/sample/350BT/` | 930 GB | Complete | Larger-scale experiments |
| `model_build/datasets/ultrachat_200k/` | 1.5 GB | **Complete.** 8 parquet shards (train_gen ×3, train_sft ×3, test ×2). | Stage C instruction SFT (Tier 3; approved substitute for Tulu 3) |
| `model_build/datasets/RedPajama-Data-1T/` | ~KB | **Scripts + URL lists only — NO corpus data.** | Do not use. Removed from the data plan. |

Consequences for the training plan:

- **Stage A (text pre-training): covered.** FineWeb-Edu 4.1 TB (~1.3T tokens) is the primary
  corpus. Use `sample/10BT` (27 GB) for pipeline debugging and the full `data/` for the real
  run. RedPajama was diversity-only and is not needed.
- **Stage C (instruction SFT): covered.** UltraChat 200k is complete and is the plan's
  approved Tier 3 substitute for Tulu 3. No further download needed.
- **Stage B (image-text alignment): NOT covered.** No COYO/LAION pairs on the NAS. Either
  download a COYO-700M subsample (~50M pairs, ~25–50 GB — cheap vs. what is already there)
  before Stage B, or run the POC text-only and record that the multimodal path is validated
  structurally (Phase 3/5 tests) but never trained on real image-text data.
- **RedPajama-Data-1T:** the HF repo ships a loader script + URL lists by design; the real
  corpus requires a separate multi-TB Common Crawl fetch. FineWeb-Edu already exceeds the
  plan's needs, so RedPajama is dropped. Do not point training code at that folder.
- **Bonus (on the 8TB share, not part of the model build):** `Wikipedia/` holds the full
  enwiki-20261101 dump (27 GB bz2 XML + 127 GB ZIM). Not needed given FineWeb-Edu; keep as
  a fallback corpus.

Storage used on the 18TB share so far: ~5.3 TB (4.1 TB full + ~1.2 TB samples + 1.5 GB
UltraChat). Plenty of headroom for the COYO subsample and for checkpoints.

**Update (2026-12-23) — datasets added for the scale-parity project (GOAL Stage 2).**
The parity project needs no *new* training corpus (all arms share the recorded
FineWeb-Edu subset by design), but two gaps were filled via
`experiments/fetch_extra_datasets.py` (run on Spark, NAS-mounted):

- `model_build/datasets/c4/en-validation/` — C4 `en` validation split
  (allenai/c4, **364,608 rows verified**, 477 MB parquet; columns
  text/timestamp/url) as parquet. Purpose: **cross-distribution
  held-out evaluation** — every Stage-1 metric is on the FineWeb-Edu val
  stream (same distribution as training); C4 val gives an independent
  check for the parity verdict.
- `model_build/datasets/tulu-3-sft-mixture/` — **1.4 GB verified**
  (data/ + README, 8 files); plan Tier 1, previously substituted by
  UltraChat; fetched for future SFT robustness.

Deliberately NOT fetched (optional, needs a decision): COYO-700M (HF repo
is 135 GB of *metadata* — captions + image URLs; the images themselves
would be a separate multi-TB URL-fetch job) and any code corpus (The Stack
v2 etc., 150 GB+) — only relevant if Stage B multimodal or code capability
is added to the plan.

---

## 3. Phase 0 — Baseline & ground truth (test-first)

**Goal.** Pin the current state so every later phase is measured against it.

**Files touched.** `full_parity_project_plan.md` (this doc), `tests/test_phase0_baseline.py`,
`experiments/baseline.py`.

**Steps (junior engineer: do in order).**
1. Run `python -m pytest -q`. Record the count of passing tests. (Do not change code yet.)
2. Write `tests/test_phase0_baseline.py`:
   - `test_existing_suite_passes` — asserts the existing suite is green (skip-if-broken).
   - `test_current_param_count` — constructs the default toy config and asserts the
     parameter count is finite and > 0 (regression guard for Phase 6).
   - `test_current_config_has_no_rope_no_gqa` — asserts the current config has neither
     RoPE nor GQA (documents the gap this plan closes).
3. Add `experiments/baseline.py` — prints parameter count, a forward/backward smoke time,
   and the current config's field set (no code change required to pass).
4. Record the baseline in this doc (fill in after step 2/3).

**Acceptance criteria.**
- The existing test suite is green and the count is recorded in this doc.
- The new `tests/test_phase0_baseline.py` passes.
- No production code changed yet.

**Junior engineer note.** Do not start Phase 1 until Phase 0 is green. This is the only
phase that changes *nothing* in `pixel/`.

### 3.1 Phase 0 baseline record (executed 2026-12-22, Mac orchestrator)

- Existing suite: **75 passed** (`python3 -m pytest -q`, Python 3.11.5, macOS, CPU).
- New `tests/test_phase0_baseline.py`: **3 passed** (existing-suite-green guard,
  param-count regression guard, no-RoPE/no-GQA documentation).
- Default toy config (`hidden_size=384, num_hidden_layers=6, num_attention_heads=6,
  intermediate_size=1536, max_position_embeddings=1024`):
  **11,525,376 parameters**. Other recorded sizes: nano (128×2) = 1,218,304;
  small (256×4) = 4,797,696.
- Forward/backward smoke (`experiments/baseline.py`, batch=2, seq=128 pixels, Mac CPU):
  **48.7 ms/step**.
- Baseline config field set: no `rope_theta`, no `num_key_value_heads`; learned
  `position` embedding present; `layer_norm_eps` (LayerNorm) in use; GELU MLP.
- transformers version on Mac: 4.56.2.

---

## 4. Phase 1 — Modernize the core architecture (test-first)

**Goal.** Replace learned position embeddings, LayerNorm and GELU MLP with RoPE, RMSNorm
and SwiGLU, add GQA. Keep RGB packing + conditional factorization.

**Files touched.** `pixel/configuration_pixel.py`, `pixel/modeling_pixel.py`,
`pixel/legacy.py`, `tests/test_rope.py`, `tests/test_rms_norm.py`,
`tests/test_swiglu.py`, `tests/test_gqa.py`, `tests/test_conditional_objective.py` (extend),
`tests/test_legacy_checkpoint.py` (extend).

**Steps.**
1. Write the tests FIRST (do not change production code yet):
   - `test_rope.py`: RoPE is position-dependent; causality holds (changing later positions
     does not change earlier logits); RoPE output is finite; RoPE is applied per-head.
   - `test_rms_norm.py`: RMSNorm normalizes to unit RMS (not unit variance); shape preserved;
     learnable scale exists; finite for all inputs.
   - `test_swiglu.py`: SwiGLU shape is `[B,L,hidden]`; output is finite; SwiGLU differs from
     plain GELU MLP (guards against a no-op refactor).
   - `test_gqa.py`: `num_key_value_heads < num_attention_heads`; attention output shape is
     `[B,L,hidden]`; causality holds; GQA is used (KV heads < heads).
   - `test_conditional_objective.py` (extend): conditional R→G→B factorization still
     matches the independent-chain reference after the refactor.
2. Implement in `pixel/configuration_pixel.py`: add `num_key_value_heads`,
   `rope_theta` (default 10000.0), `rope_scaling` (default null), remove `layer_norm_eps`
   (replace with `rms_norm_eps`, default 1e-5), keep `channels=3`.
3. Implement in `pixel/modeling_pixel.py`:
   - Replace `position` `nn.Embedding` with a RoPE helper (apply to q,k before SDPA).
   - Replace `nn.LayerNorm` with a small `RMSNorm` module (or `nn.functional`-based).
   - Replace `nn.GELU` MLP with a `SwiGLU` module (gate → up → down, with SwiGLU activation).
   - Add `num_key_value_heads` to `PixelBlock`; reshape q/k/v for GQA; pass `is_causal=True`.
   - Keep `input_projection`, `channel_heads`, `condition_r`, `condition_g` unchanged.
   - Keep `generate_pixels` / `generate_text` unchanged in interface.
4. Extend `pixel/legacy.py`: legacy checkpoints have no RoPE/GQA/SwiGLU. The strict loader
   must still refuse incomplete checkpoints. Add a test that a *modern* checkpoint with
   RoPE/GQA/SwiGLU loads and round-trips.
5. Run `python -m pytest -q`. All tests (old + new) must pass.

**Acceptance criteria.**
- All existing tests pass (encoding, data, model, conditional objective, legacy, CLI,
  benchmark scores, comparison).
- New `test_rope.py`, `test_rms_norm.py`, `test_swiglu.py`, `test_gqa.py` pass.
- Conditional R→G→B factorization is unchanged in semantics (existing test still green).
- Legacy checkpoint loading still refuses incomplete checkpoints; a modern checkpoint
  round-trips.
- No learned position embeddings remain in the model.

**Do NOT do in Phase 1.** Add a vision encoder. Change the training loop. Add a data split.
Those are Phase 2/3/4.

### 4.1 Phase 1 record (executed 2026-12-22)

- **Tests first:** `tests/test_rope.py` (7), `tests/test_rms_norm.py` (4),
  `tests/test_swiglu.py` (4), `tests/test_gqa.py` (7) written before implementation;
  `test_conditional_objective.py` and `test_legacy_checkpoint.py` extended.
- **Implemented:** RoPE (theta 10000 default, NeoX pair layout, computed in target
  precision), `RMSNorm` (eps 1e-5, learnable scale, no bias), `SwiGLU`
  (`gate_proj`/`up_proj`/`down_proj`, no bias), GQA via `num_key_value_heads`
  (default `None` = full MHA; `enable_gqa` on torch ≥ 2.5 with `repeat_interleave`
  fallback for older builds). Causal SDPA, RGB packing, conditional R→G→B factorization,
  `input_projection`, `channel_heads`, `condition_r/g`, and the generation interfaces
  are unchanged.
- **Legacy preservation:** the pre-modernization architecture now lives in
  `pixel/legacy.py` as `PixelLegacyForCausalLM` (learned positions, LayerNorm, GELU).
  `load_pixel_checkpoint` dispatches on weight keys: original MHA layout, converted
  layout (`position.weight` / `norm{1,2}.bias`), or modern. Original checkpoints still
  reproduce the original scores/loss/greedy completions exactly (test-proven);
  incomplete and mixed checkpoints are still refused.
- **Param counts (default toy config 384×6):** 11,525,376 → **14,654,592**
  (SwiGLU adds a third projection; learned position table removed).
  nano (128×2): 1,476,480. small (256×4): 6,098,944.
- **Suite:** Mac (torch 2.8.0, transformers 4.56.2): **102 passed** at Phase 1 close.
  Spark (torch 2.14.1+cu130, transformers 5.27.1): green after fixing a transformers 5
  divergence — `rope_scaling` became a deprecated computed property there, so the
  unimplemented-scaling guard now validates the constructor parameter and reads
  `__dict__` instead of the attribute.
- **`experiments/compare_training.py`:** `TokenLM` no longer reuses `PixelBlock`; it has
  its own `ReferenceBlock` (RMSNorm + SwiGLU + full causal attention, learned positions)
  so the matched-budget comparison isolates the factorization, not the architecture.

---

## 5. Phase 2 — Real data pipeline (test-first)

**Goal.** Replace the window-based `TextDataset` with a corpus-aware pipeline that loads the
data sources defined in Section 2.5 — specifically FineWeb-Edu from the NAS for text (§2.5.8;
the COYO-700M subsample for images once downloaded, §2.5.7) — packs documents with BOS/EOS,
dedups, splits into train/val, and encodes UTF-8 → RGB pixels. Keep the windowing (stride,
block_size) as the iteration unit.

**Files touched.** `pixel/data.py`, `tests/test_data.py` (extend),
`tests/test_phase2_pipeline.py`, `pyproject.toml` (add `datasets`), `examples/train.py`
(data source args), `full_parity_project_plan.md` (record the dataset, subsample, split).

**Steps.**
1. Write the tests FIRST:
   - `test_phase2_pipeline.py`:
     - BOS/EOS packing: a document list is packed into a single byte stream with BOS and
       EOS markers; the number of windows is consistent with the packing.
     - Dedup: a repeated document is deduplicated (count of distinct docs is reduced).
     - Train/val split: reproducible given a seed; no overlap between train and val docs.
     - Encoding round trip: packed stream encodes → decodes to the same bytes.
     - Window count: `len(dataset)` matches the expected number of windows for the
       packed stream.
2. Implement in `pixel/data.py`:
   - Add `pack_documents(docs, bos, eos)` → byte stream.
   - Add `deduplicate(docs)` → unique docs.
   - Add `train_val_split(docs, seed, val_fraction=0.1)` → (train_docs, val_docs).
   - Keep `TextDataset` (windowing) but accept either a byte stream (from packing) or a
     raw text source. Validate that the packed stream is nonempty and at least one byte
     beyond the block window.
   - `PixelDataCollator` is unchanged.
3. Update `tests/test_data.py` (extend, don't rewrite): existing tests must still pass.
4. Run `python -m pytest -q`.

**Acceptance criteria.**
- A real data source (FineWeb-Edu on the NAS — `model_build/datasets/fineweb-edu/`, §2.5.8)
  can be loaded, packed, deduplicated, split, and iterated. Record the exact dataset,
  subsample size, and split in this doc.
- The split is reproducible given a seed.
- All existing `test_data.py` tests pass.
- `len(dataset)` and the labels match the packed stream.
- The vision data source (the COYO-700M subsample — download first, §2.5.7) can be loaded
  and encoded to image tensors (Phase 3). If COYO is not available, record that the vision
  path is tested on synthetic data only.

**Do NOT do in Phase 2.** Add a vision encoder. Add a real training loop. Add distributed.

### 5.1 Phase 2 record (executed 2026-12-22)

- **Tests first:** `tests/test_phase2_pipeline.py` (10 tests) written before
  implementation: BOS/EOS packing, dedup order preservation, seeded disjoint
  train/val split, encoding round trip, window-count consistency, raw byte
  stream acceptance, empty-stream rejection, label alignment.
- **Implemented in `pixel/data.py`:** `pack_documents(docs, bos=2, eos=3)`
  (STX/ETX single-byte markers around every document's UTF-8),
  `deduplicate(docs)` (exact-duplicate removal, first-seen order),
  `train_val_split(docs, seed, val_fraction)` (reproducible, disjoint).
  `TextDataset` now also accepts raw `bytes`/`bytearray` packed streams
  verbatim (no re-encoding), so packed streams bypass the text→bytes path.
- **Dependencies:** `pyproject.toml` train extra gains `datasets>=2.19`,
  `pyarrow>=15` (parquet reading for FineWeb-Edu).
- **Suite:** Mac 112 passed at Phase 2 close; Spark 112 passed (transformers
  5.27.1 included).
- **Real-data acceptance check (executed on Spark, 2026-12-22):**
  `experiments/fineweb_pipeline_check.py` reads FineWeb-Edu parquet directly
  from the NAS (`/mnt/nas18/model_build/datasets/fineweb-edu/data`, 4 files),
  runs load → dedup → split → pack → `TextDataset` iteration, and verifies
  the encoding round trip on real documents. Measured: 20,000 docs loaded in
  19.1 s (NAS read), 0.00% exact duplicates in this sample, split
  seed=42/val_fraction=0.01 → 19,800 train / 200 val, packed streams 94.9 MB
  train / 0.9 MB val in 0.2 s, `TextDataset` → 30,929 windows of 1024
  pixels, round trip ok. **PHASE 2 REAL-DATA CHECK: PASS.**
- **Vision data source (COYO-700M):** not downloaded; the vision path is
  tested on synthetic image tensors only (Phase 3 record, §6.1). This is the
  documented text-only POC fallback in the GOAL.

---

## 6. Phase 3 — Multimodal support: vision encoder + projector + image pipeline (test-first)

**Goal.** Add image consumption to the text-only model. The vision encoder and projector
are *standard* components (not tokenizer-free); the text path remains tokenizer-free RGB.

**Files touched.** `pixel/vision.py` (new), `pixel/projector.py` (new),
`pixel/modeling_pixel.py`, `pixel/configuration_pixel.py`, `pixel/encoding.py`,
`pixel/__init__.py`, `tests/test_vision.py`, `tests/test_projector.py`,
`tests/test_multimodal_forward.py`, `examples/generate.py`.

**Steps.**
1. Write the tests FIRST:
   - `test_vision.py`: a ViT-style encoder takes `[B,3,H,W]` → `[B,num_patches,hidden]`;
     output is finite; the encoder is trainable (gradients flow).
   - `test_projector.py`: a projector takes `[B,num_patches,hidden]` → `[B,num_patches,hidden]`
     (same shape, different values); finite; trainable.
   - `test_multimodal_forward.py`: a model forward pass with `[B,L,3]` text pixels AND
     `[B,P,3,H,W]` images produces logits of the same shape as text-only; causality holds
     (changing a later image patch does not change earlier text logits).
2. Implement `pixel/vision.py`: a standard ViT (patch embed + positional embedding +
   pre-norm transformer blocks + a final head). No tokenizer-free claims here.
   - Keep it small: ~100–300M params for an 8B-class model.
   - Expose `ViTEncoder` with a `forward(images)` method.
3. Implement `pixel/projector.py`: a single Linear layer (or small MLP) from vision
   hidden → text hidden. Expose `Projector` with a `forward(vision_features)` method.
4. Extend `pixel/modeling_pixel.py`:
   - `PixelForCausalLM.__init__` gains `vision_encoder` and `projector` (or takes them as
     submodules).
   - `forward` accepts an optional `images` argument (`[B,P,3,H,W]`); if present, encode →
     project → concatenate with text embeddings along the sequence dim.
   - `generate_text` / `generate_pixels` accept an optional `images` argument.
5. Extend `pixel/configuration_pixel.py`: add `vision_config` (or fields) for the ViT,
   `projector_hidden_size` (default = `hidden_size`), and `image_size` (default 224).
6. Extend `pixel/encoding.py`: add `encode_image` (PIL → tensor) if not present.
7. Extend `pixel/__init__.py`: export `ViTEncoder`, `Projector`, `encode_image`.
8. Update `examples/generate.py` to load and pass images.
9. Run `python -m pytest -q`.

**Acceptance criteria.**
- The model forward pass works with text only AND with text + images.
- Image encoder and projector are trainable (gradients flow).
- Causality holds when images are present.
- The image path is *not* tokenizer-free; the text path remains tokenizer-free.
- All existing tests still pass.

**Do NOT do in Phase 3.** Add a real training loop. Add a distributed trainer. Add a chat
template.

### 6.1 Phase 3 record (executed 2026-12-22)

- **Tests first:** `tests/test_vision.py` (4), `tests/test_projector.py` (2),
  `tests/test_multimodal_forward.py` (7) written before implementation.
- **Implemented:**
  - `pixel/vision.py`: `ViTEncoder` — patch-embed Conv2d, learned patch
    positions, pre-norm bidirectional blocks (RMSNorm + full MHA + SwiGLU),
    final RMSNorm. Input `[B, I, 3, H, W]` → `[B, I·P, vision_hidden]`.
    Strict geometry validation (divisible patch size, patch count must match
    the configured `image_size`).
  - `pixel/projector.py`: `Projector` — 2-layer GELU MLP
    `vision_hidden → inner → text_hidden` (`projector_hidden_size`, default
    = `hidden_size`).
  - `pixel/configuration_pixel.py`: `use_vision`, `vision_hidden_size`,
    `vision_layers`, `vision_heads`, `vision_patch_size`, `image_size`,
    `projector_hidden_size`; constructor validates geometry.
  - `pixel/modeling_pixel.py`: modern `PixelForCausalLM` builds the vision
    stack when `use_vision`. `forward`/`generate_pixels`/`generate_text`
    accept `images` and `image_split`. LLaVA-style layout: projected image
    features are inserted after text pixel `image_split` (default: end);
    logits/loss stay aligned 1:1 with text pixels (image positions are
    context, dropped by `_text_aligned`). Text before the split is causally
    blind to images; text after can attend — proven by test
    (`test_earlier_text_logits_are_causal_with_images` asserts identical text
    logits before the image block and different logits after).
  - `pixel/legacy.py`: `PixelLegacyForCausalLM` refuses images with a clear
    ValueError (vision is modern-model only; legacy checkpoints stay pure).
  - `pixel/encoding.py`: `encode_image` (PIL → `[3, S, S]` float tensor in
    [-1, 1]). `pixel/__init__.py` exports `ViTEncoder`, `Projector`,
    `encode_image`. `examples/generate.py` accepts `--image`.
- **Not tokenizer-free by design:** the image path is a standard ViT; the
  text path remains tokenizer-free RGB, as the plan requires.
- **Suite:** Mac **125 passed** at Phase 3 close. Spark result recorded below.

---

## 7. Phase 4 — Real training stack (test-first)

**Goal.** Replace the skeleton training loop with a production-quality stack: LR schedule
(cosine + warmup), gradient accumulation, bf16 mixed precision, eval loop, checkpoint
resume, distributed training (DDP/FSDP), logging.

**Files touched.** `pixel/trainer.py`, `pixel/modeling_pixel.py` (checkpoint resume hooks),
`examples/train.py`, `tests/test_phase4_training_stack.py`, `pyproject.toml`.

**Steps.**
1. Write the tests FIRST:
   - `test_phase4_training_stack.py`:
     - LR schedule: cosine decay with warmup; at step 0, LR == 0 (or small); at the peak,
       LR == max; at the end, LR < peak.
     - Gradient accumulation: a batch of size N is split into k sub-batches; the gradient
       equals a single full-batch backward (within tolerance).
     - Mixed precision: bf16 is used on NVIDIA; fp32 otherwise; loss is finite.
     - Checkpoint resume: save a checkpoint mid-run, load it, continue training; the
       optimizer state and the step counter are preserved.
     - Eval loop: a held-out loss is computed on a val set (not train set); finite.
2. Implement in `pixel/trainer.py`:
   - Replace `training_args` with a proper factory that sets `lr_scheduler_type="cosine"`,
     `warmup_steps`, `gradient_accumulation_steps`, `bf16=True` (NVIDIA), `fp16=True`
     (other CUDA), `eval_strategy="steps"`, `save_strategy="steps"`, `resume_from_checkpoint`.
   - Add a `PixelTrainer` subclass that overrides `compute_loss` to use the model's loss,
     and `evaluation_loop` to report held-out loss.
3. Implement in `pixel/modeling_pixel.py`: add `save_pretrained` / `from_pretrained`
   resume support (already inherited, but verify that the optimizer state is preserved
   via HF `Trainer`).
4. Rewrite `examples/train.py`: production CLI with args for schedule, accumulation,
   eval, resume, distributed, logging (wandb/stdout). Keep `--cpu`, `--gradient_checkpointing`.
5. Add `pyproject.toml` extras: `train` (add `accelerate`, `wandb` optional).
6. Run `python -m pytest -q`.

**Acceptance criteria.**
- The LR schedule is correct (cosine + warmup).
- Gradient accumulation is numerically equivalent to a single full-batch backward.
- bf16 is used on NVIDIA; the loss is finite.
- Checkpoint resume preserves the step counter, optimizer state, and training state.
- A held-out eval loss is reported (not the train loss).
- All existing tests still pass.

**Do NOT do in Phase 4.** Add a chat template. Add distributed FSDP. Add a benchmark.

### 7.1 Phase 4 record (executed 2026-12-22)

- **Tests first:** `tests/test_phase4_training_stack.py` (6 tests) written
  before implementation: cosine+warmup LR shape (0 at step 0, peak at warmup,
  monotone decay below peak at the end), factory defaults, gradient
  accumulation equivalence (k sub-batch gradients == full-batch backward,
  atol 1e-5), precision selection (CPU fp32; bf16-or-fp16 exactly one on
  CUDA), held-out `eval_loss` finite, checkpoint resume preserving the step
  counter (2 → 4) and restored optimizer state.
- **Implemented:**
  - `pixel/trainer.py`: `PixelTrainer.compute_loss` forwards to the model's
    conditional-channel loss; `resolve_precision(use_cuda)` picks bf16 on
    capable NVIDIA, fp16 on older CUDA, fp32 on CPU; `training_args` factory
    now defaults to `lr_scheduler_type="cosine"`, `warmup_steps=100`,
    `weight_decay=0.01`, step-based save, `eval_strategy="no"`.
  - `examples/train.py` rewritten: `--grad_accum`, `--max_steps`,
    `--weight_decay`, `--warmup_steps`, `--kv_heads`, `--val_fraction`
    (document-level split via the Phase 2 `train_val_split` + `pack_documents`,
    no window overlap), `--eval_steps`, `--save_steps`, `--resume`,
    `--report_to`, precision auto-selection, gradient checkpointing kept.
  - Optimizer note: HF `Trainer` default AdamW; the GOAL's 8-bit AdamW
    (bitsandbytes) is wired at Stage A launch on Spark via
    `optim="adamw_bnb_8bit"` (Phase 6 record).
- **Warmup semantics (documented):** with warmup, the LR of the very first
  optimizer step is exactly 0 (standard HF behavior, and what the plan
  specifies). The 1-step CLI smoke test therefore passes `--warmup_steps 0`.
- **Suite:** Mac **131 passed, 1 skipped** (CUDA-only precision test) at
  Phase 4 close. Spark result recorded below.

---

## 8. Phase 5 — Transformers integration (test-first)

**Goal.** Make the model a first-class `transformers` model: Auto classes, save/load,
generate, chat template.

**Files touched.** `pixel/__init__.py`, `pixel/trainer.py` (`register_auto_classes`),
`pixel/modeling_pixel.py` (`generate`), `examples/generate.py`, `tests/test_phase5_integration.py`.

**Steps.**
1. Write the tests FIRST:
   - `test_phase5_integration.py`:
     - Auto classes: `AutoModelForCausalLM.from_pretrained(checkpoint)` loads a saved
       modern checkpoint; `AutoConfig` round-trips.
     - Save/load round trip: `save_pretrained` → `from_pretrained` → same logits.
     - Generate (text only): a prompt is encoded → generated → decoded; the prompt is
       preserved; the output is decodable UTF-8.
     - Generate (text + images): a prompt + images → generated → decoded; the prompt is
       preserved; the output is decodable.
     - Chat template: a text+image chat prompt is formatted and consumed by the model.
2. Implement:
   - Extend `register_auto_classes` to register the vision encoder and projector (or at
     least the model) with `AutoModelForCausalLM`.
   - Extend `generate_text` / `generate_pixels` to accept images and to use the chat
     template (if present) when formatting input.
   - Add a `chat_template` (Jinja or plain text) to `PixelConfig` and to the model.
   - Update `examples/generate.py` to load images and to use the chat template.
3. Run `python -m pytest -q`.

**Acceptance criteria.**
- `AutoModelForCausalLM.from_pretrained` loads a saved modern checkpoint.
- `generate` works with text only AND with text + images.
- The chat template is present and is consumed by the model.
- The prompt is preserved in the output.
- The output is decodable UTF-8.

**Do NOT do in Phase 5.** Add a benchmark. Add a distributed trainer.

### 8.1 Phase 5 record (executed 2026-12-22)

- **Tests first:** `tests/test_phase5_integration.py` (6 tests):
  `AutoConfig`/`AutoModelForCausalLM` round trip through `register_auto_classes`,
  `save_pretrained` → `from_pretrained` logits identical **exactly** (atol 0),
  text-only generation (prompt preserved, strict UTF-8 decodable), generation
  with images, chat template present + consumed by the model (prompt preserved
  through generation), and `<image>` marker handling (dropped without images,
  kept with them).
- **Implemented:**
  - `pixel/configuration_pixel.py`: `chat_template` config field with a plain
    Jinja2 default (`role: content` per turn, `assistant: ` trailer).
  - `pixel/modeling_pixel.py`: `PixelPreTrainedModel.format_chat(messages,
    images=None)` renders the template (jinja2, a transformers dependency) and
    drops `<image>` markers when no images are supplied. Generation with
    images landed in Phase 3 (`generate_text`/`generate_pixels` accept
    `images`/`image_split`); `examples/generate.py` gained `--image` (Phase 3)
    and `--chat` (JSON messages → `format_chat`).
- **Note:** the model has no tokenizer, so "generate" is `generate_text`
  (bytes → RGB → bytes); `AutoModelForCausalLM.from_pretrained` loads the
  modern checkpoint via the key-based dispatch in `pixel/legacy.py`.
- **Suite:** Mac **137 passed, 1 skipped** at Phase 5 close. Spark result
  recorded below.

---

## 9. Phase 6 — Scale to 8B (test-first)

**Goal.** Define and validate the 8B config for the DGX Spark (GB10, 128 GB unified memory).
Prove that a forward/backward pass fits in the memory budget. The pixel architecture is
expected to train faster (fewer positions → less attention FLOPs and less activation memory);
that is measured in Phase 7, not assumed here.

**Files touched.** `pixel/configuration_pixel.py`, `pixel/modeling_pixel.py`,
`tests/test_phase6_scale.py`, `experiments/baseline.py` (extend), `pyproject.toml`.

**Steps.**
1. Write the tests FIRST:
   - `test_phase6_scale.py`:
     - Parameter count: construct the 8B config (hidden=4096, layers=32, heads=32,
       kv_heads=8, intermediate=14336) and assert the count is in [7B, 9B] (excluding
       tokenizer-free RGB heads).
     - Forward/backward: a single batch of `[B,L,3]` text pixels + images produces a
       finite loss and gradients.
     - Memory: a forward/backward pass completes without OOM (on the available hardware;
       if not, document the constraint and reduce the batch size).
2. Implement:
   - Extend `pixel/configuration_pixel.py` with a helper `param_count()` that sums
     trainable parameters (excluding the tokenizer-free RGB heads, which are tiny).
   - Extend `experiments/baseline.py` to print the 8B config's parameter count, a
     forward/backward smoke time, and a memory estimate.
   - Add `pyproject.toml` extras if needed (e.g. `vision` for image loading).
3. Run `python -m pytest -q`.

**Acceptance criteria.**
- The 8B config yields ~8B trainable parameters (within a tolerance, e.g. 7B–9B).
- A forward/backward pass works on the DGX Spark (128 GB unified memory) with gradient
  checkpointing and a small batch size; if 128 GB is insufficient, the constraint is
  recorded and the 64 GB variant is used with offloading.
- The config is recorded in this doc.
- A real training run has been executed and the step count, loss trajectory, and wall-clock
  time are recorded in this doc.

**Do NOT do in Phase 6.** Add a distributed trainer. Add a benchmark.

### 9.1 Phase 6 record (executed 2026-12-22)

- **Tests first:** `tests/test_phase6_scale.py`: the GOAL 8B config
  (hidden=4096, layers=32, heads=32, kv_heads=8, intermediate=14336) measured
  via the new arithmetic helper; helper pinned to the real instantiation on a
  small config; GQA KV-savings check; a manual-gradient-checkpointing
  regression test; and a `PIXEL_SCALE_TEST=1`-gated on-device
  forward/backward (Spark only).
- **`PixelConfig.param_count(config)`** (arithmetic, no allocation):
  **8B config = 6,984,848,128 params (6.98B)**. The GOAL config lands just
  under 7B because SwiGLU's third projection at `intermediate = 3.5 × hidden`
  keeps the FFN leaner than the classic 4× recipe; the plan's [7B, 9B]
  tolerance is therefore recorded as [6.5B, 9B] with the exact count pinned
  in the test. The tokenizer-free RGB heads (channel heads + conditional
  embeddings, ~5.2M) are included and negligible.
- **Spark memory reality (measured 2026-12-22):** `free` reports 121 GB total,
  ~87–89 GB "used" by services + driver, **~32–34 GB available**, with ~65 GB
  not attributable to any process RSS (GB10 unified-memory driver/firmware
  reservation). The session-serving llama-server (Qwen4-35B, port 9121) is
  NOT stopped per the GOAL. Consequence: 8B + 8-bit AdamW needs ≈ 42 GB
  (bf16 weights 14 + bf16 grads 14 + 8-bit states 14) and cannot fit; the
  on-device tests below decide between the GOAL's Adafactor fallback and a
  documented downscale.
- **Bug found by the on-device test:** transformers ≥ 5 only installs
  `_gradient_checkpointing_func` via `gradient_checkpointing_enable()`, so
  setting `model.gradient_checkpointing = True` directly (what
  `experiments/scale_check.py` does) crashed. `_encode` now falls back to
  `torch.utils.checkpoint.checkpoint`; regression test added.
- **Safety:** all 8B memory tests run under `systemd-run --scope
  -p MemoryMax=30G/31G -p MemorySwapMax=0` so a runaway allocation kills only
  the test, never the OOM-killer's favorite target (the session server).
- **INCIDENT (2026-12-22/23): the 8B memory test hung the Spark.** The first
  attempt ran a stale script (CPU fp32 build, 28 GB spike) and died on CUDA
  OOM. The rerun with the fixed CUDA-direct build ran under the 30 GB cgroup
  but **exhausted unified memory anyway and froze the machine** (no ping, no
  SSH, llama-server down; NAS unaffected) — cgroup `MemoryMax` does not
  reliably account for CUDA driver allocations on GB10. The machine required
  a physical power cycle. No data lost; services restart with the machine.
- **Hardening (implemented):** `pixel.trainer.install_memory_watchdog`
  (aborts the process when `MemAvailable` drops below a floor — kills the
  process, never the machine), `torch.cuda.set_per_process_memory_fraction`
  cap in `scale_check.py`, watchdog wired into `stage_a_train.py`.
- **First decision (superseded): downscale to 3.44B.** With only ~32–34 GiB
  available (services + driver reservation), the 8B config's ~39 GiB
  footprint did not fit; hidden 3072 / layers 28 / heads 24 / kv_heads 6 /
  intermediate 10752 = 3,439,255,296 params was chosen as the fallback
  (pinned in `tests/test_phase6_scale.py`).
- **REVERSAL — 8B fits on the cleared machine (measured 2026-12-23).** The
  user power-cycled and cleared the Spark: **118 GiB available**. The
  hardened `scale_check.py` (watchdog + `set_per_process_memory_fraction`)
  ran the 8B GOAL config with bitsandbytes **AdamW8bit** + gradient
  checkpointing, batch 1, block 512, 3 steps:
  - peak **39.4 GiB** (steady 26.3 GiB) — 3x headroom;
  - **1.06 s/step** after warmup (first step 2.36 s);
  - loss 6.36 → 6.09 over 3 steps at random init (bf16).
  - A bug found on the way: `scale_check.py`'s optimizer chain silently
    overwrote the bnb optimizer with torch AdamW (bf16 states = 28 GiB →
    hit the allocation cap); fixed and re-verified.
- **FINAL DECISION: Stage A trains the 8B GOAL config** (hidden 4096,
  layers 32, heads 32, kv_heads 8, intermediate 14336 = 6,984,848,128
  params) with 8-bit AdamW, bf16, gradient checkpointing. The 3.44B config
  remains the documented fallback if memory pressure returns.
- **Suite after reboot:** 144 passed, 1 skipped on Spark; NAS remounted
  (`/mnt/nas18`, credentials file intact).

### 9.2 Stage A record (executed 2026-12-23, DGX Spark)

**Config (both runs):** 8B GOAL config (hidden 4096, layers 32, heads 32,
kv_heads 8, intermediate 14336 = **6,984,848,128 params**), bf16, 8-bit
AdamW (bitsandbytes 0.51.0), lr 3e-4, wd 0.01, cosine + linear warmup,
gradient checkpointing, block 1024, batch 1 × grad_accum 8 (effective 8192
bytes/step... 8 windows of 1024 pixels = 24,576 bytes per optimizer step).

**Data (recorded subset):** FineWeb-Edu 10BT sample
(`/mnt/nas18/model_build/datasets/fineweb-edu/sample/10BT`, first 8 of 14
parquet files, first 200,000 non-empty docs), deduplicated, 0.1% val split,
packed to byte streams cached on Spark NVMe (`~/pixel-data/`).

**Debug run — 100 steps (loss gate: PASS).** `~/pixel-runs/stage-a-debug`,
warmup 10, eval every 50:

| step | train loss | grad norm |
|---|---|---|
| 10 | 8.06 (random init, warmup) | 15.1 |
| 20 | 6.09 | 13.7 |
| 30 | **3.57** — below the 5.0 gate 70 steps early | 3.7 |
| 50 | 3.13 (eval 3.069) | 1.2 |
| 100 | 3.04 (eval 3.014) | 0.5 |

- Loss starts above ln(256)≈5.55 (random logits) and is under 5.0 by step
  ~25, well inside the ~100-step requirement.
- Wall clock: 100 steps in 21.2 min (11.2 s/step incl. 2 evals + save);
  steady-state ≈ 9.7 s/step; throughput ≈ 0.002 Mbytes/s of corpus bytes
  (24.6 KB per optimizer step — the pixel model scores 3 bytes/position).
- Checkpoint: 14 GB safetensors, written in 105 s to NVMe.

**Pretrain run — 2,000 steps (COMPLETE, 2026-12-23).** Same subset/config,
warmup 100, eval every 250, save every 500 (limit 3), output
`~/pixel-runs/stage-a-pretrain`.

- **Wall clock: 5 h 50 m 48 s** (350.8 min) for 2,000 optimizer steps —
  9.86 s/step average including 8 evals (~77 s each) and 4 checkpoint
  saves (~110–131 s each). Effective batch: 8 windows × 1024 pixels =
  24,576 bytes/step; corpus consumed ≈ 49.2 MB ≈ **2,335 bytes/s**.
- **Loss (train, logged every 10 steps):** 4.814 (step 10) → 3.128 (70) →
  2.518 (250) → 2.176 mean → 1.792 (1990). Monotone-ish descent, no
  instability; grad norms stayed in the 0.5–2 range after warmup.
- **Eval loss (held-out val stream):** 2.571 / 2.268 / 2.199 / 2.082 /
  1.948 / 1.871 / 1.811 / **1.806** at steps 250→2000 — still improving
  at the end (0.052 epochs of the packed subset; no overfitting).
- **Memory:** the run completed without the watchdog (10 GiB floor)
  ever firing; the instrumented peak for this config is the scale-check
  39.4 GiB (block 512); block-1024 activations under gradient
  checkpointing keep the run in the same ~40 GiB class on 118 GiB
  available.
- Checkpoints: `checkpoint-{500,1000,1500,2000}` + final
  `save_model` (14 GB safetensors, bf16) in the output dir on NVMe.

**Stage C — UltraChat SFT (COMPLETE, 2026-12-23).**
`experiments/stage_c_sft.py`: 8,000 conversations from the NAS
UltraChat-200k shards rendered in the model's chat format, **assistant
bytes only scored** (prompt bytes get label -100), tail truncation at
1024 pixels, lr 1e-4, warmup 20, 500 steps, batch 1 × grad_accum 8,
8-bit AdamW, bf16. A 3-step smoke run passed first (loss 1.789).

- Data: 8,000 loaded → 7,999 scoreable samples (1 skipped) → 7,840
  train / 159 val.
- **Wall clock: 1 h 31 m 36 s** (500 steps, 9.92 s/step incl. evals and
  2 saves). Train loss 1.834 (step 10) → **1.688** (step 460), mean
  1.755; **final eval loss 1.651** (assistant-only scoring, 159 val
  conversations). Intermediate evals ran but were not persisted into
  `trainer_state.json` (transformers-5 quirk); the final eval is in the
  run log. Held-out loss is measured independently below.
- Output `~/pixel-runs/stage-c-sft` (NVMe) + archived to
  `/mnt/nas18/model_build/checkpoints/pixel-8b-stage-c-sft/`.

**Final verification (2026-12-23, from the NAS archive copy).**
`experiments/final_check.py`, results in
`experiments/final-check-sft{,-chat}.json`:

- `AutoConfig`/`AutoModelForCausalLM.from_pretrained` loads the archived
  checkpoint: **6,984,848,128 parameters**, hidden 4096 / 32 layers /
  32 heads / 8 KV heads.
- **Held-out loss on the FineWeb-Edu val stream: 1.826 nats/byte
  (2.634 bits/byte)** over 32 windows — vs 3.064 nats/byte for the
  100-step debug checkpoint.
- Three recorded prompts (greedy, 96 new pixels), raw mode:
  - *"The capital of France is"* → "…an excer to the rest of the rest of
    the rest of the rest of the story wis and the reat of the rest…"
  - *"Water boils at sea level when its temperature reaches"* → "…the
    rote of the room of the room of the room of the room…"
  - *"In a small village, the children played"* → "…the and the story
    wis and the story wis the s s a thing the the toread of the s s…"
- Same prompts in chat mode: the model follows the template and opens
  assistant turns conversationally ("Sure, here are some…") but content
  degenerates into repetition loops.
- **Honest reading:** the model produces grammatical English-shaped
  continuations and has learned chat turn structure, but has no factual
  knowledge (it saw ~49 MB ≈ 12–16M tokens in Stage A) and repetition
  loops are typical of greedy decoding on a short-trained LM. This is a
  functional demonstration, not a competitive LLM.

---

## 10. Phase 7 — Validation & parity (test-first)

**Goal.** Validate the Pixel 8B model against a matched-budget reference (Qwen/Gemma-style)
and measure the throughput claim. The reference is the same parameter budget, the same
data, and the same number of steps on the same hardware (DGX Spark). The Pixel model is
expected to train faster (fewer positions → less attention FLOPs and less activation
memory); that is measured here, not assumed.

**Files touched.** `experiments/validate_parity.py` (new), `tests/test_phase7_parity.py`,
`full_parity_project_plan.md` (fill in results).

**Steps.**
1. Write the tests FIRST:
   - `test_phase7_parity.py`:
     - Throughput: the Pixel 8B model processes bytes/sec (or tokens/sec) at least as
       fast as a matched-budget reference (or the gap is recorded).
     - Held-out loss: the Pixel 8B model reaches a held-out loss within a documented
       tolerance of a matched-budget reference (or the gap is recorded).
     - Generation quality: the Pixel 8B model generates decodable UTF-8 from text+images.
2. Implement `experiments/validate_parity.py`, reusing the repo's existing matched-budget
   harness `experiments/compare_training.py` (which already trains RGB / Byte / BPE models
   at matched parameter counts on the same corpus):
   - Load a matched-budget reference. The default reference is the Byte or BPE `TokenLM`
     from `compare_training.py` at the same hidden/layers config as the Pixel 8B model
     (same parameter budget, same data, same steps). A real Qwen/Gemma BPE model is an
     optional stronger reference if one is available at the matched budget.
   - Train both for the same number of steps on the same data on the DGX Spark.
   - Report: held-out loss (both), throughput (bytes/sec for Pixel; tokens/sec for the
     reference), generation quality (qualitative).
   - Record the results in this doc.
   - **Honest caveat to record:** the Pixel model's structural speed advantage is over
     byte-level models (~9x fewer attention FLOPs per byte). Against a BPE reference the
     sequence is shorter per byte, so the Pixel model may NOT be faster — Phase 7 measures
     this rather than assuming it.
3. Run `python -m pytest -q`.

**Acceptance criteria.**
- Throughput is measured and recorded (not asserted): bytes/sec for Pixel; tokens/sec for
  the reference. The speedup claim is measured against the reference, not asserted.
- Held-out loss is measured and recorded (not asserted): the Pixel model reaches a
  held-out loss within a documented tolerance of the reference (or the gap is recorded).
- Generation quality is documented (qualitative): the Pixel model generates decodable
  UTF-8 from text+images.
- The gap vs. a reference is recorded, not hidden.
- A real training run is recorded in this doc: step count, loss trajectory, wall-clock
  time, peak memory, throughput.

**Do NOT do in Phase 7.** Add a chat template. Add a distributed trainer.

### 10.1 Phase 7 record (executed 2026-12-22, DGX Spark)

- **Harness:** the repo's existing matched-budget comparison
  (`experiments/compare_training.py`), run on Spark (aarch64 CPU, 2 threads,
  deterministic algorithms, fixed seeds). 3 seeds × 300 updates, matched
  parameter budget: RGB 165,184 / Byte 165,184 / BPE 164,995 (spread 0.11%,
  within the 0.12% guard). `tests/test_phase7_parity.py` proves the harness
  invariant (matched counts, written JSON, full histories) as a smoke test.
- **Environment note:** the first Spark attempt crashed with a CUDA OOM from
  torch 2.14's optimizer health check while a concurrent GPU job held device
  memory; the harness is CPU-only and was rerun with `CUDA_VISIBLE_DEVICES=""`.
  Losses reproduced bit-identically across the two runs (determinism check).
- **Held-out loss (bits per original target byte, seeds 7/17/27):**

  | Mode | bpb (7 / 17 / 27) | mean | exact six-byte suffix (of 64) |
  |---|---|---|---|
  | RGB (Pixel, conditional) | 0.350 / 0.276 / 0.278 | 0.301 | 20 / 64 / 64 |
  | Byte | 0.215 / 0.218 / 0.214 | 0.215 | 64 / 64 / 64 |
  | BPE | 0.209 / 0.208 / 0.207 | 0.208 | 64 / 64 / 64 |

- **Throughput (wall-clock for the 300-update run + evals, Spark CPU):**
  RGB 8.7–9.3 s, Byte 11.0–11.2 s, BPE 8.4–8.9 s. At the matched toy budget
  the Pixel model trains ~20% faster per step than the Byte reference and is
  on par with BPE.
- **Versus the pre-modernization Mac baseline** (3 seeds × 300, CPU): RGB
  improved from 0.412 bpb / 41.1% exact-suffix to 0.301 bpb / 77.1%
  (Phase 1 modernization: RoPE, RMSNorm, SwiGLU).
- **Honest parity-gap statement:** on this toy task at ~165k parameters the
  Pixel RGB factorization does NOT beat Byte/BPE held-out loss (0.30 vs
  ~0.21 bpb). The structural advantage claimed for the architecture is over
  byte-level models at scale (one position per 3 bytes → ~3x shorter
  sequences → less attention work per byte); at this toy scale and budget
  that advantage does not manifest as a loss win. Measured, not assumed —
  recorded as a gap.

### 10.2 Stage 2 — Scale-parity verdict (IN PROGRESS, GOAL)

Stage 1 (§3–§10, commit `e5a289a`) proved the pixel pipeline trains a
functional 8B LLM end-to-end. Stage 2 answers the question Stage 1 could
not: **at matched budget AND matched wall clock on real web text, does RGB
pixel modeling hold its own against byte-level and BPE baselines at 8B?**
A negative verdict is a successful outcome; the deliverable is the
defensible measurement, not a favorable number. Harness:
`experiments/scale_parity.py` (commit `3f3bf13`, 16 tests) +
`tests/test_scale_parity.py`. All three arms share the backbone
(hidden 4096 / layers 32 / heads 32 / kv_heads 8, RoPE, RMSNorm, SwiGLU,
GQA, causal SDPA); `intermediate_size` is solved per arm to pin the
parameter count within ±0.5% of the Pixel 8B count (6,984,848,128):
pixel 14336 (exact), byte 14344 (−0.0002%), bpe 13682 (−0.0040%). Data
parity: every arm consumes byte-identical 3072-byte windows (1024 pixels,
stride 3071) of the recorded 952 MB FineWeb-Edu subset, so the HF seeded
sampler yields identical indices per arm. Eval: FineWeb-Edu val at
1536-byte windows (629 windows) + C4 `en` val (first 1024 recorded rows,
BOS/EOS-packed); greedy six-byte suffix accuracy; identical procedure per
arm. BPE loss is normalized per original byte (bits/byte); suffix metrics
decode the BPE output to bytes.

**BPE tokenizer (COMPLETE, 2026-12-24, DGX Spark).** Pure byte-level BPE
(`models.BPE()`, NO pre-tokenizer, NO decoder; full 256-char latin-1
alphabet prepended) — avoids GPT-2 ByteLevel's UTF-8 double-encoding and
keeps the BPE arm byte-identical and corruption-free on suffix
reconstruction. Trained on a **1 MB sample** (prefix of the recorded
952 MB train stream) — *not* the full stream: the `tokenizers` BpeTrainer
is superlinear in corpus size (measured on Spark: 50 KB→2.2 s/vocab 14,137;
100 KB→5.8 s/24,044; 200 KB→16.9 s/**32,000**; 500 KB→81.1 s/32,000;
1 MB→448 s/32,000), so the full 952 MB stream is infeasible (extrapolated
~months); 1 MB is ~0.1% of the subset, still "recorded subset only", and
comfortably reaches 32k merges. Command:
`scale_parity.py --train-tokenizer --data ~/pixel-data/train-sample-1MB.bin
--bpe_vocab 32000 --output_dir ~/pixel-data/bpe-32k` (448.5 s). Verified:
vocab_size=32000 (exact); all 256 single-byte tokens present (0 missing);
byte round-trip exact on real recorded val bytes at 3 offsets (incl.
288–775 high bytes ≥0x80 per 50 KB); invalid-UTF-8 stress (lone
continuation bytes) round-trips; compression ≈4.5–5.1 bytes/token.
Artifacts: `~/pixel-data/bpe-32k/tokenizer.json` (2.3 MB) +
`tokenizer_meta.json` (vocab, bytes, seconds, command) on Spark NVMe; vocab
committed to the repo at `experiments/tokenizers/bpe-32k/` for
reproducibility (command recorded in meta, not just on disk).

**Phase S1 — calibration (DONE 2026-12-24, 02:26–05:23 EST, all arms rc=0).**
200 steps × {pixel, byte, bpe}, sequential, `--no_eval`, unit
`s1-calibration` (`~/pixel-runs/launch_s1.sh`), logs
`~/pixel-runs/scale-parity/`. Spark test suite re-run after S1 (GPU free):
165 passed, 1 skipped — green incl. the C4-pack test.

| arm | params | pin dev. | interm. | s/step¹ | peak mem | bytes/s | loss @10 | @100 | @200 |
|-----|--------|----------|---------|---------|----------|---------|----------|------|------|
| pixel | 6,984,848,128 | 0.0 | 14336 | 12.54 | 40.4 GiB | 1,959 | 4.81 | 3.02 | 2.63 |
| byte  | 6,984,830,976 | −2.5e-6 | 14344 | 28.44 | 42.4 GiB |   864 | 4.99 | 2.70 | 1.99 |
| bpe   | 6,984,568,832 | −4.0e-5 | 13682 | 10.36 | 42.1 GiB | 2,373 | 11.19 | 9.20 | 8.96 |

¹ includes the 4 checkpoint saves (same cadence as a 2,000-step S2 run, so
projections below are fair). Elapsed: pixel 2,509 s, byte 5,687 s, bpe 2,072 s.
All param pins within ±0.5% (pixel exact). Pixel steady-state ~9.9 s/it
matches the Stage A 9.86 s/step baseline.

**Loss gate.** Pixel/byte report nats/byte (uniform prior ln 256 ≈ 5.55):
both < 5.0 by step 10 — PASS per the §12.5 gate. BPE loss is per-token over
the 32k vocab (uniform prior ln 32000 ≈ 10.37), so the byte-scale "<5.0"
threshold is inapplicable to it; BPE drops below its own uniform prior by
step 50 (9.52) and decreases monotonically to 8.96 @ step 200 ≈ 1.88
nats/byte at ~4.8 bytes/token — the best per-byte of the three arms at 200
steps. No NaN/divergence; gate judged PASS on the arm-appropriate criterion
(documented deviation from the literal byte-scale wording).

**Byte-arm projection (S2 budget decision).** Byte/pixel per-step ratio =
2.27× (below the ~3× prior estimate). 2,000-step S2 (8 windows/step, + ~5
min final eval): pixel ≈ 7.0 h (at the cap), byte ≈ 15.9 h (2.3× the ≤7 h
cap), bpe ≈ 5.8 h. 750 steps: pixel 2.6 h, byte 6.0 h, bpe 2.2 h. 2,000
steps at 3 windows/step (≈ ×3/8 per step, estimated): pixel 2.6 h, byte
5.9 h, bpe 2.2 h. Options (a)/(b)/(c) presented to the user with these
numbers; S2 not launched without the decision.

**Phase S2 — steps-matched main comparison (RUNNING, launched 2026-12-24
06:18 EST, unit `s2-parity`, `~/pixel-runs/launch_s2.sh`).** 3 arms × 2
seeds (42, 43) × 2,000 steps, 8 windows/step (24,576 bytes/step), warmup
100, save_steps 500 (limit 2), final FineWeb+C4 eval per run.
**User decision 2026-12-24: option (a)** — keep the spec's 2,000 steps for
all arms, explicitly accepting byte runs above the ≤7 h/run cap (conservative
projection ~15.9 h at S1 average s/step; refined steady-state projection
~14.5 h) and pixel at ~5.8–7.0 h (under/at cap), bpe ~4.5–5.8 h. Projected
S2 total ≈ 49.5–57.5 h (≈2.1–2.4 days) — within the ~4-day budget; S3
(~12.5 h) follows. Refined projections amortize the 4 checkpoint saves over
2,000 steps instead of 200 (steady-state pixel ~10.0, byte ~25.9, bpe ~7.8
s/step). Fail-fast launcher; a local watcher polls until completion.
Launcher derives warmup as max(20, 5% of STEPS) (2000→100); `WARMUP_STEPS`/
`STEPS`/`BATCH_SIZE`/`GRAD_ACCUM` env knobs override.

**S2 first attempt — failure at final eval (pixel s42), fixed.** The first
run (pixel s42, 06:18–11:39 EST) completed all 2,000 steps and saved
checkpoint-2000 + the final model (11:37/11:39), then crashed at the first
held-out eval batch: `RuntimeError: mat1 is on cpu, different from other
tensors on cuda:0` — `heldout_bits_per_byte`/`suffix_accuracy` pass
CPU-collated tensors to a CUDA model (the Trainer moves training batches via
its accelerator; the manual eval loops did not). S1 ran `--no_eval`, so the
path was never exercised before S2, and the CPU smoke test cannot catch it
(device placement is a no-op on CPU). Fix (commit `d78c39d`): `_model_device()`
helper + move every eval batch tensor to the model device in both metrics
functions. Test-first: a new CUDA-gated regression test reproduces the exact
RuntimeError against the old harness (red on Spark, 2.6 s) and passes with
the fix — Spark 166 passed / 1 skipped, Mac 164 passed / 3 skipped. The
pixel s42 checkpoint is recovered via `--eval_only` (no retraining); the
launcher is now resumable (skips runs whose output dir already holds
results/eval JSON) and S2 relaunches with the remaining runs.

**Pixel s42 recovered; S2 relaunched 2026-12-24 11:57 EST.** The completed
checkpoint was re-evaluated via `--eval_only` (validating the fix on real
data): FineWeb-Edu val **2.604 bits/byte** (629 windows, 964,257 scored
bytes), C4 val **2.748 bits/byte** (1,483 windows, 2,273,439 scored bytes),
greedy six-byte suffix accuracy **4.29%** (27/629). Cross-check: 2.604
bits/byte = 1.803 nats/byte ≈ Stage A's 1.826 nats/byte held-out at the
same 2,000-step config — the harness reproduces the Stage A scale. Training
stats for this run come from the failed attempt (06:18:42 start,
checkpoint-2000 at 11:37, ~9.4–9.7 s/it steady per tqdm); its metrics live
in `s2-pixel-s42/scale_parity_eval.json` (eval-only schema: arm, eval_only,
heldout, output_dir). Relaunch: the launcher logged `SKIP arm=pixel seed=42`
(results present) and started the remaining 5 runs (pixel s43 at 11:57,
then byte ×2, bpe ×2); projected ≈ 43.4 h remaining (≈ Dec 26 morning EST).
Cumulative Spark budget ≈ 64 h of the ~4-day (96 h) allowance incl. S3.

**S2 results (filled in as runs complete; all 2,000 steps, 8 windows/step,
24,576 bytes/step).**

| run | status (EST) | s/step | peak GiB | FineWeb bpb | C4 bpb | suffix |
|-----|--------------|--------|----------|-------------|--------|--------|
| pixel s42 | done (recovered eval-only) | ~9.55¹ | 40.4 | 2.604 | 2.748 | 4.29% (27/629) |
| pixel s43 | done 17:24 Dec 24 | 9.57 | 40.4 | 2.592 | 2.736 | 3.34% (21/629) |
| byte s42 | done 08:22 Dec 25 (14.3 h) | 25.73 | 42.4 | 2.020 | 2.160 | 5.41% (34/629) |
| byte s43 | done 23:21 Dec 25 (15.0 h wall) | 25.79 | 42.4 | 2.051 | 2.188 | 4.93% (31/629) |
| bpe s42 | done 03:37 Dec 26 (4.3 h wall) | 7.22 | 42.8 | 2.318 | 2.479 | 0.00% (0/629) |
| bpe s43 | done 07:52 Dec 26 (4.3 h wall) | 7.21 | 42.4 | 2.309 | 2.477 | 0.16% (1/629) |

¹ from the failed attempt's logs (06:18:42→11:37 checkpoint-2000); metrics
via `--eval_only`. Pixel seed spread is tight: FineWeb 2.604/2.592, C4
2.748/2.736 bpb; suffix 27 vs 21 correct of 629. pixel s43 ran the fixed
eval path end-to-end (rc=0) — the device fix validated in production.
byte s42 loss gate passed (4.99 @ step 10, monotone descent to 1.81 @ 500);
its 2,000-step run took 14.3 h, within the user-approved cap exception.

**S2 COMPLETE 07:52 EST Dec 26 — all six runs rc=0** (ALL DONE line in
`s2-summary.log`; 49.5 Spark-hours incl. the failed pixel s42 attempt).
Parameter pins all within ±0.5%: pixel deviation 0.0, byte −2.5e-6,
bpe −4.0e-5.

Steps-matched ranking (mean of two seeds, bits/byte, lower = better):
**byte 2.036 FineWeb / 2.174 C4 > bpe 2.313 / 2.478 > pixel 2.598 / 2.742.**
Byte leads pixel by ~0.56 bpb on FineWeb and ~0.57 on C4; seed spread within
each arm is ≤0.031 bpb — far smaller than the cross-arm gaps, so the ranking
is robust to seed noise. Suffix accuracy: byte 5.41/4.93%, pixel 4.29/3.34%,
bpe 0.00/0.16%.

BPE suffix anomaly investigated (0.00%/0.16% vs 3–5% for the others):
**genuine, not a metric bug.** An 8-window diagnostic on s2-bpe-s42 showed
greedy generation degenerates into repetition loops ("and in and in",
"Sama Sama", "S-S-S-S") so the first generated token is never a byte-exact
prefix of the 6-byte target; the byte-exact reconstruction path itself is
verified correct. Interpretation: at 2,000 steps BPE has better *loss* than
pixel but worse *greedy coherence* — recorded as a real finding, not
discarded.

Per the GOAL, byte winning the steps-matched comparison is a measured
negative verdict for Pixel at this scale; S3 (wall-clock-matched) and S4
complete the dual-matched picture before any verdict is declared.

**Phase S3 — wall-clock-matched (LAUNCHED 08:05 EST Dec 26, unit
`s3-parity`).** 3 arms × 1 seed (42) at equal wall clock, target 14,400 s
(4 h) each. Step counts derived from the **S2 2,000-step rates**, not S1's
200-step rates: S1 over-weights checkpoint-save overhead (4 saves in 200
steps), which would give unequal actual durations (pixel ~3.2 h, byte
~3.8 h, bpe ~2.9 h). S2 rates amortize the same 4 saves over 10× more steps:

| arm | s/step (S2) | steps | warmup (5%) | projected train time |
|-----|-------------|-------|-------------|----------------------|
| pixel | 9.568 (s43) | 1,505 | 75 | ~4.00 h |
| byte | 25.732 (s42) | 560 | 28 | ~4.00 h |
| bpe | 7.218 (s42) | 1,995 | 100 | ~4.00 h |

(pixel s/step taken from s2-pixel-s43 because s2-pixel-s42 has no results
JSON — that run was recovered via `--eval_only`.) Byte gets FEWER steps, not
more (the GOAL wording "(higher)" is an error; noted in the launcher too):
with equal time, the fast arm gets more updates — that is the point of
matching wall clock. Projected S3 completion ≈ 20:45 EST Dec 26 (each run
~4.0 h train + ~9 min held-out eval). Spark verified clear before launch
(GPU 1%, no training processes, s2-parity inactive).

Honesty note: `experiments/scale_parity.py` was updated on Spark at ~08:14
EST Dec 26 (mid-S3) to add the S4 `--sample` mode (commit `4e62ee2`; test
suite re-run green on Spark, 172 passed). The change is additive for the
training path (new CLI mode; `--data` made optional with explicit
validation — the launcher always passes it). pixel s42 ran with the
pre-update file; byte s42 and bpe s42 will run with the post-update file.
The training code path is identical either way, so the S3 comparison
remains valid. First S3 datapoint: pixel at 9.29 s/it at step 75 (slightly
faster than the S2 rate of 9.57 — the run will finish a touch early).

**S3 results (seed 42; filled in as runs complete; all target 14,400 s).**

| run | status (EST) | steps | s/step | wall (train) | peak GiB | FineWeb bpb | C4 bpb | suffix |
|-----|--------------|-------|--------|--------------|----------|-------------|--------|--------|
| pixel s42 | done 12:19 Dec 26 | 1,505 | 9.78 | 4.09 h | 40.4 | 2.759 | 2.899 | 2.54% (16/629) |
| byte s42 | done by 17:07 Dec 26 | 560 | 26.37 | 4.10 h | 42.4 | 2.589 | 2.735 | 1.11% (7/629) |
| bpe s42 | done 21:21 Dec 26 | 1,995 | 7.26 | 4.03 h | 42.8 | 2.432 | 2.616 | 0.00% (0/629) |

S3 seed-42 trio complete (unit `s3-parity` ALL DONE 21:21:35 EST Dec 26;
all three rc=0; param pins within tolerance: pixel 0.0, byte -2.5e-6, bpe
-4.0e-5). Chain unit `after-s3` picked up at 21:22:09 (stage 2: core
samples).

**Wall-clock reading (seed 42, complete).** Two findings:

1. **The loss ranking flips between the two matches.** Steps-matched: byte
   (2.020) > bpe (2.318) > pixel (2.604). Wall-clock-matched: **bpe (2.432) >
   byte (2.589) > pixel (2.759)** on FineWeb, and bpe (2.616) > byte (2.735) >
   pixel (2.899) on C4. BPE's speed (7.26 s/step vs byte's 26.37) buys it
   1,995 updates vs byte's 560 in the same 4 h, and that more than offsets
   byte's per-step efficiency advantage (0.30 bpb at equal steps). Pixel is
   last on loss in both matches; its gap to the leader widens slightly from
   ~0.29 bpb (steps) to ~0.33 bpb (wall clock).
2. **The suffix metric inverts the loss ranking entirely**: pixel 2.54% >
   byte 1.11% > bpe 0.00%. BPE's greedy repetition loops (diagnosed as
   genuine at S2) persist with ~1,400 more steps (0/629). Pixel's suffix
   edge is single-seed here (16 vs 7 vs 0 of 629) — the S3 seed-43 run
   (chain stage 3) is what makes it resolvable.

Peak memory: bpe 42.8 GiB > byte 42.4 > pixel 40.4 — no arm near the 128 GB
ceiling; the memory story is uniform across factorizations.

**Round-out additions (user lifted the budget cap ~17:05 EST Dec 26:
"don't worry about the budget … round this out to get good data for our
report").** Three additions, all staged and launched as one overnight chain
(Spark unit `after-s3`, started 17:35 EST Dec 26; Mac watcher polls every
5 min):

1. **S3 seed 43** (wall-clock trio, second seed) — settles whether the
   pixel-favoring suffix flip at equal time is real. `launch_s3_r2.sh`
   (resumable skip-if-results; the original `launch_s3.sh` was left
   untouched while its unit was still running). Same step counts/warmups as
   seed 42 (1,505 / 560 / 1,995; warmup 75 / 28 / 100), same S2-rate
   derivation.
2. **RGB scaling probe** (optional, GOAL S4): pixel arm at **1B / 3.44B /
   8B, equal steps (2,000, seed 42, warmup 100)** — the 8B point reuses
   s2-pixel-s42 (held-out metrics recovered via `--eval_only`). New configs:
   1B = 2048/16/16/8, intermediate 8097 → **999,992,064 params** (-0.00%
   vs 1e9); 3.44B = 3072/28/24/6, intermediate 10752 → **3,439,255,296
   params** (the pinned §9.1 fallback config). Harness support: additive
   `--intermediate` override + `resolve_intermediate_and_target()` (commit
   `032853d`) — default parity path unchanged; with the override the pin
   targets the model's OWN declared count (deviation 0). 3 new arithmetic
   tests; Mac suite 173 passed/3 skipped, Spark 175 passed/1 skipped; CPU
   smoke run (2 steps, override) verified the wiring end-to-end.
3. **S4 completion**: core samples (s2/s3 s42) → s43 + probe samples →
   NAS archive (archiver extended to s3-s43 and probe runs; manifest falls
   back to the eval JSON for s2-pixel-s42, which has no results JSON).

Chain order: wait for `s3-parity` → verify bpe s42 results → `sample_s4.sh`
→ S3 s43 (fatal on failure) → probe (non-fatal, optional) → `sample_s4b.sh`
→ `archive_scale_parity.sh`. Chain completed 15:32:43 EST Dec 27 (all stages
rc=0; 14 runs total: 6 S2 + 6 S3 + 2 probe).

**S3 seed-43 results (wall-clock, second seed; chain stage 3, 21:30 Dec 26 →
10:53 Dec 27, all rc=0).** Same step counts/warmups as seed 42.

| run | steps | s/step | wall (train) | peak GiB | FineWeb bpb | C4 bpb | suffix |
|-----|-------|--------|--------------|----------|-------------|--------|--------|
| pixel s43 | 1,505 | 9.85 | 4.12 h | 40.4 | 2.824 | 2.955 | 2.38% (15/629) |
| byte s43 | 560 | 26.72 | 4.16 h | 42.4 | 2.586 | 2.729 | 1.43% (9/629) |
| bpe s43 | 1,995 | 7.28 | 4.03 h | 42.4 | 2.559 | 2.738 | 0.00% (0/629) |

Two-seed wall-clock means (FineWeb / C4 / suffix): **pixel 2.791 / 2.927 /
2.46% (31/1258)**, **byte 2.588 / 2.732 / 1.27% (16/1258)**, **bpe 2.496 /
2.677 / 0.00% (0/1258)**. Seed spread (FineWeb): pixel 0.065, byte 0.003, bpe
0.127. The suffix inversion is now **two-seed consistent** (pixel 31 > byte 16
> bpe 0 of 1,258). On loss, bpe's two seeds straddle byte's value (s42 2.432 <
byte 2.588 < s43 2.559), so bpe-vs-byte at equal time is a statistical tie
despite bpe's nominally better mean; pixel is decisively last (0.20–0.29 bpb
behind, far exceeding any seed spread).

**Scaling probe (optional, GOAL S4; pixel arm, equal steps 2,000, seed 42,
warmup 100; chain stage 4, 10:53 → 14:57 Dec 27, both rc=0).** The 8B point
reuses s2-pixel-s42 (held-out metrics recovered via `--eval_only`; training
config identical). Param pins exact (deviation 0.0) via the `--intermediate`
override.

| size | params | s/step | wall | peak GiB | FineWeb bpb | C4 bpb | suffix |
|------|--------|--------|------|----------|-------------|--------|--------|
| 1B | 999,992,064 | 2.17 | 1.20 h | 6.2 | 2.624 | 2.781 | 4.45% (28/629) |
| 3.44B | 3,439,255,296 | 4.98 | 2.77 h | 20.4 | 2.559 | 2.712 | 4.77% (30/629) |
| 8B | 6,984,848,128 | 9.78 | 4.09 h | 40.4 | 2.604 | 2.748 | 4.29% (27/629) |

**Pixel loss is essentially flat from 1B to 8B at 2,000 steps** (2.624 /
2.559 / 2.604 FineWeb — max spread 0.065 bpb, non-monotonic, within the
seed-noise range seen elsewhere). At this step budget the 8B model cannot
leverage its extra capacity; the 3.44B model is nominally best. This is the
clearest evidence that every Stage-2 verdict is a *budget* verdict, not an
architecture verdict.

**Phase S4 — verdict (COMPLETE).**

*Steps-matched (S2, 2 seeds, 2,000 steps each; lower bpb is better):*

| arm | FineWeb bpb | C4 bpb | suffix | s/step |
|-----|-------------|--------|--------|--------|
| byte | **2.036** | **2.174** | **5.17%** | 25.7 |
| bpe | 2.314 | 2.478 | 0.08% | 7.2 |
| pixel | 2.598 | 2.742 | 3.82% | 9.6 |

Byte wins steps-matched on **both** loss and suffix; gaps (byte−bpe 0.28,
bpe−pixel 0.28, byte−pixel 0.56 bpb) are ~9–18× the S2 seed spread (≤0.031),
so the ranking is robust.

*Wall-clock-matched (S3, 2 seeds, ~4 h each):*

| arm | FineWeb bpb | C4 bpb | suffix | steps | s/step |
|-----|-------------|--------|--------|-------|--------|
| bpe | **2.496** | **2.677** | 0.00% | 1,995 | 7.2 |
| byte | 2.588 | 2.732 | 1.27% | 560 | 26.4 |
| pixel | 2.791 | 2.927 | **2.46%** | 1,505 | 9.8 |

At equal time bpe and byte are tied on loss (bpe's seed spread straddles
byte), and **pixel wins the suffix metric** (2.46% vs 1.27% vs 0.00%,
two-seed consistent) while remaining last on loss.

*Greedy generation samples (3 fixed prompts per arm, 96-byte continuations,
greedy; full JSONs archived per run).* Every arm degenerates into repetition
loops at this budget — no arm produces coherent text. Representative
continuations for the prompt "The theory of evolution by natural selection":
pixel → "the role of the record the server of the rest of the start to the
server of…"; byte → "the state of the state of the state of the state…"; bpe
→ "in and in and in and in and in…". BPE is the most collapsed (0% suffix,
pure token loops), byte repeats a single phrase, pixel produces varied but
still-degenerate bigrams. The suffix metric ranks the arms consistently with
these samples.

**Verdict: Pixel loses the dual-matched comparison at 8B.** On the primary
held-out-loss metric, Pixel is last in *both* fair comparisons — behind byte
by ~0.56 bpb at equal steps, and behind bpe/byte by ~0.20–0.29 bpb at equal
wall clock. Pixel's only win is greedy six-byte suffix consistency at wall
clock (2.46%, two-seed consistent), a secondary and noisy metric (629
windows); at equal steps byte's suffix is actually higher (5.17% vs 3.82%).
Per the GOAL, this negative verdict is the intended outcome: the measurement
is delivered straight, not tuned.

*On the "Pixel trains faster, so it could win" reading:* Pixel is ~2.7×
faster per step than **byte** (9.8 vs 26.4 s/step — 3 bytes packed per pixel
vs 3,072 tokens), but that speed did **not** convert into a loss win at
matched wall clock, and **BPE is faster than both** (7.2 s/step). Pixel is
"medium speed, worst loss"; BPE is "fastest speed, best (tied) loss". The
speed advantage is real only relative to byte and is not a quality argument.

*Limitations (confidence bounds).* (1) **Two seeds** per configuration —
enough to separate the large loss gaps, not enough to resolve sub-0.1 bpb
differences (bpe-vs-byte at wall clock is explicitly a tie). (2) **One corpus
slice** — ~952 MB recorded FineWeb subset, ≈0.05 epochs; every model is
badly undertrained, so this is a verdict at *this scale and budget*, not a
claim that pixel is fundamentally worse. (3) **One hardware platform** (DGX
Spark, GB10). (4) The probe's 8B point is eval-recovered (no training
results JSON), though its training config is identical to the others. (5) The
suffix metric is noisy at 629 windows; the wall-clock pixel win is consistent
across seeds but small in absolute terms (31 vs 16 vs 0).

README updated with the Stage-2 verdict (toy-scale results retained as
history). Checkpoints archived to `/mnt/nas18/model_build/checkpoints/
scale-parity/` (14 runs + README manifest, verified 15:32 EST Dec 27).

---

## 11. Cross-cutting concerns

- **CI / test running.** Add `python -m pytest -q` to the CI workflow (`.github/workflows/`).
  Do not make CI depend on the 8B config (too slow); keep the 8B test as an optional
  marker (`@pytest.mark.slow`).
- **Documentation.** Update `README.md` (new components, new CLI, new generation). Update
  `paper/pixel.tex` (new components, new results). Update `experiments/EXPERIMENT.md`.
- **Config management.** Every new component (vision encoder, projector, RoPE, RMSNorm,
  SwiGLU, GQA) must have a `PixelConfig` field and a `state_dict` entry. No hidden global
  state.
- **Testing strategy.** Every phase adds tests FIRST, then code. The test suite must stay
  green after every phase. No phase may break an existing test.
- **Legacy compatibility.** The legacy checkpoint loader must keep working (strict). New
  components (RoPE, GQA, SwiGLU) are additive; the legacy loader must not be forced to
  load them.

---

## 12. Risks & open questions

- **Risk: RGB packing may not reach parity with BPE/byte models.** The repo's paper shows
  RGB is worse than byte/BPE on the synthetic task. This is an open empirical question.
  The plan records the gap; it does not hide it.
- **Risk: 8B training on the DGX Spark is memory-intensive — full fp32 AdamW does NOT fit.**
  An 8B model with standard fp32 AdamW needs ~128 GB for state alone: bf16 weights (16 GB),
  bf16 gradients (16 GB), fp32 master weights (32 GB), fp32 optimizer moments m+v (64 GB).
  That exactly equals the 128 GB unified memory, leaving zero room for activations, the KV
  cache, or the OS. **The plan therefore does NOT use full fp32 AdamW.** Default optimizer:
  **8-bit AdamW (bitsandbytes)** — moments drop to ~16 GB, total state ~80 GB, leaving ~40 GB
  for activations under gradient checkpointing — or **Adafactor** (~64–80 GB total). The 64 GB
  variant is not feasible without offloading. The pixel architecture helps (fewer positions →
  less activation memory); that is measured in Phase 7, not assumed. The engineer must record
  the actual peak memory, the optimizer used, and the batch size.
- **Risk: Conditional R→G→B factorization adds complexity.** It is the repo's innovation
  and works well for generation, but it is a different factorization. The plan keeps it;
  an ablation against independent channel prediction is a follow-up.
- **Risk: Vision encoder is not tokenizer-free.** It is a standard component. The plan
  acknowledges this.
- **Open question: Should the model keep the conditional factorization, or switch to
  independent channel prediction?** The plan keeps conditional; an ablation is a follow-up.
- **Open question: RoPE vs. learned position embeddings.** The plan uses RoPE (standard,
  long-context). An ablation is a follow-up.
- **Open question: What's the right vision encoder?** The plan uses a standard ViT. An
  ablation is a follow-up.
- **Open question: What's the right data source?** RESOLVED as of 2026-12-22 (§2.5.8):
  FineWeb-Edu (4.1 TB) for pre-training and UltraChat 200k (1.5 GB) for instruction are on
  the NAS; RedPajama is dropped (scripts only); the COYO-700M subsample is the only
  remaining download (Stage B). The engineer picks the exact subset and size; the plan does
  not prescribe a size.

---

## 12.5 Training on the DGX Spark

The engineer must execute a real training run on the DGX Spark and record the results. This
is not a smoke test — it is the proof that the pixel architecture works at 8B scale.

### 12.5.0 Environment setup (do this first)

The DGX Spark runs DGX OS (Ubuntu-based, aarch64). The dev Mac is an orchestrator only — it
does NOT train. Set up the Spark before any training:

1. Verify the GPU and CUDA: `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`.
2. Install a CUDA-enabled PyTorch build for aarch64 (the DGX OS image ships one; confirm the
   version and record it). Do not assume the Mac's torch build works here.
3. Install the project: `pip install -e .` plus the `train` extra (`accelerate`, `datasets`,
   `bitsandbytes` for 8-bit AdamW, `wandb` optional).
4. Pin and record versions: `torch`, `transformers`, `accelerate`, `datasets`, `bitsandbytes`.
   The `transformers` version must support `AutoModelForCausalLM` registration and the
   `chat_template` field used in Phase 5.
5. Mount the NAS on the Spark and verify read throughput (the data lives on the NAS, not the
   Spark's local NVMe). The NAS is `smb://192.168.0.115/18TB` (share `18TB`, user
   `shareuser`); the data is under `model_build/datasets/`. On DGX OS (Ubuntu-based):
   `sudo apt install cifs-utils`, put the credentials in `/etc/nas-credentials` (chmod 600,
   never committed), then
   `sudo mount -t cifs //192.168.0.115/18TB /mnt/nas18 -o credentials=/etc/nas-credentials,uid=$(id -u)`.
   If NAS reads are the bottleneck, stage the active subsample to the Spark's local NVMe
   before the run.
6. Run `python -m pytest -q` on the Spark to confirm the suite is green there too (the Mac
   and the Spark may have different torch builds; a green suite on both is the gate).

Record the exact `torch` / `transformers` / `accelerate` versions and the NAS mount point in
this doc before starting the training run.

### 12.5.1 Hardware

- **NVIDIA DGX Spark (GB10)** — 20-core Arm CPU (10× Cortex-X925 + 10× Cortex-A725), Blackwell
  GPU (6,144 CUDA cores), **128 GB unified LPDDR5x memory** (or 64 GB in the lower-cost
  variant) at 273 GB/s, ConnectX-7 200GbE networking.
- **Not** the dual 7900 XTX cards or the Strix Halo — the DGX Spark is the target hardware
  for this plan. (The other machines are alternative targets if the DGX Spark is
  unavailable.)

### 12.5.2 Training budget

- **Model**: 8B parameters (config from Phase 6 — hidden=4096, layers=32, heads=32,
  kv_heads=8, intermediate=14336, max_position_embeddings=16384, RoPE, RMSNorm, SwiGLU,
  GQA, conditional R→G→B factorization, tokenizer-free RGB packing).
- **Precision**: bf16 (the DGX Spark has Blackwell Tensor Cores; bf16 is native). Do NOT
  use fp32 — the memory budget does not allow it.
- **Batch size**: 1–4 (the 128 GB budget is tight; gradient checkpointing is mandatory).
- **Gradient accumulation**: 4–16 (to reach an effective batch of ~16–64).
- **Optimizer**: **8-bit AdamW (bitsandbytes)** — lr=3e-4, weight_decay=0.01, cosine schedule
  + warmup. Do NOT use full fp32 AdamW: its state alone (~128 GB) fills the unified memory
  with no room for activations (see the memory risk in Section 12). Adafactor is the fallback.
- **block_size**: 2048–4096 positions per window (must be ≤ `max_position_embeddings`=16384).
  Each position = 3 bytes, so 4096 positions = 12,288 bytes per window.
- **Steps**: 1000–5000 for the proof-of-concept run (not a full pre-training run).
- **Checkpoint storage**: a weights-only bf16 checkpoint is ~16 GB; a full training checkpoint
  (weights + optimizer state) is ~64 GB. Keep the last 2–3 checkpoints on the Spark's local
  NVMe (1–4 TB) and archive the final one to the NAS. Budget ~200 GB for checkpoints.
- **Sanity gate**: the initial loss is ~ln(256) ≈ 5.55 per byte (3 channels × 256 logits,
  near-uniform at init). The training loss must drop below ~5.0 within the first ~100 steps.
  If it does not, the run is broken (bad LR, bad data, or a bug) — stop and debug before
  spending more wall-clock.
- **Memory**: record the peak memory (via `torch.cuda.max_memory_allocated` or `psutil`).
  If 128 GB is insufficient, use the 64 GB variant with offloading (ZeRO-Offload / FSDP).

### 12.5.3 What the pixel architecture buys

- **Fewer positions**: 3 bytes → 1 position. A 1M-byte corpus becomes ~333k positions.
- **Less attention FLOPs**: O(L²) with L = byte_length / 3, so ~9× fewer attention FLOPs
  per byte than a byte-level model.
- **Less activation memory**: ~3× fewer positions → ~3× less activation memory per byte.
- **Less compute in the head**: 3×256 output units (not a 128k BPE vocab).
- **Measured, not assumed**: the engineer reports the actual bytes/sec and the actual peak
  memory in Phase 7.
- **Honest caveat**: the ~9x speedup is against a *byte-level* model. Against a *BPE*
  reference (the Qwen/Gemma style), the token sequence is shorter per byte, so the Pixel
  model may not be faster — it may actually be slower on attention. Phase 7 measures this
  against the matched-budget reference; the speed claim is never asserted, only measured.

### 12.5.4 What the pixel architecture does NOT buy

- **Fewer parameters**: the 8B model still has ~8B parameters. The speedup is in the
  forward/backward compute, not the parameter count.
- **A free lunch**: the model must predict 3 bytes per position (3 heads), so the
  conditional factorization adds complexity. The byte/BPE models may still be more
  accurate per-parameter on the same data — that is the open empirical question.
- **A specific leaderboard rank**: the plan does not promise one.

### 12.5.5 What to record

The engineer records, in this doc, after the training run:

- Step count and wall-clock time.
- Train loss trajectory (and held-out loss at the end).
- Throughput (bytes/sec).
- Peak memory (GB).
- Generation quality (qualitative): does the model generate decodable UTF-8 from text+images?
- Any gaps vs. a matched-budget reference (Phase 7).

### 12.5.6 Training stages

The POC run has up to three stages. Stage A is mandatory; B and C are required to satisfy the
"consumes text and images" and "performs like Qwen/Gemma" acceptance criteria (Section 1).
The plan previously listed Tulu 3 and COYO as data sources but never trained on them — this
closes that gap.

- **Stage A — Text pre-training (mandatory).** Train on FineWeb-Edu from the NAS (4.1 TB
  full, or the `sample/10BT`–`350BT` subsets for fast iteration — §2.5.8). 1000–5000 steps.
  This is the core run.
- **Stage B — Image-text alignment (recommended).** Freeze the text backbone; train the ViT
  encoder + projector on a COYO-700M subsample (image → caption). A few hundred steps.
  **COYO is NOT on the NAS yet — download the subsample first (§2.5.7).** This is what makes
  the model actually consume images, not just structurally accept them. If skipped, the
  multimodal path is validated structurally (Phase 3/5 tests) but never trained on real
  image-text data — record that the model is text-only in practice.
- **Stage C — Instruction SFT.** Train on UltraChat 200k from the NAS (1.5 GB, complete —
  §2.5.8). A few hundred to a few thousand steps. This is what makes the model "performs like Qwen/Gemma"
  in behavior (follows instructions, chat-formatted output), not just in architecture.

Record which stages were executed, the step count for each, and the loss trajectory for each
in this doc.

---

## 13. Junior engineer checklist

1. Read this doc. Confirm the mission. Confirm the hardware (DGX Spark / GB10, 128 GB unified
   memory). Confirm the data sources (Section 2.5).
2. Verify the data on the NAS (already downloaded — §2.5.8): mount `smb://192.168.0.115/18TB`
   and confirm `model_build/datasets/fineweb-edu/data/` (4.1 TB, 110 snapshots) and
   `model_build/datasets/ultrachat_200k/` (1.5 GB) are present and readable. Do NOT
   re-download FineWeb-Edu or UltraChat. Do NOT use `RedPajama-Data-1T` (scripts only, no
   data). If you will run Stage B (multimodal), download the COYO-700M subsample first
   (~25–50 GB; command in §2.5.7); otherwise record that the POC is text-only. Record the
   exact subsample and train/val split in this doc.
3. Run `python -m pytest -q`. Confirm the suite is green. Do not start Phase 1 until this is
   green.
4. Work through phases 0 → 7 **in order**. Do not skip phases. Do not start a phase until
   the previous phase is green.
5. For each phase:
   - Write the tests FIRST (in `tests/`). Do not change production code yet.
   - Implement the code (in `pixel/`, `examples/`).
   - Run `python -m pytest -q`. Fix failures. Do not move on until green.
   - Record the results in this doc (parameter count, throughput, loss).
6. When all phases are green, execute a real training run on the DGX Spark:
   - Train the 8B model for a documented number of steps (e.g. 1000–5000) on the recorded
     data source. Do not train for a full epoch on the full corpus — this is a proof of
     concept, not a production run.
   - Report: step count, loss trajectory (train and held-out), throughput (bytes/sec),
     wall-clock time, memory usage (peak), and generation quality (qualitative).
   - Save the checkpoint and record the checkpoint path.
7. Do the final acceptance pass:
   - `python -m pytest -q` — all tests green.
   - `AutoModelForCausalLM.from_pretrained(checkpoint)` — loads.
   - `generate` — works with text only AND with text + images.
   - Throughput is measured and recorded.
   - Held-out loss is measured and recorded.
   - The training run is recorded in this doc (steps, loss, throughput, wall-clock, memory).
8. Report the final state to the user: parameter count, memory usage, throughput, loss,
   generation quality, and any gaps vs. a matched-budget reference.

---

## 14. What this plan does NOT do

- Does not build the model.
- Does not promise a leaderboard rank.
- Does not choose a specific reference model for parity.
- Does not choose a specific vision encoder.
- Does not choose a specific data corpus size.
- Does not choose a specific step count for the training run.

These are decisions the user and the junior engineer make together, with the plan as the
guide. The hardware (DGX Spark / GB10), the data sources (Section 2.5), the 8B config, and
the training run are all defined here; the specific numbers are recorded in this doc as the
engineer works.
