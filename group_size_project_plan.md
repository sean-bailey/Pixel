# Group-Size & Budget Parity Plan (Stage 3)

Status: EXECUTION — restarted 2027-01-02T08:48 EST as a merged 1-epoch sweep
(7 arms × 38,744 steps, C4 enabled; see §5 rev 2). The prior two-phase 0.31-epoch
results are a superseded first pass (preserved in §9 phases A/B). Engineering
complete (§4.1–4.6; Stage-3 tests green on Mac and Spark).
Supersedes: nothing; `full_parity_project_plan.md` §1–§10 (Stage 1–2) stays as the
historical record. This plan answers two critiques of the Stage-2 verdict raised by
Aris Lazaridis and tests whether the pixel factorization has a better group size
than G=3 before any 8B commitment.

Origin (Slack, Dec 27–28):

1. **Group size.** Stage 2 pinned G=3 to compare 1:1 with the published pixel method.
   A conventional tokenizer carries ~4 characters per token in English. G=4/6/8 may
   suit web text better; G=12 (= 3×4) is "familiar with both the RGB pixel size and
   the English text's usual tokens."
2. **Budget.** Stage 2 trained ~0.05 epochs. BPE and byte may slow down later while
   pixel catches up — the equal-steps and wall-clock verdicts may be budget verdicts,
   not architecture verdicts.
3. **Scale.** The 1B→8B probe showed flat pixel loss at 2,000 steps, so the sweep
   runs at 1B, not 8B.

Reference: Meta's Byte Latent Transformer (arxiv 2412.09871) — entropy-adaptive
patch sizes. **Out of scope here** (Stage 4 candidate; see §8).

---

## 1. Questions under test

- **Q1 (group size):** at matched bytes seen, does any G ∈ {4, 6, 8, 12} beat G=3 on
  held-out bits/byte? Does the s/step ranking shift with G?
- **Q2 (catch-up):** over a 6× longer budget (12,000 steps), does the pixel loss gap
  vs byte/BPE narrow, hold, or widen? This is Aris's "pixel might catch up" claim,
  measured as trajectories, not a single endpoint.
- **Q3 (scale gate, conditional):** if a G≠3 wins Q1 by more than the noise margin,
  does it hold at 8B against the recorded Stage-2 G=3 number (2.604 bpb)?

A negative result on every question is a successful outcome. The deliverable is the
defensible measurement.

## 2. Invariants (carried from Stage 2, non-negotiable)

- Identical held-out byte streams for every arm and every G (recorded FineWeb slice;
  C4 optional secondary).
- Bits/byte normalization by **original bytes**; BPE loss hand-enforced by original
  bytes (the latin-1 bijection path stays).
- Decoded output feeds suffix metrics; no tokenizer artifact ships for pixel arms.
- Parameter pin: every arm within ±0.5% of its declared target (1B target:
  999,992,064; each pixel-G solves its own intermediate via `--intermediate` pin).
- `bytes_per_step = batch_size × grad_accum × block_bytes` is arm- and G-independent
  (24,576 B/step at batch 2 × accum 4 × 3072-byte window). **Step-matched = equal
  bytes seen**, which is what makes the G-sweep a controlled experiment.
- No training on the Mac; Spark is the only training machine; Mac orchestrates only.
- Test-first every phase: pytest green on Mac AND Spark before any run.
- Legacy migration tests keep passing; the G=3 path stays bit-identical.
- Watchdog + memory floor on every run; record commands, seeds, timestamps, results
  in §9. Budget cap lifted; record actual Spark time honestly.
- Never commit credentials or GOAL.md; no RedPajama; no dataset redownloads.

## 3. Design constants

| constant | value | note |
|---|---|---|
| backbone | hidden 2048, layers 16, heads 16, kv 8 | 1B probe config (Stage-2 probe) |
| param target | 999,992,064 | per-arm solved intermediate, ±0.5% pin |
| window | 3072 bytes | divisible by 3, 4, 6, 8, 12 |
| bytes/step | 24,576 | batch 2 × accum 4 × 3072 |
| seq positions | 3072 / G | G=3→1024, 4→768, 6→512, 8→384, 12→256 |
| Phase A steps | 2,000 | matches probe budget; 49.15 MB seen |
| Phase B steps | 12,000 | 6× probe; 294.9 MB seen |
| seeds | 42 primary; 43 for close calls | replicate only if Δ < 0.02 bpb |
| arms | pixel-G3/4/6/8/12, byte, bpe-32k | 7 arms in Phase A |

The tradeoff under test, stated plainly: **G controls the computation grid.** Larger
G packs more bytes per forward position → shorter sequences → cheaper attention →
faster steps, but each position must predict more bytes through the conditional
chain. Smaller G gives finer-grained context. BPE's ~4 chars/token is a *linguistic
prior* learned from corpus merges; pixel-G4 mimics that density without a vocabulary.
Q1 asks whether the geometric effect beats the loss of linguistic alignment.

## 4. Engineering work items (test-first, each gated on pytest green)

### 4.1 Config generalization — `pixel/configuration_pixel.py`
- Replace `channels != 3 → ValueError` with `channels >= 1` validation; default 3.
- Update the closed-form param count for G channels: input projection `3*h → G*h`,
  channel heads `3*(256h+256) → G*(256h+256)`, conditional embeddings
  `2*256h → (G-1)*256h`.
- Tests: config rejects G=0; G=3 default unchanged; param count matches model
  instantiation for G ∈ {3, 4, 6, 8, 12}.

### 4.2 Model generalization — `pixel/modeling_pixel.py`
- `channel_heads`: `range(3)` → `range(G)`.
- Conditional chain: `condition_r`/`condition_g` → `condition_1 … condition_{G-1}`
  (channel c conditions on channel c−1). **G=3 keeps the legacy semantics exactly**;
  write a strict key migration (`condition_r`→`condition_1`, `condition_g`→
  `condition_2`) so existing G=3 checkpoints load, consistent with the repo's
  strict-migration rule.
- `_channel_logits`: loop the chain instead of the hardcoded red/green/blue path.
- Loss: shift convention scales by G (score every byte after the first group).
- `generate_pixels`: generalize the per-channel sampling loop to G channels.
- Tests: forward/loss equivalence for G=3 against the pre-change code on a fixed
  seed (bit-identical regression); conditional-chain correctness for G=4 (channel 2
  conditions on channel 1, etc.); legacy checkpoint migration loads and reproduces
  the old loss; generation round-trip for each G.

### 4.3 Packing & datasets — `experiments/scale_parity.py`
- `ByteWindowDataset`: relax `block_bytes % 3` to `block_bytes % G`; window bytes
  `view(-1, G)`; `window_bytes()` returns the same byte span for every arm.
- `max_seq_len = block_bytes // G` for pixel arms.
- `pixel_param_count(intermediate, channels=3, …)` in the harness mirrors §4.1.
- `pixel/encoding.py` and `pixel/data.py` stay untouched at G=3 (repo core); the
  G-aware packing lives in the harness only.
- Tests: byte-exact round-trip for G ∈ {3, 4, 6, 8, 12} incl. padding trim;
  divisibility error for `block_bytes % G != 0`; identical windows across arms for
  a fixed stream; harness smoke train at toy scale for every G.

### 4.4 Metrics generalization — `experiments/scale_parity.py`
- `heldout_bits_per_byte`: pixel scored bytes `(seq − 1) × G × rows`.
- `suffix_accuracy`: pixel generates `ceil(6 / G)` pixels, decodes, compares the
  first 6 bytes (G=8 → one 8-byte pixel, first 6 compared). Byte/BPE arms unchanged.
- `sample_generations`: reshape `(1, −1, G)`; `max_new_pixels = ceil(max_new_bytes / G)`.
- Tests: scored-byte counts per G; suffix comparison for G=8; sample decode exact.

### 4.5 Trajectory eval (Q2 only) — `experiments/scale_parity.py`
- Add an optional mid-training held-out eval callback: every `--eval_every` steps,
  score a fixed subset of held-out windows (e.g. 256) and append
  `{step, bpb}` to `trajectory.jsonl`. Train loss already logs every 10 steps.
- Tests: callback fires at the right steps; trajectory file is append-only and
  resumable; eval subset is identical across arms.

### 4.6 Harness CLI
- `--group-size G` (default 3) selects the pixel variant; `--eval_every N` (default
  0 = off); everything else (`--intermediate`, `--sample`, `--steps`, `--seed`)
  unchanged. Results JSON gains `group_size` and `trajectory` fields.

## 5. Experiment matrix

> **Rev 2 (2027-01-02) — merged 1-epoch sweep (current design).** The two-phase
> design below (Phase A 7×2,000 + Phase B 4×12,000 ≈ 0.31 epochs) was run once and
> its results wiped from Spark; that first pass is preserved in the §9 log (phases
> A/B) and `experiments/stage3/`. At 1 full epoch, Phase A and Phase B would re-run
> the same four arms identically, so the study was merged: **all 7 arms × 1 full
> epoch (38,744 steps = ceil(309,951 windows ÷ 8 per step)), seed 42, 1B, trajectory
> eval every 2,000 steps on every arm, C4 secondary metric enabled (hard req).** One
> sweep answers both critiques — Q1 group size (final FineWeb bpb per G at 1 epoch,
> Gate A / pick_winner post-hoc) and Q2 budget (catch-up trajectories for all 7 arms).
> Estimated ~6.1 days on Spark; new §9 rows are tagged phase 'E1'. The Phase A/B/C
> text below is retained as the superseded first-pass design.

### Phase A — group-size sweep (steps-matched, 1B)
7 runs × 2,000 steps, seed 42: pixel-G3, pixel-G4, pixel-G6, pixel-G8, pixel-G12,
byte, bpe-32k. Each sees 49.15 MB. Record: held-out bpb (FineWeb + C4), suffix,
s/step, peak memory, param pin. Replicate seed 43 only for arms within 0.02 bpb of
the leader. Estimated wall clock: ~12–15 h total on Spark (pixel 1B ≈ 2.17 s/step;
byte/bpe at 1B measured in-run).

**Gate A:** if no G beats G3 by > 0.02 bpb, Q1 is answered "G=3 stands" and Phase C
is skipped. Otherwise identify the winning G.

### Phase B — catch-up trajectories (1B, 12,000 steps)
4 runs × 12,000 steps, seed 42: pixel-G3, winning-G (tie-break → G4), byte, bpe.
Each sees 294.9 MB. Mid-training held-out bpb every 2,000 steps + final full suite
(bpb, suffix, samples). Estimated wall clock: ~36–40 h total.

**Verdict criteria (recorded, not pre-judged):**
- *Catch-up confirmed* if pixel's gap to the best baseline shrinks monotonically
  across the trajectory or crosses at any recorded point.
- *Gap holds* if the gap is roughly constant across steps.
- *Gap widens* if it grows.
- Report the crossing point or "no crossing within 12,000 steps" honestly.

### Phase C — 8B confirmation (gated, optional)
Only if Gate A finds a G≠3 winner: winning-G and G3 at 8B, 2,000 steps, seed 42,
compared against the recorded Stage-2 8B G3 number (2.604 bpb). ~4–5 h per run.

## 6. Metrics & reporting

- Primary: held-out bpb on FineWeb (original-byte normalization), then C4.
- Secondary: greedy suffix accuracy (noted as noisy at 629 windows), s/step,
  bytes/second, peak memory.
- Trajectory plots (bpb vs step, all arms overlaid) for Phase B — the catch-up
  evidence is the curve shape, not the endpoint.
- Samples (greedy continuations) retained for the report, with the standing caveat
  that sub-epoch models degenerate into repetition loops.

## 7. Spark execution protocol

- Scripts written locally and scp'd (inline heredocs over ssh break on zsh
  apostrophes/parens). `systemd-run --user --unit=<name>` for detached jobs;
  `systemctl --user reset-failed <unit>` before reusing a failed unit name.
- `~/pixel-venv`, `~/Pixel`, `PYTHONPATH=.`; watchdog + memory floor on every run.
- Per-run dirs under `~/pixel-runs/group-size/`: results/eval/sample JSONs,
  trajectory.jsonl, chain logs. NAS archive to
  `/mnt/nas18/model_build/checkpoints/group-size/` with a manifest README.
- Every command, seed, timestamp, and result recorded in §9 as it lands.

## 8. Out of scope (Stage 4 candidates)

- **BLT-style adaptive patching** (entropy-based dynamic patch sizes, per-patch
  compute allocation). New architecture, new code path; the fixed-G sweep is the
  prerequisite that tells us whether granularity matters at all. If Q1 shows G
  matters, adaptive G is the logical next experiment.
- **Mixed-G models** (3 bytes for RGB applications + 4 for text, per Aris). G=12 in
  the sweep partially covers the "familiar with both" hypothesis; a true mixed-G
  model needs a routing decision per sequence and is deferred.
- **8B sweeps.** 1B first; 8B only as the Phase C gate.
- **Security-corpus slices.** Separate experiment on the existing harness (the
  cybersecurity hypothesis from the Stage-2 debrief); orthogonal to G.

## 9. Results log (filled as runs land)

> Phase A/B rows are the superseded 0.31-epoch first pass (kept for the record).
> Phase 'E1' rows are the current merged 1-epoch sweep (38,744 steps/arm, C4
> enabled), recorded by the monitor as arms land.

| phase | run | arm | G | seed | steps | params | bpb FW | bpb C4 | suffix | s/step | started | rc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | pixel-g3 | pixel | 3 | 42 | 2000 | 999,992,064 | 2.634 | — | 0.00% | 2.14 | Dec 31 10:56 | 0 |
| A | pixel-g4 | pixel | 4 | 42 | 2000 | 999,961,600 | 2.914 | — | 0.00% | 1.28 | Dec 31 12:08 | 0 |
| A | pixel-g6 | pixel | 6 | 42 | 2000 | 999,998,976 | 3.236 | — | 0.00% | 1.18 | Dec 31 14:04 | 0 |
| A | pixel-g8 | pixel | 8 | 42 | 2000 | 1,000,036,352 | 3.338 | — | 0.00% | 0.76 | Dec 31 14:44 | 0 |
| A | pixel-g12 | pixel | 12 | 42 | 2000 | 1,000,012,800 | 3.463 | — | 0.00% | 0.73 | Dec 31 15:09 | 0 |
| A | byte | byte | 1 | 42 | 2000 | 999,983,104 | 1.620 | — | 13.20% | 6.44 | Dec 31 15:34 | 0 |
| A | bpe | bpe | 1 | 42 | 2000 | 999,950,336 | 2.176 | — | 0.16% | 1.15 | Dec 31 19:16 | 0 |
| B | pb-pixel-g3 | pixel | 3 | 42 | 12000 | 999,992,064 | 2.062 | — | 0.00% | 2.10 | Dec 31 19:57 | 0 |
| B | pb-pixel-g4 | pixel | 4 | 42 | 12000 | 999,961,600 | 2.306 | — | 0.00% | 1.25 | Jan 1 02:58 | 0 |
| B | pb-byte | byte | 1 | 42 | 12000 | 999,983,104 | 1.343 | — | 19.08% | 6.41 | Jan 1 07:10 | 0 |
| B | pb-bpe | bpe | 1 | 42 | 12000 | 999,950,336 | 1.625 | — | 1.75% | 1.11 | Jan 2 04:39 | 0 |

### 9.1 Launch log

Launch #1 — 2026-12-30T23:53:26 EST via `systemd-run --user --unit=pixel-s3-full`.
pixel-g3 started (intermediate=8097, params=999,992,064, pin deviation 0.0,
~2.1 s/step) but the process died ~23:58 EST with no recorded cause: no OOM
record, no traceback, no systemd exit event (SIGKILL-class signature; the
9,020-byte log freeze is a stderr block-buffer artifact, not the death time).
Spark subsequently hard-reset twice on Dec 31 (07:42, 08:09 EST — `last -x`
shows no clean shutdown; PCIe AER correctable errors on the NVIDIA device at
boot). No results JSON was written; the chain is fully resumable. Root cause
of the 23:58 death remains UNRESOLVED — machine-level event suspected.

Launch #2 — 2026-12-31T10:56:27 EST, same unit name (unit was "could not be
found" after the reboots, so a direct relaunch; no reset-failed needed).
Pre-relaunch fixes deployed: (a) `pick_winner.py` patched to the `pixel-g{g}`
directory contract (was `-s42`), re-validated on Spark by 7/7 synthetic
Gate-A scenarios (clear winner, G3-dominant, G4 tie-break, non-G4 tie,
hairline 0.021 pass, hairline 0.019 fail, missing-result abort); (b) preflight
green — repo clean at 63594e0, data 951.9 MB train / 967 KB val, bpe-32k
tokenizer intact, 118 GiB RAM free, GPU idle, 1.1 TB disk free.
C4 metric DISABLED at launch (NAS `/mnt/nas18` still offline after reboots);
runs use FineWeb val + suffix only. Seed 42, Phase A 7 arms x 2,000 steps,
1B config (hidden 2048 / layers 16 / heads 16 / kv 8), per-arm intermediates:
pixel-G3->8097, G4->8086, G6->8065, G8->8044, G12->8001, byte->8113, bpe->6790.
First telemetry: pixel-g3 at 2.09-2.24 s/it, GPU 95%.

Launch #3 — 2026-12-31T14:04:22 EST, same unit name (unit "could not be found"
after the reboot; direct relaunch, no reset-failed needed). Cause of death:
Spark hard-rebooted at 12:53 EST (`last -x`: boot Thu Dec 31 12:53; uptime 1:04
at 13:58 — third reboot of the day after the 07:42 crash and 08:09 boot), 40
seconds after `START pixel-g6` at 12:52:20, killing the chain mid-Phase-A. No
training process survived; GPU idle; g6 directory empty; nothing lost beyond
the aborted g6 attempt (no results JSON had been written). Preflight green
before relaunch: 1.1 TB disk free, train 951,861,960 B / val 966,975 B,
bpe-32k tokenizer intact. Chain skipped pixel-g3 and pixel-g4 (results
present) and resumed at pixel-g6 (inter=8065). Completed arms so far:
pixel-g3 (2.634 bpb FW), pixel-g4 (2.914 bpb FW).

### 9.2 Phase C 8B pin table (pre-solved 2026-12-31, Mac)

Target = the Stage-2 8B GOAL config: hidden 4096 / layers 32 / heads 32 / kv 8 /
intermediate 14336 = **6,984,848,128 params** (pixel G=3) — the exact model that
produced the recorded 2.604 bpb, so Phase C compares against a true like-for-like
anchor. Solver `solve_stage3_pins_8b.py` (Mac, repo closed-form counters); slope
393,216 params per intermediate unit (layers x 3 x hidden; G- and vocab-independent).

| arm | G | intermediate | params | dev % | within ±0.5% |
|---|---|---|---|---|---|
| pixel-G3 | 3 | 14,336 | 6,984,848,128 | +0.000% | Y |
| pixel-G4 | 4 | 14,331 | 6,984,983,552 | +0.002% | Y |
| pixel-G6 | 6 | 14,320 | 6,984,861,184 | +0.000% | Y |
| pixel-G8 | 8 | 14,309 | 6,984,738,816 | -0.002% | Y |
| pixel-G12 | 12 | 14,288 | 6,984,887,296 | +0.001% | Y |
| byte (vocab 256) | — | 14,344 | 6,984,830,976 | -0.000% | Y |
| bpe-32k (vocab 32000) | — | 13,683 | 6,984,962,048 | +0.002% | Y |

Anchor check: pixel G=3 @ 14336 reproduces 6,984,848,128 exactly (delta 0).
Phase C uses only winning-G + G3 (§5), so two pins suffice; the full table is
pre-solved so the winning arm's pin is ready the moment Gate A fires.

### 9.3 Gate A verdict (2026-12-31 19:57 EST)

`gate_a.json` written by the chain after bpe landed: `winning_g = 4`
(2.914 bpb — best of {4, 6, 8, 12}, but still 0.281 bpb WORSE than G3's
2.634), `gate_margin = 0.02`, `tie_eps = 0.002`, **`gate_a_pass = false`**,
`phase_c = skip`, Q1 = "G=3 stands". No G beats G3 by >0.02 bpb at
steps-matched 1B / 2,000 steps, so Phase C (8B confirmation) is skipped;
Phase B (catch-up trajectories, 4 arms x 12,000 steps, eval every 2,000)
runs unconditionally — started 19:57:01 EST with pb-pixel-g3.

## 10. Risks & mitigations

1. **Conditional-chain generalization breaks G=3 equivalence.** Mitigation: §4.2
   bit-identical regression test before any run; legacy migration test.
2. **Larger G speeds steps but starves context** (G=12 → 256 positions per window).
   This is the effect under test, not a bug — but note it when reading s/step:
   faster steps at G=12 are partly "fewer positions," not "more throughput."
3. **Phase B data exhaustion.** 294.9 MB seen vs slice size — if the slice is
   smaller than the bytes seen, the trainer repeats data; record effective epochs
   honestly in §9 (the standing "0.05 epochs" caveat applies to Stage 2; Phase B
   must state its own epoch count).
4. **Mid-training eval slows runs.** Eval subset capped at 256 windows; measured
   overhead recorded per run.
5. **Spark availability.** Same preflight as Stage 2 (GPU free, NAS mounted,
   venv intact, NVMe space); chain scripts resume from the last completed run.
