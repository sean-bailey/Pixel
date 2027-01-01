# Stage 3 Report — Group-Size Generalization: Does Pixel's Patch Granularity Matter?

**Status: DRAFT — Phase A complete; Phase B 2/4 arms landed (pixel-G3, pixel-G4). pb-byte in flight (~5%, ETA Jan 2 04:27 EST), pb-bpe queued. Pixel-internal catch-up verdict is FINAL (§5.1); pixel-vs-baseline verdict completes when byte/BPE land (§5.2).**
**Plan of record:** `group_size_project_plan.md` (§6 reporting spec, §9 results log).
**Question (Aris Lazaridis's critique):** Pixel's fixed RGB patch (G=3) was tuned for images. Does a different patch granularity (G ∈ {4, 6, 8, 12}) close Pixel's held-out loss gap to byte/BPE baselines on text — and does Pixel catch up with more training steps?

---

## 1. Experimental design

- **Phase A (steps-matched sweep):** 7 arms at 1B params, 2,000 steps, seed 42, bytes/step pinned at 24,576 for every arm (G-independent). Arms: pixel-G3/G4/G6/G8/G12, byte (vocab 256), BPE (vocab 32,000). All arms within ±0.005% of the 1B target via per-G solved `--intermediate` pins (plan §9.2).
- **Gate A:** any G≠3 must beat G3 by > 0.02 bpb to trigger Phase C (8B confirmation). Otherwise Phase C is skipped.
- **Phase B (catch-up trajectories, unconditional):** 4 arms × 12,000 steps (pixel-G3, pixel-G4, byte, BPE), mid-training held-out eval every 2,000 steps (`trajectory.jsonl`). 12,000 × 24,576 B = 294.9 MB seen vs 951.9 MB slice → **~0.31 epochs, no repetition** (recorded honestly).
- **Normalization:** all losses are bits-per-byte over original bytes (BPE loss hand-enforced to original-byte normalization). Identical held-out byte streams across arms.

## 2. Phase A results (steps-matched, 2,000 steps, seed 42)

| arm | G | params | FineWeb bpb | suffix | s/step | bytes/s | peak mem (GiB) |
|---|---|---|---|---|---|---|---|
| byte | 1 | 999,983,104 | **1.620** | 13.20% | 6.44 | 3,816 | 6.98 |
| bpe | 1 | 999,950,336 | 2.176 | 0.16% | 1.15 | 21,321 | 7.90 |
| pixel-g3 | 3 | 999,992,064 | 2.634 | 0.00% | 2.14 | 11,483 | 6.16 |
| pixel-g4 | 4 | 999,961,600 | 2.914 | 0.00% | 1.28 | 19,154 | 6.07 |
| pixel-g6 | 6 | 999,998,976 | 3.236 | 0.00% | 1.18 | 20,842 | 5.99 |
| pixel-g8 | 8 | 1,000,036,352 | 3.338 | 0.00% | 0.76 | 32,297 | 5.97 |
| pixel-g12 | 12 | 1,000,012,800 | 3.463 | 0.00% | 0.73 | 33,725 | 5.94 |

Plot: `experiments/stage3/phaseA_bpb.png`. Raw JSONs: `experiments/stage3/<arm>/scale_parity_results.json`.

**Reading (Phase A):**
1. **Monotonic degradation with G at fixed steps.** Larger G is faster per step (0.73–1.28 s/step vs 2.14 for G3) but strictly worse in bpb (2.914 → 3.463). Speed and quality trade off monotonically; no interior optimum.
2. **Pixel trails both baselines at 2,000 steps** regardless of G: best pixel arm (G3, 2.634) is 1.014 bpb behind byte and 0.458 behind BPE.
3. **Suffix metric inverts the speed picture:** byte 13.20% ≫ bpe 0.16% ≫ all pixel arms 0.00% (noisy at 629 windows; sub-epoch degeneration caveat applies).
4. **Honest deviation note:** byte ran at 6.44 s/step and BPE at 1.15 s/step vs Stage-2 estimates of 26.4 / 7.2 — actuals ~4–6× faster than estimated; recorded as measured.

## 3. Gate A verdict (FINAL — recorded `gate_a.json`, plan §9.3)

```json
{
  "fineweb_bpb": {"3": 2.6337, "4": 2.9142, "6": 3.2360, "8": 3.3375, "12": 3.4631},
  "winning_g": 4, "winning_g_bpb": 2.9142, "gate_margin": 0.02, "tie_eps": 0.002,
  "gate_a_pass": false, "phase_c": "skip", "q1": "G=3 stands"
}
```

- **Q1 answer: G=3 stands.** G=4 is the best of the alternatives but is 0.281 bpb *worse* than G3 — no alternative beats G3 by the 0.02 bpb gate margin.
- **Phase C (8B confirmation) skipped** per the gate rule. The 8B pin table (plan §9.2) is recorded but moot.
- **Phase B runs unconditionally** with arms pixel-G3, pixel-G4 (winner by tie-break rule), byte, BPE.

## 4. Phase B results (2/4 landed)

| arm | steps | FineWeb bpb (final) | suffix | s/step | peak GiB | started | rc |
|---|---|---|---|---|---|---|---|
| pb-pixel-g3 | 12,000 | **2.062** | 0.00% | 2.10 | 6.16 | Dec 31 19:57 | 0 |
| pb-pixel-g4 | 12,000 | 2.306 | 0.00% | 1.25 | 6.07 | Jan 1 02:58 | 0 |
| pb-byte | 12,000 | in flight (~5%, ETA Jan 2 04:27) | — | — | — | Jan 1 07:10 | — |
| pb-bpe | 12,000 | queued | — | — | — | — | — |

Trajectory checkpoints every 2,000 steps per arm (`trajectory.jsonl`); overlay plot `trajectory_phaseB.png` rendered by `experiments/stage3_report.py`.

## 5. Catch-up analysis

Verdict criteria (plan §5, recorded not pre-judged):
- *Catch-up confirmed* if pixel's gap to the best baseline shrinks monotonically across the trajectory or crosses at any recorded point.
- *Gap holds* if roughly constant. *Gap widens* if it grows.
- Report the crossing point or "no crossing within 12,000 steps" honestly.

### 5.1 Pixel-internal: does G=4 catch G=3? (FINAL — both arms landed)

Held-out trajectory subset (256 windows, byte-normalized; scored_bytes constant per arm — 392,448 for G3, 392,192 for G4):

| step | pixel-G3 bpb | pixel-G4 bpb | gap (G4−G3) |
|---|---|---|---|
| 2,000 | 2.715 | 2.968 | 0.254 |
| 4,000 | 2.409 | 2.640 | 0.232 |
| 6,000 | 2.242 | 2.481 | 0.239 |
| 8,000 | 2.121 | 2.360 | 0.240 |
| 10,000 | 2.073 | 2.318 | 0.245 |
| 12,000 | 2.071 | 2.315 | 0.245 |

Full-val final (629 windows): G3 **2.062**, G4 **2.306** → gap **0.245**.

**Verdict: gap holds — no catch-up.** G4 opens ~0.25 bpb behind G3 at 2k and the gap stays flat (0.232–0.254) across the entire 12,000-step budget — 6× the Phase A horizon. Per-2k descent rates are nearly identical (G3 −0.306/−0.166/−0.122/−0.048/−0.002 vs G4 −0.328/−0.159/−0.121/−0.043/−0.002); G4 simply starts higher and holds. Both arms converge on the eval subset by 12k (last delta −0.002). **The Phase-A group-size ordering survives 6× more training: G=3 > G=4 at every recorded point.** The "different granularity catches up with budget" hypothesis is refuted at 1B.

### 5.2 Pixel vs baselines (byte / BPE) — PENDING

The catch-up question that matters for Aris's critique #2 is pixel's gap to the *best baseline* (byte at 2k: 1.620). pb-byte and pb-bpe trajectories land Jan 2; the gap-shape verdict (holds / widens / crosses) completes then. Overlay plot: `trajectory_phaseB.png` (currently g3+g4; byte/bpe lines append on landing).

## 6. Answers to Aris's critiques — PENDING (structure pre-committed)

1. **"G=3 is an image artifact; text wants a different granularity."** Phase A answer: at steps-matched 1B, every G≠3 is worse; degradation is monotonic. G=3 stands (Gate A). Phase B tests whether the *ordering* survives 6× more steps.
2. **"Pixel was undertrained; it catches up with budget."** Phase B is the direct test. Pixel-internal result (§5.1, FINAL): G4 does *not* catch G3 — the gap is flat at ~0.245 bpb across 12,000 steps (6× the Phase A budget), so the granularity ordering is not a training-budget artifact. The pixel-vs-byte/BPE gap-shape verdict (§5.2) completes when pb-byte/pb-bpe land (Jan 2). Epoch accounting (~0.31 epochs) recorded honestly — this is a sub-epoch regime for all arms.
3. **"Budget/speed comparison is unfair."** Addressed by the secondary-metrics table (§2): s/step, bytes/s, peak memory measured, not estimated. Pixel-G12 is the throughput champion (33,725 B/s, 2.9× byte) at the cost of 1.843 bpb.

## 7. Honest accounting

- **Epochs:** Phase B sees 294.9 MB of a 951.9 MB slice = ~0.31 epochs per arm. No repetition; sub-epoch degeneration caveat applies to suffix and sample metrics.
- **C4:** held-out C4 evaluation DISABLED — NAS mount offline since the Dec 31 reboots (CIFS socket errors). FineWeb val + suffix only. Backfill via `--eval_only` if storage returns.
- **Phase C:** skipped by Gate A (recorded, not abandoned).
- **Spark instability:** three hard resets on Dec 31; first chain launch died ~23:58 Dec 30 with SIGKILL-class signature (root cause unresolved). Chain is resumable (skip-if-results); all Phase A arms completed rc=0 on the relaunched chain.
- **Speed estimates:** Stage-2 wall-clock estimates for byte/BPE were 4–6× pessimistic vs actuals; recorded as measured.

## 8. Artifacts

- `experiments/stage3/` — per-arm `scale_parity_results.json`, `phaseA_bpb.png`, `gate_a.json`, `s3-summary.log`, `summary.json` (+ `trajectory_phaseB.png` when Phase B lands).
- `group_size_project_plan.md` §9 — full results log with commands, seeds, timestamps, rc.
- Harness: `experiments/scale_parity.py` (G-generalized; `--group-size`, `--eval_every`, trajectory callback). Tests green on Mac and Spark.

---
*Draft authored while Phase B compute runs. §5.1 (pixel-internal catch-up) is FINAL from the landed g3/g4 arms; §5.2 (pixel-vs-baseline) and the §4 byte/BPE rows complete when pb-byte/pb-bpe land (ETA Jan 2). Final commit after all 4 arms land.*