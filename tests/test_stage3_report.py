"""Stage-3 report tooling: trajectory dedupe + phase detection (merged sweep).

The harness appends to trajectory.jsonl and never truncates it (audit trail,
experiments/scale_parity.py TrajectoryEvalCallback), so a restarted arm carries
stale records from killed attempts prepended to the current run's curve. The
report must keep the LAST record per step: every run restarts from step 0 with
strictly increasing steps, and the final successful run reaches the furthest
step, so the last record at any step always belongs to the final run.

The merged 1-epoch sweep (38,744 steps) reuses the Phase A tags, so phase
detection keys off the step count to label rows 'E1' without touching the
superseded first-pass rows (A/B) in plan section 9. These tests pin both
contracts before any Spark report time is spent.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.stage3_report import (  # noqa: E402
    MERGED_SWEEP_STEPS,
    dedupe_trajectory,
    phase_of,
)


def test_dedupe_keeps_last_record_per_step():
    # Mirrors the real pixel-g12 trajectory.jsonl: two stale step-2000
    # records (from the two killed pre-reboot attempts) followed by the
    # current run's monotonic curve.
    points = [
        {"step": 2000, "bpb": 3.613076, "scored_bytes": 390144},
        {"step": 2000, "bpb": 3.583820, "scored_bytes": 390144},
        {"step": 2000, "bpb": 3.612194, "scored_bytes": 390144},
        {"step": 4000, "bpb": 3.386225, "scored_bytes": 390144},
        {"step": 6000, "bpb": 3.234058, "scored_bytes": 390144},
    ]
    out = dedupe_trajectory(points)
    assert [p["step"] for p in out] == [2000, 4000, 6000]
    assert out[0]["bpb"] == 3.612194  # last record at the step wins
    assert out[1]["bpb"] == 3.386225
    assert out[2]["bpb"] == 3.234058


def test_dedupe_no_duplicates_preserves_order():
    points = [{"step": s, "bpb": s / 1000.0, "scored_bytes": 1}
              for s in (2000, 4000, 6000)]
    assert dedupe_trajectory(points) == points


def test_dedupe_sorts_unordered_input():
    points = [{"step": 4000, "bpb": 1.0, "scored_bytes": 1},
              {"step": 2000, "bpb": 2.0, "scored_bytes": 1}]
    out = dedupe_trajectory(points)
    assert [p["step"] for p in out] == [2000, 4000]


def test_dedupe_empty():
    assert dedupe_trajectory([]) == []


def test_phase_of_merged_sweep_is_e1():
    assert MERGED_SWEEP_STEPS == 38744  # ceil(309,951 windows / 8 per step)
    assert phase_of("pixel-g12", 38744) == "E1"
    assert phase_of("pixel-g3", 38744) == "E1"
    assert phase_of("byte", 38744) == "E1"
    assert phase_of("bpe", 38744) == "E1"


def test_phase_of_first_pass_unchanged():
    assert phase_of("pixel-g3", 2000) == "A"
    assert phase_of("pixel-g3", None) == "A"
    assert phase_of("pb-bpe", 12000) == "B"
    assert phase_of("pc-pixel-g4", 8_000_000_000) == "C"