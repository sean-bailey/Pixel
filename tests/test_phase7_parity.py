"""Phase 7: matched-budget parity harness (plan section 10).

The full measurement runs on the DGX Spark (recorded in the plan doc). This
test proves the harness itself: matched parameter counts across RGB/Byte/BPE
within 0.12%, a written results JSON, and honest per-mode histories.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_matched_budget_harness_smoke(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="2",
               MPLBACKEND="Agg")
    out_dir = tmp_path / "parity"
    result = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "compare_training.py"),
         "--steps", "2", "--seeds", "7", "--no-plot",
         "--output-dir", str(out_dir)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=900,
    )
    assert result.returncode == 0, result.stdout
    report = json.loads((out_dir / "conditional_rgb_comparison.json").read_text())
    counts = {run["mode"]: run["parameters"] for run in report["runs"]}
    assert set(counts) == {"RGB", "Byte", "BPE"}
    spread = max(counts.values()) / min(counts.values()) - 1
    assert spread <= 0.0012, f"parameter spread {spread:.3%} exceeds 0.12%"
    # Every mode reports a full history ending at the requested step.
    for run in report["runs"]:
        assert run["history"][-1]["step"] == 2
        assert run["history"][0]["step"] == 0
        assert run["history"][-1]["bpb"] > 0