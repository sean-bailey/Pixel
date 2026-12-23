"""Phase 0 baseline guards (plan section 3).

These tests pin the pre-modernization state so every later phase is measured
against a recorded baseline. They must not change production code.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]

# The original suite as of the Phase 0 baseline (main @ 9c9b829).
EXISTING_TESTS = [
    "tests/test_benchmark_scores.py",
    "tests/test_comparison.py",
    "tests/test_conditional_objective.py",
    "tests/test_data.py",
    "tests/test_encoding.py",
    "tests/test_legacy_checkpoint.py",
    "tests/test_model.py",
    "tests/test_training_cli.py",
]


def test_existing_suite_passes():
    """The pre-existing suite must be green at the Phase 0 baseline."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *EXISTING_TESTS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        "Existing suite is not green at the Phase 0 baseline:\n" + result.stdout[-2000:]
    )


def _default_toy_model():
    return PixelForCausalLM(PixelConfig())


def test_current_param_count():
    """Regression guard for Phase 6: the default toy config has a finite,
    positive parameter count.

    Recorded baseline (pre-Phase 1, main @ 9c9b829): 11,525,376.
    Post-Phase 1 (RoPE/RMSNorm/SwiGLU, default full MHA): 14,654,592.
    """
    model = _default_toy_model()
    total = sum(p.numel() for p in model.parameters())
    assert total > 0
    assert torch.isfinite(torch.tensor(float(total)))
    assert total == 14_654_592, (
        "Baseline parameter count changed; update the plan doc record first."
    )


def test_phase1_modernization_applied():
    """Phase 1 closed the baseline gap: RoPE config present, no learned
    position embeddings in the modern model."""
    cfg = PixelConfig()
    assert cfg.rope_theta == 10000.0
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.num_key_value_heads is None  # default stays full MHA
    model = _default_toy_model()
    assert not hasattr(model, "position"), "learned position embeddings must be gone"
    from pixel.modeling_pixel import RMSNorm
    assert isinstance(model.blocks[0].norm1, RMSNorm)