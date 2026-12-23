"""Phase 6: scale to the 8B target config (plan section 9).

The parameter count is checked arithmetically (no allocation) so the test is
cheap on the Mac orchestrator; the on-device forward/backward memory proof
runs on the DGX Spark via experiments/scale_check.py and is gated behind
PIXEL_SCALE_TEST=1 here.
"""
import os

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM


# GOAL target: hidden=4096, layers=32, heads=32, kv_heads=8, intermediate=14336.
EIGHT_B = dict(hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
               num_key_value_heads=8, intermediate_size=14336)


def test_eight_b_config_param_count_in_range():
    """The GOAL config lands at ~7B: SwiGLU's third projection at
    intermediate = 3.5 * hidden keeps the FFN leaner than the classic 4x."""
    config = PixelConfig(**EIGHT_B)
    count = PixelConfig.param_count(config)
    assert 6.5e9 <= count <= 9.0e9, f"8B config param count out of range: {count:,}"
    # Exact measured value (guard against silent architecture drift).
    assert count == 6_984_848_128, (
        f"8B param count changed to {count:,}; update the plan record first."
    )


def test_downscale_config_param_count():
    """The tested fallback config from the 8B memory incident (plan §9.1):
    3.44B params. The 8B GOAL config was later proven to fit the cleared
    Spark (39.4 GiB peak, 8-bit AdamW) and is the Stage A choice; this
    fallback stays pinned in case memory pressure returns."""
    config = PixelConfig(hidden_size=3072, num_hidden_layers=28,
                         num_attention_heads=24, num_key_value_heads=6,
                         intermediate_size=10752)
    assert PixelConfig.param_count(config) == 3_439_255_296


def test_param_count_helper_matches_instantiation():
    """The arithmetic helper must equal the real parameter count."""
    config = PixelConfig(hidden_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=128)
    model = PixelForCausalLM(config)
    actual = sum(p.numel() for p in model.parameters())
    assert PixelConfig.param_count(config) == actual


def test_param_count_helper_counts_gqa_kv_savings():
    """Fewer KV heads must strictly reduce the count vs full MHA."""
    full = PixelConfig(hidden_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=None)
    gqa = PixelConfig(hidden_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=1)
    assert PixelConfig.param_count(gqa) < PixelConfig.param_count(full)


def test_manual_gradient_checkpointing_attribute_works():
    """Setting the flag directly (as experiments/scale_check.py does) must
    work even when transformers has not installed
    _gradient_checkpointing_func (transformers >= 5 only does so via
    gradient_checkpointing_enable)."""
    torch.manual_seed(0)
    model = PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=2,
                                         num_attention_heads=2, intermediate_size=32,
                                         max_position_embeddings=8))
    model.train()
    model.gradient_checkpointing = True
    x = torch.randint(0, 256, (1, 8, 3))
    out = model(pixel_values=x, labels=x)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters())


@pytest.mark.skipif(os.environ.get("PIXEL_SCALE_TEST") != "1",
                    reason="set PIXEL_SCALE_TEST=1 on the DGX Spark to run")
def test_eight_b_forward_backward_on_device():
    """One bf16 forward/backward of the 8B config with gradient checkpointing
    must complete and produce finite loss and gradients (Spark, 128 GB)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    model = PixelForCausalLM(PixelConfig(**EIGHT_B)).to("cuda", torch.bfloat16)
    model.gradient_checkpointing = True
    model.train()
    x = torch.randint(0, 256, (1, 128, 3), device="cuda")
    out = model(pixel_values=x, labels=x)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads[:8])
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"\n8B forward/backward peak GPU memory: {peak:.1f} GiB")