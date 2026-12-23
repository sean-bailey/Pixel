"""Phase 1: rotary position embeddings (plan section 4).

RoPE replaces the learned position embedding. These tests pin the math:
position dependence, norm preservation, relative-position dot products,
finiteness, and model-level causality.
"""
import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.modeling_pixel import apply_rotary_emb, rotary_embedding


def tiny_model(**overrides):
    cfg = PixelConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=16, **overrides)
    return PixelForCausalLM(cfg)


def test_rope_is_position_dependent():
    cos, sin = rotary_embedding(8, 16, 10000.0, "cpu", torch.float32)
    assert cos.shape == sin.shape == (8, 16)
    q = torch.randn(1, 2, 8, 16)
    out = apply_rotary_emb(q, cos, sin)
    assert out.shape == q.shape
    # Position 0 is the identity rotation (angle 0) by construction.
    torch.testing.assert_close(out[:, :, 0], q[:, :, 0])
    # Rotation must actually change the vector at nonzero positions, and
    # different positions must rotate differently.
    assert not torch.allclose(out[:, :, 1], q[:, :, 1])
    assert not torch.allclose(out[:, :, 1], out[:, :, 2])


def test_rope_preserves_vector_norm():
    torch.manual_seed(0)
    cos, sin = rotary_embedding(6, 32, 10000.0, "cpu", torch.float64)
    q = torch.randn(1, 4, 6, 32, dtype=torch.float64)
    out = apply_rotary_emb(q, cos, sin)
    torch.testing.assert_close(out.norm(dim=-1), q.norm(dim=-1), atol=1e-12, rtol=1e-12)


def test_rope_relative_position_dot_invariance():
    """dot(rope(q, m), rope(k, n)) depends only on m - n."""
    torch.manual_seed(1)
    cos, sin = rotary_embedding(12, 16, 10000.0, "cpu", torch.float64)
    q = torch.randn(1, 1, 1, 16, dtype=torch.float64)
    k = torch.randn(1, 1, 1, 16, dtype=torch.float64)

    def rotated(vec, pos):
        return apply_rotary_emb(vec, cos[pos : pos + 1], sin[pos : pos + 1])

    base = rotated(q, 2).squeeze() @ rotated(k, 5).squeeze()  # offset -3
    for m, n in ((6, 9), (0, 3), (8, 11)):
        shifted = rotated(q, m).squeeze() @ rotated(k, n).squeeze()
        torch.testing.assert_close(shifted, base, atol=1e-12, rtol=1e-12)


def test_rope_output_is_finite_for_extreme_inputs():
    cos, sin = rotary_embedding(4, 8, 10000.0, "cpu", torch.float32)
    for values in (torch.zeros(1, 1, 4, 8), torch.full((1, 1, 4, 8), 1e4),
                   torch.randn(1, 1, 4, 8) * 1e3):
        out = apply_rotary_emb(values, cos, sin)
        assert torch.isfinite(out).all()


def test_model_has_no_learned_positions_and_stays_causal():
    torch.manual_seed(2)
    model = tiny_model().eval()
    assert not hasattr(model, "position"), "Phase 1 must remove learned position embeddings"
    x = torch.randint(0, 256, (1, 8, 3)).float()
    changed = x.clone()
    changed[:, 5:] = torch.randint(0, 256, changed[:, 5:].shape).float()
    with torch.no_grad():
        a = model(pixel_values=x).logits
        b = model(pixel_values=changed).logits
    torch.testing.assert_close(a[:, :5], b[:, :5], atol=1e-5, rtol=1e-5)


def test_rope_theta_is_configurable():
    cfg = PixelConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                      intermediate_size=32, max_position_embeddings=8, rope_theta=500000.0)
    assert cfg.rope_theta == 500000.0
    cos_a, _ = rotary_embedding(4, 8, 10000.0, "cpu", torch.float32)
    cos_b, _ = rotary_embedding(4, 8, 500000.0, "cpu", torch.float32)
    assert not torch.allclose(cos_a, cos_b)


def test_rope_scaling_not_silently_ignored():
    with pytest.raises(ValueError, match="rope_scaling"):
        tiny_model(rope_scaling={"type": "linear", "factor": 2.0})