"""Phase 1: SwiGLU replaces the GELU MLP (plan section 4)."""
import torch
import torch.nn.functional as F

from pixel import PixelConfig, PixelForCausalLM
from pixel.modeling_pixel import SwiGLU


def test_swiglu_shape_and_finiteness():
    mlp = SwiGLU(hidden_size=16, intermediate_size=32)
    x = torch.randn(2, 5, 16)
    y = mlp(x)
    assert y.shape == (2, 5, 16)
    assert torch.isfinite(y).all()


def test_swiglu_matches_manual_formula():
    torch.manual_seed(0)
    mlp = SwiGLU(hidden_size=8, intermediate_size=16)
    x = torch.randn(1, 3, 8)
    expected = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    torch.testing.assert_close(mlp(x), expected)


def test_swiglu_differs_from_gelu_mlp():
    """Guards against a no-op refactor: the block MLP must be gated, not GELU."""
    cfg = PixelConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                      intermediate_size=32, max_position_embeddings=8)
    block = PixelForCausalLM(cfg).blocks[0]
    assert isinstance(block.mlp, SwiGLU)
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert hasattr(block.mlp, name), f"SwiGLU must expose {name}"
    assert not isinstance(block.mlp, torch.nn.Sequential)
    # A gated MLP with three projections has more capacity than the old two-layer GELU MLP.
    n_swiglu = sum(p.numel() for p in block.mlp.parameters())
    assert n_swiglu == 3 * 16 * 32


def test_swiglu_finite_for_extreme_inputs():
    mlp = SwiGLU(hidden_size=8, intermediate_size=16)
    for x in (torch.zeros(1, 2, 8), torch.full((1, 2, 8), 1e3), torch.randn(1, 2, 8) * 1e2):
        assert torch.isfinite(mlp(x)).all()