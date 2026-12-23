"""Phase 1: RMSNorm replaces LayerNorm (plan section 4)."""
import torch

from pixel.modeling_pixel import RMSNorm


def test_rms_norm_normalizes_to_unit_rms():
    torch.manual_seed(0)
    norm = RMSNorm(32)  # weight initialised to ones
    x = torch.randn(2, 5, 32) * 7.0 + 3.0
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-5, rtol=1e-5)


def test_rms_norm_is_not_layer_norm():
    """Unit RMS, not unit variance: a constant nonzero input is NOT centered."""
    norm = RMSNorm(16)
    x = torch.full((1, 1, 16), 5.0)
    y = norm(x)
    # LayerNorm would map a constant vector to ~0 (after centering);
    # RMSNorm has no centering, so the output stays at ~1 per element.
    torch.testing.assert_close(y, torch.ones_like(y), atol=1e-4, rtol=1e-4)


def test_rms_norm_shape_preserved_and_finite():
    norm = RMSNorm(8)
    for x in (torch.zeros(3, 4, 8), torch.randn(3, 4, 8) * 1e4,
              torch.randn(3, 4, 8) * 1e-4):
        y = norm(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


def test_rms_norm_has_learnable_scale():
    norm = RMSNorm(16)
    assert isinstance(norm.weight, torch.nn.Parameter)
    assert norm.weight.requires_grad
    torch.testing.assert_close(norm.weight, torch.ones(16))
    # The scale actually multiplies the output (RMSNorm is linear in weight).
    x = torch.randn(1, 2, 16)
    plain = norm(x)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    torch.testing.assert_close(norm(x), plain * 2.0)