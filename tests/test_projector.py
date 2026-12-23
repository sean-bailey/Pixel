"""Phase 3: vision→text projector (plan section 6)."""
import torch

from pixel.projector import Projector


def test_projector_maps_vision_hidden_to_text_hidden():
    proj = Projector(vision_hidden_size=32, text_hidden_size=16, hidden_size=16)
    x = torch.randn(2, 5, 32)
    out = proj(x)
    assert out.shape == (2, 5, 16)
    assert torch.isfinite(out).all()
    # A real projection: nonzero output, and different inputs give different outputs.
    assert out.abs().sum() > 0
    other = proj(torch.randn(2, 5, 32))
    assert not torch.allclose(out, other)


def test_projector_is_trainable():
    proj = Projector(vision_hidden_size=16, text_hidden_size=16, hidden_size=8)
    x = torch.randn(1, 4, 16, requires_grad=True)
    proj(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad.abs().sum() > 0 for p in proj.parameters() if p.grad is not None)