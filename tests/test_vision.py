"""Phase 3: ViT-style vision encoder (plan section 6).

The vision path is a standard ViT — not tokenizer-free. The text path stays
tokenizer-free RGB.
"""
import pytest
import torch

from pixel.vision import ViTEncoder


def tiny_vit(**overrides):
    kwargs = dict(image_size=56, patch_size=14, hidden_size=32, num_layers=2, num_heads=4)
    kwargs.update(overrides)
    return ViTEncoder(**kwargs)


def test_vit_maps_images_to_patch_sequences():
    encoder = tiny_vit()
    images = torch.randn(2, 3, 3, 56, 56)  # batch 2, 3 images each, [3, H, W]
    out = encoder(images)
    # 56/14 = 4 -> 16 patches per image; 3 images -> 48 patches per sample.
    assert out.shape == (2, 48, 32)
    assert torch.isfinite(out).all()


def test_vit_is_trainable():
    encoder = tiny_vit()
    images = torch.randn(1, 1, 3, 56, 56)
    out = encoder(images).sum()
    out.backward()
    grads = [p.grad for p in encoder.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(p.grad.abs().sum() > 0 for p in encoder.parameters() if p.grad is not None)


def test_vit_rejects_bad_image_geometry():
    encoder = tiny_vit()
    with pytest.raises(ValueError):
        encoder(torch.randn(1, 1, 3, 55, 56))  # not divisible by patch_size
    with pytest.raises(ValueError):
        encoder(torch.randn(1, 1, 3, 28, 56))  # patch count != position table


def test_vit_single_image_batch_dimension():
    encoder = tiny_vit()
    out = encoder(torch.randn(1, 1, 3, 56, 56))
    assert out.shape == (1, 16, 32)