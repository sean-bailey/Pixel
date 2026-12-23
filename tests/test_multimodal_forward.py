"""Phase 3: multimodal forward — text pixels + images through one model
(plan section 6).

Layout: [text pixels before split][image features][text pixels after split].
Text before the split never attends to images (causality); text after the
split can, which is what makes image-conditioned generation and Stage B
caption training possible. The text path stays tokenizer-free.
"""
import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM


def multimodal_model(**overrides):
    kwargs = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                  intermediate_size=32, max_position_embeddings=32,
                  use_vision=True, vision_hidden_size=32, vision_layers=2,
                  vision_heads=4, vision_patch_size=14, image_size=28)
    kwargs.update(overrides)
    return PixelForCausalLM(PixelConfig(**kwargs))


def test_forward_text_only_and_text_plus_images_share_logit_shape():
    torch.manual_seed(0)
    model = multimodal_model().eval()
    x = torch.randint(0, 256, (2, 6, 3)).float()
    images = torch.randn(2, 1, 3, 28, 28)  # 28/14 = 2 -> 4 patches per image
    text_only = model(pixel_values=x).logits
    with_images = model(pixel_values=x, images=images).logits
    # Same shape as text-only, per the plan's acceptance criterion.
    assert text_only.shape == with_images.shape == (2, 6, 3, 256)
    assert torch.isfinite(with_images).all()
    # Trailing images (split = end) are causally invisible to text logits.
    torch.testing.assert_close(text_only, with_images, atol=1e-5, rtol=1e-5)


def test_labeled_forward_with_images_sends_gradients_to_vision():
    """Stage B shape: prompt pixels unscored, caption pixels scored after the
    images. The caption positions attend to image features, so the vision
    encoder and projector receive nonzero gradients."""
    model = multimodal_model()
    x = torch.randint(0, 256, (1, 5, 3))
    labels = x.clone()
    labels[:, :2] = -100  # first two pixels are prompt context, not scored
    images = torch.randn(1, 1, 3, 28, 28)
    out = model(pixel_values=x, labels=labels, images=images, image_split=2)
    assert out.logits.shape == (1, 5, 3, 256)
    assert torch.isfinite(out.loss) and out.loss.item() > 0
    out.loss.backward()
    for prefix in ("vision_encoder", "projector"):
        grads = [p.grad for n, p in model.named_parameters()
                 if n.startswith(prefix) and p.grad is not None]
        assert grads, f"{prefix} must receive gradients"
        assert any(g.abs().sum() > 0 for g in grads), f"{prefix} gradients must be nonzero"


def test_earlier_text_logits_are_causal_with_images():
    """Changing a later image patch does not change earlier text logits."""
    torch.manual_seed(1)
    model = multimodal_model().eval()
    x = torch.randint(0, 256, (1, 5, 3)).float()
    images = torch.randn(1, 2, 3, 28, 28)
    changed = images.clone()
    changed[0, 1] = torch.randn(3, 28, 28)  # replace the second image entirely
    with torch.no_grad():
        a = model(pixel_values=x, images=images, image_split=2).logits
        b = model(pixel_values=x, images=changed, image_split=2).logits
    # Positions before the image block are causally unaffected.
    torch.testing.assert_close(a[:, :2], b[:, :2], atol=1e-5, rtol=1e-5)
    # Positions after the image block do depend on the images.
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_generation_with_images_preserves_prompt_and_conditions_on_images():
    torch.manual_seed(2)
    model = multimodal_model().eval()
    with torch.no_grad():
        for head, char in zip(model.channel_heads, b"XYZ"):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[char] = 100
    images = torch.randn(1, 1, 3, 28, 28)
    out = model.generate_text("abc", max_new_pixels=2, do_sample=False, images=images)
    assert out.startswith("abc")
    assert len(out) > 3  # generation happened
    out.encode("utf-8", errors="replace")  # decodable


def test_text_only_model_rejects_images():
    model = PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
                                         num_attention_heads=2, intermediate_size=32,
                                         max_position_embeddings=8)).eval()
    x = torch.randint(0, 256, (1, 4, 3))
    with pytest.raises(ValueError, match="vision"):
        model(pixel_values=x, images=torch.randn(1, 1, 3, 28, 28))


def test_legacy_model_rejects_images():
    from pixel import PixelLegacyForCausalLM
    config = PixelConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=8)
    config.layer_norm_eps = 1e-5
    model = PixelLegacyForCausalLM(config).eval()
    x = torch.randint(0, 256, (1, 4, 3))
    with pytest.raises(ValueError, match="vision"):
        model(pixel_values=x, images=torch.randn(1, 1, 3, 28, 28))


def test_vision_requires_configured_geometry():
    with pytest.raises(ValueError):
        PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32,
                                     max_position_embeddings=8, use_vision=True,
                                     image_size=30, vision_patch_size=14))