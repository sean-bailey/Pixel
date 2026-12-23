"""Phase 5: first-class transformers integration (plan section 8).

Auto classes, save/load round trip, text and image generation, chat template.
"""
import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM, register_auto_classes


def tiny_model(**overrides):
    kwargs = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                  intermediate_size=32, max_position_embeddings=16)
    kwargs.update(overrides)
    return PixelForCausalLM(PixelConfig(**kwargs))


def greedy_heads(model):
    """Deterministic generation: each channel head predicts a fixed byte."""
    with torch.no_grad():
        for head, char in zip(model.channel_heads, b"HEL"):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[char] = 100


def test_auto_config_and_auto_model_roundtrip(tmp_path):
    from transformers import AutoConfig, AutoModelForCausalLM

    register_auto_classes()
    torch.manual_seed(0)
    tiny_model().save_pretrained(tmp_path)
    config = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(config, PixelConfig)
    assert config.hidden_size == 16
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert isinstance(loaded, PixelForCausalLM)


def test_save_load_preserves_logits_exactly(tmp_path):
    torch.manual_seed(1)
    model = tiny_model().eval()
    model.save_pretrained(tmp_path)
    loaded = PixelForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
    x = torch.randint(0, 256, (2, 5, 3))
    with torch.no_grad():
        a = model(pixel_values=x).logits
        b = loaded(pixel_values=x).logits
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_generate_text_only_preserves_prompt_and_is_decodable():
    torch.manual_seed(2)
    model = tiny_model().eval()
    greedy_heads(model)
    out = model.generate_text("Hi", max_new_pixels=6, do_sample=False)
    assert out.startswith("Hi")
    assert len(out) > 2
    out.encode("utf-8", errors="strict")  # decodable


def test_generate_text_with_images_preserves_prompt():
    torch.manual_seed(3)
    model = tiny_model(use_vision=True, vision_hidden_size=16, vision_layers=1,
                       vision_heads=2, vision_patch_size=14, image_size=28).eval()
    greedy_heads(model)
    images = torch.randn(1, 1, 3, 28, 28)
    out = model.generate_text("Hi", max_new_pixels=4, do_sample=False, images=images)
    assert out.startswith("Hi")
    assert len(out) > 2
    out.encode("utf-8", errors="strict")


def test_chat_template_present_and_consumed_by_model():
    model = tiny_model().eval()
    assert model.config.chat_template, "a chat template must be present"
    prompt = model.format_chat([
        {"role": "user", "content": "What is this?"},
        {"role": "assistant", "content": "It is a cat."},
    ])
    assert "user" in prompt and "assistant" in prompt
    assert "What is this?" in prompt and "It is a cat." in prompt
    greedy_heads(model)
    out = model.generate_text(prompt, max_new_pixels=4, do_sample=False)
    assert out.startswith(prompt), "the chat prompt must be preserved"


def test_chat_template_with_image_marker():
    torch.manual_seed(4)
    model = tiny_model(use_vision=True, vision_hidden_size=16, vision_layers=1,
                       vision_heads=2, vision_patch_size=14, image_size=28).eval()
    messages = [{"role": "user", "content": "<image>\nDescribe it."}]
    without = model.format_chat(messages, images=None)
    with_images = model.format_chat(messages, images=torch.randn(1, 1, 3, 28, 28))
    assert "<image>" not in without, "marker dropped when no images are supplied"
    assert "<image>" in with_images
    greedy_heads(model)
    out = model.generate_text(with_images, max_new_pixels=3, do_sample=False,
                              images=torch.randn(1, 1, 3, 28, 28))
    assert out.startswith(with_images)