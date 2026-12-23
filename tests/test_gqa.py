"""Phase 1: grouped-query attention (plan section 4)."""
import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM


def gqa_model(kv_heads=2, heads=4, **overrides):
    cfg = PixelConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=heads,
                      num_key_value_heads=kv_heads, intermediate_size=32,
                      max_position_embeddings=16, **overrides)
    return PixelForCausalLM(cfg)


def test_gqa_builds_and_keeps_output_shapes():
    model = gqa_model()
    x = torch.randint(0, 256, (2, 8, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 8, 3, 256)
    assert torch.isfinite(out.loss)


def test_gqa_uses_fewer_kv_heads_than_heads():
    model = gqa_model(kv_heads=2, heads=4)
    block = model.blocks[0]
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    kv_dim = model.config.num_key_value_heads * head_dim
    assert kv_dim < model.config.hidden_size
    # qkv projection emits q (h) + k (kv_dim) + v (kv_dim).
    assert block.qkv.out_features == model.config.hidden_size + 2 * kv_dim


def test_gqa_causality_holds():
    torch.manual_seed(3)
    model = gqa_model().eval()
    x = torch.randint(0, 256, (1, 8, 3)).float()
    changed = x.clone()
    changed[:, 4:] = torch.randint(0, 256, changed[:, 4:].shape).float()
    with torch.no_grad():
        a = model(pixel_values=x).logits
        b = model(pixel_values=changed).logits
    torch.testing.assert_close(a[:, :4], b[:, :4], atol=1e-5, rtol=1e-5)


def test_default_is_full_multi_head_attention():
    """Backward compatibility: no num_key_value_heads means MHA (kv == heads)."""
    model = PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
                                         num_attention_heads=4, intermediate_size=32,
                                         max_position_embeddings=8))
    assert model.config.num_key_value_heads is None
    block = model.blocks[0]
    # Full MHA: q (h) + k (h) + v (h).
    assert block.qkv.out_features == 3 * model.config.hidden_size
    assert block.num_key_value_groups == 1


def test_invalid_kv_head_count_rejected():
    with pytest.raises(ValueError, match="num_key_value_heads"):
        PixelConfig(hidden_size=16, num_attention_heads=4, num_key_value_heads=3)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        PixelConfig(hidden_size=16, num_attention_heads=4, num_key_value_heads=0)


def test_gqa_gradients_flow():
    model = gqa_model()
    x = torch.randint(0, 256, (1, 6, 3))
    model(pixel_values=x, labels=x).loss.backward()
    for name, param in model.blocks[0].named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name