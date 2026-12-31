"""Stage 3 §4.1–4.2: group-size (G) generalization of the Pixel model.

The invariant this suite defends: **the G=3 path stays bit-identical** while the
architecture generalizes to G channels. Two version-independent proofs stand in
for "same code as before" (hardcoded golden values would break across the Mac's
torch 2.8 and Spark's torch 2.14):

1. Registration-order identity: a reference module replicating the pre-change
   ``PixelForCausalLM.__init__`` order (Linear(3,h), blocks, norm, 3 channel
   heads, two conditional embeddings) must produce ``torch.equal`` tensors under
   a fixed seed — proving the generalized ``condition_1…condition_{G-1}``
   registration consumes the RNG in exactly the old order.
2. Compute identity: an explicit R→G→B reference chain (the pre-change formula)
   must equal the new looped ``_channel_logits`` output exactly for G=3.

Plus: config validation, closed-form param counts for G ∈ {1,3,4,6,8,12},
conditional-chain causality for every G, generation round-trips, the frozen
legacy route (condition_r/g preserved), and strict migration of stale
``condition_r/condition_g`` checkpoints to the numbered keys.
"""
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixel import PixelConfig, PixelForCausalLM, PixelLegacyForCausalLM  # noqa: E402
from pixel.modeling_pixel import PixelBlock, PixelPreTrainedModel, RMSNorm  # noqa: E402


def _config(**overrides):
    base = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=128,
                max_position_embeddings=64)
    base.update(overrides)
    return PixelConfig(**base)


GS = (1, 3, 4, 6, 8, 12)


# --------------------------------------------------------------- 4.1 config


def test_config_accepts_group_sizes_and_rejects_zero():
    assert _config().channels == 3  # default unchanged
    for g in GS:
        assert _config(channels=g).channels == g
    for bad in (0, -1):
        with pytest.raises(ValueError, match="channels"):
            _config(channels=bad)


def test_param_count_formula_matches_model_for_every_g():
    """Closed-form G-counts equal real instantiation counts, and the G=3
    formula reproduces the recorded Stage-A arithmetic exactly."""
    h, layers, inter = 64, 2, 128
    kv_dim = 2 * (h // 4)  # num_key_value_heads * head_dim
    per_block = 2 * h + h * (h + 2 * kv_dim) + h * h + 3 * h * inter
    for g in GS:
        config = _config(channels=g)
        model = PixelForCausalLM(config)
        real = sum(p.numel() for p in model.parameters())
        formula = (g * h + h                      # input projection (weight+bias)
                   + layers * per_block           # blocks
                   + h                            # final norm
                   + g * (256 * h + 256)          # channel heads (bias)
                   + (g - 1) * 256 * h)           # conditional embeddings
        assert real == formula == PixelConfig.param_count(config), g
        # G=3 must equal the old closed form: 3h+h, 3*(256h+256), 2*256h.
        if g == 3:
            old = 3 * h + h + layers * per_block + h + 3 * (256 * h + 256) + 2 * 256 * h
            assert formula == old


# ------------------------------------------------- 4.2 bit-identity for G=3


class _PreChangeG3(PixelPreTrainedModel):
    """The pre-change ``PixelForCausalLM.__init__`` registration order, verbatim.

    Used only as an RNG-order reference: if the generalized model registers
    modules in a different order, its seeded init tensors diverge here.
    """

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = torch.nn.Linear(3, h)
        self.blocks = torch.nn.ModuleList(PixelBlock(config)
                                          for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.channel_heads = torch.nn.ModuleList(
            torch.nn.Linear(h, 256) for _ in range(3))
        self.condition_r = torch.nn.Embedding(256, h)
        self.condition_g = torch.nn.Embedding(256, h)
        self.post_init()

    def _encode(self, pixel_values, images=None, image_split=None):
        raise NotImplementedError


def test_g3_init_is_bit_identical_to_pre_change_registration_order():
    """Same seed -> identical tensors: the numbered conditionals consume the
    RNG in exactly the old condition_r/condition_g order."""
    torch.manual_seed(42)
    new = PixelForCausalLM(_config())
    torch.manual_seed(42)
    old = _PreChangeG3(_config())
    new_state, old_state = new.state_dict(), old.state_dict()
    renamed = {"condition_r.weight": "condition_1.weight",
               "condition_g.weight": "condition_2.weight"}
    assert set(new_state) == {renamed.get(k, k) for k in old_state}
    for key, tensor in old_state.items():
        assert torch.equal(tensor, new_state[renamed.get(key, key)]), key


def test_g3_channel_logits_equals_explicit_rgb_chain():
    """The looped chain reproduces the pre-change R→G→B formula exactly."""
    torch.manual_seed(0)
    model = PixelForCausalLM(_config())
    hidden = torch.randn(2, 5, 64)
    # Contract: conditioning is [batch, seq-1, G]; the greedy choice at the
    # last position extends each channel to seq, matching hidden.
    conditioning = torch.randint(0, 256, (2, 4, 3))
    with torch.no_grad():
        logits = model._channel_logits(hidden, conditioning, greedy_last=True)

        def choice(scores, channel):
            observed = conditioning[..., channel].long()
            return torch.cat((observed, scores[:, -1:].argmax(-1)), dim=1)

        red = model.channel_heads[0](hidden)
        r = choice(red, 0)
        green_hidden = hidden + model.condition_1(r)
        green = model.channel_heads[1](green_hidden)
        g = choice(green, 1)
        blue = model.channel_heads[2](green_hidden + model.condition_2(g))
        reference = torch.stack((red, green, blue), dim=-2)
    assert torch.equal(logits, reference)


def test_g3_forward_loss_equals_explicit_rgb_chain():
    """End-to-end: forward loss on labeled input equals the manual chain-rule
    NLL computed from the explicit reference logits."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    model = PixelForCausalLM(_config())
    pixel_values = torch.randint(0, 256, (2, 6, 3))
    labels = pixel_values.clone()
    labels[:, -1] = -100  # ignored target; input byte stays as conditioning
    out = model(pixel_values=pixel_values, labels=labels)
    assert torch.isfinite(out.loss)
    # Manual reference: condition on observed targets, greedy last position.
    targets = labels[:, 1:].long()
    observed = targets != -100
    conditioning = torch.where(observed, targets, pixel_values[:, 1:].long())
    with torch.no_grad():
        logits = model._channel_logits(model._hidden(pixel_values), conditioning,
                                       greedy_last=True)
    shifted = F.pad(targets, (0, 0, 0, 1), value=-100)
    nll = F.cross_entropy(logits.reshape(-1, 256).float(), shifted.reshape(-1),
                          ignore_index=-100, reduction="sum")
    reference = nll / observed.sum().clamp_min(1)
    assert torch.equal(out.loss, reference)


# ------------------------------------------------------ G-generalization


@pytest.mark.parametrize("g", [2, 4, 6, 8, 12])
def test_conditional_chain_shapes_and_causality(g):
    """Logits are [batch, seq, G, 256], and channel c's logits never depend on
    channels > c: perturbing label channel d at position t leaves positions
    predicting pixel t with channels <= d untouched."""
    torch.manual_seed(0)
    model = PixelForCausalLM(_config(channels=g)).eval()
    pixel_values = torch.randint(0, 256, (1, 5, g))
    labels = pixel_values.clone()
    with torch.no_grad():
        base = model(pixel_values=pixel_values, labels=labels).logits
    assert base.shape == (1, 5, g, 256)
    for d in range(g - 1):
        perturbed = labels.clone()
        perturbed[0, 3, d] = (perturbed[0, 3, d] + 1) % 256
        with torch.no_grad():
            after = model(pixel_values=pixel_values, labels=perturbed).logits
        # Position 2 predicts pixel 3; channels <= d must be unchanged.
        assert torch.equal(base[0, 2, :d + 1], after[0, 2, :d + 1]), (g, d)


def test_generate_pixels_round_trip_every_g():
    for g in GS:
        torch.manual_seed(0)
        model = PixelForCausalLM(_config(channels=g)).eval()
        prompt = torch.randint(0, 256, (1, 4, g))
        with torch.no_grad():
            out = model.generate_pixels(prompt, max_new_pixels=3,
                                        do_sample=False, top_k=0)
        assert out.shape == (1, 7, g)
        again = model.generate_pixels(prompt, max_new_pixels=3,
                                      do_sample=False, top_k=0)
        assert torch.equal(out, again)  # greedy is deterministic


def test_generate_text_preserves_prompt_every_g():
    for g in GS:
        model = PixelForCausalLM(_config(channels=g)).eval()
        text = model.generate_text("hello world", max_new_pixels=3,
                                   do_sample=False, top_k=0)
        assert text.startswith("hello world")


def test_wrong_channel_count_is_rejected():
    model = PixelForCausalLM(_config(channels=4))
    with pytest.raises(ValueError):
        model(torch.randint(0, 256, (1, 4, 3)))


# ------------------------------------------------------------- legacy route


def test_legacy_route_keeps_condition_r_and_g():
    """The frozen pre-modernization architecture keeps its historical names."""
    model = PixelLegacyForCausalLM(_config())
    assert hasattr(model, "condition_r") and hasattr(model, "condition_g")
    assert not hasattr(model, "condition_1")
    x = torch.randint(0, 256, (1, 4, 3))
    with torch.no_grad():
        logits = model(x).logits
    assert logits.shape == (1, 4, 3, 256)


def test_legacy_route_rejects_non_three_channels():
    with pytest.raises(ValueError):
        PixelLegacyForCausalLM(_config(channels=4))


# ------------------------------------------------------------ strict migration


def test_stale_condition_r_g_checkpoint_migrates_strictly(tmp_path):
    """A G=3 checkpoint saved with the old condition_r/condition_g keys loads
    into the generalized model with identical weights and identical logits."""
    torch.manual_seed(0)
    model = PixelForCausalLM(_config())
    model.save_pretrained(tmp_path / "new")
    state = model.state_dict()
    stale = {}
    for key, tensor in state.items():
        if key == "condition_1.weight":
            stale["condition_r.weight"] = tensor
        elif key == "condition_2.weight":
            stale["condition_g.weight"] = tensor
        else:
            stale[key] = tensor
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    (stale_dir / "config.json").write_text(
        (tmp_path / "new" / "config.json").read_text())
    save_file(stale, stale_dir / "model.safetensors", metadata={"format": "pt"})
    loaded, info = PixelForCausalLM.from_pretrained(stale_dir, output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("unexpected_keys")
    # The migrated model carries modern keys; migration renamed r/g -> 1/2.
    loaded_state = dict(loaded.state_dict())
    for key, tensor in state.items():
        assert torch.equal(loaded_state[key], tensor)
    x = torch.randint(0, 256, (1, 4, 3))
    with torch.no_grad():
        assert torch.equal(model(x).logits, loaded(x).logits)


def test_stale_conditional_checkpoint_without_g_is_refused(tmp_path):
    """Strict migration: a stale checkpoint missing condition_g must not load
    partially — the missing-keys guard fires."""
    torch.manual_seed(0)
    model = PixelForCausalLM(_config())
    model.save_pretrained(tmp_path / "new")
    state = model.state_dict()
    stale = {k: v for k, v in state.items() if k != "condition_2.weight"}
    stale["condition_r.weight"] = stale.pop("condition_1.weight")
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    (stale_dir / "config.json").write_text(
        (tmp_path / "new" / "config.json").read_text())
    save_file(stale, stale_dir / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError):
        PixelForCausalLM.from_pretrained(stale_dir)


def test_fresh_checkpoint_uses_numbered_keys(tmp_path):
    """Newly saved checkpoints carry condition_1/condition_2, not r/g."""
    model = PixelForCausalLM(_config())
    model.save_pretrained(tmp_path)
    keys = set(load_file(str(tmp_path / "model.safetensors")))
    assert "condition_1.weight" in keys and "condition_2.weight" in keys
    assert not any(k.startswith(("condition_r", "condition_g")) for k in keys)