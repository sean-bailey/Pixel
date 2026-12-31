"""Losslessly load Pixel checkpoints with the original MultiheadAttention layout.

The modern architecture (RoPE, RMSNorm, SwiGLU, GQA) lives in
:mod:`pixel.modeling_pixel`. Original and converted checkpoints are loaded into
:class:`PixelLegacyForCausalLM` below, which preserves the pre-modernization
architecture exactly so their scores, loss and greedy completions are unchanged.
"""
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers import PreTrainedModel

from .configuration_pixel import PixelConfig
from .modeling_pixel import PixelPreTrainedModel


_LEGACY_KEY = re.compile(
    r"(?:pixel\.)?blocks\.\d+\.(?:n[12]\.(?:weight|bias)|attn\.(?:in_proj_(?:weight|bias)|out_proj\.(?:weight|bias)))"
)
# Pre-modernization (converted) layout: learned positions and LayerNorm biases.
# The modern model has neither, so these keys are decisive.
_CONVERTED_KEY = re.compile(
    r"(?:pixel\.)?(?:position\.weight|blocks\.\d+\.norm[12]\.bias)"
)
_REQUIRED_MODERN = re.compile(
    r"(?:pixel\.)?(?:condition_(?:[rg]|\d+)\.weight|norm\.weight|blocks\.\d+\.(?:qkv|out_proj)\.(?:weight|bias)"
    r"|blocks\.\d+\.norm[12]\.weight|blocks\.\d+\.mlp\.(?:gate_proj|up_proj|down_proj)\.weight)"
)
# Stale G=3 checkpoints saved before the group-size generalization carry
# condition_r/condition_g; the modern model registers condition_1/condition_2.
_STALE_CONDITIONAL = re.compile(r"(?:pixel\.)?condition_[rg]\.weight")
_STALE_TO_NUMBERED = {"condition_r.weight": "condition_1.weight",
                      "condition_g.weight": "condition_2.weight"}
# Only these exact layer-local names changed in the original Pixel implementation.
_RENAMES = {
    "n1.weight": "norm1.weight", "n1.bias": "norm1.bias",
    "n2.weight": "norm2.weight", "n2.bias": "norm2.bias",
    "attn.in_proj_weight": "qkv.weight", "attn.in_proj_bias": "qkv.bias",
    "attn.out_proj.weight": "out_proj.weight", "attn.out_proj.bias": "out_proj.bias",
}


class _LegacyBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.n1 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.attn = nn.MultiheadAttention(h, c.num_attention_heads, dropout=c.attention_dropout, batch_first=True)
        self.n2 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.mlp = nn.Sequential(nn.Linear(h, c.intermediate_size), nn.GELU(),
                                 nn.Linear(c.intermediate_size, h), nn.Dropout(c.hidden_dropout))


class _LegacyReader(PreTrainedModel):
    """HF handles remote revisions, shard indexes and secure weight deserialization."""
    config_class = PixelConfig
    base_model_prefix = "pixel"

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(_LegacyBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(3))
        self.post_init()


class _ConvertedBlock(nn.Module):
    """Pre-modernization block with converted names: LayerNorm, fused qkv, GELU."""

    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.num_heads = c.num_attention_heads
        self.head_dim = h // self.num_heads
        eps = getattr(c, "layer_norm_eps", 1e-5)
        self.norm1 = nn.LayerNorm(h, eps=eps)
        self.qkv = nn.Linear(h, 3 * h, bias=c.attention_bias)
        self.out_proj = nn.Linear(h, h, bias=c.attention_bias)
        self.norm2 = nn.LayerNorm(h, eps=eps)
        self.mlp = nn.Sequential(nn.Linear(h, c.intermediate_size), nn.GELU(),
                                 nn.Linear(c.intermediate_size, h), nn.Dropout(c.hidden_dropout))

    def forward(self, hidden_states):
        batch, length, width = hidden_states.shape
        qkv = self.qkv(self.norm1(hidden_states))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (batch, length, self.num_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        hidden_states = hidden_states + self.out_proj(attended)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class PixelLegacyForCausalLM(PixelPreTrainedModel):
    """Pre-modernization Pixel architecture, preserved for old checkpoints.

    Learned position embeddings, LayerNorm, GELU MLP and full multi-head
    attention — identical to the architecture before Phase 1. New training must
    use :class:`pixel.modeling_pixel.PixelForCausalLM`; this class exists so
    original and converted checkpoints keep loading losslessly.
    """

    def __init__(self, config):
        super().__init__(config)
        if config.channels != 3:
            raise ValueError(
                "PixelLegacyForCausalLM preserves the original RGB architecture only; "
                "train new group sizes with pixel.modeling_pixel.PixelForCausalLM")
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(_ConvertedBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=getattr(config, "layer_norm_eps", 1e-5))
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(3))
        self.condition_r = nn.Embedding(256, h)
        self.condition_g = nn.Embedding(256, h)
        self.post_init()

    def _condition(self, channel):
        """Historical names: the frozen route keeps condition_r/condition_g."""
        return self.condition_r if channel == 0 else self.condition_g

    def _encode(self, pixel_values, images=None, image_split=None):
        if images is not None:
            raise ValueError(
                "PixelLegacyForCausalLM has no vision support; the Phase 3 vision "
                "path exists only on the modern PixelForCausalLM")
        positions = torch.arange(pixel_values.shape[1], device=pixel_values.device)
        x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        x = x + self.position(positions).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


_FILE_OPTIONS = {"cache_dir", "revision", "subfolder", "token", "local_files_only", "force_download",
                 "proxies", "use_auth_token", "variant", "use_safetensors", "config", "state_dict",
                 "_commit_hash", "trust_remote_code"}


def _contains_legacy(keys):
    return any(_LEGACY_KEY.fullmatch(key) for key in keys)


def _contains_converted_legacy(keys):
    return any(_CONVERTED_KEY.fullmatch(key) for key in keys)


def _contains_stale_conditional(keys):
    return any(_STALE_CONDITIONAL.fullmatch(key) for key in keys)


def _read_local_state(source, kwargs):
    """Every tensor of a local checkpoint (in-memory dict, single or sharded file)."""
    state = kwargs.get("state_dict")
    if state is not None:
        return dict(state)
    path = Path(source) / (kwargs.get("subfolder") or "")
    single = path / "model.safetensors"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as weights:
            return {key: weights.get_tensor(key) for key in weights.keys()}
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf8"))["weight_map"]
        tensors = {}
        for shard in sorted(set(weight_map.values())):
            with safe_open(path / shard, framework="pt", device="cpu") as weights:
                for key, name in weight_map.items():
                    if name == shard:
                        tensors[key] = weights.get_tensor(key)
        return tensors
    return None


def _load_migrated(native_loader, source, kwargs):
    """Strictly migrate a stale G=3 checkpoint (condition_r/condition_g keys).

    The r/g names are renamed to the numbered condition_1/condition_2 keys and
    the result must load with zero missing/unexpected keys — no partial state.
    """
    cfg = PixelConfig.from_pretrained(source)
    if cfg.channels != 3:
        raise ValueError("stale condition_r/condition_g checkpoints are RGB-only; "
                         "retrain or convert group sizes other than 3")
    state = _read_local_state(source, kwargs)
    renamed = {_STALE_TO_NUMBERED.get(key, key): tensor for key, tensor in state.items()}
    options = {k: v for k, v in kwargs.items() if k not in _FILE_OPTIONS}
    options.pop("ignore_mismatched_sizes", None)
    options.pop("key_mapping", None)
    model, info = native_loader(None, config=cfg, state_dict=renamed,
                                output_loading_info=True, **options)
    _raise_on_incomplete(info)
    return model, info


def _local_header_keys(source, kwargs):
    """Weight keys of a local checkpoint, or None when the layout is unknown."""
    state = kwargs.get("state_dict")
    if state is not None:
        return list(state)
    if not isinstance(source, (str, Path)) or kwargs.get("variant") or kwargs.get("use_safetensors") is False:
        return None
    path = Path(source) / (kwargs.get("subfolder") or "")
    single, index = path / "model.safetensors", path / "model.safetensors.index.json"
    if single.is_file():
        with safe_open(single, framework="pt", device="cpu") as weights:
            return list(weights.keys())
    if index.is_file():
        return list(json.loads(index.read_text(encoding="utf8"))["weight_map"])
    return None


def _raise_on_incomplete(info):
    problems = {k: v for k, v in info.items() if v and k in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    if problems:
        raise ValueError(f"Incomplete or mixed Pixel checkpoint; refusing partial migration: {problems}")


def _load_legacy(native_loader, source, model_args, kwargs):
    # First read the *original* architecture strictly. HF's public loader supports
    # both sharded safetensors and the binary formats allowed by the installed HF.
    options = {k: v for k, v in kwargs.items() if k in _FILE_OPTIONS}
    legacy, info = _LegacyReader.from_pretrained(source, **options, torch_dtype="auto", output_loading_info=True)
    _raise_on_incomplete(info)
    cfg = PixelConfig.from_dict(legacy.config.to_dict())
    cfg.attention_bias = True
    state = {}
    for key, tensor in legacy.state_dict().items():
        if key.startswith("blocks."):
            prefix, index, component = key.split(".", 2)
            key = f"{prefix}.{index}.{_RENAMES.get(component, component)}"
        state[key] = tensor
    # Initial conditional offsets must be *zero* for every possible earlier byte.
    # The two tables remain learnable in the converted model.
    exemplar = state["input_projection.weight"]
    for channel in ("r", "g"):
        state[f"condition_{channel}.weight"] = exemplar.new_zeros((256, cfg.hidden_size))
    del legacy
    # The converted weights are already in memory. A Hub/path argument alongside a
    # state_dict is disallowed by current Transformers. Keep placement/dtype settings.
    destination_options = {k: v for k, v in kwargs.items() if k not in _FILE_OPTIONS}
    destination_options.pop("ignore_mismatched_sizes", None)
    destination_options.pop("key_mapping", None)
    model, loading = PixelLegacyForCausalLM.from_pretrained(
        None, *model_args, config=cfg, state_dict=state,
        output_loading_info=True, **destination_options)
    _raise_on_incomplete(loading)
    return model, loading


def _load_converted(source, kwargs):
    """Load an already-converted (pre-modernization) checkpoint strictly."""
    model, info = PixelLegacyForCausalLM.from_pretrained(source, output_loading_info=True, **kwargs)
    _raise_on_incomplete(info)
    return model, info


def load_pixel_checkpoint(native_loader, pretrained_model_name_or_path=None, *model_args, **kwargs):
    """Load current, converted or original weights; preserve the caller's HF return type."""
    source = pretrained_model_name_or_path
    want_info = kwargs.pop("output_loading_info", False)
    keys = _local_header_keys(source, kwargs)
    if keys is not None and _contains_legacy(keys):
        model, info = _load_legacy(native_loader, source, model_args, kwargs)
    elif keys is not None and _contains_converted_legacy(keys):
        model, info = _load_converted(source, kwargs)
    elif keys is not None and _contains_stale_conditional(keys):
        # Pre-generalization modern checkpoint: condition_r/condition_g keys.
        model, info = _load_migrated(native_loader, source, kwargs)
    else:
        model, info = native_loader(source, *model_args, output_loading_info=True, **kwargs)
        unexpected = info.get("unexpected_keys", ())
        if _contains_legacy(unexpected) or _contains_converted_legacy(unexpected):
            # Applies to remote/variant/bin sources without a local safetensors header.
            # Never return the speculative partially initialized modern model.
            del model
            if _contains_legacy(unexpected):
                model, info = _load_legacy(native_loader, source, model_args, kwargs)
            else:
                model, info = _load_converted(source, kwargs)
        else:
            missing = [k for k in info.get("missing_keys", ()) if _REQUIRED_MODERN.fullmatch(k)]
            if missing:
                raise ValueError(f"Incomplete Pixel checkpoint; missing attention or channel weights: {missing}")
    return (model, info) if want_info else model