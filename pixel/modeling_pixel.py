import math
import operator
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_pixel import PixelConfig


def _torch_supports_sdpa_gqa():
    """SDPA grew native grouped-query attention (enable_gqa) in torch 2.5."""
    try:
        major, minor = (int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= (2, 5)


_SDPA_SUPPORTS_GQA = _torch_supports_sdpa_gqa()


def _assert_rope_unscaled(config):
    """Refuse rope scaling instead of silently ignoring it.

    Reads go through ``__dict__`` on purpose: transformers 5 turns the
    ``rope_scaling`` attribute into a deprecated computed property that is
    non-None even when nothing was configured, so attribute reads cannot
    distinguish "set" from "unset" across versions.
    """
    fields = getattr(config, "__dict__", {})
    if fields.get("rope_scaling") is not None:
        raise ValueError("rope_scaling is configured but not implemented; leave it null")
    params = fields.get("rope_parameters")
    if isinstance(params, dict) and params.get("rope_type", "default") != "default":
        raise ValueError("rope_parameters scaling is configured but not implemented; leave it default")


def rotary_embedding(seq_len, head_dim, base, device, dtype):
    """Cosine/sine tables for rotary embeddings, NeoX/HF pair layout.

    Returns ``(cos, sin)``, each ``[seq_len, head_dim]``, where the second half
    of each row repeats the first half (pairs are ``(i, i + head_dim // 2)``).
    """
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE")
    # Trig in the target precision (fp32 floor for fp16/bf16, whose trig is unstable).
    compute = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=compute) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=compute)
    freqs = positions.unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(dtype)
    sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(dtype)
    return cos, sin


def apply_rotary_emb(x, cos, sin):
    """Rotate the last dimension of ``x`` (``[..., L, D]``) by ``[L, D]`` tables."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class RMSNorm(nn.Module):
    """Root-mean-square layer norm: unit RMS with a learnable per-feature scale."""

    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        input_dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(input_dtype)


class SwiGLU(nn.Module):
    """Gated MLP: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, hidden_size, intermediate_size, dropout=0.0):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class PixelPreTrainedModel(PreTrainedModel):
    """Shared G-channel head, loss and generation for Pixel models.

    A pixel carries ``config.channels`` (G) bytes; channel c is conditioned on
    channel c-1 through the ``condition_1 … condition_{G-1}`` embeddings.
    Subclasses provide ``_encode`` (the sequence encoder). The modern model
    (:class:`PixelForCausalLM`) and the preserved pre-modernization architecture
    (:class:`pixel.legacy.PixelLegacyForCausalLM`) differ only there.
    """

    config_class = PixelConfig
    base_model_prefix = "pixel"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    # Trainer's token-count heuristic assumes a 2-D token-label tensor.
    accepts_loss_kwargs = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    @staticmethod
    def _validate_bytes(values, name, allow_ignore=False):
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if values.is_complex() or values.dtype == torch.bool:
            raise TypeError(f"{name} must contain real integer byte values")
        if values.dtype == torch.uint8:
            return
        if values.is_floating_point():
            valid = (values == values.trunc())
        else:
            # Widen unsigned and narrow integer dtypes before comparisons.
            values = values.long()
            valid = None
        in_range = (values >= 0) & (values <= 255)
        if allow_ignore:
            in_range |= values == -100
        if valid is not None:
            in_range &= valid
        if not torch.all(in_range):
            suffix = " or -100" if allow_ignore else ""
            raise ValueError(f"{name} must contain whole bytes in [0, 255]{suffix}")

    def _condition(self, channel):
        """Conditional embedding applied after choosing channel ``channel``.

        Channel c conditions on channel c-1, so the embedding registered after
        channel c is ``condition_{c+1}``. The legacy route overrides this to
        keep its historical ``condition_r``/``condition_g`` names.
        """
        return getattr(self, f"condition_{channel + 1}")

    def _hidden(self, pixel_values, images=None, image_split=None):
        channels = self.config.channels
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 3 or pixel_values.shape[-1] != channels:
            raise ValueError(f"pixel_values must have shape [batch, sequence, {channels}]")
        _, length, _ = pixel_values.shape
        if length == 0:
            raise ValueError("pixel_values sequence must not be empty")
        if length > self.config.max_position_embeddings:
            raise ValueError(f"Sequence length {length} exceeds max_position_embeddings={self.config.max_position_embeddings}")
        self._validate_bytes(pixel_values, "pixel_values")
        if images is not None:
            if not isinstance(images, torch.Tensor) or images.ndim != 5 or images.shape[2] != 3:
                raise ValueError("images must have shape [batch, num_images, 3, height, width]")
            if images.shape[0] != pixel_values.shape[0]:
                raise ValueError("images batch size must match pixel_values batch size")
            if images.shape[1] == 0:
                raise ValueError("images must contain at least one image")
        return self._encode(pixel_values, images=images, image_split=image_split)

    def _text_aligned(self, hidden, pixel_values, images, image_split):
        """Drop image-feature positions so hidden aligns 1:1 with text pixels."""
        length = pixel_values.shape[1]
        extra = hidden.shape[1] - length
        if extra == 0:
            return hidden
        split = length if image_split is None else image_split
        if not 0 <= split <= length:
            raise ValueError("image_split must be in [0, sequence length]")
        indices = torch.cat((torch.arange(split, device=hidden.device),
                             torch.arange(split + extra, length + extra, device=hidden.device)))
        return hidden.index_select(1, indices)

    def _channel_logits(self, hidden, rgb_targets=None, greedy_last=False):
        """Return conditionals under the supplied channels or the greedy choices.

        Chain-rule loop: channel c is scored from the hidden state accumulated
        with the conditionals of channels < c. For G=3 this reproduces the
        original red→green→blue formula op-for-op (bit-identical).
        """
        def channel_choice(scores, channel):
            if rgb_targets is None:
                return scores.argmax(-1)
            observed = rgb_targets[..., channel].long()
            if greedy_last:
                return torch.cat((observed, scores[:, -1:].argmax(-1)), dim=1)
            return observed

        channels = self.config.channels
        logits = []
        accumulated = hidden
        for channel in range(channels):
            scores = self.channel_heads[channel](accumulated)
            logits.append(scores)
            if channel + 1 < channels:
                accumulated = accumulated + self._condition(channel)(channel_choice(scores, channel))
        return torch.stack(logits, dim=-2)

    def forward(self, pixel_values=None, labels=None, images=None, image_split=None, **kwargs):
        """Logits at position t predict pixel t+1.

        For labeled positions, G/B condition on the observed next R/G. An ignored
        target (-100) is never scored, but its input byte remains available as
        conditioning for other observed channels. With no label (including the
        last position), G/B condition on greedy preceding channels. Those logits
        describe conditionals along one decoding path, not marginal probabilities.
        Loss is the mean negative log probability over scored bytes in this batch.

        With ``images`` ([batch, num_images, 3, H, W]), image features are
        inserted after text pixel ``image_split`` (default: at the end). Logits
        and loss stay aligned with the text pixels; image positions are context.
        """
        hidden = self._hidden(pixel_values, images=images, image_split=image_split)
        if images is not None:
            hidden = self._text_aligned(hidden, pixel_values, images, image_split)
        if labels is None:
            return CausalLMOutput(logits=self._channel_logits(hidden))
        if not isinstance(labels, torch.Tensor) or labels.shape != pixel_values.shape:
            raise ValueError(
                f"labels must have the same [batch, sequence, {self.config.channels}] shape as pixel_values")
        self._validate_bytes(labels, "labels", allow_ignore=True)
        targets = labels[:, 1:].long()
        observed = targets != -100
        conditioning = torch.where(observed, targets, pixel_values[:, 1:].long())
        logits = self._channel_logits(hidden, conditioning, greedy_last=True)
        # Pad the small targets so flattening never copies the full logits tensor.
        shifted = F.pad(targets, (0, 0, 0, 1), value=-100)
        nll = F.cross_entropy(logits.reshape(-1, 256).float(), shifted.reshape(-1),
                              ignore_index=-100, reduction="sum")
        loss = nll / observed.sum().clamp_min(1)
        return CausalLMOutput(loss=loss, logits=logits)

    @staticmethod
    def _generation_options(max_new_pixels, temperature, top_k):
        max_new_pixels, top_k = operator.index(max_new_pixels), operator.index(top_k)
        if max_new_pixels < 0 or top_k < 0:
            raise ValueError("max_new_pixels and top_k must be >= 0")
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        return max_new_pixels, temperature, min(top_k, 256)

    @staticmethod
    def _sample(logits, temperature, top_k, do_sample):
        if not do_sample:
            return logits.argmax(dim=-1)
        scores = logits.float()
        scores = (scores - scores.max(dim=-1, keepdim=True).values) / temperature
        if top_k:
            scores, indices = scores.topk(top_k, dim=-1)
            choice = torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)
            return indices.gather(-1, choice).squeeze(-1)
        return torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).squeeze(-1)

    def _draw_pixel(self, context, temperature, top_k, do_sample, known=None,
                    images=None, image_split=None):
        if images is not None and context.shape[1] > self.config.max_position_embeddings:
            raise ValueError("generation context with images exceeds max_position_embeddings")
        h = self._encode(context[:, -self.config.max_position_embeddings:],
                         images=images, image_split=image_split)[:, -1]
        channels = self.config.channels
        k = 0 if known is None else known.size(1)
        pixel = []
        for channel in range(channels):
            if channel < k:
                value = known[:, channel]
            else:
                value = self._sample(self.channel_heads[channel](h), temperature, top_k, do_sample)
            pixel.append(value)
            if channel + 1 < channels:
                h = h + self._condition(channel)(value)
        return torch.stack(pixel, dim=-1).to(context.dtype).unsqueeze(1)

    @contextmanager
    def _generation_mode(self):
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            yield
        finally:
            for module, mode in modes:
                module.training = mode

    @torch.no_grad()
    def generate_pixels(self, pixel_values, max_new_pixels=64, temperature=0.8, top_k=40,
                        do_sample=True, images=None, image_split=None):
        steps, temperature, top_k = self._generation_options(max_new_pixels, temperature, top_k)
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim not in (2, 3) or pixel_values.shape[-1] != self.config.channels:
            raise ValueError(f"prompt must have shape [sequence, {self.config.channels}] or [batch, sequence, {self.config.channels}]")
        out = pixel_values.unsqueeze(0) if pixel_values.ndim == 2 else pixel_values
        if not out.size(1):
            raise ValueError("a nonempty prompt is required")
        self._validate_bytes(out, "prompt")
        if steps and not out.is_floating_point() and torch.iinfo(out.dtype).max < 255:
            raise TypeError("prompt dtype must represent every byte from 0 to 255")
        out = out.to(device=self.input_projection.weight.device)
        split = out.size(1) if image_split is None else image_split
        with self._generation_mode():
            for _ in range(steps):
                out = torch.cat((out, self._draw_pixel(out, temperature, top_k, do_sample,
                                                       images=images, image_split=split)), dim=1)
        return out

    @torch.no_grad()
    def generate_text(self, prompt, max_new_pixels=64, temperature=0.8,
                      top_k=40, do_sample=True, trim_padding=False,
                      images=None, image_split=None):
        """Append up to G * max_new_pixels sampled bytes before optional NUL trimming.

        Preserve all prompt bytes. For incomplete pixels, supply the already-known
        channels as conditions. A prompt shorter than one pixel has no complete
        preceding pixel, so use a single zero G-byte context as an explicit start
        convention.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        steps, temperature, top_k = self._generation_options(max_new_pixels, temperature, top_k)
        raw = prompt.encode("utf-8")
        if not steps:
            return prompt
        if not raw:
            raise ValueError("a nonempty prompt is required")
        channels = self.config.channels
        device = self.input_projection.weight.device
        split = len(raw) // channels * channels
        context = torch.tensor(list(raw[:split] or bytes(channels)), dtype=torch.uint8, device=device).reshape(1, -1, channels)
        remainder = len(raw) - split
        known = torch.tensor(list(raw[split:]), dtype=torch.long, device=device).reshape(1, remainder)
        generated = []
        # Images sit directly after the prompt; generation continues after them.
        img_split = None if images is None else (
            context.shape[1] if image_split is None else image_split)
        with self._generation_mode():
            for step in range(steps + bool(remainder)):
                pixel = self._draw_pixel(context, temperature, top_k, do_sample,
                                         known=known if step == 0 and remainder else None,
                                         images=images, image_split=img_split)
                generated.append(pixel)
                context = torch.cat((context[:, -self.config.max_position_embeddings:], pixel), dim=1)
        continuation = torch.cat(generated, dim=1).flatten()[remainder:remainder + channels * steps]
        tail = bytes(continuation.tolist())
        if trim_padding:
            tail = tail.rstrip(b"\0")
        return prompt + tail.decode("utf-8", errors="replace")

    def format_chat(self, messages, images=None):
        """Render ``messages`` ({role, content}) through the config chat template.

        ``<image>`` markers survive only when ``images`` is supplied; otherwise
        they are dropped so the pixel prompt stays clean. Feed the result to
        ``generate_text`` together with ``images``.
        """
        from jinja2 import Template

        template = getattr(self.config, "chat_template", None)
        if not template:
            raise ValueError("this checkpoint has no chat_template configured")
        text = Template(template).render(messages=messages)
        if images is None:
            text = text.replace("<image>", "")
        return text


class PixelBlock(nn.Module):
    """Pre-norm causal block: RoPE + grouped-query SDPA + SwiGLU, on RMSNorm."""

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = h // self.num_heads
        self.num_key_value_heads = getattr(config, "num_key_value_heads", None) or self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        kv_dim = self.num_key_value_heads * self.head_dim
        self.norm1 = RMSNorm(h, eps=config.rms_norm_eps)
        self.qkv = nn.Linear(h, h + 2 * kv_dim, bias=config.attention_bias)
        self.out_proj = nn.Linear(h, h, bias=config.attention_bias)
        self.attn_dropout = config.attention_dropout
        self.resid_dropout = nn.Dropout(config.hidden_dropout)
        self.norm2 = RMSNorm(h, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(h, config.intermediate_size, dropout=config.hidden_dropout)

    def forward(self, hidden_states, cos, sin):
        batch, length, width = hidden_states.shape
        kv_dim = self.num_key_value_heads * self.head_dim
        qkv = self.qkv(self.norm1(hidden_states))
        q, k, v = qkv.split((width, kv_dim, kv_dim), dim=-1)
        q = q.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        attention = {"dropout_p": self.attn_dropout if self.training else 0.0, "is_causal": True}
        if self.num_key_value_groups > 1:
            if _SDPA_SUPPORTS_GQA:
                attention["enable_gqa"] = True
            else:
                k = k.repeat_interleave(self.num_key_value_groups, dim=1)
                v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, **attention)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        hidden_states = hidden_states + self.resid_dropout(self.out_proj(attended))
        return hidden_states + self.mlp(self.norm2(hidden_states))


class PixelForCausalLM(PixelPreTrainedModel):
    """Autoregressive byte LM with a chain-rule conditional channel head.

    A pixel carries G = ``config.channels`` bytes; the factorization is
    p(c0..c_{G-1}|context) = prod_c p(c_i | context, c_<i). G=3 reproduces the
    original RGB factorization p(R,G,B|context) exactly.

    Phase 1 architecture: RoPE positions, RMSNorm, SwiGLU MLP and optional
    grouped-query attention. The pre-modernization architecture is preserved in
    :class:`pixel.legacy.PixelLegacyForCausalLM` for old checkpoints.
    """

    def __init__(self, config):
        super().__init__(config)
        _assert_rope_unscaled(config)
        h = config.hidden_size
        g = config.channels
        self.input_projection = nn.Linear(g, h)
        self.blocks = nn.ModuleList(PixelBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(g))
        self.gradient_checkpointing = False
        # Registration order must match the pre-generalization model for G=3
        # (condition_r then condition_g) so seeded init stays bit-identical.
        for channel in range(g - 1):
            setattr(self, f"condition_{channel + 1}", nn.Embedding(256, h))
        if config.use_vision:
            from .projector import Projector
            from .vision import ViTEncoder
            self.vision_encoder = ViTEncoder(
                image_size=config.image_size, patch_size=config.vision_patch_size,
                hidden_size=config.vision_hidden_size, num_layers=config.vision_layers,
                num_heads=config.vision_heads)
            self.projector = Projector(config.vision_hidden_size, h,
                                       hidden_size=config.projector_hidden_size)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        from .legacy import load_pixel_checkpoint
        return load_pixel_checkpoint(super().from_pretrained, *args, **kwargs)

    def _encode(self, pixel_values, images=None, image_split=None):
        """Encode an already-validated, nonempty window.

        With ``images``, projected image features are inserted after text pixel
        ``image_split`` (default: at the end), LLaVA-style: text before the
        split is causally blind to the images; text after them can attend.
        """
        x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        if images is not None:
            if not getattr(self.config, "use_vision", False):
                raise ValueError("this model has no vision encoder (use_vision is off)")
            split = x.shape[1] if image_split is None else image_split
            split = max(0, min(split, x.shape[1]))
            vision = self.projector(self.vision_encoder(images.to(x.dtype)))
            x = torch.cat((x[:, :split], vision.to(x.dtype), x[:, split:]), dim=1)
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        cos, sin = rotary_embedding(x.shape[1], head_dim,
                                    self.config.rope_theta, x.device, x.dtype)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                # transformers >= 5 only installs _gradient_checkpointing_func
                # via gradient_checkpointing_enable(); fall back to torch's.
                fn = getattr(self, "_gradient_checkpointing_func", None)
                if fn is None:
                    from torch.utils.checkpoint import checkpoint as fn
                x = fn(block.__call__, x, cos, sin)
            else:
                x = block(x, cos, sin)
        return self.norm(x)