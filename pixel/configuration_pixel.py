from transformers import PretrainedConfig


# Plain-text chat template rendered with Jinja2 (a transformers dependency).
# Messages carry {"role", "content"}; "<image>" in content marks an image slot
# that the model fills from the `images` argument at generation time.
DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ message['role'] }}: {{ message['content'] }}\n"
    "{% endfor %}"
    "assistant: "
)


class PixelConfig(PretrainedConfig):
    model_type = "pixel"

    def __init__(
        self,
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        num_key_value_heads=None,
        intermediate_size=1536,
        max_position_embeddings=1024,
        channels=3,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rope_scaling=None,
        use_cache=False,
        attention_bias=False,
        use_vision=False,
        vision_hidden_size=1024,
        vision_layers=24,
        vision_heads=16,
        vision_patch_size=14,
        image_size=224,
        projector_hidden_size=None,
        chat_template=DEFAULT_CHAT_TEMPLATE,
        **kwargs,
    ):
        if channels < 1:
            raise ValueError("Pixel requires at least one channel (channels >= 1)")
        if hidden_size <= 0 or num_hidden_layers <= 0 or num_attention_heads <= 0:
            raise ValueError("Model dimensions must be positive")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if num_key_value_heads is not None and (
            num_key_value_heads <= 0 or num_attention_heads % num_key_value_heads
        ):
            raise ValueError(
                "num_key_value_heads must be positive and divide num_attention_heads "
                f"(got {num_key_value_heads} for {num_attention_heads} heads)"
            )
        if rope_scaling is not None:
            # Reserved for future long-context work; refuse rather than ignore.
            raise ValueError("rope_scaling is configured but not implemented; leave it null")
        if use_vision:
            if image_size % vision_patch_size:
                raise ValueError("image_size must be divisible by vision_patch_size")
            if vision_hidden_size % vision_heads:
                raise ValueError("vision_hidden_size must be divisible by vision_heads")
            if min(vision_hidden_size, vision_layers, vision_heads, vision_patch_size, image_size) <= 0:
                raise ValueError("vision dimensions must be positive")
        if intermediate_size <= 0 or max_position_embeddings <= 0:
            raise ValueError("intermediate_size and max_position_embeddings must be positive")
        if not 0.0 <= hidden_dropout < 1.0 or not 0.0 <= attention_dropout < 1.0:
            raise ValueError("Dropout probabilities must be in [0, 1)")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        # None keeps full multi-head attention (backward compatible); an integer
        # enables grouped-query attention with that many KV heads.
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.channels = channels
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        # Reserved for future long-context work; the model refuses to run with it set.
        self.rope_scaling = rope_scaling
        self.use_cache = use_cache
        # Pre-SDPA MultiheadAttention checkpoints have trained QKV/output biases.
        self.attention_bias = attention_bias
        # Vision path (Phase 3): standard ViT encoder + projector, opt-in.
        self.use_vision = use_vision
        self.vision_hidden_size = vision_hidden_size
        self.vision_layers = vision_layers
        self.vision_heads = vision_heads
        self.vision_patch_size = vision_patch_size
        self.image_size = image_size
        # None means "same as hidden_size".
        self.projector_hidden_size = projector_hidden_size
        # Chat template consumed by PixelPreTrainedModel.format_chat.
        self.chat_template = chat_template
        super().__init__(**kwargs)

    @staticmethod
    def param_count(config):
        """Arithmetic trainable-parameter count for the modern architecture.

        Includes the (tiny) tokenizer-free channel heads and conditional
        embeddings; excludes the optional vision stack. Mirrors
        ``PixelForCausalLM.__init__`` exactly — the test suite pins the two
        together on a small config. G = ``config.channels``.
        """
        h = config.hidden_size
        layers = config.num_hidden_layers
        g = config.channels
        head_dim = h // config.num_attention_heads
        kv = h if config.num_key_value_heads is None else config.num_key_value_heads * head_dim
        # Input projection (bias) + per-block norms, QKV, output, SwiGLU.
        total = g * h + h
        total += layers * (2 * h + h * (h + 2 * kv) + h * h + 3 * h * config.intermediate_size)
        total += h  # final norm
        total += g * (256 * h + 256)  # channel heads (bias)
        total += (g - 1) * 256 * h  # conditional embeddings (channel c on c-1)
        return total