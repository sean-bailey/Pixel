"""Standard ViT-style vision encoder (plan section 6).

This module is NOT tokenizer-free: images become patch embeddings, exactly as
in conventional vision transformers. The text path remains tokenizer-free RGB.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_pixel import RMSNorm, SwiGLU


class VisionBlock(nn.Module):
    """Pre-norm bidirectional transformer block (no causal mask inside an image)."""

    def __init__(self, hidden_size, num_heads, intermediate_size, attention_dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm1 = RMSNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_dropout = attention_dropout
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLU(hidden_size, intermediate_size)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (batch, length, self.num_heads, self.head_dim)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        attended = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        x = x + self.out_proj(attended)
        return x + self.mlp(self.norm2(x))


class ViTEncoder(nn.Module):
    """Patch-embed + learned positions + pre-norm blocks + final norm.

    Input images are ``[batch, num_images, 3, height, width]`` in any real
    range; output is ``[batch, num_images * num_patches, hidden_size]``.
    """

    def __init__(self, image_size=224, patch_size=14, hidden_size=1024,
                 num_layers=24, num_heads=16, mlp_ratio=4, attention_dropout=0.0):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.positions = nn.Embedding(self.num_patches, hidden_size)
        self.blocks = nn.ModuleList(
            VisionBlock(hidden_size, num_heads, int(hidden_size * mlp_ratio),
                        attention_dropout=attention_dropout)
            for _ in range(num_layers))
        self.norm = RMSNorm(hidden_size)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.positions.weight, mean=0.0, std=0.02)

    def forward(self, images):
        if not isinstance(images, torch.Tensor) or images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape [batch, num_images, 3, height, width]")
        batch, num_images, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image height and width must be divisible by patch_size")
        patches_y, patches_x = height // self.patch_size, width // self.patch_size
        if patches_y * patches_x != self.num_patches:
            raise ValueError(
                f"image geometry {height}x{width} yields {patches_y * patches_x} patches; "
                f"the encoder was built for {self.num_patches} (image_size={self.image_size})")
        flat = images.reshape(batch * num_images, 3, height, width)
        tokens = self.patch_embed(flat / 127.5 - 1.0)  # [-1, 1], like the text path
        tokens = tokens.flatten(2).transpose(1, 2)  # [B*I, num_patches, hidden]
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        tokens = tokens + self.positions(positions).unsqueeze(0)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return tokens.reshape(batch, num_images * self.num_patches, self.hidden_size)