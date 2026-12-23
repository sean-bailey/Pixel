"""Vision→text projector (plan section 6).

A small MLP mapping ViT patch features into the text model's hidden space.
Standard dense layers — not tokenizer-free, by design.
"""
import torch
import torch.nn as nn


class Projector(nn.Module):
    """``[B, P, vision_hidden] -> [B, P, text_hidden]`` via a gated-ish MLP."""

    def __init__(self, vision_hidden_size, text_hidden_size, hidden_size=None):
        super().__init__()
        inner = hidden_size or text_hidden_size
        self.proj = nn.Sequential(
            nn.Linear(vision_hidden_size, inner),
            nn.GELU(),
            nn.Linear(inner, text_hidden_size),
        )

    def forward(self, vision_features):
        if not isinstance(vision_features, torch.Tensor) or vision_features.ndim != 3:
            raise ValueError("vision_features must have shape [batch, patches, vision_hidden]")
        return self.proj(vision_features)