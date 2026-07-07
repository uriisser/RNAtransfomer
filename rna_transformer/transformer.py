"""Transformer encoder blocks built on the from-scratch attention module.

We use a *pre-norm* encoder (LayerNorm before each sub-layer), which trains more
stably than the original post-norm formulation for deep stacks. The encoder is
permutation-equivariant over the gene axis on purpose: gene identity is injected
by a learned gene embedding in the model, not by sinusoidal position encoding,
because genes have no natural sequential order.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class PositionwiseFeedForward(nn.Module):
    """The token-wise MLP: Linear -> activation -> Dropout -> Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1,
                 activation: str = "gelu"):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.act(self.linear1(x))))


class EncoderLayer(nn.Module):
    """A single pre-norm transformer encoder block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> torch.Tensor:
        # Pre-norm residual connections.
        x = x + self.dropout(self.self_attn(self.norm1(x), mask, need_weights))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    """Stack of ``n_layers`` encoder blocks with a final LayerNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask, need_weights)
        return self.norm(x)

    def attention_maps(self):
        """Return the cached attention weights from each layer (post-forward).

        Only populated when the last forward pass used ``need_weights=True``.
        Each entry is ``(B, H, L, L)`` — a per-cell gene-gene attention map.
        """
        return [layer.self_attn.last_attn for layer in self.layers]
