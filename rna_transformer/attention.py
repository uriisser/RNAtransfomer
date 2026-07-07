"""Scaled dot-product attention and multi-head attention, implemented from scratch.

This is the heart of "Attention Is All You Need" (Vaswani et al., 2017):

    Attention(Q, K, V) = softmax( Q Kᵀ / sqrt(d_k) ) V

We deliberately do *not* use ``torch.nn.MultiheadAttention`` so the mechanism is
fully visible and hackable. In the scRNA-seq setting each token is a gene, so the
attention matrix is literally a learned, per-cell gene-gene interaction map — an
attention-based proxy for the gene regulatory network.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax(QKᵀ / sqrt(d_k)) V.

    Parameters
    ----------
    q, k, v : tensors of shape ``(B, H, L, d_k)``
        Batched, multi-head query / key / value projections.
    mask : optional bool/0-1 tensor broadcastable to ``(B, H, L, L)``
        Positions that are ``0`` / ``False`` are masked out (set to -inf before
        softmax). Used to ignore padding genes.
    dropout : optional ``nn.Dropout``
        Applied to the attention weights (as in the original paper).

    Returns
    -------
    output : ``(B, H, L, d_k)`` — attention-weighted values.
    attn   : ``(B, H, L, L)``   — attention weights (for inspection / GRN readout).
    """
    d_k = q.size(-1)
    # (B, H, L, d_k) @ (B, H, d_k, L) -> (B, H, L, L)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # Use a large negative value rather than -inf to keep softmax numerically
        # stable even if an entire row is masked.
        scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)

    output = torch.matmul(attn, v)
    return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention.

    Splits ``d_model`` into ``n_heads`` subspaces, runs scaled dot-product
    attention in each, then concatenates and projects back to ``d_model``.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # One linear per projection keeps the code readable; a fused qkv is a
        # trivial optimization we skip for clarity.
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.last_attn: Optional[torch.Tensor] = None  # cached for inspection

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, d_model) -> (B, H, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H, L, d_k) -> (B, L, d_model)
        B, H, L, d_k = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * d_k)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> torch.Tensor:
        """Self-attention over ``x`` of shape ``(B, L, d_model)``.

        ``mask`` is a key-padding mask of shape ``(B, L)`` (1 = keep, 0 = pad),
        or any tensor broadcastable to ``(B, H, L, L)``.
        """
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        attn_mask = None
        if mask is not None:
            if mask.dim() == 2:
                # (B, L) key-padding mask -> (B, 1, 1, L)
                attn_mask = mask[:, None, None, :]
            else:
                attn_mask = mask

        out, attn = scaled_dot_product_attention(q, k, v, attn_mask, self.dropout)
        out = self.w_o(self._merge_heads(out))

        if need_weights:
            self.last_attn = attn.detach()
        return out
