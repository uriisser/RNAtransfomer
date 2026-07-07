"""The perturbation-prediction transformer.

Problem framing
---------------
Given a *control* cell's expression profile and a *perturbation* (which gene is
knocked out / over-expressed), predict the cell's *post-perturbation* profile.

Each gene in the panel is one token. A token embedding is the sum of three parts:

    token = gene_identity_embedding      (which gene this is)
          + expression_embedding         (its control expression, continuous or binned)
          + perturbation_embedding        (is this gene perturbed, and in which direction)

The transformer encoder mixes information across genes via self-attention — this
is where the "gene regulatory grammar" is learned: a perturbation to gene A can
propagate to its downstream targets through the attention maps. A per-gene output
head then reads each gene's contextualized embedding and predicts its perturbed
expression (regression). We predict the *delta* from control by default, which is
an easier target and the quantity of biological interest.

Perturbation codes (per gene, per cell)
    0 = unperturbed, 1 = knocked down / out, 2 = over-expressed / activated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .transformer import TransformerEncoder

# Perturbation direction vocabulary.
PERT_NONE, PERT_DOWN, PERT_UP = 0, 1, 2
N_PERT_STATES = 3


@dataclass
class ModelConfig:
    n_genes: int                     # number of genes in the panel (sequence length)
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    expr_encoder: str = "continuous"  # "continuous" (MLP) or "binned" (embedding)
    n_bins: int = 51                  # only used when expr_encoder == "binned"
    predict_delta: bool = True        # head predicts (perturbed - control) if True


class ContinuousValueEncoder(nn.Module):
    """Encode a scalar expression value into ``d_model`` (scGPT-style MLP)."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) -> (B, L, d_model)
        return self.net(x.unsqueeze(-1))


class PerturbationTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = config

        # Gene identity: one learned vector per gene position. This replaces
        # positional encoding — genes are a set, identified by *which* gene, not
        # by order.
        self.gene_emb = nn.Embedding(c.n_genes, c.d_model)

        if c.expr_encoder == "continuous":
            self.expr_encoder: nn.Module = ContinuousValueEncoder(c.d_model, c.dropout)
        elif c.expr_encoder == "binned":
            self.expr_encoder = nn.Embedding(c.n_bins, c.d_model)
        else:
            raise ValueError(f"unknown expr_encoder: {c.expr_encoder!r}")

        # Perturbation flag embedding (none / down / up).
        self.pert_emb = nn.Embedding(N_PERT_STATES, c.d_model)

        self.encoder = TransformerEncoder(
            d_model=c.d_model,
            n_heads=c.n_heads,
            d_ff=c.d_ff,
            n_layers=c.n_layers,
            dropout=c.dropout,
        )

        # Per-gene scalar output head.
        self.head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model),
            nn.GELU(),
            nn.Linear(c.d_model, 1),
        )

        self.register_buffer(
            "gene_index", torch.arange(c.n_genes), persistent=False
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def encode_tokens(
        self,
        expr: torch.Tensor,
        pert_flags: torch.Tensor,
    ) -> torch.Tensor:
        """Build the (B, L, d_model) input embedding sequence."""
        B, L = expr.shape
        gene_ids = self.gene_index[:L].unsqueeze(0).expand(B, L)  # (B, L)
        tok = self.gene_emb(gene_ids)

        if self.config.expr_encoder == "continuous":
            tok = tok + self.expr_encoder(expr.float())
        else:  # binned: expr holds integer bin ids
            tok = tok + self.expr_encoder(expr.long())

        tok = tok + self.pert_emb(pert_flags.long())
        return tok

    def forward(
        self,
        expr: torch.Tensor,
        pert_flags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> torch.Tensor:
        """Predict post-perturbation expression.

        Parameters
        ----------
        expr : ``(B, L)`` control expression (continuous values, or bin ids if
            ``expr_encoder="binned"``).
        pert_flags : ``(B, L)`` long tensor in {0,1,2} marking the perturbed gene(s).
        mask : optional ``(B, L)`` key-padding mask (1 = keep).

        Returns
        -------
        ``(B, L)`` predicted post-perturbation expression. If
        ``config.predict_delta`` is True the head predicts the delta and we add
        back the control ``expr`` (only meaningful for the continuous encoder).
        """
        tok = self.encode_tokens(expr, pert_flags)
        h = self.encoder(tok, mask=mask, need_weights=need_weights)
        out = self.head(h).squeeze(-1)  # (B, L)

        if self.config.predict_delta and self.config.expr_encoder == "continuous":
            out = out + expr.float()
        return out

    @torch.no_grad()
    def gene_attention(
        self, expr: torch.Tensor, pert_flags: torch.Tensor
    ) -> torch.Tensor:
        """Return the mean (over heads & layers) gene-gene attention map.

        Shape ``(B, L, L)`` — a data-driven, attention-based read-out of the
        regulatory relationships the model uses. Row i attends to the genes that
        inform gene i's predicted response.
        """
        self.eval()
        self.forward(expr, pert_flags, need_weights=True)
        maps = [m for m in self.encoder.attention_maps() if m is not None]
        stacked = torch.stack(maps, dim=0)          # (layers, B, H, L, L)
        return stacked.mean(dim=(0, 2))             # (B, L, L)
