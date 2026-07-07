"""Tokenization for scRNA-seq: genes are the "words", cells are the "documents".

Two pieces:

``GeneVocab``
    Maps gene names <-> integer ids, with reserved special tokens. A cell becomes
    a sequence of gene ids (the panel order is fixed, so the id sequence is shared
    across cells; only the expression values differ).

``ExpressionBinner``
    scGPT-style value binning. Raw (normalized) expression is continuous and highly
    skewed; binning it into a small ordinal vocabulary makes it embeddable like a
    token and robust to library-size noise. Bin 0 is reserved for "not expressed"
    (exact zero), and the remaining bins are equal-frequency (quantile) over the
    nonzero values fit on a reference set.

The model can consume expression either as continuous scalars (see
``ModelConfig.expr_encoder="continuous"``) or as these discrete bins
(``expr_encoder="binned"``). The binner is what powers the discrete path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

# Reserved token names -> ids. Kept at the front of the vocabulary.
SPECIAL_TOKENS = ["<pad>", "<cls>", "<mask>"]


@dataclass
class GeneVocab:
    """Bidirectional gene-name / id mapping with reserved special tokens."""

    gene_names: List[str]
    _stoi: Dict[str, int] = field(default_factory=dict, repr=False)
    _itos: List[str] = field(default_factory=list, repr=False)

    def __post_init__(self):
        tokens = list(SPECIAL_TOKENS) + list(self.gene_names)
        self._itos = tokens
        self._stoi = {tok: i for i, tok in enumerate(tokens)}

    @classmethod
    def from_names(cls, gene_names: Sequence[str]) -> "GeneVocab":
        return cls(gene_names=list(gene_names))

    def __len__(self) -> int:
        return len(self._itos)

    @property
    def pad_id(self) -> int:
        return self._stoi["<pad>"]

    @property
    def cls_id(self) -> int:
        return self._stoi["<cls>"]

    @property
    def mask_id(self) -> int:
        return self._stoi["<mask>"]

    @property
    def n_special(self) -> int:
        return len(SPECIAL_TOKENS)

    def gene_id(self, name: str) -> int:
        return self._stoi[name]

    def name(self, idx: int) -> str:
        return self._itos[idx]

    def gene_ids(self) -> np.ndarray:
        """Ids of the real genes (excludes special tokens), in panel order."""
        return np.arange(self.n_special, len(self), dtype=np.int64)

    def encode(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self._stoi[n] for n in names], dtype=np.int64)


class ExpressionBinner:
    """Equal-frequency binning of expression values, with zeros in bin 0."""

    def __init__(self, n_bins: int = 51):
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2 (bin 0 is reserved for zeros)")
        self.n_bins = n_bins
        # Bin edges over the *nonzero* values; length (n_bins - 1) edges define
        # (n_bins - 1) nonzero bins (ids 1..n_bins-1). Fit lazily.
        self.edges: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "ExpressionBinner":
        """Fit quantile edges on nonzero values of ``x`` (any shape)."""
        flat = np.asarray(x, dtype=np.float64).ravel()
        nonzero = flat[flat > 0]
        if nonzero.size == 0:
            # Degenerate all-zero reference; edges are irrelevant.
            self.edges = np.zeros(self.n_bins - 2, dtype=np.float64)
            return self
        # (n_bins - 1) nonzero bins => (n_bins - 2) interior quantile edges.
        qs = np.linspace(0.0, 1.0, self.n_bins - 1)[1:-1]
        self.edges = np.quantile(nonzero, qs)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map values to integer bins in ``[0, n_bins)``. Zeros -> 0."""
        if self.edges is None:
            raise RuntimeError("ExpressionBinner must be .fit() before .transform()")
        x = np.asarray(x, dtype=np.float64)
        # searchsorted over interior edges gives nonzero-bin index in [0, n_bins-2],
        # shift by +1 so nonzero bins are ids 1..n_bins-1.
        bins = np.searchsorted(self.edges, x, side="right") + 1
        bins[x <= 0] = 0
        return bins.astype(np.int64)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
