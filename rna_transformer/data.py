"""Data layer: a synthetic gene-regulatory-network simulator + real-data loader.

Why a simulator?
    Real Perturb-seq data (GEO, CZ CELLxGENE) is many gigabytes and unpaired.
    To make the whole pipeline runnable and *verifiable* out of the box, we
    generate paired (control, perturbed) profiles from a known random GRN. Because
    the ground-truth regulatory matrix is known, we can pose a genuinely hard,
    learnable task: train on some gene knockouts and test generalization to
    *held-out* knockouts the model has never seen.

The GRN model
    A sparse linear-threshold recurrent system:  x <- relu(b + W xᵀ + eps),
    iterated to steady state. ``W[i, j]`` is the regulatory effect of gene j on
    gene i. A perturbation *pins* a gene's value every iteration:
        knockdown -> pin to 0  (its outgoing regulation vanishes automatically),
        over-expr -> pin high.
    Control and perturbed profiles for a cell share the same noise ``eps``, so the
    delta between them is caused purely by the perturbation — clean supervision.

Real data
    ``load_h5ad_perturbation`` reads an AnnData ``.h5ad`` (the format CZ CELLxGENE
    and most GEO Perturb-seq depositions use), selects highly-variable genes, and
    builds control->perturbed training pairs in the GEARS style.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import PERT_NONE, PERT_DOWN, PERT_UP


# --------------------------------------------------------------------------- #
# Synthetic gene regulatory network
# --------------------------------------------------------------------------- #
class GRNSimulator:
    """Simulate paired control / perturbed single-cell expression from a GRN."""

    def __init__(
        self,
        n_genes: int = 200,
        density: float = 0.05,
        spectral_radius: float = 0.7,
        overexpr_level: float = 5.0,
        seed: int = 0,
    ):
        self.n_genes = n_genes
        self.overexpr_level = overexpr_level
        rng = np.random.default_rng(seed)
        self.rng = rng

        # Sparse signed regulatory matrix W (no self-loops).
        mask = rng.random((n_genes, n_genes)) < density
        np.fill_diagonal(mask, False)
        weights = rng.normal(0.0, 1.0, size=(n_genes, n_genes))
        W = np.where(mask, weights, 0.0)

        # Rescale to a target spectral radius so the recurrence is stable.
        eigmax = np.max(np.abs(np.linalg.eigvals(W)))
        if eigmax > 0:
            W *= spectral_radius / eigmax
        self.W = W.astype(np.float32)

        # Baseline production per gene (nonnegative).
        self.baseline = np.abs(rng.normal(1.0, 0.5, size=n_genes)).astype(np.float32)

    def _propagate(
        self,
        eps: np.ndarray,
        pert_gene: Optional[np.ndarray] = None,
        pert_type: Optional[np.ndarray] = None,
        n_iter: int = 40,
    ) -> np.ndarray:
        """Iterate x <- relu(b + x Wᵀ + eps) to steady state, pinning perturbed genes.

        ``eps`` is ``(B, G)``. ``pert_gene``/``pert_type`` are ``(B,)`` or None.
        """
        B = eps.shape[0]
        x = np.maximum(self.baseline[None] + eps, 0.0)
        rows = np.arange(B)
        for _ in range(n_iter):
            x = np.maximum(self.baseline[None] + x @ self.W.T + eps, 0.0)
            if pert_gene is not None:
                pin = np.zeros(B, dtype=np.float32)
                pin[pert_type == PERT_UP] = self.overexpr_level
                active = pert_type != PERT_NONE
                x[rows[active], pert_gene[active]] = pin[active]
        return x

    def sample(
        self,
        n_cells: int,
        pert_genes: Optional[np.ndarray] = None,
        noise_scale: float = 0.5,
        measurement_noise: float = 0.1,
        knockdown_fraction: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate paired control/perturbed cells.

        Parameters
        ----------
        n_cells : number of cells (each gets one perturbation).
        pert_genes : pool of gene indices allowed to be perturbed. Defaults to all
            genes. Restrict this to hold perturbations out for generalization tests.
        knockdown_fraction : fraction of perturbations that are knockdowns
            (the rest are over-expressions).

        Returns
        -------
        control : ``(n_cells, G)`` log1p-normalized control expression.
        perturbed : ``(n_cells, G)`` log1p-normalized perturbed expression.
        pert_gene : ``(n_cells,)`` perturbed gene index.
        pert_type : ``(n_cells,)`` perturbation direction (1=down, 2=up).
        """
        if pert_genes is None:
            pert_genes = np.arange(self.n_genes)
        pert_genes = np.asarray(pert_genes)

        eps = self.rng.normal(0.0, noise_scale, size=(n_cells, self.n_genes)).astype(
            np.float32
        )
        pert_gene = self.rng.choice(pert_genes, size=n_cells)
        pert_type = np.where(
            self.rng.random(n_cells) < knockdown_fraction, PERT_DOWN, PERT_UP
        ).astype(np.int64)

        control = self._propagate(eps)
        perturbed = self._propagate(eps, pert_gene, pert_type)

        # Multiplicative measurement noise, then log1p (expression-like scaling).
        def observe(x):
            noisy = x * (1.0 + self.rng.normal(0, measurement_noise, size=x.shape))
            return np.log1p(np.maximum(noisy, 0.0)).astype(np.float32)

        return observe(control), observe(perturbed), pert_gene, pert_type


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@dataclass
class PerturbationDataset(Dataset):
    """Wraps paired control/perturbed arrays as a PyTorch dataset.

    Each item yields ``(model_input, pert_flags, target, control)`` where:
      * ``model_input`` is what the model sees — the continuous control profile,
        or its discretized bin ids when ``model_input`` is supplied separately;
      * ``pert_flags`` is a per-gene ``{0,1,2}`` vector (nonzero only at the
        perturbed gene);
      * ``target`` is the perturbed profile (continuous);
      * ``control`` is the continuous control profile, kept for delta metrics even
        when the model input is binned.

    Pass ``model_input`` to decouple the model's input representation from the
    continuous control used for evaluation (e.g. binned tokens). If omitted, the
    model input *is* the continuous control.
    """

    control: np.ndarray      # (N, G) continuous control expression
    perturbed: np.ndarray    # (N, G) continuous perturbed expression (target)
    pert_gene: np.ndarray    # (N,)
    pert_type: np.ndarray    # (N,)
    model_input: Optional[np.ndarray] = None  # (N, G) what the model sees; defaults to control

    def __post_init__(self):
        self.n_genes = self.control.shape[1]
        mi = self.control if self.model_input is None else self.model_input
        self._input = torch.as_tensor(mi, dtype=torch.float32)
        self._control = torch.as_tensor(self.control, dtype=torch.float32)
        self._perturbed = torch.as_tensor(self.perturbed, dtype=torch.float32)
        self._pert_gene = torch.as_tensor(self.pert_gene, dtype=torch.long)
        self._pert_type = torch.as_tensor(self.pert_type, dtype=torch.long)

    def __len__(self) -> int:
        return self._control.shape[0]

    def __getitem__(self, i: int):
        flags = torch.zeros(self.n_genes, dtype=torch.long)
        flags[self._pert_gene[i]] = self._pert_type[i]
        return self._input[i], flags, self._perturbed[i], self._control[i]


# --------------------------------------------------------------------------- #
# Real-data loader (optional; requires anndata)
# --------------------------------------------------------------------------- #
def load_h5ad_perturbation(
    path: str,
    n_hvg: int = 512,
    condition_key: str = "condition",
    control_label: str = "ctrl",
    max_cells_per_condition: int = 500,
    seed: int = 0,
) -> Tuple[PerturbationDataset, List[str]]:
    """Load a Perturb-seq ``.h5ad`` into a ``PerturbationDataset`` (GEARS style).

    Expects ``adata.obs[condition_key]`` to contain a control label (e.g. ``ctrl``)
    and perturbation labels of the form ``GENE`` or ``GENE+ctrl`` / ``GENEA+GENEB``.
    Perturbed cells are randomly paired with control cells as model input.

    Requires ``anndata`` (and typically ``scanpy``); install with
    ``pip install anndata scanpy``. Returns the dataset and the gene-name panel.
    """
    try:
        import anndata as ad
    except ImportError as e:  # pragma: no cover - exercised only with real data
        raise ImportError(
            "load_h5ad_perturbation requires `anndata`. "
            "Install with: pip install anndata scanpy"
        ) from e

    rng = np.random.default_rng(seed)
    adata = ad.read_h5ad(path)

    # Dense, log1p-normalized matrix.
    X = adata.X
    X = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    if X.max() > 50:  # looks like raw counts -> normalize + log1p
        libsize = X.sum(axis=1, keepdims=True)
        libsize[libsize == 0] = 1.0
        X = np.log1p(X / libsize * 1e4)

    # Highly-variable gene selection by dispersion (variance/mean).
    mean = X.mean(axis=0)
    var = X.var(axis=0)
    disp = np.where(mean > 0, var / (mean + 1e-8), 0.0)
    hvg = np.argsort(disp)[::-1][:n_hvg]
    hvg.sort()
    X = X[:, hvg]
    gene_names = list(np.asarray(adata.var_names)[hvg])
    gene_to_col = {g: i for i, g in enumerate(gene_names)}

    conditions = np.asarray(adata.obs[condition_key]).astype(str)
    ctrl_idx = np.where(conditions == control_label)[0]
    if ctrl_idx.size == 0:
        raise ValueError(f"no control cells with {condition_key}=={control_label!r}")
    ctrl_X = X[ctrl_idx]

    controls, perts, pgenes, ptypes = [], [], [], []
    for cond in np.unique(conditions):
        if cond == control_label:
            continue
        # Map "GENE+ctrl" / "GENEA+GENEB" -> first gene present in the panel.
        genes = [g for g in cond.replace("+ctrl", "").split("+") if g in gene_to_col]
        if not genes:
            continue
        target_gene = gene_to_col[genes[0]]

        cells = np.where(conditions == cond)[0]
        if cells.size > max_cells_per_condition:
            cells = rng.choice(cells, max_cells_per_condition, replace=False)
        for c in cells:
            controls.append(ctrl_X[rng.integers(ctrl_X.shape[0])])
            perts.append(X[c])
            pgenes.append(target_gene)
            ptypes.append(PERT_DOWN)  # CRISPRi/KO -> knockdown

    ds = PerturbationDataset(
        control=np.asarray(controls, dtype=np.float32),
        perturbed=np.asarray(perts, dtype=np.float32),
        pert_gene=np.asarray(pgenes, dtype=np.int64),
        pert_type=np.asarray(ptypes, dtype=np.int64),
    )
    return ds, gene_names
