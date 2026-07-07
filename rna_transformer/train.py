"""Training and evaluation for the perturbation transformer.

Run the built-in synthetic experiment (no downloads needed):

    python -m rna_transformer.train --epochs 15

It trains on a subset of gene knockouts and evaluates on *held-out* perturbations
the model never saw during training — the real test of whether it learned the
regulatory grammar rather than memorizing conditions. The headline metric is the
Pearson correlation between the predicted and true perturbation *delta*
(perturbed - control), which is the standard Perturb-seq evaluation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import GRNSimulator, PerturbationDataset
from .model import ModelConfig, PerturbationTransformer
from .tokenizer import ExpressionBinner


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0


def _delta_pearson(pred: np.ndarray, true: np.ndarray, ctrl: np.ndarray) -> float:
    """Pearson r between predicted and true delta, pooled over all gene entries."""
    pd = (pred - ctrl).ravel()
    td = (true - ctrl).ravel()
    pd = pd - pd.mean()
    td = td - td.mean()
    denom = np.linalg.norm(pd) * np.linalg.norm(td)
    return float((pd @ td) / denom) if denom > 0 else 0.0


@torch.no_grad()
def evaluate(
    model: PerturbationTransformer, loader: DataLoader, device: str
) -> Dict[str, float]:
    model.eval()
    preds, trues, ctrls = [], [], []
    mse = 0.0
    n = 0
    for expr, flags, target, control in loader:
        expr, flags, target = expr.to(device), flags.to(device), target.to(device)
        pred = model(expr, flags)
        mse += nn.functional.mse_loss(pred, target, reduction="sum").item()
        n += target.numel()
        preds.append(pred.cpu().numpy())
        trues.append(target.cpu().numpy())
        ctrls.append(control.numpy())  # continuous control, for delta metrics
    pred = np.concatenate(preds)
    true = np.concatenate(trues)
    ctrl = np.concatenate(ctrls)

    # Baseline: predict "no change" (perturbed == control). A useful sanity floor.
    baseline_mse = float(np.mean((ctrl - true) ** 2))
    return {
        "mse": mse / n,
        "baseline_mse": baseline_mse,
        "delta_pearson": _delta_pearson(pred, true, ctrl),
    }


def train(
    model: PerturbationTransformer,
    train_ds: PerturbationDataset,
    val_ds: PerturbationDataset,
    cfg: TrainConfig,
    verbose: bool = True,
) -> Dict[str, float]:
    torch.manual_seed(cfg.seed)
    device = cfg.device
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    loss_fn = nn.MSELoss()

    best = {"delta_pearson": -1.0}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for expr, flags, target, _control in train_loader:
            expr, flags, target = expr.to(device), flags.to(device), target.to(device)
            opt.zero_grad()
            pred = model(expr, flags)
            loss = loss_fn(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * expr.size(0)
        sched.step()

        metrics = evaluate(model, val_loader, device)
        if metrics["delta_pearson"] > best["delta_pearson"]:
            best = metrics
        if verbose:
            print(
                f"epoch {epoch:3d} | train_mse {running / len(train_ds):.4f} "
                f"| val_mse {metrics['mse']:.4f} "
                f"(baseline {metrics['baseline_mse']:.4f}) "
                f"| delta_pearson {metrics['delta_pearson']:.4f}"
            )
    return best


def build_synthetic_splits(
    n_genes: int,
    n_train: int,
    n_val: int,
    holdout_frac: float,
    seed: int,
    expr_encoder: str = "continuous",
    n_bins: int = 51,
) -> Tuple[PerturbationDataset, PerturbationDataset, int]:
    """Simulate a GRN and split perturbations into seen (train) and held-out (val).

    The validation set uses gene knockouts that never appear in training, so a good
    score requires generalizing over the regulatory network, not memorizing. When
    ``expr_encoder == "binned"`` the *input* control profile is discretized into
    ``n_bins`` value bins (the regression target stays continuous).
    """
    sim = GRNSimulator(n_genes=n_genes, seed=seed)
    rng = np.random.default_rng(seed)

    all_genes = np.arange(n_genes)
    rng.shuffle(all_genes)
    n_holdout = max(1, int(holdout_frac * n_genes))
    holdout_genes = all_genes[:n_holdout]
    train_genes = all_genes[n_holdout:]

    ctrl_tr, pert_tr, g_tr, t_tr = sim.sample(n_train, pert_genes=train_genes)
    ctrl_va, pert_va, g_va, t_va = sim.sample(n_val, pert_genes=holdout_genes)

    in_tr = in_va = None
    if expr_encoder == "binned":
        # Fit bin edges on the training controls only, then discretize the model
        # inputs. The continuous control is retained for delta metrics; the
        # regression target stays continuous (the head predicts real expression).
        binner = ExpressionBinner(n_bins=n_bins).fit(ctrl_tr)
        in_tr = binner.transform(ctrl_tr).astype(np.float32)
        in_va = binner.transform(ctrl_va).astype(np.float32)

    train_ds = PerturbationDataset(ctrl_tr, pert_tr, g_tr, t_tr, model_input=in_tr)
    val_ds = PerturbationDataset(ctrl_va, pert_va, g_va, t_va, model_input=in_va)
    return train_ds, val_ds, len(holdout_genes)


def main():
    p = argparse.ArgumentParser(description="Train the scRNA-seq perturbation transformer")
    p.add_argument("--n-genes", type=int, default=200)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=800)
    p.add_argument("--holdout-frac", type=float, default=0.2,
                   help="fraction of genes whose perturbations are held out for validation")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--expr-encoder", choices=["continuous", "binned"], default="continuous")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    print(f"Building synthetic GRN with {args.n_genes} genes "
          f"({int(args.holdout_frac * args.n_genes)} perturbations held out)...")
    train_ds, val_ds, n_holdout = build_synthetic_splits(
        args.n_genes, args.n_train, args.n_val, args.holdout_frac, args.seed,
        expr_encoder=args.expr_encoder,
    )

    model = PerturbationTransformer(
        ModelConfig(
            n_genes=args.n_genes,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=4 * args.d_model,
            expr_encoder=args.expr_encoder,
        )
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params/1e6:.2f}M params on {args.device}. "
          f"Train pairs: {len(train_ds)}, held-out val pairs: {len(val_ds)}.")

    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        device=args.device, seed=args.seed,
    )
    best = train(model, train_ds, val_ds, cfg)
    print("\nBest on held-out perturbations:")
    print(f"  delta Pearson r : {best['delta_pearson']:.4f}")
    print(f"  val MSE         : {best['mse']:.4f}  (no-change baseline {best['baseline_mse']:.4f})")


if __name__ == "__main__":
    main()
