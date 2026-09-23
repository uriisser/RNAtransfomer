# RNA Transformer

A transformer for single-cell RNA-seq (scRNA-seq) **perturbation prediction**,
built from scratch in PyTorch. Given a control cell's expression profile and a
perturbation (a gene knockout / over-expression, or a drug proxy), the model
predicts how the cell's whole transcriptome will respond.

The framing follows the "cells as documents, genes as words" analogy: each gene is
a token, each cell is a sequence, and multi-head self-attention learns the
*grammar of the gene regulatory network* — which genes influence which. A
perturbation to one gene propagates to its downstream targets through the
attention maps.

## Why this is interesting

Predicting the effect of an unseen perturbation is a central problem in functional
genomics (cf. Perturb-seq, GEARS, scGPT). The hard part isn't fitting conditions
you've seen — it's **generalizing to perturbations you haven't**. This repo sets
up exactly that test and shows a from-scratch transformer clearing it.

## The architecture (all from scratch — no `nn.MultiheadAttention`)

The core is the scaled dot-product attention from *Attention Is All You Need*:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

Each gene token embedding is the sum of three signals:

```
token = gene_identity_embedding      # which gene this is (replaces positional encoding)
      + expression_embedding         # its control expression (continuous MLP or binned)
      + perturbation_embedding        # is this gene perturbed? down / up / none
```

A pre-norm transformer encoder mixes information across genes, and a per-gene head
predicts the perturbed profile (as a delta from control by default).

| Module | File | What it is |
|---|---|---|
| Scaled dot-product + multi-head attention | [attention.py](rna_transformer/attention.py) | the mechanism, hand-written |
| Encoder block / stack, FFN | [transformer.py](rna_transformer/transformer.py) | pre-norm residual blocks |
| Gene vocab + expression binning | [tokenizer.py](rna_transformer/tokenizer.py) | genes→ids, scGPT-style value bins |
| Perturbation model | [model.py](rna_transformer/model.py) | ties it together, per-gene head |
| GRN simulator + real-data loader | [data.py](rna_transformer/data.py) | synthetic + `.h5ad` |
| Training / evaluation | [train.py](rna_transformer/train.py) | loop, metrics, CLI |

### Project layout

```
RNAtransformer/
├── rna_transformer/
│   ├── __init__.py       # public API
│   ├── attention.py      # scaled dot-product + multi-head attention
│   ├── transformer.py    # encoder layers and stack
│   ├── tokenizer.py      # gene vocabulary, expression binning
│   ├── model.py          # PerturbationTransformer + ModelConfig
│   ├── data.py           # GRN simulator, datasets, .h5ad loader
│   └── train.py          # training loop, evaluation, CLI entry point
├── tests/
│   └── test_pipeline.py  # unit + end-to-end smoke tests
├── pyproject.toml
└── requirements.txt
```

## Install

Requires Python 3.9+ and PyTorch 2.0+. A CUDA GPU is used automatically if
available, but the synthetic demo also runs on CPU.

```bash
pip install -r requirements.txt          # torch + numpy is all you need for the demo
# optional, for real data:
pip install anndata scanpy
```

Or install the package itself (editable), with optional extras:

```bash
pip install -e .                 # core
pip install -e ".[data,dev]"     # + anndata/scanpy for .h5ad, + pytest
```

## Quickstart (no downloads)

```bash
python -m rna_transformer.train --epochs 15
```

This simulates a random gene regulatory network, **holds out 20% of gene
perturbations**, trains on the rest, and evaluates on the held-out perturbations.
A typical run:

```
epoch   1 | ... | delta_pearson 0.11
epoch  12 | ... | delta_pearson 0.57
Best on held-out perturbations:
  delta Pearson r : 0.57      # vs. ~0.0 for the no-change baseline
```

`delta_pearson` is the Pearson correlation between the predicted and true
perturbation effect (perturbed − control) — the standard Perturb-seq metric.
Beating the no-change baseline on *unseen* knockouts is the thing that matters.

### Command-line options

| Flag | Default | Meaning |
|---|---|---|
| `--n-genes` | 200 | genes in the simulated panel (sequence length) |
| `--n-train` | 4000 | training (control, perturbed) pairs |
| `--n-val` | 800 | validation pairs, drawn only from held-out perturbations |
| `--holdout-frac` | 0.2 | fraction of gene perturbations never seen in training |
| `--epochs` | 15 | training epochs |
| `--batch-size` | 64 | minibatch size |
| `--lr` | 1e-3 | AdamW learning rate |
| `--d-model` | 128 | token embedding width |
| `--n-heads` | 8 | attention heads per layer |
| `--n-layers` | 4 | encoder layers |
| `--expr-encoder` | `continuous` | `continuous` (MLP on the value) or `binned` (scGPT-style bins) |
| `--seed` | 0 | random seed |
| `--device` | `cuda` if available, else `cpu` | torch device |

## Using real data (GEO / CZ CELLxGENE)

Download a Perturb-seq dataset as `.h5ad` (e.g. Norman, Adamson, Replogle, or any
CZ CELLxGENE export) and load it:

```python
from rna_transformer.data import load_h5ad_perturbation
from rna_transformer.model import ModelConfig, PerturbationTransformer
from rna_transformer.train import TrainConfig, train
from torch.utils.data import random_split

ds, gene_names = load_h5ad_perturbation("perturb_seq.h5ad", n_hvg=512)
n_val = len(ds) // 5
train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val])

model = PerturbationTransformer(ModelConfig(n_genes=len(gene_names), d_model=256, n_layers=6))
train(model, train_ds, val_ds, TrainConfig(epochs=30))
```

The loader expects `adata.obs["condition"]` with a control label (`ctrl`) and
perturbation labels like `GENE+ctrl`. Adjust `condition_key` / `control_label`
for your dataset's convention.

## Inspecting the learned regulatory network

The attention maps are a data-driven read-out of gene-gene relationships:

```python
attn = model.gene_attention(expr, pert_flags)   # (batch, n_genes, n_genes)
```

Row *i* shows which genes the model attends to when predicting gene *i*'s response.

## Tests

```bash
python -m pytest -q          # or: python tests/test_pipeline.py
```

Covers attention shapes/softmax/masking, encoder permutation-equivariance,
tokenizer round-trips, expression binning, a forward+backward pass, and that the
GRN simulator produces perturbation effects.

## Notes and limitations

- The synthetic GRN is a linear-threshold recurrent system — enough to pose a
  learnable, held-out generalization task, not a claim about real biology.
- Real Perturb-seq is *unpaired* (no same-cell before/after); the loader pairs
  each perturbed cell with a random control, as in GEARS.
- This is a compact, readable reference implementation, not a benchmarked
  foundation model. Scale `d_model` / `n_layers` and pretrain on unperturbed cells
  for stronger real-data results.
