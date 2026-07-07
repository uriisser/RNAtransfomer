"""Fast, dependency-light tests for the RNA transformer pipeline.

Run with:  python -m pytest -q     (or: python tests/test_pipeline.py)
"""
import numpy as np
import torch

from rna_transformer.attention import scaled_dot_product_attention, MultiHeadAttention
from rna_transformer.transformer import TransformerEncoder
from rna_transformer.tokenizer import GeneVocab, ExpressionBinner
from rna_transformer.model import ModelConfig, PerturbationTransformer, PERT_DOWN
from rna_transformer.data import GRNSimulator, PerturbationDataset


def test_attention_shapes_and_softmax():
    B, H, L, dk = 2, 4, 6, 8
    q = torch.randn(B, H, L, dk)
    out, attn = scaled_dot_product_attention(q, q, q)
    assert out.shape == (B, H, L, dk)
    assert attn.shape == (B, H, L, L)
    # Attention rows are probability distributions.
    assert torch.allclose(attn.sum(-1), torch.ones(B, H, L), atol=1e-5)


def test_attention_mask_zeros_padded_keys():
    mha = MultiHeadAttention(d_model=16, n_heads=4)
    x = torch.randn(2, 5, 16)
    mask = torch.ones(2, 5)
    mask[:, 3:] = 0  # pad the last two positions
    mha(x, mask=mask, need_weights=True)
    # No probability mass should land on masked keys.
    assert torch.allclose(mha.last_attn[..., 3:], torch.zeros_like(mha.last_attn[..., 3:]), atol=1e-6)


def test_encoder_is_permutation_equivariant():
    torch.manual_seed(0)
    enc = TransformerEncoder(d_model=16, n_heads=4, d_ff=32, n_layers=2, dropout=0.0)
    enc.eval()
    x = torch.randn(1, 7, 16)
    perm = torch.randperm(7)
    out = enc(x)
    out_perm = enc(x[:, perm, :])
    assert torch.allclose(out[:, perm, :], out_perm, atol=1e-5)


def test_gene_vocab_roundtrip():
    vocab = GeneVocab.from_names(["TP53", "MYC", "EGFR"])
    assert len(vocab) == 3 + vocab.n_special
    assert vocab.name(vocab.gene_id("MYC")) == "MYC"
    assert vocab.gene_ids().tolist() == [vocab.n_special, vocab.n_special + 1, vocab.n_special + 2]


def test_expression_binner():
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(100, 20)))
    x[x < 0.3] = 0.0  # inject zeros
    binner = ExpressionBinner(n_bins=11)
    bins = binner.fit_transform(x)
    assert bins.min() == 0 and bins.max() <= 10
    assert np.all(bins[x == 0] == 0)          # zeros -> bin 0
    assert np.all(bins[x > 0] >= 1)           # nonzeros -> bin >= 1


def test_model_forward_and_backward():
    torch.manual_seed(0)
    cfg = ModelConfig(n_genes=30, d_model=32, n_heads=4, n_layers=2)
    model = PerturbationTransformer(cfg)
    expr = torch.rand(8, 30)
    flags = torch.zeros(8, 30, dtype=torch.long)
    flags[:, 0] = PERT_DOWN
    out = model(expr, flags)
    assert out.shape == (8, 30)
    out.sum().backward()
    # Gradients flow to the perturbation embedding.
    assert model.pert_emb.weight.grad is not None
    assert model.pert_emb.weight.grad.abs().sum() > 0


def test_grn_perturbation_has_effect():
    sim = GRNSimulator(n_genes=40, seed=1)
    ctrl, pert, g, t = sim.sample(64)
    # Perturbation must move expression away from control on average.
    assert np.mean(np.abs(pert - ctrl)) > 1e-3
    ds = PerturbationDataset(ctrl, pert, g, t)
    expr, flags, target, control = ds[0]
    assert expr.shape == (40,) and flags.shape == (40,) and target.shape == (40,)
    assert control.shape == (40,)
    assert int(flags.sum()) > 0  # the perturbed gene is flagged


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")
