"""RNA Transformer: a from-scratch transformer for scRNA-seq perturbation prediction.

Treat a *cell* as a document and *genes* as words. A transformer encoder learns
the "grammar" of the gene regulatory network via self-attention, and predicts how
a cell's expression profile shifts in response to a perturbation (gene knockout /
over-expression / drug proxy).

Public API
----------
- attention:    scaled_dot_product_attention, MultiHeadAttention
- transformer:  PositionwiseFeedForward, EncoderLayer, TransformerEncoder
- tokenizer:    GeneVocab, ExpressionBinner
- model:        PerturbationTransformer, ModelConfig
- data:         GRNSimulator, PerturbationDataset, load_h5ad_perturbation
- train:        train, evaluate
"""

from .attention import scaled_dot_product_attention, MultiHeadAttention
from .transformer import PositionwiseFeedForward, EncoderLayer, TransformerEncoder
from .tokenizer import GeneVocab, ExpressionBinner
from .model import PerturbationTransformer, ModelConfig

__all__ = [
    "scaled_dot_product_attention",
    "MultiHeadAttention",
    "PositionwiseFeedForward",
    "EncoderLayer",
    "TransformerEncoder",
    "GeneVocab",
    "ExpressionBinner",
    "PerturbationTransformer",
    "ModelConfig",
]

__version__ = "0.1.0"
