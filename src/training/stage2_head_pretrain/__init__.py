"""
Stage 2: Head Pretrain - Train classifier head on molecular embeddings → classes

This stage is fundamentally different from Stages 1 and 3:
- Uses external molecular representations (ChemBERTa, MolFormer, fingerprints, etc.)
- Operates on uniform-length per-molecule vectors stored in parquet columns
- Uses simple tensor dataloading (no PyTorch Geometric), enabling much larger batch sizes
- Can train on many more molecules (any molecule with SMILES, not just those with spectra)
"""

from .models import SimpleHeadClassifier
from .datamodule import EmbeddingDataModule
from .module import HeadPretrainLitModule
from .trainer import train_head_pretrain

__all__ = [
    "SimpleHeadClassifier",
    "EmbeddingDataModule",
    "HeadPretrainLitModule",
    "train_head_pretrain",
]
