"""
Stage 1: Pretrain - Train encoder on spectra → fingerprints/embeddings
"""

from .module import Stage1LitModule
from .trainer import train_pretrain
from .losses import BarlowTwinsLoss, NTXentLoss, CosineLoss, TanimotoLoss

__all__ = [
    "Stage1LitModule",
    "train_pretrain",
    "BarlowTwinsLoss",
    "NTXentLoss",
    "CosineLoss",
    "TanimotoLoss",
]
