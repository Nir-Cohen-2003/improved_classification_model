"""
Stage 3: Finetune - Fine-tune full model on spectra → classes

This is the final stage of the three-stage training pipeline:
1. Pretrain: Train encoder on spectral data (Stage 1)
2. Head Pretrain: Train classifier head on molecular embeddings (Stage 2)
3. Finetune: Fine-tune complete model (encoder + pretrained head) on spectral → classes

Stage 3 can load:
- Encoder from Stage 1 (pretrain)
- Head from Stage 2 (head_pretrain)
- Both for complete model initialization
"""

from .module import GNNLitModule
from .trainer import train_finetune

__all__ = [
    "GNNLitModule",
    "train_finetune",
]
