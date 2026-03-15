"""
Training package for the three-stage GNN training pipeline.

This package provides a modular, three-stage training architecture:

Stage 1 (Pretrain):
    Train encoder on spectral data to predict fingerprints or embeddings.
    Uses: SpectralFingerprintRegressor, SpectralLightningDataModule
    Entry: train_pretrain()

Stage 2 (Head Pretrain):  
    Train classifier head on external molecular embeddings (ChemBERTa, MolFormer, etc.)
    Uses: SimpleHeadClassifier, EmbeddingDataModule
    Entry: train_head_pretrain()
    
Stage 3 (Finetune):
    Fine-tune full model on spectral → classification task.
    Can load encoder from Stage 1 and/or head from Stage 2.
    Uses: SimpleGNNClassifier, SpectralLightningDataModule
    Entry: train_finetune()

Main Entry Point:
    run_training() - Routes to appropriate stage based on config.stage

Example:
    from src.training import run_training
    from src.config import DataConfig, ModelConfig, TrainingConfig
    
    trainer, lit_module, datamodule = run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg, 
        training_cfg=training_cfg,
        spectral_library=Path("data/spectra.parquet"),
    )
"""

# Main orchestrator
from .orchestrator import run_training, train_from_configs

# Stage 1 - Pretrain
from .stage1_pretrain import (
    Stage1LitModule,
    train_pretrain,
    BarlowTwinsLoss,
    NTXentLoss,
    CosineLoss,
    TanimotoLoss,
)

# Stage 2 - Head Pretrain
from .stage2_head_pretrain import (
    SimpleHeadClassifier,
    EmbeddingDataModule,
    HeadPretrainLitModule,
    train_head_pretrain,
)

# Stage 3 - Finetune
from .stage3_finetune import (
    GNNLitModule,
    train_finetune,
)

# Shared components
from .base import FocalLoss, compute_class_weight_from_labels
from .callbacks import EpochMetricsLogger, FinalMetricsWriter
from .weights import load_weights, compute_class_weight_from_meta, verify_compatibility

__all__ = [
    # Main entry points
    "run_training",
    "train_from_configs",
    
    # Stage 1
    "Stage1LitModule",
    "train_pretrain",
    "BarlowTwinsLoss",
    "NTXentLoss",
    "CosineLoss",
    "TanimotoLoss",
    
    # Stage 2
    "SimpleHeadClassifier",
    "EmbeddingDataModule",
    "HeadPretrainLitModule",
    "train_head_pretrain",
    
    # Stage 3
    "GNNLitModule",
    "train_finetune",
    
    # Shared components
    "FocalLoss",
    "compute_class_weight_from_labels",
    "compute_class_weight_from_meta",
    "EpochMetricsLogger",
    "FinalMetricsWriter",
    "load_weights",
    "verify_compatibility",
]
