"""
Orchestrator for the three-stage training pipeline.

This module provides the main entry point for training, dispatching to the
appropriate stage trainer based on the configuration.

Three-Stage Architecture:
1. Stage 1 (Pretrain): Train encoder on spectra → fingerprints/embeddings
2. Stage 2 (Head Pretrain): Train classifier head on molecular embeddings → classes  
3. Stage 3 (Finetune): Fine-tune full model (encoder + head) on spectra → classes

Example usage:
    from src.configs.definitions import (
        EncoderPretrainDataConfig, PretrainEncoderConfig, PretrainEncoderTrainingConfig
    )
    from src.training import run_training
    
    trainer, lit_module, datamodule = run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
    )
"""

from pathlib import Path
from typing import Tuple, Optional, Union, Any

import lightning as pl

from ..configs.definitions import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    HeadPretrainDataConfig,
    PretrainHeadConfig,
    PretrainHeadTrainingConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
)


def run_training(
    data_cfg: Union[
        EncoderPretrainDataConfig,
        HeadPretrainDataConfig,
        FinetuneDataConfig,
    ],
    model_cfg: Union[
        PretrainEncoderConfig,
        PretrainHeadConfig,
        FinetuneModelConfig,
    ],
    training_cfg: Union[
        PretrainEncoderTrainingConfig,
        PretrainHeadTrainingConfig,
        FinetuneTrainingConfig,
    ],
    embedding_file: Optional[Path] = None,
    **kwargs
) -> Tuple[pl.Trainer, pl.LightningModule, pl.LightningDataModule]:
    """
    Main entry point that routes to appropriate stage trainer.
    
    This function dispatches to the correct trainer based on the stage specified
    in training_cfg.stage. Each stage is completely independent with separate
    configurations, datamodules, and checkpoints.
    
    Args:
        data_cfg: Data configuration (stage-specific type)
        model_cfg: Model configuration (stage-specific type)
        training_cfg: Training configuration (stage-specific type)
        embedding_file: Path to embedding parquet (required for Stage 2)
        **kwargs: Additional arguments passed to stage trainers
    
    Returns:
        Tuple of (trainer, lit_module, datamodule)
    
    Raises:
        ValueError: If stage is not one of: pretrain, head_pretrain, finetune
        ValueError: If required paths are not provided for the given stage
    """
    stage = training_cfg.stage
    
    print(f"[orchestrator] Starting training stage: {stage}")
    print(f"[orchestrator] Data config: formula_length={data_cfg.formula_length}, graph_type={data_cfg.graph_type}")
    
    # Print model config fields that exist across all stages
    if hasattr(model_cfg, 'conv_type'):
        print(f"[orchestrator] Model config: conv_type={model_cfg.conv_type}, hidden_dim={model_cfg.hidden_dim}")
    elif hasattr(model_cfg, 'encoder_architecture'):
        print(f"[orchestrator] Model config: encoder_architecture provided")
    
    print(f"[orchestrator] Training config: epochs={training_cfg.epochs}, batch_size={training_cfg.batch_size}, lr={training_cfg.lr}")
    
    if stage == "pretrain":
        from .stage1_pretrain.trainer import train_pretrain
        return train_pretrain(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            **kwargs
        )
    
    elif stage == "head_pretrain":
        # Stage 2 uses data_config.source_file for SMILES input
        if not data_cfg.source_file:
            raise ValueError(
                f"Stage 2 (head_pretrain) requires data_config.source_file path. "
                f"Provide a CSV or parquet file containing SMILES. "
                f"Current config: data_config.source_file={data_cfg.source_file}"
            )
        
        from .stage2_head_pretrain.trainer import train_head_pretrain
        return train_head_pretrain(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            **kwargs
        )
    
    elif stage == "finetune":
        from .stage3_finetune.trainer import train_finetune
        return train_finetune(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            **kwargs
        )
    
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Must be one of: pretrain, head_pretrain, finetune"
        )


# Convenience function for backward compatibility
def train_from_configs(
    data_cfg: Any,
    model_cfg: Any,
    training_cfg: Any,
    **kwargs
) -> Tuple[pl.Trainer, pl.LightningModule, pl.LightningDataModule]:
    """
    Backward-compatible alias for run_training.
    
    Maintains compatibility with existing code that uses train_from_configs().
    Simply delegates to run_training().
    """
    return run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        **kwargs
    )
