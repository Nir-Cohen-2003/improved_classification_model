"""
Orchestrator for the three-stage training pipeline.

This module provides the main entry point for training, dispatching to the
appropriate stage trainer based on the configuration.

Three-Stage Architecture:
1. Stage 1 (Pretrain): Train encoder on spectra → fingerprints/embeddings
2. Stage 2 (Head Pretrain): Train classifier head on molecular embeddings → classes  
3. Stage 3 (Finetune): Fine-tune full model (encoder + head) on spectra → classes

Example usage:
    from src.config import DataConfig, ModelConfig, TrainingConfig
    from src.training import run_training
    
    trainer, lit_module, datamodule = run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        spectral_library=Path("data/spectral_library.parquet"),
    )
"""

from pathlib import Path
from typing import Tuple, Optional

import lightning as pl

from ..config import DataConfig, ModelConfig, TrainingConfig


def run_training(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
    spectral_library: Optional[Path] = None,
    embedding_file: Optional[Path] = None,
    **kwargs
) -> Tuple[pl.Trainer, pl.LightningModule, pl.LightningDataModule]:
    """
    Main entry point that routes to appropriate stage trainer.
    
    This function dispatches to the correct trainer based on the stage specified
    in training_cfg.stage. Each stage is completely independent with separate
    configurations, datamodules, and checkpoints.
    
    Args:
        data_cfg: Data configuration
        model_cfg: Model configuration  
        training_cfg: Training configuration (stage determines routing)
        spectral_library: Path to spectral library parquet (required for Stage 1 & 3)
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
    print(f"[orchestrator] Model config: conv_type={model_cfg.conv_type}, hidden_dim={model_cfg.hidden_dim}")
    print(f"[orchestrator] Training config: epochs={training_cfg.epochs}, batch_size={training_cfg.batch_size}, lr={training_cfg.lr}")
    
    if stage == "pretrain":
        if spectral_library is None:
            raise ValueError(
                f"Stage 1 (pretrain) requires spectral_library path. "
                f"spectral_library={spectral_library}"
            )
        
        from .stage1_pretrain.trainer import train_pretrain
        return train_pretrain(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            spectral_library=spectral_library,
            **kwargs
        )
    
    elif stage == "head_pretrain":
        # Stage 2 can use embedding_file from kwargs or from training_cfg
        embedding_path = embedding_file or (
            Path(training_cfg.head_pretrain_embedding_file) 
            if training_cfg.head_pretrain_embedding_file 
            else None
        )
        
        if embedding_path is None:
            raise ValueError(
                f"Stage 2 (head_pretrain) requires embedding_file path. "
                f"Provide either embedding_file argument or set training_cfg.head_pretrain_embedding_file"
            )
        
        from .stage2_head_pretrain.trainer import train_head_pretrain
        return train_head_pretrain(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            embedding_file=embedding_path,
            **kwargs
        )
    
    elif stage == "finetune":
        if spectral_library is None:
            raise ValueError(
                f"Stage 3 (finetune) requires spectral_library path. "
                f"spectral_library={spectral_library}"
            )
        
        from .stage3_finetune.trainer import train_finetune
        return train_finetune(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            spectral_library=spectral_library,
            **kwargs
        )
    
    else:
        raise ValueError(
            f"Unknown stage: {stage}. Must be one of: pretrain, head_pretrain, finetune"
        )


# Convenience function for backward compatibility
def train_from_configs(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
    spectral_library: Path,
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
        spectral_library=spectral_library,
        **kwargs
    )
