"""Configuration definitions for the multi-stage GNN training pipeline.

This module provides stage-specific configuration dataclasses:
- Stage 1 (pretrain_encoder): Encoder pretraining
- Stage 2 (pretrain_head): Head pretraining on embeddings  
- Stage 3 (finetune): Full model finetuning

Usage:
    from src.configs import (
        PretrainEncoderConfig,
        PretrainHeadConfig,
        FinetuneModelConfig,
        load_yaml_to_dataclass,
    )
    
    config = load_yaml_to_dataclass("path/to/config.yaml", PretrainEncoderConfig)
"""

from src.configs.definitions import (
    # Architecture configs
    GNNArchitectureConfig,
    MLPHeadConfig,
    
    # Stage 1: Encoder Pretrain
    PretrainEncoderConfig,
    EncoderPretrainDataConfig,
    PretrainEncoderTrainingConfig,
    
    # Stage 2: Head Pretrain
    PretrainHeadConfig,
    HeadPretrainDataConfig,
    PretrainHeadTrainingConfig,
    
    # Stage 3: Finetune
    FinetuneModelConfig,
    FinetuneDataConfig,
    FinetuneTrainingConfig,
    
    # Tuning
    TuningConfig,
    
    # Utilities
    load_yaml_to_dataclass,
    load_encoder_config_from_checkpoint,
    load_head_config_from_checkpoint,
    compute_config_hash,
    
    # Backward compatibility aliases
    DataConfig,
    ModelConfig,
    TrainingConfig,
)

__all__ = [
    # Architecture
    "GNNArchitectureConfig",
    "MLPHeadConfig",
    
    # Stage 1
    "PretrainEncoderConfig",
    "EncoderPretrainDataConfig",
    "PretrainEncoderTrainingConfig",
    
    # Stage 2
    "PretrainHeadConfig",
    "HeadPretrainDataConfig",
    "PretrainHeadTrainingConfig",
    
    # Stage 3
    "FinetuneModelConfig",
    "FinetuneDataConfig",
    "FinetuneTrainingConfig",
    
    # Tuning
    "TuningConfig",
    
    # Utilities
    "load_yaml_to_dataclass",
    "load_encoder_config_from_checkpoint",
    "load_head_config_from_checkpoint",
    "compute_config_hash",
    
    # Aliases
    "DataConfig",
    "ModelConfig",
    "TrainingConfig",
]