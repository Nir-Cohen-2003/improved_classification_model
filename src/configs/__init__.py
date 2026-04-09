"""
Configuration module for HRMS GNN pipeline.

This module provides stage-specific configuration dataclasses for:
- Stage 1: Encoder pretraining
- Stage 2: Head pretraining  
- Stage 3: Finetuning

Usage:
    from src.configs import (
        EncoderPretrainDataConfig,
        PretrainEncoderConfig,
        PretrainEncoderTrainingConfig,
        load_yaml_to_dataclass,
    )
    
    data_cfg = load_yaml_to_dataclass("configs/pretrain_encoder/data.yaml", EncoderPretrainDataConfig)
"""

# Stage 1: Pretrain Encoder
from .definitions import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
)

# Stage 2: Pretrain Head
from .definitions import (
    HeadPretrainDataConfig,
    PretrainHeadConfig,
    PretrainHeadTrainingConfig,
)

# Stage 3: Finetune
from .definitions import (
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
)

# Shared configs
from .definitions import (
    GNNArchitectureConfig,
    MLPHeadConfig,
    TuningConfig,
)

# Utility functions
from .definitions import (
    load_yaml_to_dataclass,
    compute_config_hash,
    load_encoder_config_from_checkpoint,
    load_head_config_from_checkpoint,
)

# Legacy compatibility (deprecated)
from .definitions import (
    DataConfig,
    ModelConfig,
    TrainingConfig,
    load_json_to_dataclass,
)

__all__ = [
    # Stage 1
    "EncoderPretrainDataConfig",
    "PretrainEncoderConfig",
    "PretrainEncoderTrainingConfig",
    # Stage 2
    "HeadPretrainDataConfig",
    "PretrainHeadConfig",
    "PretrainHeadTrainingConfig",
    # Stage 3
    "FinetuneDataConfig",
    "FinetuneModelConfig",
    "FinetuneTrainingConfig",
    # Shared
    "GNNArchitectureConfig",
    "MLPHeadConfig",
    "TuningConfig",
    # Utilities
    "load_yaml_to_dataclass",
    "compute_config_hash",
    "load_encoder_config_from_checkpoint",
    "load_head_config_from_checkpoint",
    # Legacy (deprecated)
    "DataConfig",
    "ModelConfig",
    "TrainingConfig",
    "load_json_to_dataclass",
]
