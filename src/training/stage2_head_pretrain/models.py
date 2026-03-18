"""
Model for Stage 2: SimpleHeadClassifier

Standalone classification head that takes precomputed molecular embeddings as input.
This is used for training on external molecular representations (ChemBERTa, MolFormer, etc.)
without requiring spectral data or the Stage 1 encoder.
"""

import torch
import torch.nn as nn

from ...configs.definitions import PretrainHeadConfig
from ...model.mlp_heads import create_mlp_head


class SimpleHeadClassifier(nn.Module):
    """
    Standalone classification head for Stage 2.
    Takes precomputed molecular features (embeddings, fingerprints) as input.
    
    This enables training classification heads on millions of molecules
    using external molecular representations, without requiring spectral data.
    
    Args:
        input_dim: Dimension of input features (e.g., 768 for ChemBERTa, 2048 for fingerprints)
        output_dim: Number of output classes (2 for binary, N for multi-label)
        config: PretrainHeadConfig containing head architecture parameters
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        config: PretrainHeadConfig
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.classifier = create_mlp_head(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=config.head.num_layers,
            dropout_rate=config.head.dropout,
            use_layer_norm=config.head.use_layer_norm,
        )
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the classification head.
        
        Args:
            features: [batch_size, input_dim] precomputed molecular features
            
        Returns:
            logits: [batch_size, output_dim] classification logits
        """
        return self.classifier(features)
    
    @property
    def head_input_dim(self) -> int:
        """Return the expected input dimension of the head."""
        return self.input_dim
    
    @property
    def head_output_dim(self) -> int:
        """Return the output dimension of the head."""
        return self.output_dim
