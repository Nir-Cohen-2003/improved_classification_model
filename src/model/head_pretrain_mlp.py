"""
MLP model for head pretraining on molecular embeddings.

This module provides a simple MLP that takes pre-computed molecular embeddings
(fingerprint, ChemBERTa, or CDDD) and outputs class predictions.
"""
from typing import List

import torch
import torch.nn as nn

from ..configs.definitions import MLPHeadConfig


class HeadPretrainMLP(nn.Module):
    mlp: nn.Sequential
    
    """
    MLP head for pretraining on molecular embeddings.
    
    Takes embedding vectors (fingerprint, ChemBERTa, CDDD) as input and outputs
    logits for classification. Supports configurable depth, width, layer norm, and dropout.
    
    Architecture:
    - Input: embedding vector (dimension depends on embedding type)
    - Hidden layers defined by ``head_config.hidden_layers_sizes``
    - Output: logits for each class (no activation, for use with BCEWithLogitsLoss)
    
    Example:
        >>> config = MLPHeadConfig(hidden_layers_sizes=[1024, 512], use_layer_norm=True, dropout=0.1)
        >>> model = HeadPretrainMLP(input_dim=2048, num_classes=25, head_config=config)
        >>> output = model(embeddings)  # Shape: (batch_size, num_classes)
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        head_config: MLPHeadConfig,
    ):
        """
        Initialize the HeadPretrainMLP.
        
        Args:
            input_dim: Dimension of input embeddings (e.g., 2048 for fingerprints)
            num_classes: Number of output classes (logits dimension)
            head_config: MLPHeadConfig with architecture parameters
        """
        super().__init__()
        
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        
        hidden_sizes = head_config.hidden_layers_sizes
        for h in hidden_sizes:
            if h <= 0:
                raise ValueError(
                    f"All hidden layer sizes must be positive, got {h} in {hidden_sizes}"
                )
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Build layers
        layers: List[nn.Module] = []
        in_dim = input_dim
        
        for hidden_dim in hidden_sizes:
            # Linear layer
            layers.append(nn.Linear(in_dim, hidden_dim))
            
            # Layer normalization (if enabled)
            if head_config.use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            
            # Activation
            layers.append(nn.ReLU(inplace=True))
            
            # Dropout
            if head_config.dropout > 0:
                layers.append(nn.Dropout(p=head_config.dropout))
            
            in_dim = hidden_dim
        
        # Output layer (no activation, outputs logits)
        layers.append(nn.Linear(in_dim, num_classes))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim) containing embeddings
            
        Returns:
            Output tensor of shape (batch_size, num_classes) containing logits
        """
        if x.dim() != 2:
            raise ValueError(
                f"Expected input with 2 dimensions (batch_size, input_dim), got {x.dim()} dimensions. "
                f"Input shape: {tuple(x.shape)}"
            )
        
        if x.size(1) != self.input_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.input_dim}, got {x.size(1)}. "
                f"Input shape: {tuple(x.shape)}"
            )
        
        return self.mlp(x)
    
    def get_num_parameters(self) -> int:
        """Get the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
