import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from ..config import ModelConfig

class SpectralFingerprintRegressor(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        fingerprint_dim: int = 2048,
        projection_dim: int = 128
    ):
        super().__init__()
        self.encoder = SpectralEncoder(config, norm_vec_formula_elements, max_dbe_val)
        
        # Fingerprint head: MLP projecting latent dim -> fingerprint dim
        self.fingerprint_head = create_mlp_head(
            head_type=config.head_type,
            input_dim=self.encoder.output_dim,
            output_dim=fingerprint_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.head_num_layers if config.head_num_layers > 0 else config.mlp_depth,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )
        
        # Projection head: MLP projecting latent dim -> embedding dim (for Barlow Twins)
        self.projection_head = create_mlp_head(
            head_type=config.head_type,
            input_dim=self.encoder.output_dim,
            output_dim=projection_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.head_num_layers if config.head_num_layers > 0 else config.mlp_depth,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )

    def forward(self, batch: Data):
        """
        Forward pass for training. Returns raw logits (no sigmoid).
        Use predict() for inference with sigmoid applied.
        """
        # Encode
        x = self.encoder(batch)
        
        # Project to heads
        fp_logits = self.fingerprint_head(x)
        proj = self.projection_head(x)
        
        return fp_logits, proj

    @torch.no_grad()
    def predict(self, batch: Data) -> torch.Tensor:
        """
        Inference method that returns fingerprint predictions with sigmoid applied.
        Output is in [0, 1] range suitable for binary fingerprint bits.
        """
        self.eval()
        fp_logits, _ = self.forward(batch)
        return torch.sigmoid(fp_logits)
