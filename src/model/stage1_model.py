from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from ..configs import PretrainEncoderConfig

class SpectralFingerprintRegressor(nn.Module):
    projection_head: Optional[nn.Module]
    
    def __init__(
        self,
        config: PretrainEncoderConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        target_dim: int = 2048,
        projection_dim: int = 128,
        use_projection_head: bool = True,
        node_feature_dim: Optional[int] = None,
        edge_feature_dim: Optional[int] = None,
    ):
        super().__init__()
        self.encoder = SpectralEncoder(
            config, norm_vec_formula_elements, max_dbe_val,
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
        )

        # Target head: MLP projecting latent dim -> target dim (fingerprint bits or embedding vector)
        self.fingerprint_head = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=target_dim,
            num_layers=config.fingerprint_head.num_layers,
            dropout_rate=config.fingerprint_head.dropout,
            use_layer_norm=config.fingerprint_head.use_layer_norm,
        )

        # Projection head: MLP projecting latent dim -> embedding dim (for Barlow Twins)
        # Only created if SSL is enabled
        if use_projection_head:
            self.projection_head = create_mlp_head(
                input_dim=self.encoder.output_dim,
                output_dim=projection_dim,
                num_layers=config.projection_head.num_layers,
                dropout_rate=config.projection_head.dropout,
                use_layer_norm=config.projection_head.use_layer_norm,
            )
        else:
            self.projection_head = None

    def forward(self, batch: Data):
        """
        Forward pass for training. Returns raw logits (no sigmoid).
        Use predict() for inference with sigmoid applied.
        """
        # Encode
        x = self.encoder(batch)
        
        # Project to heads
        fp_logits = self.fingerprint_head(x)
        
        # Only compute projection if head exists
        if self.projection_head is not None:
            proj = self.projection_head(x)
            return fp_logits, proj
        else:
            return fp_logits, None

    @torch.no_grad()
    def predict(self, batch: Data) -> torch.Tensor:
        """
        Inference method that returns fingerprint predictions with sigmoid applied.
        Output is in [0, 1] range suitable for binary fingerprint bits.
        """
        self.eval()
        fp_logits, _ = self.forward(batch)
        return torch.sigmoid(fp_logits)

    @torch.no_grad()
    def get_embedding(self, batch: Data) -> torch.Tensor:
        """Return the raw encoder pooled vector (no head applied)."""
        self.eval()
        return self.encoder(batch)

    @torch.no_grad()
    def get_head_output(self, batch: Data) -> torch.Tensor:
        """Return the fingerprint_head logits (no sigmoid)."""
        self.eval()
        x = self.encoder(batch)
        return self.fingerprint_head(x)
