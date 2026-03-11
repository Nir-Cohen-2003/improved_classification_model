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
        projection_dim: int = 128,
        use_projection_head: bool = True,
        apply_sigmoid: bool = True
    ):
        super().__init__()
        self.apply_sigmoid = apply_sigmoid
        self.encoder = SpectralEncoder(config, norm_vec_formula_elements, max_dbe_val)
        
        # Fingerprint head: MLP projecting latent dim -> fingerprint dim
        self.fingerprint_head = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=fingerprint_dim,
            num_layers=config.head_num_layers,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )
        
        # Projection head: MLP projecting latent dim -> embedding dim (for Barlow Twins)
        # Only created if SSL is enabled
        if use_projection_head:
            self.projection_head = create_mlp_head(
                input_dim=self.encoder.output_dim,
                output_dim=projection_dim,
                num_layers=config.head_num_layers,
                dropout_rate=config.dropout,
                use_layer_norm=config.head_use_layer_norm,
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
        Inference method that returns predictions.
        Output is in [0, 1] range suitable for binary fingerprint bits if apply_sigmoid is True.
        Otherwise returns raw logits for embeddings.
        """
        self.eval()
        fp_logits, _ = self.forward(batch)
        return torch.sigmoid(fp_logits) if self.apply_sigmoid else fp_logits
