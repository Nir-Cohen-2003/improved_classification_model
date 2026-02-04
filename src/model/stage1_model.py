import torch
import torch.nn as nn
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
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
        
        # Heads
        # Fingerprint head: MLP projecting latent dim -> fingerprint dim
        self.fingerprint_head = nn.Sequential(
            nn.Linear(self.encoder.output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, fingerprint_dim)
        )
        
        # Projection head: MLP projecting latent dim -> embedding dim (for Barlow Twins)
        self.projection_head = nn.Sequential(
            nn.Linear(self.encoder.output_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, projection_dim)
        )

    def forward(self, batch: Data):
        # Encode
        x = self.encoder(batch)
        
        # Project to heads
        fp_pred = self.fingerprint_head(x)
        proj = self.projection_head(x)
        
        return fp_pred, proj
