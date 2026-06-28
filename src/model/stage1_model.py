from typing import Optional

import torch
import torch.nn as nn
from .mlp_heads import create_mlp_head
from .spectral_token_encoder import SpectralTokenEncoder
from ..configs import PretrainEncoderConfig


class SpectralTokenRegressor(nn.Module):
    """Token-based fingerprint / embedding regressor for Stage 1 pretraining."""

    projection_head: Optional[nn.Module]

    def __init__(
        self,
        config: PretrainEncoderConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        max_peaks: int,
        mask_logic: str,
        target_dim: int = 2048,
        projection_dim: int = 128,
        use_projection_head: bool = True,
    ):
        super().__init__()
        self.encoder = SpectralTokenEncoder(
            config,
            norm_vec_formula_elements,
            max_dbe_val,
            max_peaks=max_peaks,
            mask_logic=mask_logic,
        )

        # Target head: MLP projecting latent dim -> target dim
        self.fingerprint_head = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=target_dim,
            num_layers=config.fingerprint_head.num_layers,
            dropout_rate=config.fingerprint_head.dropout,
            use_layer_norm=config.fingerprint_head.use_layer_norm,
        )

        # Projection head for SSL (Barlow Twins / contrastive)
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

    def forward(self, batch):
        """Returns ``(fp_logits, proj)`` where ``proj`` may be ``None``."""
        x = self.encoder(batch)
        fp_logits = self.fingerprint_head(x)
        if self.projection_head is not None:
            proj = self.projection_head(x)
            return fp_logits, proj
        return fp_logits, None

    @torch.no_grad()
    def predict(self, batch) -> torch.Tensor:
        """Inference with sigmoid applied."""
        self.eval()
        fp_logits, _ = self.forward(batch)
        return torch.sigmoid(fp_logits)

    @torch.no_grad()
    def get_embedding(self, batch) -> torch.Tensor:
        """Return the raw encoder pooled vector."""
        self.eval()
        return self.encoder(batch)

    @torch.no_grad()
    def get_head_output(self, batch) -> torch.Tensor:
        """Return the fingerprint_head logits (no sigmoid)."""
        self.eval()
        x = self.encoder(batch)
        return self.fingerprint_head(x)
