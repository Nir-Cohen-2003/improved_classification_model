from typing import Dict, Optional, Union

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
        mask_logic: str,
        target_dim: Union[int, Dict[str, int]] = 2048,
        projection_dim: int = 128,
        use_projection_head: bool = False,
    ):
        super().__init__()
        self.config = config
        self.encoder = SpectralTokenEncoder(
            config,
            norm_vec_formula_elements,
            max_dbe_val,
            mask_logic=mask_logic,
        )

        self.is_multi_target = isinstance(target_dim, dict)
        self.target_dim = target_dim

        if self.is_multi_target:
            # Multi-target mode: one head per target, shared encoder trunk
            self.target_heads = nn.ModuleDict()
            for target_name in sorted(target_dim.keys()):
                dim = target_dim[target_name]
                self.target_heads[target_name] = create_mlp_head(
                    input_dim=self.encoder.output_dim,
                    output_dim=dim,
                    hidden_layers_sizes=config.fingerprint_head.hidden_layers_sizes,
                    dropout_rate=config.fingerprint_head.dropout,
                    use_layer_norm=config.fingerprint_head.use_layer_norm,
                )
            self.target_names = list(self.target_heads.keys())
        else:
            # Single-target mode: one pretrained representation head (legacy name)
            self.fingerprint_head = create_mlp_head(
                input_dim=self.encoder.output_dim,
                output_dim=target_dim,
                hidden_layers_sizes=config.fingerprint_head.hidden_layers_sizes,
                dropout_rate=config.fingerprint_head.dropout,
                use_layer_norm=config.fingerprint_head.use_layer_norm,
            )

        # Projection head for SSL (Barlow Twins / contrastive)
        if use_projection_head:
            self.projection_head = create_mlp_head(
                input_dim=self.encoder.output_dim,
                output_dim=projection_dim,
                hidden_layers_sizes=config.projection_head.hidden_layers_sizes,
                dropout_rate=config.projection_head.dropout,
                use_layer_norm=config.projection_head.use_layer_norm,
            )
        else:
            self.projection_head = None

    def forward(self, batch):
        """Returns ``(head_outputs, proj)`` where ``proj`` may be ``None``.

        In single-target mode, ``head_outputs`` is a single tensor of fp_logits.
        In multi-target mode, ``head_outputs`` is a dict mapping target name to
        logits tensor.
        """
        x = self.encoder(batch)

        # Molecule-level pooling before heads (same pattern as SimpleTokenClassifier)
        strat = self.config.pooling_strategy
        if strat is not None:
            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            from src.model.pooling import pool_embeddings_torch

            x = pool_embeddings_torch(x, batch.mol_label, strat)  # [M, d]

        if self.is_multi_target:
            head_outputs = {name: head(x) for name, head in self.target_heads.items()}
        else:
            head_outputs = self.fingerprint_head(x)
        if self.projection_head is not None:
            proj = self.projection_head(x)
            return head_outputs, proj
        return head_outputs, None

    @torch.no_grad()
    def predict(self, batch, target: Optional[str] = None) -> torch.Tensor:
        """Inference with sigmoid applied.

        In single-target mode, ``target`` is ignored.
        In multi-target mode, ``target`` must specify which head to use.
        """
        self.eval()
        head_outputs, _ = self.forward(batch)
        if self.is_multi_target:
            if target is None or target not in self.target_heads:
                raise ValueError(
                    f"Multi-target model requires a valid ``target`` name. "
                    f"Got target={target!r}, available targets: "
                    f"{sorted(self.target_heads.keys())}."
                )
            return torch.sigmoid(head_outputs[target])
        return torch.sigmoid(head_outputs)

    @torch.no_grad()
    def get_embedding(self, batch) -> torch.Tensor:
        """Return the raw encoder pooled vector."""
        self.eval()
        return self.encoder(batch)

    @torch.no_grad()
    def get_head_output(self, batch, target: Optional[str] = None) -> torch.Tensor:
        """Return the logits from the specified head (no sigmoid).

        In single-target mode, ``target`` is ignored and returns from the
        single pretrained representation head.
        In multi-target mode, ``target`` must specify which head to use.
        """
        self.eval()
        x = self.encoder(batch)
        if self.is_multi_target:
            if target is None or target not in self.target_heads:
                raise ValueError(
                    f"Multi-target model requires a valid ``target`` name. "
                    f"Got target={target!r}, available targets: "
                    f"{sorted(self.target_heads.keys())}."
                )
            return self.target_heads[target](x)
        return self.fingerprint_head(x)
