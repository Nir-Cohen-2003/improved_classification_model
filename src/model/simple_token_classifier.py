"""
Token-based classifier for Stage 3 fine-tuning.

This is the token analogue of ``SimpleGNNClassifier``: it wraps a
:class:`SpectralTokenEncoder`, an optional pretraining head, and a classifier
backend, consuming :class:`~src.data.token_dataloader.TokenBatch` inputs.
"""

from typing import Optional

import torch
import torch.nn as nn

from ..configs import FinetuneModelConfig, MLPHeadConfig
from .mlp_heads import create_mlp_head
from .spectral_token_encoder import SpectralTokenEncoder


class SimpleTokenClassifier(nn.Module):
    """Token encoder + optional pretraining head + classifier backend.

    Mirrors the architecture modes of ``SimpleGNNClassifier``:

    1. **Encoder → MLP** (default):
       ``TokenBatch → encoder → classifier_mlp → logits``
    2. **Encoder → Pretraining Head → MLP**:
       ``TokenBatch → encoder → pretraining_head → classifier_mlp → logits``
    3. **Encoder → (Pretraining Head) → Extract embeddings**:
       For non-MLP backends, ``forward()`` returns the embedding vector.

    Args:
        config: Fine-tune model configuration.
        norm_vec_formula_elements: Normalisation vector for formula elements.
        max_dbe_val: Maximum DBE value.
        num_classes: Number of output classes.
        max_peaks: Maximum fragment tokens per spectrum.
        mask_logic: Attention mask logic name.
        pretraining_head: Optional pretraining head (e.g. fingerprint_head
            from ``SpectralTokenRegressor``). When provided and
            ``config.classifier.embedding_source == "head"``, the classifier
            receives the pretraining head's output instead of the encoder's
            pooled output.
        classifier_backend: Optional pre-built classifier backend. If ``None``
            and ``config.classifier.classifier_type == "mlp"``, an MLP head
            is created automatically from ``config.classifier.mlp_head``.
    """

    def __init__(
        self,
        config: FinetuneModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        num_classes: int = 2,
        max_peaks: int = 128,
        mask_logic: str = "formula_dominance",
        pretraining_head: Optional[nn.Module] = None,
        classifier_backend: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config
        self.encoder = SpectralTokenEncoder(
            config,
            norm_vec_formula_elements,
            max_dbe_val,
            max_peaks=max_peaks,
            mask_logic=mask_logic,
        )

        # Optional pretraining head (e.g. fingerprint predictor from Stage 1)
        self.pretraining_head = pretraining_head

        # Determine classifier input dimension
        if (
            self.config.classifier.embedding_source == "head"
            and self.pretraining_head is not None
        ):
            self._classifier_input_dim = self.pretraining_head.output_dim
        else:
            self._classifier_input_dim = self.encoder.output_dim

        # Classifier backend
        if classifier_backend is not None:
            self.classifier = classifier_backend
        elif config.classifier.classifier_type == "mlp":
            mlp_cfg = config.classifier.mlp_head
            # Backward compatibility: if classifier config is default,
            # fall back to the legacy ``head`` field.
            if (
                mlp_cfg.num_layers == MLPHeadConfig().num_layers
                and mlp_cfg.use_layer_norm == MLPHeadConfig().use_layer_norm
                and mlp_cfg.dropout == MLPHeadConfig().dropout
            ):
                mlp_cfg = config.head
            self.classifier = create_mlp_head(
                input_dim=self._classifier_input_dim,
                output_dim=num_classes,
                num_layers=mlp_cfg.num_layers,
                dropout_rate=mlp_cfg.dropout,
                use_layer_norm=mlp_cfg.use_layer_norm,
            )
        else:
            # Non-MLP backends are not nn.Modules; they live outside the model
            # and are applied after embedding extraction.
            self.classifier = None

    def forward(self, batch) -> torch.Tensor:
        """Forward pass.

        Returns encoder embeddings when a non-MLP backend is configured,
        otherwise returns classifier logits.
        """
        x = self.encoder(batch)

        if (
            self.pretraining_head is not None
            and self.config.classifier.embedding_source == "head"
        ):
            x = self.pretraining_head(x)

        if self.classifier is not None:
            return self.classifier(x)

        # For non-MLP backends, return the embedding vector
        return x

    def get_embedding(self, batch) -> torch.Tensor:
        """Extract the embedding vector that classifiers consume."""
        x = self.encoder(batch)
        if (
            self.pretraining_head is not None
            and self.config.classifier.embedding_source == "head"
        ):
            x = self.pretraining_head(x)
        return x

    @property
    def classifier_input_dim(self) -> int:
        """Dimensionality of the vector fed into the classifier backend."""
        return self._classifier_input_dim
