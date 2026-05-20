import torch
import torch.nn as nn
from torch_geometric.data import Data
from typing import Optional

from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from .classifier_backends import MLPClassifierBackend
from ..configs import FinetuneModelConfig, MLPHeadConfig


class SimpleGNNClassifier(nn.Module):
    """GNN encoder + optional pretraining head + classifier backend.

    This model supports multiple classifier backends (MLP, XGBoost, RF,
    TabPFN, TabICL) and can optionally insert a pretraining head
    (e.g. fingerprint predictor) between the encoder and the classifier.

    Architecture modes:
    1. **Encoder → MLP** (default, backward compatible):
       ``batch → encoder → classifier_mlp → logits``
    2. **Encoder → Pretraining Head → MLP**:
       ``batch → encoder → pretraining_head → classifier_mlp → logits``
    3. **Encoder → (Pretraining Head) → Extract embeddings**:
       For non-MLP backends, ``forward()`` returns the embedding vector
       that the backend will classify on.

    Args:
        config: Finetune model configuration.
        norm_vec_formula_elements: Normalisation vector for formula elements.
        max_dbe_val: Maximum DBE value.
        num_classes: Number of output classes.
        node_feature_dim: Optional override for node feature dimension.
        edge_feature_dim: Optional override for edge feature dimension.
        pretraining_head: Optional pretraining head (e.g. fingerprint_head
            from ``SpectralFingerprintRegressor``). When provided and
            ``config.classifier.embedding_source == "head"``, the classifier
            receives the pretraining head's output instead of the encoder's
            pooled output.
        classifier_backend: Optional pre-built classifier backend. If ``None``
            and ``config.classifier.classifier_type == "mlp"``, an MLP head
            is created automatically from ``config.head`` (legacy) or
            ``config.classifier.mlp_head``.
    """

    def __init__(
        self,
        config: FinetuneModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        num_classes: int = 2,
        node_feature_dim: Optional[int] = None,
        edge_feature_dim: Optional[int] = None,
        pretraining_head: Optional[nn.Module] = None,
        classifier_backend: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config
        self.encoder = SpectralEncoder(
            config,
            norm_vec_formula_elements,
            max_dbe_val,
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
        )

        # Optional pretraining head (e.g. fingerprint predictor from Stage 1)
        self.pretraining_head = pretraining_head

        # Determine classifier input dimension
        if (
            self.config.classifier.embedding_source == "head"
            and self.pretraining_head is not None
        ):
            # We need to know the output dimension of the pretraining head.
            # This is typically set externally when the head is built.
            self._classifier_input_dim = getattr(
                self.pretraining_head, "output_dim", self.encoder.output_dim
            )
        else:
            self._classifier_input_dim = self.encoder.output_dim

        # Classifier backend
        if classifier_backend is not None:
            self.classifier = classifier_backend
        elif config.classifier.classifier_type == "mlp":
            # Backward compatibility: if classifier config is default,
            # fall back to the legacy ``head`` field.
            mlp_cfg = config.classifier.mlp_head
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
            # and are applied after embedding extraction.  We store None here.
            self.classifier = None

    def forward(self, batch: Data) -> torch.Tensor:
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
            logits = self.classifier(x)
            return logits

        # For non-MLP backends, return the embedding vector
        return x

    def get_embedding(self, batch: Data) -> torch.Tensor:
        """Extract the embedding vector that classifiers consume.

        This is useful for non-MLP backends (XGBoost, RF, TabPFN, TabICL)
        that need a frozen embedding matrix.
        """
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
