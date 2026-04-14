import torch
import torch.nn as nn
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from typing import Optional

from ..configs import FinetuneModelConfig

class SimpleGNNClassifier(nn.Module):
    def __init__(
        self,
        config: FinetuneModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        num_classes: int = 2,
        node_feature_dim: Optional[int] = None,
        edge_feature_dim: Optional[int] = None,
    ):
        super().__init__()
        self.encoder = SpectralEncoder(
            config, norm_vec_formula_elements, max_dbe_val,
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
        )

        self.classifier = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=num_classes,
            num_layers=config.head.num_layers,
            dropout_rate=config.head.dropout,
            use_layer_norm=config.head.use_layer_norm,
        )

    def forward(self, batch: Data):
        x = self.encoder(batch)
        logits = self.classifier(x)
        return logits
