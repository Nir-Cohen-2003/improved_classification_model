import torch
import torch.nn as nn
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from ..configs import ModelConfig

class SimpleGNNClassifier(nn.Module):
    def __init__(
        self, 
        config: ModelConfig, 
        norm_vec_formula_elements: torch.Tensor, 
        max_dbe_val: torch.Tensor
    ):
        super().__init__()
        self.encoder = SpectralEncoder(config, norm_vec_formula_elements, max_dbe_val)
        
        self.classifier = create_mlp_head(
            input_dim=self.encoder.output_dim,
            output_dim=config.head_output_dim if hasattr(config, 'head_output_dim') else 2,
            num_layers=config.head_num_layers,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )

    def forward(self, batch: Data):
        x = self.encoder(batch)
        logits = self.classifier(x)
        return logits
