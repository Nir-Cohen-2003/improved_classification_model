import torch
import torch.nn as nn
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
from .mlp_heads import create_mlp_head
from ..config import ModelConfig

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
            head_type=config.head_type,
            input_dim=self.encoder.output_dim,
            output_dim=2,
            hidden_dim=config.hidden_dim,
            num_layers=config.head_num_layers if config.head_num_layers > 0 else config.mlp_depth,
            dropout_rate=config.dropout,
            use_layer_norm=config.head_use_layer_norm,
        )

    def forward(self, batch: Data):
        x = self.encoder(batch)
        logits = self.classifier(x)
        return logits
