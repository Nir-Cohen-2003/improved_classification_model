import torch
import torch.nn as nn
import torch_geometric.nn as gnn
from torch_geometric.data import Data
from .spectral_encoder import SpectralEncoder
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
        
        self.classifier = gnn.models.MLP( #type: ignore
            in_channels=self.encoder.output_dim,
            hidden_channels=config.hidden_dim,
            out_channels=2,
            num_layers=config.mlp_depth
        )

    def forward(self, batch: Data):
        x = self.encoder(batch)
        logits = self.classifier(x)
        return logits
