"""
MLP head implementations for model output layers.
Supports both standard MLP and unfolding/expansion MLP architectures.
"""
from typing import List

import torch
import torch.nn as nn


class UnfoldingMLP(nn.Module):
    """
    Constructs an MLP that unfolds from an input dimension to an output dimension.
    Uses a controlled expansion/reduction strategy with layer normalization.

    The architecture is defined by a list of hidden-layer sizes::

        hidden_layers_sizes=[]       →  [input, output]              → 1 Linear  (pure linear)
        hidden_layers_sizes=[512]    →  [input, 512, output]         → 2 Linears (1 hidden)
        hidden_layers_sizes=[256,64] →  [input, 256, 64, output]    → 3 Linears (2 hidden)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers_sizes: List[int],
        dropout_rate: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        if not isinstance(hidden_layers_sizes, list) or not all(isinstance(s, int) and s > 0 for s in hidden_layers_sizes):
            raise ValueError(
                f"hidden_layers_sizes must be a list of positive ints, got {hidden_layers_sizes}"
            )

        layer_sizes = [input_dim] + list(hidden_layers_sizes) + [output_dim]

        self.output_dim = output_dim
        self.last_hidden_layer_dim = layer_sizes[-2]
        self.mlp = self._build_mlp(layer_sizes, dropout_rate, use_layer_norm)

        # Scale down the final output layer to keep initial head outputs small.
        # This prevents large gradients feeding back into the encoder without
        # changing the loss landscape for cosine-similarity targets.
        final_linear = self.mlp[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.normal_(final_linear.weight, mean=0.0, std=0.02 / (self.output_dim ** 0.5))
        if final_linear.bias is not None:
            nn.init.zeros_(final_linear.bias)

    def get_last_hidden_layer(self, x: torch.Tensor) -> torch.Tensor:
        """Apply every module in ``self.mlp`` except the final ``nn.Linear``."""
        for module in self.mlp[:-1]:
            x = module(x)
        return x

    @staticmethod
    def _build_mlp(
        layer_sizes: List[int], dropout_rate: float, use_layer_norm: bool
    ) -> nn.Module:
        """Build a plain PyTorch MLP matching the old PyG ``gnn.MLP`` layout."""
        layers: List[nn.Module] = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            # The previous PyG MLP used ``plain_last=True``: no norm/activation/dropout
            # on the final layer.
            if i < len(layer_sizes) - 2:
                if use_layer_norm:
                    layers.append(nn.LayerNorm(layer_sizes[i + 1]))
                layers.append(nn.ReLU())
                if dropout_rate > 0.0:
                    layers.append(nn.Dropout(dropout_rate))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def create_mlp_head(
    input_dim: int,
    output_dim: int,
    hidden_layers_sizes: List[int],
    dropout_rate: float = 0.1,
    use_layer_norm: bool = True,
) -> nn.Module:
    """
    Factory function to create an UnfoldingMLP head.

    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        hidden_layers_sizes: List of hidden layer sizes (empty = pure linear)
        dropout_rate: Dropout probability
        use_layer_norm: Whether to use layer normalization

    Returns:
        Configured UnfoldingMLP module
    """
    return UnfoldingMLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_layers_sizes=hidden_layers_sizes,
        dropout_rate=dropout_rate,
        use_layer_norm=use_layer_norm,
    )
