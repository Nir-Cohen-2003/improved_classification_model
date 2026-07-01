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

    The architecture progressively expands or reduces hidden dimensions based on the specified
    number of hidden layers, calculating appropriate growth factors automatically.

    ``num_hidden_layers`` counts the hidden layers (layers with activation /
    norm / dropout).  The total number of ``nn.Linear`` layers is
    ``num_hidden_layers + 1``::

        num_hidden_layers=0  →  [input, output]              → 1 Linear  (pure linear)
        num_hidden_layers=1  →  [input, h1, output]          → 2 Linears (1 hidden)
        num_hidden_layers=2  →  [input, h1, h2, output]      → 3 Linears (2 hidden)
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_hidden_layers: int,
        dropout_rate: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        if num_hidden_layers < 0:
            raise ValueError(
                f"num_hidden_layers must be non-negative, got {num_hidden_layers}"
            )

        layer_sizes = self._compute_layer_sizes(input_dim, output_dim, num_hidden_layers)

        self.output_dim = output_dim
        self.mlp = self._build_mlp(layer_sizes, dropout_rate, use_layer_norm)

        # Scale down the final output layer to keep initial head outputs small.
        # This prevents large gradients feeding back into the encoder without
        # changing the loss landscape for cosine-similarity targets.
        final_linear = self.mlp[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.normal_(final_linear.weight, mean=0.0, std=0.02 / (self.output_dim ** 0.5))
        if final_linear.bias is not None:
            nn.init.zeros_(final_linear.bias)

    def _compute_layer_sizes(
        self,
        input_dim: int,
        output_dim: int,
        num_hidden_layers: int,
    ) -> List[int]:
        """Compute the intermediate layer sizes for the unfolding MLP.

        Returns a list of ``num_hidden_layers + 2`` entries:
        ``[input, h_1, ..., h_{num_hidden_layers}, output]``.
        """
        layer_sizes = [input_dim]
        total_linears = num_hidden_layers + 1  # number of nn.Linear layers

        if num_hidden_layers == 0:
            layer_sizes.append(output_dim)
        elif output_dim <= input_dim:
            # Linear interpolation for reduction
            step = (output_dim - input_dim) / total_linears
            for i in range(1, total_linears):
                next_size = int(input_dim + i * step)
                layer_sizes.append(max(1, next_size))
            layer_sizes[-1] = output_dim
        else:
            # Exponential growth for expansion
            growth_factor = (output_dim / input_dim) ** (1.0 / total_linears)
            current_size = input_dim
            for _ in range(total_linears - 1):
                current_size = int(current_size * growth_factor)
                layer_sizes.append(current_size)
            layer_sizes.append(output_dim)

        return layer_sizes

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
    num_hidden_layers: int,
    dropout_rate: float = 0.1,
    use_layer_norm: bool = True,
) -> nn.Module:
    """
    Factory function to create an UnfoldingMLP head.

    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        num_hidden_layers: Number of hidden layers (0 = pure linear)
        dropout_rate: Dropout probability
        use_layer_norm: Whether to use layer normalization

    Returns:
        Configured UnfoldingMLP module
    """
    return UnfoldingMLP(
        input_dim=input_dim,
        output_dim=output_dim,
        num_hidden_layers=num_hidden_layers,
        dropout_rate=dropout_rate,
        use_layer_norm=use_layer_norm,
    )
