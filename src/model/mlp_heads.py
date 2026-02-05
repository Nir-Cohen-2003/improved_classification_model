"""
MLP head implementations for GNN output layers.
Supports both standard MLP and unfolding/expansion MLP architectures.
"""
import torch
import torch.nn as nn
from typing import Optional, Literal, List
import torch_geometric.nn as gnn


class UnfoldingMLP(nn.Module):
    """
    Constructs an MLP that unfolds from an input dimension to an output dimension.
    Uses a controlled expansion strategy with layer normalization.
    
    The architecture progressively expands the hidden dimensions from input to output,
    using either logarithmic growth or specified number of layers with constant log factor growth.
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_layers: Optional[int] = None,
        dropout_rate: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        if num_layers is not None and num_layers <= 0:
            raise ValueError(f"num_layers must be positive if specified, got {num_layers}")

        layer_sizes = self._compute_layer_sizes(input_dim, output_dim, num_layers)

        self.mlp = gnn.MLP(
            channel_list=layer_sizes,
            dropout=dropout_rate,
            norm='layer_norm' if use_layer_norm else None
        )

    def _compute_layer_sizes(
        self,
        input_dim: int,
        output_dim: int,
        num_layers: Optional[int]
    ) -> List[int]:
        """Compute the intermediate layer sizes for the unfolding MLP."""
        layer_sizes = [input_dim]

        if num_layers is not None:
            # Use specified number of layers
            if num_layers == 1:
                layer_sizes.append(output_dim)
            else:
                if output_dim <= input_dim:
                    # Linear interpolation for reduction
                    step = (output_dim - input_dim) / (num_layers - 1)
                    for i in range(1, num_layers):
                        next_size = int(input_dim + i * step)
                        layer_sizes.append(max(1, next_size))
                    layer_sizes[-1] = output_dim
                else:
                    # Exponential growth for expansion
                    growth_factor = (output_dim / input_dim) ** (1.0 / (num_layers - 1))
                    current_size = input_dim
                    for i in range(1, num_layers - 1):
                        current_size = int(current_size * growth_factor)
                        layer_sizes.append(current_size)
                    layer_sizes.append(output_dim)
        else:
            # Auto-calculate layers using doubling strategy
            current_size = input_dim
            if current_size > 0 and output_dim > current_size:
                while current_size * 2 <= output_dim:
                    current_size *= 2
                    layer_sizes.append(current_size)

            if layer_sizes[-1] != output_dim:
                layer_sizes.append(output_dim)

        return layer_sizes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class StandardMLP(nn.Module):
    """
    Standard MLP with fixed hidden dimension across all layers.
    Uses gnn.MLP internally with consistent hidden dimension.
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout_rate: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim must be positive, got {output_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.mlp = gnn.MLP(
            in_channels=input_dim,
            hidden_channels=hidden_dim,
            out_channels=output_dim,
            num_layers=num_layers,
            dropout=dropout_rate,
            norm='layer_norm' if use_layer_norm else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def create_mlp_head(
    head_type: Literal["unfolding", "standard"],
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout_rate: float = 0.1,
    use_layer_norm: bool = True,
) -> nn.Module:
    """
    Factory function to create MLP heads based on configuration.
    
    Args:
        head_type: Type of MLP architecture ("unfolding" or "standard")
        input_dim: Input dimension
        output_dim: Output dimension  
        hidden_dim: Hidden dimension (used for standard MLP, fallback for unfolding)
        num_layers: Number of layers (used for standard MLP, optional for unfolding)
        dropout_rate: Dropout probability
        use_layer_norm: Whether to use layer normalization
    
    Returns:
        Configured MLP module
    """
    if head_type == "unfolding":
        return UnfoldingMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=num_layers if num_layers > 0 else None,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
        )
    elif head_type == "standard":
        return StandardMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
        )
    else:
        raise ValueError(
            f"Unknown head_type: {head_type}. Expected 'unfolding' or 'standard'. "
            f"Received head_type={head_type} with type={type(head_type)}"
        )
