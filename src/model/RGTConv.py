from typing import Optional, Tuple, Union

import torch
from torch import nn

from .GTConv import GTConv


class RGTConv(nn.Module):
    """
    Recurrent Graph Transformer Convolution.
    Wraps a single GTConv layer and applies it ``num_iterations`` times.
    On iterations after the first, a learnable projection maps the output
    back to ``in_channels`` so the same GTConv can be reused.
    """

    def __init__(self, num_iterations: int = 2, **gtconv_kwargs):
        super().__init__()
        if num_iterations < 1:
            raise ValueError(
                f"RGTConv num_iterations must be >= 1, got {num_iterations}"
            )
        self.num_iterations = num_iterations
        self.gt_conv = GTConv(**gtconv_kwargs)

        in_ch = gtconv_kwargs.get("in_channels")
        if in_ch is None:
            raise ValueError(
                "RGTConv requires 'in_channels' to be passed to the underlying GTConv"
            )
        out_ch = self.gt_conv.out_channels
        if in_ch != out_ch:
            self.proj = nn.Linear(out_ch, in_ch, bias=False)
        else:
            self.proj = None

    def reset_parameters(self):
        self.gt_conv.reset_parameters()
        if (
            self.proj is not None
            and hasattr(self.proj, "weight")
            and self.proj.weight is not None
        ):
            nn.init.xavier_uniform_(self.proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        last_was_tuple = False
        for i in range(self.num_iterations):
            if i > 0 and self.proj is not None:
                x = self.proj(x)

            out = self.gt_conv(x, edge_index, edge_attr=edge_attr)

            if isinstance(out, tuple):
                x, edge_attr = out
                last_was_tuple = True
            else:
                x = out
                last_was_tuple = False

        if last_was_tuple:
            return x, edge_attr
        return x
