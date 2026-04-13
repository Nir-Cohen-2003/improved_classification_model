import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
from torch_geometric.nn.aggr import MultiAggregation

from .mlp_heads import create_mlp_head


class GTConv(MessagePassing):
    res_proj: nn.Module
    WE_logits: Optional[nn.Linear]
    WE_value: Optional[nn.Linear]
    WOe: Optional[nn.Linear]
    ffn_e: Optional[nn.Module]
    norm0e: Optional[nn.LayerNorm]
    norm1e: Optional[nn.LayerNorm]
    n_gate: Optional[nn.Linear]
    e_gate: Optional[nn.Linear]
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: Optional[int],
        heads: int,
        gate: bool,
        qkv_bias: bool,
        dropout: float,
        ffn_expansion: int,
        aggregators: Sequence[str],
        concat: bool = False,
    ):
        """
        Graph Transformer Convolution (GTConv).
        Adapted to match project conventions and support dimension changes.
        """
        if len(aggregators) == 1 and aggregators[0] in ("sum", "add"):
            aggr = "add"
        else:
            aggr = MultiAggregation(aggregators, mode="cat")

        super().__init__(node_dim=0, aggr=aggr)

        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        
        self.concat = concat
        self.heads = heads
        self.aggregators = aggregators
        self.num_aggrs = len(aggregators)
        
        # In this project, out_channels is the dimension per head if concat=True
        if concat:
            self.out_channels = out_channels * heads
            self.head_dim = out_channels
        else:
            if out_channels % heads != 0:
                raise ValueError(
                    f"out_channels ({out_channels}) must be divisible by heads ({heads}) when concat=False"
                )
            self.out_channels = out_channels
            self.head_dim = out_channels // heads

        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.dropout_p = dropout
        self.gate = gate
        self.qkv_bias = qkv_bias

        # Node projections
        self.WQ = nn.Linear(in_channels, self.head_dim * heads, bias=qkv_bias)
        self.WK = nn.Linear(in_channels, self.head_dim * heads, bias=qkv_bias)
        self.WV = nn.Linear(in_channels, self.head_dim * heads, bias=qkv_bias)

        # Node output projection
        self.WO = nn.Linear(self.head_dim * heads * self.num_aggrs, self.out_channels, bias=True)

        # Residual projection for nodes
        if in_channels != self.out_channels:
            self.res_proj = nn.Linear(in_channels, self.out_channels, bias=False)
        else:
            self.res_proj = nn.Identity()

        # Edge-related modules
        if edge_dim is not None:
            self.WE_logits = nn.Linear(edge_dim, heads, bias=True)
            self.WE_value = nn.Linear(edge_dim, self.head_dim * heads, bias=True)
            self.WOe = nn.Linear(self.out_channels, edge_dim, bias=True)

            self.ffn_e = create_mlp_head(
                input_dim=edge_dim,
                output_dim=edge_dim,
                num_layers=2,
                dropout_rate=dropout,
                use_layer_norm=True,
            )
            self.norm0e = nn.LayerNorm(edge_dim)
            self.norm1e = nn.LayerNorm(edge_dim)
        else:
            self.WE_logits = None
            self.WE_value = None
            self.WOe = None
            self.ffn_e = None
            self.norm0e = None
            self.norm1e = None

        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(self.out_channels)

        if gate:
            self.n_gate = nn.Linear(in_channels, self.head_dim * heads, bias=True)
            if edge_dim is not None:
                self.e_gate = nn.Linear(edge_dim, heads, bias=True)
            else:
                self.e_gate = None
        else:
            self.n_gate = None
            self.e_gate = None

        self.dropout_layer = nn.Dropout(p=dropout)
        self.attn_dropout = nn.Dropout(p=dropout)

        self.ffn = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.out_channels * ffn_expansion, self.out_channels),
            nn.Dropout(dropout),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.WQ.weight)
        nn.init.xavier_uniform_(self.WK.weight)
        nn.init.xavier_uniform_(self.WV.weight)
        nn.init.xavier_uniform_(self.WO.weight)

        if hasattr(self.res_proj, "weight") and self.res_proj.weight is not None:
            nn.init.xavier_uniform_(self.res_proj.weight)

        if self.edge_dim is not None:
            if self.WE_logits is not None:
                nn.init.xavier_uniform_(self.WE_logits.weight)
            if self.WE_value is not None:
                nn.init.xavier_uniform_(self.WE_value.weight)
            if self.WOe is not None:
                nn.init.xavier_uniform_(self.WOe.weight)
            if self.ffn_e is not None:
                # self.ffn_e is UnfoldingMLP
                self.ffn_e.mlp.reset_parameters()
            if self.norm0e is not None:
                self.norm0e.reset_parameters()
            if self.norm1e is not None:
                self.norm1e.reset_parameters()

        if self.gate:
            if self.n_gate is not None:
                nn.init.xavier_uniform_(self.n_gate.weight)
            if self.e_gate is not None:
                nn.init.xavier_uniform_(self.e_gate.weight)

        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        # self.ffn is Sequential now
        for layer in self.ffn:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        x_res = x
        edge_res = edge_attr

        x_norm = self.norm1(x_res)

        Q = self.WQ(x_norm).view(-1, self.heads, self.head_dim)
        K = self.WK(x_norm).view(-1, self.heads, self.head_dim)
        V = self.WV(x_norm).view(-1, self.heads, self.head_dim)

        G = self.n_gate(x_norm).view(-1, self.heads, self.head_dim) if (self.gate and self.n_gate is not None) else None

        E_val = None
        if self.edge_dim is not None and edge_attr is not None and self.norm0e is not None and self.WE_value is not None:
            edge_attr_norm = self.norm0e(edge_attr)
            E_val = self.WE_value(edge_attr_norm).view(-1, self.heads, self.head_dim)

        out = self.propagate(
            edge_index, Q=Q, K=K, V=V, G=G, edge_attr=edge_attr,
            E_val=E_val, size=None,
        )
        out = out.view(-1, self.out_channels * self.num_aggrs)

        attn_out = self.WO(out)
        attn_out = self.dropout_layer(attn_out)
        
        # Residual projection if needed
        x1 = self.res_proj(x_res) + attn_out

        x1_norm = self.norm2(x1)
        ffn_out = self.ffn(x1_norm)
        # ffn_out = self.dropout_layer(ffn_out) # dropout is now inside Sequential
        x_out = x1 + ffn_out

        if self.edge_dim is None or edge_attr is None or self.WOe is None or self.norm1e is None or self.ffn_e is None:
            return x_out

        src, dst = edge_index[0], edge_index[1]
        eij = (Q[dst] * K[src]) / math.sqrt(self.head_dim)
        if E_val is not None:
            eij = eij * E_val

        e_context = eij.view(-1, self.out_channels)
        e_attn = self.WOe(e_context)
        e_attn = self.dropout_layer(e_attn)

        e1 = edge_res + e_attn
        e1_norm = self.norm1e(e1)
        e_ffn = self.ffn_e(e1_norm)
        e_ffn = self.dropout_layer(e_ffn)
        edge_out = e1 + e_ffn

        return x_out, edge_out

    def message(self, Q_i, K_j, V_j, G_j, index, edge_attr=None, E_val=None):
        Dh = self.head_dim
        logits_vec = (Q_i * K_j) / math.sqrt(Dh)

        if self.edge_dim is not None and edge_attr is not None and self.WE_logits is not None:
            E_bias = self.WE_logits(edge_attr)
            if E_val is not None:
                V_j = V_j + E_val
        else:
            E_bias = 0.0

        if self.gate and G_j is not None:
            V_j = V_j * torch.sigmoid(G_j)

        logits = logits_vec.sum(dim=-1)
        if isinstance(E_bias, torch.Tensor):
            logits = logits + E_bias

        if self.gate and self.e_gate is not None and edge_attr is not None:
            e_gate = self.e_gate(edge_attr)
            logits = logits * torch.sigmoid(e_gate)

        alpha = softmax(logits, index)
        alpha = self.attn_dropout(alpha)

        return alpha.view(-1, self.heads, 1) * V_j
