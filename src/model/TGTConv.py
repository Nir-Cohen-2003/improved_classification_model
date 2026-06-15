import math
from typing import Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch, to_dense_adj

class TGTConv(nn.Module):
    W_e: Optional[nn.Linear]
    res_proj: nn.Module
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: Optional[int],
        heads: int,
        gate: bool,
        bias: bool,
        qkv_bias: bool,
        dropout: float,
        ffn_expansion: int,
        concat: bool = False,
        tgt_pair_hidden_dim: int = 64,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.heads = heads
        self.gate = gate
        self.bias = bias
        self.concat = concat
        self.dropout_p = dropout
        self.tgt_pair_hidden_dim = tgt_pair_hidden_dim

        if concat:
            self.out_channels = out_channels * heads
            self.head_dim = out_channels
        else:
            if out_channels % heads != 0:
                raise ValueError(f"out_channels ({out_channels}) must be divisible by heads ({heads})")
            self.out_channels = out_channels
            self.head_dim = out_channels // heads

        # Projections to pair hidden dim
        self.W_xi = nn.Linear(in_channels, tgt_pair_hidden_dim, bias=True)
        self.W_xj = nn.Linear(in_channels, tgt_pair_hidden_dim, bias=True)
        if edge_dim is not None:
            self.W_e = nn.Linear(edge_dim, tgt_pair_hidden_dim, bias=True)
        else:
            self.W_e = None

        self.pair_norm = nn.LayerNorm(tgt_pair_hidden_dim)

        # Projections for Q, K, V
        self.WQ = nn.Linear(tgt_pair_hidden_dim, self.head_dim * heads, bias=qkv_bias)
        self.WK = nn.Linear(tgt_pair_hidden_dim, self.head_dim * heads, bias=qkv_bias)
        self.WV = nn.Linear(tgt_pair_hidden_dim, self.head_dim * heads, bias=qkv_bias)

        if self.bias:
            self.WB = nn.Linear(tgt_pair_hidden_dim, heads, bias=True)
        if self.gate:
            self.WG = nn.Linear(tgt_pair_hidden_dim, self.head_dim * heads, bias=True)

        self.WO = nn.Linear(self.head_dim * heads, self.out_channels, bias=True)

        # Residual projection
        if in_channels != self.out_channels:
            self.res_proj = nn.Linear(in_channels, self.out_channels, bias=False)
        else:
            self.res_proj = nn.Identity()

        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(self.out_channels)

        self.dropout_layer = nn.Dropout(p=dropout)
        self.attn_dropout = nn.Dropout(p=dropout)

        self.ffn = nn.Sequential(
            nn.Linear(self.out_channels, self.out_channels * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.out_channels * ffn_expansion, self.out_channels),
            nn.Dropout(dropout),
        )

        if edge_dim is not None:
            self.edge_out_proj = nn.Linear(tgt_pair_hidden_dim + self.out_channels, edge_dim, bias=True)
            self.norm_e = nn.LayerNorm(edge_dim)
            self.ffn_e = nn.Sequential(
                nn.Linear(edge_dim, edge_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(edge_dim * 2, edge_dim),
                nn.Dropout(dropout),
            )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_xi.weight)
        nn.init.xavier_uniform_(self.W_xj.weight)
        if self.W_e is not None:
            nn.init.xavier_uniform_(self.W_e.weight)
        
        nn.init.xavier_uniform_(self.WQ.weight)
        nn.init.xavier_uniform_(self.WK.weight)
        nn.init.xavier_uniform_(self.WV.weight)
        nn.init.xavier_uniform_(self.WO.weight)
        if self.bias:
            nn.init.xavier_uniform_(self.WB.weight)
        if self.gate:
            nn.init.xavier_uniform_(self.WG.weight)

        if self.res_proj is not None and self.res_proj.weight is not None:
            nn.init.xavier_uniform_(self.res_proj.weight)
        
        if self.edge_dim is not None:
            nn.init.xavier_uniform_(self.edge_out_proj.weight)
            for layer in self.ffn_e:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()

        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        self.pair_norm.reset_parameters()
        for layer in self.ffn:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None, batch: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        x_norm = self.norm1(x)

        # 1. Convert to dense
        x_dense, mask = to_dense_batch(x_norm, batch)  # x_dense: (B, N, D), mask: (B, N)
        B, N, D = x_dense.shape

        if self.edge_dim is not None and edge_attr is not None:
            adj_dense = to_dense_adj(edge_index, batch, edge_attr=edge_attr, max_num_nodes=N) # (B, N, N, D_e)
        else:
            adj_dense = None

        # 2. Pair embeddings
        X_i = self.W_xi(x_dense) # (B, N, D_p)
        X_j = self.W_xj(x_dense) # (B, N, D_p)

        Z = X_i.unsqueeze(2) + X_j.unsqueeze(1) # (B, N, N, D_p)
        if adj_dense is not None and self.W_e is not None:
            Z = Z + self.W_e(adj_dense)

        Z = F.relu(self.pair_norm(Z)) # (B, N, N, D_p)

        # 3. Projections
        Q = self.WQ(Z).view(B, N, N, self.heads, self.head_dim)
        K = self.WK(Z).view(B, N, N, self.heads, self.head_dim)
        V = self.WV(Z).view(B, N, N, self.heads, self.head_dim)

        # 4. Attention Scores
        # Q_ij * K_jk -> S_ijk
        S = torch.einsum('bijhd,bjkhd->bijkh', Q, K) / math.sqrt(self.head_dim)

        if self.bias:
            B_bias = self.WB(Z).view(B, N, N, self.heads) # B_ik
            S = S + B_bias.unsqueeze(2) # Add to S_ijk along j dim

        # Masking out invalid k
        pad_mask = mask.view(B, 1, 1, N, 1)
        S = S.masked_fill(~pad_mask, -1e9)
        
        A = torch.softmax(S, dim=3) # (B, N, N, N, heads)
        A = self.attn_dropout(A)

        # 5. Gate & Update
        Gate_sig: Optional[torch.Tensor] = None
        if self.gate:
            G = self.WG(Z).view(B, N, N, self.heads, self.head_dim) # G_ik
            Gate_sig = torch.sigmoid(G)

        # Loop over i to avoid OOM by expanding the 6D tensor
        Z_update_list = []
        for i in range(N):
            A_i = A[:, i, :, :, :] # (B, N, N, h)
            if self.gate:
                assert Gate_sig is not None  # invariant: set when self.gate is True
                Gate_i = Gate_sig[:, i, :, :, :] # (B, N, h, d)
                Z_i = torch.einsum('bjkh,bjkhd,bkhd->bjhd', A_i, V, Gate_i)
            else:
                Z_i = torch.einsum('bjkh,bjkhd->bjhd', A_i, V)
            Z_update_list.append(Z_i)
        
        Z_update = torch.stack(Z_update_list, dim=1) # (B, N, N, h, d)
        Z_update = Z_update.reshape(B, N, N, self.heads * self.head_dim)
        Z_out = self.WO(Z_update) # (B, N, N, D_out)
        Z_out = self.dropout_layer(Z_out)

        # Aggregate back to nodes. Z_out_ij is information from j to i. 
        # Sum over valid j.
        mask_j = mask.view(B, 1, N, 1)
        Z_out_masked = Z_out * mask_j
        
        # Mean aggregation over valid degree
        deg = mask.sum(dim=1, keepdim=True).view(B, 1, 1).clamp(min=1)
        X_update = Z_out_masked.sum(dim=2) / deg # (B, N, D_out)

        # 6. Residual and FFN
        x_dense_res = self.res_proj(x_dense)
        X_new = x_dense_res + X_update

        X_new_norm = self.norm2(X_new)
        X_out = X_new + self.ffn(X_new_norm)

        # Convert back to flat
        x_flat = X_out[mask]

        if self.edge_dim is None or edge_attr is None:
            return x_flat

        # 7. Edge features update
        row, col = edge_index[0], edge_index[1]
        
        # Compute local node indices for dense tensors
        counts = torch.bincount(batch, minlength=B)
        ptr = torch.cat([torch.tensor([0], device=x.device), counts.cumsum(0)])
        
        edge_batch = batch[row]
        local_row = row - ptr[edge_batch]
        local_col = col - ptr[edge_batch]

        # Extract pair features
        z_pair = Z[edge_batch, local_row, local_col]
        z_out_pair = Z_out[edge_batch, local_row, local_col]
        
        e_in = torch.cat([z_pair, z_out_pair], dim=-1)
        e_attn = self.edge_out_proj(e_in)
        e_attn = self.dropout_layer(e_attn)
        
        e_new = edge_attr + e_attn
        e_new_norm = self.norm_e(e_new)
        e_out = e_new + self.ffn_e(e_new_norm)

        return x_flat, e_out
