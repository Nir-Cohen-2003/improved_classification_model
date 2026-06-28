from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
from torch import Tensor
from torch_geometric.data import Batch, Data

from ..configs import FinetuneModelConfig, PretrainEncoderConfig
from .featurizers import MAX_DBE_VAL, NORM_VEC_FORMULA_ELEMENTS, get_graph_featurizer
from .GTConv import GTConv
from .RGTConv import RGTConv
from .TGTConv import TGTConv


class TransformerPool(nn.Module):
    def __init__(self, in_channels, num_heads, dim_feedforward, dropout_rate):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x, edge_index, batch, edge_attr=None):
        attn_mask = batch.unsqueeze(0) != batch.unsqueeze(1)
        x = x.unsqueeze(0)
        x = self.encoder(x, mask=attn_mask)
        x = x.squeeze(0)
        is_first = torch.cat(
            [torch.tensor([True], device=x.device), batch[1:] != batch[:-1]]
        )
        return x[is_first]


class SAGPool(nn.Module):
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.pool = gnn.SAGPooling(in_channels, ratio)

    def forward(self, x, edge_index, batch, edge_attr=None):
        # pass edge_attr into the pool in the correct argument position
        x, edge_index, edge_attr, batch, _, _ = self.pool(
            x, edge_index, edge_attr, batch
        )
        return gnn.global_mean_pool(x, batch)


class TopKPool(nn.Module):
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.pool = gnn.TopKPooling(in_channels, ratio)

    def forward(self, x, edge_index, batch, edge_attr=None):
        # pass edge_attr into the pool in the correct argument position
        x, edge_index, edge_attr, batch, _, _ = self.pool(
            x, edge_index, edge_attr, batch
        )
        return gnn.global_mean_pool(x, batch)


class GTPool(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_heads,
        dropout_rate,
        gate,
        qkv_bias,
        ffn_expansion,
        aggregators,
        concat: bool = False,
    ):
        super().__init__()
        self.gt_conv = GTConv(
            in_channels=in_channels,
            out_channels=out_channels,
            edge_dim=None,  # Pooling usually doesn't have edge features unless specified
            heads=num_heads,
            gate=gate,
            qkv_bias=qkv_bias,
            dropout=dropout_rate,
            ffn_expansion=ffn_expansion,
            aggregators=aggregators,
            concat=concat,
        )

    def forward(self, x, edge_index, batch, edge_attr=None):
        x = self.gt_conv(x, edge_index, edge_attr=edge_attr)
        if isinstance(x, tuple):
            x = x[0]
        return gnn.global_mean_pool(x, batch)


class TGTPool(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_heads,
        dropout_rate,
        gate,
        bias,
        qkv_bias,
        ffn_expansion,
        concat: bool = False,
        tgt_pair_hidden_dim: int = 64,
    ):
        super().__init__()
        self.tgt_conv = TGTConv(
            in_channels=in_channels,
            out_channels=out_channels,
            edge_dim=None,  # Pooling usually doesn't have edge features unless specified
            heads=num_heads,
            gate=gate,
            bias=bias,
            qkv_bias=qkv_bias,
            dropout=dropout_rate,
            ffn_expansion=ffn_expansion,
            concat=concat,
            tgt_pair_hidden_dim=tgt_pair_hidden_dim,
        )

    def forward(self, x, edge_index, batch, edge_attr=None):
        x = self.tgt_conv(x, edge_index, edge_attr=edge_attr, batch=batch)
        if isinstance(x, tuple):
            x = x[0]
        return gnn.global_mean_pool(x, batch)


class SpectralEncoder(nn.Module):
    convs: nn.ModuleList
    norms: nn.ModuleList
    pool: nn.Module
    
    def __init__(
        self,
        config: Union[FinetuneModelConfig, PretrainEncoderConfig],
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        node_feature_dim: Optional[int] = None,
        edge_feature_dim: Optional[int] = None,
    ):
        super().__init__()
        # Extract architecture config from either FinetuneModelConfig or PretrainEncoderConfig
        if isinstance(config, FinetuneModelConfig):
            # FinetuneModelConfig: encoder_architecture contains EncoderArchitectureConfig
            arch = config.encoder_architecture
        elif isinstance(config, PretrainEncoderConfig):
            # PretrainEncoderConfig: architecture contains EncoderArchitectureConfig
            arch = config.architecture
        else:
            raise ValueError(
                f"Config must have either 'encoder_architecture' (FinetuneModelConfig) "
                f"or 'architecture' (PretrainEncoderConfig). Got config type: {type(config).__name__}"
            )

        formula_length = arch.formula_length

        if not isinstance(norm_vec_formula_elements, torch.Tensor):
            norm_vec_formula_elements = torch.tensor(
                norm_vec_formula_elements, dtype=torch.float32
            )
        norm_vec_formula_elements = norm_vec_formula_elements[:formula_length].float()

        if not isinstance(max_dbe_val, torch.Tensor):
            max_dbe_val = torch.tensor([float(max_dbe_val)], dtype=torch.float32)
        else:
            max_dbe_val = max_dbe_val.clone().float().reshape(-1)[:1]

        # Node featurizer over (formula + DBE)
        self.node_featurizer = get_graph_featurizer(
            featurizer_type=arch.node_featurizer_type,
            formula_length=formula_length,
            norm_vec_formula_elements=norm_vec_formula_elements,
            max_dbe_val=max_dbe_val,
            include_dbe=True,
        )

        # Use provided node_feature_dim from metadata, or compute it
        # node_feature_dim = formula_length + 5 (formula + dbe + intensity + energy + ion_mode(2))
        if node_feature_dim is None:
            # Compute from formula_length as fallback
            node_feature_dim = formula_length + 5
        
        processed_core = formula_length + 1
        inferred_passthrough = max(0, node_feature_dim - processed_core)
        # Graph builder convention: intensity(1)+energy(1)+ion_mode(2)=4
        passthrough_node = max(inferred_passthrough, 4)
        node_feature_dim = self.node_featurizer.get_output_dim() + passthrough_node
        self.expected_input_dim = node_feature_dim

        # Edge featurizer (formula only) unless all_to_all
        # Use provided edge_feature_dim from metadata, or compute it
        if edge_feature_dim is None:
            # Compute from formula_length and graph_type as fallback
            if arch.graph_type == "undirected_tree":
                edge_feature_dim = 2 + formula_length
            elif arch.graph_type == "anti_directed_tree":
                edge_feature_dim = 3 + formula_length
            elif arch.graph_type == "all_to_all":
                edge_feature_dim = 2
            else:
                raise ValueError(f"Unknown graph_type: {arch.graph_type}")
        
        if arch.graph_type == "undirected_tree":
            self.edge_has_direction = False
            # edge_formula_len is just the formula part
            edge_formula_len = formula_length
        elif arch.graph_type == "anti_directed_tree":
            self.edge_has_direction = True
            edge_formula_len = formula_length
        else:
            self.edge_has_direction = False
            edge_formula_len = 0  # all_to_all: no edge attrs

        if arch.graph_type == "all_to_all":
            self.edge_featurizer = None
            edge_feature_dim = 0
        else:
            self.edge_featurizer = (
                get_graph_featurizer(
                    featurizer_type=arch.edge_featurizer_type,
                    formula_length=edge_formula_len,
                    norm_vec_formula_elements=norm_vec_formula_elements[
                        :edge_formula_len
                    ],
                    max_dbe_val=max_dbe_val,
                    include_dbe=False,
                )
                if edge_formula_len > 0 and arch.edge_featurizer_type != "none"
                else get_graph_featurizer(
                    featurizer_type="none",
                    formula_length=edge_formula_len,
                    norm_vec_formula_elements=norm_vec_formula_elements[
                        :edge_formula_len
                    ],
                    max_dbe_val=max_dbe_val,
                    include_dbe=False,
                )
            )
            core_dim = self.edge_featurizer.get_output_dim()
            dir_dim = 2 if self.edge_has_direction else 0
            edge_feature_dim = core_dim + dir_dim

        self.edge_feature_dim = edge_feature_dim

        # Convolutions with dynamic dimension tracking
        convs: List[nn.Module] = []
        layer_out_dims: List[int] = []  # Track output dimension of each layer
        current_in_dim = node_feature_dim

        for i in range(arch.depth):
            if arch.conv_type == "GCN":
                convs.append(gnn.GCNConv(current_in_dim, arch.hidden_dim))
                out_dim = arch.hidden_dim
            elif arch.conv_type == "GAT":
                convs.append(
                    gnn.GATConv(
                        current_in_dim,
                        arch.hidden_dim,
                        heads=arch.gnn_heads,
                        concat=arch.gnn_concat_heads,
                        dropout=arch.dropout,
                        edge_dim=edge_feature_dim if edge_feature_dim > 0 else None,
                    )
                )
                out_dim = (
                    arch.hidden_dim * arch.gnn_heads
                    if arch.gnn_concat_heads
                    else arch.hidden_dim
                )
            elif arch.conv_type == "GIN":
                nn_seq = nn.Sequential(
                    nn.Linear(current_in_dim, arch.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(arch.hidden_dim, arch.hidden_dim),
                )
                convs.append(gnn.GINConv(nn_seq))
                out_dim = arch.hidden_dim
            elif arch.conv_type == "Transformer":
                heads = arch.gnn_heads
                concat = arch.gnn_concat_heads
                convs.append(
                    gnn.TransformerConv(
                        current_in_dim,
                        arch.hidden_dim,  # Each head has this many features
                        heads=heads,
                        dropout=arch.dropout,
                        edge_dim=edge_feature_dim if edge_feature_dim > 0 else None,
                        concat=concat,
                    )
                )
                # Output dimension depends on concat setting
                out_dim = arch.hidden_dim * heads if concat else arch.hidden_dim
            elif arch.conv_type in ("GraphSAGE", "SAGE"):
                convs.append(gnn.SAGEConv(current_in_dim, arch.hidden_dim))
                out_dim = arch.hidden_dim
            elif arch.conv_type == "GTConv":
                convs.append(
                    GTConv(
                        in_channels=current_in_dim,
                        out_channels=arch.hidden_dim,
                        edge_dim=edge_feature_dim if edge_feature_dim > 0 else None,
                        heads=arch.gnn_heads,
                        gate=arch.transformer_gate,
                        qkv_bias=arch.transformer_qkv_bias,
                        dropout=arch.dropout,
                        ffn_expansion=arch.gnn_ffn_expansion,
                        aggregators=arch.gt_aggregators,
                        concat=arch.gnn_concat_heads,
                    )
                )
                out_dim = (
                    arch.hidden_dim * arch.gnn_heads
                    if arch.gnn_concat_heads
                    else arch.hidden_dim
                )
            elif arch.conv_type == "TGTConv":
                convs.append(
                    TGTConv(
                        in_channels=current_in_dim,
                        out_channels=arch.hidden_dim,
                        edge_dim=edge_feature_dim if edge_feature_dim > 0 else None,
                        heads=arch.gnn_heads,
                        gate=arch.transformer_gate,
                        bias=arch.transformer_qkv_bias,
                        qkv_bias=arch.transformer_qkv_bias,
                        dropout=arch.dropout,
                        ffn_expansion=arch.gnn_ffn_expansion,
                        concat=arch.gnn_concat_heads,
                        tgt_pair_hidden_dim=arch.tgt_pair_hidden_dim,
                    )
                )
                out_dim = (
                    arch.hidden_dim * arch.gnn_heads
                    if arch.gnn_concat_heads
                    else arch.hidden_dim
                )
            elif arch.conv_type == "RGTConv":
                convs.append(
                    RGTConv(
                        in_channels=current_in_dim,
                        out_channels=arch.hidden_dim,
                        edge_dim=edge_feature_dim if edge_feature_dim > 0 else None,
                        heads=arch.gnn_heads,
                        gate=arch.transformer_gate,
                        qkv_bias=arch.transformer_qkv_bias,
                        dropout=arch.dropout,
                        ffn_expansion=arch.gnn_ffn_expansion,
                        aggregators=arch.gt_aggregators,
                        concat=arch.gnn_concat_heads,
                        num_iterations=arch.rgt_iterations,
                    )
                )
                out_dim = (
                    arch.hidden_dim * arch.gnn_heads
                    if arch.gnn_concat_heads
                    else arch.hidden_dim
                )
            else:
                raise ValueError(f"Unknown conv_type: {arch.conv_type}")

            layer_out_dims.append(out_dim)
            current_in_dim = out_dim  # Next layer's input is this layer's output

        self.convs = nn.ModuleList(convs)
        # Create LayerNorms with correct dimensions for each layer
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for dim in layer_out_dims])

        # Pooling uses the final layer's output dimension
        final_dim = layer_out_dims[-1] if layer_out_dims else arch.hidden_dim
        if arch.pooling == "TopK":
            self.pool = TopKPool(final_dim)
        elif arch.pooling == "SAG":
            self.pool = SAGPool(final_dim)
        elif arch.pooling == "Transformer":
            # Transformer layer requires d_model (final_dim) to be divisible by nhead
            if final_dim % arch.pooling_transformer_heads != 0:
                raise ValueError(
                    f"TransformerPool error: final_dim ({final_dim}) must be divisible by "
                    f"pooling_transformer_heads ({arch.pooling_transformer_heads}). "
                    f"Current final_dim is determined by hidden_dim={arch.hidden_dim} "
                    f"and gnn_concat_heads={arch.gnn_concat_heads}. "
                    f"Please adjust hidden_dim or pooling_transformer_heads in your config."
                )
            self.pool = TransformerPool(
                in_channels=final_dim,
                num_heads=arch.pooling_transformer_heads,
                dim_feedforward=arch.pooling_transformer_dim_feedforward,
                dropout_rate=arch.dropout,
            )
        elif arch.pooling == "GTPool":
            if final_dim % arch.pooling_transformer_heads != 0:
                raise ValueError(
                    f"GTPool error: final_dim ({final_dim}) must be divisible by "
                    f"pooling_transformer_heads ({arch.pooling_transformer_heads}). "
                    f"Please adjust hidden_dim or pooling_transformer_heads in your config."
                )
            self.pool = GTPool(
                in_channels=final_dim,
                out_channels=final_dim,
                num_heads=arch.pooling_transformer_heads,
                dropout_rate=arch.dropout,
                gate=arch.transformer_gate,
                qkv_bias=arch.transformer_qkv_bias,
                ffn_expansion=arch.pooling_gt_ffn_expansion,
                aggregators=arch.gt_pooling_aggregators,
                concat=arch.pooling_gt_concat_heads,
            )
            if arch.pooling_gt_concat_heads:
                final_dim = final_dim * arch.pooling_transformer_heads
        elif arch.pooling == "TGTPool":
            if final_dim % arch.pooling_transformer_heads != 0:
                raise ValueError(
                    f"TGTPool error: final_dim ({final_dim}) must be divisible by "
                    f"pooling_transformer_heads ({arch.pooling_transformer_heads}). "
                    f"Please adjust hidden_dim or pooling_transformer_heads in your config."
                )
            self.pool = TGTPool(
                in_channels=final_dim,
                out_channels=final_dim,
                num_heads=arch.pooling_transformer_heads,
                dropout_rate=arch.dropout,
                gate=arch.transformer_gate,
                bias=arch.transformer_qkv_bias,
                qkv_bias=arch.transformer_qkv_bias,
                ffn_expansion=arch.pooling_gt_ffn_expansion,
                concat=arch.pooling_gt_concat_heads,
                tgt_pair_hidden_dim=arch.tgt_pair_hidden_dim,
            )
            if arch.pooling_gt_concat_heads:
                final_dim = final_dim * arch.pooling_transformer_heads
        else:
            raise ValueError(f"Unknown pooling: {arch.pooling}")

        self.dropout = nn.Dropout(arch.dropout)

        # Save output dimension for heads
        self.output_dim = final_dim

    def _one_hot_direction(self, dir_vals: torch.Tensor) -> torch.Tensor:
        # dir_vals shape (E,1) with +1/-1
        indices = ((dir_vals.squeeze(-1) + 1) / 2).long().clamp(0, 1)
        return F.one_hot(indices, num_classes=2).float()

    def forward(self, batch: Data) -> torch.Tensor:
        x_raw: Tensor = batch.x  # type: ignore
        edge_index: Tensor = batch.edge_index  # type: ignore
        batch_idx: Tensor = batch.batch  # type: ignore
        edge_attr_raw: Tensor | None = batch.edge_attr

        # Node split
        formula = x_raw[:, : self.node_featurizer.formula_length]
        dbe = x_raw[
            :,
            self.node_featurizer.formula_length : self.node_featurizer.formula_length
            + 1,
        ]
        core_feats = torch.cat([formula, dbe], dim=1)
        core_emb = self.node_featurizer(core_feats)
        passthrough = x_raw[:, self.node_featurizer.formula_length + 1 :]
        x = torch.cat([core_emb, passthrough], dim=1)

        if x.shape[1] != self.expected_input_dim:
            raise RuntimeError(
                f"Node dim mismatch: got {x.shape[1]}, expected {self.expected_input_dim}"
            )

        # Edge features
        if (
            self.edge_featurizer is not None
            and edge_attr_raw is not None
            and edge_attr_raw.numel() > 0
        ):
            if self.edge_has_direction:
                direction = edge_attr_raw[:, :1]
                formula_e = edge_attr_raw[
                    :, 1 : 1 + self.edge_featurizer.formula_length
                ]
                dir_one_hot = self._one_hot_direction(direction).to(formula_e.device)
                edge_core = self.edge_featurizer(formula_e)
                edge_attr = torch.cat([dir_one_hot, edge_core], dim=1)
            else:
                formula_e = edge_attr_raw[:, : self.edge_featurizer.formula_length]
                edge_attr = self.edge_featurizer(formula_e)
        else:
            edge_attr = None

        # GNN stack
        for conv, norm in zip(self.convs, self.norms):
            if edge_attr is not None and isinstance(
                conv, (gnn.GATConv, gnn.TransformerConv)
            ):
                x = conv(x, edge_index, edge_attr=edge_attr)
            elif isinstance(conv, GTConv):
                res = conv(x, edge_index, edge_attr=edge_attr)
                if isinstance(res, tuple):
                    x, edge_attr = res
                else:
                    x = res
            elif isinstance(conv, TGTConv):
                res = conv(x, edge_index, edge_attr=edge_attr, batch=batch_idx)
                if isinstance(res, tuple):
                    x, edge_attr = res
                else:
                    x = res
            elif isinstance(conv, RGTConv):
                res = conv(x, edge_index, edge_attr=edge_attr)
                if isinstance(res, tuple):
                    x, edge_attr = res
                else:
                    x = res
            else:
                x = conv(x, edge_index)

            x = norm(x)
            x = self.dropout(x)

        # Pool
        x = self.pool(x, edge_index, batch_idx)
        return x
