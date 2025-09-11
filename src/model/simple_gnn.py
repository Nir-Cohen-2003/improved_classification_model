import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
from torch_geometric.data import Data
from .featurizers import get_graph_featurizer
from ..config import ModelConfig

class TransformerPool(nn.Module):
    def __init__(self, in_channels, num_heads=4, dim_feedforward=128, dropout_rate=0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout_rate,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x, edge_index, batch, edge_attr=None):
        attn_mask = batch.unsqueeze(0) != batch.unsqueeze(1)
        x = x.unsqueeze(0)
        x = self.encoder(x, mask=attn_mask)
        x = x.squeeze(0)
        is_first = torch.cat([torch.tensor([True], device=x.device), batch[1:] != batch[:-1]])
        return x[is_first]

class SAGPool(nn.Module):
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.pool = gnn.SAGPooling(in_channels, ratio)

    def forward(self, x, edge_index, batch, edge_attr=None):
        # pass edge_attr into the pool in the correct argument position
        x, edge_index, edge_attr, batch, _, _ = self.pool(x, edge_index, edge_attr, batch)
        return gnn.global_mean_pool(x, batch)

class TopKPool(nn.Module):
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.pool = gnn.TopKPooling(in_channels, ratio)

    def forward(self, x, edge_index, batch, edge_attr=None):
        # pass edge_attr into the pool in the correct argument position
        x, edge_index, edge_attr, batch, _, _ = self.pool(x, edge_index, edge_attr, batch)
        return gnn.global_mean_pool(x, batch)

class SimpleGNNClassifier(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        prediction_head: str = "classification",
        fingerprint_output_dim: int | None = None,
    ):
        super().__init__()
        self.config = config
        formula_length = config.formula_length

        if not isinstance(norm_vec_formula_elements, torch.Tensor):
            norm_vec_formula_elements = torch.tensor(norm_vec_formula_elements, dtype=torch.float32)
        norm_vec_formula_elements = norm_vec_formula_elements[:formula_length].float()

        if not isinstance(max_dbe_val, torch.Tensor):
            max_dbe_val = torch.tensor([float(max_dbe_val)], dtype=torch.float32)
        else:
            max_dbe_val = max_dbe_val.clone().float().reshape(-1)[:1]

        # Node featurizer over (formula + DBE)
        self.node_featurizer = get_graph_featurizer(
            featurizer_type=config.node_featurizer_type,
            formula_length=formula_length,
            norm_vec_formula_elements=norm_vec_formula_elements,
            max_dbe_val=max_dbe_val,
            include_dbe=True
        )

        # Determine passthrough node dims (intensity, energy, ion_mode one-hot, etc.)
        # Raw node layout expected: formula_length + 1(DBE) + passthrough
        raw_node_dim = config.node_feature_dim
        processed_core = formula_length + 1
        inferred_passthrough = max(0, raw_node_dim - processed_core)
        # Graph builder convention: intensity(1)+energy(1)+ion_mode(2)=4
        passthrough_node = max(inferred_passthrough, 4)
        node_feature_dim = self.node_featurizer.get_output_dim() + passthrough_node
        self.expected_input_dim = node_feature_dim

        # Edge featurizer (formula only) unless all_to_all
        if config.graph_type == "undirected_tree":
            self.edge_has_direction = False
            edge_formula_len = config.edge_feature_dim  # equals formula_length per config
        elif config.graph_type == "anti_directed_tree":
            self.edge_has_direction = True
            # edge_feature_dim = direction(1) + formula_length
            edge_formula_len = config.edge_feature_dim - 1
        else:
            self.edge_has_direction = False
            edge_formula_len = 0  # all_to_all: no edge attrs

        if config.graph_type == "all_to_all":
            self.edge_featurizer = None
            edge_feature_dim = 0
        else:
            self.edge_featurizer = get_graph_featurizer(
                featurizer_type=config.edge_featurizer_type,
                formula_length=edge_formula_len,
                norm_vec_formula_elements=norm_vec_formula_elements[:edge_formula_len],
                max_dbe_val=max_dbe_val,
                include_dbe=False
            ) if edge_formula_len > 0 and config.edge_featurizer_type != "none" else get_graph_featurizer(
                featurizer_type="none",
                formula_length=edge_formula_len,
                norm_vec_formula_elements=norm_vec_formula_elements[:edge_formula_len],
                max_dbe_val=max_dbe_val,
                include_dbe=False
            )
            core_dim = self.edge_featurizer.get_output_dim()
            dir_dim = 2 if self.edge_has_direction else 0
            edge_feature_dim = core_dim + dir_dim

        self.edge_feature_dim = edge_feature_dim

        # Convolutions
        convs = []
        for i in range(config.depth):
            in_dim = node_feature_dim if i == 0 else config.hidden_dim
            if config.conv_type == "GCN":
                convs.append(gnn.GCNConv(in_dim, config.hidden_dim))
            elif config.conv_type == "GAT":
                convs.append(gnn.GATConv(in_dim, config.hidden_dim,
                                         edge_dim=edge_feature_dim if edge_feature_dim > 0 else None))
            elif config.conv_type == "GIN":
                nn_seq = nn.Sequential(
                    nn.Linear(in_dim, config.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(config.hidden_dim, config.hidden_dim)
                )
                convs.append(gnn.GINConv(nn_seq))
            elif config.conv_type == "Transformer":
                convs.append(gnn.TransformerConv(in_dim, config.hidden_dim,
                                                 heads=4, dropout=config.dropout,
                                                 edge_dim=edge_feature_dim if edge_feature_dim > 0 else None))
            elif config.conv_type in ("GraphSAGE", "SAGE"):
                convs.append(gnn.SAGEConv(in_dim, config.hidden_dim))
            else:
                raise ValueError(f"Unknown conv_type: {config.conv_type}")
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList([nn.LayerNorm(config.hidden_dim) for _ in range(config.depth)])

        # Pooling
        if config.pooling == "TopK":
            self.pool = TopKPool(config.hidden_dim)
        elif config.pooling == "SAG":
            self.pool = SAGPool(config.hidden_dim)
        elif config.pooling == "Transformer":
            self.pool = TransformerPool(config.hidden_dim)
        else:
            raise ValueError(f"Unknown pooling: {config.pooling}")

        self.dropout = nn.Dropout(config.dropout)
        self.prediction_head = prediction_head
        if self.prediction_head not in ("classification", "fingerprint"):
            raise ValueError(f"Unsupported prediction_head: {self.prediction_head}")
        if self.prediction_head == "fingerprint":
            assert isinstance(fingerprint_output_dim, int) and fingerprint_output_dim > 0, (
                "fingerprint_output_dim must be a positive int when prediction_head='fingerprint'"
            )
            out_dim = fingerprint_output_dim
        else:
            out_dim = 2

        self.classifier = gnn.models.MLP(  # type: ignore
            in_channels=config.hidden_dim,
            hidden_channels=config.hidden_dim,
            out_channels=out_dim,
            num_layers=config.mlp_depth,
        )

    def reset_output_head(self, out_dim: int):
        """Reinitialize final classifier layer to a new output dimension (used when switching phases)."""
        self.classifier = gnn.models.MLP(  # type: ignore
            in_channels=self.config.hidden_dim,
            hidden_channels=self.config.hidden_dim,
            out_channels=out_dim,
            num_layers=self.config.mlp_depth,
        )

    def _one_hot_direction(self, dir_vals: torch.Tensor) -> torch.Tensor:
        # dir_vals shape (E,1) with +1/-1
        indices = ((dir_vals.squeeze(-1) + 1) / 2).long().clamp(0,1)
        return F.one_hot(indices, num_classes=2).float()

    def forward(self, batch: Data):
        x_raw: Tensor = batch.x #type: ignore
        edge_index: Tensor = batch.edge_index #type: ignore
        batch_idx: Tensor = batch.batch #type: ignore
        edge_attr_raw: Tensor | None = getattr(batch, "edge_attr", None) 

        # Node split
        formula = x_raw[:, :self.node_featurizer.formula_length]
        dbe = x_raw[:, self.node_featurizer.formula_length:self.node_featurizer.formula_length+1]
        core_feats = torch.cat([formula, dbe], dim=1)
        core_emb = self.node_featurizer(core_feats)
        passthrough = x_raw[:, self.node_featurizer.formula_length+1:]
        x = torch.cat([core_emb, passthrough], dim=1)

        if x.shape[1] != self.expected_input_dim:
            raise RuntimeError(f"Node dim mismatch: got {x.shape[1]}, expected {self.expected_input_dim}")

        # Edge features
        if self.edge_featurizer is not None and edge_attr_raw is not None and edge_attr_raw.numel() > 0:
            if self.edge_has_direction:
                direction = edge_attr_raw[:, :1]
                formula_e = edge_attr_raw[:, 1:1+self.edge_featurizer.formula_length]
                dir_one_hot = self._one_hot_direction(direction).to(formula_e.device)
                edge_core = self.edge_featurizer(formula_e)
                edge_attr = torch.cat([dir_one_hot, edge_core], dim=1)
            else:
                formula_e = edge_attr_raw[:, :self.edge_featurizer.formula_length]
                edge_attr = self.edge_featurizer(formula_e)
        else:
            edge_attr = None

        # GNN stack
        for conv, norm in zip(self.convs, self.norms):
            if edge_attr is not None and isinstance(conv, (gnn.GATConv, gnn.TransformerConv)):
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)
            
            x = norm(x)
            x = self.dropout(x)

        # Pool
        x = self.pool(x, edge_index, batch_idx)

        logits = self.classifier(x)
        return logits

