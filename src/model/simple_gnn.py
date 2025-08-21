import torch
import torch.nn as nn
import torch_geometric.nn as gnn
from torch_geometric.data import Batch
from .featurizers import get_graph_featurizer, NORM_VEC_FORMULA_ELEMENTS, MAX_DBE_VAL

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
        x, edge_index, _, batch, _, _ = self.pool(x, edge_index, batch)
        return gnn.global_add_pool(x, batch)

class TopKPool(nn.Module):
    def __init__(self, in_channels, ratio=0.5):
        super().__init__()
        self.pool = gnn.TopKPooling(in_channels, ratio)

    def forward(self, x, edge_index, batch, edge_attr=None):
        x, edge_index, _, batch, _, _ = self.pool(x, edge_index, batch)
        return gnn.global_add_pool(x, batch)

class SimpleGNNClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        node_feature_dim = config.node_feature_dim
        edge_feature_dim = config.edge_feature_dim
        formula_length = config.formula_length

        # Featurizers
        if config.use_node_featurizer:
            self.node_featurizer = get_graph_featurizer(
                featurizer_type=config.featurizer_type,
                formula_length=formula_length,
                norm_vec_formula_elements=NORM_VEC_FORMULA_ELEMENTS[:formula_length],
                max_dbe_val=MAX_DBE_VAL
            )
            node_feature_dim = self.node_featurizer.get_output_dim("node")
        else:
            self.node_featurizer = None

        if config.use_edge_featurizer and edge_feature_dim > 0:
            if config.graph_type == "undirected_tree":
                edge_formula_length = edge_feature_dim
                edge_kind = "edge_undirected"
            else:
                edge_formula_length = edge_feature_dim - 1
                edge_kind = "edge_antidirected"
            self.edge_featurizer = get_graph_featurizer(
                featurizer_type=config.featurizer_type,
                formula_length=edge_formula_length,
                norm_vec_formula_elements=NORM_VEC_FORMULA_ELEMENTS[:edge_formula_length],
                max_dbe_val=MAX_DBE_VAL
            )
            edge_feature_dim = self.edge_featurizer.get_output_dim(edge_kind)
            self.edge_kind = edge_kind
        else:
            self.edge_featurizer = None
            self.edge_kind = None

        # Convolution layers
        convs = []
        for i in range(config.depth):
            in_dim = node_feature_dim if i == 0 else config.hidden_dim
            if config.conv_type == "GCN":
                convs.append(gnn.GCNConv(in_dim, config.hidden_dim))
            elif config.conv_type == "GAT":
                convs.append(gnn.GATConv(in_dim, config.hidden_dim, edge_dim=edge_feature_dim if edge_feature_dim > 0 else None))
            elif config.conv_type == "GIN":
                nn_seq = nn.Sequential(
                    nn.Linear(in_dim, config.hidden_dim),
                    nn.ReLU(),
                    nn.Linear(config.hidden_dim, config.hidden_dim)
                )
                convs.append(gnn.GINConv(nn_seq))
            elif config.conv_type == "Transformer":
                convs.append(gnn.TransformerConv(in_dim, config.hidden_dim, heads=4, dropout=config.dropout, edge_dim=edge_feature_dim if edge_feature_dim > 0 else None))
            elif config.conv_type == "GraphSAGE" or config.conv_type == "SAGE":
                convs.append(gnn.SAGEConv(in_dim, config.hidden_dim))
            else:
                raise ValueError(f"Unknown conv_type: {config.conv_type}")
        self.convs = nn.ModuleList(convs)

        # Normalization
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
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 2)  # 2 outputs: positive/negative class
        )

    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        edge_attr = getattr(batch, "edge_attr", None)

        # Featurize
        if self.node_featurizer is not None:
            x = self.node_featurizer(x, feature_kind="node")
        if self.edge_featurizer is not None and edge_attr is not None:
            edge_attr = self.edge_featurizer(edge_attr, feature_kind=self.edge_kind)

        # GNN layers
        for conv, norm in zip(self.convs, self.norms):
            if isinstance(conv, gnn.GATConv) or isinstance(conv, gnn.TransformerConv):
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)
            x = norm(x)
            x = self.dropout(x)

        # Pooling
        x = self.pool(x, edge_index, batch_idx, edge_attr=edge_attr)

        # Classification head
        logits = self.classifier(x)
        return logits

def build_gnn_from_config(config):
    return SimpleGNNClassifier(config)