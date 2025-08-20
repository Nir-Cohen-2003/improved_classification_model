from dataclasses import dataclass
from typing import Literal, Optional

@dataclass
class DataConfig:
    formula_length: int = 11
    graph_type: Literal["undirected_tree", "anti_directed_tree"] = "undirected_tree"
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    batch_size: int = 32 # here or in training?

@dataclass
class ModelConfig:
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer"] = "GCN"
    featurizer_type: str = "onehot"
    hidden_dim: int = 128
    depth: int = 3
    pooling: Literal["TopK", "SAG", "Transformer"] = "TopK"
    node_feature_dim: int = 13
    edge_feature_dim: int = 12
    use_node_featurizer: bool = True
    use_edge_featurizer: bool = False
    graph_type: Literal["undirected_tree", "anti_directed_tree"] = "undirected_tree"
    dropout: float = 0.1

@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None