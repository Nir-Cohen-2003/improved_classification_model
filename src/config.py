from dataclasses import dataclass
from typing import Literal, Optional
from hrms_utils.rdkit import FingerprintParams
@dataclass
class DataConfig:
    formula_length: int = 6
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = "undirected_tree"
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    batch_size: int = 32
    num_edge_features: int = 7  # Added for graph builder
    mol_annotation: Literal["fingerprint", "amphetamine"] = "amphetamine"
    # Optional fingerprint params; can be provided as a FingerprintParams instance or as a dict
    fingerprint_params: Optional[FingerprintParams] = None

    def __post_init__(self):
        # Allow passing a dict for fingerprint_params
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = FingerprintParams(**self.fingerprint_params)

        # Ensure fingerprint_params is defined when mol_annotation is "fingerprint"
        if self.mol_annotation == "fingerprint":
            if self.fingerprint_params is None:
                self.fingerprint_params = FingerprintParams()
            elif not isinstance(self.fingerprint_params, FingerprintParams):
                raise ValueError(
                    "fingerprint_params must be a FingerprintParams instance or a dict when mol_annotation='fingerprint'"
                )

@dataclass
class ModelConfig:
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer"] = "GCN"
    featurizer_type: Literal["onehot", "learned", "fourier", "rbf", "fourier-sines", "fourier-cos", "abs-sines", "pos-cos"] = "pos-cos"
    hidden_dim: int = 16
    depth: int = 2
    mlp_depth: int = 2
    pooling: Literal["TopK", "SAG", "Transformer"] = "TopK"
    formula_length: int = 6
    node_feature_dim: int = -1
    edge_feature_dim: int = -1
    use_node_featurizer: bool = False
    use_edge_featurizer: bool = False
    graph_type: Literal["undirected_tree", "anti_directed_tree","all_to_all"] = "undirected_tree"
    dropout: float = 0.1
    def __post_init__(self):
        # Set node and edge feature dimensions based on formula_length and graph_type
        self.node_feature_dim = self.formula_length + 5

        if self.edge_feature_dim == -1:
            if self.graph_type == "undirected_tree":
                self.edge_feature_dim = self.formula_length   # Default for undirected_tree
            elif self.graph_type == "anti_directed_tree":
                self.edge_feature_dim = self.formula_length + 1 # Example for anti_directed_tree
            else:
                raise ValueError(f"Unknown graph_type: {self.graph_type}")

        # Check for feature dimension mismatch
        if self.node_feature_dim <= 0 or self.edge_feature_dim <= 0:
            raise ValueError("Feature dimension mismatch before GNN layers: node_feature_dim and edge_feature_dim must be positive integers.")

@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
        # Hyperparameter to amplify penalty for false negatives (positive class = amphetamine).
    # The true imbalance is based on the data imbalance times this values, so 1 is a reasonable starting place.
    false_negative_penalty_factor: float = 1.0
    positive_threshold: float = 0.8
    early_stop_patience: int = 5
