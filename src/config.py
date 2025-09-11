from dataclasses import dataclass, field, asdict, fields
from typing import Literal, Optional, List, Type, TypeVar, Dict, Any
from hrms_utils.rdkit import FingerprintParams
import yaml

T = TypeVar("T")

@dataclass
class FormulaBounds:
    """Explicit bounds override for formula and DBE.
    All arrays must match DataConfig.formula_length.
    """
    min_formula: Optional[List[float]] = None
    max_formula: Optional[List[float]] = None
    min_dbe: Optional[float] = None
    max_dbe: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "FormulaBounds":
        assert isinstance(data, dict), "FormulaBounds.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for FormulaBounds: {extra}"
        return cls(**data)

@dataclass
class DataConfig:
    formula_length: int = 6
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = "undirected_tree"
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    batch_size: int = 256
    num_edge_features: int = 7
    mol_annotation: Literal["fingerprint", "amphetamine"] = "amphetamine"
    fingerprint_params: Optional[FingerprintParams] = None
    # Optional: if provided, overrides auto-deduced bounds in bounded modes
    bounds_override: Optional[FormulaBounds] = None

    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            # Why: allow YAML/JSON to specify fingerprint params as a nested mapping
            self.fingerprint_params = FingerprintParams(**self.fingerprint_params)
        if self.mol_annotation == "fingerprint":
            if self.fingerprint_params is None:
                self.fingerprint_params = FingerprintParams()
            elif not isinstance(self.fingerprint_params, FingerprintParams):
                raise ValueError(
                    "fingerprint_params must be a FingerprintParams instance or a dict when mol_annotation='fingerprint'"
                )
        # Normalize bounds_override if provided as mapping
        if isinstance(self.bounds_override, dict):
            self.bounds_override = FormulaBounds.from_dict(self.bounds_override)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to plain dict suitable for YAML/JSON serialization.
        Why: asdict handles nested dataclasses; keep a thin wrapper for clarity.
        """
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "DataConfig":
        """
        Construct DataConfig from a mapping loaded from YAML/JSON.
        - Fail fast on unknown fields.
        - Rely on __post_init__ to normalize fingerprint_params when provided as dict.
        """
        assert isinstance(data, dict), "DataConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for DataConfig: {extra}"
        # Convert nested bounds_override mapping to dataclass if present
        if isinstance(data.get("bounds_override"), dict):
            data = dict(data)
            data["bounds_override"] = FormulaBounds.from_dict(data["bounds_override"])
        return cls(**data)


@dataclass
class ModelConfig:
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer", "GraphSAGE"] = "GCN"
    node_featurizer_type: Literal[
        "onehot",
        "learned",
        "fourier",
        "rbf",
        "fourier-sines",
        "fourier-cos",
        "abs-sines",
        "pos-cos",
        "none"
    ] = "pos-cos"
    edge_featurizer_type: Literal[
        "onehot",
        "learned",
        "fourier",
        "rbf",
        "fourier-sines",
        "fourier-cos",
        "abs-sines",
        "pos-cos",
        "none"
    ] = "none"
    hidden_dim: int = 16
    depth: int = 2
    mlp_depth: int = 2
    pooling: Literal["TopK", "SAG", "Transformer"] = "TopK"
    formula_length: int = 6
    node_feature_dim: int = -1
    edge_feature_dim: int = -1
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = (
        "undirected_tree"
    )
    dropout: float = 0.1

    def __post_init__(self):
        self.node_feature_dim = self.formula_length + 5
        if self.edge_feature_dim == -1:
            if self.graph_type == "undirected_tree":
                self.edge_feature_dim = self.formula_length
            elif self.graph_type == "anti_directed_tree":
                self.edge_feature_dim = self.formula_length + 1
            elif self.graph_type == "all_to_all":
                self.edge_feature_dim = 0
                if self.edge_featurizer_type != "none":
                    raise ValueError("edge_featurizer_type must be 'none' when graph_type is 'all_to_all', since 'all_to_all' lacks information on edges- no edge_attr")
            else:
                raise ValueError(f"Unknown graph_type: {self.graph_type}")
        if self.node_feature_dim <= 0:
            raise ValueError(
                "Feature dimension mismatch before GNN layers: node_feature_dim must be positive integers."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "ModelConfig":
        assert isinstance(data, dict), "ModelConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for ModelConfig: {extra}"
        return cls(**data)


@dataclass
class PhaseConfig:
    """Configuration for a single training phase."""
    epochs: int = 50
    lr: float = 1e-4
    # Why: Allow phase-specific penalty factor. If None, will use the global one from TrainingConfig.
    false_negative_penalty_factor: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "PhaseConfig":
        assert isinstance(data, dict), "PhaseConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for PhaseConfig: {extra}"
        return cls(**data)


@dataclass
class TrainingConfig:
    # Why: These are now global defaults if not overridden by a specific phase.
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    false_negative_penalty_factor: float = 1.0
    positive_threshold: float = 0.5
    early_stop_patience: int = 5

    # --- Phase Control Flags ---
    run_phase1_fingerprint: bool = False
    run_phase2_classify_all: bool = False
    run_phase3_classify_bounded: bool = True
    run_phase4_classify_fragment_match: bool = False

    # --- Phase-Specific Configurations ---
    phase1_config: PhaseConfig = field(default_factory=PhaseConfig)
    phase2_config: PhaseConfig = field(default_factory=PhaseConfig)
    phase3_config: PhaseConfig = field(default_factory=PhaseConfig)
    phase4_config: PhaseConfig = field(default_factory=PhaseConfig)


    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "TrainingConfig":
        assert isinstance(data, dict), "TrainingConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for TrainingConfig: {extra}"

        # Why: Explicitly convert nested dicts to dataclass instances.
        data = dict(data) # Create a mutable copy
        for f in fields(cls):
            if f.name.endswith("_config") and isinstance(data.get(f.name), dict):
                # f.type will be the dataclass (e.g., PhaseConfig)
                data[f.name] = f.type.from_dict(data[f.name])

        return cls(**data)



@dataclass
class TuningConfig:
    # Optuna / study
    trials: int = 20
    direction: Literal["maximize", "minimize"] = "maximize"
    study_name: str = "gnn_tuning"
    storage: Optional[str] = None
    n_jobs: int = 1
    seed: Optional[int] = 42
    epochs_per_trial: int = 30

    # Search spaces
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    hidden_dim_choices: List[int] = field(default_factory=lambda: [64, 128, 256])
    depth_min: int = 2
    depth_max: int = 5
    dropout_min: float = 0.0
    dropout_max: float = 0.3
    optimizer_choices: List[str] = field(default_factory=lambda: ["adam", "sgd"])
    conv_type_choices: List[str] = field(default_factory=lambda: ["GCN", "GAT", "GIN"])
    pooling_choices: List[str] = field(default_factory=lambda: ["TopK", "SAG"])
    batch_size_choices: List[int] = field(default_factory=lambda: [256])
    false_neg_penalty_min: float = 0.5
    false_neg_penalty_max: float = 5.0

    # Updated: separate node / edge featurizer choices
    node_featurizer_type_choices: List[str] = field(default_factory=lambda: ["pos-cos"])
    edge_featurizer_type_choices: List[str] = field(default_factory=lambda: ["none"])
    # Legacy field retained for backward compatibility (ignored if new ones provided)
    featurizer_type_choices: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> "TuningConfig":
        assert isinstance(data, dict), "TuningConfig.from_dict expects a dict"
        allowed = {f.name for f in fields(cls)}
        extra = set(data) - allowed
        assert not extra, f"Unknown fields for TuningConfig: {extra}"
        return cls(**data)


# --- YAML (de)serialization helpers using per-class constructors ---
def save_dataclass_yaml(obj: Any, path: str) -> None:
    """
    Serialize a dataclass instance to YAML.
    Why: human-editable config files; asdict produces nested mappings automatically.
    """
    assert hasattr(obj, "to_dict"), "Object must implement to_dict()"
    data = obj.to_dict()
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)


def load_dataclass_yaml(cls: Type[T], path: str) -> T:
    """
    Load YAML into a dataclass by calling the class's from_dict.
    - Fail fast on missing file, empty file, or unknown fields.
    - Rely on each dataclass.from_dict to validate/normalize nested parts.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError as e:
        raise AssertionError(f"Config file not found: {path}") from e

    if data is None:
        raise AssertionError(f"Config file {path} is empty")

    assert isinstance(data, dict), f"Top-level config in {path} must be a mapping"

    if not hasattr(cls, "from_dict"):
        raise AssertionError(f"{cls.__name__} must implement from_dict to use load_dataclass_yaml")

    return cls.from_dict(data)
