import json
from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, List, Literal, Mapping, Optional, Type, TypeVar

from hrms_utils.rdkit import FingerprintParams


def _build_fingerprint_params(params: Mapping[str, Any]) -> FingerprintParams:
    raw_params = dict(params)
    try:
        inst = FingerprintParams(**raw_params)
    except TypeError as exc:
        if "n_bits" in raw_params and "nBits" not in raw_params:
            mapped_params = dict(raw_params)
            mapped_params["nBits"] = mapped_params.pop("n_bits")
            try:
                inst = FingerprintParams(**mapped_params)
            except TypeError as exc2:
                raise TypeError(
                    "Failed to construct FingerprintParams from config after mapping n_bits to nBits. "
                    f"raw_keys={list(raw_params.keys())}, mapped_keys={list(mapped_params.keys())}, "
                    f"error_raw={exc}, error_mapped={exc2}"
                ) from exc2
        else:
            raise TypeError(
                "Failed to construct FingerprintParams from config. "
                f"raw_keys={list(raw_params.keys())}, error={exc}"
            ) from exc

    if not hasattr(inst, "n_bits") and hasattr(inst, "nBits"):
        try:
            setattr(inst, "n_bits", getattr(inst, "nBits"))
        except Exception as exc:
            raise TypeError(
                "FingerprintParams missing n_bits attribute and aliasing from nBits failed. "
                f"type={type(inst)}, nBits={getattr(inst, 'nBits', None)}, error={exc}"
            ) from exc

    if not hasattr(inst, "fingerprint_type") and hasattr(inst, "fp_type"):
        try:
            setattr(inst, "fingerprint_type", getattr(inst, "fp_type"))
        except Exception as exc:
            raise TypeError(
                "FingerprintParams missing fingerprint_type attribute and aliasing from fp_type failed. "
                f"type={type(inst)}, fp_type={getattr(inst, 'fp_type', None)}, error={exc}"
            ) from exc

    return inst


@dataclass
class DataConfig:
    formula_length: int = 7
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = (
        "undirected_tree"
    )
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    num_edge_features: int = 7
    mol_annotation: Literal["fingerprint", "class"] = (
        "class"  # Changed from "amphetamine" to generic "class"
    )
    class_name: str = "amphetamine"  # Specific class to fine-tune on
    fingerprint_params: Optional[FingerprintParams] = None
    fingerprint_bits: Optional[int] = None
    sort_by_mass: bool = False
    ion_mode: Literal["P", "N"] = "P"
    splitting_method: Literal["random", "mces"] = "random"
    splitting_seed: int = 42

    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)
        if self.mol_annotation == "fingerprint":
            if self.fingerprint_params is None:
                if self.fingerprint_bits is not None:
                    self.fingerprint_params = _build_fingerprint_params(
                        {"n_bits": self.fingerprint_bits}
                    )
                else:
                    self.fingerprint_params = _build_fingerprint_params({})
            elif not isinstance(self.fingerprint_params, FingerprintParams):
                raise ValueError(
                    "fingerprint_params must be a FingerprintParams instance or a dict when mol_annotation='fingerprint'"
                )
            if self.fingerprint_bits is not None:
                params_bits = getattr(self.fingerprint_params, "n_bits", None)
                if params_bits is None:
                    raise ValueError(
                        "fingerprint_bits was provided but fingerprint_params does not expose n_bits; "
                        f"fingerprint_bits={self.fingerprint_bits}, fingerprint_params={self.fingerprint_params}"
                    )
                if int(params_bits) != int(self.fingerprint_bits):
                    raise ValueError(
                        "fingerprint_bits does not match fingerprint_params.n_bits; "
                        f"fingerprint_bits={self.fingerprint_bits}, fingerprint_params.n_bits={params_bits}"
                    )
        elif self.fingerprint_bits is not None:
            raise ValueError(
                "fingerprint_bits was provided but mol_annotation is not 'fingerprint'; "
                f"mol_annotation={self.mol_annotation}, fingerprint_bits={self.fingerprint_bits}"
            )


@dataclass
class ModelConfig:
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer", "GraphSAGE", "GTConv"] = "GCN"
    node_featurizer_type: Literal[
        "onehot",
        "learned",
        "fourier",
        "rbf",
        "fourier-sines",
        "fourier-cos",
        "abs-sines",
        "pos-cos",
        "none",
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
        "none",
    ] = "none"
    hidden_dim: int = 16
    depth: int = 2
    pooling: Literal["TopK", "SAG", "Transformer"] = "TopK"
    formula_length: int = 7
    node_feature_dim: int = -1
    edge_feature_dim: int = -1
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = (
        "undirected_tree"
    )
    dropout: float = 0.1

    # Transformer-specific configuration
    transformer_heads: int = 4
    transformer_concat_heads: bool = (
        False  # If True, output = hidden_dim * heads; if False, output = hidden_dim
    )
    transformer_dropout: Optional[float] = None

    # GTConv-specific configuration
    gt_heads: int = 4
    gt_gate: bool = True
    gt_qkv_bias: bool = False
    gt_dropout: Optional[float] = None
    gt_aggregators: List[str] = field(default_factory=lambda: ["sum"])

    # Transformer pooling configuration
    pooling_transformer_heads: int = 4
    pooling_transformer_dim_feedforward: int = 32
    pooling_transformer_dropout: Optional[float] = None

    # MLP Head Configuration
    head_num_layers: int = 2  # Number of layers in the unfolding MLP head
    head_use_layer_norm: bool = True
    projection_dim: int = 128  # Dimension of projection head output for SSL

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
                    raise ValueError(
                        "edge_featurizer_type must be 'none' when graph_type is 'all_to_all', since 'all_to_all' lacks information on edges- no edge_attr"
                    )
            else:
                raise ValueError(f"Unknown graph_type: {self.graph_type}")
        if self.node_feature_dim <= 0:
            raise ValueError(
                "Feature dimension mismatch before GNN layers: node_feature_dim must be positive integers."
            )


@dataclass
class TrainingConfig:
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    false_negative_penalty_factor: float = 1.0
    positive_threshold: float = 0.5
    early_stop_patience: int = 5
    batch_size: int = 256

    # Stage 2 / Fine-tuning specific (classification metrics)
    fbeta_beta: float = (
        3.0  # Beta value for F-beta score (F1=1.0, F2=2.0, F3=3.0, etc.)
    )

    # Stage 1 / Pre-training specific
    stage: Literal["pretrain", "finetune"] = "finetune"
    ssl_method: Literal["barlow_twins", "contrastive"] = "barlow_twins"
    ssl_weight: float = 1.0
    ssl_start_epoch: int = 0
    fingerprint_weight: float = 1.0
    aug_prob: float = 0.5
    aug_noise_std: float = 0.05
    freeze_encoder: bool = False
    temperature: float = 0.1  # For contrastive loss
    use_ssl: bool = (
        True  # Set to False to completely disable SSL (saves memory/compute)
    )
    positive_mode: Literal["augmentation", "same_molecule", "both"] = (
        "both"  # For NT-Xent: which pairs are positive
    )

    # Focal Loss (hard example mining)
    use_focal_loss: bool = False
    start_focal_loss: int = 25  # Epoch to start focal loss (0-indexed)
    focal_gamma: float = 2.0  # Target gamma value for focal loss

    # Checkpoint / Loading
    checkpoint_path: Optional[str] = None
    load_mode: Literal[
        "from_scratch",
        "resume",
        "encoder_only",
        "strict",
        "finetuned_encoder",
        "finetuned_full",
    ] = "from_scratch"

    def __post_init__(self):
        # SSL is only supported during pretraining, not finetuning
        if self.stage == "finetune" and (self.use_ssl):
            raise ValueError(
                f"SSL is enabled (use_ssl={self.use_ssl}, ssl_weight={self.ssl_weight}) "
                f"but stage='{self.stage}'. "
                f"SSL (Self-Supervised Learning) is only supported during pretraining "
                f"and is not used during finetuning. "
                f"Please disable SSL by setting use_ssl=False and ssl_weight=0 in your config."
            )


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
    
    # Transformer-specific tuning
    transformer_heads_choices: List[int] = field(default_factory=lambda: [4, 8, 16])
    pooling_transformer_heads_choices: List[int] = field(default_factory=lambda: [4, 8])
    pooling_transformer_dim_feedforward_choices: List[int] = field(default_factory=lambda: [32, 64])

    # Legacy field retained for backward compatibility (ignored if new ones provided)
    featurizer_type_choices: List[str] = field(default_factory=list)


T = TypeVar("T")


def load_json_to_dataclass(path: Path | None, cls: Type[T]) -> T:
    """
    Load a JSON object and apply keys to a dataclass instance.
    Only sets keys that already exist on the dataclass.

    Handles both flat JSON and nested JSON where the config is under a key
    matching the dataclass name (e.g. DataConfig -> data_config).

    Crucially, this creates the dataclass instance using keyword arguments
    extracted from the JSON, so that __post_init__ runs with the correct
    configuration values (instead of default values).
    """
    if path is None:
        return cls()

    try:
        data = json.loads(Path(path).read_text())
    except Exception as e:
        print(f"[error] Failed to read config file {path}: {e}")
        return cls()

    # Check for nested config structure
    # Map class to expected key in the JSON file
    key_map = {
        DataConfig: "data_config",
        ModelConfig: "model_config",
        TrainingConfig: "training_config",
        TuningConfig: "tuning_config",
    }

    if cls in key_map and key_map[cls] in data:
        # If we find the specific section, use that sub-dictionary
        print(
            f"[config] Loading {cls.__name__} from section '{key_map[cls]}' in {path}"
        )
        data = data[key_map[cls]]

    if not is_dataclass(cls):
        raise RuntimeError(f"{cls} is not a dataclass")

    # Filter data to only include valid dataclass fields
    valid_keys = {f.name for f in dataclass_fields(cls)}
    filtered_data = {}

    for k, v in data.items():
        if k in valid_keys:
            filtered_data[k] = v
        else:
            # Only warn if we are looking at the relevant section or a flat file
            # If we are loading DataConfig but the file contains "model_config" (and we are at top level),
            # we shouldn't warn about "model_config" being unknown field of DataConfig.
            # But here 'data' is either the sub-dict or the whole dict.
            # If it's the whole dict and contains sibling configs, this warning is annoying.
            # We can silence it for known sibling keys.
            known_siblings = {
                "data_config",
                "model_config",
                "training_config",
                "tuning_config",
            }
            if k not in known_siblings:
                print(
                    f"[warning] Unknown field in {path} for {cls.__name__}: '{k}' (ignoring)"
                )

    # Create instance with filtered data so __post_init__ runs with correct values
    inst = cls(**filtered_data)

    return inst
