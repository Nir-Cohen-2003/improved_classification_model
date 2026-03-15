from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, List, Literal, Mapping, Optional, Type, TypeVar

from hrms_utils.rdkit import FingerprintParams


def _build_fingerprint_params(params: Mapping[str, Any]) -> FingerprintParams:
    """
    Construct FingerprintParams from a dictionary, handling key mapping
    from common config names to internal dataclass field names.
    """
    raw_params = dict(params)
    
    # Map common aliases to FingerprintParams fields
    # n_bits / nBits -> fpSize
    # fingerprint_type / type -> fp_type
    mapping = {
        "n_bits": "fpSize",
        "nBits": "fpSize",
        "fingerprint_bits": "fpSize",
        "fingerprint_type": "fp_type",
        "type": "fp_type"
    }
    
    mapped_params = {}
    for k, v in raw_params.items():
        if k in mapping:
            target_key = mapping[k]
            # Don't overwrite if the target key is already present in raw_params
            if target_key not in mapped_params:
                mapped_params[target_key] = v
        else:
            mapped_params[k] = v

    try:
        # Use from_dict if available, otherwise standard constructor
        if hasattr(FingerprintParams, "from_dict"):
            inst = FingerprintParams.from_dict(mapped_params)
        else:
            # Filter keys to only include valid dataclass fields
            valid_keys = {f.name for f in dataclass_fields(FingerprintParams)}
            filtered_params = {k: v for k, v in mapped_params.items() if k in valid_keys}
            inst = FingerprintParams(**filtered_params)
    except Exception as exc:
        raise TypeError(
            "Failed to construct FingerprintParams from config. "
            f"raw_keys={list(raw_params.keys())}, mapped_keys={list(mapped_params.keys())}, "
            f"error={exc}"
        ) from exc

    # Ensure compatibility with code expecting n_bits or fingerprint_type attributes
    if not hasattr(inst, "n_bits") and hasattr(inst, "fpSize"):
        try:
            object.__setattr__(inst, "n_bits", inst.fpSize)
        except Exception:
            pass

    if not hasattr(inst, "fingerprint_type") and hasattr(inst, "fp_type"):
        try:
            object.__setattr__(inst, "fingerprint_type", inst.fp_type)
        except Exception:
            pass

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
    # New annotation configuration
    annotations_to_generate: List[str] = field(
        default_factory=lambda: ["all_classes", "fingerprint"]
    )

    # Parameters for individual annotation types
    class_name: str = "amphetamine"  # Specific class to fine-tune on (legacy/helper)
    per_class_elemental_bounds: Optional[
        dict[str, dict[str, Any]]
    ] = None  # Manually defined elemental bounds to override automatically generated ones
    per_class_max_mass: Optional[
        dict[str, float]
    ] = None  # Maximum precursor mass per class (e.g., {"amphetamine": 300.0, "cathinone": 350.0})
    fingerprint_params: Optional[FingerprintParams] = None
    fingerprint_bits: Optional[int] = None

    # Embedding generation params
    embedding_batch_size: int = 32
    embedding_device: str = "cuda"

    # Data/Split params
    sort_by_mass: bool = False
    ion_mode: Literal["P", "N"] = "P"
    splitting_method: Literal["random", "mces"] = "random"
    splitting_seed: int = 42

    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)

        if self.fingerprint_bits is not None:
            if self.fingerprint_params is None:
                self.fingerprint_params = _build_fingerprint_params({"n_bits": self.fingerprint_bits})
            else:
                params_bits = getattr(self.fingerprint_params, "n_bits", None)
                if params_bits is not None and int(params_bits) != int(self.fingerprint_bits):
                    raise ValueError("fingerprint_bits does not match fingerprint_params.n_bits")



@dataclass
class ModelConfig:
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer", "GraphSAGE", "GTConv", "TGTConv"] = "GCN"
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
    pooling: Literal["TopK", "SAG", "Transformer", "GTPool", "TGTPool"] = "TopK"
    formula_length: int = 7
    node_feature_dim: int = -1
    edge_feature_dim: int = -1
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = (
        "undirected_tree"
    )
    dropout: float = 0.1

    # GNN/Transformer shared configuration
    gnn_heads: int = 4
    gnn_dropout: Optional[float] = None
    gnn_ffn_expansion: int = 4  # Expansion factor for FFN hidden dim
    gnn_concat_heads: bool = False # For TransformerConv: output = hidden_dim * heads if True

    # GTConv-specific configuration
    gt_gate: bool = True
    gt_qkv_bias: bool = False
    gt_aggregators: List[str] = field(default_factory=lambda: ["sum"])
    gt_pooling_aggregators: List[str] = field(default_factory=lambda: ["sum"])

    # TGTConv-specific configuration
    tgt_gate: bool = True
    tgt_bias: bool = True
    tgt_qkv_bias: bool = False
    tgt_pair_hidden_dim: int = 64

    # Transformer pooling configuration
    pooling_transformer_heads: int = 4
    pooling_transformer_dim_feedforward: int = 32
    pooling_transformer_dropout: Optional[float] = None
    pooling_gt_ffn_expansion: int = 4  # Expansion factor for GTPool FFN
    pooling_gt_concat_heads: bool = False  # For GTPool: output = hidden_dim * heads if True

    # MLP Head Configuration
    head_num_layers: int = 2  # Number of layers in the unfolding MLP head
    head_use_layer_norm: bool = True
    head_output_dim: int = 2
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
    min_delta: float = 0.0
    batch_size: int = 256

    # Training target annotation
    train_annotation: str = "all_classes"
    target_classes: Optional[List[str]] = None
    mol_annotation: Optional[str] = None  # Deprecated alias for train_annotation

    # Stage 2 / Fine-tuning specific (classification metrics)
    fbeta_beta: float = (
        3.0  # Beta value for F-beta score (F1=1.0, F2=2.0, F3=3.0, etc.)
    )

    # Stage configuration - now includes head_pretrain
    stage: Literal["pretrain", "head_pretrain", "finetune"] = "finetune"
    ssl_method: Literal["barlow_twins", "contrastive"] = "barlow_twins"
    ssl_weight: float = 0.0
    ssl_start_epoch: int = 0
    fingerprint_weight: float = 1.0
    fingerprint_loss_type: Literal["bce", "tanimoto", "cosine"] = "bce"
    aug_prob: float = 0.5
    aug_noise_std: float = 0.05
    freeze_encoder: bool = False
    temperature: float = 0.1  # For contrastive loss
    use_ssl: bool = (
        False  # Set to False to completely disable SSL (saves memory/compute)
    )
    positive_mode: Literal["augmentation", "same_molecule", "both"] = (
        "both"  # For NT-Xent: which pairs are positive
    )

    # Focal Loss (hard example mining)
    use_focal_loss: bool = False
    start_focal_loss: int = 25  # Epoch to start focal loss (0-indexed)
    focal_gamma: float = 2.0  # Target gamma value for focal loss

    # Stage 2 (Head Pretrain) Configuration
    head_pretrain_epochs: int = 50
    head_pretrain_lr: float = 1e-3
    head_pretrain_batch_size: int = 256
    head_pretrain_optimizer: str = "adam"

    # Feature source configuration
    head_pretrain_feature_source: Literal[
        "embedding_file",      # Load precomputed embeddings from parquet file
        "annotation_file"      # Load from spectral library annotations
    ] = "embedding_file"

    # Feature type - determines which embedding column to use
    head_pretrain_feature_type: Literal[
        "fingerprint",
        "chemberta-v1",
        "chemberta-v2",
        "chemberta-v3",
        "molformer",
        "cddd",
        "chemformer"
    ] = "fingerprint"

    # Path to embedding parquet file (when source is "embedding_file")
    # Must contain: molecule_id, smiles, embedding (as list column or individual columns)
    head_pretrain_embedding_file: Optional[str] = None

    # Checkpoint paths for Stage 3 (finetune)
    # Both are optional - can use either or both
    encoder_checkpoint: Optional[str] = None   # Path to Stage 1 encoder
    head_checkpoint: Optional[str] = None      # Path to Stage 2 head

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
        # Handle legacy mol_annotation mapping
        if self.mol_annotation is not None:
            self.train_annotation = self.mol_annotation
        else:
            self.mol_annotation = self.train_annotation

        # SSL is only supported during pretraining, not finetuning
        if self.stage == "finetune" and (self.use_ssl):
            raise ValueError(
                f"SSL is enabled (use_ssl={self.use_ssl}, ssl_weight={self.ssl_weight}) "
                f"but stage='{self.stage}'. "
                f"SSL (Self-Supervised Learning) is only supported during pretraining "
                f"and is not used during finetuning. "
                f"Please disable SSL by setting use_ssl=False and ssl_weight=0 in your config."
            )

        # Stage 2 (Head Pretrain) validation
        if self.stage == "head_pretrain":
            # Must specify feature source
            if self.head_pretrain_feature_source == "embedding_file":
                if not self.head_pretrain_embedding_file:
                    raise ValueError(
                        f"head_pretrain with embedding_file requires head_pretrain_embedding_file path. "
                        f"Current config: head_pretrain_embedding_file={self.head_pretrain_embedding_file}"
                    )
                # Validate embedding file exists
                from pathlib import Path
                if not Path(self.head_pretrain_embedding_file).exists():
                    raise ValueError(
                        f"Embedding file not found: {self.head_pretrain_embedding_file}. "
                        f"Please provide a valid path to the embedding parquet file."
                    )
            elif self.head_pretrain_feature_source == "annotation_file":
                # train_annotation must be a class type (not fingerprint/embedding)
                embedding_types = ["fingerprint", "chemberta-v1", "chemberta-v2", 
                                  "chemberta-v3", "molformer", "cddd", "chemformer"]
                if self.train_annotation in embedding_types:
                    raise ValueError(
                        f"head_pretrain with annotation_file requires class target, "
                        f"but train_annotation='{self.train_annotation}' is an embedding type. "
                        f"Please use a class annotation like 'class_amphetamine' or 'all_classes'."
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

    # TGT specific choices
    tgt_gate_choices: List[bool] = field(default_factory=lambda: [True, False])
    tgt_bias_choices: List[bool] = field(default_factory=lambda: [True, False])
    tgt_pair_hidden_dim_choices: List[int] = field(default_factory=lambda: [32, 64])

    # Updated: separate node / edge featurizer choices
    node_featurizer_type_choices: List[str] = field(default_factory=lambda: ["pos-cos"])
    edge_featurizer_type_choices: List[str] = field(default_factory=lambda: ["none"])
    
    # GNN/Transformer shared tuning
    gnn_heads_choices: List[int] = field(default_factory=lambda: [4, 8, 16])
    pooling_transformer_heads_choices: List[int] = field(default_factory=lambda: [4, 8])
    pooling_transformer_dim_feedforward_choices: List[int] = field(default_factory=lambda: [32, 64])
    pooling_gt_ffn_expansion_choices: List[int] = field(default_factory=lambda: [2, 4, 8])
    pooling_gt_concat_heads_choices: List[bool] = field(default_factory=lambda: [True, False])
    gt_pooling_aggregators_choices: List[List[str]] = field(
        default_factory=lambda: [["sum"], ["sum", "mean", "max"]]
    )

    # Legacy field retained for backward compatibility (ignored if new ones provided)
    featurizer_type_choices: List[str] = field(default_factory=list)


T = TypeVar("T")


def load_yaml_to_dataclass(path: Path | None, cls: Type[T]) -> T:
    """
    Load a YAML object and apply keys to a dataclass instance.
    Only sets keys that already exist on the dataclass.

    Handles both flat YAML and nested YAML where the config is under a key
    matching the dataclass name (e.g. DataConfig -> data_config).

    Crucially, this creates the dataclass instance using keyword arguments
    extracted from the YAML, so that __post_init__ runs with the correct
    configuration values (instead of default values).
    """
    if path is None:
        return cls()

    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text())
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
