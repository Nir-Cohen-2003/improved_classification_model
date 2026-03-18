"""Stage-specific configuration definitions for the multi-stage GNN training pipeline.

This module defines dataclasses for each training stage:
- Stage 1 (pretrain_encoder): Encoder pretraining with SSL
- Stage 2 (pretrain_head): Head pretraining on molecular embeddings
- Stage 3 (finetune): Full model finetuning

Key Design Principles:
1. Each stage has its own config dataclasses
2. Cross-stage validation ensures compatibility (e.g., encoder dimensions match)
3. Finetune config references checkpoint directory and loads encoder config from there
4. Head pretrain generates embeddings on-the-fly with hashing-based caching
"""

from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, List, Literal, Mapping, Optional, Type, TypeVar, Dict
import hashlib
import json

from hrms_utils.rdkit import FingerprintParams


# =============================================================================
# Helper Functions
# =============================================================================

def _build_fingerprint_params(params: Mapping[str, Any]) -> FingerprintParams:
    """Construct FingerprintParams from a dictionary with key mapping."""
    raw_params = dict(params)
    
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
            if target_key not in mapped_params:
                mapped_params[target_key] = v
        else:
            mapped_params[k] = v

    try:
        if hasattr(FingerprintParams, "from_dict"):
            inst = FingerprintParams.from_dict(mapped_params)
        else:
            valid_keys = {f.name for f in dataclass_fields(FingerprintParams)}
            filtered_params = {k: v for k, v in mapped_params.items() if k in valid_keys}
            inst = FingerprintParams(**filtered_params)
    except Exception as exc:
        raise TypeError(
            f"Failed to construct FingerprintParams from config. "
            f"raw_keys={list(raw_params.keys())}, mapped_keys={list(mapped_params.keys())}, "
            f"error={exc}"
        ) from exc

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


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute a stable hash from a config dictionary for caching.
    
    Used for LMDB directory naming and embeddings file naming.
    """
    # Sort keys for stability
    canonical = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.md5(canonical.encode()).hexdigest()[:12]


# =============================================================================
# Base Configuration Classes
# =============================================================================

@dataclass
class GNNArchitectureConfig:
    """Shared GNN architecture parameters that MUST match across stages.
    
    These parameters define the encoder architecture and must be identical
    when loading a Stage 1 encoder checkpoint into Stage 3 (finetune).
    """
    conv_type: Literal["GCN", "GAT", "GIN", "Transformer", "GraphSAGE", "GTConv", "TGTConv"] = "GCN"
    node_featurizer_type: Literal[
        "onehot", "learned", "fourier", "rbf", "fourier-sines",
        "fourier-cos", "abs-sines", "pos-cos", "none"
    ] = "pos-cos"
    edge_featurizer_type: Literal[
        "onehot", "learned", "fourier", "rbf", "fourier-sines",
        "fourier-cos", "abs-sines", "pos-cos", "none"
    ] = "none"
    hidden_dim: int = 64
    depth: int = 2
    pooling: Literal["TopK", "SAG", "Transformer", "GTPool", "TGTPool"] = "TopK"
    formula_length: int = 7
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = "undirected_tree"
    dropout: float = 0.1
    
    # GNN/Transformer shared configuration
    gnn_heads: int = 4
    gnn_dropout: Optional[float] = None
    gnn_ffn_expansion: int = 4
    gnn_concat_heads: bool = False
    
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
    pooling_gt_ffn_expansion: int = 4
    pooling_gt_concat_heads: bool = False


@dataclass  
class MLPHeadConfig:
    """MLP head architecture configuration."""
    num_layers: int = 2
    use_layer_norm: bool = True
    hidden_dim: Optional[int] = None  # If None, uses encoder output dim
    dropout: float = 0.1


# =============================================================================
# Stage 1: Encoder Pretrain Configs
# =============================================================================

@dataclass
class PretrainEncoderConfig:
    """Model configuration for Stage 1: Encoder Pretraining.
    
    Defines the GNN encoder architecture and projection head for SSL.
    """
    architecture: GNNArchitectureConfig = field(default_factory=GNNArchitectureConfig)
    
    # SSL projection head for Barlow Twins or contrastive learning
    projection_dim: int = 128
    projection_head: MLPHeadConfig = field(default_factory=lambda: MLPHeadConfig(num_layers=2))
    
    # Target output (what the encoder learns to predict)
    fingerprint_dim: int = 2048  # For fingerprint-based pretraining
    fingerprint_head: MLPHeadConfig = field(default_factory=lambda: MLPHeadConfig(num_layers=2))
    
    def get_encoder_signature(self) -> Dict[str, Any]:
        """Get a signature dict that uniquely identifies the encoder architecture."""
        arch = self.architecture
        return {
            "conv_type": arch.conv_type,
            "hidden_dim": arch.hidden_dim,
            "depth": arch.depth,
            "pooling": arch.pooling,
            "gnn_heads": arch.gnn_heads,
            "gnn_concat_heads": arch.gnn_concat_heads,
            "pooling_transformer_heads": arch.pooling_transformer_heads,
            "pooling_gt_concat_heads": arch.pooling_gt_concat_heads,
            "formula_length": arch.formula_length,
            "graph_type": arch.graph_type,
            "node_featurizer_type": arch.node_featurizer_type,
            "edge_featurizer_type": arch.edge_featurizer_type,
        }


@dataclass
class EncoderPretrainDataConfig:
    """Data configuration for Stage 1: Encoder Pretraining.
    
    Shared with Stage 3 (Finetune) - must be identical.
    """
    formula_length: int = 7
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = "undirected_tree"
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    num_edge_features: int = 7
    
    # Annotations to generate and store in LMDB
    annotations_to_generate: List[str] = field(
        default_factory=lambda: ["all_classes", "fingerprint"]
    )
    
    # Fingerprint parameters
    fingerprint_params: Optional[FingerprintParams] = None
    fingerprint_bits: Optional[int] = None
    
    # Data processing params
    embedding_batch_size: int = 256
    embedding_device: str = "cuda"
    sort_by_mass: bool = False
    ion_mode: Literal["P", "N"] = "P"
    splitting_method: Literal["random", "mces"] = "random"
    splitting_seed: int = 42
    
    # Source data - REQUIRED, no default (checked in __post_init__)
    spectral_library_path: Optional[str] = None

    def __post_init__(self):
        if self.spectral_library_path is None:
            raise ValueError(
                f"spectral_library_path is required for EncoderPretrainDataConfig but was not provided. "
                f"Please specify the path to your spectral library in the data config file."
            )
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)

        if self.fingerprint_bits is not None:
            if self.fingerprint_params is None:
                self.fingerprint_params = _build_fingerprint_params({"n_bits": self.fingerprint_bits})

    def get_cache_key(self) -> str:
        """Generate cache key for LMDB directory naming."""
        config_dict = {
            "formula_length": self.formula_length,
            "graph_type": self.graph_type,
            "annotations_to_generate": sorted(self.annotations_to_generate),
            "fingerprint_bits": self.fingerprint_bits,
            "ion_mode": self.ion_mode,
            "splitting_method": self.splitting_method,
            "splitting_seed": self.splitting_seed,
            "spectral_library_path": self.spectral_library_path,
        }
        return compute_config_hash(config_dict)


@dataclass
class PretrainEncoderTrainingConfig:
    """Training configuration for Stage 1: Encoder Pretraining."""
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    batch_size: int = 256
    early_stop_patience: int = 10
    min_delta: float = 0.0
    
    # SSL configuration
    ssl_method: Literal["barlow_twins", "contrastive"] = "contrastive"
    ssl_weight: float = 1.0
    ssl_start_epoch: int = 0
    temperature: float = 0.1
    positive_mode: Literal["augmentation", "same_molecule", "both"] = "both"
    use_ssl: bool = True
    
    # Fingerprint prediction
    fingerprint_weight: float = 1.0
    fingerprint_loss_type: Literal["bce", "tanimoto", "cosine"] = "cosine"
    
    # Augmentation
    aug_prob: float = 0.5
    aug_noise_std: float = 0.05
    
    # Training target annotation
    train_annotation: str = "fingerprint"  # What the encoder learns to predict
    
    # Checkpoint handling
    checkpoint_path: Optional[str] = None  # For resuming
    load_mode: Literal["from_scratch", "resume"] = "from_scratch"
    
    # Output
    output_dir: str = "logs/pretrain_encoder"


# =============================================================================
# Stage 2: Head Pretrain Configs
# =============================================================================

@dataclass
class PretrainHeadConfig:
    """Model configuration for Stage 2: Head Pretraining.
    
    The head is an MLP that takes molecular embeddings as input.
    Input dimension is determined by the embedding type specified.
    """
    # Input specification - determines input layer size
    embedding_type: Literal[
        "fingerprint",
        "chemberta-v1", "chemberta-v2", "chemberta-v3",
        "molformer", "cddd", "chemformer"
    ] = "fingerprint"
    
    # Embedding dimensions (must match the actual embedding size)
    fingerprint_dim: int = 2048
    chemberta_dim: int = 768
    molformer_dim: int = 768
    cddd_dim: int = 512
    chemformer_dim: int = 512
    
    # MLP Head architecture
    head: MLPHeadConfig = field(default_factory=lambda: MLPHeadConfig(num_layers=2))
    
    # Output
    num_classes: int = 2  # Binary classification by default
    
    def get_input_dim(self) -> int:
        """Get the input dimension based on embedding type."""
        dim_map = {
            "fingerprint": self.fingerprint_dim,
            "chemberta-v1": self.chemberta_dim,
            "chemberta-v2": self.chemberta_dim,
            "chemberta-v3": self.chemberta_dim,
            "molformer": self.molformer_dim,
            "cddd": self.cddd_dim,
            "chemformer": self.chemformer_dim,
        }
        if self.embedding_type not in dim_map:
            raise ValueError(f"Unknown embedding_type: {self.embedding_type}")
        return dim_map[self.embedding_type]


@dataclass
class HeadPretrainDataConfig:
    """Data configuration for Stage 2: Head Pretraining.
    
    This config handles:
    1. Source SMILES file
    2. What embeddings to generate
    3. Embeddings file caching (generated on-the-fly with hashing)
    """
    # Source data - molecules with labels (REQUIRED, no default)
    source_file: str  # Path to parquet/csv with SMILES and labels
    smiles_column: str = "smiles"
    label_column: str = "label"
    
    # Train/val split
    splitting_method: Literal["random", "stratified"] = "random"
    splitting_seed: int = 42
    train_ratio: float = 0.8
    
    # Embeddings to generate
    embeddings_to_generate: List[str] = field(
        default_factory=lambda: ["fingerprint"]
    )
    fingerprint_params: Optional[FingerprintParams] = None
    
    # Cache directory for generated embeddings
    cache_dir: str = "data/head_pretrain_cache"
    
    # Batch processing
    embedding_batch_size: int = 256
    embedding_device: str = "cuda"
    
    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)
    
    def get_embeddings_file_path(self, embedding_type: str) -> Path:
        """Get the path to cached embeddings file for a specific embedding type."""
        config_dict = {
            "source_file": self.source_file,
            "splitting_seed": self.splitting_seed,
            "embedding_type": embedding_type,
            "fingerprint_params": str(self.fingerprint_params) if self.fingerprint_params else None,
        }
        cache_key = compute_config_hash(config_dict)
        cache_dir = Path(self.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / f"{embedding_type}_{cache_key}.parquet"


@dataclass
class PretrainHeadTrainingConfig:
    """Training configuration for Stage 2: Head Pretraining."""
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    batch_size: int = 256
    early_stop_patience: int = 10
    min_delta: float = 0.0
    
    # Classification-specific
    false_negative_penalty_factor: float = 1.0
    positive_threshold: float = 0.5
    fbeta_beta: float = 1.0  # F1 by default
    
    # Loss
    use_focal_loss: bool = False
    start_focal_loss: int = 25
    focal_gamma: float = 2.0
    
    # Checkpoint handling
    checkpoint_path: Optional[str] = None  # For resuming
    load_mode: Literal["from_scratch", "resume"] = "from_scratch"
    
    # Output
    output_dir: str = "logs/pretrain_head"


# =============================================================================
# Stage 3: Finetune Configs
# =============================================================================

@dataclass
class FinetuneModelConfig:
    """Model configuration for Stage 3: Finetuning.
    
    Can load encoder from Stage 1 checkpoint and/or head from Stage 2 checkpoint.
    """
    # Encoder architecture - MUST match the checkpoint being loaded
    # If encoder_checkpoint is provided, these are validated against it
    encoder_architecture: Optional[GNNArchitectureConfig] = None
    
    # Head architecture
    head: MLPHeadConfig = field(default_factory=lambda: MLPHeadConfig(num_layers=2))
    
    # Output
    num_classes: int = 2
    
    # Checkpoint sources
    encoder_checkpoint_dir: Optional[str] = None  # Stage 1 checkpoint directory
    head_checkpoint_dir: Optional[str] = None  # Stage 2 checkpoint directory
    
    # Loading behavior
    freeze_encoder: bool = False
    
    def validate_against_encoder_config(self, encoder_config: PretrainEncoderConfig):
        """Validate that this config matches the encoder architecture."""
        if self.encoder_architecture is None:
            raise ValueError(
                "encoder_architecture must be provided when loading from checkpoint. "
                "It must match the architecture of the encoder being loaded."
            )
        
        sig1 = encoder_config.get_encoder_signature()
        sig2 = self.encoder_architecture.__dict__
        
        mismatches = []
        for key in sig1:
            if sig1[key] != sig2.get(key):
                mismatches.append(f"{key}: checkpoint={sig1[key]}, config={sig2.get(key)}")
        
        if mismatches:
            raise ValueError(
                f"Encoder architecture mismatch! The following parameters differ:\n" +
                "\n".join(f"  - {m}" for m in mismatches) +
                "\nEnsure encoder_architecture matches the checkpoint exactly."
            )


@dataclass
class FinetuneDataConfig:
    """Data configuration for Stage 3: Finetuning.
    
    Same structure as EncoderPretrainDataConfig but with additional
    class-specific filtering options.
    """
    formula_length: int = 7
    graph_type: Literal["undirected_tree", "anti_directed_tree", "all_to_all"] = "undirected_tree"
    positional_encoding_type: Optional[str] = None
    positional_encoding_dim: Optional[int] = None
    num_edge_features: int = 7
    
    # Annotations to generate
    annotations_to_generate: List[str] = field(
        default_factory=lambda: ["all_classes", "fingerprint"]
    )
    
    # Fingerprint parameters
    fingerprint_params: Optional[FingerprintParams] = None
    fingerprint_bits: Optional[int] = None
    
    # Class-specific filtering
    target_class: Optional[str] = None  # Fine-tune on specific class only
    per_class_elemental_bounds: Optional[Dict[str, Dict[str, Any]]] = None
    per_class_max_mass: Optional[Dict[str, float]] = None
    
    # Data processing params
    embedding_batch_size: int = 256
    embedding_device: str = "cuda"
    sort_by_mass: bool = False
    ion_mode: Literal["P", "N"] = "P"
    splitting_method: Literal["random", "mces"] = "random"
    splitting_seed: int = 42

    # Source data - REQUIRED, no default (checked in __post_init__)
    spectral_library_path: Optional[str] = None

    def __post_init__(self):
        if self.spectral_library_path is None:
            raise ValueError(
                f"spectral_library_path is required for FinetuneDataConfig but was not provided. "
                f"Please specify the path to your spectral library in the data config file."
            )
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)

        if self.fingerprint_bits is not None:
            if self.fingerprint_params is None:
                self.fingerprint_params = _build_fingerprint_params({"n_bits": self.fingerprint_bits})

    def get_cache_key(self) -> str:
        """Generate cache key for LMDB directory naming."""
        config_dict = {
            "formula_length": self.formula_length,
            "graph_type": self.graph_type,
            "annotations_to_generate": sorted(self.annotations_to_generate),
            "fingerprint_bits": self.fingerprint_bits,
            "ion_mode": self.ion_mode,
            "splitting_method": self.splitting_method,
            "splitting_seed": self.splitting_seed,
            "target_class": self.target_class,
            "spectral_library_path": self.spectral_library_path,
        }
        return compute_config_hash(config_dict)


@dataclass
class FinetuneTrainingConfig:
    """Training configuration for Stage 3: Finetuning."""
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    scheduler: Optional[str] = None
    batch_size: int = 256
    early_stop_patience: int = 20
    min_delta: float = 0.0
    
    # Classification-specific
    false_negative_penalty_factor: float = 1.0
    positive_threshold: float = 0.5
    fbeta_beta: float = 4.0
    
    # Target
    train_annotation: str = "all_classes"
    
    # Loss
    use_focal_loss: bool = False
    start_focal_loss: int = 25
    focal_gamma: float = 2.0
    
    # Checkpoint handling
    checkpoint_path: Optional[str] = None  # For resuming full training
    load_mode: Literal[
        "from_scratch",
        "resume",
        "encoder_only",      # Load encoder from pretrain_encoder
        "head_only",         # Load head from pretrain_head
        "encoder_and_head",  # Load both
    ] = "from_scratch"
    
    # Output
    output_dir: str = "logs/finetune"


# =============================================================================
# Tuning Config (Shared Across Stages)
# =============================================================================

@dataclass
class TuningConfig:
    """Hyperparameter tuning configuration."""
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
    conv_type_choices: List[str] = field(
        default_factory=lambda: ["GCN", "GAT", "GIN", "GTConv"]
    )
    pooling_choices: List[str] = field(default_factory=lambda: ["TopK", "SAG", "GTPool"])
    batch_size_choices: List[int] = field(default_factory=lambda: [256])
    false_neg_penalty_min: float = 0.5
    false_neg_penalty_max: float = 5.0
    
    # TGT specific
    tgt_gate_choices: List[bool] = field(default_factory=lambda: [True, False])
    tgt_bias_choices: List[bool] = field(default_factory=lambda: [True, False])
    tgt_pair_hidden_dim_choices: List[int] = field(default_factory=lambda: [32, 64])
    
    # Featurizer choices
    node_featurizer_type_choices: List[str] = field(default_factory=lambda: ["pos-cos", "learned"])
    edge_featurizer_type_choices: List[str] = field(default_factory=lambda: ["none"])
    
    # GNN/Transformer tuning
    gnn_heads_choices: List[int] = field(default_factory=lambda: [4, 8, 16])
    pooling_transformer_heads_choices: List[int] = field(default_factory=lambda: [4, 8])
    pooling_transformer_dim_feedforward_choices: List[int] = field(default_factory=lambda: [32, 64])
    pooling_gt_ffn_expansion_choices: List[int] = field(default_factory=lambda: [2, 4, 8])
    pooling_gt_concat_heads_choices: List[bool] = field(default_factory=lambda: [True, False])
    gt_pooling_aggregators_choices: List[List[str]] = field(
        default_factory=lambda: [["sum"], ["sum", "mean", "max"]]
    )


# =============================================================================
# Config Loading Utilities
# =============================================================================

T = TypeVar("T")


def load_yaml_to_dataclass(path: Path | str | None, cls: Type[T]) -> T:
    """Load a YAML file into a dataclass instance.
    
    Supports nested configs where the dataclass has field(default_factory=...)
    for sub-configs.
    """
    if path is None:
        return cls()
    
    path = Path(path)
    
    try:
        import yaml
        data = yaml.safe_load(path.read_text())
    except Exception as e:
        raise ValueError(f"Failed to read config file {path}: {e}")
    
    if data is None:
        return cls()
    
    # Check for nested config structure
    key_map = {
        PretrainEncoderConfig: "encoder_config",
        PretrainHeadConfig: "head_config",
        FinetuneModelConfig: "model_config",
        EncoderPretrainDataConfig: "data_config",
        HeadPretrainDataConfig: "data_config",
        FinetuneDataConfig: "data_config",
        PretrainEncoderTrainingConfig: "training_config",
        PretrainHeadTrainingConfig: "training_config",
        FinetuneTrainingConfig: "training_config",
        TuningConfig: "tuning_config",
    }
    
    if cls in key_map and key_map[cls] in data:
        data = data[key_map[cls]]
    
    if not is_dataclass(cls):
        raise RuntimeError(f"{cls} is not a dataclass")
    
    # Handle nested dataclasses
    filtered_data = _process_dataclass_fields(data, cls)
    
    # Create instance
    try:
        inst = cls(**filtered_data)
    except Exception as e:
        raise ValueError(f"Failed to create {cls.__name__} from {path}: {e}")
    
    return inst


def _process_dataclass_fields(data: Dict[str, Any], cls: Type) -> Dict[str, Any]:
    """Process data for dataclass initialization, handling nested dataclasses."""
    valid_keys = {f.name for f in dataclass_fields(cls)}
    filtered_data = {}
    
    for k, v in data.items():
        if k not in valid_keys:
            known_siblings = {
                "encoder_config", "head_config", "model_config",
                "data_config", "training_config", "tuning_config",
                "architecture", "gnn_architecture"
            }
            if k not in known_siblings:
                print(f"[warning] Unknown field in config: '{k}' (ignoring)")
            continue
        
        # Get the field type
        field_info = next(f for f in dataclass_fields(cls) if f.name == k)
        field_type = field_info.type
        
        # Handle nested dataclass
        if is_dataclass(field_type) and isinstance(v, dict):
            filtered_data[k] = field_type(**_process_dataclass_fields(v, field_type))
        else:
            filtered_data[k] = v
    
    return filtered_data


def load_encoder_config_from_checkpoint(checkpoint_dir: str) -> PretrainEncoderConfig:
    """Load encoder config from a Stage 1 checkpoint directory.
    
    Expects to find:
    - checkpoint_dir/config.yaml (encoder config)
    - checkpoint_dir/best_model.ckpt (or latest)
    """
    checkpoint_path = Path(checkpoint_dir)
    config_path = checkpoint_path / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(
            f"Encoder config not found at {config_path}. "
            f"Expected Stage 1 checkpoint directory with config.yaml."
        )
    
    return load_yaml_to_dataclass(config_path, PretrainEncoderConfig)


def load_head_config_from_checkpoint(checkpoint_dir: str) -> PretrainHeadConfig:
    """Load head config from a Stage 2 checkpoint directory."""
    checkpoint_path = Path(checkpoint_dir)
    config_path = checkpoint_path / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(
            f"Head config not found at {config_path}. "
            f"Expected Stage 2 checkpoint directory with config.yaml."
        )
    
    return load_yaml_to_dataclass(config_path, PretrainHeadConfig)
