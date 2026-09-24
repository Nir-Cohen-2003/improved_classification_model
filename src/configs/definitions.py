"""
Stage-specific configuration dataclasses for the HRMS GNN pipeline.

This module replaces the monolithic config.py with separate, stage-specific
configuration classes that provide better type safety and clearer separation
of concerns across the pretraining and finetuning pipeline.
"""

import hashlib
import inspect
import json
import logging
import math
from dataclasses import dataclass, field, is_dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Type, TypeVar, Union, cast, get_args, get_origin

import yaml
from parallel_rdkit.fingerprint import FingerprintParams
from src.data.mol_annotation import EMBEDDING_DIMS

logger = logging.getLogger(__name__)

# Valid annotation targets for Stage 1 encoder pretraining.
# Used in PretrainEncoderTrainingConfig for both single-target and multi-target modes.
STAGE1_VALID_ANNOTATIONS: tuple[str, ...] = (
    "fingerprint",
    "class",
    "all_classes",
    "chemberta-v1",
    "chemberta-v2",
    "chemberta-v3",
    "cddd",
    "chemformer",
    "molformer",
    "chemeleon",
    "mist-1.8B",
    "mist-28M",
)

# Canonical token-feature layout descriptor. Bumping this version changes the
# run-directory hash in ``src.data.run_dir_manager`` and forces a fresh LMDB.
DEFAULT_TOKEN_FEATURE_SPEC: Dict[str, Any] = {
    "version": 2,
    "fields": ["formula", "dbe", "intensity", "mz"],
    "formula_layout": "reduced_7",
    "cont_order": ["dbe", "intensity", "mz"],
    # cls_cont_order documents LMDB storage format (always 5-D after Rust reader).
    # The reader always reconstructs 5-D: [precursor_mz, energy, ion_mode_P, ion_mode_N, has_energy].
    # The encoder slices per PretrainEncoderConfig.use_collision_energy mode.
    "cls_cont_order": ["precursor_mz", "energy", "ion_mode_0", "ion_mode_1", "has_energy"],
}


def _build_fingerprint_params(params: Mapping[str, Any]) -> FingerprintParams:
    """
    Construct FingerprintParams from a dictionary, handling key mapping
    from common config names to internal dataclass field names.
    """
    raw_params = dict(params)

    # Map common aliases to FingerprintParams fields
    mapping = {
        "fingerprint_type": "fp_type",
        "type": "fp_type",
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
        inst = FingerprintParams(**mapped_params)
    except Exception as exc:
        raise TypeError(
            f"Failed to construct FingerprintParams from config. "
            f"raw_keys={list(raw_params.keys())}, mapped_keys={list(mapped_params.keys())}, "
            f"error={exc}"
        ) from exc

    return inst


# =============================================================================
# Base Architecture Configs (Shared across stages)
# =============================================================================


@dataclass
class EncoderArchitectureConfig:
    """Shared encoder architecture parameters (token-based transformer)."""

    # Core architecture
    formula_featurizer_type: Literal[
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
    hidden_dim: int = 16
    depth: int = 2
    pooling: Literal["cls", "mean", "max"] = "cls"
    dropout: float = 0.1
    heads: int = 4

    # Formula length (copied from data config for convenience)
    formula_length: int = 7

    # Positional encoding for token positions (sinusoidal / learned / none)
    positional_encoding_type: Optional[Literal["sinusoidal", "learned", "none"]] = None
    positional_encoding_dim: Optional[int] = None

    # Flex Attention kernel backend. "TRITON" is the default because the "AUTO"
    # backend can select the experimental FLASH path which is currently less
    # stable than the Triton Flex kernel for this use case.  Set to "AUTO" to
    # let PyTorch pick, "FLASH" to force the flash-attn kernel, or
    # "TRITON_DECODE" for the Triton decode kernel.
    flex_attention_backend: Literal["AUTO", "TRITON", "FLASH", "TRITON_DECODE"] = "TRITON"

    # Whether to compile flex_attention with Inductor (fused Triton kernels).
    # True (default): the flex_attention wrapper is decorated with
    #   @torch.compiler.disable (graph break isolating flex_attention from the
    #   q/k/v projections — workaround for PyTorch #158212: compiled flex_attention
    #   can corrupt v_proj/k_proj gradients), and inside that disabled region
    #   torch.compile(flex_attention, dynamic=True) is called.  Inductor lowers the
    #   flex_attention HOP to a fused flash-attention-style Triton kernel.  This
    #   reduces attention memory from O(T²) to O(T × BLOCK) and is REQUIRED for
    #   large packed sequences (T > ~10k) to avoid CUDA OOM during
    #   sdpa_dense_backward (which materialises 5 full [1,H,T,T] fp32 matrices when
    #   running unfused).
    # False: runs flex_attention fully eager via @torch.compiler.disable (unfused,
    #   O(T²) memory).  Use ONLY for debugging suspected gradient corruption;
    #   will OOM on large batches.  See reports/lib-flex-attention-oom.md.
    flex_attention_compile: bool = True

    # CLS layer concatenation: when True, the encoder collects the CLS token
    # from every transformer layer output (and optionally the pre-transformer
    # input) and concatenates them into a single pooled vector of size
    # ``hidden_dim * num_concat_layers``.  This multiplies the information
    # available to downstream heads without widening the residual stream.
    cls_layer_concat: bool = False

    # When ``cls_layer_concat`` is True, also include the pre-transformer input
    # CLS (the raw embedding before any attention processing).  This adds one
    # extra ``hidden_dim`` to the concatenated output.
    cls_concat_include_input: bool = False

    def __post_init__(self):
        valid = {"AUTO", "TRITON", "FLASH", "TRITON_DECODE"}
        if self.flex_attention_backend not in valid:
            raise ValueError(
                f"EncoderArchitectureConfig.flex_attention_backend must be one of "
                f"{sorted(valid)}, got {self.flex_attention_backend!r}."
            )


@dataclass
class MLPHeadConfig:
    """MLP head architecture configuration.

    ``hidden_layers_sizes`` is a list of hidden-layer sizes (not the count).
    The total number of ``nn.Linear`` layers is ``len(hidden_layers_sizes) + 1``::

        hidden_layers_sizes=[]       →  [input, output]              → 1 Linear  (pure linear)
        hidden_layers_sizes=[512]    →  [input, 512, output]         → 2 Linears (1 hidden)
        hidden_layers_sizes=[256,64] →  [input, 256, 64, output]    → 3 Linears (2 hidden)
    """

    hidden_layers_sizes: List[int] = field(default_factory=list)
    use_layer_norm: bool = True
    dropout: float = 0.1


@dataclass
class XGBoostExternalMemoryConfig:
    """GPU external-memory controls and explicit per-class OOM policy."""

    batch_size: int
    on_host: bool
    cache_dir: str
    min_cache_page_bytes: int
    max_quantile_batches: Optional[int]
    cache_host_ratio: float
    compute_device: Literal["cuda"]
    iterator_array_backend: Literal["cupy"]
    cuda_oom_fallback: Literal["fail", "cpu"]


@dataclass
class ClassifierConfig:
    """Classifier backend configuration.

    Selects which classifier backend to use and provides backend-specific
    hyperparameters.  The ``embedding_source`` field controls whether the
    classifier receives encoder embeddings (``"encoder"``), the output
    of the pretraining head (``"head"``, e.g. predicted fingerprints or
    predicted ChemBERTa embeddings), or the activation after the last
    hidden layer of the pretraining head (``"last_hidden_layer"``, i.e.
    before the target projection).
    """

    classifier_type: Literal[
        "mlp", "xgboost", "random_forest", "tabpfn", "tabicl", "tabfm"
    ] = "mlp"

    # TabPFN main finetune mode; other backends retain their existing
    # categorical/per-class semantics.
    output_mode: Literal["categorical", "independent_binary"] = "categorical"

    # MLP-specific architecture
    mlp_head: MLPHeadConfig = field(default_factory=MLPHeadConfig)

    # Native XGBoost parameters (passed to xgboost.train after validation).
    xgboost_params: Dict[str, Any] = field(default_factory=dict)
    xgboost_num_boost_round: Optional[int] = None
    xgboost_external_memory: Optional[XGBoostExternalMemoryConfig] = None

    # Random Forest-specific parameters (forwarded to xgboost.XGBRFClassifier)
    random_forest_params: Dict[str, Any] = field(default_factory=dict)

    # TabPFN-specific parameters (forwarded to tabpfn.TabPFNClassifier)
    tabpfn_params: Dict[str, Any] = field(default_factory=dict)

    # TabICL-specific parameters (forwarded to tabicl.TabICLClassifier)
    tabicl_params: Dict[str, Any] = field(default_factory=dict)

    # TabFM-specific parameters (forwarded to TabFMClassifier)
    tabfm_params: Dict[str, Any] = field(default_factory=dict)

    # Optional path to a local model checkpoint. Auto-detected from suffix:
    #   ".safetensors" file -> TabPFN (passed as model_path)
    #   ".ckpt" file        -> TabPFN / TabICL (passed as model_path)
    #   directory            -> TabFM (passed as checkpoint_path to tabfm.load)
    # When None, the backend downloads from HuggingFace (default behavior).
    # Fails fast if the path format is incompatible with classifier_type.
    local_checkpoint: Optional[str] = None

    # What vector to feed the classifier:
    # "encoder"            = pooled GNN encoder output
    # "head"               = pretraining head output (predicted fingerprint / embedding)
    # "last_hidden_layer"  = activation after the last hidden layer of the
    #                        pretraining head (before the target projection)
    embedding_source: Literal["encoder", "head", "last_hidden_layer"] = "encoder"

    # CV-only target selector for named multi-target Stage-1 export columns.
    # ``None`` resolves only for a single-target profile; multi-target profiles
    # must name the exact trained target. It has no effect on ordinary runs.
    cv_embedding_target: Optional[str] = None

    # Molecule-level embedding pooling strategy. When set, all spectra sharing the
    # same mol_label are aggregated into a single embedding before the classifier.
    #   None      — no pooling (per-spectrum, current behavior, backward compatible)
    #   "mean"    — arithmetic mean
    #   "median"  — geometric median (Weiszfeld's algorithm)
    #   "density" — Gaussian-kernel density-weighted mean
    #   "robust"  — iteratively reweighted mean
    #   "cluster" — keep most-central fraction, mean of those
    # When enabled: for MLP path, pooling is differentiable and
    # MoleculeGroupingBatchSampler is auto-enabled. For non-MLP backends, pooling
    # runs on numpy arrays after embedding extraction. Metrics are per-molecule.
    pooling_strategy: Optional[Literal["mean", "median", "density", "robust", "cluster"]] = None

    # Optional embedding-fidelity ablation.  None is the ordinary classifier
    # path; enabled fidelity phases mix the predicted head output with the
    # seed/split-bound ChemBERTa-v3 target after molecule-level mean pooling.
    ablation_ground_truth_embedding_fraction: Optional[float] = None

    # ------------------------------------------------------------------
    # Ensemble parameters (used by tabpfn / tabicl / tabfm backends)
    # ------------------------------------------------------------------
    # Total context-size limit per ensemble instance (positives + negatives).
    # Must be larger than ``negatives_per_instance`` so that all positives
    # plus one chunk of negatives fit without truncation.
    max_context_size: int = 20000
    # Number of negatives per ensemble chunk.  The total number of instances
    # is ``ceil(n_negatives / negatives_per_instance)``.
    negatives_per_instance: int = 10000
    # Batch size for ``predict_proba`` to avoid GPU OOM.
    predict_batch_size: int = 4096
    # Base RNG seed for ensemble shuffling.  Each chunk uses ``seed + chunk_idx``.
    ensemble_seed: int = 42
    # Independent-binary TabPFN only: restrict negative context candidates to
    # rows allowed by the per-class formula feasibility mask. Prediction
    # validity always uses that mask regardless of this setting.
    use_formula_filter_for_negatives: bool = True
    # CV-only feature mixing weight. It is validated here and activated only
    # by the explicit list_exclude_cv training contract.
    cv_encoder_mix_weight: float = 0.0
    # Evaluation/publication policy only; does not affect fitting or model identity.
    predict_train_split: bool = True

    def __post_init__(self):
        weight = self.cv_encoder_mix_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or not 0.0 <= float(weight) <= 1.0:
            raise ValueError(
                "classifier.cv_encoder_mix_weight must be a finite non-boolean number in [0, 1]; "
                f"received {weight!r}."
            )
        if self.classifier_type == "xgboost":
            self.validate_xgboost_config()
        fraction = self.ablation_ground_truth_embedding_fraction
        if fraction is None:
            return
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise ValueError(
                "classifier.ablation_ground_truth_embedding_fraction must be a finite number in [0, 1]; "
                f"received {fraction!r}."
            )
        if not math.isfinite(float(fraction)) or not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(
                "classifier.ablation_ground_truth_embedding_fraction must be finite and in [0, 1]; "
                f"received {fraction!r}."
            )
        if self.embedding_source != "head" or self.pooling_strategy != "mean":
            raise ValueError(
                "Embedding-fidelity ablation requires classifier.embedding_source='head' and "
                f"pooling_strategy='mean'; got embedding_source={self.embedding_source!r}, "
                f"pooling_strategy={self.pooling_strategy!r}."
            )
        expected_dim = EMBEDDING_DIMS.get("chemberta-v3")
        if expected_dim != 384:
            raise ValueError(
                "Embedding-fidelity target registry must attest ChemBERTa-v3 as 384-D; "
                f"registry dimension={expected_dim!r}."
            )

    def validate_xgboost_config(self) -> None:
        """Validate the complete native external-memory XGBoost contract."""
        if self.xgboost_external_memory is None:
            raise ValueError(
                "classifier_type='xgboost' requires explicit xgboost_external_memory; got None."
            )
        ext = self.xgboost_external_memory
        if isinstance(ext, dict):
            raise TypeError(
                "classifier.xgboost_external_memory must be parsed as "
                f"XGBoostExternalMemoryConfig, got dict keys={sorted(ext)}."
            )
        if not isinstance(ext.batch_size, int) or isinstance(ext.batch_size, bool) or ext.batch_size <= 0:
            raise ValueError(f"xgboost_external_memory.batch_size must be > 0, got {ext.batch_size!r}.")
        if ext.compute_device != "cuda":
            raise ValueError(f"xgboost_external_memory.compute_device must be 'cuda', got {ext.compute_device!r}.")
        if ext.iterator_array_backend != "cupy":
            raise ValueError(f"xgboost_external_memory.iterator_array_backend must be 'cupy', got {ext.iterator_array_backend!r}.")
        if ext.cuda_oom_fallback not in {"fail", "cpu"}:
            raise ValueError(f"xgboost_external_memory.cuda_oom_fallback must be 'fail' or 'cpu', got {ext.cuda_oom_fallback!r}.")
        if ext.on_host is not True:
            raise ValueError(
                "xgboost_external_memory.on_host must be True for host-RAM caching, "
                f"got {ext.on_host!r}."
            )
        cache_dir = Path(ext.cache_dir)
        if not ext.cache_dir or cache_dir.is_absolute() or ".." in cache_dir.parts:
            raise ValueError(
                "xgboost_external_memory.cache_dir must be a non-empty relative directory "
                f"without parent traversal, got {ext.cache_dir!r}."
            )
        if ext.min_cache_page_bytes != 0:
            raise ValueError(
                "xgboost_external_memory.min_cache_page_bytes must be exactly 0 to disable "
                f"page concatenation and minimize VRAM; got {ext.min_cache_page_bytes!r}."
            )
        if isinstance(ext.cache_host_ratio, bool) or not isinstance(ext.cache_host_ratio, (int, float)) or float(ext.cache_host_ratio) != 1.0:
            raise ValueError(
                "xgboost_external_memory.cache_host_ratio must be exactly 1.0 for host-RAM caching; "
                f"observed value={ext.cache_host_ratio!r}, type={type(ext.cache_host_ratio).__name__!r}."
            )
        if ext.max_quantile_batches is not None and ext.max_quantile_batches <= 0:
            raise ValueError(
                "xgboost_external_memory.max_quantile_batches must be null or > 0, "
                f"got {ext.max_quantile_batches!r}."
            )
        if self.xgboost_num_boost_round is None or self.xgboost_num_boost_round <= 0:
            raise ValueError(
                "classifier.xgboost_num_boost_round must be explicitly > 0 for native training, "
                f"got {self.xgboost_num_boost_round!r}."
            )
        params = self.xgboost_params
        if "n_estimators" in params:
            raise ValueError(
                "classifier.xgboost_params.n_estimators is legacy and unsupported; "
                f"got {params['n_estimators']!r}. Use xgboost_num_boost_round."
            )
        if "random_state" in params and "seed" in params and params["random_state"] != params["seed"]:
            raise ValueError(
                "classifier.xgboost_params contains conflicting random_state and seed values: "
                f"random_state={params['random_state']!r}, seed={params['seed']!r}."
            )
        if params.get("objective") != "binary:logistic":
            raise ValueError(
                "classifier.xgboost_params.objective must be 'binary:logistic', "
                f"got {params.get('objective')!r}."
            )
        if params.get("tree_method") != "hist":
            raise ValueError(
                "classifier.xgboost_params.tree_method must be 'hist', "
                f"got {params.get('tree_method')!r}."
            )
        if params.get("device") != "cuda":
            raise ValueError(f"classifier.xgboost_params.device must be 'cuda', got {params.get('device')!r}.")
        max_bin = params.get("max_bin")
        if not isinstance(max_bin, int) or isinstance(max_bin, bool) or max_bin <= 0:
            raise ValueError(f"classifier.xgboost_params.max_bin must be an explicit positive int, got {max_bin!r}.")
        predict_batch_size = params.get("predict_batch_size")
        if not isinstance(predict_batch_size, int) or isinstance(predict_batch_size, bool) or predict_batch_size <= 0:
            raise ValueError(
                "classifier.xgboost_params.predict_batch_size must be an explicit positive int, "
                f"got {predict_batch_size!r}."
            )


# =============================================================================
# Stage 1: Pretrain Encoder Configs
# =============================================================================


@dataclass
class EncoderPretrainDataConfig:
    """Data configuration for encoder pretraining (Stage 1)."""

    formula_length: int = 7

    # Token representation parameters (no defaults for critical fields — fail fast)
    store_mask: bool = False
    mask_build_device: Literal["cpu", "gpu"] = "cpu"
    token_feature_spec: Optional[Dict[str, Any]] = field(
        default_factory=lambda: dict(DEFAULT_TOKEN_FEATURE_SPEC)
    )

    # What annotations to generate during data preparation
    annotations_to_generate: List[
        Literal[
            "fingerprint",
            "class",
            "all_classes",
            "chemberta-v1",
            "chemberta-v2",
            "chemberta-v3",
            "cddd",
            "chemformer",
            "molformer",
            "chemeleon",
            "mist-1.8B",
            "mist-28M",
        ]
    ] = field(
        default_factory=lambda: cast(
            List[
                Literal[
                    "fingerprint",
                    "class",
                    "all_classes",
                    "chemberta-v1",
                    "chemberta-v2",
                    "chemberta-v3",
                    "cddd",
                    "chemformer",
                    "molformer",
                    "chemeleon",
                    "mist-1.8B",
                    "mist-28M",
                ]
            ],
            ["fingerprint"],
        )
    )

    # Fingerprint configuration
    fingerprint_params: Optional[FingerprintParams] = None

    # Embedding generation settings (for mol_embed_service targets)
    embedding_cache_dir: Optional[str] = None
    embedding_batch_size: int = 32
    embedding_device: str = "cuda"

    # Data loading and splitting
    filter_ion_mode: Optional[Literal["P", "N"]] = None
    filter_collision_energy: bool = True
    # If True, drop spectra where collision_energy_NCE is null.
    # If False, retain them; allowed for use_collision_energy="never" and
    # "when_available"; forbidden for "always" (enforced in validation.py).
    splitting_method: Literal["bitbirch_stratified", "bitbirch_ood", "list_exclude_cv"] = "bitbirch_stratified"
    splitting_seed: int = 42
    test_fraction: float = 0.1
    val_fraction: float = 0.1
    exclusion_list_csv: Optional[str] = None
    cv_folds: int = 5

    # Number of spectra to process per in-memory batch during LMDB data preparation.
    dataprep_batch_size: int = 500_000

    # BitBirch stratified splitting configuration (CPU-only, via bblean).
    # Jaccard-Tanimoto similarity threshold for cluster merging.
    # 0.3 is recommended for ECFP4 fingerprints (bblean docs).
    bitbirch_threshold: float = 0.3
    # Fingerprint kind passed to bblean.fps_from_smiles.
    # Must be one of: "rdkit", "ecfp4", "ecfp6", "topological", "ap".
    bitbirch_fp_kind: str = "ecfp4"
    # Fingerprint bit count (n_features for bblean).
    bitbirch_fp_size: int = 2048
    # Max subclusters per BIRCH node.
    bitbirch_branching_factor: int = 50
    # Slack for the tolerance-diameter merge criterion.
    bitbirch_tolerance: float = 0.8

    # OOD class pairs for bitbirch_ood splitting.
    # Each pair is [trainval_class_name, test_class_name] — both must be in FLAT_CLASSES.
    # Directed semantic: the first element (A, trainval role) goes primarily to train+val;
    # the second element (B, test role) goes entirely to test.
    # A class may appear as endpoint A in any number of pairs (same-role repetition allowed).
    # A class may appear as endpoint B in any number of pairs (same-role repetition allowed).
    # An exact directed [A, B] pair may appear more than once.
    # A class must NOT appear as both A (trainval) and B (test) across any pairs,
    # including within a single pair (A == B is rejected).
    # The split is based on each molecule's primary (majority) class; see
    # split_by_bitbirch_ood docstring for the full primary-class guarantee.
    # When splitting_method != "bitbirch_ood", this field is ignored (and must be None).
    # When splitting_method == "bitbirch_ood", this field is REQUIRED (fail fast if None/empty).
    ood_class_pairs: Optional[List[List[str]]] = None

    # Per-class elemental/formula/mass bounds; nested min_heavy_atoms and max_heavy_atoms
    # are inclusive optional non-H atom-count endpoints.
    per_class_elemental_bounds: Optional[Dict[str, Dict[str, Any]]] = None
    per_class_max_mass: Optional[Dict[str, float]] = None

    # Scalar class target selected when train_annotation is "class".
    # None remains valid for fingerprint, embedding, and all-class targets.
    target_class: Optional[str] = None

    # Required: Path to spectral library (no default)
    spectral_library_path: Optional[str] = None

    # LMDB directory for cached data
    lmdb_dir: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)
        if "fingerprint" in self.annotations_to_generate:
            if self.fingerprint_params is None:
                self.fingerprint_params = _build_fingerprint_params({})
        if self.dataprep_batch_size <= 0:
            raise ValueError(
                "EncoderPretrainDataConfig.dataprep_batch_size must be a positive "
                f"integer, got {self.dataprep_batch_size}."
            )
        if self.filter_ion_mode is not None and self.filter_ion_mode not in ("P", "N"):
            raise ValueError(
                "EncoderPretrainDataConfig.filter_ion_mode must be None, 'P', or 'N' "
                f"(got {self.filter_ion_mode!r})."
            )
        allowed_methods = ("bitbirch_stratified", "bitbirch_ood", "list_exclude_cv")
        if self.splitting_method not in allowed_methods:
            raise ValueError(
                f"{type(self).__name__}.splitting_method received "
                f"{self.splitting_method!r}; allowed values are {allowed_methods}. "
                "Legacy ordinary split methods require configuration migration."
            )
        if self.splitting_method == "list_exclude_cv":
            if not self.exclusion_list_csv:
                raise ValueError("exclusion_list_csv is required when splitting_method='list_exclude_cv'; got None.")
            exclusion_path = Path(self.exclusion_list_csv)
            if not exclusion_path.is_file():
                raise ValueError(f"list_exclude_cv exclusion_list_csv must be a readable file; path={str(exclusion_path)!r}.")
            if isinstance(self.cv_folds, bool) or not isinstance(self.cv_folds, int) or self.cv_folds < 2:
                raise ValueError(f"cv_folds must be a non-boolean integer >= 2; got {self.cv_folds!r} (type={type(self.cv_folds).__name__}).")
        elif self.splitting_method == "bitbirch_ood":
            if not self.ood_class_pairs:
                raise ValueError(
                    f"ood_class_pairs is required when splitting_method='bitbirch_ood', "
                    f"got {self.ood_class_pairs!r}. Set it to a list of "
                    f"[trainval_class, test_class] pairs."
                )
            # Validate structure: each pair must be [str, str]
            for i, pair in enumerate(self.ood_class_pairs):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"ood_class_pairs[{i}] must be a 2-element list [a, b], "
                        f"got {pair!r} (type={type(pair).__name__}, len={len(pair) if hasattr(pair, '__len__') else 'N/A'})."
                    )
                if not all(isinstance(x, str) for x in pair):
                    raise ValueError(
                        f"ood_class_pairs[{i}] elements must be strings, "
                        f"got {[type(x).__name__ for x in pair]}."
                    )
        else:
            if self.ood_class_pairs is not None:
                raise ValueError(
                    f"ood_class_pairs is set ({self.ood_class_pairs!r}) but "
                    f"splitting_method={self.splitting_method!r} != 'bitbirch_ood'. "
                    f"Either set splitting_method='bitbirch_ood' or remove ood_class_pairs."
                )


@dataclass
class PretrainEncoderConfig:
    """Model configuration for encoder pretraining (Stage 1)."""

    architecture: EncoderArchitectureConfig = field(default_factory=EncoderArchitectureConfig)

    # Token masking strategy (moved from EncoderPretrainDataConfig — model-level concern)
    mask_logic: Optional[Literal["formula_dominance", "none"]] = None

    # Projection head for SSL
    projection_dim: int = 128
    projection_head: MLPHeadConfig = field(default_factory=MLPHeadConfig)

    # Pretrained representation head (legacy serialized names retained for compatibility)
    fingerprint_dim: int = 2048
    fingerprint_head: MLPHeadConfig = field(default_factory=MLPHeadConfig)

    # Molecule-level pooling strategy for aggregating per-spectrum embeddings
    # before prediction heads. When set, spectra from the same molecule are
    # pooled together, producing one prediction per molecule instead of per
    # spectrum. Requires MoleculeGroupingBatchSampler in the datamodule.
    # Options: "mean", "median", "density", "robust", "cluster".
    # None (default) disables pooling for backward compatibility.
    pooling_strategy: Optional[Literal["mean", "median", "density", "robust", "cluster"]] = None

    use_collision_energy: Literal["always", "never", "when_available"] = "always"
    # Controls how the encoder consumes the 5-D cls_cont vector
    # [precursor_mz, energy, ion_mode_P, ion_mode_N, has_energy]:
    #   "always"         — 4-D: drop has_energy (requires filter_collision_energy=True).
    #   "never"          — 3-D: drop energy + has_energy.
    #   "when_available" — 5-D: keep all, including the has_energy flag bit.

    def __post_init__(self):
        # Backward compat: coerce legacy bool values to the new Literal.
        if isinstance(self.use_collision_energy, bool):
            coerced = "always" if self.use_collision_energy else "never"
            print(
                f"[config] Coercing legacy use_collision_energy={self.use_collision_energy} "
                f"to {coerced!r}. Please update your YAML to a string literal."
            )
            self.use_collision_energy = coerced
        _VALID_ENERGY_MODES = ("always", "never", "when_available")
        if self.use_collision_energy not in _VALID_ENERGY_MODES:
            raise ValueError(
                f"use_collision_energy must be one of {_VALID_ENERGY_MODES}, "
                f"got {self.use_collision_energy!r}. (Legacy bool values are "
                f"auto-coerced: True->'always', False->'never'.)"
            )
        if self.mask_logic is None:
            raise ValueError(
                "PretrainEncoderConfig.mask_logic is required (no default — "
                "choose one of: formula_dominance, none). "
                f"Config: {self}"
            )

    def get_encoder_signature(self) -> str:
        """Generate a unique signature for this encoder configuration."""
        arch = self.architecture
        sig_parts = [
            f"hidden={arch.hidden_dim}",
            f"depth={arch.depth}",
            f"pool={arch.pooling}",
            f"formula_feat={arch.formula_featurizer_type}",
            f"heads={arch.heads}",
        ]
        if arch.cls_layer_concat:
            sig_parts.append(
                f"cls_concat={arch.depth + (1 if arch.cls_concat_include_input else 0)}"
            )
        return "|".join(sig_parts)


@dataclass
class PretrainEncoderTrainingConfig:
    """Training configuration for encoder pretraining (Stage 1)."""

    # Direct legacy dataclass construction retains seed 0; YAML loading below
    # rejects omission for a new training execution.
    random_seed: Optional[int] = 0

    # Basic training params
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0
    scheduler: Optional[str] = None
    batch_size: int = 64

    # Mixed-precision training mode (passed to Lightning `Trainer(precision=...)`).
    # bf16-mixed runs the forward pass in bfloat16 while keeping fp32 master
    # weights, gradients, and optimizer state — the primary VRAM lever alongside
    # batch_size. Use 32-true to disable mixed precision entirely.
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "bf16-mixed"

    # Early stopping
    early_stop_patience: int = 10
    min_delta: float = 0.0

    # Which annotation to train on (must be in STAGE1_VALID_ANNOTATIONS, or "multi" for multi-target)
    train_annotation: Literal[*STAGE1_VALID_ANNOTATIONS, "multi"] = "fingerprint"

    # SSL parameters
    ssl_method: Literal["barlow_twins", "contrastive"] = "barlow_twins"
    ssl_weight: float = 0.0  # Changed from 1.0 in remote
    ssl_start_epoch: int = 0
    use_ssl: bool = False
    temperature: float = 0.1
    positive_mode: Literal["augmentation", "same_molecule", "both"] = "both"

    # Fingerprint loss parameters
    fingerprint_loss_type: Literal["bce", "tanimoto", "cosine", "asl"] = "cosine"

    # Embedding loss parameters (used for embedding targets only)
    embedding_loss_type: Literal["mse", "cosine", "mse_cosine"] = "mse"

    # Gradient clipping value. When set to a positive float, the Trainer clips
    # the global gradient norm to this value before the optimizer step. Set to
    # null to disable. A default of 1.0 is used for encoder pretraining to
    # prevent gradient explosions with high-dimensional embedding targets.
    gradient_clip_val: Optional[float] = 1.0

    # ASL parameters (used when fingerprint_loss_type == "asl")
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    asl_pos_penalty: float = 1.0

    # Universal prediction clipping for fingerprint pretraining.
    # When > 0, predicted probabilities below this threshold are treated as 0
    # in BCE, Cosine, Tanimoto, and ASL losses. Only valid when
    # train_annotation == "fingerprint".
    prediction_clip: float = 0.0

    # Threshold for rounding predicted fingerprint bits when computing
    # Tanimoto similarity during validation / test logging.
    tanimoto_threshold: float = 0.5

    # Augmentation
    aug_prob: float = 0.5
    aug_noise_std: float = 0.05

    # Optional ordered slice of the all-class Stage-1 target vector.
    # None trains the complete all-class vector; this is ignored for scalar targets.
    target_classes: Optional[List[str]] = None
    checkpoint_dir: Optional[str] = None
    checkpoint_path: Optional[str] = None

    # Multi-target training
    multi_target: Optional[List[str]] = None
    multi_target_weights: Optional[List[float]] = None
    normalize_losses: bool = False

    load_mode: Literal["from_scratch", "resume", "encoder_only", "strict"] = (
        "from_scratch"
    )

    def __post_init__(self):
        if self.random_seed is None or isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError(
                "PretrainEncoderTrainingConfig.random_seed must be a non-boolean integer >= 0; "
                f"received {self.random_seed!r}."
            )
        if self.multi_target is not None:
            # ------------------------------------------------------------------
            # Multi-target mode validation
            # ------------------------------------------------------------------
            if self.train_annotation != "multi":
                raise ValueError(
                    f"When multi_target is provided, train_annotation must be 'multi', "
                    f"but got {self.train_annotation!r}. "
                    f"multi_target={self.multi_target}"
                )
            if not self.multi_target:
                raise ValueError(
                    f"multi_target must be a non-empty list when provided. "
                    f"Got: {self.multi_target}"
                )
            # Every target must be valid and must not be 'class' or 'all_classes'
            forbidden = {"class", "all_classes"}
            invalid_targets = [
                t for t in self.multi_target
                if t not in STAGE1_VALID_ANNOTATIONS or t in forbidden
            ]
            if invalid_targets:
                raise ValueError(
                    f"Each target in multi_target must be a valid annotation "
                    f"(one of {STAGE1_VALID_ANNOTATIONS}) and must not be "
                    f"'class' or 'all_classes'. Invalid targets: {invalid_targets}. "
                    f"multi_target={self.multi_target}"
                )
            if self.multi_target_weights is None:
                raise ValueError(
                    f"multi_target_weights must be provided when multi_target is set. "
                    f"multi_target={self.multi_target}"
                )
            if len(self.multi_target_weights) != len(self.multi_target):
                raise ValueError(
                    f"multi_target_weights length ({len(self.multi_target_weights)}) "
                    f"must match multi_target length ({len(self.multi_target)}). "
                    f"weights={self.multi_target_weights}, targets={self.multi_target}"
                )
            if any(w < 0 for w in self.multi_target_weights):
                raise ValueError(
                    f"All multi_target_weights must be non-negative. "
                    f"Got: {self.multi_target_weights}"
                )
            if all(w == 0 for w in self.multi_target_weights):
                raise ValueError(
                    f"At least one multi_target_weights must be strictly positive. "
                    f"Got: {self.multi_target_weights}"
                )
            if self.prediction_clip > 0 and "fingerprint" not in self.multi_target:
                raise ValueError(
                    f"prediction_clip ({self.prediction_clip}) is only supported when "
                    f"'fingerprint' is one of the multi_targets, but fingerprint is not "
                    f"in {self.multi_target}. Either include 'fingerprint' in "
                    f"multi_target or set prediction_clip to 0.0."
                )
        else:
            # ------------------------------------------------------------------
            # Single-target validation (existing behavior, using module constant)
            # ------------------------------------------------------------------
            if self.train_annotation not in STAGE1_VALID_ANNOTATIONS:
                raise ValueError(
                    f"train_annotation must be one of {STAGE1_VALID_ANNOTATIONS}, "
                    f"got {self.train_annotation}"
                )
            if self.prediction_clip > 0 and self.train_annotation != "fingerprint":
                raise ValueError(
                    f"prediction_clip ({self.prediction_clip}) is only supported when "
                    f"train_annotation is 'fingerprint', but got '{self.train_annotation}'. "
                    f"Either set train_annotation to 'fingerprint' or set prediction_clip to 0.0."
                )


# =============================================================================
# Stage 2: Pretrain Head Configs (NEW)
# =============================================================================


@dataclass
class HeadPretrainDataConfig:
    """Data configuration for head pretraining (Stage 2)."""

    # Source data for head pretraining
    source_file: Optional[str] = None  # Path to SMILES file (CSV/Parquet)
    smiles_column: str = "smiles"
    label_column: str = "label"

    # Embeddings to generate/cache - supports all mol_embed_service models
    embeddings_to_generate: List[
        Literal[
            "fingerprint",
            "chemberta-v1",
            "chemberta-v2",
            "chemberta-v3",
            "cddd",
            "chemformer",
            "molformer",
        ]
    ] = field(
        default_factory=lambda: cast(
            List[
                Literal[
                    "fingerprint",
                    "chemberta-v1",
                    "chemberta-v2",
                    "chemberta-v3",
                    "cddd",
                    "chemformer",
                    "molformer",
                ]
            ],
            ["fingerprint"],
        )
    )

    # Cache directory for embeddings
    cache_dir: Optional[str] = None

    # Batch size and device for on-the-fly embedding generation
    embedding_batch_size: int = 256
    embedding_device: str = "cuda"

    # Train/val split ratios
    train_split_ratio: float = 0.8
    val_split_ratio: float = 0.2

    # Fingerprint params (if using fingerprint embeddings)
    fingerprint_params: Optional[FingerprintParams] = None

    # Optional: spectral library path (for compatibility when sharing data configs)
    spectral_library_path: Optional[str] = None

    # Optional: LMDB directory (for compatibility)
    lmdb_dir: Optional[str] = None


@dataclass
class PretrainHeadConfig:
    """Model configuration for head pretraining (Stage 2)."""

    # Type of embedding input - supports fingerprint and all mol_embed_service models
    embedding_type: Literal[
        "fingerprint",
        "chemberta-v1",
        "chemberta-v2",
        "chemberta-v3",
        "cddd",
        "chemformer",
        "molformer",
        "chemeleon",
        "mist-1.8B",
        "mist-28M",
    ] = "fingerprint"

    # Embedding dimensions (based on mol_embed_service specifications)
    fingerprint_dim: int = 2048
    chemberta_v1_dim: int = 768  # Original ChemBERTa (ZINC base)
    chemberta_v2_dim: int = 384  # 77M MLM
    chemberta_v3_dim: int = 384  # 77M MTR
    cddd_dim: int = 512  # Continuous descriptors
    chemformer_dim: int = 384  # ChemBERTa-v3 based
    molformer_dim: int = 768  # MoLFormer-XL
    chemeleon_dim: int = 2048  # ChemProp MPNN
    mist_1_8B_dim: int = 2304  # MIST 1.8B
    mist_28M_dim: int = 512  # MIST 28M

    # Head architecture
    head: MLPHeadConfig = field(default_factory=MLPHeadConfig)

    # Output classes

    # Checkpoint configuration
    checkpoint_dir: Optional[str] = None

    @property
    def input_dim(self) -> int:
        """Get input dimension based on embedding type."""
        dims = {
            "fingerprint": self.fingerprint_dim,
            "chemberta-v1": self.chemberta_v1_dim,
            "chemberta-v2": self.chemberta_v2_dim,
            "chemberta-v3": self.chemberta_v3_dim,
            "cddd": self.cddd_dim,
            "chemformer": self.chemformer_dim,
            "molformer": self.molformer_dim,
            "chemeleon": self.chemeleon_dim,
            "mist-1.8B": self.mist_1_8B_dim,
            "mist-28M": self.mist_28M_dim,
        }
        dim = dims.get(self.embedding_type)
        if dim is None:
            raise ValueError(
                f"Unknown embedding_type '{self.embedding_type}'. "
                f"Supported types: {list(dims.keys())}"
            )
        return dim


@dataclass
class PretrainHeadTrainingConfig:
    """Training configuration for head pretraining (Stage 2)."""

    # Legacy training params (for compatibility)
    head_pretrain_epochs: int = 50
    head_pretrain_lr: float = 1e-3
    head_pretrain_batch_size: int = 256
    head_pretrain_optimizer: str = "adam"
    head_pretrain_feature_type: Literal[
        "fingerprint",
        "chemberta-v1",
        "chemberta-v2",
        "chemberta-v3",
        "cddd",
        "chemformer",
        "molformer",
    ] = "fingerprint"

    # NEW: Standardized naming (aliases for above)
    epochs: int = 50  # Maps to head_pretrain_epochs
    lr: float = 1e-3  # Maps to head_pretrain_lr
    batch_size: int = 256  # Maps to head_pretrain_batch_size
    optimizer: str = "adam"  # Maps to head_pretrain_optimizer
    momentum: float = 0.9
    weight_decay: float = 0.0

    # Mixed-precision training mode (passed to Lightning `Trainer(precision=...)`).
    # bf16-mixed runs the forward pass in bfloat16 while keeping fp32 master
    # weights, gradients, and optimizer state — the primary VRAM lever alongside
    # batch_size. Use 32-true to disable mixed precision entirely.
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "bf16-mixed"

    # NEW: Target classes for multi-label (from Stage 3)
    target_classes: Optional[List[str]] = None

    # NEW: Loss configuration (from Stage 3)
    false_negative_penalty_factor: Union[float, Dict[str, float]] = 1.0
    positive_threshold: float = 0.5
    # The project objective is macro-F1; beta other than one is unsupported.
    fbeta_beta: float = 1.0

    # NEW: Focal loss (from Stage 3)
    use_focal_loss: bool = False
    start_focal_loss: int = 25
    focal_gamma: float = 2.0

    # NEW: Asymmetric Loss (from Stage 3)
    use_asl: bool = False
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0  # lower gamma_poss means stringer recall emphasis.
    asl_clip: float = 0.05

    # Early stopping
    early_stop_patience: int = 10
    min_delta: float = 0.0

    # Checkpointing (for compatibility with main.py)
    checkpoint_dir: Optional[str] = None
    checkpoint_path: Optional[str] = None
    load_mode: Literal["from_scratch", "resume", "strict"] = "from_scratch"

    def __post_init__(self):
        if float(self.fbeta_beta) != 1.0:
            raise ValueError(f"Pretrain-head training is F1-only (fbeta_beta=1.0), got {self.fbeta_beta!r}.")
        # Sync alias fields to legacy fields
        if self.epochs != self.head_pretrain_epochs:
            self.head_pretrain_epochs = self.epochs
        if self.lr != self.head_pretrain_lr:
            self.head_pretrain_lr = self.lr
        if self.batch_size != self.head_pretrain_batch_size:
            self.head_pretrain_batch_size = self.batch_size
        if self.optimizer != self.head_pretrain_optimizer:
            self.head_pretrain_optimizer = self.optimizer


# =============================================================================
# Stage 3: Finetune Configs
# =============================================================================


@dataclass
class FinetuneDataConfig:
    """Data configuration for finetuning (Stage 3)."""

    formula_length: int = 7

    # Token representation parameters (no defaults for critical fields — fail fast)
    store_mask: bool = False
    mask_build_device: Literal["cpu", "gpu"] = "cpu"
    token_feature_spec: Optional[Dict[str, Any]] = field(
        default_factory=lambda: dict(DEFAULT_TOKEN_FEATURE_SPEC)
    )

    # What annotations to generate during data preparation
    annotations_to_generate: List[
        Literal[
            "fingerprint",
            "class",
            "all_classes",
            "chemberta-v1",
            "chemberta-v2",
            "chemberta-v3",
            "cddd",
            "chemformer",
            "molformer",
            "chemeleon",
            "mist-1.8B",
            "mist-28M",
        ]
    ] = field(
        default_factory=lambda: cast(
            List[
                Literal[
                    "fingerprint",
                    "class",
                    "all_classes",
                    "chemberta-v1",
                    "chemberta-v2",
                    "chemberta-v3",
                    "cddd",
                    "chemformer",
                    "molformer",
                    "chemeleon",
                    "mist-1.8B",
                    "mist-28M",
                ]
            ],
            ["all_classes"],
        )
    )

    # Target class for finetuning (optional, for legacy compatibility)
    target_class: Optional[str] = None

    # Per-class elemental/formula/mass bounds; nested min_heavy_atoms and max_heavy_atoms
    # are inclusive optional non-H atom-count endpoints.
    per_class_elemental_bounds: Optional[Dict[str, Dict[str, Any]]] = None
    per_class_max_mass: Optional[Dict[str, float]] = None

    # Fingerprint configuration
    fingerprint_params: Optional[FingerprintParams] = None

    # Data loading
    filter_ion_mode: Optional[Literal["P", "N"]] = None
    filter_collision_energy: bool = True
    # If True, drop spectra where collision_energy_NCE is null.
    # If False, retain them; allowed for use_collision_energy="never" and
    # "when_available"; forbidden for "always" (enforced in validation.py).
    splitting_method: Literal["bitbirch_stratified", "bitbirch_ood", "list_exclude_cv"] = "bitbirch_stratified"
    splitting_seed: int = 42
    test_fraction: float = 0.1
    val_fraction: float = 0.1
    exclusion_list_csv: Optional[str] = None
    cv_folds: int = 5

    # Number of spectra to process per in-memory batch during LMDB data preparation.
    dataprep_batch_size: int = 500_000

    # BitBirch stratified splitting configuration (CPU-only, via bblean).
    # Jaccard-Tanimoto similarity threshold for cluster merging.
    # 0.3 is recommended for ECFP4 fingerprints (bblean docs).
    bitbirch_threshold: float = 0.3
    # Fingerprint kind passed to bblean.fps_from_smiles.
    # Must be one of: "rdkit", "ecfp4", "ecfp6", "topological", "ap".
    bitbirch_fp_kind: str = "ecfp4"
    # Fingerprint bit count (n_features for bblean).
    bitbirch_fp_size: int = 2048
    # Max subclusters per BIRCH node.
    bitbirch_branching_factor: int = 50
    # Slack for the tolerance-diameter merge criterion.
    bitbirch_tolerance: float = 0.8

    # OOD class pairs for bitbirch_ood splitting.
    # Each pair is [trainval_class_name, test_class_name] — both must be in FLAT_CLASSES.
    # Directed semantic: the first element (A, trainval role) goes primarily to train+val;
    # the second element (B, test role) goes entirely to test.
    # A class may appear as endpoint A in any number of pairs (same-role repetition allowed).
    # A class may appear as endpoint B in any number of pairs (same-role repetition allowed).
    # An exact directed [A, B] pair may appear more than once.
    # A class must NOT appear as both A (trainval) and B (test) across any pairs,
    # including within a single pair (A == B is rejected).
    # The split is based on each molecule's primary (majority) class; see
    # split_by_bitbirch_ood docstring for the full primary-class guarantee.
    # When splitting_method != "bitbirch_ood", this field is ignored (and must be None).
    # When splitting_method == "bitbirch_ood", this field is REQUIRED (fail fast if None/empty).
    ood_class_pairs: Optional[List[List[str]]] = None

    # Required: Path to spectral library (no default)
    spectral_library_path: Optional[str] = None

    # LMDB directory for cached data
    lmdb_dir: Optional[str] = None

    # Embedding generation settings (for mol_embed_service targets)
    embedding_cache_dir: Optional[str] = None
    embedding_batch_size: int = 256
    embedding_device: str = "cuda"

    def __post_init__(self):
        if isinstance(self.fingerprint_params, dict):
            self.fingerprint_params = _build_fingerprint_params(self.fingerprint_params)
        if self.dataprep_batch_size <= 0:
            raise ValueError(
                "FinetuneDataConfig.dataprep_batch_size must be a positive integer, "
                f"got {self.dataprep_batch_size}."
            )
        if self.filter_ion_mode is not None and self.filter_ion_mode not in ("P", "N"):
            raise ValueError(
                "FinetuneDataConfig.filter_ion_mode must be None, 'P', or 'N' "
                f"(got {self.filter_ion_mode!r})."
            )
        allowed_methods = ("bitbirch_stratified", "bitbirch_ood", "list_exclude_cv")
        if self.splitting_method not in allowed_methods:
            raise ValueError(
                f"{type(self).__name__}.splitting_method received "
                f"{self.splitting_method!r}; allowed values are {allowed_methods}. "
                "Legacy ordinary split methods require configuration migration."
            )
        if self.splitting_method == "list_exclude_cv":
            if not self.exclusion_list_csv:
                raise ValueError("exclusion_list_csv is required when splitting_method='list_exclude_cv'; got None.")
            exclusion_path = Path(self.exclusion_list_csv)
            if not exclusion_path.is_file():
                raise ValueError(f"list_exclude_cv exclusion_list_csv must be a readable file; path={str(exclusion_path)!r}.")
            if isinstance(self.cv_folds, bool) or not isinstance(self.cv_folds, int) or self.cv_folds < 2:
                raise ValueError(f"cv_folds must be a non-boolean integer >= 2; got {self.cv_folds!r} (type={type(self.cv_folds).__name__}).")
        elif self.splitting_method == "bitbirch_ood":
            if not self.ood_class_pairs:
                raise ValueError(
                    f"ood_class_pairs is required when splitting_method='bitbirch_ood', "
                    f"got {self.ood_class_pairs!r}. Set it to a list of "
                    f"[trainval_class, test_class] pairs."
                )
            # Validate structure: each pair must be [str, str]
            for i, pair in enumerate(self.ood_class_pairs):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(
                        f"ood_class_pairs[{i}] must be a 2-element list [a, b], "
                        f"got {pair!r} (type={type(pair).__name__}, len={len(pair) if hasattr(pair, '__len__') else 'N/A'})."
                    )
                if not all(isinstance(x, str) for x in pair):
                    raise ValueError(
                        f"ood_class_pairs[{i}] elements must be strings, "
                        f"got {[type(x).__name__ for x in pair]}."
                    )
        else:
            if self.ood_class_pairs is not None:
                raise ValueError(
                    f"ood_class_pairs is set ({self.ood_class_pairs!r}) but "
                    f"splitting_method={self.splitting_method!r} != 'bitbirch_ood'. "
                    f"Either set splitting_method='bitbirch_ood' or remove ood_class_pairs."
                )


@dataclass
class FinetuneModelConfig:
    """Model configuration for finetuning (Stage 3)."""

    # ``spectral_token`` is the transformer path. ``formula_cls_mlp`` is a
    # standalone ablation consuming only precursor/CLS inputs.
    model_kind: Literal["spectral_token", "formula_cls_mlp"] = "spectral_token"

    # Checkpoint-backed runs resolve this from checkpoint metadata. from_scratch
    # validation requires it explicitly.
    encoder_architecture: Optional[EncoderArchitectureConfig] = None

    # Token masking strategy (moved from FinetuneDataConfig — model-level concern)
    mask_logic: Optional[Literal["formula_dominance", "none"]] = None

    # Classification head (legacy field – kept for backward compatibility.
    # When ``classifier`` is default-initialised and ``classifier_type == "mlp"``,
    # the pipeline falls back to ``head`` so existing configs continue to work.)
    head: MLPHeadConfig = field(default_factory=MLPHeadConfig)

    # NEW: classifier backend configuration (replaces ``head`` for new configs)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)

    # Optional second head used by finetune multitarget training. It is required
    # explicitly when FinetuneTrainingConfig.embedding_loss_fraction is positive.
    embedding_head: Optional[MLPHeadConfig] = None

    # Checkpoint loading
    encoder_checkpoint_dir: Optional[str] = None
    head_checkpoint_dir: Optional[str] = None

    use_collision_energy: Optional[Literal["always", "never", "when_available"]] = None
    # Controls how the encoder consumes the 5-D cls_cont vector
    # [precursor_mz, energy, ion_mode_P, ion_mode_N, has_energy]:
    #   "always"         — 4-D: drop has_energy (requires filter_collision_energy=True).
    #   "never"          — 3-D: drop energy + has_energy.
    #   "when_available" — 5-D: keep all, including the has_energy flag bit.

    def __post_init__(self):
        valid_model_kinds = ("spectral_token", "formula_cls_mlp")
        if self.model_kind not in valid_model_kinds:
            raise ValueError(
                "FinetuneModelConfig.model_kind must be one of "
                f"{valid_model_kinds!r}, got {self.model_kind!r}."
            )
        if self.model_kind == "formula_cls_mlp":
            if self.classifier.classifier_type != "mlp":
                raise ValueError(
                    "model_kind='formula_cls_mlp' requires classifier_type='mlp'; "
                    f"got classifier_type={self.classifier.classifier_type!r}."
                )
            if self.classifier.embedding_source != "encoder":
                raise ValueError(
                    "model_kind='formula_cls_mlp' requires embedding_source='encoder'; "
                    f"got embedding_source={self.classifier.embedding_source!r}."
                )
            incompatible = {
                "embedding_head": self.embedding_head,
                "encoder_checkpoint_dir": self.encoder_checkpoint_dir,
                "head_checkpoint_dir": self.head_checkpoint_dir,
                "classifier.local_checkpoint": self.classifier.local_checkpoint,
                "classifier.ablation_ground_truth_embedding_fraction": (
                    self.classifier.ablation_ground_truth_embedding_fraction
                ),
            }
            active = {name: value for name, value in incompatible.items() if value is not None}
            if active:
                raise ValueError(
                    "model_kind='formula_cls_mlp' cannot use embedding, checkpoint, "
                    f"or fidelity settings; incompatible={active!r}."
                )

        # Backward compat: coerce legacy bool values to the new Literal.
        if isinstance(self.use_collision_energy, bool):
            coerced = "always" if self.use_collision_energy else "never"
            print(
                f"[config] Coercing legacy use_collision_energy={self.use_collision_energy} "
                f"to {coerced!r}. Please update your YAML to a string literal."
            )
            self.use_collision_energy = coerced
        _VALID_ENERGY_MODES = ("always", "never", "when_available")
        if self.use_collision_energy is not None and self.use_collision_energy not in _VALID_ENERGY_MODES:
            raise ValueError(
                f"use_collision_energy must be one of {_VALID_ENERGY_MODES} or None, "
                f"got {self.use_collision_energy!r}. (Legacy bool values are "
                f"auto-coerced: True->'always', False->'never'.)"
            )

@dataclass
class FinetuneTrainingConfig:
    """Training configuration for finetuning (Stage 3)."""

    # Direct legacy dataclass construction retains seed 0; YAML loading below
    # rejects omission for a new training execution.
    random_seed: Optional[int] = 0

    # Basic training params
    epochs: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    momentum: float = 0.9
    # Explicit Muon settings used by regular embedding-head training. Legacy
    # direct construction retains compatible defaults, while experiment YAMLs
    # attest these values and the trainer consumes them explicitly.
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adamw_betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    muon_adamw_eps: float = 1.0e-8
    weight_decay: float = 0.0
    scheduler: Optional[str] = None
    batch_size: int = 256

    # Mixed-precision training mode (passed to Lightning `Trainer(precision=...)`).
    # bf16-mixed runs the forward pass in bfloat16 while keeping fp32 master
    # weights, gradients, and optimizer state — the primary VRAM lever alongside
    # batch_size. Use 32-true to disable mixed precision entirely.
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "bf16-mixed"

    # Early stopping
    early_stop_patience: int = 20
    min_delta: float = 0.0

    # Target classes for multi-label classification
    target_classes: Optional[List[str]] = None
    train_annotation: Literal["class", "all_classes"] = "all_classes"

    # Optional joint class + embedding/fingerprint objective. A zero fraction
    # preserves the legacy finetuning data/model/loss path exactly.
    embedding_loss: Literal["cosine", "mse", "cosine_mse", "none"] = "none"
    embedding_loss_fraction: float = 0.0
    embedding_target: Literal[*STAGE1_VALID_ANNOTATIONS] = "fingerprint"

    # Class imbalance handling
    false_negative_penalty_factor: Union[float, Dict[str, float]] = 1.0
    # Used only for final artifact calibration; positive_threshold remains an
    # epoch/checkpoint monitoring threshold.
    threshold_strategy: Literal["validation_fbeta", "fixed"] = "validation_fbeta"
    positive_threshold: float = 0.5

    # F-beta score parameter; the project objective is macro-F1.
    fbeta_beta: float = 1.0

    # Local additions (preserved from original config.py)
    use_formula_to_mask_loss: bool = True

    # Focal loss
    use_focal_loss: bool = False
    start_focal_loss: int = 25
    focal_gamma: float = 2.0

    # Asymmetric Loss
    use_asl: bool = False
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05

    # Checkpoint loading
    load_mode: Literal[
        "from_scratch",
        "resume",
        "encoder_only",
        "strict",
        "finetuned_encoder",
        "finetuned_full",
        "encoder_and_representation_head",
    ] = "from_scratch"
    checkpoint_path: Optional[str] = None
    # Digest binding for experiment-runner checkpoint provenance.
    checkpoint_sha256: Optional[str] = None
    # CV finetuning requires the complete, manifest-backed fold checkpoint set;
    # a single checkpoint_path is never used as an implicit fallback.
    cv_checkpoint_manifest: Optional[str] = None
    cv_checkpoint_manifest_sha256: Optional[str] = None
    encoder_checkpoint: Optional[str] = None
    head_checkpoint: Optional[str] = None

    # Checkpoint saving
    checkpoint_dir: Optional[str] = None

    # Whether to freeze encoder weights during training
    freeze_encoder: bool = False

    # Optional override for precomputed embeddings directory (Stage 3 fast path)
    precomputed_embeddings_path: Optional[str] = None

    def __post_init__(self):
        if float(self.fbeta_beta) != 1.0:
            raise ValueError(f"Finetune training is F1-only (fbeta_beta=1.0), got {self.fbeta_beta!r}.")
        if self.threshold_strategy not in ("validation_fbeta", "fixed"):
            raise ValueError(
                "FinetuneTrainingConfig.threshold_strategy must be 'validation_fbeta' or 'fixed'; "
                f"got {self.threshold_strategy!r}."
            )
        if isinstance(self.positive_threshold, bool) or not isinstance(self.positive_threshold, (int, float)) or not math.isfinite(float(self.positive_threshold)) or not 0.0 <= float(self.positive_threshold) <= 1.0:
            raise ValueError(
                "FinetuneTrainingConfig.positive_threshold must be finite and in [0, 1]; "
                f"got {self.positive_threshold!r}."
            )
        valid_load_modes = (
            "from_scratch",
            "resume",
            "encoder_only",
            "strict",
            "finetuned_encoder",
            "finetuned_full",
            "encoder_and_representation_head",
        )
        if self.load_mode not in valid_load_modes:
            raise ValueError(
                "FinetuneTrainingConfig.load_mode must be one of "
                f"{valid_load_modes}, got {self.load_mode!r}."
            )
        if self.random_seed is None or isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError(
                "FinetuneTrainingConfig.random_seed must be a non-boolean integer >= 0; "
                f"received {self.random_seed!r}."
            )
        valid_losses = ("cosine", "mse", "cosine_mse", "none")
        if self.embedding_loss not in valid_losses:
            raise ValueError(
                f"embedding_loss must be one of {valid_losses}, got {self.embedding_loss!r}."
            )
        if not 0.0 <= self.embedding_loss_fraction <= 1.0:
            raise ValueError(
                f"embedding_loss_fraction must be in [0, 1], got "
                f"{self.embedding_loss_fraction!r}."
            )
        if self.embedding_target not in STAGE1_VALID_ANNOTATIONS:
            raise ValueError(
                f"embedding_target must be one of {STAGE1_VALID_ANNOTATIONS}, "
                f"got {self.embedding_target!r}."
            )
        if self.embedding_loss_fraction > 0 and self.embedding_loss == "none":
            raise ValueError(
                "embedding_loss_fraction is positive but embedding_loss='none'; "
                "choose cosine, mse, or cosine_mse, or set embedding_loss_fraction=0."
            )


@dataclass
class ReverseAblationConfig:
    """Strict configuration for the ground-truth molecular reverse ablation.

    Unlike finetuning, this stage has no encoder or checkpoint inputs.  The
    class labels and features are read from the production target parquets;
    ``classifier`` only selects the downstream tabular backend.
    """

    data_config: FinetuneDataConfig
    classifier: ClassifierConfig
    training_config: FinetuneTrainingConfig
    embedding_annotation: Literal["chemberta-v3"] = "chemberta-v3"
    feature_source: Literal["ground_truth_molecular_embedding"] = (
        "ground_truth_molecular_embedding"
    )
    output_dir: str = "logs/reverse_ablation"

    def __post_init__(self):
        if self.embedding_annotation != "chemberta-v3":
            raise ValueError(
                "ReverseAblationConfig.embedding_annotation must be exactly 'chemberta-v3'; "
                f"got {self.embedding_annotation!r}."
            )
        if self.feature_source != "ground_truth_molecular_embedding":
            raise ValueError(
                "ReverseAblationConfig.feature_source must be exactly "
                "'ground_truth_molecular_embedding'; "
                f"got {self.feature_source!r}."
            )
        if not isinstance(self.output_dir, str) or not self.output_dir:
            raise ValueError(
                "ReverseAblationConfig.output_dir must be a non-empty string; "
                f"got {self.output_dir!r}."
            )
        if self.classifier.embedding_source != "encoder":
            raise ValueError(
                "Reverse ablation does not accept classifier.embedding_source values "
                "that imply predicted/checkpoint features; expected 'encoder' as the "
                f"configuration sentinel, got {self.classifier.embedding_source!r}."
            )
        if self.training_config.load_mode != "from_scratch":
            raise ValueError(
                "Reverse ablation does not load checkpoints; training_config.load_mode "
                f"must be 'from_scratch', got {self.training_config.load_mode!r}."
            )
        forbidden_checkpoint_fields = {
            "checkpoint_path": self.training_config.checkpoint_path,
            "encoder_checkpoint": self.training_config.encoder_checkpoint,
            "head_checkpoint": self.training_config.head_checkpoint,
            "precomputed_embeddings_path": self.training_config.precomputed_embeddings_path,
        }
        configured_checkpoints = {
            name: value for name, value in forbidden_checkpoint_fields.items() if value is not None
        }
        if configured_checkpoints:
            raise ValueError(
                "Reverse ablation does not accept encoder/head/predicted embedding checkpoints; "
                f"configured={configured_checkpoints}."
            )
        required_annotations = {"all_classes", "chemberta-v3"}
        configured_annotations = set(self.data_config.annotations_to_generate)
        if configured_annotations != required_annotations:
            raise ValueError(
                "Reverse ablation data_config.annotations_to_generate must contain "
                "exactly ['all_classes', 'chemberta-v3'] so class targets/masks and "
                f"ground-truth embeddings are sourced from target parquets; got "
                f"{self.data_config.annotations_to_generate!r}."
            )
        if self.data_config.spectral_library_path is None:
            raise ValueError(
                "Reverse ablation requires data_config.spectral_library_path; got None."
            )
        if self.data_config.lmdb_dir is None:
            raise ValueError(
                "Reverse ablation requires data_config.lmdb_dir; got None."
            )
        if self.training_config.train_annotation != "all_classes":
            raise ValueError(
                "Reverse ablation targets must use train_annotation='all_classes'; "
                f"got {self.training_config.train_annotation!r}."
            )
        if not self.training_config.target_classes:
            raise ValueError(
                "Reverse ablation requires an explicit non-empty training_config.target_classes list."
            )


# =============================================================================
# Tuning Config (Shared)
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
    epochs_per_trial: int = 100

    # Search spaces
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    hidden_dim_choices: List[int] = field(default_factory=list)
    depth_min: int = 2
    depth_max: int = 5
    dropout_min: float = 0.0
    dropout_max: float = 0.3
    optimizer_choices: List[str] = field(default_factory=lambda: ["adam", "sgd", "muon"])
    momentum_min: float = 0.0
    momentum_max: float = 0.99
    weight_decay_min: float = 0.0
    weight_decay_max: float = 0.1
    pooling_choices: List[str] = field(default_factory=list)
    batch_size_choices: List[int] = field(default_factory=lambda: [64])
    false_neg_penalty_min: float = 0.5
    false_neg_penalty_max: float = 5.0

    # Token encoder specific choices
    heads_choices: List[int] = field(default_factory=list)
    formula_featurizer_type_choices: List[str] = field(default_factory=list)

    # Embedding loss type choices (for Stage 1 encoder pretraining on embeddings)
    embedding_loss_type_choices: List[str] = field(default_factory=list)

    # Legacy field retained for backward compatibility
    featurizer_type_choices: List[str] = field(default_factory=list)



# =============================================================================
# Config Loading Utilities
# =============================================================================

T = TypeVar("T")


def _unwrap_optional_dataclass(field_type: Any) -> Any:
    """Return the dataclass type if ``field_type`` is a dataclass or ``Optional[dataclass]``."""
    # Handle string annotations from from __future__ import annotations (PEP 563)
    import typing
    if isinstance(field_type, str):
        try:
            # Resolve the string using get_type_hints on a dummy
            field_type = typing.get_type_hints(type("_T", (), {"_f": field_type}))["_f"]
        except Exception:
            return None
    if is_dataclass(field_type):
        return field_type
    origin = get_origin(field_type)
    if origin is Union:
        args = [a for a in get_args(field_type) if a is not type(None)]
        if len(args) == 1 and is_dataclass(args[0]):
            return args[0]
    return None


def _coerce_value(value: Any, field_type: Any) -> Any:
    """Recursively coerce a value to its declared dataclass type when possible."""
    nested_cls = _unwrap_optional_dataclass(field_type)
    if isinstance(value, dict) and nested_cls is not None:
        return load_yaml_to_dataclass_dict(value, nested_cls)
    return value


def _strict_build_dataclass(
    data: Any,
    cls: Type[T],
    path_str: str,
    dotted: str = "",
) -> T:
    """Recursively build a dataclass from a dict, hard-failing on unknown keys.

    Accepts only mapping (dict) inputs at every dataclass level.
    Rejects ``None``, scalar, list, or other non-mapping values for dataclass
    fields.  Reports unknown keys as ``unknown_field`` errors with dotted paths.
    Recurses into nested dataclass fields, ``Optional[SomeDataclass]``,
    ``List[SomeDataclass]``, and ``Dict[str, SomeDataclass]``.
    """
    if data is None:
        raise TypeError(
            f"Expected a mapping for {cls.__name__} at {dotted or 'root'}, "
            f"got None. Config path: {path_str}"
        )
    if not isinstance(data, dict):
        raise TypeError(
            f"Expected a mapping for {cls.__name__} at {dotted or 'root'}, "
            f"got {type(data).__name__}. Config path: {path_str}"
        )

    from dataclasses import fields as _dc_fields
    from typing import get_type_hints
    _cls_dc = cast(type, cls)  # satisfy pyrefly: dataclass type is a valid type
    valid_keys = {f.name for f in _dc_fields(_cls_dc)}
    field_types = get_type_hints(_cls_dc)
    errors: list[str] = []
    kwargs: dict[str, Any] = {}

    for k, v in data.items():
        if k not in valid_keys:
            fp = f"{dotted}.{k}" if dotted else k
            errors.append(f"Unknown field {fp!r} in {cls.__name__}")
            continue
        ft = field_types[k]
        kwargs[k] = _strict_coerce(v, ft, cls, k, path_str, dotted)

    if errors:
        raise ValueError(
            f"Strict config validation failed for {cls.__name__} "
            f"(config: {path_str}):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    try:
        return cast(T, cls(**kwargs))
    except Exception as exc:
        raise TypeError(
            f"Failed to construct {cls.__name__} at {dotted or 'root'} "
            f"(config: {path_str}): {exc}"
        ) from exc


def _strict_coerce(
    value: Any,
    field_type: Any,
    parent_cls: type,
    field_name: str,
    path_str: str,
    parent_dotted: str,
) -> Any:
    """Coerce *value* to *field_type* for strict dataclass construction."""
    origin = get_origin(field_type)
    args = get_args(field_type)
    dotted = f"{parent_dotted}.{field_name}" if parent_dotted else field_name

    # Strip Optional wrapper
    if origin is Union and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if value is None:
            return None
        if len(non_none) == 1:
            return _strict_coerce(value, non_none[0], parent_cls, field_name, path_str, parent_dotted)

    # Nested dataclass
    if is_dataclass(field_type):
        return _strict_build_dataclass(value, field_type, path_str, dotted)

    # List of dataclasses
    if origin is list and args and is_dataclass(args[0]):
        if not isinstance(value, list):
            raise TypeError(
                f"Expected a list for {dotted!r} in {parent_cls.__name__}, "
                f"got {type(value).__name__} (config: {path_str})"
            )
        inner_cls = args[0]
        return [_strict_build_dataclass(item, inner_cls, path_str, f"{dotted}[{i}]") for i, item in enumerate(value)]

    # Dict[str, dataclass]
    if origin is dict and args and is_dataclass(args[1]):
        if not isinstance(value, dict):
            raise TypeError(
                f"Expected a dict for {dotted!r} in {parent_cls.__name__}, "
                f"got {type(value).__name__} (config: {path_str})"
            )
        inner_cls = args[1]
        return {k: _strict_build_dataclass(v, inner_cls, path_str, f"{dotted}.{k}") for k, v in value.items()}

    # Handle lists of non-dataclass types (pass through)
    if origin is list:
        if not isinstance(value, list):
            raise TypeError(
                f"Expected a list for {dotted!r} in {parent_cls.__name__}, "
                f"got {type(value).__name__} (config: {path_str})"
            )
        return value

    # Bool check before int (bool is subclass of int)
    if field_type is bool or origin is Literal:
        return value

    # Float with NaN/Inf check
    if field_type is float:
        if isinstance(value, bool):
            raise TypeError(
                f"Field {dotted!r} in {parent_cls.__name__} expected float, "
                f"got bool {value!r} (config: {path_str})"
            )
        if isinstance(value, (int, float)):
            if math.isnan(value) or math.isinf(value):
                raise ValueError(
                    f"Field {dotted!r} in {parent_cls.__name__} must be finite, "
                    f"got {value!r} (config: {path_str})"
                )
            return float(value)
        raise TypeError(
            f"Field {dotted!r} in {parent_cls.__name__} expected float, "
            f"got {type(value).__name__} {value!r} (config: {path_str})"
        )

    # Int
    if field_type is int:
        if isinstance(value, bool):
            raise TypeError(
                f"Field {dotted!r} in {parent_cls.__name__} expected int, "
                f"got bool {value!r} (config: {path_str})"
            )
        if not isinstance(value, int):
            raise TypeError(
                f"Field {dotted!r} in {parent_cls.__name__} expected int, "
                f"got {type(value).__name__} {value!r} (config: {path_str})"
            )
        return value

    # str, Any, or other primitives — pass through
    return value


def load_yaml_to_dataclass(
    path: Path | str | None,
    cls: Type[T],
    strict: bool = False,
) -> T:
    """
    Load a YAML config and instantiate a dataclass.

    When *strict* is True, the function:
      - Rejects None, scalar, and list YAML roots.
      - Rejects unknown keys at every nesting depth with dotted paths.
      - Rejects NaN/Inf floats, bool-for-int/float, and non-mapping dataclass inputs.

    Handles both flat YAML and nested YAML where the config is under a key
    matching the dataclass name (e.g., EncoderPretrainDataConfig -> data_config).
    """
    if path is None:
        if strict:
            raise TypeError(f"strict=True requires a config path, got None (cls={cls.__name__})")
        return cls()

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        data = yaml.safe_load(path.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to parse YAML config {path}: {e}") from e

    # Strict root rejection
    if strict:
        if data is None:
            raise TypeError(
                f"Strict config root is None/null in {path}. "
                f"Expected a mapping for {cls.__name__}."
            )
        if not isinstance(data, dict):
            raise TypeError(
                f"Strict config root must be a mapping (dict) in {path}, "
                f"got {type(data).__name__}. Expected a YAML mapping for {cls.__name__}."
            )
    else:
        if data is None:
            return cls()

    # Map class to expected key in the YAML file
    key_map = {
        # Stage 1
        EncoderPretrainDataConfig: "data_config",
        PretrainEncoderConfig: "model_config",
        PretrainEncoderTrainingConfig: "training_config",
        # Stage 2
        HeadPretrainDataConfig: "data_config",
        PretrainHeadConfig: "model_config",
        PretrainHeadTrainingConfig: "training_config",
        # Stage 3
        FinetuneDataConfig: "data_config",
        FinetuneModelConfig: "model_config",
        FinetuneTrainingConfig: "training_config",
        # Shared
        TuningConfig: "tuning_config",
        # Reverse ablation
        ReverseAblationConfig: "reverse_ablation_config",
        # Sub-configs
        EncoderArchitectureConfig: "architecture",
        MLPHeadConfig: "head",
        ClassifierConfig: "classifier",
    }

    if cls in key_map and key_map[cls] in data:
        # New Stage 1/3 executions must declare their RNG seed in YAML.  The
        # dataclass default exists only for legacy programmatic/checkpoint reads.
        if cls in (PretrainEncoderTrainingConfig, FinetuneTrainingConfig):
            training_payload = data[key_map[cls]]
            if isinstance(training_payload, dict) and "random_seed" not in training_payload:
                raise ValueError(
                    f"Missing required field {key_map[cls]}.random_seed in {path}; "
                    "expected a non-boolean integer >= 0 for new training execution."
                )
        # When strict and the wrapper key is used, verify no unknown sibling keys
        if strict:
            wrapper_key = key_map[cls]
            # Allow only the expected wrapper key at the root.
            allowed_outer = {wrapper_key}
            extra = {k for k in data if k not in allowed_outer}
            if extra:
                raise ValueError(
                    f"Strict YAML root in {path} has unknown key(s): "
                    f"{sorted(extra)}. Only the wrapper key "
                    f"{wrapper_key!r} is permitted for {cls.__name__}."
                )
        data = data[key_map[cls]]
    elif cls in (PretrainEncoderTrainingConfig, FinetuneTrainingConfig):
        # Flat YAML is also a real training execution.  Keep this check here,
        # rather than changing dataclass defaults, so legacy programmatic and
        # read-only metadata construction continues to use seed 0.
        if not isinstance(data, dict) or "random_seed" not in data:
            raise ValueError(
                f"Missing required field random_seed in {path}; expected a "
                "non-boolean integer >= 0 for new training execution."
            )

    if not is_dataclass(cls):
        raise RuntimeError(f"{cls} is not a dataclass")

    if strict:
        config = _strict_build_dataclass(data, cls, str(path))
        setattr(config, "_source_path", str(path))
        return config  # type: ignore[bad-return]

    # ---- Non-strict path (legacy behavior) ----
    valid_keys = {f.name for f in dataclass_fields(cls)}
    from typing import get_type_hints
    field_types = get_type_hints(cls)
    filtered_data = {}

    for k, v in data.items():
        if k in valid_keys:
            filtered_data[k] = _coerce_value(v, field_types.get(k))
        else:
            # Warn about unknown fields (but not for known sibling keys)
            known_siblings = {
                "data_config",
                "model_config",
                "training_config",
                "tuning_config",
                "architecture",
                "head",
                "classifier",
                "projection_head",
                "fingerprint_head",
                "encoder_architecture",
            }
            if k not in known_siblings:
                print(
                    f"[warning] Unknown field in {path} for {cls.__name__}: '{k}' (ignoring)"
                )

    config = cast(T, cls(**filtered_data))
    setattr(config, "_source_path", str(path))
    return config


def load_yaml_to_dataclass_dict(data: Dict[str, Any], cls: Type[T]) -> T:
    """Helper to load a dict into a dataclass (used for nested configs)."""
    if not is_dataclass(cls):
        raise RuntimeError(f"{cls} is not a dataclass")

    valid_keys = {f.name for f in dataclass_fields(cls)}
    from typing import get_type_hints
    field_types = get_type_hints(cls)
    filtered_data = {}

    for k, v in data.items():
        if k in valid_keys:
            filtered_data[k] = _coerce_value(v, field_types.get(k))

    return cast(T, cls(**filtered_data))


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """Compute a hash of the config dictionary for versioning/tracking."""
    canonical = json.dumps(config_dict, sort_keys=True, default=str)
    return hashlib.md5(canonical.encode()).hexdigest()[:12]


def load_encoder_config_from_checkpoint(checkpoint_dir: str) -> PretrainEncoderConfig:
    """Load encoder configuration from a checkpoint directory."""
    config_path = Path(checkpoint_dir) / "encoder_config.yaml"
    if not config_path.exists():
        # Try alternate location
        config_path = Path(checkpoint_dir) / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Could not find encoder config in {checkpoint_dir}. "
            f"Looked for encoder_config.yaml or config.yaml"
        )
    return load_yaml_to_dataclass(config_path, PretrainEncoderConfig)


def load_head_config_from_checkpoint(checkpoint_dir: str) -> PretrainHeadConfig:
    """Load head configuration from a checkpoint directory."""
    config_path = Path(checkpoint_dir) / "head_config.yaml"
    if not config_path.exists():
        # Try alternate location
        config_path = Path(checkpoint_dir) / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Could not find head config in {checkpoint_dir}. "
            f"Looked for head_config.yaml or config.yaml"
        )
    return load_yaml_to_dataclass(config_path, PretrainHeadConfig)
