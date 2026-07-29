"""
Configuration for the ``pretrained_encoder_ensemble`` stage.

Defines the strict recursive schema mandated by the approved plan (Section 2).
Every accepted field must be consumed and recorded in the run manifest.
Legacy / multibackend / filter / combination / threshold / imbalance / CV keys
are explicitly rejected by the strict YAML loader.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple


# =============================================================================
# Constants
# =============================================================================

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
"""Compiled regex for a 64-character lowercase hex SHA-256 digest."""


# =============================================================================
# TabPFN backend configuration (the only supported backend)
# =============================================================================


@dataclass
class PretrainedEncoderTabPFNConfig:
    """TabPFN-specific hyperparameters.

    These are explicit backend requirements, not source-code magic values.
    ``min_examples_per_target`` is the minimum number of **both** true and
    false gated candidates required before fitting.  ``max_context_size`` is
    a hard capacity bound: a context larger than it fails (never truncated).
    """

    max_context_size: int = 10000
    min_examples_per_target: int = 2
    n_estimators: int = 8
    kv_cache: bool = True

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not isinstance(self.max_context_size, int) or self.max_context_size < 1:
            errors.append(
                f"tabpfn.max_context_size must be int >= 1, "
                f"got {self.max_context_size!r}"
            )
        if not isinstance(self.min_examples_per_target, int) or self.min_examples_per_target < 1:
            errors.append(
                f"tabpfn.min_examples_per_target must be int >= 1, "
                f"got {self.min_examples_per_target!r}"
            )
        if not isinstance(self.n_estimators, int) or self.n_estimators < 1:
            errors.append(
                f"tabpfn.n_estimators must be int >= 1, "
                f"got {self.n_estimators!r}"
            )
        if not isinstance(self.kv_cache, bool):
            errors.append(
                f"tabpfn.kv_cache must be bool, "
                f"got {type(self.kv_cache).__name__} {self.kv_cache!r}"
            )
        # max_context_size >= 2 * min_examples_per_target ensures room for
        # at least one positive and one negative example per class.
        if self.max_context_size < 2 * self.min_examples_per_target:
            errors.append(
                f"tabpfn.max_context_size ({self.max_context_size}) must be >= "
                f"2 * min_examples_per_target ({2 * self.min_examples_per_target})"
            )
        if errors:
            raise ValueError(
                "PretrainedEncoderTabPFNConfig validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


# =============================================================================
# Annotation-label source configuration
# =============================================================================


@dataclass
class PretrainedEncoderAnnotationSourceConfig:
    """Locked annotation-label source.

    ``manifest_path`` points to a JSON file that declares:
      - ``annotation_data_path`` + ``annotation_data_sha256``
      - ``annotation_id_column``
      - ``target_schema_hash``
      - ``true_representation`` / ``false_representation``
      - ID-mapping contract (``identity`` or explicit mapping path + sha256)

    The configured ``manifest_sha256`` must match the manifest file bytes.
    The loader then requires exactly one mapped annotation row for every
    required context ID and class.
    """

    manifest_path: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not self.manifest_path:
            errors.append("annotation_label_source.manifest_path is required but empty")
        if not self.manifest_sha256:
            errors.append("annotation_label_source.manifest_sha256 is required but empty")
        elif not _SHA256_HEX_RE.match(self.manifest_sha256):
            errors.append(
                f"annotation_label_source.manifest_sha256 must be 64 lowercase "
                f"hex characters, got {self.manifest_sha256!r} (len={len(self.manifest_sha256)})"
            )
        if errors:
            raise ValueError(
                "PretrainedEncoderAnnotationSourceConfig validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


# =============================================================================
# Single-checkpoint mode (inference only, no CV)
# =============================================================================


@dataclass
class PretrainedEncoderSingleCheckpointConfig:
    """Required iff mode == ``single_checkpoint``.

    Both checkpoint paths must be non-equal (distinct checkpoints).
    """

    finetune_checkpoint_path: str
    pretrained_encoder_checkpoint_path: str
    context_split_manifest_path: str
    test_split_manifest_path: str

    def __post_init__(self) -> None:
        errors: list[str] = []
        for name in ("finetune_checkpoint_path", "pretrained_encoder_checkpoint_path",
                      "context_split_manifest_path", "test_split_manifest_path"):
            val = getattr(self, name)
            if not val or not isinstance(val, str):
                errors.append(f"single_checkpoint.{name} is required and must be a non-empty string")

        if not errors:
            # Resolve both checkpoint paths and compare for distinctness
            ft_path = Path(self.finetune_checkpoint_path)
            pe_path = Path(self.pretrained_encoder_checkpoint_path)
            if ft_path.resolve() == pe_path.resolve():
                errors.append(
                    f"single_checkpoint.finetune_checkpoint_path and "
                    f"single_checkpoint.pretrained_encoder_checkpoint_path "
                    f"must be distinct checkpoints. Both resolve to {ft_path.resolve()}"
                )
        if errors:
            raise ValueError(
                "PretrainedEncoderSingleCheckpointConfig validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


# =============================================================================
# Full cross-validation mode
# =============================================================================


@dataclass
class PretrainedEncoderFullCVConfig:
    """Required iff mode == ``full_cross_validation``.

    All path fields must be non-empty strings.  ``k_folds`` must be >= 2.
    ``inner_validation_fraction`` must be in ``(0, 1)``.
    LEGACY Stage C/D CV: both splitting methods must be exactly ``"multilabel_stratified"``.
    This independent CV path is retained temporarily and planned for removal.
    """

    source_split_manifest_path: str
    pretrain_config_path: str
    pretrain_source_manifest_path: str
    head_pretrain_config_path: str
    head_pretrain_source_manifest_path: str
    finetune_config_path: str
    finetune_source_manifest_path: str
    k_folds: int = 5
    outer_splitting_method: str = "multilabel_stratified"
    outer_seed: int = 0
    inner_splitting_method: str = "multilabel_stratified"
    inner_validation_fraction: float = 0.15
    inner_seed: int = 0

    def __post_init__(self) -> None:
        errors: list[str] = []
        # Non-empty path checks
        path_fields = [
            "source_split_manifest_path", "pretrain_config_path",
            "pretrain_source_manifest_path", "head_pretrain_config_path",
            "head_pretrain_source_manifest_path", "finetune_config_path",
            "finetune_source_manifest_path",
        ]
        for name in path_fields:
            val = getattr(self, name)
            if not val or not isinstance(val, str):
                errors.append(f"full_cross_validation.{name} is required and must be a non-empty string")

        # k_folds
        if not isinstance(self.k_folds, int) or self.k_folds < 2:
            errors.append(
                f"full_cross_validation.k_folds must be int >= 2, "
                f"got {self.k_folds!r}"
            )

        # LEGACY Stage C/D CV splitter; planned for removal. Must remain exactly multilabel_stratified.
        if self.outer_splitting_method != "multilabel_stratified":
            errors.append(
                f"full_cross_validation.outer_splitting_method must be "
                f"'multilabel_stratified', got {self.outer_splitting_method!r}"
            )
        if self.inner_splitting_method != "multilabel_stratified":
            errors.append(
                f"full_cross_validation.inner_splitting_method must be "
                f"'multilabel_stratified', got {self.inner_splitting_method!r}"
            )

        # outer/inner seeds
        for name in ("outer_seed", "inner_seed"):
            val = getattr(self, name)
            if not isinstance(val, int):
                errors.append(
                    f"full_cross_validation.{name} must be int, "
                    f"got {type(val).__name__} {val!r}"
                )

        # inner_validation_fraction
        frac = self.inner_validation_fraction
        if isinstance(frac, bool) or not isinstance(frac, (int, float)):
            errors.append(
                f"full_cross_validation.inner_validation_fraction must be a "
                f"float in (0, 1), got {type(frac).__name__} {frac!r}"
            )
        elif not 0.0 < frac < 1.0:
            errors.append(
                f"full_cross_validation.inner_validation_fraction must be "
                f"in (0, 1), got {frac}"
            )

        if errors:
            raise ValueError(
                "PretrainedEncoderFullCVConfig validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )


# =============================================================================
# Top-level stage config
# =============================================================================


@dataclass
class PretrainedEncoderEnsembleConfig:
    """Strict recursive configuration for the ``pretrained_encoder_ensemble`` stage.

    Schema rules enforced at load time (via ``__post_init__`` / validation):
      - Recursive unknown-key rejection (via strict YAML loader)
      - Inactive mode block is rejected
      - ``finetuned_positive_threshold`` and ``tabpfn_positive_threshold``
        must be finite floats in ``[0, 1]`` (not bool)
      - ``k_folds >= 2``, ``0 < inner_validation_fraction < 1``
      - ``min_examples_per_target >= 1``, ``n_estimators >= 1``
      - ``max_context_size >= 2 * min_examples_per_target``
      - Output directory must not overlap a child source or legacy checkpoint dir
      - No ``tabular_backend``, generic backend dict, ``filter_config``,
        combination weights, threshold optimisation block, feature-source selector,
        legacy CV block, imbalance correction, or TabICL/TabFM setting.
    """

    stage: str = "pretrained_encoder_ensemble"

    mode: Literal["single_checkpoint", "full_cross_validation"] = (
        "full_cross_validation"
    )

    output_dir: str = "logs/pretrained_encoder_ensemble/run_001"

    # Path to the target-schema JSON (must contain all classes in order)
    target_schema_path: str = "configs/targets/classes.json"

    # Locked annotation-label source (required in both modes)
    annotation_label_source: PretrainedEncoderAnnotationSourceConfig = field(
        default_factory=lambda: PretrainedEncoderAnnotationSourceConfig(
            manifest_path="",
            manifest_sha256="",
        )
    )

    # Thresholds
    finetuned_positive_threshold: float = 0.5
    tabpfn_positive_threshold: float = 0.5

    # TabPFN backend configuration
    tabpfn: PretrainedEncoderTabPFNConfig = field(
        default_factory=PretrainedEncoderTabPFNConfig
    )

    # Mode-specific blocks (only the active one is used)
    single_checkpoint: Optional[PretrainedEncoderSingleCheckpointConfig] = None
    full_cross_validation: Optional[PretrainedEncoderFullCVConfig] = None

    def __post_init__(self) -> None:
        errors: list[str] = []

        # --- Validate stage string ---
        if self.stage != "pretrained_encoder_ensemble":
            errors.append(
                f"stage must be 'pretrained_encoder_ensemble', "
                f"got {self.stage!r}"
            )

        # --- Validate thresholds (finite, [0,1], not bool) ---
        for name in ("finetuned_positive_threshold", "tabpfn_positive_threshold"):
            val = getattr(self, name)
            if isinstance(val, bool):
                errors.append(
                    f"{name} must be a float in [0, 1], got bool {val!r}"
                )
            elif not isinstance(val, (int, float)):
                errors.append(
                    f"{name} must be a float in [0, 1], "
                    f"got {type(val).__name__} {val!r}"
                )
            elif math.isnan(val) or math.isinf(val):
                errors.append(
                    f"{name} must be finite, got {val!r}"
                )
            elif not 0.0 <= val <= 1.0:
                errors.append(
                    f"{name} must be in [0, 1], got {val}"
                )

        # --- Validate mode block ---
        if self.mode == "single_checkpoint":
            if self.single_checkpoint is None:
                errors.append(
                    "single_checkpoint block is required when mode='single_checkpoint', "
                    "but it was None."
                )
            if self.full_cross_validation is not None:
                errors.append(
                    "full_cross_validation block must be None when "
                    "mode='single_checkpoint' (inactive mode block rejected)."
                )
        elif self.mode == "full_cross_validation":
            if self.full_cross_validation is None:
                errors.append(
                    "full_cross_validation block is required when "
                    "mode='full_cross_validation', but it was None."
                )
            if self.single_checkpoint is not None:
                errors.append(
                    "single_checkpoint block must be None when "
                    "mode='full_cross_validation' (inactive mode block rejected)."
                )
        else:
            errors.append(
                f"mode must be 'single_checkpoint' or 'full_cross_validation', "
                f"got {self.mode!r}."
            )

        # --- TabPFN config validation ---
        if not isinstance(self.tabpfn, PretrainedEncoderTabPFNConfig):
            errors.append(
                f"tabpfn must be a PretrainedEncoderTabPFNConfig instance, "
                f"got {type(self.tabpfn).__name__}."
            )

        # --- Annotation-label source validation ---
        if not isinstance(self.annotation_label_source, PretrainedEncoderAnnotationSourceConfig):
            errors.append(
                f"annotation_label_source must be a "
                f"PretrainedEncoderAnnotationSourceConfig instance, "
                f"got {type(self.annotation_label_source).__name__}."
            )

        # --- Output directory ---
        if not self.output_dir:
            errors.append("output_dir is required but was empty.")

        if errors:
            raise ValueError(
                "PretrainedEncoderEnsembleConfig validation failed:\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def get_config_hash(self) -> str:
        """Deterministic full SHA-256 of this config (for manifest checksums)."""
        canonical = json.dumps(
            _asdict_shallow(self), sort_keys=True, default=str
        )
        return hashlib.sha256(canonical.encode()).hexdigest()


def _is_contained_or_equal(path_a: Path, path_b: Path) -> bool:
    """Component-safe containment check: return True if *path_a* is contained
    in *path_b* or vice versa (or they are equal).  Uses ``parts`` so that
    ``/tmp/foo`` and ``/tmp/foobar`` are **not** considered overlapping."""
    a_parts = path_a.resolve().parts
    b_parts = path_b.resolve().parts
    short, long = (a_parts, b_parts) if len(a_parts) <= len(b_parts) else (b_parts, a_parts)
    return long[:len(short)] == short


def _component_safe_overlap(
    output_dir: Path,
    input_paths: List[Path],
) -> List[str]:
    """Check *output_dir* against *input_paths* using component-safe containment.

    Returns a list of error messages (empty = no overlap).
    """
    errors: list[str] = []
    out_resolved = output_dir.resolve()
    for inp in input_paths:
        try:
            inp_resolved = inp.resolve()
        except Exception:
            continue
        if _is_contained_or_equal(out_resolved, inp_resolved):
            if out_resolved != inp_resolved:
                errors.append(
                    f"output_dir {output_dir} overlaps with input path "
                    f"{inp}. Output must not contain or be contained by "
                    f"input paths."
                )
    return errors


# ---------------------------------------------------------------------------
# Repository-root anchor for legacy paths (derived from module location)
# ---------------------------------------------------------------------------

_MODULE_DIR = Path(__file__).resolve().parent  # src/configs/
_REPO_ROOT = _MODULE_DIR.parent.parent  # project root


def _resolved_legacy_path(suffix: str) -> Path:
    """Anchor *suffix* (e.g. ``logs/ensemble``) to the repository root."""
    return (_REPO_ROOT / suffix).resolve()


# ---------------------------------------------------------------------------
# YAML-relative path resolver
# ---------------------------------------------------------------------------


def resolve_stage_d_paths(
    config: PretrainedEncoderEnsembleConfig,
    yaml_path: Path,
) -> PretrainedEncoderEnsembleConfig:
    """Resolve all Stage-D config paths relative to the YAML parent directory.

    Absolute paths are preserved unchanged.  Relative paths are resolved
    against ``yaml_path.parent``.  Path fields in nested dataclasses
    (annotation source manifest, full-cv, single-checkpoint) are resolved
    in place.

    Returns the same config object (mutated).
    """
    yaml_parent = yaml_path.resolve().parent

    def _resolve(p: str) -> str:
        raw = Path(p)
        if raw.is_absolute():
            return p
        return str((yaml_parent / raw).resolve())

    config.output_dir = _resolve(config.output_dir)
    config.target_schema_path = _resolve(config.target_schema_path)
    config.annotation_label_source.manifest_path = _resolve(
        config.annotation_label_source.manifest_path
    )

    if config.mode == "full_cross_validation" and config.full_cross_validation is not None:
        cv = config.full_cross_validation
        cv.source_split_manifest_path = _resolve(cv.source_split_manifest_path)
        cv.pretrain_config_path = _resolve(cv.pretrain_config_path)
        cv.pretrain_source_manifest_path = _resolve(cv.pretrain_source_manifest_path)
        cv.head_pretrain_config_path = _resolve(cv.head_pretrain_config_path)
        cv.head_pretrain_source_manifest_path = _resolve(cv.head_pretrain_source_manifest_path)
        cv.finetune_config_path = _resolve(cv.finetune_config_path)
        cv.finetune_source_manifest_path = _resolve(cv.finetune_source_manifest_path)

    if config.mode == "single_checkpoint" and config.single_checkpoint is not None:
        sc = config.single_checkpoint
        sc.finetune_checkpoint_path = _resolve(sc.finetune_checkpoint_path)
        sc.pretrained_encoder_checkpoint_path = _resolve(sc.pretrained_encoder_checkpoint_path)
        sc.context_split_manifest_path = _resolve(sc.context_split_manifest_path)
        sc.test_split_manifest_path = _resolve(sc.test_split_manifest_path)

    return config


def get_input_paths(config: PretrainedEncoderEnsembleConfig) -> List[Path]:
    """Collect all resolved input paths from *config* for overlap checking."""
    paths: List[Path] = [
        Path(config.target_schema_path).resolve(),
        Path(config.annotation_label_source.manifest_path).resolve(),
    ]
    if config.mode == "full_cross_validation" and config.full_cross_validation is not None:
        cv = config.full_cross_validation
        for name in (
            "source_split_manifest_path", "pretrain_config_path",
            "pretrain_source_manifest_path", "head_pretrain_config_path",
            "head_pretrain_source_manifest_path", "finetune_config_path",
            "finetune_source_manifest_path",
        ):
            val = getattr(cv, name, "")
            if val:
                paths.append(Path(val).resolve())
    if config.mode == "single_checkpoint" and config.single_checkpoint is not None:
        sc = config.single_checkpoint
        for name in (
            "finetune_checkpoint_path", "pretrained_encoder_checkpoint_path",
            "context_split_manifest_path", "test_split_manifest_path",
        ):
            val = getattr(sc, name, "")
            if val:
                paths.append(Path(val).resolve())
    return paths


def verify_output_overlap(config: PretrainedEncoderEnsembleConfig) -> None:
    """Component-safe output/input overlap check with legacy path anchoring.

    Raises ``ValueError`` on any containment match with full path context.
    """
    errors: list[str] = []

    out = Path(config.output_dir).resolve()

    # Legacy paths anchored to repo root
    legacy_paths = [
        _resolved_legacy_path("logs/ensemble"),
        _resolved_legacy_path("configs/ensemble"),
    ]
    errors.extend(_component_safe_overlap(out, legacy_paths))

    # Active input paths
    input_paths = get_input_paths(config)
    errors.extend(_component_safe_overlap(out, input_paths))

    if errors:
        raise ValueError(
            "Output-directory overlap check failed:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )


def _asdict_shallow(obj: Any) -> Any:
    """Convert a dataclass instance to a nested dict for hashing."""
    if hasattr(obj, "__dataclass_fields__"):
        return {
            f.name: _asdict_shallow(getattr(obj, f.name))
            for f in obj.__dataclass_fields__.values()
        }
    if isinstance(obj, dict):
        return {k: _asdict_shallow(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_asdict_shallow(v) for v in obj]
    return obj
