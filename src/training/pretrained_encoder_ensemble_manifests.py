"""
Phase 1 — Build the deterministic outer/inner fold manifest.

Creates all fold manifests **before** any training begins:

  output_dir/
  ├── manifests/
  │   ├── parent_manifest.json
  │   └── annotation_label_source.lock.json
  └── folds/
      └── fold_<fold_id>/
          ├── fold_manifest.json
          └── inputs/
              ├── pretrain_source.json
              ├── head_pretrain_source.json
              └── finetune_source.json

Usage (standalone):
    python -m src.training.pretrained_encoder_ensemble_manifests \\
        --config <path-to-yaml>

Or from Python:
    from src.training.pretrained_encoder_ensemble_manifests import build_all_manifests
    manifest_paths = build_all_manifests(config)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_SCHEMA_VERSION = "pretrained-encoder-ensemble/v2"
MANIFEST_SCHEMA_VERSION_FOLD = "pretrained-encoder-ensemble/v2-fold"
MANIFEST_SCHEMA_VERSION_CHILD = "pretrained-encoder-ensemble/v2-child"
MANIFEST_SCHEMA_VERSION_LOCK = "pretrained-encoder-ensemble/v2-lock"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
"""64-char lowercase hex SHA-256 pattern."""

# ---------------------------------------------------------------------------
# Data structures for fold manifests
# ---------------------------------------------------------------------------


@dataclass
class FoldManifest:
    """Per-fold manifest written to ``fold_<f>/fold_manifest.json``."""

    schema_version: str = MANIFEST_SCHEMA_VERSION_FOLD
    config_hash: str = ""
    target_schema_hash: str = ""

    # Fold identity
    fold_id: int = -1

    # LEGACY Stage D CV splitter; retained temporarily and planned for removal.
    # Outer split (eligible-pool partition)
    outer_train_ids: List[int] = field(default_factory=list)
    outer_validation_ids: List[int] = field(default_factory=list)
    immutable_test_ids: List[int] = field(default_factory=list)
    outer_splitter: str = "multilabel_stratified"
    outer_seed: int = 0
    source_split_checksum: str = ""

    # LEGACY Stage D inner CV splitter; retained temporarily and planned for removal.
    # Inner split (from outer_train_ids only, via derived seed)
    inner_train_ids: List[int] = field(default_factory=list)
    inner_validation_ids: List[int] = field(default_factory=list)
    inner_splitter: str = "multilabel_stratified"
    inner_validation_fraction: float = 0.15
    inner_derived_seed: int = 0

    # Per-child source-manifest info
    pretrain_source_manifest_path: str = ""
    pretrain_source_raw_checksum: str = ""
    pretrain_source_id_column: str = ""
    pretrain_selected_id_hash: str = ""

    head_pretrain_source_manifest_path: str = ""
    head_pretrain_source_raw_checksum: str = ""
    head_pretrain_source_id_column: str = ""
    head_pretrain_selected_id_hash: str = ""

    finetune_source_manifest_path: str = ""
    finetune_source_raw_checksum: str = ""
    finetune_source_id_column: str = ""
    finetune_selected_id_hash: str = ""

    # Locked annotation-label source provenance
    annotation_manifest_path: str = ""
    annotation_data_sha256: str = ""
    annotation_mapping_sha256: str = ""
    annotation_id_column: str = ""
    annotation_target_schema_hash: str = ""
    annotation_mapped_non_test_id_hash: str = ""

    # Expected output paths and checkpoint lineage
    pretrain_output_dir: str = ""
    head_pretrain_output_dir: str = ""
    finetune_output_dir: str = ""
    permitted_checkpoint_lineage: List[str] = field(default_factory=list)

    # Creation metadata (excluded from content_sha256)
    created_at: str = ""
    content_sha256: str = ""


@dataclass
class ChildInputManifest:
    """Per-child input source manifest (e.g. ``pretrain_source.json``)."""

    schema_version: str = MANIFEST_SCHEMA_VERSION_CHILD
    raw_source_path: str = ""
    raw_source_checksum: str = ""
    id_column: str = ""
    allowed_outer_train_ids: List[int] = field(default_factory=list)
    fit_ids: List[int] = field(default_factory=list)
    monitor_ids: List[int] = field(default_factory=list)
    content_sha256: str = ""


@dataclass
class AnnotationLockManifest:
    """Locked annotation-label source manifest (``annotation_label_source.lock.json``)."""

    schema_version: str = MANIFEST_SCHEMA_VERSION_LOCK
    locked_at: str = ""
    annotation_label_source_manifest_path: str = ""
    annotation_label_source_manifest_sha256: str = ""
    target_schema_hash: str = ""
    annotation_id_column: str = ""
    eligible_non_test_id_hash: str = ""
    original_source_split_checksum: str = ""
    parent_config_hash: str = ""
    content_sha256: str = ""


@dataclass
class ParentManifest:
    """Top-level parent manifest (``parent_manifest.json``)."""

    schema_version: str = MANIFEST_SCHEMA_VERSION
    config_hash: str = ""
    target_schema_path: str = ""
    target_schema_hash: str = ""
    mode: str = ""
    output_dir: str = ""
    finetuned_positive_threshold: float = 0.5
    tabpfn_positive_threshold: float = 0.5
    k_folds: int = 0
    outer_splitting_method: str = ""
    outer_seed: int = 0
    inner_splitting_method: str = ""
    inner_validation_fraction: float = 0.0
    inner_seed: int = 0
    eligible_pool_size: int = 0
    original_train_size: int = 0
    original_validation_size: int = 0
    original_test_size: int = 0
    source_split_checksum: str = ""
    total_folds: int = 0
    folds: List[Dict[str, Any]] = field(default_factory=list)
    annotation_label_source: Dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    content_sha256: str = ""


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def _sha256_of_file(path: Path, chunk_size: int = 2**20) -> str:
    """Compute the full SHA-256 hex digest of *path*."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_of_int_list(ids: List[int]) -> str:
    """Full SHA-256 of a sorted, deduplicated int list."""
    canonical = json.dumps(sorted(set(ids)), separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _content_sha256(obj: Any, exclude_keys: Optional[set] = None) -> str:
    """Full SHA-256 of a JSON-serialisable dict, optionally excluding keys.

    The dict is serialised with ``sort_keys=True`` and ``default=str``.
    """
    if exclude_keys:
        obj = {k: v for k, v in obj.items() if k not in exclude_keys}
    canonical = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sorted_unique(ids: List[int]) -> List[int]:
    """Canonical sort + deduplicate."""
    return sorted(set(ids))


def _assert_sha256(desc: str, observed: str, expected: str, path: Path) -> None:
    """Assert SHA-256 match with verbose error."""
    if observed != expected:
        raise ValueError(
            f"SHA-256 mismatch for {desc}.\n"
            f"  Path: {path}\n"
            f"  Expected: {expected}\n"
            f"  Observed: {observed}"
        )


# ---------------------------------------------------------------------------
# Source-manifest loading helpers (strict)
# ---------------------------------------------------------------------------


def _load_and_verify_source_manifest(
    manifest_path: Path,
    allowed_source_extensions: tuple = (".parquet", ".csv", ".json", ".yaml"),
) -> Dict[str, Any]:
    """Load a child-source manifest JSON and verify required keys + SHA-256.

    Returns dict with keys: ``source_path``, ``source_sha256``, ``id_column``.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Source manifest not found: {manifest_path}. "
            f"All child source manifests must exist before fold generation."
        )
    data = json.loads(manifest_path.read_text())

    required = {"source_path", "source_sha256", "id_column"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(
            f"Source manifest {manifest_path} is missing required keys: "
            f"{sorted(missing)}. Found keys: {sorted(data.keys())}"
        )

    source_path_raw = data["source_path"]
    source_path = Path(source_path_raw)
    if not source_path.is_absolute():
        source_path = (manifest_path.parent / source_path).resolve()
        # Store the absolute resolved path back in the dict
        data["source_path"] = str(source_path)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Raw source file declared in {manifest_path} not found: "
            f"{source_path} (declared as {source_path_raw!r}). "
            f"All raw source files must exist before fold generation."
        )

    # Assert source SHA-256
    observed_src_sha = _sha256_of_file(source_path)
    expected_src_sha = data["source_sha256"]
    if observed_src_sha != expected_src_sha:
        raise ValueError(
            f"Source file SHA-256 mismatch for {source_path.resolve()} "
            f"(declared in {manifest_path}):\n"
            f"  Expected (from manifest): {expected_src_sha}\n"
            f"  Observed (from file):     {observed_src_sha}\n"
            f"Regenerate the source manifest or fix the data file."
        )

    # Validate SHA-256 format
    if not _SHA256_HEX_RE.match(expected_src_sha):
        raise ValueError(
            f"Source manifest {manifest_path} has invalid source_sha256: "
            f"{expected_src_sha!r}. Must be 64 lowercase hex characters."
        )

    return data


def _load_source_ids(
    source_path: Path,
    id_column: str,
) -> List[int]:
    """Load canonical integer ``spectrum_id`` values from a parquet source.

    Validates that *id_column* exists, contains no nulls, and contains no
    duplicates.  Returns sorted unique int IDs.
    """
    if not source_path.exists():
        raise FileNotFoundError(
            f"Raw source file not found: {source_path}. "
            f"Cannot extract IDs for fold splitting."
        )
    df = pl.read_parquet(source_path)
    if id_column not in df.columns:
        raise ValueError(
            f"ID column {id_column!r} not found in source {source_path}. "
            f"Available columns: {df.columns}"
        )

    # Null check
    null_count = df[id_column].null_count()
    if null_count > 0:
        raise ValueError(
            f"ID column {id_column!r} in {source_path} has {null_count} null "
            f"values. Null canonical IDs are not permitted."
        )

    raw = df[id_column].to_list()
    ids_int = [int(x) for x in raw]

    # Duplicate check
    if len(ids_int) != len(set(ids_int)):
        seen: set = set()
        dupes = {x for x in ids_int if x in seen or (seen.add(x), False)[1]}
        raise ValueError(
            f"ID column {id_column!r} in {source_path} has {len(dupes)} "
            f"duplicate values. Duplicate IDs are not permitted. "
            f"Example: {list(dupes)[:5]}"
        )

    return _sorted_unique(ids_int)


def _load_and_verify_split_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Load the original split manifest, asserting disjoint train/val/test.

    Returns dict: ``{train_ids, validation_ids, test_ids}`` as sorted int lists.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}. "
            f"This file must declare the original train/validation/test ID sets."
        )
    data = json.loads(manifest_path.read_text())

    required = {"train_ids", "validation_ids", "test_ids"}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(
            f"Split manifest {manifest_path} is missing required keys: "
            f"{sorted(missing)}. Found keys: {sorted(data.keys())}"
        )

    result: Dict[str, List[int]] = {}
    for key in required:
        raw = data[key]
        if not isinstance(raw, list):
            raise ValueError(
                f"Split manifest {manifest_path}.{key} must be a list of ints, "
                f"got {type(raw).__name__}"
            )
        # Check for duplicates before sorting
        if len(raw) != len(set(raw)):
            seen = set()
            dupes = {x for x in raw if x in seen or (seen.add(x), False)[1]}
            raise ValueError(
                f"Split manifest {manifest_path}.{key} has {len(dupes)} "
                f"duplicate entries. Duplicate IDs are not permitted. "
                f"Example: {list(dupes)[:5]}"
            )
        result[key] = _sorted_unique([int(x) for x in raw])

    # Verify disjoint sets
    train_set = set(result["train_ids"])
    val_set = set(result["validation_ids"])
    test_set = set(result["test_ids"])

    overlaps = []
    t_v = train_set & val_set
    if t_v:
        overlaps.append(f"train ∩ validation ({len(t_v)} ids)")
    t_t = train_set & test_set
    if t_t:
        overlaps.append(f"train ∩ test ({len(t_t)} ids)")
    v_t = val_set & test_set
    if v_t:
        overlaps.append(f"validation ∩ test ({len(v_t)} ids)")
    if overlaps:
        raise ValueError(
            f"Original split manifest {manifest_path} has overlapping ID sets: "
            f"{'; '.join(overlaps)}. All three sets must be disjoint."
        )

    return result


# ---------------------------------------------------------------------------
# Annotation-label source loading (strict)
# ---------------------------------------------------------------------------


def _load_and_verify_annotation_source(
    config: PretrainedEncoderEnsembleConfig,
) -> Dict[str, Any]:
    """Load, verify checksums, and validate the annotation-label source.

    Returns dict with keys: ``ann_data``, ``ann_manifest_path``, ``ann_data_path``,
    ``ann_data_sha256``, ``mapping_path``, ``mapping_sha256``,
    ``annotation_id_column``, ``target_schema``, ``target_schema_hash``,
    ``true_representation``, ``false_representation``,
    ``label_matrix`` (n_eligible x n_classes numpy bool array),
    ``canonical_id_to_row``.
    """
    als = config.annotation_label_source
    ann_manifest_path = Path(als.manifest_path)
    if not ann_manifest_path.exists():
        raise FileNotFoundError(
            f"Annotation-label source manifest not found: {ann_manifest_path}. "
            f"Configured at annotation_label_source.manifest_path."
        )

    # Assert manifest SHA-256
    observed_manifest_sha = _sha256_of_file(ann_manifest_path)
    _assert_sha256(
        "annotation-label source manifest",
        observed_manifest_sha, als.manifest_sha256, ann_manifest_path,
    )

    ann_manifest = json.loads(ann_manifest_path.read_text())
    required_manifest_keys = {
        "annotation_data_path", "annotation_data_sha256",
        "annotation_id_column", "target_schema_hash",
        "true_representation", "false_representation",
    }
    missing = required_manifest_keys - set(ann_manifest.keys())
    if missing:
        raise ValueError(
            f"Annotation-label source manifest {ann_manifest_path} is missing "
            f"required keys: {sorted(missing)}. Found: {sorted(ann_manifest.keys())}"
        )

    # Resolve annotation_data_path relative to the manifest file's parent
    ann_data_path_raw = ann_manifest["annotation_data_path"]
    ann_data_path = Path(ann_data_path_raw)
    if not ann_data_path.is_absolute():
        ann_data_path = (ann_manifest_path.parent / ann_data_path).resolve()
    if not ann_data_path.exists():
        raise FileNotFoundError(
            f"Annotation data file not found: {ann_data_path} "
            f"(declared in {ann_manifest_path} as {ann_data_path_raw!r})"
        )

    # Assert annotation data SHA-256
    observed_data_sha = _sha256_of_file(ann_data_path)
    expected_data_sha = ann_manifest["annotation_data_sha256"]
    _assert_sha256(
        "annotation data file", observed_data_sha, expected_data_sha, ann_data_path,
    )

    ann_id_col = ann_manifest["annotation_id_column"]
    true_rep = ann_manifest["true_representation"]
    false_rep = ann_manifest["false_representation"]
    expected_target_schema_hash = ann_manifest["target_schema_hash"]

    # --- Load target schema ---
    target_schema_path = Path(config.target_schema_path)
    if not target_schema_path.exists():
        raise FileNotFoundError(
            f"Target schema not found: {target_schema_path}. "
            f"Configured at target_schema_path."
        )
    target_schema = json.loads(target_schema_path.read_text())
    if not isinstance(target_schema, list) or not target_schema:
        raise ValueError(
            f"Target schema {target_schema_path} must be a non-empty list of "
            f"class name strings. Got: {type(target_schema).__name__} "
            f"len={len(target_schema) if isinstance(target_schema, list) else 'N/A'}"
        )
    if len(target_schema) != len(set(target_schema)):
        seen = set()
        dupes = {c for c in target_schema if c in seen or (seen.add(c), False)[1]}
        raise ValueError(
            f"Target schema {target_schema_path} has duplicate class names: "
            f"{sorted(dupes)}. Class names must be unique."
        )

    # Assert target schema hash matches
    observed_schema_hash = _sha256_of_file(target_schema_path)
    _assert_sha256(
        "target schema file", observed_schema_hash, expected_target_schema_hash,
        target_schema_path,
    )

    # --- Load annotation data ---
    ann_df = pl.read_parquet(ann_data_path)

    # Validate annotation ID column exists
    if ann_id_col not in ann_df.columns:
        raise ValueError(
            f"Annotation ID column {ann_id_col!r} not found in "
            f"{ann_data_path}. Columns: {ann_df.columns}"
        )

    # Validate target_columns: required, must match target_schema order exactly,
    # must exist in annotation data, and must match the physical column order.
    if "target_columns" not in ann_manifest:
        raise ValueError(
            f"Annotation manifest {ann_manifest_path} is missing required key "
            f"'target_columns'. The annotation manifest must declare the ordered "
            f"list of target columns matching the target schema."
        )
    target_columns = ann_manifest["target_columns"]
    if not isinstance(target_columns, list) or not target_columns:
        raise ValueError(
            f"Annotation manifest {ann_manifest_path}.target_columns must be a "
            f"non-empty list of column name strings, "
            f"got {type(target_columns).__name__} {target_columns!r}"
        )
    # Must equal target_schema list exactly (same order, same elements)
    if target_columns != target_schema:
        raise ValueError(
            f"Annotation manifest {ann_manifest_path}.target_columns ordering "
            f"does not match target_schema.\n"
            f"  target_columns (from annotation manifest): {target_columns}\n"
            f"  target_schema   (from {target_schema_path}):        {target_schema}\n"
            f"The ordered list must be identical."
        )
    # Must exist in annotation data columns
    missing_target_cols = [c for c in target_columns if c not in ann_df.columns]
    if missing_target_cols:
        raise ValueError(
            f"Annotation data {ann_data_path} is missing {len(missing_target_cols)} "
            f"target columns: {missing_target_cols}. "
            f"Expected by annotation manifest target_columns. "
            f"Available columns: {ann_df.columns}"
        )
    # The annotation data column order must equal target_columns order as a
    # contiguous subsequence (no interleaved non-target columns).
    data_cols = list(ann_df.columns)
    try:
        start_idx = data_cols.index(target_columns[0])
        subsequence = data_cols[start_idx:start_idx + len(target_columns)]
    except ValueError:
        subsequence = []
    if subsequence != target_columns:
        raise ValueError(
            f"Annotation data {ann_data_path} column order mismatch: "
            f"target_columns {target_columns} must appear as a contiguous "
            f"subsequence in the physical column order. "
            f"Data columns: {data_cols}"
        )

    # Validate true/false representation values
    allowed_true_vals = {True, 1, "True", "true", "1"}
    allowed_false_vals = {False, 0, "False", "false", "0"}

    # --- ID mapping ---
    mapping_path: Optional[Path] = None
    mapping_sha256: str = ""
    canonical_id_to_ann_row: Dict[int, int] = {}

    mapping_info = ann_manifest.get("id_mapping", {})
    if mapping_info == "identity":
        # Identity: annotation ID column IS the canonical spectrum_id
        ann_ids_raw = ann_df[ann_id_col].to_list()
        ann_ids = [int(x) for x in ann_ids_raw]
        if len(ann_ids) != len(set(ann_ids)):
            count = len(ann_ids) - len(set(ann_ids))
            raise ValueError(
                f"Annotation data {ann_data_path} has {count} duplicate "
                f"annotation IDs in column {ann_id_col!r} (identity mapping). "
                f"One-to-one ID mapping requires unique annotation IDs."
            )
        for i, cid in enumerate(ann_ids):
            canonical_id_to_ann_row[cid] = i
    elif isinstance(mapping_info, dict):
        mapping_path_str = mapping_info.get("path", "")
        mapping_sha256 = mapping_info.get("sha256", "")
        if not mapping_path_str:
            raise ValueError(
                f"Annotation manifest {ann_manifest_path} has id_mapping dict "
                f"but missing 'path' key."
            )
        # Resolve mapping path relative to annotation manifest parent
        mapping_path = Path(mapping_path_str)
        if not mapping_path.is_absolute():
            mapping_path = (ann_manifest_path.parent / mapping_path).resolve()
        if not mapping_path.exists():
            raise FileNotFoundError(
                f"Annotation ID mapping file not found: {mapping_path} "
                f"(declared in {ann_manifest_path})"
            )

        # Require and verify mapping SHA-256 (removed optional guard)
        if not mapping_sha256:
            raise ValueError(
                f"Annotation manifest {ann_manifest_path} id_mapping dict "
                f"is missing required 'sha256' key. "
                f"Explicit mapping requires a sha256 checksum."
            )
        observed_map_sha = _sha256_of_file(mapping_path)
        _assert_sha256(
            "annotation ID mapping file",
            observed_map_sha, mapping_sha256, mapping_path,
        )

        mapping_df = pl.read_parquet(mapping_path)
        required_mapping_cols = {"canonical_id", "annotation_id"}
        if not required_mapping_cols.issubset(set(mapping_df.columns)):
            raise ValueError(
                f"Annotation mapping file {mapping_path} must have columns "
                f"{sorted(required_mapping_cols)}. "
                f"Found: {mapping_df.columns}"
            )

        # Check for nulls
        if mapping_df["canonical_id"].null_count() > 0:
            raise ValueError(
                f"Annotation mapping file {mapping_path} has null values in "
                f"'canonical_id' column."
            )
        if mapping_df["annotation_id"].null_count() > 0:
            raise ValueError(
                f"Annotation mapping file {mapping_path} has null values in "
                f"'annotation_id' column."
            )

        canonical_ids_int = [int(x) for x in mapping_df["canonical_id"].to_list()]
        annotation_ids_raw = mapping_df["annotation_id"].to_list()

        # Check duplicate canonical_ids
        if len(canonical_ids_int) != len(set(canonical_ids_int)):
            seen = set()
            dupes = {x for x in canonical_ids_int if x in seen or (seen.add(x), False)[1]}
            raise ValueError(
                f"Annotation mapping {mapping_path} has {len(dupes)} duplicate "
                f"canonical IDs: {list(dupes)[:5]}. One-to-one mapping required."
            )

        # Check duplicate annotation_ids (many-to-one forbidden)
        if len(annotation_ids_raw) != len(set(annotation_ids_raw)):
            seen_ann = set()
            ann_dupes = {x for x in annotation_ids_raw if x in seen_ann or (seen_ann.add(x), False)[1]}
            raise ValueError(
                f"Annotation mapping {mapping_path} has {len(ann_dupes)} duplicate "
                f"annotation IDs: {list(ann_dupes)[:5]}. "
                f"Many-to-one mapping from canonical to annotation IDs is not permitted."
            )

        # Build canonical_id → annotation row index mapping
        # First build annotation_id → row index from the annotation dataframe
        ann_ids_raw = ann_df[ann_id_col].to_list()
        ann_id_strs = [str(x) for x in ann_ids_raw]
        ann_id_to_row_idx: Dict[str, int] = {}
        for i, aid in enumerate(ann_id_strs):
            if aid in ann_id_to_row_idx:
                raise ValueError(
                    f"Duplicate annotation ID {aid!r} in column {ann_id_col!r} "
                    f"of {ann_data_path}. "
                    f"One-to-one ID mapping requires unique annotation IDs."
                )
            ann_id_to_row_idx[aid] = i

        # Now map canonical_id → annotation row index via annotation_id
        for cid, aid_val in zip(canonical_ids_int, annotation_ids_raw):
            aid_str = str(aid_val)
            if aid_str not in ann_id_to_row_idx:
                raise ValueError(
                    f"Canonical ID {cid} maps to annotation ID {aid_val!r} "
                    f"which was not found in annotation data column {ann_id_col!r} "
                    f"of {ann_data_path}. "
                    f"Mapped annotation IDs must exist in the annotation data."
                )
            row_idx = ann_id_to_row_idx[aid_str]
            if int(cid) in canonical_id_to_ann_row:
                raise ValueError(
                    f"Duplicate canonical ID {int(cid)} in mapping file "
                    f"{mapping_path}. Each canonical ID must map to exactly "
                    f"one annotation row."
                )
            canonical_id_to_ann_row[int(cid)] = row_idx
    else:
        raise ValueError(
            f"Annotation manifest {ann_manifest_path} has unrecognised "
            f"id_mapping: {mapping_info!r}. Must be 'identity' or a dict "
            f"with 'path' and 'sha256'."
        )

    # --- Build label matrix for eligible non-test IDs ---
    result: Dict[str, Any] = {
        "ann_manifest_path": ann_manifest_path,
        "ann_data_path": ann_data_path,
        "ann_data_sha256": observed_data_sha,
        "mapping_path": mapping_path,
        "mapping_sha256": mapping_sha256,
        "annotation_id_column": ann_id_col,
        "target_schema": target_schema,
        "target_schema_hash": observed_schema_hash,
        "true_representation": true_rep,
        "false_representation": false_rep,
        "ann_manifest": ann_manifest,
        "canonical_id_to_ann_row": canonical_id_to_ann_row,
    }

    return result


def _build_label_matrix(
    ann_data: Dict[str, Any],
    eligible_ids: List[int],
    min_examples_per_target: int,
    k_folds: int,
) -> np.ndarray:
    """Build a boolean ``(n_eligible, n_classes)`` label matrix from annotation data.

    Validates:
    - Every eligible ID has exactly one mapping to an annotation row.
    - No missing target values.
    - All annotation values are the configured true/false representation.
    - Raw true/false counts per class meet ``min_examples_per_target``.
    - Raw true count per class >= ``k_folds`` (at least one per fold).

    Returns
    -------
    np.ndarray
        ``(n_eligible, n_classes)`` bool array, rows ordered by *eligible_ids*.
    """
    ann_df = pl.read_parquet(ann_data["ann_data_path"])
    ann_id_col = ann_data["annotation_id_column"]
    target_schema = ann_data["target_schema"]
    true_rep = ann_data["true_representation"]
    false_rep = ann_data["false_representation"]

    # Get target columns (strictly from ann_manifest which was validated earlier)
    ann_manifest = ann_data["ann_manifest"]
    target_columns = ann_manifest["target_columns"]

    # Resolve true/false values for comparison
    def _normalize_label(val: Any) -> Optional[bool]:
        if val == true_rep:
            return True
        if val == false_rep:
            return False
        return None

    # Get pre-built canonical ID → annotation row index map
    # (built in _load_and_verify_annotation_source for both identity and explicit modes)
    canonical_id_to_row: Dict[int, int] = ann_data["canonical_id_to_ann_row"]

    n_classes = len(target_schema)
    n_eligible = len(eligible_ids)
    label_matrix = np.zeros((n_eligible, n_classes), dtype=bool)

    missing_canonical: List[int] = []

    for i, cid in enumerate(eligible_ids):
        if cid not in canonical_id_to_row:
            missing_canonical.append(cid)
            continue

        row_idx = canonical_id_to_row[cid]
        row = ann_df.row(row_idx)

        # Use target_columns which was validated to match annotation physical order
        for j, col_name in enumerate(target_columns):
            val = row[ann_df.columns.index(col_name)]
            lbl = _normalize_label(val)
            if lbl is None:
                raise ValueError(
                    f"Annotation value {val!r} for ID {cid}, class {target_schema[j]} "
                    f"in {ann_data['ann_data_path']} does not match configured "
                    f"true_representation {true_rep!r} or "
                    f"false_representation {false_rep!r}. "
                    f"All annotation values must be explicit booleans matching "
                    f"the configured representations."
                )
            if lbl:
                label_matrix[i, j] = True

    if missing_canonical:
        raise ValueError(
            f"{len(missing_canonical)} eligible IDs have no corresponding "
            f"annotation row. Missing IDs example: {missing_canonical[:10]}. "
            f"Annotation data: {ann_data['ann_data_path']}, "
            f"ID column: {ann_id_col!r}. "
            f"Every eligible (non-test) ID must have exactly one annotation row."
        )

    # Per-class raw true/false counts
    errors: list[str] = []
    for j, class_name in enumerate(target_schema):
        true_count = int(np.sum(label_matrix[:, j]))
        false_count = n_eligible - true_count

        if true_count < min_examples_per_target:
            errors.append(
                f"Class {class_name!r}: insufficient raw true labels: "
                f"{true_count} < {min_examples_per_target} (min_examples_per_target). "
                f"False count: {false_count}"
            )
        if false_count < min_examples_per_target:
            errors.append(
                f"Class {class_name!r}: insufficient raw false labels: "
                f"{false_count} < {min_examples_per_target} (min_examples_per_target). "
                f"True count: {true_count}"
            )
        if true_count < k_folds:
            errors.append(
                f"Class {class_name!r}: raw true count {true_count} < k_folds "
                f"({k_folds}). Each fold requires at least one true label per class."
            )

    if errors:
        raise ValueError(
            f"Raw-label feasibility check failed for eligible pool "
            f"({n_eligible} IDs, {k_folds} folds):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    return label_matrix


# ---------------------------------------------------------------------------
# Deterministic iterative multilabel stratification
# ---------------------------------------------------------------------------


def _iterative_multilabel_partition(
    label_matrix: np.ndarray,
    ids: List[int],
    partition_sizes: List[int],
    seed: int,
) -> List[List[int]]:
    """Deterministic iterative multilabel partition with specified sizes.

    Like ``_iterative_multilabel_split`` but creates a single multi-way
    partition of the specified ID counts instead of train/val pairs per fold.

    Algorithm: rarest remaining label first, partition by label-demand/capacity,
    seed-derived canonical tie rank, capacity distribution for unlabeled rows.

    Parameters
    ----------
    label_matrix:
        ``(n_ids, n_classes)`` bool array.
    ids:
        Canonical-sorted IDs matching rows of *label_matrix*.
    partition_sizes:
        Desired size of each output partition (must sum to ``len(ids)``).
    seed:
        Deterministic seed.

    Returns
    -------
    list of ID lists, one per partition in the order of *partition_sizes*.
    """
    import random as _random

    rng = _random.Random(seed)
    n = len(ids)

    if sum(partition_sizes) != n:
        raise ValueError(
            f"partition_sizes sum ({sum(partition_sizes)}) must equal "
            f"number of IDs ({n}). "
            f"sizes={partition_sizes}"
        )
    for i, sz in enumerate(partition_sizes):
        if sz < 1:
            raise ValueError(
                f"Partition {i} has invalid size {sz}. "
                f"All partition sizes must be >= 1. "
                f"sizes={partition_sizes}"
            )

    n_partitions = len(partition_sizes)

    # Shuffle index order deterministically for tie-breaking
    all_indices = list(range(n))
    rng.shuffle(all_indices)
    rank = {idx: pos for pos, idx in enumerate(all_indices)}

    partition_indices: List[List[int]] = [[] for _ in range(n_partitions)]
    current_sizes = [0] * n_partitions
    remaining = set(range(n))

    while remaining:
        remaining_list = list(remaining)
        remaining_labels = label_matrix[list(remaining)]
        has_any_label = np.any(remaining_labels, axis=1)

        if not np.any(has_any_label):
            # Distribute unlabeled rows by fill order
            for idx in sorted(remaining_list, key=lambda x: rank[x]):
                candidates = [
                    p for p in range(n_partitions)
                    if current_sizes[p] < partition_sizes[p]
                ]
                if not candidates:
                    best = min(range(n_partitions), key=lambda p: current_sizes[p])
                else:
                    best = min(candidates, key=lambda p: (current_sizes[p], rank[idx]))
                partition_indices[best].append(idx)
                current_sizes[best] += 1
            break

        # Rarest remaining label
        col_true_counts = np.sum(remaining_labels, axis=0)
        active = np.where(col_true_counts > 0)[0]
        if len(active) == 0:
            break
        rarest_col = int(active[np.argmin(col_true_counts[active])])

        candidates_for_label = [
            idx for idx in remaining_list if label_matrix[idx, rarest_col]
        ]
        candidates_for_label.sort(key=lambda x: rank[x])

        for idx in candidates_for_label:
            total_label_count = np.sum(label_matrix[:, rarest_col])
            ideals = np.array([
                total_label_count * (partition_sizes[p] / n)
                for p in range(n_partitions)
            ])
            current_label_counts = np.array([
                int(np.sum(label_matrix[partition_indices[p], rarest_col]))
                for p in range(n_partitions)
            ])
            deficit = ideals - current_label_counts

            candidates = [
                p for p in range(n_partitions)
                if current_sizes[p] < partition_sizes[p]
            ]
            if not candidates:
                candidates = list(range(n_partitions))

            best = max(candidates, key=lambda p: (deficit[p], -rank[idx]))
            partition_indices[best].append(idx)
            current_sizes[best] += 1
            remaining.discard(idx)

    return [[ids[i] for i in sorted(pi)] for pi in partition_indices]


# LEGACY Stage D iterative multilabel CV splitter; retained temporarily and planned for removal.
def _iterative_multilabel_split(
    label_matrix: np.ndarray,
    ids: List[int],
    n_folds: int,
    seed: int,
) -> List[Tuple[List[int], List[int]]]:
    """Deterministic iterative multilabel stratified split.

    Algorithm: rarest remaining label first → partition by label-demand/capacity
    → seed-derived canonical tie rank.  Unlabeled rows (all columns False) are
    distributed last by capacity.

    Parameters
    ----------
    label_matrix:
        ``(n_ids, n_classes)`` bool array.
    ids:
        Canonical-sorted IDs matching rows of *label_matrix*.
    n_folds:
        Number of folds.
    seed:
        Outer random seed.

    Returns
    -------
    list of (train_ids, val_ids) tuples, one per fold.
    """
    import random as _random

    rng = _random.Random(seed)
    n = len(ids)

    # Validate nonempty partitions
    if n < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} folds from {n} eligible IDs. "
            f"Need at least {n_folds} IDs."
        )

    # Compute ideal fold sizes
    base_size = n // n_folds
    remainder = n % n_folds
    target_sizes = [base_size + (1 if i < remainder else 0) for i in range(n_folds)]

    # Shuffle index order deterministically for tie-breaking
    all_indices = list(range(n))
    rng.shuffle(all_indices)
    # Create a canonical rank: position in shuffled order
    rank = {idx: pos for pos, idx in enumerate(all_indices)}

    # Track assignment
    fold_indices: List[List[int]] = [[] for _ in range(n_folds)]
    current_sizes = [0] * n_folds

    # Multi-label iterative stratification
    remaining = set(range(n))

    while remaining:
        # If all remaining rows have no True labels, distribute by capacity
        remaining_list = list(remaining)
        remaining_labels = label_matrix[list(remaining)]
        has_any_label = np.any(remaining_labels, axis=1)
        if not np.any(has_any_label):
            # Distribute remaining unlabeled rows by fill order
            for idx in sorted(remaining_list, key=lambda x: rank[x]):
                # Find fold with smallest current size (tie-break by rank order)
                candidates = [
                    f for f in range(n_folds)
                    if current_sizes[f] < target_sizes[f]
                ]
                if not candidates:
                    # Fill any fold if target reached
                    best_fold = min(range(n_folds), key=lambda f: current_sizes[f])
                else:
                    best_fold = min(candidates, key=lambda f: (current_sizes[f], rank[idx]))
                fold_indices[best_fold].append(idx)
                current_sizes[best_fold] += 1
            break

        # Find the rarest remaining label (column with fewest True among remaining)
        col_true_counts = np.sum(remaining_labels, axis=0)
        # Only consider labels that still have at least one True in remaining
        active = np.where(col_true_counts > 0)[0]
        if len(active) == 0:
            break
        rarest_col = int(active[np.argmin(col_true_counts[active])])

        # Get all remaining indices with True for rarest label
        candidates_for_label = [
            idx for idx in remaining_list if label_matrix[idx, rarest_col]
        ]

        # Sort by rank for deterministic tie-breaking
        candidates_for_label.sort(key=lambda x: rank[x])

        for idx in candidates_for_label:
            # Find fold with largest capacity gap for this label
            # (demand = does this fold currently have fewer of this label than ideal)
            ideal_per_fold = np.sum(label_matrix[:, rarest_col]) / n_folds
            current_label_counts = np.array([
                int(np.sum(label_matrix[fold_indices[f], rarest_col]))
                for f in range(n_folds)
            ])
            deficit = ideal_per_fold - current_label_counts

            # Prefer folds with remaining capacity
            candidates = [
                f for f in range(n_folds)
                if current_sizes[f] < target_sizes[f]
            ]
            if not candidates:
                candidates = list(range(n_folds))

            # Select fold with largest deficit, tie-break by rank
            best_fold = max(candidates, key=lambda f: (deficit[f], -rank[idx]))
            fold_indices[best_fold].append(idx)
            current_sizes[best_fold] += 1
            remaining.discard(idx)

    # Build train/val pairs: for each fold, val = fold's indices, train = all others
    result: List[Tuple[List[int], List[int]]] = []
    for f in range(n_folds):
        val_indices = fold_indices[f]
        train_indices = sorted(set(range(n)) - set(val_indices))
        val_ids = [ids[i] for i in sorted(val_indices)]
        train_ids = [ids[i] for i in sorted(train_indices)]
        result.append((train_ids, val_ids))

    return result


# LEGACY Stage D inner multilabel CV splitter; retained temporarily and planned for removal.
def _compute_inner_split(
    outer_train_ids: List[int],
    label_matrix: np.ndarray,
    eligible_ids: List[int],
    inner_fraction: float,
    fold_id: int,
    inner_seed: int,
) -> Tuple[List[int], List[int], int]:
    """Deterministic inner split from ``outer_train_ids`` only.

    Derives a reproducible integer seed as the unsigned 32-bit value of
    ``SHA256("inner-v1|<inner_seed>|<fold_id>")`` per the plan.
    Uses the same iterative multilabel stratification for 2 splits
    (train = fold-0, validation = fold-1).

    Returns
    -------
    tuple (inner_train_ids, inner_validation_ids, derived_seed)
    """
    seed_input = f"inner-v1|{inner_seed}|{fold_id}"
    hash_bytes = hashlib.sha256(seed_input.encode()).digest()
    derived_seed = int.from_bytes(hash_bytes, "big")  # Full 256 bits for seed

    # Build label submatrix for outer_train_ids
    id_to_pos = {cid: i for i, cid in enumerate(eligible_ids)}
    train_positions = [id_to_pos[cid] for cid in outer_train_ids]
    sub_matrix = label_matrix[train_positions]

    # Compute proportional inner split sizes from inner_fraction
    n_outer_train = len(outer_train_ids)
    if n_outer_train < 2:
        raise ValueError(
            f"Fold {fold_id}: outer_train has only {n_outer_train} IDs, "
            f"need at least 2 for a meaningful inner split "
            f"(inner_validation_fraction={inner_fraction})."
        )
    n_inner_validation = max(1, min(n_outer_train - 1, int(n_outer_train * inner_fraction + 0.5)))
    n_inner_train = n_outer_train - n_inner_validation

    partitions = _iterative_multilabel_partition(
        label_matrix=sub_matrix,
        ids=outer_train_ids,
        partition_sizes=[n_inner_train, n_inner_validation],
        seed=derived_seed,
    )
    train_ids, val_ids = partitions[0], partitions[1]

    # Verify the split covers all outer_train_ids
    union = set(train_ids) | set(val_ids)
    if union != set(outer_train_ids):
        raise ValueError(
            f"Inner split for fold {fold_id} does not cover all outer_train_ids: "
            f"got {len(union)}/{len(outer_train_ids)}"
        )

    return train_ids, val_ids, derived_seed


# ---------------------------------------------------------------------------
# Strict artifact deserializers
# ---------------------------------------------------------------------------


def _acquire_reader_lock(path: Path) -> Any:
    """Acquire a Linux advisory shared ``fcntl.flock`` on *path*.

    Returns the file handle (must be kept alive while reading).  On non-Linux
    platforms the lock is silently skipped.
    """
    try:
        import fcntl
        fh = open(path, "rb")
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        return fh
    except (ImportError, OSError):
        return None


def _release_reader_lock(fh: Any) -> None:
    """Release the reader lock and close the file handle."""
    if fh is not None:
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


def _strict_deserialize_from_dict(
    data: Dict[str, Any],
    expected_version: str,
    artifact_name: str,
    cls: type,
    exclude_digest_keys: set,
) -> Any:
    """Strictly deserialize a manifest from an in-memory dict (no file I/O).

    Same validation as ``_strict_deserialize`` but without file locking or JSON parsing.
    Used for in-memory round-trip verification before staging.
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"{artifact_name}: root must be a JSON object, "
            f"got {type(data).__name__}."
        )

    actual = data.get("schema_version", "")
    if actual != expected_version:
        raise ValueError(
            f"{artifact_name} has schema_version {actual!r}, "
            f"expected {expected_version!r}."
        )

    valid_keys = set(cls.__dataclass_fields__.keys()) if hasattr(cls, "__dataclass_fields__") else set()
    data_keys = set(data.keys())
    unknown_keys = data_keys - valid_keys
    if unknown_keys:
        raise ValueError(
            f"{artifact_name} has unknown key(s): "
            f"{sorted(unknown_keys)}. "
            f"Valid keys: {repr(list(valid_keys))}."
        )

    cs = data.pop("content_sha256", "")
    if not cs or not _SHA256_HEX_RE.match(cs):
        raise ValueError(
            f"{artifact_name} content_sha256 is missing or invalid: "
            f"got {cs!r}. Must be a non-empty 64-character lowercase hex string."
        )
    computed = _content_sha256(data, exclude_keys=exclude_digest_keys)
    if cs != computed:
        raise ValueError(
            f"{artifact_name} content_sha256 mismatch: "
            f"stored={cs}, computed={computed}."
        )
    data["content_sha256"] = cs

    try:
        return cls(**data)
    except Exception as exc:
        raise ValueError(
            f"Failed to construct {cls.__name__} from {artifact_name}: {exc}"
        ) from exc


def _strict_deserialize(
    path: Path,
    expected_version: str,
    artifact_name: str,
    cls: type,
    exclude_digest_keys: set,
) -> Any:
    """Strictly deserialize a JSON artifact with advisory reader lock.

    Steps:
    1. Acquire advisory shared ``fcntl.flock``.
    2. Load JSON; require the root to be a JSON object.
    3. Assert ``schema_version`` matches *expected_version*.
    4. Verify the set of top-level keys is exactly the dataclass field set.
    5. Recompute and verify ``content_sha256`` (excluding generated fields).
    6. Construct and return the dataclass.

    Raises ``ValueError`` with artifact path, expected/observed key details,
    and checksum context on any failure.
    """
    fh = _acquire_reader_lock(path)
    try:
        raw = path.read_text()
        data = json.loads(raw)
    except Exception as exc:
        _release_reader_lock(fh)
        raise ValueError(
            f"{artifact_name} at {path}: failed to parse JSON: {exc}"
        ) from exc

    try:
        instance = _strict_deserialize_from_dict(
            data, expected_version, artifact_name, cls, exclude_digest_keys,
        )
    except Exception:
        _release_reader_lock(fh)
        raise

    _release_reader_lock(fh)
    return instance


def deserialize_parent_manifest(path: Path) -> ParentManifest:
    """Load and verify a parent manifest from JSON (strict, locked)."""
    return _strict_deserialize(
        path, MANIFEST_SCHEMA_VERSION, "Parent manifest",
        ParentManifest, {"content_sha256", "created_at"},
    )


def deserialize_fold_manifest(path: Path) -> FoldManifest:
    """Load and verify a fold manifest from JSON (strict, locked)."""
    return _strict_deserialize(
        path, MANIFEST_SCHEMA_VERSION_FOLD, "Fold manifest",
        FoldManifest, {"content_sha256", "created_at"},
    )


def deserialize_child_manifest(path: Path) -> ChildInputManifest:
    """Load and verify a child input manifest from JSON (strict, locked)."""
    return _strict_deserialize(
        path, MANIFEST_SCHEMA_VERSION_CHILD, "Child manifest",
        ChildInputManifest, {"content_sha256"},
    )


def deserialize_annotation_lock_manifest(path: Path) -> AnnotationLockManifest:
    """Load and verify an annotation lock manifest from JSON (strict, locked)."""
    return _strict_deserialize(
        path, MANIFEST_SCHEMA_VERSION_LOCK, "Annotation lock manifest",
        AnnotationLockManifest, {"content_sha256", "locked_at"},
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _write_json_atomic(obj: Any, path: Path) -> None:
    """Write *obj* to *path* atomically via temp-file + fsync + os.replace.

    Writes canonical UTF-8 JSON to a uniquely named sibling temporary file,
    flushes and ``os.fsync``s the file descriptor, performs ``os.replace``
    over the target path, then fsyncs the containing directory.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        data = json.dumps(obj, indent=2, default=str, sort_keys=True) + "\n"
        # Write to temp file
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        # Atomically replace target
        os.replace(str(tmp_path), str(path))
        # Fsync containing directory
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        logger.info("Atomically wrote %s", path)
    except Exception:
        # Clean up temp file on failure
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# Staging / atomic publication helpers
# ---------------------------------------------------------------------------


def _create_staging_root(output_dir: Path) -> Tuple[Path, str]:
    """Create a uniquely named sibling staging directory for atomic publication.

    Returns ``(staging_root, token)`` where *token* is a random hex string
    used in the directory name.
    """
    import secrets
    token = secrets.token_hex(16)
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging_root = parent / f".tmp_{output_dir.name}_{token}"
    staging_root.mkdir(parents=True, exist_ok=True)
    return staging_root, token


def _fsync_tree(root: Path) -> None:
    """Recursively fsync all files and directories under *root*."""
    for dirpath_str, dirnames, filenames in os.walk(str(root)):
        dirpath = Path(dirpath_str)
        for fn in filenames:
            fp = dirpath / fn
            if fp.is_file():
                try:
                    with open(fp, "rb") as fh:
                        os.fsync(fh.fileno())
                except Exception:
                    pass
        try:
            fd = os.open(str(dirpath), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except Exception:
            pass


def _publish_staged(staging_root: Path, output_dir: Path) -> None:
    """Atomically rename *staging_root* to *output_dir*.

    Requires *output_dir* to not exist (hard error).  Fsyncs the parent
    directory after the rename.
    """
    if output_dir.exists():
        raise FileExistsError(
            f"Cannot publish to {output_dir}: path already exists. "
            f"Remove it manually or choose a different output_dir."
        )
    os.replace(str(staging_root), str(output_dir))
    # Fsync parent directory
    parent_fd = os.open(str(output_dir.parent), os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def _rollback_staging(staging_root: Path) -> None:
    """Remove the staging directory (confined to the generated staging root)."""
    if staging_root.exists():
        shutil.rmtree(staging_root, ignore_errors=True)
        logger.warning("Rolled back staging directory: %s", staging_root)


def _fold_manifest_to_dict(m: FoldManifest) -> Dict[str, Any]:
    """Convert FoldManifest to JSON-safe dict."""
    return {
        "schema_version": m.schema_version,
        "config_hash": m.config_hash,
        "target_schema_hash": m.target_schema_hash,
        "fold_id": m.fold_id,
        "outer_train_ids": m.outer_train_ids,
        "outer_validation_ids": m.outer_validation_ids,
        "immutable_test_ids": m.immutable_test_ids,
        "outer_splitter": m.outer_splitter,
        "outer_seed": m.outer_seed,
        "source_split_checksum": m.source_split_checksum,
        "inner_train_ids": m.inner_train_ids,
        "inner_validation_ids": m.inner_validation_ids,
        "inner_splitter": m.inner_splitter,
        "inner_validation_fraction": m.inner_validation_fraction,
        "inner_derived_seed": m.inner_derived_seed,
        "pretrain_source_manifest_path": m.pretrain_source_manifest_path,
        "pretrain_source_raw_checksum": m.pretrain_source_raw_checksum,
        "pretrain_source_id_column": m.pretrain_source_id_column,
        "pretrain_selected_id_hash": m.pretrain_selected_id_hash,
        "head_pretrain_source_manifest_path": m.head_pretrain_source_manifest_path,
        "head_pretrain_source_raw_checksum": m.head_pretrain_source_raw_checksum,
        "head_pretrain_source_id_column": m.head_pretrain_source_id_column,
        "head_pretrain_selected_id_hash": m.head_pretrain_selected_id_hash,
        "finetune_source_manifest_path": m.finetune_source_manifest_path,
        "finetune_source_raw_checksum": m.finetune_source_raw_checksum,
        "finetune_source_id_column": m.finetune_source_id_column,
        "finetune_selected_id_hash": m.finetune_selected_id_hash,
        "annotation_manifest_path": m.annotation_manifest_path,
        "annotation_data_sha256": m.annotation_data_sha256,
        "annotation_mapping_sha256": m.annotation_mapping_sha256,
        "annotation_id_column": m.annotation_id_column,
        "annotation_target_schema_hash": m.annotation_target_schema_hash,
        "annotation_mapped_non_test_id_hash": m.annotation_mapped_non_test_id_hash,
        "pretrain_output_dir": m.pretrain_output_dir,
        "head_pretrain_output_dir": m.head_pretrain_output_dir,
        "finetune_output_dir": m.finetune_output_dir,
        "permitted_checkpoint_lineage": m.permitted_checkpoint_lineage,
        "created_at": m.created_at,
        "content_sha256": m.content_sha256,
    }


def _child_input_manifest_to_dict(m: ChildInputManifest) -> Dict[str, Any]:
    """Convert ChildInputManifest to JSON-safe dict."""
    return {
        "schema_version": m.schema_version,
        "raw_source_path": m.raw_source_path,
        "raw_source_checksum": m.raw_source_checksum,
        "id_column": m.id_column,
        "allowed_outer_train_ids": m.allowed_outer_train_ids,
        "fit_ids": m.fit_ids,
        "monitor_ids": m.monitor_ids,
        "content_sha256": m.content_sha256,
    }


def _parent_manifest_to_dict(pm: ParentManifest, fold_digests: List[Dict[str, Any]],
                               ann_lock: Dict[str, Any]) -> Dict[str, Any]:
    """Convert ParentManifest + fold digests + annotation lock info to JSON-safe dict."""
    return {
        "schema_version": pm.schema_version,
        "config_hash": pm.config_hash,
        "target_schema_path": pm.target_schema_path,
        "target_schema_hash": pm.target_schema_hash,
        "mode": pm.mode,
        "output_dir": pm.output_dir,
        "finetuned_positive_threshold": pm.finetuned_positive_threshold,
        "tabpfn_positive_threshold": pm.tabpfn_positive_threshold,
        "k_folds": pm.k_folds,
        "outer_splitting_method": pm.outer_splitting_method,
        "outer_seed": pm.outer_seed,
        "inner_splitting_method": pm.inner_splitting_method,
        "inner_validation_fraction": pm.inner_validation_fraction,
        "inner_seed": pm.inner_seed,
        "eligible_pool_size": pm.eligible_pool_size,
        "original_train_size": pm.original_train_size,
        "original_validation_size": pm.original_validation_size,
        "original_test_size": pm.original_test_size,
        "source_split_checksum": pm.source_split_checksum,
        "total_folds": pm.total_folds,
        "folds": fold_digests,
        "annotation_label_source": ann_lock,
        "created_at": pm.created_at,
        "content_sha256": pm.content_sha256,
    }


def _annotation_lock_to_dict(m: AnnotationLockManifest) -> Dict[str, Any]:
    """Convert AnnotationLockManifest to JSON-safe dict."""
    return {
        "schema_version": m.schema_version,
        "locked_at": m.locked_at,
        "annotation_label_source_manifest_path": m.annotation_label_source_manifest_path,
        "annotation_label_source_manifest_sha256": m.annotation_label_source_manifest_sha256,
        "target_schema_hash": m.target_schema_hash,
        "annotation_id_column": m.annotation_id_column,
        "eligible_non_test_id_hash": m.eligible_non_test_id_hash,
        "original_source_split_checksum": m.original_source_split_checksum,
        "parent_config_hash": m.parent_config_hash,
        "content_sha256": m.content_sha256,
    }


# ---------------------------------------------------------------------------
# Output overlap verification (transitive)
# ---------------------------------------------------------------------------


def _verify_output_overlap_transitive(
    config: PretrainedEncoderEnsembleConfig,
    output_dir: Path,
) -> None:
    """Verify that output_dir does not contain/overlap any resolved input path.

    Uses component-safe containment (``Path.parts``), not string prefix matching.
    Covers all direct input paths: annotation source manifest, target schema,
    split manifest, configs, source manifests, and checkpoint paths.
    Raises ``ValueError`` on any overlap with full path context.
    """
    from src.configs.pretrained_encoder_ensemble import (
        _component_safe_overlap, _resolved_legacy_path, get_input_paths,
    )

    out = output_dir.resolve()

    # Active input paths (all resolved Stage-D paths)
    input_paths = get_input_paths(config)

    # Legacy paths anchored to repo root
    input_paths.extend([
        _resolved_legacy_path("logs/ensemble"),
        _resolved_legacy_path("configs/ensemble"),
    ])

    errors = _component_safe_overlap(out, input_paths)
    if errors:
        raise ValueError(
            "Transitive output overlap check failed:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )


# ---------------------------------------------------------------------------
# Main entry point — build all manifests
# ---------------------------------------------------------------------------


# LEGACY Stage D manifest orchestration; retained temporarily and planned for removal.
def build_all_manifests(
    config: PretrainedEncoderEnsembleConfig,
) -> Dict[str, Any]:
    """Phase 1: Build the deterministic outer/inner fold manifest.

    Parameters
    ----------
    config:
        The validated top-level ensemble config (``mode='full_cross_validation'``).

    Returns
    -------
    dict
        Summary ``{fold_id: {fold_manifest_path, ...}}`` for record-keeping.
    """
    from datetime import datetime, timezone

    logger.info("=" * 60)
    logger.info("Phase 1: Building deterministic outer/inner fold manifests")
    logger.info("=" * 60)

    if config.mode != "full_cross_validation":
        raise ValueError(
            f"build_all_manifests requires mode='full_cross_validation', "
            f"got {config.mode!r}. Use single_checkpoint mode for direct paths."
        )

    cv = config.full_cross_validation
    assert cv is not None  # validated by __post_init__
    output_dir = Path(config.output_dir).resolve()

    # ------------------------------------------------------------------
    # 1. Load and verify annotation-label source (loads target schema too)
    # ------------------------------------------------------------------
    logger.info("Loading and verifying annotation-label source ...")
    ann_data = _load_and_verify_annotation_source(config)
    target_schema: List[str] = ann_data["target_schema"]
    target_schema_hash = ann_data["target_schema_hash"]

    # ------------------------------------------------------------------
    # 2. Load original split manifest, verify disjoint sets
    # ------------------------------------------------------------------
    logger.info("Loading original split manifest from %s ...",
                 cv.source_split_manifest_path)
    split_manifest = _load_and_verify_split_manifest(Path(cv.source_split_manifest_path))
    train_ids = split_manifest["train_ids"]
    val_ids = split_manifest["validation_ids"]
    test_ids = split_manifest["test_ids"]

    eligible_pool = _sorted_unique(train_ids + val_ids)
    logger.info(
        "Original split: train=%d, val=%d, test=%d, eligible_pool=%d",
        len(train_ids), len(val_ids), len(test_ids), len(eligible_pool),
    )

    source_split_checksum = _sha256_of_file(Path(cv.source_split_manifest_path))

    # ------------------------------------------------------------------
    # 3. Load and verify the three child source manifests (asserts SHA-256)
    # ------------------------------------------------------------------
    logger.info("Loading and verifying pretrain source manifest ...")
    pretrain_src = _load_and_verify_source_manifest(Path(cv.pretrain_source_manifest_path))
    logger.info("Loading and verifying head_pretrain source manifest ...")
    head_pretrain_src = _load_and_verify_source_manifest(Path(cv.head_pretrain_source_manifest_path))
    logger.info("Loading and verifying finetune source manifest ...")
    finetune_src = _load_and_verify_source_manifest(Path(cv.finetune_source_manifest_path))

    # Verify eligible-pool IDs exist in each source (fail on missing)
    for label, src in [
        ("pretrain", pretrain_src),
        ("head_pretrain", head_pretrain_src),
        ("finetune", finetune_src),
    ]:
        src_path = Path(src["source_path"])
        src_ids = _load_source_ids(src_path, src["id_column"])
        src_id_set = set(src_ids)
        missing = [eid for eid in eligible_pool if eid not in src_id_set]
        if missing:
            raise ValueError(
                f"[{label} source] {len(missing)} eligible IDs not found in "
                f"source {src_path}. "
                f"All eligible pool IDs must exist in every child source. "
                f"Missing example IDs: {missing[:10]}"
            )

    # ------------------------------------------------------------------
    # 4. Build label matrix and validate raw-label feasibility
    # ------------------------------------------------------------------
    logger.info("Building label matrix and checking raw-label feasibility ...")
    label_matrix = _build_label_matrix(
        ann_data=ann_data,
        eligible_ids=eligible_pool,
        min_examples_per_target=config.tabpfn.min_examples_per_target,
        k_folds=cv.k_folds,
    )
    logger.info(
        "Label matrix: (%d, %d), true counts per class: %s",
        label_matrix.shape[0], label_matrix.shape[1],
        [int(np.sum(label_matrix[:, j])) for j in range(label_matrix.shape[1])],
    )

    # ------------------------------------------------------------------
    # 5. Transitive output overlap check
    # ------------------------------------------------------------------
    logger.info("Verifying output path does not overlap inputs ...")
    _verify_output_overlap_transitive(config, output_dir)

    # ------------------------------------------------------------------
    # 6. Create outer folds via deterministic multilabel stratification
    # ------------------------------------------------------------------
    k_folds = cv.k_folds
    outer_seed = cv.outer_seed

    logger.info("Creating %d outer folds with multilabel stratification, seed=%d ...",
                 k_folds, outer_seed)
    outer_folds = _iterative_multilabel_split(
        label_matrix=label_matrix,
        ids=eligible_pool,
        n_folds=k_folds,
        seed=outer_seed,
    )

    # Verify partition properties
    all_val_ids: List[int] = []
    test_set = set(test_ids)
    for f, (outer_train, outer_val) in enumerate(outer_folds):
        # Nonempty
        if not outer_val:
            raise ValueError(f"Fold {f} has empty outer_validation set.")
        if not outer_train:
            raise ValueError(f"Fold {f} has empty outer_train set.")

        # Disjoint
        if set(outer_train) & set(outer_val):
            raise ValueError(f"Fold {f}: outer_train and outer_validation overlap.")

        # No test IDs
        if set(outer_train) & test_set:
            raise ValueError(
                f"Fold {f}: test IDs found in outer_train. "
                f"Test must be excluded from all fold partitions."
            )
        if set(outer_val) & test_set:
            raise ValueError(
                f"Fold {f}: test IDs found in outer_validation. "
                f"Test must be excluded from all fold partitions."
            )
        all_val_ids.extend(outer_val)

        # Per-class label presence in outer_validation
        id_to_pos = {cid: i for i, cid in enumerate(eligible_pool)}
        val_pos = [id_to_pos[cid] for cid in outer_val]
        val_labels = label_matrix[val_pos]
        for j, class_name in enumerate(target_schema):
            if np.sum(val_labels[:, j]) < 1:
                raise ValueError(
                    f"Fold {f}, class {class_name!r}: outer_validation has zero "
                    f"true labels. Every fold must have at least one true label "
                    f"per class in the outer validation set."
                )

    # Coverage
    all_val_set = set(all_val_ids)
    if all_val_set != set(eligible_pool):
        missing = set(eligible_pool) - all_val_set
        extra = all_val_set - set(eligible_pool)
        msgs = []
        if missing:
            msgs.append(f"{len(missing)} eligible IDs not assigned to any fold")
        if extra:
            msgs.append(f"{len(extra)} extra IDs assigned but not in eligible pool")
        raise ValueError("Outer folds do not partition eligible pool: " + "; ".join(msgs))

    # Complements: every eligible ID must appear in exactly one outer_val set
    if len(all_val_ids) != len(all_val_set):
        raise ValueError(
            f"Duplicate validation IDs across folds: {len(all_val_ids)} total "
            f"vs {len(all_val_set)} unique. Each ID must be in exactly one fold."
        )

    logger.info(
        "Outer folds: %d folds, %d eligible IDs, each fold has ≥1 true label/class.",
        k_folds, len(eligible_pool),
    )

    # ------------------------------------------------------------------
    # 7. Build all artifacts in memory (no disk writes yet)
    # ------------------------------------------------------------------
    created_at = datetime.now(timezone.utc).isoformat()
    config_hash = config.get_config_hash()
    config_hash_short = config_hash[:16]

    # Pre-compute annotation non-test ID hash
    annotation_non_test_hash = _sha256_of_int_list(eligible_pool)

    # Pre-compute source-level selected ID hashes (same for all folds = eligible_pool)
    pretrain_selected_id_hash = _sha256_of_int_list(eligible_pool)
    head_pretrain_selected_id_hash = _sha256_of_int_list(eligible_pool)
    finetune_selected_id_hash = _sha256_of_int_list(eligible_pool)

    # Resolve annotation source paths
    ann_manifest_path = ann_data["ann_manifest_path"]
    ann_data_sha256 = ann_data["ann_data_sha256"]
    ann_mapping_sha256 = ann_data["mapping_sha256"]
    ann_id_column = ann_data["annotation_id_column"]

    results: Dict[str, Any] = {}
    fold_digests: List[Dict[str, Any]] = []

    # In-memory artifact storage: (relative_path_str, dict_data)
    staging_files: List[Tuple[str, Dict[str, Any]]] = []

    for fold_id, (outer_train_ids, outer_val_ids) in enumerate(outer_folds):
        # Inner split from outer_train_ids only
        inner_train, inner_val, inner_derived_seed = _compute_inner_split(
            outer_train_ids=outer_train_ids,
            label_matrix=label_matrix,
            eligible_ids=eligible_pool,
            inner_fraction=cv.inner_validation_fraction,
            fold_id=fold_id,
            inner_seed=cv.inner_seed,
        )

        # Derive output dirs
        fold_rel = f"folds/fold_{fold_id}"
        pretrain_out = str(output_dir / fold_rel / "pretrain")
        head_pretrain_out = str(output_dir / fold_rel / "head_pretrain")
        finetune_out = str(output_dir / fold_rel / "finetune")

        # Build fold manifest
        fm = FoldManifest(
            config_hash=config_hash,
            target_schema_hash=target_schema_hash,
            fold_id=fold_id,
            outer_train_ids=outer_train_ids,
            outer_validation_ids=outer_val_ids,
            immutable_test_ids=test_ids,
            outer_splitter="multilabel_stratified",
            outer_seed=outer_seed,
            source_split_checksum=source_split_checksum,
            inner_train_ids=inner_train,
            inner_validation_ids=inner_val,
            inner_splitter="multilabel_stratified",
            inner_validation_fraction=cv.inner_validation_fraction,
            inner_derived_seed=inner_derived_seed,
            pretrain_source_manifest_path=cv.pretrain_source_manifest_path,
            pretrain_source_raw_checksum=pretrain_src["source_sha256"],
            pretrain_source_id_column=pretrain_src["id_column"],
            pretrain_selected_id_hash=pretrain_selected_id_hash,
            head_pretrain_source_manifest_path=cv.head_pretrain_source_manifest_path,
            head_pretrain_source_raw_checksum=head_pretrain_src["source_sha256"],
            head_pretrain_source_id_column=head_pretrain_src["id_column"],
            head_pretrain_selected_id_hash=head_pretrain_selected_id_hash,
            finetune_source_manifest_path=cv.finetune_source_manifest_path,
            finetune_source_raw_checksum=finetune_src["source_sha256"],
            finetune_source_id_column=finetune_src["id_column"],
            finetune_selected_id_hash=finetune_selected_id_hash,
            annotation_manifest_path=str(ann_manifest_path.resolve()),
            annotation_data_sha256=ann_data_sha256,
            annotation_mapping_sha256=ann_mapping_sha256,
            annotation_id_column=ann_id_column,
            annotation_target_schema_hash=target_schema_hash,
            annotation_mapped_non_test_id_hash=annotation_non_test_hash,
            pretrain_output_dir=pretrain_out,
            head_pretrain_output_dir=head_pretrain_out,
            finetune_output_dir=finetune_out,
            permitted_checkpoint_lineage=[
                f"fold_{fold_id}/pretrain",
                f"fold_{fold_id}/head_pretrain",
                f"fold_{fold_id}/finetune",
            ],
            created_at=created_at,
        )

        # Compute content_sha256 (excluding content_sha256 and created_at)
        fm_dict = _fold_manifest_to_dict(fm)
        fm.content_sha256 = _content_sha256(fm_dict, exclude_keys={"content_sha256", "created_at"})
        fm_dict["content_sha256"] = fm.content_sha256

        # Strict round-trip verification in memory
        fm_roundtripped = _strict_deserialize_from_dict(
            dict(fm_dict), MANIFEST_SCHEMA_VERSION_FOLD,
            f"Fold manifest fold_{fold_id}", FoldManifest,
            {"content_sha256", "created_at"},
        )
        assert fm_roundtripped.content_sha256 == fm.content_sha256, (
            f"Fold manifest in-memory round-trip checksum mismatch for fold {fold_id}"
        )

        fold_manifest_rel = f"{fold_rel}/fold_manifest.json"
        staging_files.append((fold_manifest_rel, fm_dict))

        # Build child input manifests in memory
        for child_label, src_manifest in [
            ("pretrain", pretrain_src),
            ("head_pretrain", head_pretrain_src),
            ("finetune", finetune_src),
        ]:
            ci = ChildInputManifest(
                raw_source_path=src_manifest["source_path"],
                raw_source_checksum=src_manifest["source_sha256"],
                id_column=src_manifest["id_column"],
                allowed_outer_train_ids=outer_train_ids,
                fit_ids=inner_train,
                monitor_ids=inner_val,
            )
            ci_dict = _child_input_manifest_to_dict(ci)
            ci.content_sha256 = _content_sha256(ci_dict, exclude_keys={"content_sha256"})
            ci_dict["content_sha256"] = ci.content_sha256

            # In-memory round-trip
            ci_rt = _strict_deserialize_from_dict(
                dict(ci_dict), MANIFEST_SCHEMA_VERSION_CHILD,
                f"Child manifest {child_label} fold_{fold_id}", ChildInputManifest,
                {"content_sha256"},
            )
            assert ci_rt.content_sha256 == ci.content_sha256, (
                f"Child manifest in-memory round-trip mismatch for {child_label} fold {fold_id}"
            )

            child_rel = f"{fold_rel}/inputs/{child_label}_source.json"
            staging_files.append((child_rel, ci_dict))

        fold_digests.append({
            "fold_id": fold_id,
            "fold_manifest_path": f"folds/{fold_rel}/fold_manifest.json",
            "content_sha256": fm.content_sha256,
        })

        results[f"fold_{fold_id}"] = {
            "fold_manifest": f"folds/{fold_rel}/fold_manifest.json",
            "pretrain_input": f"folds/{fold_rel}/inputs/pretrain_source.json",
            "head_pretrain_input": f"folds/{fold_rel}/inputs/head_pretrain_source.json",
            "finetune_input": f"folds/{fold_rel}/inputs/finetune_source.json",
            "outer_train_count": len(outer_train_ids),
            "outer_validation_count": len(outer_val_ids),
            "inner_train_count": len(inner_train),
            "inner_validation_count": len(inner_val),
        }
        logger.info(
            "Fold %d: outer_train=%d outer_val=%d inner_train=%d inner_val=%d",
            fold_id, len(outer_train_ids), len(outer_val_ids),
            len(inner_train), len(inner_val),
        )

    # Build AnnotationLockManifest in memory FIRST so its digest can be
    # included in the parent manifest for the parent → lock digest chain.
    alm = AnnotationLockManifest(
        locked_at=created_at,
        annotation_label_source_manifest_path=str(ann_manifest_path.resolve()),
        annotation_label_source_manifest_sha256=config.annotation_label_source.manifest_sha256,
        target_schema_hash=target_schema_hash,
        annotation_id_column=ann_id_column,
        eligible_non_test_id_hash=annotation_non_test_hash,
        original_source_split_checksum=source_split_checksum,
        parent_config_hash=config_hash,
    )
    alm_dict = _annotation_lock_to_dict(alm)
    alm_cs = _content_sha256(alm_dict, exclude_keys={"content_sha256", "locked_at"})
    alm_dict["content_sha256"] = alm_cs

    # In-memory round-trip
    alm_rt = _strict_deserialize_from_dict(
        dict(alm_dict), MANIFEST_SCHEMA_VERSION_LOCK,
        "Annotation lock manifest", AnnotationLockManifest,
        {"content_sha256", "locked_at"},
    )
    assert alm_rt.content_sha256 == alm_cs, (
        "Annotation lock manifest in-memory round-trip checksum mismatch"
    )

    ann_lock_info = {
        "manifest_path": str(ann_manifest_path.resolve()),
        "data_sha256": ann_data_sha256,
        "mapping_sha256": ann_mapping_sha256,
        "id_column": ann_id_column,
        "content_sha256": alm_cs,  # parent → lock digest chain
    }

    # Build ParentManifest in memory
    pm = ParentManifest(
        config_hash=config_hash,
        target_schema_path=str(Path(config.target_schema_path).resolve()),
        target_schema_hash=target_schema_hash,
        mode=config.mode,
        output_dir=str(output_dir),
        finetuned_positive_threshold=config.finetuned_positive_threshold,
        tabpfn_positive_threshold=config.tabpfn_positive_threshold,
        k_folds=k_folds,
        outer_splitting_method="multilabel_stratified",
        outer_seed=outer_seed,
        inner_splitting_method="multilabel_stratified",
        inner_validation_fraction=cv.inner_validation_fraction,
        inner_seed=cv.inner_seed,
        eligible_pool_size=len(eligible_pool),
        original_train_size=len(train_ids),
        original_validation_size=len(val_ids),
        original_test_size=len(test_ids),
        source_split_checksum=source_split_checksum,
        total_folds=k_folds,
        created_at=created_at,
    )
    pm_dict = _parent_manifest_to_dict(pm, fold_digests, ann_lock_info)
    pm_cs = _content_sha256(pm_dict, exclude_keys={"content_sha256", "created_at"})
    pm_dict["content_sha256"] = pm_cs

    # In-memory round-trip for parent
    pm_rt = _strict_deserialize_from_dict(
        dict(pm_dict), MANIFEST_SCHEMA_VERSION,
        "Parent manifest", ParentManifest,
        {"content_sha256", "created_at"},
    )
    assert pm_rt.content_sha256 == pm_cs, (
        "Parent manifest in-memory round-trip checksum mismatch"
    )

    staging_files.append(("manifests/parent_manifest.json", pm_dict))
    staging_files.append(("manifests/annotation_label_source.lock.json", alm_dict))

    # ------------------------------------------------------------------
    # 8. Stage all artifacts under a sibling temporary directory
    # ------------------------------------------------------------------
    logger.info("Staging %d artifacts under temporary directory ...", len(staging_files))
    staging_root, staging_token = _create_staging_root(output_dir)
    try:
        for rel_path_str, artifact_data in staging_files:
            abs_path = staging_root / rel_path_str
            _write_json_atomic(artifact_data, abs_path)

        # Fsync the entire staged tree
        logger.info("Fsyncing staged tree ...")
        _fsync_tree(staging_root)

        # ------------------------------------------------------------------
        # 9. Atomically publish staged root to final output_dir
        # ------------------------------------------------------------------
        logger.info("Publishing %s -> %s ...", staging_root, output_dir)
        _publish_staged(staging_root, output_dir)
    except Exception:
        # Rollback: remove only the generated staging root
        _rollback_staging(staging_root)
        raise

    logger.info("=" * 60)
    logger.info(
        "Phase 1 complete: %d fold manifests published to %s",
        k_folds, output_dir,
    )
    logger.info("=" * 60)

    return results


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run Phase 1 from the command line (strict mode).

    Usage::

        python -m src.training.pretrained_encoder_ensemble_manifests \\
            --config /absolute/path/to/verified-config.yaml
    """
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Phase 1: Build deterministic outer/inner fold manifests "
        "for the pretrained-encoder TabPFN ensemble stage.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the pretrained_encoder_ensemble YAML config (strict mode).",
    )
    args = parser.parse_args()

    # Load config in strict mode
    from src.configs.definitions import load_yaml_to_dataclass

    config = load_yaml_to_dataclass(
        args.config, PretrainedEncoderEnsembleConfig, strict=True,
    )
    logger.info("Config loaded (strict) from %s (mode=%s)", args.config, config.mode)

    # Build manifests (validates mode internally)
    results = build_all_manifests(config=config)

    # Print summary
    output_dir = Path(config.output_dir).resolve()
    print("\nPhase 1 manifest build summary:")
    print(f"  Output dir: {output_dir}")
    print(f"  Folds: {len(results)}")
    for fold_key, info in sorted(results.items()):
        print(
            f"    {fold_key}: outer_train={info['outer_train_count']}, "
            f"outer_val={info['outer_validation_count']}, "
            f"inner_train={info['inner_train_count']}, "
            f"inner_val={info['inner_validation_count']}"
        )
    print(f"  Parent manifest: {output_dir / 'manifests' / 'parent_manifest.json'}")
    print(f"  Annotation lock: {output_dir / 'manifests' / 'annotation_label_source.lock.json'}")


if __name__ == "__main__":
    main()
