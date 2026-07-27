#!/usr/bin/env python
"""Strict, YAML-configured ensemble of finetuned prediction logs.

The command intentionally uses the base split's ``base_inchikey`` as its only
cross-run identity.  Local ``spectrum_id`` and ``mol_label`` values are used
only to map each run's predictions to that stable key.

Paths inside the YAML configuration are resolved relative to the project root,
identified by the ``pixi.toml`` next to this repository, rather than relative
to the configuration file or the process working directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from src.data.run_dir_manager import (
    get_complete_bitbirch_split_cache_candidates,
    get_target_dir_name,
    resolve_split_dir_from_saved_configs,
)

SPLITS = ("val", "test")
POOLINGS = ("mean", "median")
# Keep comparison loading aligned with the classifier backend registry.  None is
# retained for legacy prediction directories that predate the classifier field.
SUPPORTED_CLASSIFIER_TYPES = ("mlp", "xgboost", "random_forest", "tabpfn", "tabicl", "tabfm")
_RESERVED_METRIC_KEYS = frozenset({"macro", "global"})
_SAFE_NAME_RE = re.compile(r"[^\w\-]")


def _find_project_root() -> Path:
    """Find the repository root without depending on the process CWD."""
    script_path = Path(__file__).resolve()
    for candidate in (script_path.parent, *script_path.parents):
        if (candidate / "pixi.toml").is_file():
            return candidate
    raise RuntimeError(f"Could not find project root containing pixi.toml from {script_path}.")


PROJECT_ROOT = _find_project_root()


@dataclass(frozen=True)
class ModelConfig:
    name: str
    predictions: Path
    inner_pooling: str | None = None


@dataclass(frozen=True)
class EnsembleConfig:
    version: int
    output: Path
    models: tuple[ModelConfig, ...]
    threshold: float = 0.5
    inner_pooling: str = "mean"
    outer_pooling: str = "mean"
    weight_by_val_f1: bool = False
    overwrite: bool = False


def _strict_dict(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}: {value!r}.")
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} must be a non-empty string, got {value!r}.")
    return value


def load_config(path: Path) -> EnsembleConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Ensemble config does not exist: {path}")
    raw = yaml.safe_load(path.read_text())
    top = _strict_dict(raw, f"Ensemble config {path}")
    allowed = {"version", "threshold", "inner_pooling", "outer_pooling", "weight_by_val_f1", "overwrite", "output", "models"}
    unknown = sorted(set(top) - allowed)
    if unknown:
        raise ValueError(f"Unknown ensemble config keys: {unknown}. Allowed keys: {sorted(allowed)}.")
    for key in ("version", "output", "models"):
        if key not in top:
            raise ValueError(f"Ensemble config is missing required key {key!r}; keys={sorted(top)}.")
    version = top["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError(f"Ensemble config version must be integer 1, got {version!r}.")
    threshold = top.get("threshold", 0.5)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
        raise ValueError(f"threshold must be a finite number in [0, 1], got {threshold!r}.")
    inner = top.get("inner_pooling", "mean")
    outer = top.get("outer_pooling", "mean")
    if inner not in POOLINGS or outer not in POOLINGS:
        raise ValueError(f"inner_pooling and outer_pooling must each be one of {POOLINGS}; got inner={inner!r}, outer={outer!r}.")
    weighted = top.get("weight_by_val_f1", False)
    if not isinstance(weighted, bool):
        raise ValueError(f"weight_by_val_f1 must be boolean, got {weighted!r}.")
    overwrite = top.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ValueError(f"overwrite must be boolean, got {overwrite!r}.")
    output = Path(_string(top["output"], "output"))
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    raw_models = top["models"]
    if not isinstance(raw_models, list) or len(raw_models) < 2:
        raise ValueError(f"models must be a list containing at least 2 entries, got {raw_models!r}.")
    models: list[ModelConfig] = []
    names: set[str] = set()
    for index, item in enumerate(raw_models):
        entry = _strict_dict(item, f"models[{index}]")
        unknown_model = sorted(set(entry) - {"name", "predictions", "inner_pooling"})
        if unknown_model:
            raise ValueError(f"Unknown keys in models[{index}]: {unknown_model}. Allowed keys: ['inner_pooling', 'name', 'predictions'].")
        name = _string(entry.get("name"), f"models[{index}].name")
        if name in names:
            raise ValueError(f"Duplicate model name {name!r} in models list.")
        names.add(name)
        pred = Path(_string(entry.get("predictions"), f"models[{index}].predictions"))
        if not pred.is_absolute():
            pred = (PROJECT_ROOT / pred).resolve()
        override = entry.get("inner_pooling")
        if override is not None and override not in POOLINGS:
            raise ValueError(f"models[{index}].inner_pooling must be one of {POOLINGS} or null, got {override!r}.")
        models.append(ModelConfig(name, pred, override))
    return EnsembleConfig(version, output, tuple(models), float(threshold), inner, outer, weighted, overwrite)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is required at {path}, but the file does not exist.")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} at {path} is malformed JSON: {exc}") from exc
    return _strict_dict(value, f"{label} at {path}")


def _safe_class_name(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name)


def _validate_class_names(classes: list[str], source: str) -> list[str]:
    """Reject class names that would collide with aggregate metric records."""
    for class_name in classes:
        if not isinstance(class_name, str) or not class_name:
            raise ValueError(f"Class names in {source} must be non-empty strings; got {class_name!r}.")
        if class_name in _RESERVED_METRIC_KEYS:
            raise ValueError(
                f"Class name {class_name!r} in {source} is reserved for aggregate metric keys "
                f"{sorted(_RESERVED_METRIC_KEYS)}; rename the class before ensembling."
            )
    return classes


def _load_base_mappings(split_dir: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}_base.parquet"
        df = pl.read_parquet(path, columns=["spectrum_id", "mol_label", "base_inchikey"])
        required = {"spectrum_id", "mol_label", "base_inchikey"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Base split {path} is missing required columns {missing}; available={df.columns}.")
        if df.select(pl.any_horizontal(pl.col("spectrum_id").is_null(), pl.col("mol_label").is_null(), pl.col("base_inchikey").is_null()).any()).item():
            raise ValueError(f"Base split {path} contains null spectrum_id, mol_label, or base_inchikey values.")
        rows = df.select(
            pl.col("spectrum_id").cast(pl.String).alias("spectrum_key"),
            pl.col("mol_label").cast(pl.String).alias("mol_key"),
            pl.col("base_inchikey").cast(pl.String),
        )
        if rows.select(pl.col("spectrum_key").is_duplicated().any()).item():
            raise ValueError(f"Base split {path} has duplicate spectrum_id values; mapping is ambiguous.")
        mol_counts = rows.group_by("mol_key").agg(pl.col("base_inchikey").n_unique().alias("n"))
        bad = mol_counts.filter(pl.col("n") != 1)
        if bad.height:
            raise ValueError(f"Base split {path} maps mol_label to multiple base_inchikey values: {bad.head(10).to_dicts()}.")
        result[split] = {
            "spectrum": rows.select("spectrum_key", "base_inchikey").to_dict(as_series=False),
            "molecule": rows.select("mol_key", "base_inchikey").unique().to_dict(as_series=False),
        }
    return result


def _read_predictions_file(path: Path, split: str, single: bool) -> pl.DataFrame:
    df = pl.read_parquet(path)
    if single:
        if "split" not in df.columns:
            raise ValueError(f"Prediction file {path} must contain split; available={df.columns}.")
        df = df.filter(pl.col("split") == split)
    if df.height == 0:
        raise ValueError(f"Prediction file {path} has no rows for split={split!r}.")
    return df


def _manifest_for(model_dir: Path) -> dict[str, Any] | None:
    manifest_path = model_dir / "tabpfn_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = _load_json(manifest_path, "TabPFN manifest")
    if manifest.get("schema") != "tabpfn_independent_binary" or manifest.get("mode") != "independent_binary":
        raise ValueError(f"Unsupported TabPFN manifest {manifest_path}: required schema='tabpfn_independent_binary' and mode='independent_binary', got schema={manifest.get('schema')!r}, mode={manifest.get('mode')!r}.")
    target_order = manifest.get("target_order")
    if not isinstance(target_order, list) or not target_order or any(not isinstance(c, str) or not c for c in target_order):
        raise ValueError(f"TabPFN manifest {manifest_path} target_order must be a non-empty list of strings, got {target_order!r}.")
    if len(set(target_order)) != len(target_order):
        raise ValueError(f"TabPFN manifest {manifest_path} target_order contains duplicates: {target_order!r}.")
    id_col = manifest.get("id_col_name")
    if id_col not in {"spectrum_id", "mol_label"}:
        raise ValueError(f"TabPFN manifest {manifest_path} id_col_name must be 'spectrum_id' or 'mol_label', got {id_col!r}.")
    if "complete" in manifest and manifest["complete"] is not True:
        raise ValueError(f"TabPFN manifest {manifest_path} is not complete: complete={manifest['complete']!r}.")
    if "completion" in manifest and manifest["completion"] != "complete":
        raise ValueError(f"TabPFN manifest {manifest_path} is not complete: completion={manifest['completion']!r}.")
    _validate_class_names(target_order, f"TabPFN manifest {manifest_path} target_order")
    safe = [_safe_class_name(c) for c in target_order]
    if len(set(safe)) != len(safe):
        raise ValueError(f"TabPFN manifest {manifest_path} has sanitizer collisions: {dict(zip(target_order, safe))}.")
    return manifest


def _prediction_classes(df: pl.DataFrame, manifest: dict[str, Any] | None, path: Path) -> list[str]:
    if manifest is not None:
        classes = list(manifest["target_order"])
        names = [_safe_class_name(c) for c in classes]
    else:
        classes = sorted(c[len("prob_"):] for c in df.columns if c.startswith("prob_"))
        names = classes
        if not classes:
            raise ValueError(f"MLP predictions {path} contain no prob_* columns; available={df.columns}.")
    _validate_class_names(classes, f"prediction file {path}")
    missing: list[str] = []
    valid_columns = {f"valid_{column_name}" for column_name in names if f"valid_{column_name}" in df.columns}
    expected_valid_columns = {f"valid_{column_name}" for column_name in names}
    if valid_columns and valid_columns != expected_valid_columns:
        missing_valid = sorted(expected_valid_columns - valid_columns)
        raise ValueError(f"Prediction file {path} has a partial validity mask: present={sorted(valid_columns)}, missing={missing_valid}. Supply all valid_<class> columns or none; canonical possible_targets remains authoritative.")
    for cls, column_name in zip(classes, names):
        if f"prob_{column_name}" not in df.columns:
            missing.append(f"prob_{column_name}")
        if not (f"target_{column_name}" in df.columns or f"label_{column_name}" in df.columns):
            missing.append(f"target_{column_name} or label_{column_name}")
    if missing:
        raise ValueError(f"Prediction file {path} is missing required class columns {missing}; available={df.columns}.")
    return classes


def _load_target_class_order(split_dir: Path, target_dir: Path, class_stats: dict[str, Any] | None) -> list[str]:
    metadata_path = target_dir / "classes.json"
    if not metadata_path.is_file():
        raise ValueError(f"Target directory {target_dir} is missing required class metadata {metadata_path}.")
    metadata = _load_json(metadata_path, "Target class metadata")
    classes = metadata.get("classes")
    if not isinstance(classes, list) or not classes or any(not isinstance(c, str) or not c for c in classes):
        raise ValueError(f"Target class metadata {metadata_path} must contain a non-empty classes list of strings; got {classes!r}.")
    if len(set(classes)) != len(classes):
        raise ValueError(f"Target class metadata {metadata_path} contains duplicate classes: {classes!r}.")
    _validate_class_names(classes, f"target class metadata {metadata_path}")
    if class_stats is not None:
        stats_classes = class_stats.get("class_names")
        if not isinstance(stats_classes, list) or not stats_classes or any(not isinstance(c, str) for c in stats_classes):
            raise ValueError(f"Shared class_stats.json at {split_dir.parent / 'class_stats.json'} has invalid class_names={stats_classes!r}.")
        if classes != stats_classes:
            raise ValueError(f"Target class order mismatch: {metadata_path} classes={classes!r}, shared class_stats.json class_names={stats_classes!r}.")
    return classes


def _target_signature(targets: dict[str, pl.DataFrame], classes: list[str], requested_classes: list[str]) -> tuple:
    """Return a deterministic signature for safe equivalence of target children."""
    indices = [classes.index(cls) for cls in requested_classes]
    rows = []
    for split in ("train", "val", "test"):
        target = targets[split]
        split_rows = []
        for row in target.select("spectrum_id", "mol_label", "possible_targets").iter_rows(named=True):
            values = row["possible_targets"]
            split_rows.append((str(row["spectrum_id"]), str(row["mol_label"]), tuple(bool(values[idx]) for idx in indices)))
        rows.append((split, tuple(sorted(split_rows))))
    return tuple(rows)


def _build_shared_masks(
    split_dir: Path,
    requested_classes: list[str],
    train_annotation: str,
    target_hints: dict[str, Path] | None = None,
) -> tuple[dict[str, dict[str, pl.DataFrame]], Path, list[str]]:
    """Load one authoritative possible_targets mask table for every model.

    Base parquets provide stable molecule identity; target children provide only
    class masks keyed by their local spectrum_id/mol_label.  A target child is
    selected from explicit provenance when available.  Without such provenance,
    multiple candidates are accepted only when their relevant IDs, class order,
    and possible_targets vectors are exactly equivalent.
    """
    stats_path = split_dir.parent / "class_stats.json"
    class_stats = _load_json(stats_path, "Shared class_stats.json") if stats_path.is_file() else None
    children = sorted(p for p in split_dir.iterdir() if p.is_dir())
    candidates: list[tuple[Path, list[str], dict[str, pl.DataFrame], tuple]] = []
    rejected: list[str] = []
    for child in children:
        paths = [child / f"{split}.parquet" for split in ("train", "val", "test")]
        if not all(p.is_file() for p in paths):
            continue
        try:
            target_classes = _load_target_class_order(split_dir, child, class_stats)
            missing_requested = set(requested_classes) - set(target_classes)
            if missing_requested:
                rejected.append(f"{child}: missing requested classes {sorted(missing_requested)}")
                continue
            metadata = _load_json(child / "classes.json", "Target class metadata")
            if metadata.get("train_annotation") != train_annotation:
                rejected.append(f"{child}: train_annotation={metadata.get('train_annotation')!r}, expected={train_annotation!r}")
                continue
            targets = {}
            for split, path in zip(("train", "val", "test"), paths):
                target = pl.read_parquet(path, columns=["spectrum_id", "mol_label", "possible_targets"])
                required = {"spectrum_id", "mol_label", "possible_targets"}
                missing = sorted(required - set(target.columns))
                if missing:
                    raise ValueError(f"Target parquet {path} is missing required columns {missing}; available={target.columns}.")
                if target.height == 0:
                    raise ValueError(f"Target parquet {path} is empty; cannot construct a shared validity mask.")
                if target.select(pl.any_horizontal(pl.col("spectrum_id").is_null(), pl.col("mol_label").is_null()).any()).item():
                    raise ValueError(f"Target parquet {path} contains null spectrum_id or mol_label values.")
                if target.select(pl.col("spectrum_id").cast(pl.String).is_duplicated().any()).item():
                    raise ValueError(f"Target parquet {path} has duplicate spectrum_id values; validity lookup is ambiguous.")
                values = target["possible_targets"].to_list()
                if any(value is None or len(value) != len(target_classes) for value in values):
                    lengths = sorted({len(value) if value is not None else None for value in values})
                    raise ValueError(f"Target parquet {path} has possible_targets vector lengths={lengths}, metadata width={len(target_classes)}.")
                targets[split] = target
            candidates.append((child, target_classes, targets, _target_signature(targets, target_classes, requested_classes)))
        except (FileNotFoundError, ValueError) as exc:
            rejected.append(str(exc))

    if not candidates:
        raise ValueError(f"Could not find a target directory under shared split {split_dir} matching requested classes {requested_classes!r}; rejected={rejected}.")

    selected: list[tuple[Path, list[str], dict[str, pl.DataFrame], tuple]]
    if target_hints:
        hints = {path.resolve() for path in target_hints.values()}
        if len(hints) != 1 or len(target_hints) != len(set(target_hints)):
            details = ", ".join(f"{name}: {path}" for name, path in target_hints.items())
            raise ValueError(f"Models imply different target directories: {details}.")
        hinted = next(iter(hints))
        selected = [candidate for candidate in candidates if candidate[0].resolve() == hinted]
        if not selected:
            raise ValueError(f"Provenance implies target directory {hinted}, but it is not a valid target child under shared split {split_dir}; candidates={[str(c[0]) for c in candidates]}, rejected={rejected}.")
    else:
        # Never choose based on directory iteration order.  Equivalent children
        # are safe because all relevant identity/class-mask data are identical.
        signatures = {(tuple(candidate[1]), candidate[3]) for candidate in candidates}
        if len(signatures) != 1:
            details = [f"{path}: classes={classes!r}" for path, classes, _, _ in candidates]
            raise ValueError(f"Ambiguous target directories under shared split {split_dir}: candidates differ in IDs, class order, or relevant possible_targets vectors: {details}.")
        selected = candidates[:1]

    target_dir, target_classes, targets, _ = selected[0]
    class_indices = {name: index for index, name in enumerate(target_classes)}
    masks: dict[str, dict[str, pl.DataFrame]] = {}
    for split in SPLITS:
        target = targets[split]
        frames = []
        for cls in requested_classes:
            idx = class_indices[cls]
            possible_targets = pl.col("possible_targets")
            mask_value = (
                possible_targets.arr.get(idx)
                if isinstance(target.schema["possible_targets"], pl.Array)
                else possible_targets.list.get(idx)
            )
            frames.append(target.select(
                pl.col("spectrum_id").cast(pl.String).alias("spectrum_key"),
                pl.col("mol_label").cast(pl.String).alias("mol_key"),
                mask_value.cast(pl.Boolean).alias("valid"),
            ).with_columns(pl.lit(cls).alias("class")))
        source = pl.concat(frames)
        if source.select(pl.col("valid").is_null().any()).item():
            raise ValueError(f"Target parquet {target_dir / f'{split}.parquet'} produced null class-specific possible_targets masks.")
        grouped = source.group_by("mol_key", "class").agg(pl.col("valid").n_unique().alias("n_values"))
        inconsistent = grouped.filter(pl.col("n_values") != 1)
        if inconsistent.height:
            raise ValueError(f"Target parquet {target_dir / f'{split}.parquet'} has disagreeing possible_targets within molecules: {inconsistent.head(10).to_dicts()}.")
        molecule = source.group_by("mol_key", "class").agg(pl.col("valid").first()).rename({"mol_key": "source_key"})
        spectrum = source.select("spectrum_key", "class", "valid").rename({"spectrum_key": "source_key"})
        masks[split] = {"spectrum": spectrum, "molecule": molecule}
    return masks, target_dir, target_classes


def _to_long(df: pl.DataFrame, classes: list[str], manifest: dict[str, Any] | None, path: Path, split: str, mapping: dict[str, dict[str, str]], inner_pooling: str, shared_masks: dict[str, pl.DataFrame]) -> pl.DataFrame:
    id_col = manifest["id_col_name"] if manifest is not None else ("spectrum_id" if "spectrum_id" in df.columns else "mol_label" if "mol_label" in df.columns else None)
    if id_col is None:
        raise ValueError(f"Prediction file {path} must contain spectrum_id or mol_label; available={df.columns}.")
    if df.select(pl.col(id_col).is_null().any()).item():
        raise ValueError(f"Prediction file {path} split={split} contains null {id_col} values.")
    source = df.select(pl.col(id_col).cast(pl.String).alias("source_key"))
    if source.select(pl.col("source_key").is_duplicated().any()).item():
        raise ValueError(f"Prediction file {path} split={split} contains duplicate {id_col} values; rows cannot be mapped uniquely.")
    map_key = "spectrum" if id_col == "spectrum_id" else "molecule"
    map_rows = mapping[map_key]
    source_map_column = "spectrum_key" if id_col == "spectrum_id" else "mol_key"
    map_df = pl.DataFrame(map_rows).rename({source_map_column: "source_key"})
    if map_df.select(pl.col("source_key").is_duplicated().any()).item():
        raise ValueError(f"Internal mapping for split={split} has duplicate {map_key} keys.")
    joined = df.with_columns(pl.col(id_col).cast(pl.String).alias("source_key")).join(map_df, on="source_key", how="left")
    if joined.height != df.height or joined.select(pl.col("base_inchikey").is_null().any()).item():
        raise ValueError(f"Prediction file {path} split={split} has unmapped {id_col} values; prediction_rows={df.height}, mapped_rows={joined.filter(pl.col('base_inchikey').is_not_null()).height}.")
    frames: list[pl.DataFrame] = []
    mask_key = "spectrum" if id_col == "spectrum_id" else "molecule"
    mask_table = shared_masks[mask_key]
    if mask_table.group_by("source_key", "class").len().filter(pl.col("len") != 1).height:
        raise ValueError(f"Shared validity mask for split={split} has duplicate source/class keys for id={id_col}.")
    for cls in classes:
        column_name = _safe_class_name(cls) if manifest is not None else cls
        label = f"target_{column_name}" if f"target_{column_name}" in df.columns else f"label_{column_name}"
        supplied_valid_name = f"valid_{column_name}"
        part = joined.select(
            pl.col("source_key"),
            pl.col("base_inchikey").cast(pl.String),
            pl.col(f"prob_{column_name}").cast(pl.Float64).alias("score"),
            pl.col(label).cast(pl.Int8).alias("label"),
            pl.col(supplied_valid_name).cast(pl.Boolean).alias("supplied_valid") if supplied_valid_name in df.columns else pl.lit(None, dtype=pl.Boolean).alias("supplied_valid"),
        ).with_columns(pl.lit(cls).alias("class"))
        part = part.join(mask_table, on=["source_key", "class"], how="left")
        if part.height != df.height or part.select(pl.col("valid").is_null().any()).item():
            mapped = part.filter(pl.col("valid").is_not_null()).height
            raise ValueError(f"Prediction file {path} split={split} has validity-mask coverage failure for class {cls!r}: prediction_rows={df.height}, mask_mapped_rows={mapped}, id={id_col}.")
        if part.select(pl.col("supplied_valid").is_not_null().any()).item():
            if part.filter(pl.col("supplied_valid") != pl.col("valid")).height:
                mismatches = part.filter(pl.col("supplied_valid") != pl.col("valid")).select("source_key", "class", "supplied_valid", "valid").head(10).to_dicts()
                raise ValueError(f"Prediction file {path} supplied valid mask disagrees with shared possible_targets for split={split}, class={cls!r}: {mismatches}.")
        frames.append(part.select("base_inchikey", pl.col("score"), pl.col("label"), pl.col("valid")).with_columns(pl.lit(split).alias("split"), pl.lit(cls).alias("class")))
    long = pl.concat(frames, how="vertical").select("split", "base_inchikey", "class", "score", "label", "valid")
    if long.select(pl.any_horizontal(pl.col("score").is_null(), pl.col("label").is_null(), pl.col("valid").is_null()).any()).item():
        raise ValueError(f"Prediction file {path} contains null score/label/valid values after normalization.")
    invalid_labels = long.filter(~pl.col("label").is_in([0, 1]))
    if invalid_labels.height:
        raise ValueError(f"Prediction file {path} contains non-binary labels after normalization: {invalid_labels.select('label').unique().to_series().to_list()}.")
    invalid_scores = long.filter((pl.col("score") < 0) | (pl.col("score") > 1) | pl.col("score").is_nan())
    if invalid_scores.height:
        raise ValueError(f"Prediction file {path} contains probability scores outside [0, 1] or NaN: rows={invalid_scores.height}.")
    if id_col == "mol_label":
        if long.group_by("base_inchikey", "class").len().filter(pl.col("len") != 1).height:
            raise ValueError(f"Prepooled prediction file {path} produces duplicate molecule/class rows; it must not be pooled again.")
        return long
    # Validate labels and validity before scalar pooling.
    grouped = long.group_by("split", "base_inchikey", "class").agg(pl.col("label").n_unique().alias("labels"), pl.col("valid").n_unique().alias("valids"))
    inconsistent = grouped.filter((pl.col("labels") != 1) | (pl.col("valids") != 1))
    if inconsistent.height:
        raise ValueError(f"Prediction file {path} has disagreeing labels or valid masks within molecules: {inconsistent.head(10).to_dicts()}.")
    score_expr = pl.col("score").mean() if inner_pooling == "mean" else pl.col("score").median()
    return long.group_by("split", "base_inchikey", "class").agg(score_expr.alias("score"), pl.col("label").first(), pl.col("valid").first()).sort("split", "base_inchikey", "class")


def _provenance_target_hint(provenance: dict[str, Any], split_dir: Path) -> Path | None:
    """Extract an explicitly recorded or deterministically named target child."""
    data_config = provenance.get("data_config")
    training_config = provenance.get("training_config")
    if not isinstance(data_config, dict) or not isinstance(training_config, dict):
        return None
    values = [
        data_config.get(key)
        for key in ("target_dir", "target_directory", "annotation_dir", "existing_split_dir", "lmdb_dir")
    ]
    hints: set[Path] = set()
    for value in values:
        if not isinstance(value, str) or not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if path != split_dir and path.parent == split_dir:
            hints.add(path)
    train_annotation = training_config.get("train_annotation")
    if not hints and isinstance(train_annotation, str) and train_annotation:
        # Data preparation names target children deterministically from the
        # saved annotation config.  This identifies all_classes_<hash> without
        # scanning sibling directories or relying on prediction column order.
        from types import SimpleNamespace
        named = (split_dir / get_target_dir_name(train_annotation, SimpleNamespace(**data_config))).resolve()
        if named.is_dir():
            hints.add(named)
    if len(hints) > 1:
        raise ValueError(f"Saved provenance implies multiple target directories under shared split {split_dir}: {sorted(map(str, hints))}.")
    return next(iter(hints), None)


def _prediction_identity_sets(model_dir: Path, provenance: dict[str, Any]) -> dict[str, tuple[str, set[str], Path]]:
    """Read only prediction IDs used to disambiguate historical split caches."""
    manifest = _manifest_for(model_dir)
    if manifest is not None:
        prediction_path = model_dir / "predictions.parquet"
        if not prediction_path.is_file():
            raise FileNotFoundError(f"Prediction provenance at {model_dir} has a manifest but no predictions.parquet: {prediction_path}")
        files = {split: prediction_path for split in SPLITS}
        id_col = manifest["id_col_name"]
    else:
        val_path = model_dir / "val_predictions.parquet"
        test_path = model_dir / "test_predictions.parquet"
        if val_path.is_file() and test_path.is_file():
            files = {"val": val_path, "test": test_path}
        elif (model_dir / "predictions.parquet").is_file():
            files = {split: model_dir / "predictions.parquet" for split in SPLITS}
        else:
            raise FileNotFoundError(
                f"Model prediction IDs cannot be read from {model_dir}; expected val_predictions.parquet and "
                f"test_predictions.parquet (or predictions.parquet)."
            )
        # MLP outputs historically used either spectrum_id or mol_label.
        first_columns = pl.scan_parquet(str(files["val"])).collect_schema().names()
        id_col = "spectrum_id" if "spectrum_id" in first_columns else "mol_label" if "mol_label" in first_columns else None
        if id_col is None:
            raise ValueError(f"Prediction file {files['val']} must contain spectrum_id or mol_label; available={first_columns}.")
    result: dict[str, tuple[str, set[str], Path]] = {}
    for split in SPLITS:
        path = files[split]
        columns = pl.scan_parquet(str(path)).collect_schema().names()
        missing = sorted({id_col} - set(columns))
        if missing:
            raise ValueError(f"Prediction file {path} is missing identity columns {missing}; available={columns}.")
        projected = [id_col]
        single = path.name == "predictions.parquet"
        if single:
            if "split" not in columns:
                raise ValueError(f"Prediction file {path} must contain split to identify {split} rows; available={columns}.")
            projected.append("split")
        frame = pl.read_parquet(path, columns=projected)
        if single:
            frame = frame.filter(pl.col("split") == split)
        if frame.height == 0:
            raise ValueError(f"Prediction file {path} has no rows for split={split!r} while resolving split provenance.")
        if frame.select(pl.col(id_col).is_null().any()).item():
            raise ValueError(f"Prediction file {path} split={split} contains null {id_col} values; cannot compare split identities.")
        if frame.select(pl.col(id_col).cast(pl.String).is_duplicated().any()).item():
            duplicates = frame.filter(pl.col(id_col).cast(pl.String).is_duplicated()).select(id_col).head(10).to_series().to_list()
            raise ValueError(f"Prediction file {path} split={split} contains duplicate {id_col} values: {duplicates}.")
        result[split] = (id_col, set(frame[id_col].cast(pl.String).to_list()), path)
    return result


def _candidate_identity_diagnostics(candidate: Path, identities: dict[str, tuple[str, set[str], Path]]) -> tuple[bool, str]:
    diagnostics: list[str] = []
    matched = True
    for split, (id_col, actual, _) in identities.items():
        path = candidate / f"{split}_base.parquet"
        columns = pl.scan_parquet(str(path)).collect_schema().names() if path.is_file() else []
        if id_col not in columns:
            diagnostics.append(f"{split}: missing base identity column {id_col!r} (available={columns})")
            matched = False
            continue
        base = pl.read_parquet(path, columns=[id_col])
        if base.select(pl.col(id_col).is_null().any()).item():
            diagnostics.append(f"{split}: base contains null {id_col} values")
            matched = False
            continue
        expected = set(base[id_col].cast(pl.String).to_list())
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra or len(expected) != len(actual):
            diagnostics.append(
                f"{split}: prediction_unique_ids={len(actual)}, base_unique_ids={len(expected)}, "
                f"missing_base_ids={len(missing)} sample={missing[:3]}, extra_prediction_ids={len(extra)} sample={extra[:3]}"
            )
            matched = False
        else:
            diagnostics.append(f"{split}: exact {id_col} identity match ({len(actual)} unique IDs)")
    return matched, "; ".join(diagnostics)


def _resolve_comparison_split(name: str, cfg: ModelConfig, provenance: dict[str, Any]) -> Path:
    """Resolve a model split, using prediction identities only for BitBirch ambiguity."""
    data_config = provenance.get("data_config")
    training_config = provenance.get("training_config")
    try:
        return resolve_split_dir_from_saved_configs(data_config, training_config, path_root=PROJECT_ROOT)
    except ValueError as exc:
        if not str(exc).startswith("Ambiguous complete BitBirch split-cache candidates"):
            raise
        candidates = get_complete_bitbirch_split_cache_candidates(
            data_config, training_config, path_root=PROJECT_ROOT
        )
        identities = _prediction_identity_sets(cfg.predictions, provenance)
        matches: list[Path] = []
        diagnostics: list[str] = []
        for candidate in candidates:
            is_match, detail = _candidate_identity_diagnostics(candidate, identities)
            diagnostics.append(f"  {candidate}: {'MATCH' if is_match else 'MISMATCH'}; {detail}")
            if is_match:
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(
                f"Could not uniquely resolve ambiguous BitBirch split cache for model {name!r}; "
                f"prediction identity evidence from {cfg.predictions}:\n" + "\n".join(diagnostics)
            ) from exc
        selected = resolve_split_dir_from_saved_configs(
            data_config,
            training_config,
            path_root=PROJECT_ROOT,
            selected_split_dir=matches[0],
        )
        print(f"[compare-finetuned] model={name} resolved ambiguous BitBirch cache by exact prediction identity: {selected}")
        return selected


def load_model(name: str, cfg: ModelConfig, global_inner: str, split_dir: Path, shared_masks: dict[str, dict[str, pl.DataFrame]]) -> tuple[pl.DataFrame, dict[str, Any]]:
    model_dir = cfg.predictions
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model {name!r} predictions directory does not exist: {model_dir}")
    provenance = _load_json(model_dir / "configs_used.json", f"Model {name!r} configs_used.json")
    mapping = _load_base_mappings(split_dir)
    model_section = provenance.get("model_config")
    classifier = model_section.get("classifier") if isinstance(model_section, dict) else None
    classifier_type = classifier.get("classifier_type") if isinstance(classifier, dict) else None
    if classifier_type is not None and classifier_type not in SUPPORTED_CLASSIFIER_TYPES:
        raise ValueError(
            f"Model {name!r} uses unsupported classifier_type={classifier_type!r}; "
            f"supported values are None (legacy) or {list(SUPPORTED_CLASSIFIER_TYPES)!r}."
        )
    manifest = _manifest_for(model_dir)
    if classifier_type == "tabpfn" and manifest is None:
        raise ValueError(f"Model {name!r} is TabPFN but lacks the required tabpfn_manifest.json; refusing categorical or legacy TabPFN predictions.")
    if manifest is not None:
        if classifier_type == "tabpfn" and isinstance(classifier, dict) and classifier.get("output_mode") not in (None, "independent_binary"):
            raise ValueError(f"Model {name!r} has a TabPFN manifest but configs_used.json declares output_mode={classifier.get('output_mode')!r}, not independent_binary.")
        pred_path = model_dir / "predictions.parquet"
        if not pred_path.is_file():
            raise FileNotFoundError(f"TabPFN model {name!r} has manifest but missing predictions.parquet: {pred_path}")
        files = {s: pred_path for s in SPLITS}
    else:
        val_path, test_path = model_dir / "val_predictions.parquet", model_dir / "test_predictions.parquet"
        if val_path.is_file() and test_path.is_file():
            files = {"val": val_path, "test": test_path}
        elif (model_dir / "predictions.parquet").is_file():
            files = {s: model_dir / "predictions.parquet" for s in SPLITS}
        else:
            raise FileNotFoundError(f"Model {name!r} requires val_predictions.parquet and test_predictions.parquet (or predictions.parquet); directory entries={sorted(p.name for p in model_dir.iterdir())}")
    long_parts: list[pl.DataFrame] = []
    discovered_classes: list[str] | None = None
    inner = cfg.inner_pooling or global_inner
    for split in SPLITS:
        df = _read_predictions_file(files[split], split, files[split].name == "predictions.parquet")
        found = _prediction_classes(df, manifest, files[split])
        if discovered_classes is None:
            discovered_classes = found
        elif set(found) != set(discovered_classes):
            raise ValueError(
                f"Model {name!r} has different class sets between splits: "
                f"first={sorted(discovered_classes)}, {split}={sorted(found)}, "
                f"missing={sorted(set(discovered_classes) - set(found))}, "
                f"extra={sorted(set(found) - set(discovered_classes))}."
            )
        # Prediction columns are looked up by class name, so a manifest's
        # target_order may safely be canonicalized for cross-model alignment.
        canonical_classes = sorted(discovered_classes)
        long_parts.append(_to_long(df, canonical_classes, manifest, files[split], split, mapping[split], inner, shared_masks[split]))
    assert discovered_classes is not None
    classes = sorted(discovered_classes)
    result = pl.concat(long_parts).sort("split", "base_inchikey", "class")
    if result.group_by("split", "base_inchikey", "class").len().filter(pl.col("len") != 1).height:
        raise ValueError(f"Model {name!r} has duplicate normalized split/molecule/class rows.")
    return result, {"split_dir": str(split_dir), "classes": classes, "inner_pooling": inner, "manifest": manifest}


def _keys(df: pl.DataFrame) -> set[tuple[str, str, str]]:
    return {(str(r["split"]), str(r["base_inchikey"]), str(r["class"])) for r in df.select("split", "base_inchikey", "class").iter_rows(named=True)}


def _align(frames: dict[str, pl.DataFrame], classes: list[str]) -> pl.DataFrame:
    names = list(frames)
    expected = _keys(frames[names[0]])
    for name in names[1:]:
        actual = _keys(frames[name])
        if actual != expected:
            raise ValueError(f"Exact ensemble alignment failed for model {name!r}: missing_rows={sorted(expected - actual)[:10]}, extra_rows={sorted(actual - expected)[:10]}, expected_count={len(expected)}, actual_count={len(actual)}.")
    base = frames[names[0]].rename({"score": f"score__{names[0]}", "label": "label", "valid": "valid"})
    for name in names[1:]:
        other = frames[name].select("split", "base_inchikey", "class", pl.col("score").alias(f"score__{name}"), pl.col("label").alias(f"label__{name}"), pl.col("valid").alias(f"valid__{name}"))
        base = base.join(other, on=["split", "base_inchikey", "class"], how="inner")
    for name in names[1:]:
        if base.filter(pl.col("label__" + name) != pl.col("label")).height or base.filter(pl.col("valid__" + name) != pl.col("valid")).height:
            raise ValueError(f"Exact ensemble alignment failed: model {name!r} labels or valid masks differ from the first model.")
    return base


def _metrics(df: pl.DataFrame, score_col: str, threshold: float) -> dict[str, Any]:
    valid = df.filter(pl.col("valid"))
    y = valid["label"].to_numpy().astype(np.int64)
    p = valid[score_col].to_numpy().astype(float)
    pred = p >= threshold
    tp, fp, fn, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    n_valid = int(len(y))
    return {
        "n_samples": n_valid,
        "n_valid": n_valid,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
        "threshold": threshold,
    }


def _aggregate_metrics(per_class: dict[str, dict[str, Any]], threshold: float) -> dict[str, dict[str, Any]]:
    """Add class-count macro and validity-aware micro summaries.

    Class records have already applied each class's validity mask. Therefore
    summing their confusion counts preserves the evaluation population even
    when masks differ between classes.
    """
    _validate_class_names(list(per_class), "per-class metric records")
    classes = list(per_class)
    count_keys = ("tp", "fp", "fn", "tn", "n_samples", "n_valid", "support_positive", "support_negative")
    counts = {key: sum(int(per_class[name][key]) for name in classes) for key in count_keys}

    def rate(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    if classes:
        macro = {
            "precision": sum(float(per_class[name]["precision"]) for name in classes) / len(classes),
            "recall": sum(float(per_class[name]["recall"]) for name in classes) / len(classes),
            "f1": sum(float(per_class[name]["f1"]) for name in classes) / len(classes),
            "fpr": sum(float(per_class[name]["fpr"]) for name in classes) / len(classes),
        }
    else:
        macro = {"precision": None, "recall": None, "f1": None, "fpr": None}
    macro.update(counts)
    macro.update({"threshold": threshold, "n_classes": len(classes)})

    precision = rate(counts["tp"], counts["tp"] + counts["fp"])
    recall = rate(counts["tp"], counts["tp"] + counts["fn"])
    f1 = rate(2 * counts["tp"], 2 * counts["tp"] + counts["fp"] + counts["fn"])
    global_metrics = {
        **counts,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": rate(counts["fp"], counts["fp"] + counts["tn"]),
        "threshold": threshold,
        "n_classes": len(classes),
    }
    return {**per_class, "macro": macro, "global": global_metrics}


def _publish_outputs(config: EnsembleConfig, result: dict[str, Any], paths: tuple[Path, ...]) -> None:
    """Stage every artifact before replacing any output in the publication set."""
    companion, metrics_path, metadata_path = paths[1:]
    staged: list[tuple[Path, Path]] = []
    try:
        companion_tmp = companion.with_name(companion.name + ".tmp")
        result["canonical"].write_parquet(companion_tmp)
        staged.append((companion_tmp, companion))
        for path, value in (
            (metrics_path, result["report"]["metrics"]),
            (metadata_path, result["metadata"]),
            (config.output, result["report"]),
        ):
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
            staged.append((tmp, path))
        for tmp, path in staged:
            os.replace(tmp, path)
    except Exception:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise


def run(config: EnsembleConfig) -> dict[str, Any]:
    resolved: dict[str, Path] = {}
    provenances: dict[str, dict[str, Any]] = {}
    for model in config.models:
        provenance = _load_json(model.predictions / "configs_used.json", f"Model {model.name!r} configs_used.json")
        provenances[model.name] = provenance
        resolved[model.name] = _resolve_comparison_split(model.name, model, provenance)
        print(f"[compare-finetuned] model={model.name} split_dir={resolved[model.name]}")
    unique = set(resolved.values())
    different_split_dirs = len(unique) != 1
    if different_split_dirs:
        details = "\n".join(f"  {name}: {path}" for name, path in resolved.items())
        print(
            "[compare-finetuned] NOTICE: models use different resolved split directories; "
            "split identity is not being treated as equivalent:\n" + details
        )
    split_dir = next(iter(unique))
    first_provenance = _load_json(config.models[0].predictions / "configs_used.json", f"Model {config.models[0].name!r} configs_used.json")
    first_training = first_provenance.get("training_config")
    if not isinstance(first_training, dict):
        raise ValueError(f"Model {config.models[0].name!r} configs_used.json has invalid training_config={first_training!r}.")
    requested_classes = first_training.get("target_classes")
    if not isinstance(requested_classes, list) or not requested_classes or any(not isinstance(cls, str) or not cls for cls in requested_classes):
        raise ValueError(f"Model {config.models[0].name!r} training_config.target_classes must be a non-empty list of class names; got {requested_classes!r}.")
    if len(set(requested_classes)) != len(requested_classes):
        raise ValueError(f"Model {config.models[0].name!r} training_config.target_classes contains duplicates: {requested_classes!r}.")
    train_annotation = first_training.get("train_annotation")
    if not isinstance(train_annotation, str) or not train_annotation:
        raise ValueError(f"Model {config.models[0].name!r} training_config.train_annotation must be a non-empty string; got {train_annotation!r}.")
    model_masks: dict[str, dict[str, dict[str, pl.DataFrame]]] = {}
    model_target_dirs: dict[str, Path] = {}
    model_target_classes: dict[str, list[str]] = {}
    for model in config.models:
        model_split = resolved[model.name]
        hint = _provenance_target_hint(provenances[model.name], model_split)
        try:
            masks, target, target_classes_for_model = _build_shared_masks(
                model_split,
                requested_classes,
                train_annotation,
                {model.name: hint} if hint is not None else None,
            )
        except ValueError as exc:
            if not different_split_dirs:
                raise
            details = "\n".join(f"  {name}: {path}" for name, path in resolved.items())
            raise ValueError(
                "Models use different split directories and could not build per-model "
                f"validity masks; normalized comparison cannot proceed:\n{details}\nCause: {exc}"
            ) from exc
        model_masks[model.name] = masks
        model_target_dirs[model.name] = target
        model_target_classes[model.name] = target_classes_for_model
    target_dir = model_target_dirs[config.models[0].name]
    target_classes = model_target_classes[config.models[0].name]
    models: dict[str, pl.DataFrame] = {}
    metadata: dict[str, Any] = {
        "split_dir": str(split_dir) if not different_split_dirs else None,
        "split_dirs": {name: str(path) for name, path in resolved.items()},
        "different_split_dirs": different_split_dirs,
        "target_dir": str(target_dir),
        "target_classes": target_classes,
        "models": {},
    }
    for model in config.models:
        models[model.name], model_meta = load_model(
            model.name,
            model,
            config.inner_pooling,
            resolved[model.name],
            model_masks[model.name],
        )
        metadata["models"][model.name] = {
            "predictions": str(model.predictions),
            "target_dir": str(model_target_dirs[model.name]),
            "target_classes": model_target_classes[model.name],
            **model_meta,
        }
    names = [m.name for m in config.models]
    model_class_sets = {
        name: set(metadata["models"][name]["classes"])
        for name in names
    }
    expected_classes = model_class_sets[names[0]]
    differing = {
        name: {
            "missing": sorted(expected_classes - classes_for_model),
            "extra": sorted(classes_for_model - expected_classes),
        }
        for name, classes_for_model in model_class_sets.items()
        if classes_for_model != expected_classes
    }
    if differing:
        raise ValueError(
            "Models have different class sets; exact class alignment is required: "
            f"expected={sorted(expected_classes)}, differences={differing}."
        )
    classes = sorted(expected_classes)
    aligned = _align(models, classes)
    score_cols = [f"score__{name}" for name in names]
    matrix = np.column_stack([aligned[c].to_numpy().astype(float) for c in score_cols])
    aggregate = np.median(matrix, axis=1) if config.outer_pooling == "median" else np.mean(matrix, axis=1)
    val_metrics: dict[str, dict[str, Any]] = {name: {} for name in names}
    test_metrics: dict[str, dict[str, Any]] = {name: {} for name in names}
    for name in names:
        for split in SPLITS:
            sub = aligned.filter(pl.col("split") == split).with_columns(pl.col(f"score__{name}").alias("score"))
            per_class = {c: _metrics(sub.filter(pl.col("class") == c), "score", config.threshold) for c in classes}
            (val_metrics if split == "val" else test_metrics)[name] = _aggregate_metrics(per_class, config.threshold)
    ens_df = aligned.with_columns(pl.Series("score", aggregate))
    ensemble_metrics: dict[str, Any] = {
        split: _aggregate_metrics(
            {c: _metrics(ens_df.filter((pl.col("split") == split) & (pl.col("class") == c)), "score", config.threshold) for c in classes},
            config.threshold,
        )
        for split in SPLITS
    }
    weights: dict[str, dict[str, float]] = {}
    weighting_fallback_classes: list[str] = []
    weighted_df: pl.DataFrame | None = None
    if config.weight_by_val_f1:
        if config.outer_pooling != "mean":
            raise ValueError("weight_by_val_f1 is allowed only when outer_pooling='mean'.")
        for cls in classes:
            raw = {name: float(val_metrics[name][cls]["f1"]) for name in names}
            total = sum(raw.values())
            if total == 0.0:
                # Validation F1 supplies no signal for this class, so retain
                # every model's contribution with equal normalized weights.
                weighting_fallback_classes.append(cls)
                equal_weight = 1.0 / len(names)
                weights[cls] = {name: equal_weight for name in names}
            else:
                weights[cls] = {name: value / total for name, value in raw.items()}
        weighted_values = []
        for row in aligned.iter_rows(named=True):
            if row["split"] != "test":
                weighted_values.append(None)
                continue
            cls_weights = weights[row["class"]]
            weighted_values.append(sum(row[f"score__{name}"] * cls_weights[name] for name in names))
        weighted_df = aligned.with_columns(pl.Series("score", weighted_values, dtype=pl.Float64))
        ensemble_metrics["test_weighted"] = _aggregate_metrics(
            {c: _metrics(weighted_df.filter((pl.col("split") == "test") & (pl.col("class") == c)), "score", config.threshold) for c in classes},
            config.threshold,
        )
    output_rows: list[pl.DataFrame] = []
    for name in names:
        output_rows.append(models[name].with_columns(pl.lit(name).alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    output_rows.append(ens_df.select("split", "base_inchikey", "class", "score", "label", "valid").with_columns(pl.lit("ensemble").alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    if weighted_df is not None:
        output_rows.append(weighted_df.filter(pl.col("split") == "test").select("split", "base_inchikey", "class", "score", "label", "valid").with_columns(pl.lit("ensemble_weighted_test").alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    canonical = pl.concat(output_rows).select("source", "split", "base_inchikey", "class", "score", "label", "valid", "prediction")
    metrics = {
        "models": {name: {"val": val_metrics[name], "test": test_metrics[name]} for name in names},
        "ensemble": ensemble_metrics,
        "macro": {
            "models": {name: {"val": val_metrics[name]["macro"], "test": test_metrics[name]["macro"]} for name in names},
            "ensemble": {scope: scope_metrics["macro"] for scope, scope_metrics in ensemble_metrics.items()},
        },
    }
    weighting = {
        "enabled": config.weight_by_val_f1,
        "method": "validation_f1_per_class" if config.weight_by_val_f1 else "none",
        "zero_total_validation_f1_policy": "equal_normalized_weights",
        "zero_total_validation_f1_classes": weighting_fallback_classes,
    }
    report = {"version": config.version, "threshold": config.threshold, "inner_pooling": config.inner_pooling, "outer_pooling": config.outer_pooling, "weight_by_val_f1": config.weight_by_val_f1, "classes": classes, "models": names, "split_dirs": {name: str(path) for name, path in resolved.items()}, "different_split_dirs": different_split_dirs, "metrics": metrics, "weights": weights, "weighting": weighting}
    metadata.update({"threshold": config.threshold, "inner_pooling": config.inner_pooling, "outer_pooling": config.outer_pooling, "weight_by_val_f1": config.weight_by_val_f1, "classes": classes, "weights": weights, "weighting": weighting})
    return {"report": report, "canonical": canonical, "metadata": metadata}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Ensemble finetuned prediction logs from the registered classifier kinds: "
            + ", ".join(SUPPORTED_CLASSIFIER_TYPES)
            + "; TabPFN must use independent-binary output."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML ensemble configuration; relative paths inside it resolve from the project root containing pixi.toml.",
    )
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    companion = config.output.with_suffix(".predictions.parquet")
    metrics_path = config.output.with_suffix(".metrics.json")
    metadata_path = config.output.with_suffix(".metadata.json")
    output_paths = (config.output, companion, metrics_path, metadata_path)
    existing = [p for p in output_paths if p.exists()]
    if existing and not config.overwrite:
        raise FileExistsError(f"Refusing to overwrite ensemble outputs: {[str(p) for p in existing]}. Choose a new output path or set overwrite: true.")
    result = run(config)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    _publish_outputs(config, result, output_paths)
    print(f"Wrote ensemble report to {config.output}\nWrote canonical predictions to {companion}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, FileExistsError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
