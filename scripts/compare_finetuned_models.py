#!/usr/bin/env python
"""Strict, YAML-configured ensemble of finetuned prediction logs.

The command intentionally uses the base split's ``base_inchikey`` as its only
cross-run identity.  Local ``spectrum_id`` and ``mol_label`` values are used
only to map each run's predictions to that stable key.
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

from src.data.run_dir_manager import resolve_split_dir_from_saved_configs

SPLITS = ("val", "test")
POOLINGS = ("mean", "median")
_SAFE_NAME_RE = re.compile(r"[^\w\-]")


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
    allowed = {"version", "threshold", "inner_pooling", "outer_pooling", "weight_by_val_f1", "output", "models"}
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
    output = Path(_string(top["output"], "output"))
    if not output.is_absolute():
        output = (path.parent / output).resolve()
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
            pred = (path.parent / pred).resolve()
        override = entry.get("inner_pooling")
        if override is not None and override not in POOLINGS:
            raise ValueError(f"models[{index}].inner_pooling must be one of {POOLINGS} or null, got {override!r}.")
        models.append(ModelConfig(name, pred, override))
    return EnsembleConfig(version, output, tuple(models), float(threshold), inner, outer, weighted)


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


def _load_base_mappings(split_dir: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}_base.parquet"
        df = pl.read_parquet(path)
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
    missing: list[str] = []
    for cls, column_name in zip(classes, names):
        if f"prob_{column_name}" not in df.columns:
            missing.append(f"prob_{column_name}")
        if not (f"valid_{column_name}" in df.columns):
            missing.append(f"valid_{column_name}")
        if not (f"target_{column_name}" in df.columns or f"label_{column_name}" in df.columns):
            missing.append(f"target_{column_name} or label_{column_name}")
    if missing:
        raise ValueError(f"Prediction file {path} is missing required class columns {missing}; available={df.columns}.")
    return classes


def _to_long(df: pl.DataFrame, classes: list[str], manifest: dict[str, Any] | None, path: Path, split: str, mapping: dict[str, dict[str, str]], inner_pooling: str) -> pl.DataFrame:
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
    for cls in classes:
        column_name = _safe_class_name(cls) if manifest is not None else cls
        label = f"target_{column_name}" if f"target_{column_name}" in df.columns else f"label_{column_name}"
        part = joined.select(
            pl.col("base_inchikey").cast(pl.String),
            pl.col(f"prob_{column_name}").cast(pl.Float64).alias("score"),
            pl.col(label).cast(pl.Int8).alias("label"),
            pl.col(f"valid_{column_name}").cast(pl.Boolean).alias("valid"),
        ).with_columns(pl.lit(split).alias("split"), pl.lit(cls).alias("class"))
        frames.append(part)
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


def load_model(name: str, cfg: ModelConfig, global_inner: str, split_dir: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    model_dir = cfg.predictions
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model {name!r} predictions directory does not exist: {model_dir}")
    provenance = _load_json(model_dir / "configs_used.json", f"Model {name!r} configs_used.json")
    split = resolve_split_dir_from_saved_configs(provenance.get("data_config"), provenance.get("training_config"))
    if split != split_dir:
        raise ValueError(f"Models use different split directories: {name}: {split}; expected shared directory: {split_dir}.")
    mapping = _load_base_mappings(split_dir)
    model_section = provenance.get("model_config")
    classifier = model_section.get("classifier") if isinstance(model_section, dict) else None
    classifier_type = classifier.get("classifier_type") if isinstance(classifier, dict) else None
    if classifier_type not in (None, "mlp", "tabpfn"):
        raise ValueError(f"Model {name!r} uses unsupported classifier_type={classifier_type!r}; only 'mlp' and independent-binary 'tabpfn' are supported.")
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
        long_parts.append(_to_long(df, canonical_classes, manifest, files[split], split, mapping[split], inner))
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
    out: dict[str, Any] = {"n_samples": int(len(y)), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1, "threshold": threshold}
    return out


def _atomic_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(tmp, path)


def run(config: EnsembleConfig) -> dict[str, Any]:
    resolved: dict[str, Path] = {}
    for model in config.models:
        provenance = _load_json(model.predictions / "configs_used.json", f"Model {model.name!r} configs_used.json")
        resolved[model.name] = resolve_split_dir_from_saved_configs(provenance.get("data_config"), provenance.get("training_config"))
    unique = set(resolved.values())
    if len(unique) != 1:
        details = "\n".join(f"  {name}: {path}" for name, path in resolved.items())
        raise ValueError(f"Models use different split directories; all runs must use exactly one shared directory:\n{details}")
    split_dir = next(iter(unique))
    models: dict[str, pl.DataFrame] = {}
    metadata: dict[str, Any] = {"split_dir": str(split_dir), "models": {}}
    for model in config.models:
        models[model.name], model_meta = load_model(model.name, model, config.inner_pooling, split_dir)
        metadata["models"][model.name] = {"predictions": str(model.predictions), **model_meta}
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
            (val_metrics if split == "val" else test_metrics)[name] = {c: _metrics(sub.filter(pl.col("class") == c), "score", config.threshold) for c in classes}
    ens_df = aligned.with_columns(pl.Series("score", aggregate))
    ensemble_metrics: dict[str, Any] = {split: {c: _metrics(ens_df.filter((pl.col("split") == split) & (pl.col("class") == c)), "score", config.threshold) for c in classes} for split in SPLITS}
    weights: dict[str, dict[str, float]] = {}
    weighted_df: pl.DataFrame | None = None
    if config.weight_by_val_f1:
        if config.outer_pooling != "mean":
            raise ValueError("weight_by_val_f1 is allowed only when outer_pooling='mean'.")
        for cls in classes:
            raw = {name: float(val_metrics[name][cls]["f1"]) for name in names}
            total = sum(raw.values())
            if total <= 0:
                raise ValueError(f"All validation F1 weights are zero for class {cls!r}: {raw}.")
            weights[cls] = {name: value / total for name, value in raw.items()}
        weighted_values = []
        for row in aligned.iter_rows(named=True):
            if row["split"] != "test":
                weighted_values.append(None)
                continue
            cls_weights = weights[row["class"]]
            weighted_values.append(sum(row[f"score__{name}"] * cls_weights[name] for name in names))
        weighted_df = aligned.with_columns(pl.Series("score", weighted_values, dtype=pl.Float64))
        ensemble_metrics["test_weighted"] = {c: _metrics(weighted_df.filter((pl.col("split") == "test") & (pl.col("class") == c)), "score", config.threshold) for c in classes}
    output_rows: list[pl.DataFrame] = []
    for name in names:
        output_rows.append(models[name].with_columns(pl.lit(name).alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    output_rows.append(ens_df.select("split", "base_inchikey", "class", "score", "label", "valid").with_columns(pl.lit("ensemble").alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    if weighted_df is not None:
        output_rows.append(weighted_df.filter(pl.col("split") == "test").select("split", "base_inchikey", "class", "score", "label", "valid").with_columns(pl.lit("ensemble_weighted_test").alias("source"), (pl.col("score") >= config.threshold).cast(pl.Int8).alias("prediction")))
    canonical = pl.concat(output_rows).select("source", "split", "base_inchikey", "class", "score", "label", "valid", "prediction")
    report = {"version": config.version, "threshold": config.threshold, "inner_pooling": config.inner_pooling, "outer_pooling": config.outer_pooling, "weight_by_val_f1": config.weight_by_val_f1, "classes": classes, "models": names, "metrics": {"models": {name: {"val": val_metrics[name], "test": test_metrics[name]} for name in names}, "ensemble": ensemble_metrics}, "weights": weights}
    metadata.update({"threshold": config.threshold, "inner_pooling": config.inner_pooling, "outer_pooling": config.outer_pooling, "weight_by_val_f1": config.weight_by_val_f1, "classes": classes, "weights": weights})
    return {"report": report, "canonical": canonical, "metadata": metadata}


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensemble two or more finetuned MLP or independent-binary TabPFN prediction logs.")
    parser.add_argument("--config", type=Path, required=True, help="YAML ensemble configuration.")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    companion = config.output.with_suffix(".predictions.parquet")
    metrics_path = config.output.with_suffix(".metrics.json")
    metadata_path = config.output.with_suffix(".metadata.json")
    existing = [p for p in (config.output, companion, metrics_path, metadata_path) if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite ensemble outputs: {[str(p) for p in existing]}. Choose a new output path.")
    result = run(config)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    result["canonical"].write_parquet(companion.with_name(companion.name + ".tmp"))
    os.replace(companion.with_name(companion.name + ".tmp"), companion)
    _atomic_json(metrics_path, result["report"]["metrics"])
    _atomic_json(metadata_path, result["metadata"])
    _atomic_json(config.output, result["report"])
    print(f"Wrote ensemble report to {config.output}\nWrote canonical predictions to {companion}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, FileExistsError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
