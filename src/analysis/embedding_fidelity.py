"""Artifact-only analysis for normal embedding-fidelity phase attempts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, cast

import yaml

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from src.analysis.multiple_seeds import (
    _annotation_path,
    _canonicalize,
    _prediction_files,
    _read_table,
    _validated_split_provenance,
)
from src.experiments.multiple_seeds import validate_attempt
from src.threshold_calibration import calibrate_threshold

FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def fidelity_phase_map(manifest_path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(manifest_path)
    raw = json.loads(manifest_path.read_text())
    metadata = raw.get("metadata", {})
    fidelity = metadata.get("embedding_fidelity") if isinstance(metadata, Mapping) else None
    phases = fidelity.get("phases") if isinstance(fidelity, Mapping) else None
    if not isinstance(phases, list) or len(phases) != 15:
        raise ValueError(f"Manifest {manifest_path} must contain exactly 15 metadata.embedding_fidelity phases; got {phases!r}.")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    matrix: set[tuple[str, float]] = set()
    for index, entry in enumerate(phases):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest fidelity phase index={index} must be a mapping; got {entry!r}.")
        name = entry.get("phase"); classifier = entry.get("classifier"); fraction = entry.get("fraction")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"Manifest fidelity phase index={index} has invalid/duplicate phase={name!r}; seen={sorted(seen)!r}.")
        if classifier not in {"mlp", "tabpfn", "xgboost"}:
            raise ValueError(f"Manifest fidelity phase {name!r} has unsupported classifier={classifier!r}.")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)) or not 0 <= float(fraction) <= 1:
            raise ValueError(f"Manifest fidelity phase {name!r} has invalid fraction={fraction!r}; expected finite [0,1].")
        fraction_value = float(fraction)
        key = (str(classifier), fraction_value)
        if key in matrix:
            raise ValueError(f"Manifest fidelity matrix contains duplicate classifier/fraction={key!r}; entries={phases!r}.")
        matrix.add(key); seen.add(name); result.append({"phase": name, "classifier": classifier, "fraction": fraction_value})
    expected = {(classifier, fraction) for classifier in ("mlp", "tabpfn", "xgboost") for fraction in FRACTIONS}
    if matrix != expected:
        raise ValueError(f"Manifest fidelity matrix must be exactly 3 classifiers x 5 fractions: expected={sorted(expected)!r}, observed={sorted(matrix)!r}.")
    return result

def _captured_fidelity_metadata(record: Mapping[str, Any], item: Mapping[str, Any], root: Path) -> Mapping[str, Any]:
    version = Path(str(record["version_path"]))
    configs_path = version / "configs_used.json"
    if not configs_path.is_file():
        raise ValueError(f"Fidelity phase {item['phase']!r} is missing captured configs_used.json at {version}.")
    configs = json.loads(configs_path.read_text())
    if not isinstance(configs, Mapping):
        raise ValueError(f"Captured configs_used.json must be a mapping: path={configs_path}, value={configs!r}.")
    artifact = configs.get("artifact_metadata")
    captured = artifact.get("embedding_fidelity") if isinstance(artifact, Mapping) else None
    expected = {"fraction": item["fraction"], "representation": "head_output", "target": "chemberta-v3", "target_dimension": 384, "pooling": "mean", "mix_order": "molecule_mean_before_mix"}
    mismatches = {key: {"expected": value, "observed": captured.get(key) if isinstance(captured, Mapping) else None} for key, value in expected.items() if not isinstance(captured, Mapping) or captured.get(key) != value}
    if mismatches:
        raise ValueError(f"Fidelity phase {item['phase']!r} captured mix provenance mismatch: path={configs_path}, mismatches={mismatches!r}.")
    checkpoint = artifact.get("checkpoint") if isinstance(artifact, Mapping) else None
    binding = record.get("binding")
    checkpoint_path = Path(str(checkpoint.get("path"))).resolve() if isinstance(checkpoint, Mapping) and checkpoint.get("path") else None
    binding_raw = Path(str(binding.get("checkpoint_path"))) if isinstance(binding, Mapping) and binding.get("checkpoint_path") else None
    binding_candidates = ([binding_raw.resolve(), (root / binding_raw).resolve()] if binding_raw is not None else [])
    binding_path = checkpoint_path if checkpoint_path in binding_candidates else (binding_candidates[0] if binding_candidates else None)
    if not isinstance(checkpoint, Mapping) or not isinstance(binding, Mapping) or checkpoint_path != binding_path or checkpoint.get("checkpoint_sha256") != binding.get("checkpoint_sha256") or not binding.get("checkpoint_sha256"):
        raise ValueError(f"Fidelity phase {item['phase']!r} captured checkpoint provenance mismatch: checkpoint={checkpoint!r}, binding={binding!r}, resolved_checkpoint={checkpoint_path!s}, resolved_binding={binding_path!s}.")
    resolved_model = artifact.get("resolved_model") if isinstance(artifact, Mapping) else None
    head = resolved_model.get("pretrained_head") if isinstance(resolved_model, Mapping) else None
    expected_head = {"target_kind": "EMBEDDING", "target_name": "chemberta-v3", "single_target": True, "output_dim": 384}
    head_mismatches = {key: {"expected": value, "observed": head.get(key) if isinstance(head, Mapping) else None} for key, value in expected_head.items() if not isinstance(head, Mapping) or head.get(key) != value}
    if head_mismatches:
        raise ValueError(f"Fidelity phase {item['phase']!r} captured head provenance mismatch: path={configs_path}, mismatches={head_mismatches!r}.")
    if not isinstance(captured, Mapping):
        raise ValueError(f"Fidelity phase {item['phase']!r} has no embedding_fidelity metadata: path={configs_path}.")
    if _validated_split_provenance(root, record) is None:
        raise ValueError(f"Fidelity phase {item['phase']!r} has no captured validated split provenance: record={record!r}.")
    return captured


def _canonical_attempt_rows(root: Path, record: Mapping[str, Any]) -> list[pl.DataFrame]:
    version = Path(str(record["version_path"]))
    frames: list[pl.DataFrame] = []
    for split_name, source in _prediction_files(version).items():
        raw = _read_table(source)
        if split_name == "combined":
            split_col = next((column for column in ("split", "dataset", "subset") if column in raw.columns), None)
            if split_col is None:
                raise ValueError(f"Combined fidelity prediction artifact must contain a split column: path={source}, columns={raw.columns!r}.")
            values = raw.get_column(split_col).unique(maintain_order=True).to_list()
            for split_value in values:
                if not isinstance(split_value, str) or not split_value:
                    raise ValueError(f"Combined fidelity artifact has invalid split value={split_value!r}: path={source}.")
                annotation = _annotation_path(root, record, split_value)
                frames.append(_canonicalize(raw.filter(pl.col(split_col) == split_value), int(record["seed"]), str(record["phase"]), annotation_path=annotation, split_hint=split_value))
        else:
            annotation = _annotation_path(root, record, split_name)
            frames.append(_canonicalize(raw, int(record["seed"]), str(record["phase"]), annotation_path=annotation, split_hint=split_name))
    if not frames:
        raise ValueError(f"Fidelity attempt has no prediction files: version={version}.")
    return frames


def read_fidelity_predictions(manifest_path: str | Path) -> pl.DataFrame:
    """Read only predictions published by ordinary runner attempts."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    phase_map = fidelity_phase_map(manifest_path)
    configured_phase_names = manifest.get("phase_order")
    if isinstance(configured_phase_names, list):
        unknown = sorted({item["phase"] for item in phase_map} - set(configured_phase_names))
        if unknown:
            raise ValueError(f"Manifest embedding-fidelity metadata references unconfigured phase names={unknown!r}; phase_order={configured_phase_names!r}.")
    phase_by_name = {item["phase"]: item for item in phase_map}
    attempts = manifest.get("attempts")
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Manifest attempts must be a mapping: value={attempts!r}.")
    rows: list[pl.DataFrame] = []
    observed: dict[int, set[tuple[str, float]]] = {}
    for key, record in attempts.items():
        if not isinstance(record, Mapping):
            raise ValueError(f"Fidelity attempt {key!r} must be a mapping: record={record!r}.")
        phase = record.get("phase")
        if phase not in phase_by_name:
            continue
        if record.get("status") != "completed" or not record.get("version_path"):
            raise ValueError(f"Fidelity phase {phase!r} attempt {key!r} is not completed: record={record!r}.")
        if not validate_attempt(record):
            raise ValueError(f"Fidelity phase {phase!r} attempt {key!r} failed ordinary attempt provenance validation: record={record!r}.")
        version = Path(str(record["version_path"]))
        if not version.is_dir():
            raise ValueError(f"Fidelity phase {phase!r} attempt {key!r} points to missing version_path={version!s}.")
        item = phase_by_name[str(phase)]
        _captured_fidelity_metadata(record, item, manifest_path.parent)
        canonical_frames = _canonical_attempt_rows(manifest_path.parent, record)
        frame = pl.concat(canonical_frames, how="vertical_relaxed").with_columns(
            pl.lit(str(item["phase"])).alias("phase"),
            pl.lit(item["classifier"]).alias("classifier"),
            pl.lit(item["fraction"]).alias("fraction"),
            pl.lit(str(record.get("attempt_id", ""))).alias("attempt_id"),
        )
        seed = int(record["seed"])
        observed.setdefault(seed, set()).add((str(item["classifier"]), float(item["fraction"])))
        rows.append(frame)
    if not rows:
        raise ValueError(f"Manifest {manifest_path} contains no completed ordinary fidelity attempts.")
    expected = {(classifier, fraction) for classifier in ("mlp", "tabpfn", "xgboost") for fraction in FRACTIONS}
    configured_seeds = {int(record["seed"]) for record in attempts.values() if isinstance(record, Mapping) and isinstance(record.get("seed"), int)}
    incomplete = {seed: sorted(expected - observed.get(seed, set())) for seed in configured_seeds if observed.get(seed, set()) != expected}
    if incomplete:
        raise ValueError(f"Fidelity matrix is incomplete for seed(s): missing={incomplete!r}, expected={sorted(expected)!r}.")
    all_rows = pl.concat(rows, how="vertical_relaxed")
    calibrated: list[pl.DataFrame] = []
    for (seed, phase), group in all_rows.group_by(["seed", "phase"], maintain_order=True):
        validation = group.filter(pl.col("split").is_in(["val", "validation"]) & pl.col("valid"))
        if validation.is_empty():
            raise ValueError(f"Fidelity phase={phase!r}, seed={seed} has no valid validation rows for threshold calibration.")
        calibration = calibrate_threshold(validation["label"].to_numpy(), validation["score"].to_numpy(), validation["valid"].to_numpy(), beta=1.0, class_ids=validation["class"].to_numpy())
        calibrated.append(group.with_columns(pl.lit(float(calibration["threshold"])).alias("threshold")).with_columns((pl.col("score") >= pl.col("threshold")).alias("prediction")))
    return pl.concat(calibrated, how="vertical_relaxed")


def _fidelity_metric_required_columns() -> set[str]:
    return {"seed", "phase", "classifier", "fraction", "split", "class", "label", "score", "prediction", "valid"}


def _validate_fidelity_metric_input(predictions: pl.DataFrame, metric_name: str) -> None:
    missing = sorted(_fidelity_metric_required_columns() - set(predictions.columns))
    if missing:
        raise ValueError(
            f"Fidelity {metric_name} input is missing required continuous prediction columns={missing!r}; "
            f"columns={predictions.columns!r}."
        )


def calculate_fidelity_metrics(predictions: pl.DataFrame) -> pl.DataFrame:
    """Calculate global metrics over every valid prediction row.

    In particular, global PR-AUC is average precision on the concatenated
    continuous scores, matching the multiple-seed analysis contract.  The
    per-class macro value remains available from ``calculate_fidelity_per_class``.
    """
    _validate_fidelity_metric_input(predictions, "metric")
    return (
        predictions.filter(pl.col("valid")).group_by(["seed", "phase", "classifier", "fraction", "split"])
        .agg(
            pl.col("prediction").cast(pl.Int8).alias("prediction_values"),
            pl.col("label").cast(pl.Int8).alias("label_values"),
            pl.col("score").cast(pl.Float64).alias("score_values"),
        )
        .with_columns(
            pl.struct(["prediction_values", "label_values"]).map_elements(
                lambda row: _f1(row["prediction_values"], row["label_values"]), return_dtype=pl.Float64
            ).alias("f1"),
            pl.struct(["score_values", "label_values"]).map_elements(
                lambda row: _pr_auc(row["score_values"], row["label_values"]), return_dtype=pl.Float64
            ).alias("pr_auc"),
        )
        .drop(["prediction_values", "label_values", "score_values"])
    )


def calculate_fidelity_per_class(predictions: pl.DataFrame) -> pl.DataFrame:
    _validate_fidelity_metric_input(predictions, "per-class metric")
    return (
        predictions.filter(pl.col("valid")).group_by(["seed", "phase", "classifier", "fraction", "split", "class"])
        .agg(
            pl.col("prediction").cast(pl.Int8).alias("prediction_values"),
            pl.col("label").cast(pl.Int8).alias("label_values"),
            pl.col("score").cast(pl.Float64).alias("score_values"),
        )
        .with_columns(
            pl.struct(["prediction_values", "label_values"]).map_elements(
                lambda row: _f1(row["prediction_values"], row["label_values"]), return_dtype=pl.Float64
            ).alias("f1"),
            pl.struct(["score_values", "label_values"]).map_elements(
                lambda row: _pr_auc(row["score_values"], row["label_values"]), return_dtype=pl.Float64
            ).alias("pr_auc"),
        )
        .drop(["prediction_values", "label_values", "score_values"])
    )


def _f1(prediction: list[int], label: list[int]) -> float:
    tp = sum(int(p == 1 and y == 1) for p, y in zip(prediction, label))
    fp = sum(int(p == 1 and y == 0) for p, y in zip(prediction, label))
    fn = sum(int(p == 0 and y == 1) for p, y in zip(prediction, label))
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def _pr_auc(score: list[float], label: list[int]) -> float | None:
    """Return canonical average precision, or null for unusable class data."""
    if not label or not any(int(value) == 1 for value in label):
        return None
    scores = np.asarray(score, dtype=float)
    if not np.isfinite(scores).all():
        return None
    value = float(average_precision_score(np.asarray(label, dtype=np.int8), scores))
    return value if np.isfinite(value) else None


def run_artifact_analysis(manifest_path: str | Path, output_root: str | Path | None = None) -> dict[str, Path]:
    manifest_path = Path(manifest_path)
    predictions = read_fidelity_predictions(manifest_path)
    metrics = calculate_fidelity_metrics(predictions)
    per_class = calculate_fidelity_per_class(predictions)
    endpoint_rows = metrics.filter(pl.col("split") == "test")
    endpoint = pl.DataFrame()
    if {"0.0", "1.0"}.issubset(endpoint_rows.select("fraction").unique().to_series().cast(pl.String).to_list()):
        endpoint = endpoint_rows.select(
            ["seed", "classifier", "fraction", "f1"]
        ).pivot(on="fraction", index=["seed", "classifier"], values="f1")
        pr_auc_endpoint = endpoint_rows.select(
            ["seed", "classifier", "fraction", "pr_auc"]
        ).pivot(on="fraction", index=["seed", "classifier"], values="pr_auc")
        pr_auc_endpoint = pr_auc_endpoint.rename({
            "0.0": "pr_auc_0.0", "1.0": "pr_auc_1.0",
        })
        endpoint = endpoint.join(pr_auc_endpoint, on=["seed", "classifier"], how="left").with_columns(
            (pl.col("1.0") - pl.col("0.0")).alias("endpoint_gain"),
            (pl.col("pr_auc_1.0") - pl.col("pr_auc_0.0")).alias("pr_auc_endpoint_gain"),
        )
    root = Path(output_root) if output_root is not None else manifest_path.parent / "analysis" / "embedding_fidelity"
    root.mkdir(parents=True, exist_ok=True)
    paths = {"predictions": root / "embedding_fraction_predictions.parquet", "metrics": root / "embedding_fraction_metrics.parquet", "per_class": root / "embedding_fraction_per_class.parquet", "endpoint_gains": root / "endpoint_gains.parquet"}
    predictions.write_parquet(paths["predictions"]); metrics.write_parquet(paths["metrics"]); per_class.write_parquet(paths["per_class"]); endpoint.write_parquet(paths["endpoint_gains"])
    return paths

# ---------------------------------------------------------------------------
# Configured report publication

_ANALYSIS_CONFIG_KEYS = {"schema_version", "experiment_root", "experiment_subdirectories", "output_directory", "overwrite"}
_CLASSIFIERS = ("mlp", "tabpfn", "xgboost")
_METRICS = ("f1", "pr_auc")


def _repository_root(path: Path) -> Path:
    for candidate in (path.resolve(), *path.resolve().parents):
        if (candidate / "pixi.toml").is_file():
            return candidate
    raise ValueError(f"Could not find repository root containing pixi.toml for path={path!s}.")


def load_fidelity_analysis_config(config_path: str | Path) -> dict[str, Any]:
    source = Path(config_path).resolve()
    if not source.is_file():
        raise ValueError(f"Fidelity analysis config does not exist: path={source}.")
    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"Fidelity analysis config must be a mapping: path={source}, value={raw!r}.")
    unknown = sorted(set(raw) - _ANALYSIS_CONFIG_KEYS); missing = sorted(_ANALYSIS_CONFIG_KEYS - set(raw))
    if unknown or missing:
        raise ValueError(f"Invalid fidelity analysis config keys: unknown={unknown!r}, missing={missing!r}, keys={sorted(raw)!r}.")
    if raw["schema_version"] != 1:
        raise ValueError(f"Unsupported fidelity analysis schema_version={raw['schema_version']!r}; expected=1.")
    root = _repository_root(source)
    def resolve_dir(value: Any, field: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ValueError(f"Fidelity analysis config field {field!r} must be a non-empty path string; observed={value!r}.")
        path = Path(value); return path if path.is_absolute() else root / path
    experiment_root = resolve_dir(raw["experiment_root"], "experiment_root")
    output_directory = resolve_dir(raw["output_directory"], "output_directory")
    entries = raw["experiment_subdirectories"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"experiment_subdirectories must be a non-empty list; observed={entries!r}.")
    subdirectories: list[str] = []
    for entry in entries:
        relative = Path(entry) if isinstance(entry, str) else None
        if not isinstance(entry, str) or not entry or relative is None or relative.is_absolute() or ".." in relative.parts or len(relative.parts) > 1:
            raise ValueError(f"experiment_subdirectories entry must be '.' or an immediate child name; observed={entry!r}.")
        subdirectories.append(entry)
    if len(set(subdirectories)) != len(subdirectories):
        raise ValueError(f"experiment_subdirectories contains duplicates: entries={subdirectories!r}.")
    if not isinstance(raw["overwrite"], bool):
        raise ValueError(f"overwrite must be boolean; observed={raw['overwrite']!r}.")
    manifests: list[tuple[str, Path]] = []
    for entry in subdirectories:
        directory = experiment_root if entry == "." else experiment_root / entry
        manifest = directory / "experiment_manifest.json"
        if not directory.is_dir() or not manifest.is_file():
            raise ValueError(f"Configured fidelity source is missing: subdirectory={entry!r}, directory={directory}, manifest={manifest}.")
        manifests.append((entry, manifest))
    return {"schema_version": 1, "config_path": source, "repository_root": root, "experiment_root": experiment_root, "experiment_subdirectories": subdirectories, "manifests": manifests, "output_directory": output_directory, "overwrite": raw["overwrite"]}


def _partial_fidelity_phase_map(manifest_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(manifest_path.read_text()); metadata = raw.get("metadata")
    fidelity = metadata.get("embedding_fidelity") if isinstance(metadata, Mapping) else None
    phases = fidelity.get("phases") if isinstance(fidelity, Mapping) else None
    if not isinstance(phases, list) or not phases:
        raise ValueError(f"Manifest {manifest_path} must contain non-empty metadata.embedding_fidelity.phases; observed={phases!r}.")
    result: list[dict[str, Any]] = []; names: set[str] = set(); matrix: set[tuple[str, float]] = set()
    for index, entry in enumerate(phases):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest fidelity phase index={index} must be a mapping; observed={entry!r}.")
        phase = entry.get("phase"); classifier = entry.get("classifier"); fraction = entry.get("fraction")
        if not isinstance(phase, str) or not phase or phase in names:
            raise ValueError(f"Manifest {manifest_path} has invalid/duplicate fidelity phase index={index}, phase={phase!r}.")
        if classifier not in _CLASSIFIERS:
            raise ValueError(f"Manifest {manifest_path} phase={phase!r} has unsupported classifier={classifier!r}.")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)) or float(fraction) not in FRACTIONS:
            raise ValueError(f"Manifest {manifest_path} phase={phase!r} has invalid fraction={fraction!r}; expected one of {FRACTIONS!r}.")
        key = (str(classifier), float(fraction))
        if key in matrix:
            raise ValueError(f"Manifest {manifest_path} contains duplicate classifier/fraction={key!r}.")
        names.add(phase); matrix.add(key); result.append({"phase": phase, "classifier": str(classifier), "fraction": float(fraction)})
    return result


def _configured_predictions(config: Mapping[str, Any]) -> tuple[pl.DataFrame, list[int], list[dict[str, Any]]]:
    phase_by_key: dict[tuple[str, float], dict[str, Any]] = {}; phase_names: set[str] = set(); rows: list[pl.DataFrame] = []; observed: dict[tuple[int, str, float], str] = {}; seeds: set[int] = set(); sources: list[dict[str, Any]] = []
    for subdirectory, manifest_path in config["manifests"]:
        raw = json.loads(manifest_path.read_text()); raw_seeds = raw.get("seeds")
        if not isinstance(raw_seeds, list) or not raw_seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in raw_seeds):
            raise ValueError(f"Configured source manifest must contain a non-empty integer seeds list: manifest={manifest_path}, seeds={raw_seeds!r}.")
        seeds.update(int(seed) for seed in raw_seeds); phase_map = _partial_fidelity_phase_map(manifest_path)
        for item in phase_map:
            key = (item["classifier"], item["fraction"])
            if key in phase_by_key:
                raise ValueError(f"Duplicate fidelity mapping across configured sources: mapping={key!r}, previous={phase_by_key[key]['source']!r}, source={manifest_path}.")
            if item["phase"] in phase_names:
                raise ValueError(f"Duplicate fidelity phase name across configured sources: phase={item['phase']!r}, source={manifest_path}.")
            item = dict(item); item["source"] = str(manifest_path); phase_by_key[key] = item; phase_names.add(item["phase"])
        attempts = raw.get("attempts")
        if not isinstance(attempts, Mapping):
            raise ValueError(f"Configured source attempts must be a mapping: manifest={manifest_path}, value={attempts!r}.")
        phase_by_name = {item["phase"]: item for item in phase_map}; configured_phase_names = raw.get("phase_order")
        if isinstance(configured_phase_names, list):
            unknown = sorted(set(phase_by_name) - set(configured_phase_names))
            if unknown:
                raise ValueError(f"Manifest {manifest_path} fidelity phases are absent from phase_order: phases={unknown!r}.")
        for attempt_key, record in attempts.items():
            if not isinstance(record, Mapping) or record.get("phase") not in phase_by_name: continue
            phase = str(record["phase"]); item = phase_by_name[phase]
            if record.get("status") != "completed" or not record.get("version_path"):
                raise ValueError(f"Configured fidelity attempt is incomplete: manifest={manifest_path}, attempt={attempt_key!r}, phase={phase!r}, record={record!r}.")
            seed = record.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(f"Configured fidelity attempt has invalid seed: manifest={manifest_path}, attempt={attempt_key!r}, seed={seed!r}.")
            key = (int(seed), item["classifier"], item["fraction"])
            if key in observed:
                raise ValueError(f"Duplicate fidelity attempt for seed/classifier/fidelity={key!r}: sources={observed[key]!r}, current={manifest_path}.")
            if not validate_attempt(record):
                raise ValueError(f"Fidelity attempt failed ordinary provenance validation: manifest={manifest_path}, attempt={attempt_key!r}, record={record!r}.")
            version = Path(str(record["version_path"]))
            if not version.is_dir():
                raise ValueError(f"Fidelity attempt points to missing version_path: manifest={manifest_path}, phase={phase!r}, seed={seed}, version={version}.")
            _captured_fidelity_metadata(record, item, manifest_path.parent)
            frame = pl.concat(_canonical_attempt_rows(manifest_path.parent, record), how="vertical_relaxed").with_columns(pl.lit(item["phase"]).alias("phase"), pl.lit(item["classifier"]).alias("classifier"), pl.lit(item["fraction"]).alias("fraction"), pl.lit(str(record.get("attempt_id", ""))).alias("attempt_id"))
            observed[key] = str(manifest_path); rows.append(frame)
        sources.append({"subdirectory": subdirectory, "path": str(manifest_path)})
    expected_matrix = {(classifier, fraction) for classifier in _CLASSIFIERS for fraction in FRACTIONS}
    if set(phase_by_key) != expected_matrix:
        raise ValueError(f"Configured fidelity sources must combine to exactly the 3 x 5 matrix: expected={sorted(expected_matrix)!r}, observed={sorted(phase_by_key)!r}.")
    expected_keys = {(seed, classifier, fraction) for seed in seeds for classifier, fraction in expected_matrix}; missing = sorted(expected_keys - set(observed)); extra = sorted(set(observed) - expected_keys)
    if missing or extra:
        raise ValueError(f"Configured fidelity attempts do not form a complete matrix: missing={missing!r}, extra={extra!r}, seeds={sorted(seeds)!r}.")
    if not rows: raise ValueError(f"Configured fidelity sources contain no completed attempts: manifests={sources!r}.")
    all_rows = pl.concat(rows, how="vertical_relaxed"); calibrated: list[pl.DataFrame] = []
    for (seed, phase), group in all_rows.group_by(["seed", "phase"], maintain_order=True):
        validation = group.filter(pl.col("split").is_in(["val", "validation"]) & pl.col("valid"))
        if validation.is_empty(): raise ValueError(f"Fidelity phase has no valid validation rows for threshold calibration: seed={seed}, phase={phase!r}.")
        calibration = calibrate_threshold(validation["label"].to_numpy(), validation["score"].to_numpy(), validation["valid"].to_numpy(), beta=1.0, class_ids=validation["class"].to_numpy())
        calibrated.append(group.with_columns(pl.lit(float(calibration["threshold"])).alias("threshold")).with_columns((pl.col("score") >= pl.col("threshold")).alias("prediction")))
    return pl.concat(calibrated, how="vertical_relaxed"), sorted(seeds), sources


def _finite(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"Fidelity report requires finite {name}; observed={value!r}.")
    return float(value)


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values: raise ValueError("Cannot summarize an empty fidelity value list.")
    mean = sum(values) / len(values); sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, sd


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index]); result = [0.0] * len(values); index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]: end += 1
        rank = (index + end - 1) / 2 + 1
        for position in order[index:end]: result[position] = rank
        index = end
    return result


def _correlation(x: list[float], y: list[float], method: str) -> dict[str, Any]:
    if len(x) < 2 or len(y) != len(x): return {"coefficient": None, "status": "insufficient_points"}
    if not all(math.isfinite(value) for value in x + y): return {"coefficient": None, "status": "non_finite_input"}
    values = _ranks(y) if method == "spearman" else y
    if len(set(x)) < 2: return {"coefficient": None, "status": "constant_fidelity"}
    if len(set(values)) < 2: return {"coefficient": None, "status": "constant_metric"}
    mean_x = sum(x) / len(x); mean_y = sum(values) / len(values); numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, values)); denominator = math.sqrt(sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in values))
    return {"coefficient": numerator / denominator, "status": "ok"}


def _build_report_payload(metrics: pl.DataFrame, seeds: list[int], config: Mapping[str, Any], sources: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows = metrics.filter(pl.col("split") == "test").to_dicts(); expected = {(seed, classifier, fraction) for seed in seeds for classifier in _CLASSIFIERS for fraction in FRACTIONS}; values: dict[tuple[int, str, float], dict[str, float]] = {}
    for row in rows:
        key = (int(row["seed"]), str(row["classifier"]), float(row["fraction"]))
        if key in values: raise ValueError(f"Duplicate test metric row for key={key!r}: row={row!r}.")
        values[key] = {metric: _finite(row.get(metric), f"test {metric} for key={key!r}") for metric in _METRICS}
    if set(values) != expected: raise ValueError(f"Test fidelity metrics are incomplete: missing={sorted(expected-set(values))!r}, extra={sorted(set(values)-expected)!r}.")
    points: list[dict[str, Any]] = []
    for classifier in _CLASSIFIERS:
        for fraction in FRACTIONS:
            per_seed = [{"seed": seed, **values[(seed, classifier, fraction)]} for seed in seeds]; summary: dict[str, Any] = {}
            for metric in _METRICS:
                mean, sd = _mean_sd([item[metric] for item in per_seed]); summary[metric] = {"mean": mean, "sample_sd": sd, "n": len(per_seed)}
            points.append({"point_id": f"{classifier}@{fraction:g}", "classifier": classifier, "fidelity": fraction, "per_seed": per_seed, "summary": summary})
    point_by_id = {point["point_id"]: point for point in points}; correlations = {"schema_version": 1, "statistical_unit": "five fidelity-point means across configured seeds", "rows": []}
    for classifier in _CLASSIFIERS:
        for metric in _METRICS:
            means = [point["summary"][metric]["mean"] for point in points if point["classifier"] == classifier]
            correlations["rows"].append({"classifier": classifier, "metric": metric, "n": len(means), "pearson": _correlation(list(FRACTIONS), means, "pearson"), "spearman": _correlation(list(FRACTIONS), means, "spearman")})
    pairwise: dict[str, Any] = {"schema_version": 1, "point_order": [point["point_id"] for point in points], "metrics": {}}
    for metric in _METRICS:
        matrix: dict[str, Any] = {}
        for left_id, left in point_by_id.items():
            matrix[left_id] = {}
            for right_id, right in point_by_id.items():
                per_seed = []
                for left_seed, right_seed in zip(left["per_seed"], right["per_seed"]):
                    if left_seed["seed"] != right_seed["seed"]: raise ValueError(f"Pairwise seed alignment failure: left={left_id!r}, right={right_id!r}.")
                    left_value = left_seed[metric]; right_value = right_seed[metric]; per_seed.append({"seed": left_seed["seed"], "left_value": left_value, "right_value": right_value, "delta_left_minus_right": left_value - right_value})
                deltas = [item["delta_left_minus_right"] for item in per_seed]; mean, sd = _mean_sd(deltas)
                matrix[left_id][right_id] = {"left": {"classifier": left["classifier"], "fidelity": left["fidelity"]}, "right": {"classifier": right["classifier"], "fidelity": right["fidelity"]}, "per_seed": per_seed, "summary": {"mean_delta": mean, "sample_sd_delta": sd, "left_wins": sum(delta > 0 for delta in deltas), "right_wins": sum(delta < 0 for delta in deltas), "ties": sum(delta == 0 for delta in deltas), "paired_seed_count": len(deltas)}}
        pairwise["metrics"][metric] = matrix
    reconstruction = {"schema_version": 1, "analysis_config": {"path": str(config["config_path"]), "sha256": hashlib.sha256(Path(config["config_path"]).read_bytes()).hexdigest()}, "source_manifests": [{**source, "sha256": hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest()} for source in sources], "metric_definitions": {"f1": "global F1 over all valid canonical test rows after validation-derived thresholding", "pr_auc": "average precision over all valid canonical test labels and continuous scores"}, "points": points, "figure_specs": [{"metric": "f1", "file": "fidelity_vs_f1.png", "x": "fidelity", "y": "seed_mean", "error": "sample_sd"}, {"metric": "pr_auc", "file": "fidelity_vs_pr_auc.png", "x": "fidelity", "y": "seed_mean", "error": "sample_sd"}]}
    return reconstruction, correlations, pairwise


def _markdown_report(reconstruction: Mapping[str, Any], correlations: Mapping[str, Any], pairwise: Mapping[str, Any]) -> str:
    seeds = [item["seed"] for item in reconstruction["points"][0]["per_seed"]]; lines = ["# Embedding fidelity report", "", "## Metric definitions", "", "- F1 and PR AUC are global metrics over valid canonical **test** rows.", "- PR AUC is average precision on continuous scores.", "- Correlations use the five fidelity-level means across configured seeds.", "- Pairwise comparisons are paired by seed; JSON includes both orientations and diagonal entries.", "", "## Test values", "", "| Classifier | Fidelity | " + " | ".join(f"Seed {seed} F1 | Seed {seed} PR AUC" for seed in seeds) + " | Mean F1 | SD F1 | Mean PR AUC | SD PR AUC |", "|---|---:|" + "---:|" * (2 * len(seeds) + 4)]
    for point in reconstruction["points"]:
        cells = [point["classifier"], f"{point['fidelity']:g}"]
        for item in point["per_seed"]: cells.extend([f"{item['f1']:.8g}", f"{item['pr_auc']:.8g}"])
        cells.extend([f"{point['summary']['f1']['mean']:.8g}", f"{point['summary']['f1']['sample_sd']:.8g}", f"{point['summary']['pr_auc']['mean']:.8g}", f"{point['summary']['pr_auc']['sample_sd']:.8g}"]); lines.append("| " + " | ".join(cells) + " |")
    for metric, title in (("f1", "F1 correlations"), ("pr_auc", "PR AUC correlations")):
        lines.extend(["", f"## {title}", "", "| Classifier | Pearson | Spearman | n |", "|---|---:|---:|---:|"])
        for row in correlations["rows"]:
            if row["metric"] != metric: continue
            lines.append(f"| {row['classifier']} | {row['pearson']['coefficient'] if row['pearson']['coefficient'] is not None else row['pearson']['status']} | {row['spearman']['coefficient'] if row['spearman']['coefficient'] is not None else row['spearman']['status']} | {row['n']} |")
    point_order = pairwise["point_order"]
    for metric, title in (("f1", "F1 pairwise comparisons"), ("pr_auc", "PR AUC pairwise comparisons")):
        lines.extend(["", f"## {title}", "", "| Left point | Right point | Mean delta (left - right) | SD | Left wins | Right wins | Ties | Paired seeds | Per-seed deltas |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]); matrix = pairwise["metrics"][metric]
        for left_index, left_id in enumerate(point_order):
            for right_id in point_order[left_index + 1:]:
                item = matrix[left_id][right_id]; summary = item["summary"]; detail = ", ".join(f"{row['seed']}:{row['delta_left_minus_right']:.8g}" for row in item["per_seed"])
                lines.append(f"| {left_id} | {right_id} | {summary['mean_delta']:.8g} | {summary['sample_sd_delta']:.8g} | {summary['left_wins']} | {summary['right_wins']} | {summary['ties']} | {summary['paired_seed_count']} | {detail} |")
    return "\n".join(lines) + "\n"


def _known_report_names() -> tuple[str, ...]:
    return ("embedding_fraction_predictions.parquet", "embedding_fraction_metrics.parquet", "embedding_fraction_per_class.parquet", "endpoint_gains.parquet", "figure_reconstruction_data.json", "correlations.json", "pairwise_comparisons.json", "report.md", "fidelity_vs_f1.png", "fidelity_vs_pr_auc.png")


def run_configured_analysis(config_path: str | Path, overwrite_override: bool | None = None) -> dict[str, Path]:
    config = load_fidelity_analysis_config(config_path); overwrite = config["overwrite"] if overwrite_override is None else overwrite_override; output = Path(config["output_directory"])
    collisions = [output / name for name in _known_report_names() if (output / name).exists()]
    if collisions and not overwrite: raise FileExistsError(f"Fidelity report output collision; set overwrite: true or --overwrite. Existing paths={collisions!r}.")
    predictions, seeds, sources = _configured_predictions(config); metrics = calculate_fidelity_metrics(predictions); per_class = calculate_fidelity_per_class(predictions); reconstruction, correlations, pairwise = _build_report_payload(metrics, seeds, config, sources)
    endpoint_rows = metrics.filter(pl.col("split") == "test"); endpoint = pl.DataFrame()
    if set(float(value) for value in endpoint_rows["fraction"].unique().to_list()) >= {0.0, 1.0}:
        endpoint = endpoint_rows.filter(pl.col("fraction").is_in([0.0, 1.0])).select(["seed", "classifier", "fraction", "f1"]).pivot(on="fraction", index=["seed", "classifier"], values="f1")
        pr = endpoint_rows.filter(pl.col("fraction").is_in([0.0, 1.0])).select(["seed", "classifier", "fraction", "pr_auc"]).pivot(on="fraction", index=["seed", "classifier"], values="pr_auc").rename({"0.0": "pr_auc_0.0", "1.0": "pr_auc_1.0"})
        endpoint = endpoint.join(pr, on=["seed", "classifier"], how="left").with_columns((pl.col("1.0") - pl.col("0.0")).alias("endpoint_gain"), (pl.col("pr_auc_1.0") - pl.col("pr_auc_0.0")).alias("pr_auc_endpoint_gain"))
    output.mkdir(parents=True, exist_ok=True); from src.analysis.embedding_fidelity_plot import plot_fidelity_metric; temporary: list[tuple[Path, Path]] = []
    try:
        payloads = {"embedding_fraction_predictions.parquet": predictions, "embedding_fraction_metrics.parquet": metrics, "embedding_fraction_per_class.parquet": per_class, "endpoint_gains.parquet": endpoint}
        for name, frame in payloads.items():
            tmp = Path(tempfile.mkstemp(prefix=f".{name}.", dir=output)[1]); frame.write_parquet(tmp); temporary.append((tmp, output / name))
        for name, payload in {"figure_reconstruction_data.json": reconstruction, "correlations.json": correlations, "pairwise_comparisons.json": pairwise}.items():
            tmp = Path(tempfile.mkstemp(prefix=f".{name}.", dir=output)[1]); tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"); temporary.append((tmp, output / name))
        report_tmp = Path(tempfile.mkstemp(prefix=".report.md.", dir=output)[1]); report_tmp.write_text(_markdown_report(reconstruction, correlations, pairwise)); temporary.append((report_tmp, output / "report.md"))
        for metric, name in (("f1", "fidelity_vs_f1.png"), ("pr_auc", "fidelity_vs_pr_auc.png")):
            tmp = Path(tempfile.mkstemp(prefix=f".{name}.", dir=output, suffix=".png")[1]); tmp.unlink(); plot_fidelity_metric(reconstruction, metric, tmp); temporary.append((tmp, output / name))
        for tmp, destination in temporary: os.replace(tmp, destination)
    finally:
        for tmp, _ in temporary:
            if tmp.exists(): tmp.unlink()
    return {name.rsplit(".", 1)[0]: output / name for name in _known_report_names()}
