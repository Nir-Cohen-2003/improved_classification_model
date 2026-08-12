"""Artifact-only analysis for normal embedding-fidelity phase attempts."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, cast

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
    if not isinstance(checkpoint, Mapping) or not isinstance(binding, Mapping) or checkpoint.get("path") != binding.get("checkpoint_path") or not binding.get("checkpoint_sha256"):
        raise ValueError(f"Fidelity phase {item['phase']!r} captured checkpoint provenance mismatch: checkpoint={checkpoint!r}, binding={binding!r}.")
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
