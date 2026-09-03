"""Two-stage exploratory analysis of class PR-AUC predictors.

The analysis deliberately uses the persisted summaries as its sole numerical
inputs.  Stage 1 selects one molecule-level embedding-accuracy summary by
LOOCV R²; stage 2 evaluates every non-empty combination of that summary,
Morgan dispersion, and raw class size on the common class cohort.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

MODEL = "fidelity_tabpfn_fraction_000"
SPLIT = "test"
EMBEDDING_METRICS = ("mean_avg", "p50_avg", "p75_avg", "p90_avg")
DISPERSION_METRIC = "p90_nearest_neighbor_distance"
CLASS_SIZE = "class_size"
PERFORMANCE = "pr_auc_mean"
ALIAS_PATTERN = re.compile(r"_(\d+)_(\d+)$")


def _fail(message: str) -> None:
    raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_config(config: Mapping[str, Any], keys: list[str], stage: str) -> None:
    missing = [key for key in keys if key not in config]
    if missing:
        _fail(f"{stage} configuration is missing required keys={missing!r}; expected={keys!r}.")


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        _fail(f"Configuration key {name!r} must be a non-empty path string; supplied={value!r}.")
    return Path(value)


def _load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        _fail(f"Configuration file does not exist: {config_path}")
    loaded = yaml.safe_load(config_path.read_text())
    if not isinstance(loaded, dict):
        _fail(f"Configuration must be a YAML mapping; supplied={loaded!r}.")
    return loaded


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def _load_parquet(path: Path, required: set[str], label: str) -> pl.DataFrame:
    if not path.is_file():
        _fail(f"{label} does not exist: {path}")
    if path.suffix.lower() != ".parquet":
        _fail(f"{label} must be a Parquet file; supplied={path}.")
    frame = pl.read_parquet(path)
    missing = sorted(required - set(frame.columns))
    if missing:
        _fail(f"{label} {path} is missing columns={missing!r}; available={frame.columns!r}.")
    return frame


def _normalize_class(value: Any, source: str) -> str:
    if value is None:
        _fail(f"{source} contains a null class label.")
    return ALIAS_PATTERN.sub(r"_\1,\2", str(value))


def _with_class_key(frame: pl.DataFrame, column: str, source: str) -> pl.DataFrame:
    keys = [_normalize_class(value, source) for value in frame.get_column(column).to_list()]
    result = frame.with_columns(pl.Series("_class_key", keys))
    counts = result.group_by("_class_key").agg(pl.len().alias("rows")).filter(pl.col("rows") > 1)
    if counts.height:
        collisions = {}
        for row in result.filter(pl.col("_class_key").is_in(counts["_class_key"])).iter_rows(named=True):
            collisions.setdefault(row["_class_key"], []).append(row[column])
        _fail(f"{source} has duplicate or alias-colliding class keys={collisions!r}.")
    return result


def _finite_column(frame: pl.DataFrame, column: str, source: str) -> None:
    values = frame.get_column(column).to_list()
    bad = [value for value in values if value is None or not math.isfinite(float(value))]
    if bad:
        _fail(f"{source} column {column!r} contains null/non-finite values={bad[:5]!r}; rows={len(bad)}.")


def _validate_model(config: Mapping[str, Any]) -> None:
    if config["model"] != MODEL:
        _fail(f"model must be exactly {MODEL!r}; supplied={config['model']!r}.")
    if config["split"] != SPLIT:
        _fail(f"split must be exactly {SPLIT!r}; supplied={config['split']!r}.")
    if config["performance_metric"] != PERFORMANCE:
        _fail(f"performance_metric must be exactly {PERFORMANCE!r}; supplied={config['performance_metric']!r}.")
    if not isinstance(config["force"], bool):
        _fail(f"force must be boolean; supplied={config['force']!r}.")
    if int(config["candidate_cohort_count"]) != 18:
        _fail(f"candidate_cohort_count must be exactly 18; supplied={config['candidate_cohort_count']!r}.")


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        _fail(f"Correlation requires at least two non-constant finite vectors; x={x.tolist()!r}, y={y.tolist()!r}.")
    value = float(np.corrcoef(x, y)[0, 1])
    if not math.isfinite(value):
        _fail(f"Correlation was non-finite for vectors x={x.tolist()!r}, y={y.tolist()!r}.")
    return value


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        result[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return result


def _correlations(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return _pearson(x, y), _pearson(_rank(x), _rank(y))


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Return fitted and held-out OLS predictions and their R² values.

    ``loocv_predictions`` contains the prediction for each row from the fit
    that excluded that row.  It is intentionally separate from the in-sample
    ``predictions`` vector so downstream correlation fields cannot accidentally
    report training-fit correlations as cross-validated results.
    """
    n, predictors = x.shape
    if n <= predictors + 1:
        _fail(f"OLS requires n > predictors + 1; n={n}, predictors={predictors}.")
    design = np.column_stack([np.ones(n), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    predictions = design @ coefficients
    total = float(np.sum((y - np.mean(y)) ** 2))
    if total == 0:
        _fail(f"OLS target is constant; target={y.tolist()!r}.")
    residual = y - predictions
    r2 = 1.0 - float(np.sum(residual**2)) / total
    adjusted = 1.0 - (1.0 - r2) * (n - 1) / (n - predictors - 1)
    hat = design @ np.linalg.pinv(design.T @ design) @ design.T
    leverage = np.diag(hat)
    if np.any(1.0 - leverage <= np.finfo(float).eps):
        _fail(f"LOOCV PRESS denominator is zero/near-zero; leverage={leverage.tolist()!r}.")
    loo_residual = residual / (1.0 - leverage)
    loocv_predictions = y - loo_residual
    loocv = 1.0 - float(np.sum(loo_residual**2)) / total
    for name, value in [("R²", r2), ("adjusted R²", adjusted), ("LOOCV R²", loocv)]:
        if not math.isfinite(value):
            _fail(f"OLS produced non-finite {name}; n={n}, predictors={predictors}, x={x.tolist()!r}, y={y.tolist()!r}.")
    if not np.isfinite(loocv_predictions).all():
        raise ValueError(
            f"OLS produced non-finite held-out LOOCV predictions; n={n}, predictors={predictors}, "
            f"predictions={loocv_predictions.tolist()!r}."
        )
    return r2, adjusted, loocv, coefficients, predictions, loocv_predictions


def _atomic_write(path: Path, writer: Any, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass --force.")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_outputs(output: Path, rows: list[dict[str, Any]], cohort: pl.DataFrame, report: dict[str, Any], markdown: str, force: bool) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    _atomic_write(output / "results.parquet", lambda p: pl.DataFrame(rows).write_parquet(p), force)
    _atomic_write(output / "results.json", lambda p: p.write_text(json.dumps(rows, indent=2) + "\n"), force)
    _atomic_write(output / "cohort.parquet", cohort.write_parquet, force)
    _atomic_write(output / "report.json", lambda p: p.write_text(json.dumps(report, indent=2) + "\n"), force)
    _atomic_write(output / "report.md", lambda p: p.write_text(markdown), force)
    return output


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |\n|" + "|".join("---" for _ in columns) + "|\n"
    body = ""
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column)
            values.append(f"{value:.6f}" if isinstance(value, float) else str(value))
        body += "| " + " | ".join(values) + " |\n"
    return header + body


def _stage1_cohort(config: Mapping[str, Any]) -> tuple[pl.DataFrame, list[dict[str, Any]], list[str], list[str], dict[str, dict[str, str]]]:
    embedding_path = _resolve(_path(config["per_molecule_summary"], "per_molecule_summary"))
    performance_path = _resolve(_path(config["per_class_summary"], "per_class_summary"))
    embedding = _load_parquet(embedding_path, {"sample_level", "class", *EMBEDDING_METRICS}, "Per-molecule summary")
    performance = _load_parquet(performance_path, {"method", "split", "class", PERFORMANCE}, "Per-class summary")
    source_inputs = {
        "per_molecule_summary": {"path": str(embedding_path), "sha256": _sha256(embedding_path)},
        "per_class_summary": {"path": str(performance_path), "sha256": _sha256(performance_path)},
    }
    embedding = embedding.filter(pl.col("sample_level") == "molecule")
    if embedding.is_empty():
        _fail(f"Per-molecule summary {embedding_path} has no sample_level='molecule' rows.")
    performance = performance.filter((pl.col("method") == MODEL) & (pl.col("split") == SPLIT))
    if performance.is_empty():
        _fail(f"Per-class summary {performance_path} has no rows for model={MODEL!r}, split={SPLIT!r}.")
    embedding = _with_class_key(embedding, "class", f"Per-molecule summary {embedding_path}")
    performance = _with_class_key(performance, "class", f"Per-class summary {performance_path}")
    embedding = embedding.select(["_class_key", "class", *EMBEDDING_METRICS])
    performance = performance.select(["_class_key", PERFORMANCE])
    cohort = embedding.join(performance, on="_class_key", how="inner", validate="1:1")
    candidate_count = int(config["candidate_cohort_count"])
    candidate_keys = sorted(cohort["_class_key"].to_list())
    if cohort.height != candidate_count:
        _fail(f"Stage 1 candidate cohort count must be {candidate_count}; got {cohort.height}; classes={candidate_keys!r}.")
    valid_keys: list[str] = []
    excluded: list[dict[str, Any]] = []
    for row in cohort.iter_rows(named=True):
        reasons = []
        for column in [*EMBEDDING_METRICS, PERFORMANCE]:
            value = row[column]
            if value is None:
                reasons.append(f"{column}_null")
            elif not math.isfinite(float(value)):
                reasons.append(f"{column}_nonfinite")
        if reasons:
            excluded.append({"class": row["class"], "normalized_class": row["_class_key"], "reason": ";".join(reasons)})
        else:
            valid_keys.append(row["_class_key"])
    finite_keys = sorted(valid_keys)
    cohort = cohort.filter(pl.col("_class_key").is_in(finite_keys)).sort("_class_key")
    finite_count = int(config["finite_cohort_count"])
    if cohort.height != finite_count:
        _fail(f"Stage 1 finite analysis cohort count must be {finite_count}; got {cohort.height}; excluded={excluded!r}.")
    return cohort, excluded, candidate_keys, finite_keys, source_inputs


def run_embedding_accuracy(config_path: str | Path, *, force: bool = False) -> Path:
    config = _load_config(config_path)
    _required_config(config, ["schema_version", "model", "split", "candidate_cohort_count", "finite_cohort_count", "per_molecule_summary", "per_class_summary", "embedding_metrics", "performance_metric", "output_directory", "force"], "Stage 1")
    _validate_model(config)
    if config["schema_version"] != 1:
        _fail(f"Stage 1 schema_version must be 1; supplied={config['schema_version']!r}.")
    if config["embedding_metrics"] != list(EMBEDDING_METRICS):
        _fail(f"embedding_metrics must be exactly {list(EMBEDDING_METRICS)!r}; supplied={config['embedding_metrics']!r}.")
    cohort, excluded, candidate_keys, finite_keys, source_inputs = _stage1_cohort(config)
    y = cohort[PERFORMANCE].to_numpy()
    rows: list[dict[str, Any]] = []
    for metric in EMBEDDING_METRICS:
        x = cohort[metric].to_numpy()
        pearson, spearman = _correlations(x, y)
        r2, adjusted, loocv, coefficients, _, _ = _ols(x.reshape(-1, 1), y)
        rows.append({"embedding_metric": metric, "n": cohort.height, "pearson_r": pearson, "pearson_r2": pearson**2, "spearman_rho": spearman, "spearman_r2": spearman**2, "ols_r2": r2, "ols_adjusted_r2": adjusted, "loocv_r2": loocv, "intercept": float(coefficients[0]), "coefficient": float(coefficients[1])})
    best = max(enumerate(rows), key=lambda item: (item[1]["loocv_r2"], -item[0]))[1]
    report = {
        "schema_version": 1,
        "analysis": "embedding_accuracy_performance",
        "model": MODEL,
        "split": SPLIT,
        "performance_metric": PERFORMANCE,
        "candidate_cohort_count": int(config["candidate_cohort_count"]),
        "finite_cohort_count": cohort.height,
        "candidate_class_keys": candidate_keys,
        "finite_class_keys": finite_keys,
        "excluded_classes": excluded,
        "source_inputs": source_inputs,
        "paired_output": {"path": str(_resolve(_path(config["output_directory"], "output_directory")) / "cohort.parquet"), "class_key_column": "_class_key"},
        "selected_embedding_metric": best["embedding_metric"],
        "selection": "highest LOOCV R²; ties follow configured metric order",
        "rows": rows,
    }
    markdown = "# Embedding accuracy versus class PR-AUC\n\n" + f"Model: `{MODEL}`; split: `{SPLIT}`; candidate classes: **{config['candidate_cohort_count']}**; finite analysis classes: **{cohort.height}**.\n\n" + f"Excluded classes (not imputed): `{excluded}`.\n\n" + f"Selected metric: **{best['embedding_metric']}** (highest LOOCV R²; tie-break order is mean, p50, p75, p90).\n\n" + _markdown_table(rows, ["embedding_metric", "pearson_r", "pearson_r2", "spearman_rho", "spearman_r2", "ols_r2", "loocv_r2"])
    return _write_outputs(_resolve(_path(config["output_directory"], "output_directory")), rows, cohort, report, markdown + "\n", force or bool(config["force"]))


def _stage2_cohort(config: Mapping[str, Any]) -> tuple[pl.DataFrame, list[dict[str, Any]], list[str], list[str], dict[str, dict[str, str]]]:
    base, excluded, candidate_keys, finite_keys, source_inputs = _stage1_cohort(config)
    sizes_path = _resolve(_path(config["class_sizes"], "class_sizes"))
    dispersion_path = _resolve(_path(config["dispersion"], "dispersion"))
    sizes = _load_parquet(sizes_path, {"class", CLASS_SIZE}, "Class-size input")
    if dispersion_path.suffix.lower() != ".csv" or not dispersion_path.is_file():
        _fail(f"Dispersion input must be an existing CSV file; supplied={dispersion_path}.")
    dispersion = pl.read_csv(dispersion_path, infer_schema_length=10000)
    required = {"representation", "class_name", "pairwise_metric", DISPERSION_METRIC}
    missing = sorted(required - set(dispersion.columns))
    if missing:
        _fail(f"Dispersion input {dispersion_path} is missing columns={missing!r}; available={dispersion.columns!r}.")
    sizes = _with_class_key(sizes, "class", f"Class-size input {sizes_path}")
    representation = config["dispersion_representation"]
    pairwise = config["dispersion_pairwise_metric"]
    dispersion = dispersion.filter((pl.col("representation") == representation) & (pl.col("pairwise_metric") == pairwise))
    if dispersion.is_empty():
        _fail(f"Dispersion input has no rows for representation={representation!r}, pairwise_metric={pairwise!r}.")
    dispersion = _with_class_key(dispersion, "class_name", f"Dispersion input {dispersion_path}")
    dispersion = dispersion.select(["_class_key", DISPERSION_METRIC])
    sizes = sizes.select(["_class_key", CLASS_SIZE])
    cohort = base.join(sizes, on="_class_key", how="inner", validate="1:1")
    cohort = cohort.join(dispersion, on="_class_key", how="inner", validate="1:1")
    for column in [CLASS_SIZE, DISPERSION_METRIC]:
        _finite_column(cohort, column, "Stage 2 cohort")
    if any(float(value) <= 0 for value in cohort[CLASS_SIZE].to_list()):
        _fail(f"Stage 2 class_size must be positive; values={cohort[CLASS_SIZE].to_list()!r}.")
    expected = int(config["finite_cohort_count"])
    if cohort.height != expected:
        _fail(f"Stage 2 finite analysis cohort count must be {expected}; got {cohort.height}; classes={cohort['_class_key'].to_list()!r}.")
    return cohort.sort("_class_key"), excluded, candidate_keys, finite_keys, source_inputs


def _require_exact_identity(label: str, expected: Any, actual: Any) -> None:
    if expected == actual:
        return
    if isinstance(expected, list) and isinstance(actual, list):
        expected_set, actual_set = set(expected), set(actual)
        details = {
            "missing_from_current": sorted(expected_set - actual_set),
            "unexpected_in_current": sorted(actual_set - expected_set),
            "reported_order": expected,
            "current_order": actual,
        }
    elif isinstance(expected, Mapping) and isinstance(actual, Mapping):
        details = {
            key: {"reported": expected.get(key), "current": actual.get(key)}
            for key in sorted(set(expected) | set(actual))
            if expected.get(key) != actual.get(key)
        }
    else:
        details = {"reported": expected, "current": actual}
    _fail(f"{label} identity mismatch; exact differences={details!r}.")


def run_factor_combinations(config_path: str | Path, *, force: bool = False) -> Path:
    config = _load_config(config_path)
    _required_config(config, ["schema_version", "model", "split", "candidate_cohort_count", "finite_cohort_count", "per_molecule_summary", "per_class_summary", "class_sizes", "dispersion", "dispersion_representation", "dispersion_pairwise_metric", "dispersion_metric", "performance_metric", "embedding_metric", "stage1_report", "class_size_transform", "output_directory", "force"], "Stage 2")
    _validate_model(config)
    if config["schema_version"] != 1:
        _fail(f"Stage 2 schema_version must be 1; supplied={config['schema_version']!r}.")
    if config["dispersion_metric"] != DISPERSION_METRIC:
        _fail(f"dispersion_metric must be exactly {DISPERSION_METRIC!r}; supplied={config['dispersion_metric']!r}.")
    if int(config["candidate_cohort_count"]) != 18:
        _fail(f"candidate_cohort_count must be exactly 18; supplied={config['candidate_cohort_count']!r}.")
    if int(config["finite_cohort_count"]) != 17:
        _fail(f"finite_cohort_count must be exactly 17; supplied={config['finite_cohort_count']!r}.")
    if config["class_size_transform"] != "raw":
        _fail(f"class_size_transform must be 'raw' for this analysis; supplied={config['class_size_transform']!r}.")
    report_path = _resolve(_path(config["stage1_report"], "stage1_report"))
    if not report_path.is_file():
        _fail(f"Stage 1 report does not exist; run embedding-accuracy-performance first: {report_path}")
    report = json.loads(report_path.read_text())
    if not isinstance(report, dict):
        _fail(f"Stage 1 report must be a JSON object; supplied={report!r}.")
    required_report = {
        "schema_version", "model", "split", "candidate_cohort_count", "finite_cohort_count",
        "candidate_class_keys", "finite_class_keys", "source_inputs", "paired_output",
        "excluded_classes", "selected_embedding_metric",
    }
    missing_report = sorted(required_report - set(report))
    if missing_report:
        _fail(f"Stage 1 report {report_path} is missing keys={missing_report!r}; available={sorted(report)!r}.")
    if report["schema_version"] != 1 or report["model"] != MODEL or report["split"] != SPLIT:
        _fail(f"Stage 1 report identity mismatch; expected schema=1, model={MODEL!r}, split={SPLIT!r}; supplied schema={report['schema_version']!r}, model={report['model']!r}, split={report['split']!r}.")
    if report["candidate_cohort_count"] != config["candidate_cohort_count"] or report["finite_cohort_count"] != config["finite_cohort_count"]:
        _fail(f"Stage 1 report cohort counts do not match stage 2 config; report candidate/finite={report['candidate_cohort_count']!r}/{report['finite_cohort_count']!r}, config={config['candidate_cohort_count']!r}/{config['finite_cohort_count']!r}.")
    selected_metric = report["selected_embedding_metric"]
    cohort, excluded, candidate_keys, finite_keys, source_inputs = _stage2_cohort(config)
    _require_exact_identity("Stage 1 candidate class-key", report["candidate_class_keys"], candidate_keys)
    _require_exact_identity("Stage 1 finite class-key", report["finite_class_keys"], finite_keys)
    _require_exact_identity("Stage 1 source-input", report["source_inputs"], source_inputs)
    if report["excluded_classes"] != excluded:
        _require_exact_identity("Stage 1 exclusion", report["excluded_classes"], excluded)
    paired_output = report["paired_output"]
    if not isinstance(paired_output, Mapping) or paired_output.get("class_key_column") != "_class_key":
        _fail(f"Stage 1 paired output must declare class_key_column='_class_key'; supplied={paired_output!r}.")
    if config["embedding_metric"] != "selected_from_stage1" or selected_metric not in EMBEDDING_METRICS:
        _fail(f"Stage 1 report selected_embedding_metric must be one of {EMBEDDING_METRICS!r}; report={report!r}.")
    if selected_metric not in cohort.columns:
        _fail(f"Selected embedding metric {selected_metric!r} is absent from the complete cohort columns={cohort.columns!r}.")
    sizes_path = _resolve(_path(config["class_sizes"], "class_sizes"))
    dispersion_path = _resolve(_path(config["dispersion"], "dispersion"))
    all_source_inputs = {
        **source_inputs,
        "class_sizes": {"path": str(sizes_path), "sha256": _sha256(sizes_path)},
        "dispersion": {"path": str(dispersion_path), "sha256": _sha256(dispersion_path)},
    }
    y = cohort[PERFORMANCE].to_numpy()
    predictors = [(CLASS_SIZE, "class_size"), (DISPERSION_METRIC, "dispersion"), (selected_metric, "embedding_accuracy")]
    rows: list[dict[str, Any]] = []
    for mask in range(1, 8):
        selected = [(column, label) for bit, (column, label) in enumerate(predictors) if mask & (1 << bit)]
        columns = [item[0] for item in selected]
        labels = [item[1] for item in selected]
        x = cohort.select(columns).to_numpy().astype(float)
        r2, adjusted, loocv, coefficients, _, loocv_predictions = _ols(x, y)
        pearson, spearman = _correlations(loocv_predictions, y)
        row: dict[str, Any] = {"combination": "+".join(labels), "predictors": labels, "predictor_columns": columns, "n": cohort.height, "predictor_count": len(columns), "r2": r2, "adjusted_r2": adjusted, "loocv_r2": loocv, "loocv_prediction_pearson_r": pearson, "loocv_prediction_pearson_r2": pearson**2, "loocv_prediction_spearman_rho": spearman, "loocv_prediction_spearman_r2": spearman**2, "intercept": float(coefficients[0])}
        for index, label in enumerate(labels, start=1):
            row[f"coefficient_{label}"] = float(coefficients[index])
        rows.append(row)
    rows.sort(key=lambda row: (-row["loocv_r2"], row["combination"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    report_out = {
        "schema_version": 1,
        "analysis": "class_performance_factor_combinations",
        "model": MODEL,
        "split": SPLIT,
        "performance_metric": PERFORMANCE,
        "candidate_cohort_count": int(config["candidate_cohort_count"]),
        "finite_cohort_count": cohort.height,
        "candidate_class_keys": candidate_keys,
        "finite_class_keys": finite_keys,
        "excluded_classes": excluded,
        "source_inputs": all_source_inputs,
        "stage1_source_inputs": source_inputs,
        "selected_embedding_metric": selected_metric,
        "dispersion_metric": DISPERSION_METRIC,
        "dispersion_representation": config["dispersion_representation"],
        "dispersion_pairwise_metric": config["dispersion_pairwise_metric"],
        "class_size_transform": "raw",
        "rows": rows,
    }
    markdown = "# Class performance factor combinations\n\n" + f"Model: `{MODEL}`; split: `{SPLIT}`; candidate classes: **{config['candidate_cohort_count']}**; finite analysis classes: **{cohort.height}**.\n\n" + f"Excluded classes (not imputed): `{excluded}`.\n\n" + f"Selected embedding metric: **{selected_metric}**. Dispersion: Morgan `{DISPERSION_METRIC}` ({config['dispersion_pairwise_metric']}); class size: raw. LOOCV prediction correlations use held-out predictions.\n\n" + _markdown_table(rows, ["rank", "combination", "r2", "adjusted_r2", "loocv_r2", "loocv_prediction_pearson_r2", "loocv_prediction_spearman_r2"])
    return _write_outputs(_resolve(_path(config["output_directory"], "output_directory")), rows, cohort, report_out, markdown + "\n", force or bool(config["force"]))


def main_embedding_accuracy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select the best embedding accuracy summary for class PR-AUC.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_embedding_accuracy(args.config, force=args.force)
    return 0


def main_factor_combinations(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate class-size, dispersion, and embedding predictors of class PR-AUC.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_factor_combinations(args.config, force=args.force)
    return 0
