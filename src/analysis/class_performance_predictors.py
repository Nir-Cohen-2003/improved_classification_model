"""Exploratory analysis of class PR-AUC predictors.

Factor analysis ranks predictor subsets by validation LOOCV R² and evaluates
frozen validation fits on an independent test cohort. Standalone
embedding-accuracy analysis remains available independently.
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
FACTOR_PREDICTORS = (
    ("class_size", "class_size"),
    ("p90_nearest_neighbor_distance", "p90_nearest_neighbor_distance"),
    ("silhouette_positive_mean", "silhouette_positive_mean"),
)
STRUCTURAL_DISPERSION_COLUMNS = {"representation", "class_name", "pairwise_metric"}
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


def _validate_model(config: Mapping[str, Any]) -> None:
    if config["model"] != MODEL:
        _fail(f"model must be exactly {MODEL!r}; supplied={config['model']!r}.")
    if config["split"] != SPLIT:
        _fail(f"split must be exactly {SPLIT!r}; supplied={config['split']!r}.")
    if config["performance_metric"] != PERFORMANCE:
        _fail(f"performance_metric must be exactly {PERFORMANCE!r}; supplied={config['performance_metric']!r}.")
    if not isinstance(config["force"], bool):
        _fail(f"force must be boolean; supplied={config['force']!r}.")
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


def _write_outputs(output: Path, rows: list[dict[str, Any]], cohort: pl.DataFrame, report: dict[str, Any], markdown: str, force: bool, *, predictions: pl.DataFrame | None = None, results_frame: pl.DataFrame | None = None) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    result_table = results_frame if results_frame is not None else pl.DataFrame(rows)
    result_rows = result_table.to_dicts() if results_frame is not None else rows
    _atomic_write(output / "results.parquet", result_table.write_parquet, force)
    _atomic_write(output / "results.json", lambda p: p.write_text(json.dumps(result_rows, indent=2) + "\n"), force)
    _atomic_write(output / "cohort.parquet", cohort.write_parquet, force)
    _atomic_write(output / "report.json", lambda p: p.write_text(json.dumps(report, indent=2) + "\n"), force)
    _atomic_write(output / "report.md", lambda p: p.write_text(markdown), force)
    if predictions is not None:
        _atomic_write(output / "predictions.parquet", predictions.write_parquet, force)
        _atomic_write(output / "predictions.json", lambda p: p.write_text(json.dumps(predictions.to_dicts(), indent=2) + "\n"), force)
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
    candidate_keys = sorted(cohort["_class_key"].to_list())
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
    return cohort, excluded, candidate_keys, finite_keys, source_inputs


def run_embedding_accuracy(config_path: str | Path, *, force: bool = False) -> Path:
    config = _load_config(config_path)
    _required_config(config, ["schema_version", "model", "split", "per_molecule_summary", "per_class_summary", "embedding_metrics", "performance_metric", "output_directory", "force"], "Stage 1")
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
        r2, adjusted, loocv, coefficients, _, loocv_predictions = _ols(x.reshape(-1, 1), y)
        loocv_pearson, loocv_spearman = _correlations(loocv_predictions, y)
        rows.append({"embedding_metric": metric, "n": cohort.height, "pearson_r": pearson, "pearson_r2": pearson**2, "spearman_rho": spearman, "spearman_r2": spearman**2, "ols_r2": r2, "ols_adjusted_r2": adjusted, "loocv_r2": loocv, "loocv_prediction_pearson_r": loocv_pearson, "loocv_prediction_pearson_r2": loocv_pearson**2, "loocv_prediction_spearman_rho": loocv_spearman, "loocv_prediction_spearman_r2": loocv_spearman**2, "intercept": float(coefficients[0]), "coefficient": float(coefficients[1])})
    best = max(enumerate(rows), key=lambda item: (item[1]["loocv_prediction_spearman_rho"], -item[0]))[1]
    report = {
        "schema_version": 1,
        "analysis": "embedding_accuracy_performance",
        "model": MODEL,
        "split": SPLIT,
        "performance_metric": PERFORMANCE,
        "candidate_cohort_count": len(candidate_keys),
        "finite_cohort_count": len(finite_keys),
        "candidate_class_keys": candidate_keys,
        "finite_class_keys": finite_keys,
        "excluded_classes": excluded,
        "source_inputs": source_inputs,
        "paired_output": {"path": str(_resolve(_path(config["output_directory"], "output_directory")) / "cohort.parquet"), "class_key_column": "_class_key"},
        "selected_embedding_metric": best["embedding_metric"],
        "selection": "highest signed Spearman rho of held-out LOOCV predictions; ties follow configured metric order",
        "rows": rows,
    }
    markdown = "# Embedding accuracy versus class PR-AUC\n\n" + f"Model: `{MODEL}`; split: `{SPLIT}`; candidate classes: **{len(candidate_keys)}**; finite analysis classes: **{len(finite_keys)}**.\n\n" + f"Excluded classes (not imputed): `{excluded}`.\n\n" + f"Selected metric: **{best['embedding_metric']}** (highest signed Spearman rho of held-out LOOCV predictions; tie-break order is mean, p50, p75, p90).\n\n" + _markdown_table(rows, ["embedding_metric", "loocv_prediction_spearman_rho", "loocv_prediction_pearson_r", "spearman_rho", "pearson_r", "loocv_r2"])
    return _write_outputs(_resolve(_path(config["output_directory"], "output_directory")), rows, cohort, report, markdown + "\n", force or bool(config["force"]))


def _factor_cohorts(config: Mapping[str, Any]) -> tuple[dict[str, pl.DataFrame], dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    performance_path = _resolve(_path(config["per_class_summary"], "per_class_summary"))
    sizes_path = _resolve(_path(config["class_sizes"], "class_sizes"))
    dispersion_path = _resolve(_path(config["dispersion"], "dispersion"))
    performance = _load_parquet(performance_path, {"method", "split", "class", PERFORMANCE}, "Per-class summary")
    sizes = _with_class_key(_load_parquet(sizes_path, {"class", CLASS_SIZE}, "Class-size input"), "class", f"Class-size input {sizes_path}")
    if dispersion_path.suffix.lower() != ".csv" or not dispersion_path.is_file():
        _fail(f"Dispersion input must be an existing CSV file; supplied={dispersion_path}.")
    dispersion = pl.read_csv(dispersion_path, infer_schema_length=10000)
    factors = [column for column, _ in FACTOR_PREDICTORS if column != CLASS_SIZE]
    required = STRUCTURAL_DISPERSION_COLUMNS | set(factors)
    missing = sorted(required - set(dispersion.columns))
    if missing:
        _fail(f"Dispersion input {dispersion_path} is missing columns={missing!r}; available={dispersion.columns!r}.")
    representation, pairwise = config["dispersion_representation"], config["dispersion_pairwise_metric"]
    dispersion = dispersion.filter((pl.col("representation") == representation) & (pl.col("pairwise_metric") == pairwise))
    if dispersion.is_empty():
        _fail(f"Dispersion input has no rows for representation={representation!r}, pairwise_metric={pairwise!r}.")
    dispersion = _with_class_key(dispersion, "class_name", f"Dispersion input {dispersion_path}").select(["_class_key", *factors]).with_columns(pl.lit(True).alias("_dispersion_present"))
    sizes = sizes.select(["_class_key", CLASS_SIZE]).with_columns(pl.lit(True).alias("_class_size_present"))
    reports, cohorts = {}, {}
    model_rows = performance.filter(pl.col("method") == MODEL)
    available = sorted(set(model_rows["split"].drop_nulls().to_list()))
    for split in (config["ranking_split"], config["evaluation_split"]):
        selected = model_rows.filter(pl.col("split") == split)
        if selected.is_empty():
            _fail(f"Per-class summary {performance_path} has no rows for model={MODEL!r}, expected split={split!r}; available model/split values={available!r}.")
        selected = _with_class_key(selected, "class", f"Per-class summary {performance_path} split={split}")
        candidate_keys = sorted(selected["_class_key"].to_list())
        selected = selected.select(["_class_key", "class", PERFORMANCE])
        finite_keys, excluded = [], []
        for row in selected.iter_rows(named=True):
            value = row[PERFORMANCE]
            if value is None or not math.isfinite(float(value)):
                excluded.append({"split": split, "class": row["class"], "normalized_class": row["_class_key"], "reason": f"{PERFORMANCE}_{'null' if value is None else 'nonfinite'}"})
            else:
                finite_keys.append(row["_class_key"])
        cohort = selected.filter(pl.col("_class_key").is_in(finite_keys)).join(sizes, on="_class_key", how="left", validate="1:1").join(dispersion, on="_class_key", how="left", validate="1:1")
        eligible = []
        for row in cohort.iter_rows(named=True):
            reasons = []
            if row["_class_size_present"] is None:
                reasons.append("class_size_missing")
            else:
                value = row[CLASS_SIZE]
                if value is None: reasons.append("class_size_null")
                elif not math.isfinite(float(value)): reasons.append("class_size_nonfinite")
                elif float(value) <= 0: reasons.append("class_size_nonpositive")
            if row["_dispersion_present"] is None:
                reasons.append("dispersion_missing")
            else:
                for column in factors:
                    value = row[column]
                    if value is None: reasons.append(f"{column}_null")
                    elif not math.isfinite(float(value)): reasons.append(f"{column}_nonfinite")
            if reasons:
                excluded.append({"split": split, "class": row["class"], "normalized_class": row["_class_key"], "reason": ";".join(reasons)})
            else: eligible.append(row["_class_key"])
        cohort = cohort.filter(pl.col("_class_key").is_in(eligible)).drop(["_class_size_present", "_dispersion_present"]).sort("_class_key").with_columns(pl.lit(split).alias("split"))
        cohorts[split] = cohort
        reports[split] = {"candidate_count": len(candidate_keys), "candidate_class_keys": candidate_keys, "finite_target_count": len(finite_keys), "finite_target_class_keys": sorted(finite_keys), "complete_count": cohort.height, "complete_class_keys": cohort["_class_key"].to_list(), "excluded_classes": excluded}
    validation = cohorts[config["ranking_split"]]
    minimum = len(FACTOR_PREDICTORS) + 2
    if validation.height < minimum:
        _fail(f"Validation factor cohort has too few complete classes: actual={validation.height}, required_minimum={minimum}, predictors={[x[0] for x in FACTOR_PREDICTORS]!r}, exclusions={reports[config['ranking_split']]['excluded_classes']!r}.")
    sources = {name: {"path": str(path), "sha256": _sha256(path)} for name, path in (("per_class_summary", performance_path), ("class_sizes", sizes_path), ("dispersion", dispersion_path))}
    return cohorts, reports, sources


def _factor_correlations(predicted: np.ndarray, observed: np.ndarray) -> tuple[float | None, float | None]:
    if predicted.size < 2 or np.ptp(predicted) == 0 or np.ptp(observed) == 0:
        return None, None
    return _correlations(predicted, observed)


def _correlation_unavailable_reason(predicted: np.ndarray, observed: np.ndarray) -> str | None:
    reasons = []
    if predicted.size < 2:
        reasons.append("fewer_than_two_samples")
    if predicted.size and np.ptp(predicted) == 0:
        reasons.append("constant_predictions")
    if observed.size and np.ptp(observed) == 0:
        reasons.append("constant_response")
    return ";".join(reasons) or None


def run_factor_combinations(config_path: str | Path, *, force: bool = False) -> Path:
    config = _load_config(config_path)
    if config.get("schema_version") != 3:
        _fail(f"Factor-analysis schema_version must be 3; supplied={config.get('schema_version')!r}. Migrate legacy split configuration to ranking_split, evaluation_split, and ranking_metric.")
    _required_config(config, ["schema_version", "model", "ranking_split", "evaluation_split", "ranking_metric", "per_class_summary", "class_sizes", "dispersion", "dispersion_representation", "dispersion_pairwise_metric", "performance_metric", "class_size_transform", "output_directory", "force"], "Factor analysis")
    expected = {"model": MODEL, "ranking_split": "validation", "evaluation_split": "test", "ranking_metric": "validation_loocv_r2", "performance_metric": PERFORMANCE, "class_size_transform": "raw"}
    for key, value in expected.items():
        if config[key] != value: _fail(f"{key} must be exactly {value!r}; supplied={config[key]!r}.")
    if not isinstance(config["force"], bool): _fail(f"force must be boolean; supplied={config['force']!r}.")
    cohorts, cohort_reports, source_inputs = _factor_cohorts(config)
    validation, test = cohorts["validation"], cohorts["test"]
    yv, yt = validation[PERFORMANCE].to_numpy(), test[PERFORMANCE].to_numpy()
    rows, prediction_rows = [], []
    for mask in range(1, 1 << len(FACTOR_PREDICTORS)):
        selected = [(column, label) for bit, (column, label) in enumerate(FACTOR_PREDICTORS) if mask & (1 << bit)]
        columns, labels = [item[0] for item in selected], [item[1] for item in selected]
        xv, xt = validation.select(columns).to_numpy().astype(float), test.select(columns).to_numpy().astype(float)
        r2, adjusted, loocv, coefficients, fitted, loo_predictions = _ols(xv, yv)
        vp, vs = _factor_correlations(loo_predictions, yv)
        vrmse, vmae = float(np.sqrt(np.mean((yv-loo_predictions)**2))), float(np.mean(np.abs(yv-loo_predictions)))
        frozen = np.column_stack([np.ones(test.height), xt]) @ coefficients
        if not np.isfinite(frozen).all():
            _fail(f"Non-finite frozen test prediction: combination={'+'.join(labels)!r}, split='test', class_keys={test['_class_key'].to_list()!r}, coefficients={coefficients.tolist()!r}, predictions={frozen.tolist()!r}.")
        total_test = float(np.sum((yt-np.mean(yt))**2)) if test.height else 0.0
        tr2 = 1.0 - float(np.sum((yt-frozen)**2))/total_test if test.height >= 2 and np.ptp(yt) != 0 else None
        test_r2_reason = None if tr2 is not None else ("fewer_than_two_test_classes" if test.height < 2 else "constant_test_response")
        tp, ts = _factor_correlations(frozen, yt) if test.height else (None, None)
        test_correlation_reason = _correlation_unavailable_reason(frozen, yt)
        validation_correlation_reason = _correlation_unavailable_reason(loo_predictions, yv)
        row = {"combination":"+".join(labels), "predictors":labels, "predictor_columns":columns, "predictor_count":len(labels), "validation_n":validation.height, "validation_r2":r2, "validation_adjusted_r2":adjusted, "validation_loocv_r2":loocv, "validation_loocv_rmse":vrmse, "validation_loocv_mae":vmae, "validation_loocv_prediction_pearson_r":vp, "validation_loocv_prediction_spearman_rho":vs, "validation_loocv_prediction_correlation_unavailable_reason":validation_correlation_reason, "test_n":test.height, "test_frozen_r2":tr2, "test_frozen_r2_unavailable_reason":test_r2_reason, "test_frozen_rmse":float(np.sqrt(np.mean((yt-frozen)**2))) if test.height else None, "test_frozen_mae":float(np.mean(np.abs(yt-frozen))) if test.height else None, "test_frozen_prediction_pearson_r":tp, "test_frozen_prediction_spearman_rho":ts, "test_frozen_prediction_correlation_unavailable_reason":test_correlation_reason, "validation_intercept":float(coefficients[0])}
        for i,label in enumerate(labels,1): row[f"validation_coefficient_{label}"] = float(coefficients[i])
        rows.append(row)
        for split, frame, observed, values, kind, fit_values in (("validation",validation,yv,loo_predictions,"validation_loocv",fitted),("test",test,yt,frozen,"test_frozen",[None]*test.height)):
            for idx,item in enumerate(frame.iter_rows(named=True)):
                prediction_rows.append({"combination":"+".join(labels),"split":split,"class":item["class"],"_class_key":item["_class_key"],"observed_pr_auc":float(observed[idx]),"prediction_kind":kind,"prediction":float(values[idx]),"residual":float(observed[idx]-values[idx]),"validation_fitted_prediction":float(fit_values[idx]) if fit_values[idx] is not None else None})
    rows.sort(key=lambda row: (-row["validation_loocv_r2"], row["combination"]))
    for rank,row in enumerate(rows,1):
        row["rank"] = rank
        row["selected"] = rank == 1
    rank_map = {row["combination"]:row["rank"] for row in rows}
    for item in prediction_rows: item["validation_rank"] = rank_map[item["combination"]]
    result_numeric_schema = {
        "rank": pl.Int64,
        "predictor_count": pl.Int64,
        "validation_n": pl.Int64,
        "test_n": pl.Int64,
        "validation_r2": pl.Float64,
        "validation_adjusted_r2": pl.Float64,
        "validation_loocv_r2": pl.Float64,
        "validation_loocv_rmse": pl.Float64,
        "validation_loocv_mae": pl.Float64,
        "validation_loocv_prediction_pearson_r": pl.Float64,
        "validation_loocv_prediction_spearman_rho": pl.Float64,
        "test_frozen_r2": pl.Float64,
        "test_frozen_rmse": pl.Float64,
        "test_frozen_mae": pl.Float64,
        "test_frozen_prediction_pearson_r": pl.Float64,
        "test_frozen_prediction_spearman_rho": pl.Float64,
        "validation_intercept": pl.Float64,
        "validation_loocv_prediction_correlation_unavailable_reason": pl.String,
        "test_frozen_r2_unavailable_reason": pl.String,
        "test_frozen_prediction_correlation_unavailable_reason": pl.String,
        **{f"validation_coefficient_{label}": pl.Float64 for _, label in FACTOR_PREDICTORS},
    }
    rows_frame = pl.DataFrame(rows, schema_overrides=result_numeric_schema)
    prediction_schema = {
        "combination": pl.String,
        "split": pl.String,
        "class": pl.String,
        "_class_key": pl.String,
        "observed_pr_auc": pl.Float64,
        "prediction_kind": pl.String,
        "prediction": pl.Float64,
        "residual": pl.Float64,
        "validation_fitted_prediction": pl.Float64,
        "validation_rank": pl.Int64,
    }
    predictions = pl.DataFrame(prediction_rows, schema=prediction_schema)
    report_out = {"schema_version":3,"analysis":"class_performance_factor_combinations","model":MODEL,"ranking_split":"validation","evaluation_split":"test","ranking_metric":"validation_loocv_r2","performance_metric":PERFORMANCE,"combination_count":(1 << len(FACTOR_PREDICTORS)) - 1,"predictors":[{"column":c,"label":l} for c,l in FACTOR_PREDICTORS],"validation_cohort":cohort_reports["validation"],"test_cohort":cohort_reports["test"],"test_evaluation":{"status":"evaluated" if test.height else "no_eligible_classes","description":"Frozen full-validation coefficients applied to independent test predictors; no test fitting."},"source_inputs":source_inputs,"dispersion_representation":config["dispersion_representation"],"dispersion_pairwise_metric":config["dispersion_pairwise_metric"],"class_size_transform":"raw","selection":"Descending validation leave-one-class-out predictive R²; negative values retained; ties follow combination name order.","validation_r2_formula":"1 - validation LOOCV SSE / validation SST","test_r2_formula":"1 - frozen test prediction SSE / test SST; null for fewer than two classes or exactly constant response (np.ptp(response) == 0)","undefined_metric_reasons":{"test_frozen_r2":{"fewer_than_two_test_classes":"R² requires at least two test observations","constant_test_response":"R² denominator SST is exactly zero"},"prediction_correlations":{"fewer_than_two_samples":"correlation requires at least two samples","constant_predictions":"correlation is undefined for constant predictions","constant_response":"correlation is undefined for constant responses"}},"selected_combination":rows[0]["combination"],"artifacts":{"predictions_parquet":"predictions.parquet","predictions_json":"predictions.json"},"rows":rows}
    long_cohort = pl.concat([validation,test],how="vertical_relaxed")
    test_r2_reasons = sorted({row["test_frozen_r2_unavailable_reason"] for row in rows if row["test_frozen_r2_unavailable_reason"]})
    test_correlation_reasons = sorted({row["test_frozen_prediction_correlation_unavailable_reason"] for row in rows if row["test_frozen_prediction_correlation_unavailable_reason"]})
    markdown = "# Class performance factor combinations\n\n" + f"Model `{MODEL}`; selection uses validation LOOCV predictive R² only, with negative values retained and combination-name ties. Full-validation coefficients are frozen before independent test evaluation.\n\nValidation complete cohort: **{validation.height}**; test complete cohort: **{test.height}**. Test status: **{'evaluated' if test.height else 'NO ELIGIBLE CLASSES — test metrics unavailable'}**. Cohorts are independent; validation exclusions: `{cohort_reports['validation']['excluded_classes']}`; test exclusions: `{cohort_reports['test']['excluded_classes']}`.\n\nTest R² unavailable reason(s): `{test_r2_reasons or ['none']}`. RMSE/MAE remain available whenever test samples exist. Undefined prediction-correlation reason(s), per subset: `{test_correlation_reasons or ['none']}`. Correlations require at least two samples and nonconstant predictions and response.\n\nThe winning validation score among {(1 << len(FACTOR_PREDICTORS)) - 1} subsets may be optimistic. Test transfer across class descriptors is not necessarily generalization to unseen classes.\n\n" + _markdown_table(rows,["rank","combination","validation_loocv_r2","test_frozen_r2","validation_loocv_rmse","test_frozen_rmse","validation_n","test_n"])
    return _write_outputs(_resolve(_path(config["output_directory"],"output_directory")),rows,long_cohort,report_out,markdown+"\n",force or config["force"],predictions=predictions,results_frame=rows_frame)

def main_embedding_accuracy(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select the best embedding accuracy summary for class PR-AUC.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_embedding_accuracy(args.config, force=args.force)
    return 0


def main_factor_combinations(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank class-performance predictor subsets by validation LOOCV R² and evaluate frozen fits on test.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_factor_combinations(args.config, force=args.force)
    return 0
