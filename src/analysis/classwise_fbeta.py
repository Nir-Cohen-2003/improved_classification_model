"""Analysis-only shared validation macro calibration and per-class F-beta metrics."""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from src.threshold_calibration import calibrate_threshold

FBETA_BETAS = {"f1": 1.0, "f0_5": 0.5, "f2": 2.0, "f3": 3.0}
METRIC_FIELDS = ("precision", "recall", "f1", "f0_5", "f2", "f3", "pr_auc")
GLOBAL_METRIC_FIELDS = ("precision", "recall", "f1", "pr_auc")
BETA_REPORT_FIELDS = ("precision", "recall", "fbeta")
FBETA_POLICY_ID = "shared_validation_macro_fbeta_v1"
CALIBRATION_SEMANTICS = (
    "one threshold maximizes unweighted validation macro F-beta across represented classes; "
    "valid validation cells; fixed 0.001 probability grid from 0 to 1 inclusive; "
    "largest threshold on ties; frozen on test"
)


def validate_beta(beta: float, *, scope: str = "report") -> float:
    """Require beta and its square to be representable as finite positive floats."""
    value = float(beta)
    square = value * value
    if not math.isfinite(value) or value <= 0 or not math.isfinite(square) or square <= 0:
        raise ValueError(
            f"Unsupported F-beta arithmetic for {scope}: received beta={value!r}, "
            f"beta_sq={square!r}; expected finite positive beta and finite positive square."
        )
    return value


def _validate_population(beta: float, count: int, *, scope: str) -> float:
    beta = validate_beta(beta, scope=scope)
    square = beta * beta
    scaled = (1.0 + square) * count
    if not math.isfinite(scaled):
        raise ValueError(
            f"Unsupported F-beta population arithmetic for {scope}: beta={beta!r}, "
            f"beta_sq={square!r}, valid_count={count}, expected finite scaled bound "
            f"(1 + beta_sq) * valid_count, got {scaled!r}."
        )
    return square


def apply_classwise_fbeta(
    frame: pl.DataFrame, *, seed: int, method: str,
    betas: Mapping[str, float] = FBETA_BETAS,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Attach shared beta-specific decisions fitted on validation rows."""
    beta_map = {str(field): validate_beta(beta, scope=f"seed={seed}, method={method}, metric={field}") for field, beta in betas.items()}
    required = {"split", "class", "score", "label", "valid"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Classwise F-beta input for seed={seed}, method={method} lacks columns {missing!r}.")
    normalized = frame.with_columns(
        pl.when(pl.col("split") == "val").then(pl.lit("validation")).otherwise(pl.col("split")).alias("split")
    ).filter(pl.col("split").is_in(("validation", "test")))
    validation = normalized.filter(pl.col("split") == "validation")
    valid_count = int(validation.get_column("valid").sum()) if validation.height else 0
    if valid_count == 0 and beta_map:
        raise ValueError(
            f"Cannot calibrate shared F-beta: seed={seed}, method={method}, betas={beta_map!r}, "
            f"validation_row_count={validation.height}, validation_valid_count={valid_count}; "
            "at least one valid validation cell is required."
        )
    records: list[dict[str, Any]] = []
    calibrated = normalized
    for field, beta in beta_map.items():
        _validate_population(beta, valid_count, scope=f"seed={seed}, method={method}, validation")
        result = calibrate_threshold(
            validation.get_column("label").to_numpy(),
            validation.get_column("score").to_numpy(),
            validation.get_column("valid").to_numpy(),
            beta=beta,
            class_ids=validation.get_column("class").to_numpy(),
        )
        threshold = float(result["threshold"])
        calibrated = calibrated.with_columns(
            (pl.col("score") >= threshold).alias(f"analysis_prediction_{field}")
        )
        records.append({
            "seed": int(seed), "method": str(method), "metric": field,
            "beta": beta, "threshold": threshold,
            "validation_fbeta": float(result["validation_fbeta"]),
            "validation_valid_count": int(result["count"]),
            "semantics": CALIBRATION_SEMANTICS,
        })
    return calibrated, records


def classwise_rates(
    rows: pl.DataFrame, *, betas: Mapping[str, float] = FBETA_BETAS,
    precision_metric: str = "f1",
) -> dict[str, float | int | None]:
    """Calculate pooled-cell rates using beta-specific decisions and scores."""
    beta_map = {str(field): validate_beta(beta, scope=f"evaluated metric={field}") for field, beta in betas.items()}
    valid = rows.filter(pl.col("valid"))
    if valid.is_empty():
        return {"precision": None, "recall": None, **{field: None for field in beta_map}, "pr_auc": None, "n": 0}
    labels = valid.get_column("label").to_numpy().astype(bool)
    count = int(valid.height)
    metrics: dict[str, float | int | None] = {"n": count}
    precision_prediction = valid.get_column(f"analysis_prediction_{precision_metric}").to_numpy().astype(bool)
    tp = int(np.sum(labels & precision_prediction))
    fp = int(np.sum(~labels & precision_prediction))
    fn = int(np.sum(labels & ~precision_prediction))
    metrics["precision"] = tp / (tp + fp) if tp + fp else None
    metrics["recall"] = tp / (tp + fn) if tp + fn else None
    for field, beta in beta_map.items():
        square = _validate_population(beta, count, scope=f"evaluated metric={field}")
        prediction = valid.get_column(f"analysis_prediction_{field}").to_numpy().astype(bool)
        tp = int(np.sum(labels & prediction))
        fp = int(np.sum(~labels & prediction))
        fn = int(np.sum(labels & ~prediction))
        denominator = (1 + square) * tp + square * fn + fp
        metrics[field] = float((1 + square) * tp / denominator) if denominator else 0.0
    if int(labels.sum()) == 0:
        metrics["pr_auc"] = None
    else:
        scores = valid.get_column("score").to_numpy().astype(float)
        value = float(average_precision_score(labels.astype(np.int8), scores)) if np.isfinite(scores).all() else float("nan")
        metrics["pr_auc"] = value if np.isfinite(value) else None
    return metrics
