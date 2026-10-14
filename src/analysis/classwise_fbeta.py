"""Analysis-only per-class validation calibration and F-beta metrics."""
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
FBETA_POLICY_ID = "per_class_validation_fbeta_v1"
CALIBRATION_SEMANTICS = (
    "valid class validation cells; fixed 0.001 probability grid from 0 to 1 inclusive; "
    "largest threshold on ties"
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
    """Attach independent beta decisions to a seed/method's validation/test rows."""
    beta_map = {str(field): validate_beta(beta, scope=f"seed={seed}, method={method}, metric={field}") for field, beta in betas.items()}
    required = {"split", "class", "score", "label", "valid"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Classwise F-beta input for seed={seed}, method={method} lacks columns {missing!r}.")
    normalized = frame.with_columns(
        pl.when(pl.col("split") == "val").then(pl.lit("validation")).otherwise(pl.col("split")).alias("split")
    ).filter(pl.col("split").is_in(("validation", "test")))
    parts: list[pl.DataFrame] = []
    records: list[dict[str, Any]] = []
    for class_name in normalized.get_column("class").unique(maintain_order=True).to_list():
        class_rows = normalized.filter(pl.col("class") == class_name)
        validation = class_rows.filter((pl.col("split") == "validation") & pl.col("valid"))
        test_valid_count = class_rows.filter((pl.col("split") == "test") & pl.col("valid")).height
        if validation.height == 0 and test_valid_count:
            raise ValueError(
                f"Cannot calibrate classwise F-beta: seed={seed}, method={method}, class={class_name!r}, "
                f"betas={beta_map!r}, validation_valid_count=0, test_valid_count={test_valid_count}; "
                "at least one valid validation cell is required."
            )
        calibrated = class_rows
        for field, beta in beta_map.items():
            _validate_population(beta, validation.height, scope=f"seed={seed}, method={method}, class={class_name!r}, validation")
            if validation.height:
                result = calibrate_threshold(
                    validation.get_column("label").to_numpy(),
                    validation.get_column("score").to_numpy(),
                    validation.get_column("valid").to_numpy(),
                    beta=beta,
                )
                threshold: float | None = float(result["threshold"])
                validation_fbeta: float | None = float(result["validation_fbeta"])
                reason = None
            else:
                threshold = validation_fbeta = None
                reason = "no_valid_evaluation_rows"
            prediction_col = f"analysis_prediction_{field}"
            calibrated = calibrated.with_columns(
                ((pl.col("score") >= threshold) if threshold is not None else pl.lit(None, dtype=pl.Boolean)).alias(prediction_col)
            )
            records.append({
                "seed": int(seed), "method": str(method), "class": str(class_name), "metric": field,
                "beta": beta, "threshold": threshold, "validation_fbeta": validation_fbeta,
                "validation_valid_count": validation.height,
                "semantics": CALIBRATION_SEMANTICS if threshold is not None else None,
                "reason": reason,
            })
        parts.append(calibrated)
    if not parts:
        return normalized, records
    return pl.concat(parts, how="vertical_relaxed"), records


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
