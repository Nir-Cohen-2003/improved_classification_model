"""Analysis primitives for the controlled molecule-level fidelity ladder.

All functions operate on saved arrays/tables and are deliberately independent
of model fitting.  This makes analysis reproducible after source logs/models
are removed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence, cast
import json

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from src.threshold_calibration import calibrate_threshold

# Read-only compatibility constants/helpers for persisted legacy tables. The
# bespoke fitting scheduler that formerly owned these names is retired.
FIDELITY_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
F1_POLICY_ID = "validation_macro_f1_v1"


def cosine_fidelity(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    predicted = np.asarray(predicted, dtype=np.float64); reference = np.asarray(reference, dtype=np.float64)
    norms = np.linalg.norm(predicted, axis=1) * np.linalg.norm(reference, axis=1)
    if np.any(norms == 0):
        raise ValueError("Legacy fidelity cosine cannot be computed for zero-norm vectors.")
    return np.sum(predicted * reference, axis=1) / norms


def endpoint_arrays(reference: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(reference), np.asarray(predicted)


def resolve_published_ladder_root(root: str | Path) -> Path:
    root = Path(root)
    pointer = root / "aggregate_current.json"
    if pointer.is_file():
        value = json.loads(pointer.read_text())
        candidate = Path(value.get("path", ""))
        if candidate.is_dir():
            return candidate
    return root

PREDICTION_COLUMNS = ("seed", "split", "classifier", "alpha", "molecule_id", "class", "true_label", "score", "threshold", "prediction", "formula_eligible", "cosine_fidelity")
METRIC_COLUMNS = ("seed", "split", "classifier", "alpha", "mean_cosine", "median_cosine", "cosine_iqr_low", "cosine_iqr_high", "cosine_p05", "cosine_p95", "n_molecules", "macro_f1", "macro_precision", "macro_recall")


def validate_prediction_schema(frame: pl.DataFrame) -> None:
    missing = [column for column in PREDICTION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Fidelity prediction table is missing required columns={missing!r}; columns={frame.columns!r}.")
    if frame.height == 0:
        raise ValueError("Fidelity prediction table is empty.")
    if frame["alpha"].is_null().any() or not np.isin(frame["alpha"].to_numpy(), FIDELITY_ALPHAS).all():
        raise ValueError(f"Fidelity prediction alpha values must be exactly {FIDELITY_ALPHAS!r}; values={frame['alpha'].unique().to_list()!r}.")
    if frame["seed"].n_unique() > 3 or not np.isin(frame["seed"].to_numpy(), (0, 1, 2)).all():
        raise ValueError(f"Fidelity prediction split seeds must be a subset of [0,1,2]; values={frame['seed'].unique().to_list()!r}.")


def molecule_mean_embeddings(
    molecule_ids: Sequence[Any],
    predicted_embeddings: np.ndarray,
    reference_embeddings: Mapping[Any, Sequence[float]] | np.ndarray,
    *,
    splits: Sequence[str],
    labels: np.ndarray,
    formula_mask: np.ndarray,
    spectrum_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize exactly one row per molecule.

    ``predicted_embeddings`` must already be spectrum-pooled by the caller;
    accepting a molecule id per row prevents accidental spectrum-wise fitting.
    """
    ids = np.asarray(molecule_ids)
    pred = np.asarray(predicted_embeddings, dtype=np.float32)
    y = np.asarray(labels); mask = np.asarray(formula_mask)
    if pred.ndim != 2 or len(ids) != len(pred):
        raise ValueError(f"Predicted molecule embeddings must be 2-D and aligned: ids={ids.shape}, embeddings={pred.shape}.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Molecule embedding input contains duplicate molecule IDs; rows={len(ids)}, unique={len(np.unique(ids))}.")
    if len(splits) != len(ids) or y.shape[0] != len(ids) or mask.shape != y.shape:
        raise ValueError(f"Molecule arrays are not aligned: ids={len(ids)}, splits={len(splits)}, labels={y.shape}, formula_mask={mask.shape}.")
    if not np.isfinite(pred).all() or np.any(np.linalg.norm(pred, axis=1) == 0):
        raise ValueError(f"Predicted molecule embeddings must be finite and non-zero; shape={pred.shape}.")
    if isinstance(reference_embeddings, Mapping):
        missing = [identifier for identifier in ids.tolist() if identifier not in reference_embeddings]
        if missing:
            raise ValueError(f"Structure-derived embeddings are missing molecule IDs; count={len(missing)}, sample={missing[:5]!r}.")
        ref = np.stack([np.asarray(reference_embeddings[identifier], dtype=np.float32) for identifier in ids])
    else:
        ref = np.asarray(reference_embeddings, dtype=np.float32)
    if ref.shape != pred.shape:
        raise ValueError(f"Reference/predicted embedding shape mismatch: reference={ref.shape}, predicted={pred.shape}.")
    if not np.isfinite(ref).all() or np.any(np.linalg.norm(ref, axis=1) == 0):
        raise ValueError(f"Reference molecule embeddings must be finite and non-zero; shape={ref.shape}.")
    if spectrum_counts is None:
        counts = np.ones(len(ids), dtype=np.int64)
    else:
        counts = np.asarray(spectrum_counts)
        if counts.shape != (len(ids),) or np.any(counts < 1):
            raise ValueError(f"Spectrum counts must be one positive count per molecule; shape={counts.shape}, values={counts[:5].tolist()!r}.")
    cosine = cosine_fidelity(pred, ref)
    rows = [{"molecule_id": identifier, "split": str(split), "spectrum_count": int(count), "cosine_fidelity": float(score)} for identifier, split, count, score in zip(ids.tolist(), splits, counts, cosine)]
    return {"predicted": pred, "reference": ref, "labels": y, "formula_mask": mask, "molecule_ids": ids, "rows": pl.DataFrame(rows)}


def ladder_arrays(reference: np.ndarray, predicted: np.ndarray) -> dict[float, np.ndarray]:
    return endpoint_arrays(reference, predicted)


def cosine_summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"Cosine summary requires a non-empty finite vector, got shape={values.shape}.")
    q25, median, q75 = np.percentile(values, [25, 50, 75])
    return {"mean_cosine": float(values.mean()), "median_cosine": float(median), "cosine_iqr_low": float(q25), "cosine_iqr_high": float(q75), "cosine_p05": float(np.percentile(values, 5)), "cosine_p95": float(np.percentile(values, 95)), "n_molecules": int(values.size)}


def binary_counts(labels: np.ndarray, scores: np.ndarray, mask: np.ndarray, threshold: float) -> dict[str, int | float | None]:
    y = np.asarray(labels).astype(bool); p = np.asarray(scores) >= float(threshold); valid = np.asarray(mask).astype(bool)
    if y.shape != p.shape or y.shape != valid.shape:
        raise ValueError(f"Metric arrays must have equal shape, labels={y.shape}, scores={p.shape}, mask={valid.shape}.")
    y = y[valid]; p = p[valid]
    tp = int(np.sum(y & p)); fp = int(np.sum(~y & p)); fn = int(np.sum(y & ~p)); tn = int(np.sum(~y & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "support_positive": tp + fn, "support_negative": tn + fp, "precision": float(precision), "recall": float(recall), "f1": float(f1), "n_valid": int(len(y))}


def summarize_predictions(predictions: pl.DataFrame, *, group_columns: Sequence[str] = ("seed", "split", "classifier", "alpha"), threshold_column: str = "threshold") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return fixed-class per-condition and macro metrics from long predictions."""
    required = set(group_columns) | {"class", "true_label", "score", "formula_eligible", threshold_column, "cosine_fidelity"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Fidelity predictions missing required columns={missing!r}; columns={predictions.columns!r}.")
    per_rows: list[dict[str, Any]] = []
    for keys, group in predictions.group_by(list(group_columns) + ["class"], maintain_order=True):
        values = dict(zip(list(group_columns) + ["class"], keys if isinstance(keys, tuple) else (keys,)))
        metrics = binary_counts(group["true_label"].to_numpy(), group["score"].to_numpy(), group["formula_eligible"].to_numpy(), float(group[threshold_column][0]))
        values.update(metrics); values.update(cosine_summary(group["cosine_fidelity"].to_numpy()))
        per_rows.append(values)
    per = pl.DataFrame(per_rows)
    macro_rows: list[dict[str, Any]] = []
    for keys, group in per.group_by(list(group_columns), maintain_order=True):
        values = dict(zip(list(group_columns), keys if isinstance(keys, tuple) else (keys,)))
        # Fixed class set: zero-positive classes retain defined zero F1.
        values.update({"macro_f1": float(group["f1"].mean()), "macro_precision": float(group["precision"].mean()), "macro_recall": float(group["recall"].mean()), "n_classes": group.height, "n_molecules": int(group["n_molecules"].max())})
        for field in ("mean_cosine", "median_cosine", "cosine_iqr_low", "cosine_iqr_high", "cosine_p05", "cosine_p95"):
            values[field] = float(group[field][0])
        macro_rows.append(values)
    return pl.DataFrame(macro_rows), per


def calibrate_validation_threshold(predictions: pl.DataFrame, *, beta: float = 1.0) -> dict[str, Any]:
    if float(beta) != 1.0:
        raise ValueError(f"Fidelity threshold calibration is F1-only; beta={beta!r}.")
    validation = predictions.filter(pl.col("split").is_in(["val", "validation"]))
    result = calibrate_threshold(validation["true_label"].to_numpy(), validation["score"].to_numpy(), validation["formula_eligible"].to_numpy(), beta=1.0, class_ids=validation["class"].to_numpy())
    result.update({"policy_id": F1_POLICY_ID, "source": "validation_only"})
    return result


def derive_si_outputs(root: str | Path) -> Path:
    """Derive all non-rendered SI tables strictly from persisted core outputs."""
    root = Path(root); si = root / "si"; si.mkdir(parents=True, exist_ok=True)
    published = resolve_published_ladder_root(root)
    metrics = pl.read_csv(published / "fidelity_ladder_metrics.csv")
    per_class = pl.read_csv(published / "fidelity_ladder_per_class.csv")
    predictions = pl.read_parquet(published / "fidelity_ladder_predictions.parquet")
    observations = pl.read_csv(root / "observational" / "observed_fidelity_bin_metrics.csv")
    counts = pl.read_csv(root / "observational" / "observed_fidelity_class_counts.csv")
    metrics.filter(pl.col("split").is_in(["val", "validation"])).write_csv(si / "si_01_ladder_validation_metrics.csv")
    per_class.filter(pl.col("alpha").is_in([0.0, 1.0])).write_csv(si / "si_02_per_class_endpoint_results.csv")
    observations.write_csv(si / "si_03_four_vs_eight_bin_metrics.csv"); counts.write_csv(si / "si_04_class_by_bin_positive_counts.csv")
    test = metrics.filter(pl.col("split") == "test")
    test.write_csv(si / "si_05_per_seed_values.csv")
    test.select([c for c in test.columns if c in {"seed", "split", "classifier", "alpha", "mean_cosine", "macro_precision"}]).write_csv(si / "si_06_ladder_macro_precision.csv")
    test.select([c for c in test.columns if c in {"seed", "split", "classifier", "alpha", "mean_cosine", "macro_recall"}]).write_csv(si / "si_07_ladder_macro_recall.csv")
    thresholds = predictions.filter((pl.col("split").is_in(["val", "validation"])) & (pl.col("alpha") == 1.0)).group_by(["seed", "classifier"]).agg(pl.col("threshold").first().alias("fixed_threshold"))
    fixed = predictions.join(thresholds, on=["seed", "classifier"], validate="m:1").with_columns([pl.col("fixed_threshold").alias("threshold"), (pl.col("score") >= pl.col("fixed_threshold")).cast(pl.Int8).alias("prediction")])
    fixed.write_parquet(si / "si_08_predicted_threshold_sensitivity_predictions.parquet")
    summarize_predictions(fixed)[0].write_csv(si / "si_08_predicted_threshold_sensitivity_metrics.csv")
    return si


def endpoint_gain(metrics: pl.DataFrame, *, classifier_column: str = "classifier") -> pl.DataFrame:
    required = {classifier_column, "seed", "alpha", "macro_f1"}
    missing = sorted(required - set(metrics.columns))
    if missing: raise ValueError(f"Metrics missing endpoint gain columns={missing!r}.")
    # Endpoint contrasts are test-set quantities.  Keep split in the join so
    # a val row can never be paired with a test row from the same seed.
    test_metrics = metrics.filter(pl.col("split").is_in(["test"])) if "split" in metrics.columns else metrics
    reference = test_metrics.filter(pl.col("alpha") == 0).select([classifier_column, "seed", "split", pl.col("macro_f1").alias("reference_macro_f1")])
    predicted = test_metrics.filter(pl.col("alpha") == 1).select([classifier_column, "seed", "split", pl.col("macro_f1").alias("predicted_macro_f1")])
    return reference.join(predicted, on=[classifier_column, "seed", "split"], validate="1:1").with_columns((pl.col("reference_macro_f1") - pl.col("predicted_macro_f1")).alias("reference_gain"))


def dose_response_summary(metrics: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    source = metrics.filter(pl.col("split") == "test") if "split" in metrics.columns else metrics
    grouping = ["seed", "classifier"] + (["split"] if "split" in source.columns else [])
    for keys, group in source.group_by(grouping, maintain_order=True):
        key_values = tuple(keys) if isinstance(keys, tuple) else (keys,)
        if len(key_values) != len(grouping):
            raise ValueError(f"Dose-response grouping produced unexpected keys={key_values!r}.")
        # The alpha coordinate is not guaranteed to be monotone in observed
        # cosine (the target/predicted vectors can have different norms).  The
        # dose-response adjacent-step statistic is therefore defined over the
        # observed cosine ordering, increasing from predicted fidelity toward
        # the reference endpoint.
        group = group.sort("mean_cosine")
        f1 = group["macro_f1"].to_numpy(); cosine = group["mean_cosine"].to_numpy()
        slope = float(np.polyfit(cosine, f1, 1)[0]) if len(np.unique(cosine)) > 1 else float("nan")
        rho = float(spearmanr(cosine, f1).statistic) if len(np.unique(cosine)) > 1 else float("nan")
        row = dict(zip(grouping, key_values))
        row.update({"adjacent_improvements": int(np.sum(np.diff(f1) > 0)), "slope_macro_f1_per_cosine": slope, "spearman_rho": rho})
        rows.append(row)
    return pl.DataFrame(rows)
