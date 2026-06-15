#!/usr/bin/env python
"""Compare 2+ fine-tuned GNN models by reading their prediction parquets and computing per-class metrics.

Reads predictions for the ``val`` and ``test`` splits, supports two parquet layouts:

1. ``{split}_predictions.parquet`` with columns ``target_{cls}`` / ``pred_{cls}`` / ``prob_{cls}``.
2. ``predictions.parquet`` with a ``split`` column and columns ``label_{cls}`` / ``pred_{cls}`` /
   ``prob_{cls}`` (the ground-truth column is named ``label_{cls}`` instead of ``target_{cls}``).

Computes per-class, per-split, per-model metrics (precision, recall, F1, F2, F3, F4, AUROC) and
additionally an ensemble of the models formed by averaging per-class probabilities per
``spectrum_id``. With ``--weight-by-val [BETA]`` the script also derives per-class weights from the
validation F-beta scores of each model and applies those weights to the TEST ensemble only; the
validation ensemble always remains a simple (unweighted) mean.

Writes a JSON report and prints a textual summary to stdout.

Usage::

    python scripts/compare_finetuned_models.py \\
        logs/gnn_finetune/version_57 \\
        logs/gnn_finetune/version_63 \\
        --threshold 0.5 \\
        --output ensemble_comparison.json

    # F2-weighted TEST ensemble (validation F2 -> per-class test weights):
    python scripts/compare_finetuned_models.py \\
        logs/gnn_finetune/version_57 \\
        logs/gnn_finetune/version_63 \\
        --weight-by-val 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl

try:
    from sklearn.metrics import roc_auc_score

    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


SPLITS: Tuple[str, ...] = ("val", "test")
PROB_PREFIX = "prob_"
TARGET_PREFIX = "target_"
LABEL_PREFIX = "label_"
ENSEMBLE_KEY = "ensemble"
ENSEMBLE_WEIGHTED_KEY = "ensemble_weighted"
NULL_INT32 = pl.Int32


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def model_name_from_path(p: Path) -> str:
    """Derive a short human-readable model identifier from a log directory path.

    Uses the last path component, e.g. ``logs/gnn_finetune/version_57`` -> ``version_57``.
    """
    name = p.name
    if name:
        return name
    return str(p)


def detect_layout(model_dir: Path) -> str:
    """Return ``'split_files'`` or ``'single_file'``; raise if neither is present."""
    val_path = model_dir / "val_predictions.parquet"
    test_path = model_dir / "test_predictions.parquet"
    single_path = model_dir / "predictions.parquet"
    has_split = val_path.exists() and test_path.exists()
    has_single = single_path.exists()
    if has_split:
        return "split_files"
    if has_single:
        return "single_file"
    raise FileNotFoundError(
        f"Model directory {model_dir} contains neither (val_predictions.parquet + "
        f"test_predictions.parquet) nor predictions.parquet. "
        f"Found entries: {sorted(p.name for p in model_dir.iterdir())}"
    )


def load_split_split_files(model_dir: Path, split: str) -> pl.DataFrame:
    path = model_dir / f"{split}_predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Layout-1: missing '{split}' predictions for model {model_dir}. "
            f"Expected file {path} but it does not exist."
        )
    return pl.read_parquet(path)


def load_split_single_file(model_dir: Path, split: str) -> pl.DataFrame:
    path = model_dir / "predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Layout-2: missing predictions file for model {model_dir}. "
            f"Expected file {path} but it does not exist."
        )
    df = pl.read_parquet(path)
    if "split" not in df.columns:
        raise ValueError(
            f"Layout-2 file {path} must contain a 'split' column. "
            f"Available columns: {df.columns}"
        )
    sub = df.filter(pl.col("split") == split)
    if sub.height == 0:
        available = sorted(df["split"].unique().to_list())
        raise ValueError(
            f"No rows with split='{split}' in {path}. Available splits: {available}"
        )
    return sub


def load_model_predictions(model_dir: Path) -> Dict[str, pl.DataFrame]:
    """Return ``{split: DataFrame}`` for a single model directory, validating structure."""
    layout = detect_layout(model_dir)
    out: Dict[str, pl.DataFrame] = {}
    for split in SPLITS:
        if layout == "split_files":
            out[split] = load_split_split_files(model_dir, split)
        else:
            out[split] = load_split_single_file(model_dir, split)
        if "spectrum_id" not in out[split].columns:
            raise ValueError(
                f"Predictions for {model_dir} / split '{split}' must contain a "
                f"'spectrum_id' column. Available columns: {out[split].columns}"
            )
    return out


def get_target_column(df: pl.DataFrame, cls: str) -> str:
    """Return the actual ground-truth column name for a class in this frame."""
    target_col = f"{TARGET_PREFIX}{cls}"
    label_col = f"{LABEL_PREFIX}{cls}"
    if target_col in df.columns:
        return target_col
    if label_col in df.columns:
        return label_col
    raise ValueError(
        f"Could not find target/label column for class '{cls}'. "
        f"Expected '{target_col}' or '{label_col}'. "
        f"Available columns: {df.columns}"
    )


# ---------------------------------------------------------------------------
# Class inference
# ---------------------------------------------------------------------------


def infer_common_classes(per_model: Dict[str, Dict[str, pl.DataFrame]]) -> List[str]:
    """Return the sorted list of classes present in every model on every split.

    A class is recognized by the existence of a ``prob_{cls}`` column. The class is included only
    if it appears for every split of every model; otherwise the script raises with details.
    """
    per_model_classes: Dict[str, set] = {}
    per_model_per_split: Dict[str, Dict[str, set]] = {}
    for model_name, splits in per_model.items():
        per_model_per_split[model_name] = {}
        per_split_sets: List[set] = []
        for split in SPLITS:
            df = splits[split]
            cls_set = {c[len(PROB_PREFIX):] for c in df.columns if c.startswith(PROB_PREFIX)}
            per_model_per_split[model_name][split] = cls_set
            per_split_sets.append(cls_set)
        per_model_classes[model_name] = (
            set.intersection(*per_split_sets) if per_split_sets else set()
        )

    if not per_model_classes:
        raise ValueError("No models provided; cannot infer classes.")

    common_all = set.intersection(*per_model_classes.values())
    if not common_all:
        # Detailed error: which class is missing from which model and on which split.
        # We list every (class, model, split) combination for diagnostic clarity.
        all_candidates: set = set()
        for cls_set in per_model_classes.values():
            all_candidates |= cls_set
        missing_details: List[str] = []
        for cls in sorted(all_candidates):
            for model_name in sorted(per_model_per_split):
                for split in SPLITS:
                    if cls not in per_model_per_split[model_name][split]:
                        missing_details.append(
                            f"  class '{cls}' missing from model '{model_name}' split '{split}'"
                        )
        raise ValueError(
            "No class is present in every model on every split (based on 'prob_*' columns). "
            "Class inference requires the class to be present on every split of every model.\n"
            "Per-model classes (intersection across splits):\n"
            + "\n".join(
                f"  {m}: {sorted(per_model_classes[m])}" for m in sorted(per_model_classes)
            )
            + "\nMissing (class, model, split) combinations:\n"
            + "\n".join(missing_details)
        )
    return sorted(common_all)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def f_beta(precision: float, recall: float, beta: float) -> float:
    """Standard F-beta score; returns 0.0 when both precision and recall are 0 to avoid 0/0."""
    if precision == 0.0 and recall == 0.0:
        return 0.0
    beta2 = beta * beta
    return (1.0 + beta2) * (precision * recall) / (beta2 * precision + recall)


def compute_class_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, Optional[float]]:
    """Compute per-class metrics at a fixed probability threshold.

    Rows with NaN target or NaN probability are dropped. AUROC is reported only when scikit-learn
    is available and the filtered targets contain both classes.
    """
    mask = ~(np.isnan(y_true) | np.isnan(y_prob))
    y_true = y_true[mask]
    y_prob = y_prob[mask]
    n = int(y_true.size)

    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = f_beta(precision, recall, 1.0)
    f2 = f_beta(precision, recall, 2.0)
    f3 = f_beta(precision, recall, 3.0)
    f4 = f_beta(precision, recall, 4.0)

    metrics: Dict[str, Optional[float]] = {
        "n_samples": n,
        "n_positive_true": int((y_true == 1).sum()),
        "n_positive_pred": int((y_pred == 1).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "f3": float(f3),
        "f4": float(f4),
    }

    if _SKLEARN_AVAILABLE and n > 0 and len(np.unique(y_true)) > 1:
        try:
            metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError as e:
            # E.g. only one class present in y_true after a non-trivial filter.
            metrics["auroc"] = None
            metrics["auroc_error"] = str(e)
    else:
        metrics["auroc"] = None

    return metrics


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def align_predictions(
    per_model: Dict[str, Dict[str, pl.DataFrame]],
    classes: List[str],
) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Outer-join per-(split, class) predictions across all models on ``spectrum_id``.

    Returns a nested dict ``{split: {cls: {'per_model': {model: (y_true, y_prob)},
    'merged': pl.DataFrame, 'ensemble': (y_true, y_prob)}}}``. The merged frame is the outer
    join on ``spectrum_id`` containing ``t_{model}`` (target) and ``p_{model}`` (probability)
    columns for every model; the simple ensemble is the null-aware mean of the per-model
    probabilities. The merged frame is retained so weighted ensembles can be computed on top of
    the same outer-joined rows without re-merging.
    """
    model_names = list(per_model.keys())
    out: Dict[str, Dict[str, Dict[str, object]]] = {split: {} for split in SPLITS}

    for split in SPLITS:
        for cls in classes:
            frames: List[pl.DataFrame] = []
            for model_name in model_names:
                df = per_model[model_name][split]
                tc = get_target_column(df, cls)
                pc = f"{PROB_PREFIX}{cls}"
                if pc not in df.columns:
                    raise ValueError(
                        f"Model '{model_name}' split '{split}': missing probability column "
                        f"'{pc}'. Available columns: {df.columns}"
                    )
                frames.append(
                    df.select(
                        pl.col("spectrum_id"),
                        pl.col(tc).cast(pl.Float64).alias(f"t_{model_name}"),
                        pl.col(pc).cast(pl.Float64).alias(f"p_{model_name}"),
                    )
                )

            merged: Optional[pl.DataFrame] = None
            for fr in frames:
                if merged is None:
                    merged = fr
                else:
                    merged = merged.join(fr, on="spectrum_id", how="full", coalesce=True)
            if merged is None:
                raise RuntimeError(
                    f"Internal error: no frames were built for split '{split}' class '{cls}'."
                )

            per_model_arrays: Dict[str, Dict[str, np.ndarray]] = {}
            for model_name in model_names:
                t = merged[f"t_{model_name}"].to_numpy().astype(np.float64)
                p = merged[f"p_{model_name}"].to_numpy().astype(np.float64)
                per_model_arrays[model_name] = {"y_true": t, "y_prob": p}

            t_cols = [f"t_{m}" for m in model_names]
            p_cols = [f"p_{m}" for m in model_names]
            # null-aware mean: count non-null per row, divide sum by count.
            prob_count_expr = pl.sum_horizontal(
                [(1 - pl.col(c).is_null().cast(NULL_INT32)) for c in p_cols]
            )
            prob_sum_expr = pl.sum_horizontal([pl.col(c) for c in p_cols])
            prob_mean_expr = (
                pl.when(prob_count_expr > 0)
                .then(prob_sum_expr / prob_count_expr)
                .otherwise(None)
                .alias("__y_prob")
            )
            ens = merged.select(
                pl.coalesce(t_cols).alias("__y_true"),
                prob_mean_expr,
            )
            y_true_ens = ens["__y_true"].to_numpy().astype(np.float64)
            y_prob_ens = ens["__y_prob"].to_numpy().astype(np.float64)
            out[split][cls] = {
                "per_model": per_model_arrays,
                "ensemble": {"y_true": y_true_ens, "y_prob": y_prob_ens},
                "merged": merged,
            }
    return out


# ---------------------------------------------------------------------------
# Ensemble (simple + weighted) and weights
# ---------------------------------------------------------------------------


def compute_weighted_ensemble_arrays(
    aligned: Dict[str, Dict[str, Dict[str, object]]],
    model_names: List[str],
    classes: List[str],
    weights: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute weighted-average ensemble arrays for the TEST split only.

    ``weights`` is a per-class dict ``{cls: {model: weight}}``; per-row null probabilities are
    skipped and the per-row weights are renormalized to sum to 1 over the contributing models.
    The target is the first non-null target across models (same as the simple ensemble).
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cls in classes:
        merged = aligned["test"][cls]["merged"]
        t_cols = [f"t_{m}" for m in model_names]
        p_cols = [f"p_{m}" for m in model_names]
        cls_weights = weights.get(cls, {})
        weight_list = [float(cls_weights.get(m, 0.0)) for m in model_names]

        weighted_sum_terms = []
        weight_sum_terms = []
        for c, w in zip(p_cols, weight_list):
            # Contribution is w * p when p is non-null, 0 otherwise.
            weighted_sum_terms.append(pl.col(c).fill_null(0.0) * w)
            weight_sum_terms.append(
                pl.when(pl.col(c).is_not_null()).then(w).otherwise(0.0)
            )
        weighted_sum_expr = pl.sum_horizontal(weighted_sum_terms)
        weight_sum_expr = pl.sum_horizontal(weight_sum_terms)
        weighted_mean_expr = (
            pl.when(weight_sum_expr > 0)
            .then(weighted_sum_expr / weight_sum_expr)
            .otherwise(None)
            .alias("__y_prob")
        )
        df = merged.select(
            pl.coalesce(t_cols).alias("__y_true"),
            weighted_mean_expr,
        )
        out[cls] = {
            "y_true": df["__y_true"].to_numpy().astype(np.float64),
            "y_prob": df["__y_prob"].to_numpy().astype(np.float64),
        }
    return out


def compute_ensemble_weights(
    per_model_metrics_val: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    classes: List[str],
    model_names: List[str],
    beta: float,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class, per-model weights from validation F-beta scores.

    Returns ``{class: {model: weight}}`` with weights normalized to sum to 1 per class. F-beta
    values of 0 or NaN for a class are treated as weight 0 (so the model is excluded from that
    class's weighted ensemble). If all models' F-beta are 0 or NaN for a class, falls back to
    equal weights (1/n_models) so the weighted ensemble degenerates to a simple mean.
    """
    n = len(model_names)
    equal_weight = 1.0 / n
    weights: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        raw: Dict[str, float] = {}
        for m in model_names:
            m_metrics = per_model_metrics_val[cls][m]
            precision = m_metrics.get("precision")
            recall = m_metrics.get("recall")
            if precision is None or recall is None:
                raw[m] = 0.0
                continue
            fbeta_val = f_beta(float(precision), float(recall), beta)
            if fbeta_val is None or (isinstance(fbeta_val, float) and np.isnan(fbeta_val)):
                raw[m] = 0.0
            else:
                raw[m] = max(0.0, float(fbeta_val))
        total = sum(raw.values())
        if total > 0.0:
            weights[cls] = {m: w / total for m, w in raw.items()}
        else:
            weights[cls] = {m: equal_weight for m in model_names}
    return weights


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------


def compute_per_model_metrics(
    aligned: Dict[str, Dict[str, Dict[str, object]]],
    classes: List[str],
    threshold: float,
) -> Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]]:
    """Compute per-model metrics for each (split, class)."""
    out: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = {}
    for split in SPLITS:
        out[split] = {}
        for cls in classes:
            per_model_metrics: Dict[str, Dict[str, Optional[float]]] = {}
            for model_name, arrays in aligned[split][cls]["per_model"].items():
                per_model_metrics[model_name] = compute_class_metrics(
                    arrays["y_true"], arrays["y_prob"], threshold
                )
            out[split][cls] = per_model_metrics
    return out


def compute_ensemble_metrics(
    aligned: Dict[str, Dict[str, Dict[str, object]]],
    classes: List[str],
    threshold: float,
    weighted_arrays_test: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    """Compute ensemble metrics for each (split, class).

    Returns ``{split: {cls: {ENSEMBLE_KEY: ..., ENSEMBLE_WEIGHTED_KEY: ...}}}``. The simple
    ensemble is always computed for every (split, class). The weighted ensemble is added only
    for the ``test`` split when ``weighted_arrays_test`` is provided.
    """
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {split: {} for split in SPLITS}
    for split in SPLITS:
        for cls in classes:
            out[split][cls] = {}
            ens_simple = aligned[split][cls]["ensemble"]
            out[split][cls][ENSEMBLE_KEY] = compute_class_metrics(
                ens_simple["y_true"], ens_simple["y_prob"], threshold
            )
            if weighted_arrays_test is not None and split == "test":
                wt = weighted_arrays_test[cls]
                out[split][cls][ENSEMBLE_WEIGHTED_KEY] = compute_class_metrics(
                    wt["y_true"], wt["y_prob"], threshold
                )
    return out


def combine_metrics(
    per_model_metrics: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]],
    ensemble_metrics: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    classes: List[str],
) -> Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]]:
    """Combine per-model and ensemble metrics into a single ``{split: {cls: {key: metrics}}}``."""
    out: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = {}
    for split in SPLITS:
        out[split] = {}
        for cls in classes:
            entry: Dict[str, Dict[str, Optional[float]]] = {}
            entry.update(per_model_metrics[split][cls])
            entry.update(ensemble_metrics[split][cls])
            out[split][cls] = entry
    return out


def compute_best_f1(
    metrics: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]],
    model_names: List[str],
    classes: List[str],
    weighted_ensemble: bool,
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, str]]]:
    """For each (split, class), find which contender has the highest F1.

    Contenders for the ``val`` split are ``model_names + [ENSEMBLE_KEY]``. For the ``test`` split
    ``ENSEMBLE_WEIGHTED_KEY`` is added as a contender when ``--weight-by-val`` is set. Returns
    ``(counts, winners)`` where ``counts[split][k]`` is the number of classes where key ``k`` won
    (or ``k == 'ties'`` for the number of tied classes), and ``winners[split][cls]`` is the name
    of the winning key, or the literal ``'tie'`` if multiple keys share the highest F1.
    """
    base_keys = list(model_names) + [ENSEMBLE_KEY]
    counts: Dict[str, Dict[str, int]] = {}
    winners: Dict[str, Dict[str, str]] = {}
    for split in SPLITS:
        split_keys = list(base_keys)
        if weighted_ensemble and split == "test":
            split_keys.append(ENSEMBLE_WEIGHTED_KEY)
        counts[split] = {k: 0 for k in split_keys}
        counts[split]["ties"] = 0
        winners[split] = {}
        for cls in classes:
            per_class = metrics[split][cls]
            f1_values = {k: float(per_class[k]["f1"] or 0.0) for k in split_keys}
            max_f1 = max(f1_values.values())
            tied = [k for k, v in f1_values.items() if v == max_f1]
            if len(tied) > 1:
                winners[split][cls] = "tie"
                counts[split]["ties"] += 1
            else:
                winner = tied[0]
                winners[split][cls] = winner
                counts[split][winner] += 1
    return counts, winners


def build_ensemble_weights_for_json(
    per_model_metrics: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    classes: List[str],
    model_names: List[str],
    beta: Optional[float],
    weighted_ensemble: bool,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Build the ``ensemble_weights`` structure for the JSON report.

    Layout: ``{split: {class: {model: weight}}}``. When ``--weight-by-val`` is not set, both
    ``val`` and ``test`` store ``1/n_models`` for every (class, model) pair. When it is set, the
    ``val`` key stores the normalized val F-beta weights (the SOURCE of the test weights) and
    the ``test`` key stores the same val-derived weights (which are applied to the test
    ensemble). The validation ensemble itself is always a simple mean; the val key here is the
    documentation of where the test weights come from.
    """
    n = len(model_names)
    equal_weight = 1.0 / n
    out: Dict[str, Dict[str, Dict[str, float]]] = {"val": {}, "test": {}}
    for cls in classes:
        if not weighted_ensemble:
            out["val"][cls] = {m: equal_weight for m in model_names}
            out["test"][cls] = {m: equal_weight for m in model_names}
        else:
            assert beta is not None
            raw: Dict[str, float] = {}
            for m in model_names:
                m_metrics = per_model_metrics[cls][m]
                precision = m_metrics.get("precision")
                recall = m_metrics.get("recall")
                if precision is None or recall is None:
                    raw[m] = 0.0
                    continue
                fbeta_val = f_beta(float(precision), float(recall), beta)
                if fbeta_val is None or (
                    isinstance(fbeta_val, float) and np.isnan(fbeta_val)
                ):
                    raw[m] = 0.0
                else:
                    raw[m] = max(0.0, float(fbeta_val))
            total = sum(raw.values())
            if total > 0.0:
                normalized = {m: w / total for m, w in raw.items()}
            else:
                normalized = {m: equal_weight for m in model_names}
            out["val"][cls] = normalized
            out["test"][cls] = normalized
    return out


def format_stdout_summary(
    threshold: float,
    model_names: List[str],
    classes: List[str],
    counts: Dict[str, Dict[str, int]],
    winners: Dict[str, Dict[str, str]],
    weighted_ensemble: bool,
    beta: Optional[float],
) -> str:
    """Build a human-readable summary string printed to stdout at the end of the run."""
    lines: List[str] = []
    lines.append(f"Threshold: {threshold}")
    lines.append(f"Models: {model_names}")
    lines.append(f"Classes compared: {classes}")
    if weighted_ensemble:
        lines.append(f"Weighted test ensemble: enabled (F{beta} weights from validation)")
    for split in SPLITS:
        lines.append(f"\n=== Split: {split} ===")
        contender_keys = list(model_names) + [ENSEMBLE_KEY]
        if weighted_ensemble and split == "test":
            contender_keys.append(ENSEMBLE_WEIGHTED_KEY)
        lines.append("Best-F1 wins per contender:")
        for key in contender_keys:
            lines.append(f"  {key}: {counts[split].get(key, 0)}")
        lines.append(f"  ties: {counts[split].get('ties', 0)}")
        lines.append("Classes won (or tied):")
        grouped: Dict[str, List[str]] = {k: [] for k in contender_keys + ["tie"]}
        for cls, w in winners[split].items():
            grouped.setdefault(w, []).append(cls)
        for key in contender_keys + ["tie"]:
            cls_list = grouped.get(key, [])
            if cls_list:
                lines.append(f"  {key} ({len(cls_list)}): {cls_list}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare 2+ fine-tuned GNN models by reading their prediction parquets. "
            "Computes per-class precision/recall/F1..F4/AUROC for each model and an ensemble "
            "(mean of per-model probabilities per spectrum_id). With --weight-by-val, weights "
            "are derived from validation F-beta and applied to the TEST ensemble only."
        )
    )
    parser.add_argument(
        "model_dirs",
        nargs="+",
        type=Path,
        help=(
            "Paths to 2+ log directories, e.g. logs/gnn_finetune/version_57 "
            "logs/gnn_finetune/version_63"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold used for the binary prediction (default: 0.5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ensemble_comparison.json"),
        help="Path to the output JSON file (default: ensemble_comparison.json).",
    )
    parser.add_argument(
        "--weight-by-val",
        nargs="?",
        const=1.0,
        default=None,
        type=float,
        metavar="BETA",
        help=(
            "If set, compute per-model weights from validation F-beta and apply the resulting "
            "per-class weights to the TEST ensemble only. The validation ensemble always uses a "
            "simple (unweighted) mean. If the flag is absent, both val and test ensembles use a "
            "simple mean. The optional BETA argument selects the F-beta variant (defaulting to "
            "1.0 for F1 when the flag is passed without a value, e.g. '--weight-by-val' or "
            "'--weight-by-val 2' for F2). F-beta values of 0 or NaN for a class are treated as "
            "weight 0 and excluded from that class's weighted ensemble; weights are then "
            "normalized to sum to 1 per class."
        ),
    )
    args = parser.parse_args()

    model_dirs: List[Path] = list(args.model_dirs)
    if len(model_dirs) < 2:
        print(
            f"Error: at least 2 model directories are required, got {len(model_dirs)}.",
            file=sys.stderr,
        )
        return 2

    threshold: float = args.threshold
    output_path: Path = args.output
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"--threshold must be in [0.0, 1.0]; got {threshold}. Predictions are probabilities "
            f"and the binary decision is ``prob >= threshold``."
        )

    weighted_ensemble: bool = args.weight_by_val is not None
    beta: Optional[float] = args.weight_by_val
    if weighted_ensemble and beta is not None and beta < 0.0:
        raise ValueError(
            f"--weight-by-val BETA must be >= 0.0 when provided; got {beta}."
        )

    for d in model_dirs:
        if not d.exists():
            print(f"Error: model directory does not exist: {d}", file=sys.stderr)
            return 2
        if not d.is_dir():
            print(f"Error: model path is not a directory: {d}", file=sys.stderr)
            return 2

    model_names = [model_name_from_path(d) for d in model_dirs]
    if len(set(model_names)) != len(model_names):
        from collections import Counter

        counts_local = Counter(model_names)
        dupes = sorted(n for n, c in counts_local.items() if c > 1)
        raise ValueError(
            f"Model directory names are not unique and would collide in the report: {dupes}. "
            f"Rename directories to distinct last-path components (e.g. 'version_57', 'version_63')."
        )

    per_model: Dict[str, Dict[str, pl.DataFrame]] = {}
    for d, name in zip(model_dirs, model_names):
        per_model[name] = load_model_predictions(d)

    classes = infer_common_classes(per_model)

    aligned = align_predictions(per_model, classes)
    per_model_metrics = compute_per_model_metrics(aligned, classes, threshold)

    # Compute weights from validation F-beta (only when --weight-by-val is set).
    weights: Optional[Dict[str, Dict[str, float]]] = None
    weighted_arrays_test: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    if weighted_ensemble:
        assert beta is not None
        weights = compute_ensemble_weights(
            per_model_metrics["val"], classes, model_names, beta
        )
        weighted_arrays_test = compute_weighted_ensemble_arrays(
            aligned, model_names, classes, weights
        )

    ensemble_metrics = compute_ensemble_metrics(
        aligned, classes, threshold, weighted_arrays_test
    )
    metrics = combine_metrics(per_model_metrics, ensemble_metrics, classes)

    counts, winners = compute_best_f1(
        metrics, model_names, classes, weighted_ensemble
    )

    ensemble_weights_json = build_ensemble_weights_for_json(
        per_model_metrics["val"], classes, model_names, beta, weighted_ensemble
    )

    report = {
        "threshold": float(threshold),
        "classes": classes,
        "models": model_names,
        "sklearn_available": _SKLEARN_AVAILABLE,
        "weighted_ensemble": weighted_ensemble,
        "weight_by_val_beta": (float(beta) if weighted_ensemble and beta is not None else None),
        "metrics": {
            split: {cls: metrics[split][cls] for cls in classes} for split in SPLITS
        },
        "best_f1_counts": counts,
        "best_f1_per_class": winners,
        "ensemble_weights": ensemble_weights_json,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=False)

    print(f"Wrote comparison report to {output_path}")
    print(
        format_stdout_summary(
            threshold, model_names, classes, counts, winners, weighted_ensemble, beta
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
