#!/usr/bin/env python
"""Compare 2+ fine-tuned GNN models by reading their prediction parquets and computing per-class metrics.

Reads predictions for the ``val`` and ``test`` splits, supports two parquet layouts:

1. ``{split}_predictions.parquet`` with columns ``target_{cls}`` / ``pred_{cls}`` / ``prob_{cls}``.
2. ``predictions.parquet`` with a ``split`` column and columns ``label_{cls}`` / ``pred_{cls}`` /
   ``prob_{cls}`` (the ground-truth column is named ``label_{cls}`` instead of ``target_{cls}``).

Computes per-class, per-split, per-model metrics (precision, recall, F1, F2, F3, F4, AUROC) and
additionally an ensemble of the models formed by averaging per-class probabilities per
``spectrum_id``. Writes a JSON report and prints a textual summary to stdout.

Usage::

    python scripts/compare_finetuned_models.py \
        logs/gnn_finetune/version_57 \
        logs/gnn_finetune/version_63 \
        --threshold 0.5 \
        --output ensemble_comparison.json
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
# Alignment and ensemble
# ---------------------------------------------------------------------------


def build_aligned_arrays(
    per_model: Dict[str, Dict[str, pl.DataFrame]],
    classes: List[str],
) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Outer-join per-(split, class) predictions across all models on ``spectrum_id``.

    Returns a nested dict ``{split: {cls: {'per_model': {model: (y_true, y_prob)},
    'ensemble': (y_true, y_prob)}}}``. The ensemble probability is the mean of available model
    probabilities (skipping nulls); the ensemble target is the first non-null target across models.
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
            }
    return out


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------


def compute_all_metrics(
    aligned: Dict[str, Dict[str, Dict[str, object]]],
    classes: List[str],
    threshold: float,
) -> Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]]:
    """Compute per-class, per-split, per-model and ensemble metrics.

    Returns ``{split: {cls: {model_or_ENSEMBLE_KEY: metrics_dict}}}``.
    """
    out: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]] = {}
    for split in SPLITS:
        out[split] = {}
        for cls in classes:
            entry = aligned[split][cls]
            per_model_metrics: Dict[str, Dict[str, Optional[float]]] = {}
            for model_name, arrays in entry["per_model"].items():
                per_model_metrics[model_name] = compute_class_metrics(
                    arrays["y_true"], arrays["y_prob"], threshold
                )
            ens_arrays = entry["ensemble"]
            per_model_metrics[ENSEMBLE_KEY] = compute_class_metrics(
                ens_arrays["y_true"], ens_arrays["y_prob"], threshold
            )
            out[split][cls] = per_model_metrics
    return out


def compute_best_f1(
    metrics: Dict[str, Dict[str, Dict[str, Dict[str, Optional[float]]]]],
    model_names: List[str],
    classes: List[str],
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, str]]]:
    """For each (split, class), find which model/ensemble has the highest F1.

    Counts ties explicitly. Returns ``(counts, winners)`` where ``counts[split][k]`` is the number
    of classes where key ``k`` won (or ``k == 'ties'`` for the number of tied classes), and
    ``winners[split][cls]`` is the name of the winning key, or the literal ``'tie'`` if multiple
    keys share the highest F1.
    """
    all_keys = model_names + [ENSEMBLE_KEY]
    counts: Dict[str, Dict[str, int]] = {}
    winners: Dict[str, Dict[str, str]] = {}
    for split in SPLITS:
        counts[split] = {k: 0 for k in all_keys}
        counts[split]["ties"] = 0
        winners[split] = {}
        for cls in classes:
            per_class = metrics[split][cls]
            f1_values = {k: float(per_class[k]["f1"] or 0.0) for k in all_keys}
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


def format_stdout_summary(
    threshold: float,
    model_names: List[str],
    classes: List[str],
    counts: Dict[str, Dict[str, int]],
    winners: Dict[str, Dict[str, str]],
) -> str:
    """Build a human-readable summary string printed to stdout at the end of the run."""
    lines: List[str] = []
    lines.append(f"Threshold: {threshold}")
    lines.append(f"Models: {model_names}")
    lines.append(f"Classes compared: {classes}")
    for split in SPLITS:
        lines.append(f"\n=== Split: {split} ===")
        lines.append("Best-F1 wins per model:")
        for key in model_names + [ENSEMBLE_KEY]:
            lines.append(f"  {key}: {counts[split].get(key, 0)}")
        lines.append(f"  ties: {counts[split].get('ties', 0)}")
        lines.append("Classes won (or tied):")
        grouped: Dict[str, List[str]] = {k: [] for k in model_names + [ENSEMBLE_KEY, "tie"]}
        for cls, w in winners[split].items():
            grouped.setdefault(w, []).append(cls)
        for key in model_names + [ENSEMBLE_KEY, "tie"]:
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
            "(mean of per-model probabilities per spectrum_id)."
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

    aligned = build_aligned_arrays(per_model, classes)
    metrics = compute_all_metrics(aligned, classes, threshold)
    counts, winners = compute_best_f1(metrics, model_names, classes)

    report = {
        "threshold": float(threshold),
        "classes": classes,
        "models": model_names,
        "sklearn_available": _SKLEARN_AVAILABLE,
        "metrics": {
            split: {cls: metrics[split][cls] for cls in classes} for split in SPLITS
        },
        "best_f1_counts": counts,
        "best_f1_per_class": winners,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, sort_keys=False)

    print(f"Wrote comparison report to {output_path}")
    print(format_stdout_summary(threshold, model_names, classes, counts, winners))
    return 0


if __name__ == "__main__":
    sys.exit(main())
