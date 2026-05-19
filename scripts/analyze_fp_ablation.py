#!/usr/bin/env python
"""Analysis script for fingerprint ablation false-prediction study.

For a given ablation case (where inference is on pred_FP), this script:
  1. Loads predictions and fingerprint data.
  2. Per class, identifies False Positives (FP), True Negatives (TN),
     False Negatives (FN), and True Positives (TP).
  3. Computes encoder error as 1 - cosine_similarity(true_FP, pred_FP).
  4. Compares FP vs TN and FN vs TP in terms of encoder error:
     - mean and variance
     - histograms (saved as PNG)
     - raw data (saved as parquet)

Can be run standalone via CLI or invoked automatically by tabpfn_fp_ablation.py.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


def _get_safe_cname(cname: str) -> str:
    import re
    return re.sub(r"[^\w\-]", "_", cname)


def _compute_cosine_error(true_fp: np.ndarray, pred_fp: np.ndarray) -> np.ndarray:
    """Compute encoder error as 1 - cosine_similarity per sample.

    Args:
        true_fp: (N, D) float32 array of ground-truth fingerprints.
        pred_fp: (N, D) float32 array of predicted fingerprints.

    Returns:
        (N,) float32 array of errors in [0, 2].
    """
    if true_fp.shape != pred_fp.shape:
        raise ValueError(
            f"Shape mismatch: true_fp {true_fp.shape} vs pred_fp {pred_fp.shape}"
        )

    # Normalize each vector
    true_norm = np.linalg.norm(true_fp, axis=1, keepdims=True)
    pred_norm = np.linalg.norm(pred_fp, axis=1, keepdims=True)

    # Avoid division by zero
    true_norm_safe = np.where(true_norm == 0, 1.0, true_norm)
    pred_norm_safe = np.where(pred_norm == 0, 1.0, pred_norm)

    true_unit = true_fp / true_norm_safe
    pred_unit = pred_fp / pred_norm_safe

    cos_sim = np.sum(true_unit * pred_unit, axis=1)
    # Clamp to [-1, 1] to handle numerical noise
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    error = 1.0 - cos_sim
    return error.astype(np.float32)


def _load_fingerprint_data(
    fingerprint_data_dir: Path,
    split: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load true_fp, pred_fp, and spectrum_ids for a split.

    Returns:
        (true_fp, pred_fp, spectrum_ids) as numpy arrays.
    """
    true_fp_path = fingerprint_data_dir / f"true_fp_{split}.npy"
    pred_fp_path = fingerprint_data_dir / f"pred_fp_{split}.npy"
    ids_path = fingerprint_data_dir / f"spectrum_ids_{split}.npy"

    for p in (true_fp_path, pred_fp_path, ids_path):
        if not p.exists():
            raise FileNotFoundError(f"Required fingerprint data file not found: {p}")

    true_fp = np.load(true_fp_path).astype(np.float32)
    pred_fp = np.load(pred_fp_path).astype(np.float32)
    spectrum_ids = np.load(ids_path).astype(np.int64)

    if not (len(true_fp) == len(pred_fp) == len(spectrum_ids)):
        raise ValueError(
            f"Length mismatch in fingerprint data for {split}: "
            f"true_fp={len(true_fp)}, pred_fp={len(pred_fp)}, ids={len(spectrum_ids)}"
        )

    return true_fp, pred_fp, spectrum_ids


def _load_predictions(results_dir: Path, split: str) -> pl.DataFrame:
    """Load predictions.parquet and filter to a specific split."""
    pred_path = results_dir / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")

    df = pl.read_parquet(pred_path)
    if "split" not in df.columns:
        raise ValueError(f"'split' column not found in {pred_path}")

    return df.filter(pl.col("split") == split)


def _get_class_columns(df: pl.DataFrame, class_name: str) -> Tuple[str, str, str, str]:
    """Return column names for a given class in the predictions dataframe."""
    safe_name = class_name.replace(" ", "_").replace("/", "_")
    # The safe name function in common_tabpfn uses regex [^\w\-] -> _
    import re
    safe_name = re.sub(r"[^\w\-]", "_", class_name)

    prob_col = f"prob_{safe_name}"
    pred_col = f"pred_{safe_name}"
    label_col = f"label_{safe_name}"
    in_bounds_col = f"in_bounds_{safe_name}"

    for col in (prob_col, pred_col, label_col, in_bounds_col):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in predictions. "
                f"Available columns: {df.columns}"
            )

    return prob_col, pred_col, label_col, in_bounds_col


def analyze_class(
    class_name: str,
    df: pl.DataFrame,
    true_fp: np.ndarray,
    pred_fp: np.ndarray,
    spectrum_ids: np.ndarray,
    output_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Analyze false predictions for a single class.

    Returns a dict with summary statistics, or None if insufficient data.
    """
    prob_col, pred_col, label_col, in_bounds_col = _get_class_columns(df, class_name)

    # Filter to in-bounds samples
    df_in = df.filter(pl.col(in_bounds_col))
    if len(df_in) == 0:
        logger.warning(f"[{class_name}] No in-bounds samples. Skipping.")
        return None

    # Align with fingerprint data by spectrum_id
    df_ids = df_in["spectrum_id"].to_numpy().astype(np.int64)
    pred_arr = df_in[pred_col].to_numpy().astype(np.int8)
    label_arr = df_in[label_col].to_numpy().astype(np.int8)

    # Build index mapping from spectrum_id to fingerprint row
    id_to_idx = {sid: i for i, sid in enumerate(spectrum_ids)}
    indices = np.array([id_to_idx[sid] for sid in df_ids if sid in id_to_idx])

    if len(indices) != len(df_ids):
        missing_count = len(df_ids) - len(indices)
        logger.warning(
            f"[{class_name}] {missing_count} spectrum_ids missing from fingerprint data. "
            f"Proceeding with {len(indices)} matched samples."
        )
        # Filter to matched IDs only
        matched_mask = np.isin(df_ids, spectrum_ids)
        df_ids = df_ids[matched_mask]
        pred_arr = pred_arr[matched_mask]
        label_arr = label_arr[matched_mask]
        indices = np.array([id_to_idx[sid] for sid in df_ids])

    true_fp_matched = true_fp[indices]
    pred_fp_matched = pred_fp[indices]
    errors = _compute_cosine_error(true_fp_matched, pred_fp_matched)

    # Identify groups
    fp_mask = (pred_arr == 1) & (label_arr == 0)
    tn_mask = (pred_arr == 0) & (label_arr == 0)
    fn_mask = (pred_arr == 0) & (label_arr == 1)
    tp_mask = (pred_arr == 1) & (label_arr == 1)

    n_fp = int(fp_mask.sum())
    n_tn = int(tn_mask.sum())
    n_fn = int(fn_mask.sum())
    n_tp = int(tp_mask.sum())

    if n_fp == 0 and n_fn == 0:
        logger.info(f"[{class_name}] No false predictions. Skipping analysis.")
        return None

    result = {
        "class": class_name,
        "n_fp": n_fp,
        "n_tn": n_tn,
        "n_fn": n_fn,
        "n_tp": n_tp,
    }

    # FP vs TN comparison
    if n_fp > 0 and n_tn > 0:
        fp_errors = errors[fp_mask]
        tn_errors = errors[tn_mask]
        result["fp_error_mean"] = float(np.mean(fp_errors))
        result["fp_error_var"] = float(np.var(fp_errors, ddof=1)) if len(fp_errors) > 1 else 0.0
        result["tn_error_mean"] = float(np.mean(tn_errors))
        result["tn_error_var"] = float(np.var(tn_errors, ddof=1)) if len(tn_errors) > 1 else 0.0
        result["fp_vs_tn_diff_mean"] = result["fp_error_mean"] - result["tn_error_mean"]

        # Save raw data
        raw_df = pl.DataFrame({
            "spectrum_id": df_ids[fp_mask].tolist() + df_ids[tn_mask].tolist(),
            "group": ["FP"] * n_fp + ["TN"] * n_tn,
            "encoder_error": fp_errors.tolist() + tn_errors.tolist(),
        })
        raw_path = output_dir / f"{_get_safe_cname(class_name)}_fp_vs_tn_raw.parquet"
        raw_df.write_parquet(raw_path)
        result["fp_vs_tn_raw_path"] = str(raw_path)

        # Histogram
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))
            bins = np.linspace(0, 2, 51)
            ax.hist(tn_errors, bins=bins, alpha=0.6, label=f"TN (n={n_tn})", density=True)
            ax.hist(fp_errors, bins=bins, alpha=0.6, label=f"FP (n={n_fp})", density=True)
            ax.set_xlabel("Encoder Error (1 - cosine similarity)")
            ax.set_ylabel("Density")
            ax.set_title(f"{class_name}: FP vs TN Encoder Error Distribution")
            ax.legend()
            ax.set_xlim(0, 2)
            fig.tight_layout()
            hist_path = output_dir / f"{_get_safe_cname(class_name)}_fp_vs_tn_histogram.png"
            fig.savefig(hist_path, dpi=150)
            plt.close(fig)
            result["fp_vs_tn_histogram_path"] = str(hist_path)
        except ImportError:
            logger.warning("matplotlib not available, skipping histogram generation.")
    else:
        logger.info(
            f"[{class_name}] Skipping FP vs TN: n_fp={n_fp}, n_tn={n_tn}"
        )

    # FN vs TP comparison
    if n_fn > 0 and n_tp > 0:
        fn_errors = errors[fn_mask]
        tp_errors = errors[tp_mask]
        result["fn_error_mean"] = float(np.mean(fn_errors))
        result["fn_error_var"] = float(np.var(fn_errors, ddof=1)) if len(fn_errors) > 1 else 0.0
        result["tp_error_mean"] = float(np.mean(tp_errors))
        result["tp_error_var"] = float(np.var(tp_errors, ddof=1)) if len(tp_errors) > 1 else 0.0
        result["fn_vs_tp_diff_mean"] = result["fn_error_mean"] - result["tp_error_mean"]

        # Save raw data
        raw_df = pl.DataFrame({
            "spectrum_id": df_ids[fn_mask].tolist() + df_ids[tp_mask].tolist(),
            "group": ["FN"] * n_fn + ["TP"] * n_tp,
            "encoder_error": fn_errors.tolist() + tp_errors.tolist(),
        })
        raw_path = output_dir / f"{_get_safe_cname(class_name)}_fn_vs_tp_raw.parquet"
        raw_df.write_parquet(raw_path)
        result["fn_vs_tp_raw_path"] = str(raw_path)

        # Histogram
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))
            bins = np.linspace(0, 2, 51)
            ax.hist(tp_errors, bins=bins, alpha=0.6, label=f"TP (n={n_tp})", density=True)
            ax.hist(fn_errors, bins=bins, alpha=0.6, label=f"FN (n={n_fn})", density=True)
            ax.set_xlabel("Encoder Error (1 - cosine similarity)")
            ax.set_ylabel("Density")
            ax.set_title(f"{class_name}: FN vs TP Encoder Error Distribution")
            ax.legend()
            ax.set_xlim(0, 2)
            fig.tight_layout()
            hist_path = output_dir / f"{_get_safe_cname(class_name)}_fn_vs_tp_histogram.png"
            fig.savefig(hist_path, dpi=150)
            plt.close(fig)
            result["fn_vs_tp_histogram_path"] = str(hist_path)
        except ImportError:
            logger.warning("matplotlib not available, skipping histogram generation.")
    else:
        logger.info(
            f"[{class_name}] Skipping FN vs TP: n_fn={n_fn}, n_tp={n_tp}"
        )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Analyze false predictions in fingerprint ablation study."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Path to a case results directory (e.g., output/case_1_pred_fp)",
    )
    parser.add_argument(
        "--fingerprint-data-dir",
        type=Path,
        required=True,
        help="Path to fingerprint_data directory containing true_fp_*.npy and pred_fp_*.npy",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save analysis outputs",
    )
    parser.add_argument(
        "--case-name",
        type=str,
        default="case",
        help="Name of the case for labeling outputs",
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["val", "test"],
        help="Splits to analyze",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output directory if it exists"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    if args.output_dir.exists() and not args.force:
        raise FileExistsError(
            f"Output directory {args.output_dir} already exists. "
            f"Use --force to overwrite."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load per-class metrics to discover which classes were evaluated
    # ------------------------------------------------------------------
    per_class_metrics_path = args.results_dir / "per_class_metrics.json"
    if not per_class_metrics_path.exists():
        raise FileNotFoundError(f"per_class_metrics.json not found in {args.results_dir}")

    with open(per_class_metrics_path, "r") as fh:
        per_class_metrics = json.load(fh)

    valid_classes = [
        cname
        for cname, m in per_class_metrics.items()
        if not m.get("insufficient_data")
    ]

    if not valid_classes:
        logger.warning("No valid classes found in per_class_metrics. Nothing to analyze.")
        return

    logger.info(f"Analyzing {len(valid_classes)} classes: {valid_classes}")

    # ------------------------------------------------------------------
    # Analyze each split
    # ------------------------------------------------------------------
    all_results: List[Dict[str, Any]] = []

    for split in args.eval_splits:
        logger.info(f"\nAnalyzing {split} split...")

        # Load fingerprint data for this split
        try:
            true_fp, pred_fp, spectrum_ids = _load_fingerprint_data(
                args.fingerprint_data_dir, split
            )
        except FileNotFoundError as exc:
            logger.warning(f"Skipping {split}: {exc}")
            continue

        # Load predictions for this split
        try:
            df = _load_predictions(args.results_dir, split)
        except (FileNotFoundError, ValueError) as exc:
            logger.warning(f"Skipping {split}: {exc}")
            continue

        split_output_dir = args.output_dir / split
        split_output_dir.mkdir(parents=True, exist_ok=True)

        for class_name in valid_classes:
            try:
                result = analyze_class(
                    class_name=class_name,
                    df=df,
                    true_fp=true_fp,
                    pred_fp=pred_fp,
                    spectrum_ids=spectrum_ids,
                    output_dir=split_output_dir,
                )
                if result is not None:
                    result["split"] = split
                    result["case_name"] = args.case_name
                    all_results.append(result)
            except Exception as exc:
                logger.error(f"[{class_name}] Analysis failed: {exc}", exc_info=True)

    # ------------------------------------------------------------------
    # Save combined summary
    # ------------------------------------------------------------------
    if all_results:
        summary_df = pl.DataFrame(all_results)
        summary_path = args.output_dir / "analysis_summary.parquet"
        summary_df.write_parquet(summary_path)
        logger.info(f"Analysis summary saved to {summary_path}")

        # Also save as CSV for easy viewing
        csv_path = args.output_dir / "analysis_summary.csv"
        summary_df.write_csv(csv_path)
        logger.info(f"Analysis summary CSV saved to {csv_path}")
    else:
        logger.info("No analysis results generated.")

    logger.info(f"Analysis complete. Outputs in {args.output_dir}")


if __name__ == "__main__":
    main()
