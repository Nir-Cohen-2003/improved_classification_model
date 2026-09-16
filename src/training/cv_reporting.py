"""Report-only publication for persisted list-exclude CV probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _metric(y: np.ndarray, score: np.ndarray, valid: np.ndarray, threshold: float) -> dict[str, Any]:
    mask = valid.astype(bool)
    if not mask.any():
        return {"status": "unavailable", "n_valid": 0, "threshold": threshold}
    yt, st = y[mask].astype(int), score[mask]
    pred = (st >= threshold).astype(int)
    result: dict[str, Any] = {"status": "available", "n_valid": int(mask.sum()), "threshold": threshold, "precision": float(precision_score(yt, pred, zero_division=0)), "recall": float(recall_score(yt, pred, zero_division=0)), "f1": float(f1_score(yt, pred, zero_division=0))}
    result["pr_auc"] = float(average_precision_score(yt, st)) if np.unique(yt).size > 1 or yt.sum() else None
    result["auroc"] = float(roc_auc_score(yt, st)) if np.unique(yt).size > 1 else None
    return result


def publish_cv_report(*, probabilities_path: str | Path, output_dir: str | Path, threshold: float = 0.5, labels_path: str | Path | None = None, target_names: list[str] | None = None) -> Path:
    """Render metrics and thresholded predictions without loading or fitting models."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"CV report threshold must be a finite non-boolean number in [0,1]; actual={threshold!r}.")
    probabilities = pl.read_parquet(probabilities_path)
    if target_names is None:
        target_names = [column.removeprefix("score_") for column in probabilities.columns if column.startswith("score_")]
    if not target_names:
        raise ValueError(f"CV probability artifact has no score columns: columns={probabilities.columns!r}.")
    labels = pl.read_parquet(labels_path) if labels_path is not None else probabilities
    if labels_path is not None:
        join_key = next((key for key in ("spectrum_id", "mol_label") if key in probabilities.columns and key in labels.columns), None)
        if join_key is None:
            raise ValueError(f"CV report labels must share spectrum_id or mol_label with probabilities: probability_columns={probabilities.columns!r}, label_columns={labels.columns!r}.")
        if labels[join_key].n_unique() != labels.height:
            raise ValueError(f"CV report labels contain duplicate join IDs: key={join_key!r}, rows={labels.height}, unique={labels[join_key].n_unique()}.")
        labels = probabilities.select(join_key).join(labels, on=join_key, how="left", validate="1:1")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report_rows: dict[str, Any] = {}
    output = probabilities.clone()
    for name in target_names:
        score_col, label_col = f"score_{name}", f"label_{name}"
        if score_col not in probabilities.columns:
            raise ValueError(f"CV probability artifact is missing score column={score_col!r}.")
        if label_col not in labels.columns:
            report_rows[name] = {"status": "unavailable", "n_valid": 0, "threshold": float(threshold), "reason": "ground_truth_label_missing"}
            continue
        y = labels[label_col].to_numpy()
        possible_col = f"possible_{name}"
        # Feasibility is a validity mask only; it must never be treated as y.
        valid = labels[possible_col].to_numpy().astype(bool) if possible_col in labels.columns else np.ones(len(y), dtype=bool)
        score = probabilities[score_col].to_numpy()
        if len(y) != len(score):
            raise ValueError(f"CV report labels/probabilities row mismatch class={name!r}: labels={len(y)}, scores={len(score)}.")
        report_rows[name] = _metric(y, score, valid, float(threshold))
        output = output.with_columns((pl.col(score_col) >= float(threshold)).cast(pl.Int8).alias(f"prediction_{name}"))
    output.write_parquet(root / "predictions.parquet")
    (root / "per_class_metrics.json").write_text(json.dumps(report_rows, indent=2, sort_keys=True) + "\n")
    aggregate_values = [item["f1"] for item in report_rows.values() if item.get("status") == "available"]
    aggregate = {"status": "available" if aggregate_values else "unavailable", "macro_f1": float(np.mean(aggregate_values)) if aggregate_values else None, "n_classes": len(report_rows)}
    (root / "aggregate_metrics.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    manifest = {"schema": "list-exclude-cv-report-v1", "probabilities_path": str(Path(probabilities_path).resolve()), "threshold_strategy": "fixed", "positive_threshold": float(threshold), "threshold_source": "configured", "target_names": target_names, "per_class_metrics": "per_class_metrics.json", "aggregate_metrics": "aggregate_metrics.json", "predictions": "predictions.parquet"}
    manifest["report_id"] = _digest(manifest)
    (root / "report_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return root / "report_manifest.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Report persisted CV scores without refitting")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--probabilities", default=None)
    parser.add_argument("--labels", default=None)
    args = parser.parse_args(argv)
    root = Path(args.run_dir)
    probabilities = Path(args.probabilities) if args.probabilities else root / "evaluation" / "probabilities.parquet"
    publish_cv_report(probabilities_path=probabilities, output_dir=root / "reports" / f"threshold_{args.threshold:g}", threshold=args.threshold, labels_path=args.labels)


if __name__ == "__main__":
    main()
