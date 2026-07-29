#!/usr/bin/env python
"""One-off script to report TabPFN ensemble performance for amphetamine from version_76."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
VERSION_DIR = Path("logs/gnn_finetune/version_76")
ENSEMBLE_DIR = VERSION_DIR / "ensemble_instances" / "amphetamine"
# Historical one-off path migrated to the retained ordinary method naming.
SPLIT_DIR = Path("data/lmdb_splits/tokens_<source-hash>/bitbirch_stratified_<fractions>_<seed>")
ANN_DIR = SPLIT_DIR / "all_classes_941e2a20"

CLASS_NAME = "amphetamine"
CLASS_IDX = 0  # amphetamine is index 0 in FLAT_CLASSES
THRESHOLD = 0.5
BETA = 4.0


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, beta: float):
    if len(y_true) == 0:
        return None

    y_pred = (y_prob >= threshold).astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    if n_pos == 0 and n_neg == 0:
        return None

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fbeta_val = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fbeta": fbeta_val,
        "auroc": auroc,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_in_bounds": len(y_true),
        "threshold": threshold,
        "beta": beta,
    }


def main():
    print(f"TabPFN Ensemble Performance for class: {CLASS_NAME}")
    print(f"Checkpoint: {VERSION_DIR}")
    print("=" * 60)

    # Count ensemble instances
    instance_files = sorted(ENSEMBLE_DIR.glob("instance_*.npy"))
    n_instances = len(set(f.name.split("_")[1] for f in instance_files)) // 3  # train/val/test per instance
    # More robust counting
    instance_ids = set()
    for f in instance_files:
        parts = f.name.split("_")
        if len(parts) >= 3 and parts[1].isdigit():
            instance_ids.add(int(parts[1]))
    n_instances = len(instance_ids)
    print(f"Ensemble instances: {n_instances}")
    print()

    for split in ("train", "val", "test"):
        # Load averaged probabilities
        prob_path = ENSEMBLE_DIR / f"averaged_{split}.npy"
        if not prob_path.exists():
            print(f"[{split}] Averaged probabilities not found: {prob_path}")
            continue

        probs = np.load(prob_path)

        # Load annotations
        ann_path = ANN_DIR / f"{split}.parquet"
        if not ann_path.exists():
            print(f"[{split}] Annotations not found: {ann_path}")
            continue

        ann_df = pl.read_parquet(ann_path)

        # Extract labels and possible_targets for this class
        annotation_column = "mol_annotation_all_classes"
        if annotation_column not in ann_df.columns:
            raise ValueError(
                f"{ann_path} is missing validated target annotation {annotation_column!r}; "
                f"available columns={ann_df.columns}. Raw universal labels are not accepted."
            )
        labels = np.array([row[CLASS_IDX] for row in ann_df[annotation_column].to_list()], dtype=np.float32)
        possible_targets = np.array([row[CLASS_IDX] for row in ann_df["possible_targets"].to_list()], dtype=np.float32)

        # Verify alignment
        if len(probs) != len(labels):
            raise ValueError(
                f"Length mismatch in {split}: probs={len(probs)}, labels={len(labels)}"
            )

        # Apply in-bounds mask
        mask = possible_targets > 0.5
        y_true = labels[mask].astype(np.int64)
        y_prob = probs[mask]

        print(f"[{split}] Total samples: {len(labels)}, In-bounds: {mask.sum()}, Positives: {int((labels == 1).sum())}")

        if mask.sum() == 0:
            print(f"[{split}] No in-bounds samples. Skipping metrics.")
            continue

        m = _compute_metrics(y_true, y_prob, THRESHOLD, BETA)
        if m is None:
            print(f"[{split}] Could not compute metrics.")
            continue

        print(f"[{split}] Metrics (threshold={THRESHOLD}, beta={BETA}):")
        print(f"  Precision:  {m['precision']:.4f}")
        print(f"  Recall:     {m['recall']:.4f}")
        print(f"  F1:         {m['f1']:.4f}")
        print(f"  F-beta:     {m['fbeta']:.4f}")
        print(f"  AUROC:      {m['auroc']:.4f}" if m['auroc'] is not None else "  AUROC:      N/A (single class)")
        print(f"  N_pos:      {m['n_pos']}")
        print(f"  N_neg:      {m['n_neg']}")
        print()

    # Also report per-instance statistics (mean/std of predictions)
    print("=" * 60)
    print("Per-instance prediction statistics (test split):")
    test_instance_files = sorted(ENSEMBLE_DIR.glob("instance_*_test.npy"))
    instance_means = []
    for f in test_instance_files:
        arr = np.load(f)
        instance_means.append(arr.mean())
    if instance_means:
        print(f"  Mean of instance means: {np.mean(instance_means):.6f}")
        print(f"  Std of instance means:  {np.std(instance_means):.6f}")
        print(f"  Min instance mean:      {np.min(instance_means):.6f}")
        print(f"  Max instance mean:      {np.max(instance_means):.6f}")


if __name__ == "__main__":
    main()
