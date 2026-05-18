#!/usr/bin/env python
"""Ensemble a finetuned GNN classifier with pre-computed TabICL/TabPFN predictions.

Weights are derived from per-class validation F1 scores. The ensemble is restricted
to the classes the finetuned model was trained on.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.special
import yaml
from sklearn.metrics import f1_score

from src.common_tabpfn import (
    _compute_split_metrics,
    _get_safe_cname,
    _resolve_graphs_dir,
    _resolve_targets_dir,
    compute_aggregate_metrics,
    extract_embeddings,
    load_configs_from_checkpoint,
    load_model,
    save_predictions,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Ensemble finetuned GNN with pre-computed TabICL/TabPFN predictions."
    )
    parser.add_argument(
        "--finetuned-checkpoint",
        type=Path,
        required=True,
        help="Directory with finetuned best_model.ckpt and configs_used.json",
    )
    parser.add_argument(
        "--tabpfn-results-dir",
        type=Path,
        required=True,
        help="Directory containing predictions.parquet from a prior tabpfn_classify.py run",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="YAML data config used during training (for LMDB paths)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Where to save ensemble outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for the finetuned model",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for GNN embedding extraction",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for computing F1 on validation",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output dir",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    if args.output_dir.exists() and not args.force:
        raise FileExistsError(
            f"Output directory {args.output_dir} already exists. Use --force to overwrite."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load configs and resolve target names
    # ------------------------------------------------------------------
    logger.info("Loading configs from finetuned checkpoint...")
    configs = load_configs_from_checkpoint(args.finetuned_checkpoint)
    target_names = configs["training_config"].get("target_classes")
    if target_names is None:
        target_names = FLAT_CLASSES
        logger.info(
            f"target_classes not found in checkpoint config; falling back to FLAT_CLASSES "
            f"({len(target_names)} classes)."
        )
    else:
        logger.info(f"Target classes from checkpoint: {len(target_names)} classes.")

    # ------------------------------------------------------------------
    # 2. Load finetuned model
    # ------------------------------------------------------------------
    logger.info("Loading finetuned model...")
    model, model_type, _, bounds, extract_fn, embed_dim = load_model(
        args.finetuned_checkpoint, args.device, embedding_source="head"
    )
    logger.info(
        f"Loaded {model_type} checkpoint. embedding_source='head', embed_dim={embed_dim}."
    )

    # ------------------------------------------------------------------
    # 3. Resolve LMDB directories (same logic as tabpfn_classify.py)
    # ------------------------------------------------------------------
    with open(args.data_config, "r") as fh:
        raw_config = yaml.safe_load(fh)

    if raw_config is None:
        raise ValueError(f"data_config '{args.data_config}' is empty.")

    data_config_dict = raw_config.get("data_config", raw_config)

    lmdb_dir_str = data_config_dict.get("lmdb_dir")
    if lmdb_dir_str:
        lmdb_dir = Path(lmdb_dir_str)
    else:
        lmdb_dir = Path("data/lmdb_splits")
        logger.info(
            f"data_config does not contain 'lmdb_dir'; falling back to default: {lmdb_dir}"
        )

    if not lmdb_dir.exists():
        raise FileNotFoundError(
            f"lmdb_dir does not exist: {lmdb_dir}. "
            f"Please ensure the data preparation step has been run."
        )

    lmdb_graph_dir = _resolve_graphs_dir(lmdb_dir)

    # Determine annotation type (always all_classes for class-level evaluation)
    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    annotation_dir = _resolve_targets_dir(
        lmdb_graph_dir,
        expected_ann_col,
        data_config=configs["data_config"],
        target_annotation=target_annotation,
        targets_dir_override=None,
    )
    logger.info(f"Using LMDB graphs: {lmdb_graph_dir}")
    logger.info(f"Using annotations: {annotation_dir}")

    # ------------------------------------------------------------------
    # 4. Extract val and test logits (and train for ids alignment)
    # ------------------------------------------------------------------
    logger.info("Extracting embeddings...")
    ft_data: dict[str, dict] = {}
    ids_per_split: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        logger.info(f"  Processing {split}...")
        X, y, pt, ids = extract_embeddings(
            extract_fn,
            lmdb_graph_dir,
            annotation_dir,
            split,
            target_names,
            args.batch_size,
            args.device,
            annotation_type=target_annotation,
        )
        ft_data[split] = {
            "logits": X,
            "y": y,
            "pt": pt,
            "ids": ids,
        }
        ids_per_split[split] = ids
        logger.info(
            f"  {split}: logits={X.shape}, y={y.shape}, pt={pt.shape}, ids={ids.shape}"
        )

    # Apply sigmoid to get probabilities
    for split in ("train", "val", "test"):
        ft_data[split]["probs"] = scipy.special.expit(ft_data[split]["logits"])

    # ------------------------------------------------------------------
    # 5. Load TabICL predictions
    # ------------------------------------------------------------------
    tabpfn_parquet_path = args.tabpfn_results_dir / "predictions.parquet"
    if not tabpfn_parquet_path.exists():
        raise FileNotFoundError(
            f"TabICL predictions not found: {tabpfn_parquet_path}. "
            f"Please run tabpfn_classify.py first."
        )
    tab_df = pl.read_parquet(tabpfn_parquet_path)
    logger.info(f"Loaded TabICL predictions: {tab_df.shape}")

    # ------------------------------------------------------------------
    # 6. Ensemble per class
    # ------------------------------------------------------------------
    per_class_metrics: dict[str, dict] = {}
    all_predictions: dict[str, dict[str, dict]] = {}
    eval_splits = ["val", "test"]

    for class_idx, class_name in enumerate(target_names):
        safe_name = _get_safe_cname(class_name)
        logger.info(
            f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )

        # --- Build finetuned DataFrames for val and test ---
        ft_dfs: dict[str, pl.DataFrame] = {}
        for split in eval_splits:
            y_arr = ft_data[split]["y"]
            pt_arr = ft_data[split]["pt"]
            labels = (
                y_arr[:, class_idx]
                if y_arr.ndim == 2
                else y_arr
            )
            in_bounds = (
                pt_arr[:, class_idx]
                if pt_arr.ndim == 2
                else pt_arr
            )
            ft_dfs[split] = pl.DataFrame({
                "spectrum_id": ft_data[split]["ids"],
                "prob_ft": ft_data[split]["probs"][:, class_idx],
                "label": labels,
                "in_bounds": in_bounds,
            })

        # --- Build TabICL DataFrames for val and test ---
        tab_col_prob = f"prob_{safe_name}"
        tab_col_label = f"label_{safe_name}"
        tab_col_in_bounds = f"in_bounds_{safe_name}"

        tab_dfs: dict[str, pl.DataFrame] = {}
        for split in eval_splits:
            split_df = tab_df.filter(pl.col("split") == split)
            # Select only the columns we need; rename for easier handling
            select_cols = ["spectrum_id"]
            rename_map: dict[str, str] = {}
            if tab_col_prob in split_df.columns:
                select_cols.append(tab_col_prob)
                rename_map[tab_col_prob] = "prob_tab"
            if tab_col_label in split_df.columns:
                select_cols.append(tab_col_label)
                rename_map[tab_col_label] = "label_tab"
            if tab_col_in_bounds in split_df.columns:
                select_cols.append(tab_col_in_bounds)
                rename_map[tab_col_in_bounds] = "in_bounds_tab"

            tab_dfs[split] = split_df.select(select_cols).rename(rename_map)

        # --- Join finetuned and TabICL on spectrum_id ---
        joined: dict[str, pl.DataFrame] = {}
        for split in eval_splits:
            joined[split] = ft_dfs[split].join(
                tab_dfs[split], on="spectrum_id", how="left"
            )

        # --- Determine weights from val split ---
        val_df = joined["val"]
        prob_tab_val = val_df["prob_tab"].fill_null(0.0).to_numpy()

        if tab_col_prob not in tab_df.columns:
            logger.warning(
                f"[{class_name}] TabICL column '{tab_col_prob}' missing. "
                f"Using finetuned only."
            )
            w_ft = 1.0
            w_tab = 0.0
        elif np.all(prob_tab_val == 0.0):
            logger.warning(
                f"[{class_name}] TabICL probabilities are all-zero. "
                f"Using finetuned only."
            )
            w_ft = 1.0
            w_tab = 0.0
        else:
            mask_val = val_df["in_bounds"].to_numpy() > 0.5
            if mask_val.sum() == 0:
                logger.warning(
                    f"[{class_name}] val: 0 in-bounds samples. "
                    f"Using equal weights."
                )
                w_ft = 1.0
                w_tab = 1.0
            else:
                y_true_val = val_df["label"].to_numpy()[mask_val]
                prob_ft_val = val_df["prob_ft"].to_numpy()[mask_val]
                prob_tab_val_masked = prob_tab_val[mask_val]

                f1_ft = float(
                    f1_score(
                        y_true_val,
                        (prob_ft_val >= args.threshold).astype(np.int64),
                        zero_division=0,
                    )
                )
                f1_tab = float(
                    f1_score(
                        y_true_val,
                        (prob_tab_val_masked >= args.threshold).astype(np.int64),
                        zero_division=0,
                    )
                )

                w_ft = max(f1_ft, 0.0)
                w_tab = max(f1_tab, 0.0)
                if w_ft == 0.0 and w_tab == 0.0:
                    w_ft = 1.0
                    w_tab = 1.0
                logger.info(
                    f"[{class_name}] val F1 — finetuned: {f1_ft:.4f}, "
                    f"TabICL: {f1_tab:.4f} | weights: ft={w_ft:.4f}, tab={w_tab:.4f}"
                )

        # --- Compute ensemble predictions for val and test ---
        for split in eval_splits:
            split_df = joined[split]
            prob_ft = split_df["prob_ft"].to_numpy()
            prob_tab = split_df["prob_tab"].fill_null(0.0).to_numpy()

            ensemble_prob = (w_ft * prob_ft + w_tab * prob_tab) / (w_ft + w_tab)
            ensemble_pred = (ensemble_prob >= args.threshold).astype(np.int8)

            labels = split_df["label"].to_numpy().astype(np.int8)
            in_bounds = split_df["in_bounds"].to_numpy()
            if in_bounds.dtype != bool:
                in_bounds = in_bounds > 0.5

            if class_name not in all_predictions:
                all_predictions[class_name] = {}
            all_predictions[class_name][split] = {
                "probs": ensemble_prob.astype(np.float32),
                "preds": ensemble_pred,
                "labels": labels,
                "in_bounds": in_bounds,
            }

            # Compute per-class metrics
            if in_bounds.sum() > 0:
                m = _compute_split_metrics(
                    labels[in_bounds], ensemble_prob[in_bounds], args.threshold
                )
                if m is not None:
                    if class_name not in per_class_metrics:
                        per_class_metrics[class_name] = {}
                    per_class_metrics[class_name][split] = m
            else:
                logger.info(
                    f"[{class_name}] {split}: 0 in-bounds samples, skipping metrics."
                )

    # ------------------------------------------------------------------
    # 7. Compute aggregate metrics
    # ------------------------------------------------------------------
    logger.info("Computing aggregate metrics...")
    aggregate_metrics = compute_aggregate_metrics(
        per_class_metrics, all_predictions, eval_splits=eval_splits
    )

    # ------------------------------------------------------------------
    # 8. Save outputs
    # ------------------------------------------------------------------
    logger.info("Saving results...")

    # Pass empty train arrays since we only ensemble val/test
    ids_per_split["train"] = np.array([], dtype=np.int64)

    save_predictions(
        all_predictions,
        target_names,
        ids_per_split,
        args.output_dir / "ensemble_predictions.parquet",
    )

    with open(args.output_dir / "per_class_metrics.json", "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)

    with open(args.output_dir / "aggregate_metrics.json", "w") as fh:
        json.dump(aggregate_metrics, fh, indent=2, default=str)

    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
