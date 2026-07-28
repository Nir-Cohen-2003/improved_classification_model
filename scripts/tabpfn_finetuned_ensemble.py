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
    _build_data_config_for_lmdb,
    _compute_metrics_at_threshold,
    _compute_split_metrics,
    _get_safe_cname,
    _resolve_graphs_dir,
    _resolve_split_dir,
    _resolve_targets_dir,
    compute_aggregate_metrics,
    extract_embeddings,
    load_configs_from_checkpoint,
    load_model,
    save_predictions,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def _combined_valid_mask(finetuned_valid: np.ndarray, tabpfn_valid: np.ndarray) -> np.ndarray:
    """Exclude rows invalid for either source before scoring or weighting."""
    ft = np.asarray(finetuned_valid, dtype=bool)
    tab = np.asarray(tabpfn_valid, dtype=bool)
    if ft.shape != tab.shape:
        raise ValueError(
            f"Finetuned and TabPFN validity masks must have the same shape; "
            f"got finetuned={ft.shape}, tabpfn={tab.shape}."
        )
    return ft & tab


def _align_finetuned_to_prediction_ids(
    ft_data: dict[str, dict],
    annotation_dir: Path,
    split_names: tuple[str, ...],
    id_col_name: str,
) -> None:
    """Align finetuned rows to the identifier emitted by the TabPFN manifest.

    Independent-binary training pools spectra before fitting, so a manifest
    keyed by ``mol_label`` requires the finetuned probabilities and targets to
    be reduced to the same molecule rows before the join.
    """
    for split in split_names:
        source_ids = np.asarray(ft_data[split]["ids"])
        if len(np.unique(source_ids)) != len(source_ids) and id_col_name == "spectrum_id":
            raise ValueError(
                f"Finetuned {split} spectrum_id values are not unique; "
                f"count={len(source_ids)}, unique={len(np.unique(source_ids))}."
            )
        if id_col_name == "spectrum_id":
            continue
        ann_path = annotation_dir / f"{split}.parquet"
        annotation = pl.read_parquet(ann_path, columns=["spectrum_id", id_col_name])
        if annotation["spectrum_id"].n_unique() != annotation.height:
            raise ValueError(
                f"Source annotations {ann_path} contain duplicate spectrum_id values: "
                f"rows={annotation.height}, unique={annotation['spectrum_id'].n_unique()}."
            )
        source = pl.DataFrame({"spectrum_id": ft_data[split]["ids"]})
        mapped = source.join(annotation, on="spectrum_id", how="left")
        if mapped[id_col_name].null_count():
            missing = mapped.filter(pl.col(id_col_name).is_null())["spectrum_id"].head(10).to_list()
            raise ValueError(
                f"Finetuned {split} rows are missing {id_col_name!r} source IDs; "
                f"count={mapped[id_col_name].null_count()}, examples={missing}."
            )
        molecule_ids = mapped[id_col_name].to_numpy().astype(np.int64)
        unique_ids, inverse = np.unique(molecule_ids, return_inverse=True)
        probs = ft_data[split]["probs"]
        pooled_probs = np.zeros((len(unique_ids), probs.shape[1]), dtype=np.float32)
        np.add.at(pooled_probs, inverse, probs)
        counts = np.bincount(inverse)
        pooled_probs /= counts[:, None]
        y = ft_data[split]["y"]
        pt = ft_data[split]["pt"]
        if y.ndim != 2 or pt.ndim != 2:
            raise ValueError(
                f"Cannot pool finetuned {split} targets: y.shape={y.shape}, pt.shape={pt.shape}; "
                "expected two-dimensional configured-target matrices."
            )
        from src.utils.pooling import reduce_labels_by_mol_numpy
        pooled_y, pooled_pt = reduce_labels_by_mol_numpy(y, pt, molecule_ids)
        ft_data[split]["ids"] = unique_ids
        ft_data[split]["probs"] = pooled_probs
        ft_data[split]["y"] = pooled_y
        ft_data[split]["pt"] = pooled_pt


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
        "--tabpfn-checkpoint",
        type=Path,
        required=True,
        help="Directory with the pretrained encoder checkpoint used to generate embeddings for the TabICL run (e.g. logs/gnn_pretrain/version_9)",
    )
    parser.add_argument(
        "--tabpfn-results-dir",
        type=Path,
        required=True,
        help="Directory containing predictions.parquet from a prior TabPFN/TabICL training run",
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
        "--backend",
        choices=["tabpfn", "tabicl", "tabfm"],
        default="tabicl",
        help="Which in-context model to use when generating missing TabICL predictions",
    )
    parser.add_argument(
        "--negatives-per-instance",
        type=int,
        default=50000,
        help="Max negatives per ensemble instance when generating missing predictions",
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
    ft_configs = load_configs_from_checkpoint(args.finetuned_checkpoint)
    positive_threshold = float(ft_configs["training_config"]["positive_threshold"])
    target_names = ft_configs["training_config"].get("target_classes")
    if target_names is None:
        target_names = FLAT_CLASSES
        logger.info(
            f"target_classes not found in checkpoint config; falling back to FLAT_CLASSES "
            f"({len(target_names)} classes)."
        )
    else:
        logger.info(f"Target classes from checkpoint: {len(target_names)} classes.")

    logger.info("Loading configs from TabICL checkpoint for cross-validation...")
    tab_configs = load_configs_from_checkpoint(args.tabpfn_checkpoint)

    # Cross-check compatibility between the two checkpoints
    # Note: bounds are allowed to differ; we always use the finetuned model's bounds.
    _mismatch_items: list[str] = []
    if ft_configs.get("norm_vec") != tab_configs.get("norm_vec"):
        _mismatch_items.append("norm_vec")
    if ft_configs.get("max_dbe") != tab_configs.get("max_dbe"):
        _mismatch_items.append("max_dbe")
    ft_data_cfg = ft_configs.get("data_config", {})
    tab_data_cfg = tab_configs.get("data_config", {})
    if ft_data_cfg.get("formula_length") != tab_data_cfg.get("formula_length"):
        _mismatch_items.append("formula_length")
    if ft_configs.get("model_config", {}).get("mask_logic") != tab_configs.get(
        "model_config", {}
    ).get("mask_logic"):
        _mismatch_items.append("mask_logic")

    if _mismatch_items:
        raise ValueError(
            f"Checkpoint mismatch between finetuned checkpoint ({args.finetuned_checkpoint}) "
            f"and TabICL checkpoint ({args.tabpfn_checkpoint}). "
            f"Differing fields: {_mismatch_items}. "
            f"Both checkpoints must share the same data preprocessing configuration "
            f"for the ensemble to be valid."
        )
    logger.info("Checkpoint compatibility verified (bounds taken from finetuned checkpoint).")

    # ------------------------------------------------------------------
    # 2. Verify pre-computed TabICL predictions exist
    # ------------------------------------------------------------------
    manifest_path = args.tabpfn_results_dir / "tabpfn_manifest.json"
    tab_manifest = None
    prediction_id_col = "spectrum_id"
    if manifest_path.exists():
        with open(manifest_path) as fh:
            tab_manifest = json.load(fh)
        if tab_manifest.get("mode") != "independent_binary" or tab_manifest.get("schema") != "tabpfn_independent_binary" or tab_manifest.get("completion") != "complete":
            raise ValueError(f"Unsupported or incomplete TabPFN manifest: {manifest_path}")
        if list(tab_manifest["target_order"]) != list(target_names):
            raise ValueError(f"TabPFN manifest target_order does not match finetuned target classes: {tab_manifest['target_order']!r} != {target_names!r}")
        prediction_id_col = tab_manifest["id_col_name"]
        if not isinstance(prediction_id_col, str) or not prediction_id_col:
            raise ValueError(f"TabPFN manifest id_col_name must be a non-empty string; got {prediction_id_col!r}.")
    elif args.backend == "tabpfn":
        raise FileNotFoundError(f"Independent-binary TabPFN manifest is required at {manifest_path}; refusing legacy predictions.")
    tabpfn_parquet_path = args.tabpfn_results_dir / "predictions.parquet"
    if not tabpfn_parquet_path.exists():
        raise FileNotFoundError(
            f"TabICL predictions not found: {tabpfn_parquet_path}. "
            f"Please run the main training pipeline with a TabPFN/TabICL classifier config first "
            f"(e.g., model_tabpfn.yaml or model_tabicl.yaml) to generate predictions, "
            f"then point --tabpfn-results-dir to the resulting log directory."
        )
    logger.info(f"Using existing TabICL predictions: {tabpfn_parquet_path}")

    # ------------------------------------------------------------------
    # 3. Load finetuned model
    # ------------------------------------------------------------------
    logger.info("Loading finetuned model...")
    model, model_type, _, bounds, extract_fn, embed_dim = load_model(
        args.finetuned_checkpoint, args.device, embedding_source="head"
    )
    logger.info(
        f"Loaded {model_type} checkpoint. embedding_source='head', embed_dim={embed_dim}."
    )

    # ------------------------------------------------------------------
    # 4. Resolve LMDB directories
    # ------------------------------------------------------------------
    with open(args.data_config, "r") as fh:
        raw_config = yaml.safe_load(fh)

    if raw_config is None:
        raise ValueError(f"data_config '{args.data_config}' is empty.")

    data_config_dict = raw_config.get("data_config", raw_config)
    from src.model.checkpoint_metadata import resolve_checkpoint_metadata
    token_data_config = _build_data_config_for_lmdb(
        data_config_dict,
        artifact_stage=resolve_checkpoint_metadata(args.checkpoint_dir).stage,
    )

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
    split_dir = _resolve_split_dir(lmdb_graph_dir, data_config_dict)

    # Determine annotation type (always all_classes for class-level evaluation)
    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    annotation_dir = _resolve_targets_dir(
        split_dir,
        expected_ann_col,
        data_config=ft_configs["data_config"],
        target_annotation=target_annotation,
        targets_dir_override=None,
    )
    logger.info(f"Using LMDB graphs: {lmdb_graph_dir}")
    logger.info(f"Using split dir: {split_dir}")
    logger.info(f"Using annotations: {annotation_dir}")

    # ------------------------------------------------------------------
    # 5. Extract val and test logits (and train for ids alignment)
    # ------------------------------------------------------------------
    logger.info("Extracting embeddings...")
    ft_data: dict[str, dict] = {}
    ids_per_split: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        logger.info(f"  Processing {split}...")
        X, y, pt, ids = extract_embeddings(
            extract_fn,
            split_dir,
            annotation_dir,
            split,
            target_names,
            args.batch_size,
            args.device,
            annotation_type=target_annotation,
            data_config=token_data_config,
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

    _align_finetuned_to_prediction_ids(
        ft_data, annotation_dir, ("train", "val", "test"), prediction_id_col
    )
    ids_per_split = {
        split: ft_data[split]["ids"] for split in ("train", "val", "test")
    }

    # ------------------------------------------------------------------
    # 6. Load TabICL predictions
    # ------------------------------------------------------------------
    tab_df = pl.read_parquet(tabpfn_parquet_path)
    logger.info(f"Loaded TabICL predictions: {tab_df.shape}")
    if prediction_id_col not in tab_df.columns:
        raise ValueError(
            f"TabPFN prediction manifest requires identifier column {prediction_id_col!r}, "
            f"but predictions contain {tab_df.columns}."
        )
    for split in ("train", "val", "test"):
        tab_ids = tab_df.filter(pl.col("split") == split)[prediction_id_col]
        if tab_ids.null_count() or tab_ids.n_unique() != len(tab_ids):
            raise ValueError(
                f"TabPFN {split} identifiers in {tabpfn_parquet_path} must be non-null and unique; "
                f"rows={len(tab_ids)}, nulls={tab_ids.null_count()}, unique={tab_ids.n_unique()}."
            )
        finetuned_ids = set(int(value) for value in ids_per_split[split].tolist())
        prediction_ids = set(int(value) for value in tab_ids.to_list())
        if finetuned_ids != prediction_ids:
            raise ValueError(
                f"Finetuned and TabPFN {split} {prediction_id_col!r} IDs differ: "
                f"finetuned_count={len(finetuned_ids)}, prediction_count={len(prediction_ids)}, "
                f"missing_from_predictions={sorted(finetuned_ids - prediction_ids)[:10]}, "
                f"missing_from_finetuned={sorted(prediction_ids - finetuned_ids)[:10]}."
            )

    # ------------------------------------------------------------------
    # 6. Ensemble per class
    # ------------------------------------------------------------------
    per_class_metrics: dict[str, dict] = {}
    all_predictions: dict[str, dict[str, dict]] = {}
    all_splits = ["train", "val", "test"]
    metric_splits = ["val", "test"]

    for class_idx, class_name in enumerate(target_names):
        safe_name = _get_safe_cname(class_name)
        logger.info(
            f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )

        # --- Build finetuned DataFrames for val and test ---
        ft_dfs: dict[str, pl.DataFrame] = {}
        for split in all_splits:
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
                "sample_id": ft_data[split]["ids"],
                "prob_ft": ft_data[split]["probs"][:, class_idx],
                "label": labels,
                "in_bounds": in_bounds,
            })

        # --- Build TabICL DataFrames for val and test ---
        tab_col_prob = f"prob_{safe_name}"
        tab_col_label = f"label_{safe_name}"
        tab_col_in_bounds = f"valid_{safe_name}"
        if tab_col_in_bounds not in tab_df.columns:
            tab_col_in_bounds = f"in_bounds_{safe_name}"
        if tab_manifest is not None and tab_col_in_bounds not in tab_df.columns:
            raise ValueError(
                f"Independent-binary TabPFN predictions are missing required validity column {tab_col_in_bounds!r}."
            )

        tab_dfs: dict[str, pl.DataFrame] = {}
        for split in all_splits:
            split_df = tab_df.filter(pl.col("split") == split)
            # Select only manifest-driven identifier and prediction columns.
            select_cols = [prediction_id_col]
            rename_map: dict[str, str] = {prediction_id_col: "sample_id"}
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
            if "prob_tab" not in tab_dfs[split].columns:
                tab_dfs[split] = tab_dfs[split].with_columns(pl.lit(0.0).alias("prob_tab"))
            if "in_bounds_tab" not in tab_dfs[split].columns:
                tab_dfs[split] = tab_dfs[split].with_columns(pl.lit(True).alias("in_bounds_tab"))

        # --- Join finetuned and TabICL on the manifest identifier ---
        joined: dict[str, pl.DataFrame] = {}
        for split in all_splits:
            joined[split] = ft_dfs[split].join(
                tab_dfs[split], on="sample_id", how="left", validate="one_to_one"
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
            mask_val = _combined_valid_mask(
                val_df["in_bounds"].to_numpy(),
                val_df["in_bounds_tab"].fill_null(False).to_numpy(),
            )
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
                        (prob_ft_val >= positive_threshold).astype(np.int64),
                        zero_division=0,
                    )
                )
                f1_tab = float(
                    f1_score(
                        y_true_val,
                        (prob_tab_val_masked >= positive_threshold).astype(np.int64),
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

        # --- Compute ensemble predictions for all splits ---
        for split in all_splits:
            split_df = joined[split]
            prob_ft = split_df["prob_ft"].to_numpy()
            prob_tab = split_df["prob_tab"].fill_null(0.0).to_numpy()

            ensemble_prob = (w_ft * prob_ft + w_tab * prob_tab) / (w_ft + w_tab)
            ensemble_pred = (ensemble_prob >= positive_threshold).astype(np.int8)

            labels = split_df["label"].to_numpy().astype(np.int8)
            in_bounds = split_df["in_bounds"].to_numpy()
            if in_bounds.dtype != bool:
                in_bounds = in_bounds.astype(bool)

            if class_name not in all_predictions:
                all_predictions[class_name] = {}
            tab_valid = split_df["in_bounds_tab"].fill_null(False).to_numpy()
            all_predictions[class_name][split] = {
                "probs": ensemble_prob.astype(np.float32),
                "preds": ensemble_pred,
                "labels": labels,
                "in_bounds": _combined_valid_mask(in_bounds, tab_valid),
            }

    # ------------------------------------------------------------------
    # 6. Save raw predictions
    # ------------------------------------------------------------------
    logger.info("Saving raw ensemble predictions...")
    save_predictions(
        all_predictions,
        target_names,
        ids_per_split,
        args.output_dir / "ensemble_predictions.parquet",
    )

    # ------------------------------------------------------------------
    # 7. Threshold grid search on validation + optimal test evaluation
    # ------------------------------------------------------------------
    logger.info("Running threshold grid search on validation set...")
    thresholds = np.arange(0.1, 1.0, 0.1)
    betas = [1, 2, 3, 4]

    threshold_search_results: dict[str, dict] = {}
    optimal_thresholds: dict[str, dict[int, float]] = {}

    for class_name in target_names:
        val_preds = all_predictions[class_name]["val"]
        mask = val_preds["in_bounds"]
        y_true = val_preds["labels"][mask]
        y_prob = val_preds["probs"][mask]

        class_search: dict[str, dict] = {}
        class_best: dict[int, float] = {}

        for beta in betas:
            best_fbeta = -1.0
            best_thresh = positive_threshold
            beta_results: dict[str, dict | None] = {}

            for thresh in thresholds:
                m = _compute_metrics_at_threshold(
                    y_true, y_prob, float(thresh), beta
                )
                beta_results[f"{thresh:.1f}"] = m
                if m is not None and m["fbeta"] > best_fbeta:
                    best_fbeta = m["fbeta"]
                    best_thresh = float(thresh)

            class_search[f"beta{beta}"] = beta_results
            class_best[beta] = best_thresh
            logger.info(
                f"[{class_name}] beta={beta}: best threshold={best_thresh:.1f}, "
                f"best val fbeta={best_fbeta:.4f}"
            )

        threshold_search_results[class_name] = class_search
        optimal_thresholds[class_name] = class_best

    # Compute test metrics with per-class per-beta optimal thresholds
    logger.info("Computing test metrics with optimal thresholds...")
    per_class_optimal_test_metrics: dict[str, dict] = {}

    for class_name in target_names:
        test_preds = all_predictions[class_name]["test"]
        mask = test_preds["in_bounds"]
        y_true = test_preds["labels"][mask]
        y_prob = test_preds["probs"][mask]

        class_metrics: dict[str, dict | None] = {}
        for beta in betas:
            thresh = optimal_thresholds[class_name][beta]
            m = _compute_metrics_at_threshold(y_true, y_prob, thresh, beta)
            class_metrics[f"beta{beta}"] = m

        per_class_optimal_test_metrics[class_name] = class_metrics

    # Also compute default-threshold metrics for val/test (backward compatibility)
    per_class_metrics: dict[str, dict] = {}
    for class_name in target_names:
        for split in metric_splits:
            preds = all_predictions[class_name][split]
            mask = preds["in_bounds"]
            if mask.sum() > 0:
                m = _compute_split_metrics(
                    preds["labels"][mask], preds["probs"][mask], positive_threshold
                )
                if m is not None:
                    if class_name not in per_class_metrics:
                        per_class_metrics[class_name] = {}
                    per_class_metrics[class_name][split] = m

    # ------------------------------------------------------------------
    # 8. Compute aggregate metrics
    # ------------------------------------------------------------------
    logger.info("Computing aggregate metrics...")
    aggregate_metrics = compute_aggregate_metrics(
        per_class_metrics, eval_splits=metric_splits
    )

    # ------------------------------------------------------------------
    # 9. Save all metrics
    # ------------------------------------------------------------------
    logger.info("Saving metrics...")

    with open(args.output_dir / "per_class_metrics.json", "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)

    with open(args.output_dir / "aggregate_metrics.json", "w") as fh:
        json.dump(aggregate_metrics, fh, indent=2, default=str)

    with open(args.output_dir / "threshold_search_val.json", "w") as fh:
        json.dump(threshold_search_results, fh, indent=2, default=str)

    with open(args.output_dir / "optimal_test_metrics.json", "w") as fh:
        json.dump(per_class_optimal_test_metrics, fh, indent=2, default=str)

    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
