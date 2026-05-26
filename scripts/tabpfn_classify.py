#!/usr/bin/env python
"""TabPFN / TabICL classification with frozen spectral encoder."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from src.common_tabpfn import (
    compute_aggregate_metrics,
    extract_embeddings,
    fit_and_evaluate_ensemble,
    load_configs_from_checkpoint,
    load_model,
    save_predictions,
    _resolve_graphs_dir,
    _resolve_split_dir,
    _resolve_targets_dir,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="TabPFN/TabICL classification using frozen spectral encoder."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Path to Stage 3 finetune or Stage 1 pretrain checkpoint directory",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="Path to the YAML data config used during training",
    )
    parser.add_argument(
        "--targets-dir",
        type=Path,
        default=None,
        help="Optional explicit path to targets_* directory (overrides auto-detection)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to save results"
    )
    parser.add_argument(
        "--target-classes",
        nargs="+",
        default=None,
        help="Space-separated class names (default: all classes found in annotation data)",
    )
    parser.add_argument(
        "--backend",
        choices=["tabpfn", "tabicl"],
        default="tabicl",
        help="Which in-context model to use",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["encoder", "head"],
        default="head",
        help=(
            "What vector to feed to TabPFN/TabICL. "
            "'encoder' = GNN pooled output (before any head). "
            "'head' = final head output: classifier logits for finetuned checkpoints, "
            "fingerprint logits for pretrained encoder checkpoints."
        ),
    )
    parser.add_argument(
        "--max-context-size",
        type=int,
        default=20000,
        help="Max samples in TabPFN/TabICL context per class",
    )
    parser.add_argument(
        "--balance-ratio",
        type=float,
        default=1.0,
        help="Ratio of negatives to positives in context",
    )
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=0.5,
        help="Threshold for binary prediction",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Device for encoder inference",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for embedding extraction",
    )
    parser.add_argument(
        "--predict-batch-size",
        type=int,
        default=4096,
        help="Batch size for TabPFN/TabICL predict_proba to avoid OOM",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for context sampling"
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["val", "test"],
        help="Splits on which to compute per-class and aggregate metrics",
    )
    parser.add_argument(
        "--no-save-classifiers",
        action="store_true",
        help="Skip saving fitted classifiers to disk",
    )
    parser.add_argument(
        "--negatives-per-instance",
        type=int,
        default=50000,
        help="Max negatives per ensemble instance.",
    )
    parser.add_argument(
        "--neg-ensemble-seed",
        type=int,
        default=42,
        help="Base RNG seed for negative ensemble shuffling. Each chunk uses seed + chunk_idx.",
    )
    parser.add_argument(
        "--ensemble-predictions-dir",
        type=Path,
        default=None,
        help="Optional directory to persist intermediate instance predictions. Defaults to output_dir / 'ensemble_instances'.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output directory if it exists"
    )
    args = parser.parse_args()

    if args.balance_ratio <= 0:
        raise ValueError(f"balance_ratio must be > 0, got {args.balance_ratio}.")
    if args.max_context_size < 2:
        raise ValueError(f"max_context_size must be >= 2, got {args.max_context_size}.")
    if args.predict_batch_size < 1:
        raise ValueError(
            f"predict_batch_size must be >= 1, got {args.predict_batch_size}."
        )
    if args.negatives_per_instance < 1:
        raise ValueError(
            f"negatives_per_instance must be >= 1, got {args.negatives_per_instance}."
        )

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
    classifiers_dir = args.output_dir / "fitted_classifiers"
    if not args.no_save_classifiers:
        classifiers_dir.mkdir(parents=True, exist_ok=True)

    if args.ensemble_predictions_dir is None:
        ensemble_predictions_dir = args.output_dir / "ensemble_instances"
    else:
        ensemble_predictions_dir = args.ensemble_predictions_dir
    ensemble_predictions_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"Ensemble mode: negatives_per_instance={args.negatives_per_instance}, "
        f"ensemble_predictions_dir={ensemble_predictions_dir}"
    )

    # ------------------------------------------------------------------
    # Load data config and resolve directories
    # ------------------------------------------------------------------
    with open(args.data_config, "r") as fh:
        raw_config = yaml.safe_load(fh)

    # Handle both flat YAML and nested YAML under "data_config"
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
    split_dir = _resolve_split_dir(lmdb_graph_dir, data_config_dict)

    # ------------------------------------------------------------------
    # Determine annotations
    # ------------------------------------------------------------------
    ckpt_configs = load_configs_from_checkpoint(args.checkpoint_path)
    training_kwargs = ckpt_configs.get("training_config", {})
    train_annotation = training_kwargs.get("train_annotation")

    if train_annotation is None:
        annotations_to_generate = data_config_dict.get("annotations_to_generate", ["all_classes"])
        train_annotation = annotations_to_generate[0] if annotations_to_generate else "all_classes"
        logger.info(
            f"train_annotation not found in checkpoint config; falling back to "
            f"data_config.annotations_to_generate[0]='{train_annotation}'"
        )

    # The encoder was trained on train_annotation (embedding/fingerprint).
    # TabPFN classification always uses class labels, so target is fixed.
    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    logger.info(f"Encoder trained on: {train_annotation}")
    logger.info(f"Classification target annotation: {target_annotation}")

    # ------------------------------------------------------------------
    # Resolve annotation directory
    # ------------------------------------------------------------------
    annotation_dir = _resolve_targets_dir(
        lmdb_graph_dir,
        expected_ann_col,
        data_config=ckpt_configs["data_config"],
        target_annotation=target_annotation,
        targets_dir_override=args.targets_dir,
    )
    logger.info(f"Using LMDB graphs: {lmdb_graph_dir}")
    logger.info(f"Using split dir: {split_dir}")
    logger.info(f"Using annotations: {annotation_dir}")

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    logger.info("Loading model from checkpoint...")
    model, model_type, checkpoint_target_names, bounds, extract_fn, embed_dim = (
        load_model(args.checkpoint_path, args.device, args.embedding_source)
    )
    logger.info(
        f"Loaded {model_type} checkpoint. Embedding source='{args.embedding_source}', "
        f"embedding_dim={embed_dim}."
    )

    # ------------------------------------------------------------------
    # Resolve target classes
    # ------------------------------------------------------------------
    if args.target_classes is not None:
        target_names = args.target_classes
        # Validate against the annotation type
        if expected_ann_col == "mol_annotation_all_classes":
            invalid = [c for c in target_names if c not in FLAT_CLASSES]
            if invalid:
                raise ValueError(
                    f"Invalid target classes not found in FLAT_CLASSES: {invalid}. "
                    f"Available classes: {FLAT_CLASSES}"
                )
        elif expected_ann_col.startswith("mol_annotation_class_"):
            available_class = expected_ann_col.replace("mol_annotation_class_", "")
            invalid = [c for c in target_names if c != available_class]
            if invalid:
                raise ValueError(
                    f"Invalid target classes for annotation '{target_annotation}': {invalid}. "
                    f"Available class: {available_class}"
                )
        else:
            raise ValueError(
                f"Target class evaluation is not supported for annotation type "
                f"'{target_annotation}'. Expected 'all_classes' or 'class_*', but got "
                f"an unexpected annotation column '{expected_ann_col}'."
            )
    else:
        if expected_ann_col == "mol_annotation_all_classes":
            target_names = FLAT_CLASSES
        elif expected_ann_col.startswith("mol_annotation_class_"):
            target_names = [expected_ann_col.replace("mol_annotation_class_", "")]
        else:
            raise ValueError(
                f"Cannot infer target classes for annotation type '{target_annotation}'. "
                f"Got unexpected annotation column '{expected_ann_col}'. "
                f"Expected 'all_classes' or 'class_*'."
            )

    if checkpoint_target_names is not None and checkpoint_target_names != target_names:
        logger.warning(
            f"Checkpoint target_names ({len(checkpoint_target_names)}) differ from "
            f"annotation-derived target_names ({len(target_names)}). "
            f"Using annotation-derived names for evaluation."
        )

    logger.info(f"Target classes ({len(target_names)}): {target_names}")

    # ------------------------------------------------------------------
    # Extract embeddings
    # ------------------------------------------------------------------
    logger.info("Extracting embeddings...")
    embeddings = {}
    ids_per_split = {}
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
        )
        embeddings[split] = (X, y, pt)
        ids_per_split[split] = ids
        logger.info(
            f"  {split}: X={X.shape}, y={y.shape}, pt={pt.shape}, ids={ids.shape}"
        )

    X_train, y_train, pt_train = embeddings["train"]
    X_val, y_val, pt_val = embeddings["val"]
    X_test, y_test, pt_test = embeddings["test"]

    per_class_metrics: Dict[str, dict] = {}
    all_predictions: Dict[str, Dict[str, dict]] = {}

    for class_idx, class_name in enumerate(target_names):
        logger.info(
            f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )
        try:
            metrics, predictions = fit_and_evaluate_ensemble(
                backend=args.backend,
                X_train=X_train,
                y_train=y_train,
                pt_train=pt_train,
                X_val=X_val,
                y_val=y_val,
                pt_val=pt_val,
                X_test=X_test,
                y_test=y_test,
                pt_test=pt_test,
                class_idx=class_idx,
                class_name=class_name,
                threshold=args.positive_threshold,
                save_dir=classifiers_dir if not args.no_save_classifiers else None,
                max_context_size=args.max_context_size,
                negatives_per_instance=args.negatives_per_instance,
                balance_ratio=args.balance_ratio,
                seed=args.neg_ensemble_seed,
                device=args.device,
                eval_splits=args.eval_splits,
                predict_batch_size=args.predict_batch_size,
                ensemble_predictions_dir=ensemble_predictions_dir,
            )
            per_class_metrics[class_name] = metrics
            all_predictions[class_name] = predictions
            ctx_info = (
                f"Context: {metrics['context_size']} "
                f"({metrics['context_pos']} pos, {metrics['context_neg']} neg)"
            )
            if metrics.get("n_instances") is not None:
                ctx_info += f" | Instances: {metrics['n_instances']}"
            logger.info(
                f"[{class_name}] Done. {ctx_info}"
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning(f"[{class_name}] Skipped: {exc}")
            per_class_metrics[class_name] = {
                "insufficient_data": True,
                "error": str(exc),
            }
            # Fill predictions with actual labels / in_bounds and zero probs/preds
            all_predictions[class_name] = {}
            for split in ("train", "val", "test"):
                X_split, y_split, pt_split = embeddings[split]
                if y_split.ndim == 1:
                    y_c = y_split
                    pt_c = pt_split
                else:
                    y_c = y_split[:, class_idx]
                    pt_c = pt_split[:, class_idx]
                mask = pt_c > 0.5
                all_predictions[class_name][split] = {
                    "probs": np.zeros(len(y_c), dtype=np.float32),
                    "preds": np.zeros(len(y_c), dtype=np.int8),
                    "labels": y_c.astype(np.int8),
                    "in_bounds": mask,
                }

    logger.info("Computing aggregate metrics...")
    aggregate_metrics = compute_aggregate_metrics(
        per_class_metrics, all_predictions, eval_splits=args.eval_splits
    )

    # Save outputs
    logger.info("Saving results...")
    save_predictions(
        all_predictions,
        target_names,
        ids_per_split,
        args.output_dir / "predictions.parquet",
    )

    with open(args.output_dir / "per_class_metrics.json", "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)

    with open(args.output_dir / "aggregate_metrics.json", "w") as fh:
        json.dump(aggregate_metrics, fh, indent=2, default=str)

    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
