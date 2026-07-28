#!/usr/bin/env python
"""TabPFN / TabICL classification with hard negative mining.

For each class, the closest negative samples to the positive class (by cosine
distance) are identified and included in every ensemble instance. The remaining
"easy" negatives are partitioned across instances. Two modes are supported:

1. ``predicted`` — distance is computed using the predicted embeddings /
   fingerprints fed to TabPFN/TabICL.
2. ``ground_truth`` — distance is computed using the ground-truth annotation
   vectors (fingerprint or molecular embedding) stored in the annotation
   parquet files.

Hard negatives are capped at ``hard_negative_cap_ratio`` times the number of
positive samples (default 5x).
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

from src.common_tabpfn import (
    _build_data_config_for_lmdb,
    _resolve_graphs_dir,
    _resolve_split_dir,
    _resolve_targets_dir,
    compute_aggregate_metrics,
    extract_embeddings,
    fit_and_evaluate_hard_negative_ensemble,
    load_configs_from_checkpoint,
    load_ground_truth_vectors,
    load_model,
    save_predictions,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def _resolve_ground_truth_annotation_type(
    checkpoint_train_annotation: Optional[str],
    annotation_dir: Path,
    split: str,
    override: Optional[str],
) -> str:
    """Determine which annotation column to use for ground-truth vectors.

    Priority:
      1. Explicit ``override`` if provided.
      2. ``checkpoint_train_annotation`` if it is a vector type
         (``fingerprint`` or ``embedding_*``).
      3. Auto-detect a single vector column in the parquet.
    """
    if override is not None:
        return override

    if checkpoint_train_annotation is not None:
        if checkpoint_train_annotation == "fingerprint" or checkpoint_train_annotation.startswith("embedding_"):
            return checkpoint_train_annotation

    # Auto-detect from parquet schema
    parquet_path = annotation_dir / f"{split}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Cannot auto-detect ground truth annotation: {parquet_path} not found."
        )

    import polars as pl
    schema = pl.scan_parquet(str(parquet_path)).collect_schema()
    vector_cols = [
        c for c in schema.names()
        if c == "mol_annotation_fingerprint" or c.startswith("mol_annotation_embedding_")
    ]

    if len(vector_cols) == 0:
        raise ValueError(
            f"No ground-truth vector annotation found in {parquet_path}. "
            f"Expected 'mol_annotation_fingerprint' or 'mol_annotation_embedding_*'. "
            f"Available columns: {schema.names()}. "
            f"Please pass --ground-truth-annotation-type explicitly."
        )
    if len(vector_cols) > 1:
        raise ValueError(
            f"Multiple ground-truth vector annotations found in {parquet_path}: {vector_cols}. "
            f"Please pass --ground-truth-annotation-type to disambiguate."
        )

    # Map column name back to annotation_type
    col = vector_cols[0]
    if col == "mol_annotation_fingerprint":
        return "fingerprint"
    elif col.startswith("mol_annotation_embedding_"):
        return f"embedding_{col[len('mol_annotation_embedding_'):]}"
    else:
        raise ValueError(f"Unexpected vector column: {col}")


def main():
    parser = argparse.ArgumentParser(
        description="TabPFN/TabICL classification with hard negative mining."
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
        choices=["tabpfn", "tabicl", "tabfm"],
        default="tabicl",
        help="Which in-context model to use (tabpfn, tabicl, or tabfm)",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["encoder", "head", "last_hidden_layer"],
        default="head",
        help=(
            "What vector to feed to TabPFN/TabICL. "
            "'encoder' = GNN pooled output (before any head). "
            "'head' = final head output: classifier logits for finetuned checkpoints, "
            "fingerprint logits for pretrained encoder checkpoints. "
            "'last_hidden_layer' = activation after the last hidden layer of the "
            "pretraining head (before the target projection)."
        ),
    )
    parser.add_argument(
        "--hard-negative-mode",
        choices=["predicted", "ground_truth"],
        required=True,
        help=(
            "How to select hard negatives. 'predicted' uses the embedding/fingerprint "
            "vectors fed to TabPFN/TabICL. 'ground_truth' uses the original ground-truth "
            "annotation vectors (fingerprint or embedding) from the annotation parquet."
        ),
    )
    parser.add_argument(
        "--hard-negative-cap-ratio",
        type=float,
        default=5.0,
        help="Maximum hard negatives as a multiple of the positive class size",
    )
    parser.add_argument(
        "--ground-truth-annotation-type",
        type=str,
        default=None,
        help=(
            "Explicit annotation type for ground-truth vectors in 'ground_truth' mode. "
            "Examples: 'fingerprint', 'chemberta-v2'. If omitted, inferred from "
            "checkpoint config or auto-detected from the annotation parquet."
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
        help="Ratio of negatives to positives in context (kept for API compatibility)",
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
        help="Max easy negatives per ensemble instance.",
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

    if args.hard_negative_cap_ratio < 0:
        raise ValueError(
            f"hard_negative_cap_ratio must be >= 0, got {args.hard_negative_cap_ratio}."
        )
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
        f"Hard negative mode: {args.hard_negative_mode}, "
        f"cap_ratio={args.hard_negative_cap_ratio}, "
        f"negatives_per_instance={args.negatives_per_instance}"
    )

    # ------------------------------------------------------------------
    # Load data config and resolve directories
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

    # ------------------------------------------------------------------
    # Determine annotations
    # ------------------------------------------------------------------
    ckpt_configs = load_configs_from_checkpoint(args.checkpoint_path)
    training_kwargs = ckpt_configs.get("training_config", {})
    checkpoint_train_annotation = training_kwargs.get("train_annotation")

    if checkpoint_train_annotation is None:
        annotations_to_generate = data_config_dict.get("annotations_to_generate", ["all_classes"])
        checkpoint_train_annotation = annotations_to_generate[0] if annotations_to_generate else "all_classes"
        logger.info(
            f"train_annotation not found in checkpoint config; falling back to "
            f"data_config.annotations_to_generate[0]='{checkpoint_train_annotation}'"
        )

    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    logger.info(f"Encoder trained on: {checkpoint_train_annotation}")
    logger.info(f"Classification target annotation: {target_annotation}")

    # ------------------------------------------------------------------
    # Resolve annotation directory
    # ------------------------------------------------------------------
    annotation_dir = _resolve_targets_dir(
        split_dir,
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
            data_config=token_data_config,
        )
        embeddings[split] = (X, y, pt)
        ids_per_split[split] = ids
        logger.info(
            f"  {split}: X={X.shape}, y={y.shape}, pt={pt.shape}, ids={ids.shape}"
        )

    X_train, y_train, pt_train = embeddings["train"]
    X_val, y_val, pt_val = embeddings["val"]
    X_test, y_test, pt_test = embeddings["test"]

    # ------------------------------------------------------------------
    # Load ground truth vectors if needed
    # ------------------------------------------------------------------
    X_train_ground_truth: Optional[np.ndarray] = None
    if args.hard_negative_mode == "ground_truth":
        gt_ann_type = _resolve_ground_truth_annotation_type(
            checkpoint_train_annotation,
            annotation_dir,
            "train",
            args.ground_truth_annotation_type,
        )
        logger.info(
            f"Loading ground truth vectors for hard negative mining: {gt_ann_type}"
        )
        X_train_ground_truth = load_ground_truth_vectors(
            annotation_dir,
            "train",
            gt_ann_type,
            ids_per_split["train"],
        )
        logger.info(
            f"  Ground truth train vectors: {X_train_ground_truth.shape}"
        )

    per_class_metrics: Dict[str, dict] = {}
    all_predictions: Dict[str, Dict[str, dict]] = {}

    for class_idx, class_name in tqdm(
        enumerate(target_names),
        total=len(target_names),
        desc=f"Fitting {args.backend} classes",
    ):
        logger.info(
            f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )
        try:
            metrics, predictions = fit_and_evaluate_hard_negative_ensemble(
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
                hard_negative_mode=args.hard_negative_mode,
                X_train_ground_truth=X_train_ground_truth,
                hard_negative_cap_ratio=args.hard_negative_cap_ratio,
            )
            per_class_metrics[class_name] = metrics
            all_predictions[class_name] = predictions
            ctx_info = (
                f"Context: {metrics['context_size']} "
                f"({metrics['context_pos']} pos, {metrics['context_neg']} neg, "
                f"{metrics.get('context_hard_neg', 0)} hard)"
            )
            if metrics.get("n_instances") is not None:
                ctx_info += f" | Instances: {metrics['n_instances']}"
            logger.info(f"[{class_name}] Done. {ctx_info}")
        except (ValueError, RuntimeError) as exc:
            logger.warning(f"[{class_name}] Skipped: {exc}")
            per_class_metrics[class_name] = {
                "insufficient_data": True,
                "error": str(exc),
            }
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
        per_class_metrics, eval_splits=args.eval_splits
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

    # Save run metadata
    run_meta = {
        "hard_negative_mode": args.hard_negative_mode,
        "hard_negative_cap_ratio": args.hard_negative_cap_ratio,
        "ground_truth_annotation_type": (
            args.ground_truth_annotation_type
            if args.hard_negative_mode == "ground_truth"
            else None
        ),
        "checkpoint_train_annotation": checkpoint_train_annotation,
        "embedding_source": args.embedding_source,
        "backend": args.backend,
    }
    with open(args.output_dir / "run_meta.json", "w") as fh:
        json.dump(run_meta, fh, indent=2)

    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
