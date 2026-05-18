#!/usr/bin/env python
"""TabPFN / TabICL classification with frozen spectral encoder."""

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch
import yaml

from src.common_tabpfn import (
    build_balanced_context,
    compute_aggregate_metrics,
    extract_embeddings,
    load_configs_from_checkpoint,
    load_model,
    save_classifier,
    save_predictions,
    _compute_split_metrics,
    _get_safe_cname,
    _predict_proba_batched,
    _predict_proba_with_fallback,
    _resolve_graphs_dir,
    _resolve_targets_dir,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def fit_and_evaluate(
    backend: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pt_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pt_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pt_test: np.ndarray,
    class_idx: int,
    class_name: str,
    threshold: float,
    save_dir: Optional[Path],
    max_context_size: int,
    balance_ratio: float,
    seed: int,
    device: str,
    eval_splits: List[str],
    predict_batch_size: int,
) -> Tuple[dict, dict]:
    try:
        X_ctx, y_ctx, ctx_pos, ctx_neg = build_balanced_context(
            X_train, y_train, pt_train, class_idx, max_context_size, balance_ratio, seed
        )
    except ValueError as exc:
        raise ValueError(f"Class '{class_name}': {exc}") from exc

    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(device=device)
        ext = "tabpfn_fit"
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(kv_cache=True, device=device)
        ext = "pkl"
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn' or 'tabicl'.")

    logger.info(
        f"[{class_name}] Fitting {backend} on context size {len(X_ctx)} "
        f"({ctx_pos} pos, {ctx_neg} neg)"
    )
    clf.fit(X_ctx, y_ctx)

    splits = {
        "train": (X_train, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }
    predictions: Dict[str, dict] = {}
    metrics: Dict[str, dict] = {}

    for split_name, (X_split, y_split, pt_split) in splits.items():
        if y_split.ndim == 1:
            y_c = y_split
            pt_c = pt_split
        else:
            y_c = y_split[:, class_idx]
            pt_c = pt_split[:, class_idx]

        mask = pt_c > 0.5
        probs = np.zeros(len(y_c), dtype=np.float32)

        if mask.sum() > 0:
            probs_masked = _predict_proba_batched(
                clf, X_split[mask], predict_batch_size
            )
            probs[mask] = probs_masked

        predictions[split_name] = {
            "probs": probs,
            "preds": (probs >= threshold).astype(np.int8),
            "labels": y_c.astype(np.int8),
            "in_bounds": mask,
        }

        if split_name in eval_splits:
            if mask.sum() > 0:
                m = _compute_split_metrics(y_c[mask], probs[mask], threshold)
                if m is not None:
                    metrics[split_name] = m
            else:
                logger.info(
                    f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
                )

    if save_dir is not None:
        safe_name = _get_safe_cname(class_name)
        clf_path = save_dir / f"class_{safe_name}.{ext}"
        save_classifier(clf, clf_path, backend)

    result = {
        **metrics,
        "context_size": len(X_ctx),
        "context_pos": ctx_pos,
        "context_neg": ctx_neg,
        "insufficient_data": False,
    }
    return result, predictions


def fit_and_evaluate_ensemble(
    backend: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pt_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pt_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pt_test: np.ndarray,
    class_idx: int,
    class_name: str,
    threshold: float,
    save_dir: Optional[Path],
    max_context_size: int,
    negatives_per_instance: int,
    balance_ratio: float,
    seed: int,
    device: str,
    eval_splits: List[str],
    predict_batch_size: int,
    ensemble_predictions_dir: Path,
) -> Tuple[dict, dict]:
    """Fit an ensemble of classifiers on chunks of negatives and average predictions.

    NOTE: ``save_dir`` and ``balance_ratio`` are kept for API compatibility but are
    unused in ensemble mode (classifiers are not persisted and balancing is replaced
    by chunking).
    """
    # Extract positives and negatives from train split
    if y_train.ndim == 1:
        y_c = y_train
    else:
        y_c = y_train[:, class_idx]

    if pt_train.ndim == 1:
        pt_c = pt_train
    else:
        pt_c = pt_train[:, class_idx]

    mask = pt_c > 0.5
    X_cand = X_train[mask]
    y_cand = y_c[mask]

    if len(y_cand) == 0:
        raise ValueError(
            f"Class index {class_idx} has 0 candidate samples within bounds. "
            f"Cannot build context."
        )

    positives = X_cand[y_cand == 1]
    negatives = X_cand[y_cand == 0]

    if len(positives) == 0:
        raise ValueError(
            f"Class index {class_idx} has 0 positive samples within bounds in training split. "
            f"Cannot build context."
        )

    n_pos = len(positives)
    n_neg_total = len(negatives)

    # Determine chunk count
    if n_neg_total == 0:
        logger.warning(
            f"[{class_name}] No negatives found. Falling back to single instance with only positives."
        )
        n_chunks = 1
        chunks = [np.zeros((0, X_train.shape[1]), dtype=X_train.dtype)]
    else:
        n_per_chunk = negatives_per_instance
        n_chunks = math.ceil(n_neg_total / n_per_chunk)
        chunks = []
        for i in range(n_chunks):
            start = i * n_per_chunk
            end = min(start + n_per_chunk, n_neg_total)
            chunks.append(negatives[start:end])

    instance_dir = ensemble_predictions_dir / _get_safe_cname(class_name)
    instance_dir.mkdir(parents=True, exist_ok=True)

    # Loop chunks
    for i, chunk_neg in enumerate(chunks):
        rng = np.random.RandomState(seed + i)

        # Truncate negatives if total context would exceed max_context_size
        if n_pos >= max_context_size:
            logger.warning(
                f"[{class_name}] Positives ({n_pos}) exceed max_context_size ({max_context_size}). "
                f"Truncating positives for instance {i}."
            )
            pos_trunc = positives[:max_context_size]
            X_ctx = pos_trunc
            y_ctx = np.ones(len(pos_trunc), dtype=np.int64)
        else:
            max_neg = max_context_size - n_pos
            if len(chunk_neg) > max_neg:
                chunk_neg = chunk_neg[:max_neg]
            X_ctx = np.concatenate([positives, chunk_neg], axis=0)
            y_ctx = np.concatenate([
                np.ones(n_pos, dtype=np.int64),
                np.zeros(len(chunk_neg), dtype=np.int64)
            ])

        # Shuffle context so positives are not all at the top
        if len(X_ctx) > 1:
            shuffle_idx = rng.permutation(len(X_ctx))
            X_ctx = X_ctx[shuffle_idx]
            y_ctx = y_ctx[shuffle_idx]

        logger.info(
            f"[{class_name}] Fitting instance {i+1}/{n_chunks} on context size {len(X_ctx)} "
            f"({n_pos} pos, {len(chunk_neg)} neg)"
        )

        if backend == "tabpfn":
            from tabpfn import TabPFNClassifier
            clf = TabPFNClassifier(device=device)
        elif backend == "tabicl":
            from tabicl import TabICLClassifier
            clf = TabICLClassifier(kv_cache=True, device=device)
        else:
            raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn' or 'tabicl'.")

        try:
            clf.fit(X_ctx, y_ctx)
        except RuntimeError as exc:
            logger.error(
                f"[{class_name}] RuntimeError during fit of instance {i}: {exc}. Skipping chunk."
            )
            del clf
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        # Predict on splits
        splits = {
            "train": (X_train, y_train, pt_train),
            "val": (X_val, y_val, pt_val),
            "test": (X_test, y_test, pt_test),
        }

        instance_probs: Dict[str, np.ndarray] = {}
        try:
            for split_name, (X_split, y_split, pt_split) in splits.items():
                if y_split.ndim == 1:
                    pt_c_split = pt_split
                else:
                    pt_c_split = pt_split[:, class_idx]

                mask = pt_c_split > 0.5
                probs = np.zeros(len(y_split), dtype=np.float32)

                if mask.sum() > 0:
                    probs_masked = _predict_proba_with_fallback(
                        clf, X_split[mask], predict_batch_size, class_name, i, split_name
                    )
                    probs[mask] = probs_masked
                instance_probs[split_name] = probs
        except RuntimeError as exc:
            logger.error(
                f"[{class_name}] RuntimeError during predict of instance {i}: {exc}. Skipping chunk."
            )
            del clf
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        for split_name, probs in instance_probs.items():
            np.save(str(instance_dir / f"instance_{i:04d}_{split_name}.npy"), probs)

        if save_dir is not None:
            safe_name = _get_safe_cname(class_name)
            ext = "tabpfn_fit" if backend == "tabpfn" else "pkl"
            clf_path = save_dir / f"class_{safe_name}_instance_{i:04d}.{ext}"
            save_classifier(clf, clf_path, backend)
            meta_path = clf_path.with_suffix(".json")
            meta = {
                "backend": backend,
                "class_name": class_name,
                "instance_idx": i,
            }
            with open(meta_path, "w") as fh:
                json.dump(meta, fh, indent=2)

        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Average predictions
    splits = {
        "train": (X_train, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }
    averaged_predictions: Dict[str, np.ndarray] = {}

    for split_name in splits:
        instance_files = sorted(instance_dir.glob(f"instance_*_{split_name}.npy"))
        if not instance_files:
            raise RuntimeError(
                f"No instance predictions found for {class_name} / {split_name}. "
                f"All instances may have been skipped due to errors."
            )
        stacked = np.stack([np.load(str(f)) for f in instance_files], axis=0)
        avg_probs = stacked.mean(axis=0).astype(np.float32)
        np.save(str(instance_dir / f"averaged_{split_name}.npy"), avg_probs)
        averaged_predictions[split_name] = avg_probs

    # Build predictions dict and compute metrics
    predictions: Dict[str, dict] = {}
    metrics: Dict[str, dict] = {}

    for split_name, (X_split, y_split, pt_split) in splits.items():
        if y_split.ndim == 1:
            y_c = y_split
            pt_c = pt_split
        else:
            y_c = y_split[:, class_idx]
            pt_c = pt_split[:, class_idx]

        mask = pt_c > 0.5
        probs = averaged_predictions[split_name]

        predictions[split_name] = {
            "probs": probs,
            "preds": (probs >= threshold).astype(np.int8),
            "labels": y_c.astype(np.int8),
            "in_bounds": mask,
        }

        if split_name in eval_splits:
            if mask.sum() > 0:
                m = _compute_split_metrics(y_c[mask], probs[mask], threshold)
                if m is not None:
                    metrics[split_name] = m
            else:
                logger.info(
                    f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
                )

    # Report context size of the first instance as representative
    first_chunk_neg = len(chunks[0]) if chunks else 0
    if n_pos >= max_context_size:
        ctx_size = max_context_size
        ctx_neg = 0
    else:
        ctx_size = n_pos + min(first_chunk_neg, max_context_size - n_pos)
        ctx_neg = min(first_chunk_neg, max_context_size - n_pos)

    result = {
        **metrics,
        "context_size": ctx_size,
        "context_pos": n_pos,
        "context_neg": ctx_neg,
        "n_instances": n_chunks,
        "insufficient_data": False,
    }
    return result, predictions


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
            lmdb_graph_dir,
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
