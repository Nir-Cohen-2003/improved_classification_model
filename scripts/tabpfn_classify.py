#!/usr/bin/env python
"""TabPFN / TabICL classification with frozen spectral encoder."""

import argparse
import json
import logging
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.configs.definitions import (
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    GNNArchitectureConfig,
    MLPHeadConfig,
)
from src.data.graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name
from src.model.simple_gnn import SimpleGNNClassifier
from src.training.trainer import load_weights

logger = logging.getLogger(__name__)


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def load_configs_from_checkpoint(checkpoint_dir: Path) -> dict:
    configs_path = checkpoint_dir / "configs_used.json"
    if not configs_path.exists():
        raise FileNotFoundError(
            f"configs_used.json not found in {checkpoint_dir}. "
            f"Expected files: configs_used.json, featurizer_meta.json, bounds_meta.json"
        )
    with open(configs_path, "r") as fh:
        payload = json.load(fh)

    featurizer_meta_path = checkpoint_dir / "featurizer_meta.json"
    if not featurizer_meta_path.exists():
        raise FileNotFoundError(
            f"featurizer_meta.json not found in {checkpoint_dir}. "
            f"Expected files: configs_used.json, featurizer_meta.json, bounds_meta.json"
        )
    with open(featurizer_meta_path, "r") as fh:
        featurizer_meta = json.load(fh)

    bounds_meta_path = checkpoint_dir / "bounds_meta.json"
    if not bounds_meta_path.exists():
        raise FileNotFoundError(
            f"bounds_meta.json not found in {checkpoint_dir}. "
            f"Expected files: configs_used.json, featurizer_meta.json, bounds_meta.json"
        )
    with open(bounds_meta_path, "r") as fh:
        bounds = json.load(fh)

    return {
        "data_config": payload.get("data_config", {}),
        "model_config": payload.get("model_config", {}),
        "training_config": payload.get("training_config", {}),
        "norm_vec": featurizer_meta.get("norm_vec_formula_elements"),
        "max_dbe": featurizer_meta.get("max_dbe_val"),
        "bounds": bounds,
    }


def load_encoder(checkpoint_dir: Path, device: str):
    ckpt_path = checkpoint_dir / "best_model.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"best_model.ckpt not found in {checkpoint_dir}. "
            f"Training must produce this file."
        )

    configs = load_configs_from_checkpoint(checkpoint_dir)
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]

    if "num_classes" in model_kwargs:
        model_kwargs.pop("num_classes")

    if "encoder_architecture" in model_kwargs and isinstance(
        model_kwargs["encoder_architecture"], dict
    ):
        model_kwargs["encoder_architecture"] = GNNArchitectureConfig(
            **_filter_kwargs(GNNArchitectureConfig, model_kwargs["encoder_architecture"])
        )
    if "head" in model_kwargs and isinstance(model_kwargs["head"], dict):
        model_kwargs["head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["head"])
        )

    data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))
    model_cfg = FinetuneModelConfig(**_filter_kwargs(FinetuneModelConfig, model_kwargs))
    training_cfg = FinetuneTrainingConfig(
        **_filter_kwargs(FinetuneTrainingConfig, configs["training_config"])
    )

    if hasattr(model_cfg, "encoder_architecture"):
        model_cfg.encoder_architecture.formula_length = data_cfg.formula_length
        model_cfg.encoder_architecture.graph_type = data_cfg.graph_type

    if training_cfg.target_classes is not None:
        target_names = training_cfg.target_classes
    elif "all_classes" in data_cfg.annotations_to_generate:
        target_names = FLAT_CLASSES
    else:
        target_names = ["amphetamine"]

    num_classes = len(target_names)

    norm_vec = configs["norm_vec"]
    max_dbe = configs["max_dbe"]
    if norm_vec is None or max_dbe is None:
        raise ValueError(
            f"featurizer_meta.json in {checkpoint_dir} is malformed. "
            f"Missing 'norm_vec_formula_elements' or 'max_dbe_val'. "
            f"Got keys: {list(configs.keys()) if isinstance(configs, dict) else 'N/A'}"
        )

    max_formula_vec = torch.tensor(norm_vec, dtype=torch.float32)
    max_dbe_val = float(max_dbe)

    model = SimpleGNNClassifier(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        num_classes=num_classes,
    )

    load_weights(model, str(ckpt_path), mode="finetuned_full")

    encoder = model.encoder
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)

    if encoder.output_dim > 200:
        logger.warning(
            f"Encoder output dimension {encoder.output_dim} exceeds TabPFN-3 recommended "
            f"limit of 200 features for 1M-sample contexts. Results may degrade."
        )

    return encoder, target_names, configs["bounds"]


def _resolve_lmdb_dir(lmdb_dir: Path) -> Tuple[Path, Path]:
    """
    Resolve the LMDB directory (containing .lmdb files) and the annotation
    directory (containing .parquet files). In this codebase LMDBs live in
    graphs_* while annotated parquets live in targets_* subdirectories.

    Returns:
        (lmdb_graph_dir, annotation_dir)
    """
    has_lmdb = (lmdb_dir / "train.lmdb").exists()
    has_parquet = (lmdb_dir / "train.parquet").exists()

    if has_lmdb and has_parquet:
        return lmdb_dir, lmdb_dir

    # Case 1: user passed a targets_* dir -> LMDBs are in parent graphs_*
    if lmdb_dir.name.startswith("targets_") and has_parquet:
        parent = lmdb_dir.parent
        if (parent / "train.lmdb").exists():
            return parent, lmdb_dir
        raise FileNotFoundError(
            f"Parquets found in {lmdb_dir} but no LMDBs found in parent {parent}. "
            f"Expected {parent}/train.lmdb."
        )

    # Case 2: user passed a graphs_* dir -> parquets are in child targets_*
    if lmdb_dir.name.startswith("graphs_") and has_lmdb:
        candidates = [
            p for p in lmdb_dir.iterdir()
            if p.is_dir() and p.name.startswith("targets_")
            and (p / "train.parquet").exists()
        ]
        if len(candidates) == 1:
            return lmdb_dir, candidates[0]
        if len(candidates) > 1:
            raise FileNotFoundError(
                f"Multiple targets_* directories under {lmdb_dir}: "
                f"{[c.name for c in candidates]}. "
                f"Please pass the exact targets_* directory to --lmdb-dir."
            )
        raise FileNotFoundError(
            f"LMDBs found in {lmdb_dir} but no targets_* subdirectory with parquets."
        )

    # Case 3: user passed the parent (e.g. data/lmdb_splits)
    # Look for a single graphs_* directory, then a single targets_* inside it
    graph_candidates = [
        p for p in lmdb_dir.iterdir()
        if p.is_dir() and p.name.startswith("graphs_")
        and (p / "train.lmdb").exists()
    ]
    if len(graph_candidates) != 1:
        raise FileNotFoundError(
            f"Cannot resolve LMDB directory from {lmdb_dir}. "
            f"Expected exactly one graphs_* directory, found "
            f"{[p.name for p in graph_candidates] or 'none'}. "
            f"Please pass the exact targets_* directory to --lmdb-dir."
        )
    graph_dir = graph_candidates[0]
    target_candidates = [
        p for p in graph_dir.iterdir()
        if p.is_dir() and p.name.startswith("targets_")
        and (p / "train.parquet").exists()
    ]
    if len(target_candidates) == 1:
        return graph_dir, target_candidates[0]
    if len(target_candidates) > 1:
        raise FileNotFoundError(
            f"Multiple targets_* directories under {graph_dir}: "
            f"{[c.name for c in target_candidates]}. "
            f"Please pass the exact targets_* directory to --lmdb-dir."
        )
    raise FileNotFoundError(
        f"Cannot resolve LMDB directory from {lmdb_dir}. "
        f"No targets_* subdirectory with parquets found under {graph_dir}."
    )


def extract_embeddings(
    encoder,
    lmdb_graph_dir: Path,
    annotation_dir: Path,
    split: str,
    target_names: List[str],
    batch_size: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lmdb_path = lmdb_graph_dir / f"{split}.lmdb"
    parquet_path = annotation_dir / f"{split}.parquet"

    if not lmdb_path.exists():
        raise FileNotFoundError(
            f"LMDB split not found: {lmdb_path}. Expected {split}.lmdb in {lmdb_graph_dir}."
        )
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Split parquet not found: {parquet_path}. Expected {split}.parquet in {annotation_dir}."
        )

    lmdb_ds = LMDBGraphDataset(str(lmdb_path), readonly=True)
    annotation_df = pl.read_parquet(parquet_path)

    if "mol_annotation_all_classes" in annotation_df.columns:
        annotation_type = "all_classes"
    else:
        ann_cols = [
            c for c in annotation_df.columns if c.startswith("mol_annotation_class_")
        ]
        if ann_cols:
            annotation_type = ann_cols[0].replace("mol_annotation_", "")
        else:
            raise ValueError(
                f"No annotation columns found in {parquet_path}. "
                f"Expected 'mol_annotation_all_classes' or 'mol_annotation_class_*'. "
                f"Available columns: {annotation_df.columns}"
            )

    possible_targets_df = (
        annotation_df if "possible_targets" in annotation_df.columns else None
    )

    annotated = AnnotatedLMDBGraphDataset(
        lmdb_dataset=lmdb_ds,
        annotation_df=annotation_df,
        annotation_type=annotation_type,
        possible_targets_df=possible_targets_df,
        target_classes=target_names,
        flat_classes=FLAT_CLASSES,
    )

    if len(annotated) == 0:
        raise ValueError(
            f"Split '{split}' has 0 samples in LMDB at {lmdb_path}."
        )

    loader = PyGDataLoader(
        annotated, batch_size=batch_size, shuffle=False, num_workers=0
    )

    all_X, all_y, all_pt, all_ids = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            emb = encoder(batch)
            all_X.append(emb.cpu().numpy())

            y = batch.y.cpu().numpy()
            if y.ndim == 2 and y.shape[1] == 1:
                y = y.squeeze(1)
            all_y.append(y)

            pt = batch.possible_targets.cpu().numpy()
            if pt.ndim == 2 and pt.shape[1] == 1:
                pt = pt.squeeze(1)
            all_pt.append(pt)

            all_ids.append(batch.spectrum_id.cpu().numpy())

    X = np.concatenate(all_X).astype(np.float32)
    y = np.concatenate(all_y).astype(np.float32)
    pt = np.concatenate(all_pt).astype(np.float32)
    ids = np.concatenate(all_ids).astype(np.int64)
    return X, y, pt, ids


def build_balanced_context(
    X: np.ndarray,
    y: np.ndarray,
    pt: np.ndarray,
    class_idx: int,
    max_context_size: int,
    balance_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    if y.ndim == 1:
        y_c = y
    else:
        y_c = y[:, class_idx]

    if pt.ndim == 1:
        pt_c = pt
    else:
        pt_c = pt[:, class_idx]

    mask = pt_c > 0.5
    X_cand = X[mask]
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

    n_pos = min(int(max_context_size / (1 + balance_ratio)), len(positives))
    n_neg = min(int(n_pos * balance_ratio), len(negatives))

    rng = np.random.RandomState(seed)
    pos_idx = rng.choice(len(positives), size=n_pos, replace=False)
    neg_idx = rng.choice(len(negatives), size=n_neg, replace=False)

    X_ctx = np.concatenate([positives[pos_idx], negatives[neg_idx]], axis=0)
    y_ctx = np.concatenate(
        [np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)]
    )
    return X_ctx, y_ctx, n_pos, n_neg


def _specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    if tn + fp == 0:
        return 0.0
    return float(tn / (tn + fp))


def _compute_split_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Optional[dict]:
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
    specificity = _specificity_score(y_true, y_pred)

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "specificity": specificity,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_in_bounds": len(y_true),
        "threshold": threshold,
    }


def _get_safe_cname(cname: str) -> str:
    return cname.replace("/", "_").replace(" ", "_").replace(":", "_")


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
        raise ValueError(
            f"Unknown backend: {backend}. Must be 'tabpfn' or 'tabicl'."
        )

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
            probs_masked = clf.predict_proba(X_split[mask])[:, 1]
            probs[mask] = probs_masked.astype(np.float32)

        predictions[split_name] = {
            "probs": probs,
            "preds": (probs >= threshold).astype(np.int8),
            "labels": y_c.astype(np.int8),
            "in_bounds": mask,
        }

        if split_name in ("val", "test"):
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
        if backend == "tabpfn":
            from tabpfn.model_loading import save_fitted_tabpfn_model

            save_fitted_tabpfn_model(clf, str(clf_path))
        else:
            clf.save(
                str(clf_path),
                save_model_weights=False,
                save_training_data=True,
                save_kv_cache=True,
            )

    result = {
        **metrics,
        "context_size": len(X_ctx),
        "context_pos": ctx_pos,
        "context_neg": ctx_neg,
        "insufficient_data": False,
    }
    return result, predictions


def compute_aggregate_metrics(
    per_class_metrics: Dict[str, dict],
    all_predictions: Dict[str, Dict[str, dict]],
) -> dict:
    aggregate: Dict[str, dict] = {}

    for split in ("val", "test"):
        valid_classes = [
            cname
            for cname, m in per_class_metrics.items()
            if not m.get("insufficient_data") and split in m
        ]

        n_skipped = sum(
            1 for m in per_class_metrics.values() if m.get("insufficient_data")
        )

        if not valid_classes:
            aggregate[split] = {
                "micro": None,
                "macro": None,
                "n_classes_evaluated": 0,
                "n_classes_skipped": n_skipped,
            }
            continue

        # Macro average
        macro = {}
        for key in ("precision", "recall", "f1", "auroc"):
            vals = [
                per_class_metrics[c][split][key]
                for c in valid_classes
                if per_class_metrics[c][split].get(key) is not None
            ]
            macro[key] = float(np.mean(vals)) if vals else None

        # Micro average: flatten all (sample, class) pairs for in-bounds samples
        all_y_true = []
        all_y_prob = []
        all_y_pred = []
        for cname in valid_classes:
            split_preds = all_predictions[cname][split]
            mask = split_preds["in_bounds"]
            all_y_true.extend(split_preds["labels"][mask].tolist())
            all_y_prob.extend(split_preds["probs"][mask].tolist())
            all_y_pred.extend(split_preds["preds"][mask].tolist())

        y_true_arr = np.array(all_y_true, dtype=np.int64)
        y_prob_arr = np.array(all_y_prob, dtype=np.float32)
        y_pred_arr = np.array(all_y_pred, dtype=np.int64)

        micro = {
            "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
            "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
            "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        }
        try:
            micro["auroc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
        except ValueError:
            micro["auroc"] = None

        aggregate[split] = {
            "micro": micro,
            "macro": macro,
            "n_classes_evaluated": len(valid_classes),
            "n_classes_skipped": n_skipped,
        }

    return aggregate


def save_predictions(
    all_predictions: Dict[str, Dict[str, dict]],
    target_names: List[str],
    ids_per_split: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    split_order = ("train", "val", "test")
    rows = []
    for split_name in split_order:
        sids = ids_per_split[split_name]
        for sid in sids:
            rows.append({"spectrum_id": int(sid), "split": split_name})

    df = pl.DataFrame(rows)

    for class_name in target_names:
        safe_name = _get_safe_cname(class_name)
        probs_col = []
        preds_col = []
        labels_col = []
        in_bounds_col = []

        for split_name in split_order:
            if class_name in all_predictions and split_name in all_predictions[class_name]:
                preds = all_predictions[class_name][split_name]
                probs_col.extend(preds["probs"].tolist())
                preds_col.extend(preds["preds"].tolist())
                labels_col.extend(preds["labels"].tolist())
                in_bounds_col.extend(preds["in_bounds"].tolist())
            else:
                n = len(ids_per_split[split_name])
                probs_col.extend([0.0] * n)
                preds_col.extend([0] * n)
                labels_col.extend([0] * n)
                in_bounds_col.extend([False] * n)

        df = df.with_columns(
            pl.Series(f"prob_{safe_name}", probs_col, dtype=pl.Float32),
            pl.Series(f"pred_{safe_name}", preds_col, dtype=pl.Int8),
            pl.Series(f"label_{safe_name}", labels_col, dtype=pl.Int8),
            pl.Series(f"in_bounds_{safe_name}", in_bounds_col, dtype=pl.Boolean),
        )

    df.write_parquet(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="TabPFN/TabICL classification using frozen spectral encoder."
    )
    parser.add_argument(
        "--checkpoint-path", type=Path, required=True,
        help="Path to Stage 3 finetune checkpoint directory"
    )
    parser.add_argument(
        "--lmdb-dir", type=Path, required=True,
        help="Path to LMDB directory with graph DBs + split parquets"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Directory to save results"
    )
    parser.add_argument(
        "--target-classes", nargs="+", default=None,
        help="Space-separated class names (default: all from checkpoint config)"
    )
    parser.add_argument(
        "--backend", choices=["tabpfn", "tabicl"], default="tabpfn",
        help="Which in-context model to use"
    )
    parser.add_argument(
        "--max-context-size", type=int, default=20000,
        help="Max samples in TabPFN/TabICL context per class"
    )
    parser.add_argument(
        "--balance-ratio", type=float, default=1.0,
        help="Ratio of negatives to positives in context"
    )
    parser.add_argument(
        "--positive-threshold", type=float, default=0.5,
        help="Threshold for binary prediction"
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda",
        help="Device for encoder inference"
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Batch size for embedding extraction"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for context sampling"
    )
    parser.add_argument(
        "--no-save-classifiers", action="store_true",
        help="Skip saving fitted classifiers to disk"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite output directory if it exists"
    )
    args = parser.parse_args()

    if args.balance_ratio <= 0:
        raise ValueError(
            f"balance_ratio must be > 0, got {args.balance_ratio}."
        )
    if args.max_context_size < 2:
        raise ValueError(
            f"max_context_size must be >= 2, got {args.max_context_size}."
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

    logger.info("Loading encoder from checkpoint...")
    encoder, target_names, bounds = load_encoder(
        args.checkpoint_path, args.device
    )

    if args.target_classes is not None:
        for tc in args.target_classes:
            if tc not in target_names:
                raise ValueError(
                    f"Target class '{tc}' not found in checkpoint config. "
                    f"Available classes: {target_names}"
                )
        target_names = args.target_classes

    logger.info(f"Target classes: {target_names}")

    lmdb_graph_dir, annotation_dir = _resolve_lmdb_dir(args.lmdb_dir)
    logger.info(f"Using LMDB graphs: {lmdb_graph_dir}")
    logger.info(f"Using annotations: {annotation_dir}")

    logger.info("Extracting embeddings...")
    embeddings = {}
    ids_per_split = {}
    for split in ("train", "val", "test"):
        logger.info(f"  Processing {split}...")
        X, y, pt, ids = extract_embeddings(
            encoder,
            lmdb_graph_dir,
            annotation_dir,
            split,
            target_names,
            args.batch_size,
            args.device,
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
        logger.info(f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}")
        try:
            metrics, predictions = fit_and_evaluate(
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
                balance_ratio=args.balance_ratio,
                seed=args.seed,
                device=args.device,
            )
            per_class_metrics[class_name] = metrics
            all_predictions[class_name] = predictions
            logger.info(
                f"[{class_name}] Done. Context: {metrics['context_size']} "
                f"({metrics['context_pos']} pos, {metrics['context_neg']} neg)"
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
    aggregate_metrics = compute_aggregate_metrics(per_class_metrics, all_predictions)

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
