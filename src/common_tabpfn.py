"""Common utilities for TabPFN / TabICL classification pipelines.

This module provides checkpoint loading, model loading, embedding extraction,
classifier I/O wrappers, and metric helpers shared across tabpfn scripts.
"""

import json
import logging
import math
import re
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.configs.definitions import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    GNNArchitectureConfig,
    MLPHeadConfig,
    PretrainEncoderConfig,
)
from src.data.graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from src.data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from src.model.simple_gnn import SimpleGNNClassifier
from src.model.stage1_model import SpectralFingerprintRegressor
from src.training.trainer import load_weights

logger = logging.getLogger(__name__)


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def _get_safe_cname(cname: str) -> str:
    return re.sub(r"[^\w\-]", "_", cname)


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


def load_model(checkpoint_dir: Path, device: str, embedding_source: str):
    ckpt_path = checkpoint_dir / "best_model.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"best_model.ckpt not found in {checkpoint_dir}. "
            f"Training must produce this file."
        )

    configs = load_configs_from_checkpoint(checkpoint_dir)
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]
    training_kwargs = configs.get("training_config", {})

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

    is_finetuned = "encoder_architecture" in model_kwargs
    is_pretrain = "architecture" in model_kwargs and "fingerprint_dim" in model_kwargs

    if not is_finetuned and not is_pretrain:
        raise ValueError(
            f"Cannot determine checkpoint type from model_config keys: {list(model_kwargs.keys())}. "
            f"Expected 'encoder_architecture' (Stage 3 finetuned) or "
            f"'architecture' + 'fingerprint_dim' (Stage 1 pretrain)."
        )

    if is_finetuned:
        if "num_classes" in model_kwargs:
            model_kwargs.pop("num_classes")

        if "encoder_architecture" in model_kwargs and isinstance(
            model_kwargs["encoder_architecture"], dict
        ):
            model_kwargs["encoder_architecture"] = GNNArchitectureConfig(
                **_filter_kwargs(
                    GNNArchitectureConfig, model_kwargs["encoder_architecture"]
                )
            )
        if "head" in model_kwargs and isinstance(model_kwargs["head"], dict):
            model_kwargs["head"] = MLPHeadConfig(
                **_filter_kwargs(MLPHeadConfig, model_kwargs["head"])
            )

        data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))
        model_cfg = FinetuneModelConfig(
            **_filter_kwargs(FinetuneModelConfig, model_kwargs)
        )

        if hasattr(model_cfg, "encoder_architecture"):
            model_cfg.encoder_architecture.formula_length = data_cfg.formula_length
            model_cfg.encoder_architecture.graph_type = data_cfg.graph_type

        target_names = training_kwargs.get("target_classes")
        if target_names is None and "all_classes" in data_cfg.annotations_to_generate:
            target_names = FLAT_CLASSES

        num_classes = len(target_names) if target_names is not None else 0
        model = SimpleGNNClassifier(
            model_cfg,
            norm_vec_formula_elements=max_formula_vec,
            max_dbe_val=max_dbe_val,
            num_classes=num_classes,
        )
        load_weights(model, str(ckpt_path), mode="finetuned_full")
        model_type = "finetuned"

        if embedding_source == "encoder":
            extract_fn = lambda batch: model.encoder(batch)
            embed_dim = model.encoder.output_dim
        elif embedding_source == "head":
            extract_fn = lambda batch: model(batch)
            embed_dim = num_classes
        else:
            raise ValueError(f"Unknown embedding_source: {embedding_source}")

    else:
        if "architecture" in model_kwargs and isinstance(
            model_kwargs["architecture"], dict
        ):
            model_kwargs["architecture"] = GNNArchitectureConfig(
                **_filter_kwargs(GNNArchitectureConfig, model_kwargs["architecture"])
            )
        if "fingerprint_head" in model_kwargs and isinstance(
            model_kwargs["fingerprint_head"], dict
        ):
            model_kwargs["fingerprint_head"] = MLPHeadConfig(
                **_filter_kwargs(MLPHeadConfig, model_kwargs["fingerprint_head"])
            )
        if "projection_head" in model_kwargs and isinstance(
            model_kwargs["projection_head"], dict
        ):
            model_kwargs["projection_head"] = MLPHeadConfig(
                **_filter_kwargs(MLPHeadConfig, model_kwargs["projection_head"])
            )

        data_cfg = EncoderPretrainDataConfig(
            **_filter_kwargs(EncoderPretrainDataConfig, data_kwargs)
        )
        model_cfg = PretrainEncoderConfig(
            **_filter_kwargs(PretrainEncoderConfig, model_kwargs)
        )

        if hasattr(model_cfg, "architecture"):
            model_cfg.architecture.formula_length = data_cfg.formula_length
            model_cfg.architecture.graph_type = data_cfg.graph_type

        target_names = training_kwargs.get("target_classes")
        train_ann = training_kwargs.get("train_annotation")
        if target_names is None:
            if train_ann == "all_classes":
                target_names = FLAT_CLASSES

        # Resolve target_dim the same way training does
        if train_ann and train_ann.startswith("embedding_"):
            model_name = train_ann[len("embedding_"):]
            if model_name not in EMBEDDING_DIMS:
                raise ValueError(
                    f"Unknown embedding model '{model_name}' in checkpoint train_annotation. "
                    f"Supported: {list(EMBEDDING_DIMS.keys())}"
                )
            target_dim = EMBEDDING_DIMS[model_name]
        elif train_ann == "fingerprint":
            fp_params = data_cfg.fingerprint_params
            if fp_params is None:
                raise ValueError(
                    "train_annotation='fingerprint' but data_cfg.fingerprint_params is None. "
                    f"data_config keys: {list(data_kwargs.keys())}"
                )
            target_dim = fp_params.fpSize
        else:
            target_dim = model_cfg.fingerprint_dim

        model = SpectralFingerprintRegressor(
            model_cfg,
            norm_vec_formula_elements=max_formula_vec,
            max_dbe_val=max_dbe_val,
            target_dim=target_dim,
        )
        load_weights(model, str(ckpt_path), mode="strict")
        model_type = "pretrain"

        if embedding_source == "encoder":
            extract_fn = lambda batch: model.encoder(batch)
            embed_dim = model.encoder.output_dim
        elif embedding_source == "head":
            extract_fn = lambda batch: model(batch)[0]
            embed_dim = target_dim
        else:
            raise ValueError(f"Unknown embedding_source: {embedding_source}")

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    if embed_dim > 200:
        logger.warning(
            f"Embedding dimension {embed_dim} exceeds TabPFN-3 recommended "
            f"limit of 200 features for 1M-sample contexts. Results may degrade."
        )

    return model, model_type, target_names, configs["bounds"], extract_fn, embed_dim


def _resolve_targets_dir(
    graphs_dir: Path,
    expected_ann_col: str,
    data_config: Dict[str, Any],
    target_annotation: str,
    targets_dir_override: Optional[Path] = None,
) -> Path:
    if targets_dir_override is not None:
        if not targets_dir_override.exists():
            raise FileNotFoundError(
                f"Explicit --targets-dir not found: {targets_dir_override}"
            )
        if not (targets_dir_override / "train.parquet").exists():
            raise FileNotFoundError(
                f"No train.parquet in explicit --targets-dir: {targets_dir_override}"
            )
        return targets_dir_override

    if not graphs_dir.exists():
        raise FileNotFoundError(f"graphs_dir not found: {graphs_dir}")

    # Fast path: flat layout where parquets live next to LMDBs
    direct_parquet = graphs_dir / "train.parquet"
    if direct_parquet.exists():
        try:
            schema = pl.scan_parquet(str(direct_parquet)).collect_schema()
            if expected_ann_col in schema:
                return graphs_dir
        except Exception:
            pass

    # Standard nested layout: look for targets_* subdirectories
    candidates = [
        p
        for p in graphs_dir.iterdir()
        if p.is_dir()
        and p.name.startswith("targets_")
        and (p / "train.parquet").exists()
    ]

    matches = []
    for cand in candidates:
        try:
            schema = pl.scan_parquet(str(cand / "train.parquet")).collect_schema()
            if expected_ann_col in schema:
                matches.append(cand)
        except Exception:
            continue

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No targets_* directory under {graphs_dir} contains train.parquet "
            f"with expected annotation column '{expected_ann_col}'. "
            f"Candidate directories: {[c.name for c in candidates] or 'none'}. "
            f"Please ensure data was prepared with annotation '{expected_ann_col}'."
        )

    if len(matches) == 1:
        return matches[0]

    # Disambiguation strategy 1: metadata match via targets_meta.json
    meta_matches = []
    for cand in matches:
        meta_path = cand / "targets_meta.json"
        if meta_path.exists():
            try:
                with open(meta_path, "r") as fh:
                    meta = json.load(fh)
                if meta.get("train_annotation") == target_annotation:
                    meta_matches.append(cand)
            except Exception:
                continue

    if len(meta_matches) == 1:
        logger.info(
            f"Selected targets directory via metadata match: {meta_matches[0].name}"
        )
        return meta_matches[0]
    elif len(meta_matches) > 1:
        matches = meta_matches

    # Disambiguation strategy 2: annotation completeness score
    expected_ann_cols = {
        f"mol_annotation_{ann}"
        for ann in data_config.get("annotations_to_generate", [])
    }

    scored = []
    for cand in matches:
        try:
            schema = pl.scan_parquet(str(cand / "train.parquet")).collect_schema()
            score = sum(1 for col in expected_ann_cols if col in schema)
            scored.append((score, cand))
        except Exception:
            continue

    if scored:
        max_score = max(s for s, _ in scored)
        best = [c for s, c in scored if s == max_score]
        if len(best) == 1:
            logger.info(
                f"Selected targets directory via annotation completeness: {best[0].name}"
            )
            return best[0]
        matches = best

    # Disambiguation strategy 3: recency fallback
    most_recent = max(matches, key=lambda p: p.stat().st_mtime)
    logger.warning(
        f"Multiple targets_* directories contain annotation '{expected_ann_col}'. "
        f"Choosing the most recent: {most_recent.name}. "
        f"To override, pass --targets-dir {most_recent}."
    )
    return most_recent


def _resolve_graphs_dir(lmdb_dir: Path) -> Path:
    if not lmdb_dir.exists():
        raise FileNotFoundError(
            f"lmdb_dir not found: {lmdb_dir}. "
            f"Please ensure the data preparation step has been run."
        )

    candidates = [
        p for p in lmdb_dir.iterdir()
        if p.is_dir() and p.name.startswith("graphs_")
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No graphs_* directory found under {lmdb_dir}. "
            f"Expected a subdirectory starting with 'graphs_'. "
            f"Please run the data preparation pipeline first."
        )

    if len(candidates) == 1:
        logger.info(f"Resolved graphs directory: {candidates[0]}")
        return candidates[0]

    most_recent = max(candidates, key=lambda p: p.stat().st_mtime)
    logger.warning(
        f"Multiple graphs_* directories found under {lmdb_dir}. "
        f"Choosing the most recent: {most_recent.name}."
    )
    return most_recent


def extract_embeddings(
    extract_fn: Callable,
    lmdb_graph_dir: Path,
    annotation_dir: Path,
    split: str,
    target_names: List[str],
    batch_size: int,
    device: str,
    annotation_type: Optional[str] = None,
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

    resolved_annotation_type: str
    if annotation_type is not None:
        ann_col = annotation_column_name(annotation_type)
        if ann_col not in annotation_df.columns:
            raise ValueError(
                f"Explicit annotation_type='{annotation_type}' maps to column '{ann_col}', "
                f"but '{ann_col}' not found in {parquet_path}. "
                f"Available columns: {annotation_df.columns}"
            )
        resolved_annotation_type = annotation_type
    else:
        if "mol_annotation_all_classes" in annotation_df.columns:
            resolved_annotation_type = "all_classes"
        else:
            ann_cols = [
                c
                for c in annotation_df.columns
                if c.startswith("mol_annotation_class_")
            ]
            if ann_cols:
                resolved_annotation_type = ann_cols[0].replace("mol_annotation_", "")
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
        annotation_type=resolved_annotation_type,
        possible_targets_df=possible_targets_df,
        target_classes=target_names,
        flat_classes=FLAT_CLASSES,
    )

    if len(annotated) == 0:
        raise ValueError(f"Split '{split}' has 0 samples in LMDB at {lmdb_path}.")

    loader = PyGDataLoader(
        annotated, batch_size=batch_size, shuffle=False, num_workers=0
    )

    all_X, all_y, all_pt, all_ids = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            emb = extract_fn(batch)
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


def embed_graphs(
    extract_fn: Callable,
    graphs: List[Data],
    batch_size: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run extract_fn over plain PyG Data graphs and return embeddings + spectrum_ids."""
    if not graphs:
        return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

    loader = PyGDataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    all_emb, all_ids = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            emb = extract_fn(batch)
            all_emb.append(emb.cpu().numpy())
            all_ids.append(batch.spectrum_id.cpu().numpy())

    emb = np.concatenate(all_emb).astype(np.float32)
    ids = np.concatenate(all_ids).astype(np.int64)
    return emb, ids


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
    f4 = float(fbeta_score(y_true, y_pred, beta=4, zero_division=0))
    specificity = _specificity_score(y_true, y_pred)

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f4": f4,
        "auroc": auroc,
        "specificity": specificity,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_in_bounds": len(y_true),
        "threshold": threshold,
    }


def _predict_proba_batched(clf, X: np.ndarray, batch_size: int) -> np.ndarray:
    if len(X) == 0:
        return np.array([], dtype=np.float32)
    if len(X) <= batch_size:
        proba = clf.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)
    outputs = []
    for i in range(0, len(X), batch_size):
        chunk = X[i : i + batch_size]
        proba = clf.predict_proba(chunk)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            outputs.append(proba[:, 1])
        else:
            outputs.append(proba)
    return np.concatenate(outputs).astype(np.float32)


def _predict_proba_with_fallback(
    clf,
    X: np.ndarray,
    batch_size: int,
    class_name: str,
    instance_idx: int,
    split_name: str,
) -> np.ndarray:
    """Predict probabilities with automatic batch-size halving on RuntimeError."""
    current = batch_size
    while current >= 1:
        try:
            return _predict_proba_batched(clf, X, current)
        except RuntimeError as exc:
            new_batch = current // 2
            if new_batch < 1:
                raise RuntimeError(
                    f"[{class_name}] Predict failed for instance {instance_idx} on {split_name} "
                    f"even with batch_size=1: {exc}"
                ) from exc
            logger.warning(
                f"[{class_name}] RuntimeError during predict for instance {instance_idx} on {split_name} "
                f"with batch_size={current}. Retrying with batch_size={new_batch}."
            )
            current = new_batch
    # Should never reach here, but satisfy type checker
    return _predict_proba_batched(clf, X, 1)


def save_classifier(clf, path: Path, backend: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "tabpfn":
        from tabpfn.model_loading import save_fitted_tabpfn_model

        save_fitted_tabpfn_model(clf, str(path))
    elif backend == "tabicl":
        clf.save(
            str(path),
            save_model_weights=False,
            save_training_data=True,
            save_kv_cache=True,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn' or 'tabicl'.")


def load_classifier(path: Path, backend: str, device: str):
    if backend == "tabpfn":
        from tabpfn.model_loading import load_fitted_tabpfn_model

        return load_fitted_tabpfn_model(str(path), device=device)
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        return TabICLClassifier.load(str(path), device=device)
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn' or 'tabicl'.")


def compute_aggregate_metrics(
    per_class_metrics: Dict[str, dict],
    all_predictions: Dict[str, Dict[str, dict]],
    eval_splits: List[str],
) -> dict:
    aggregate: Dict[str, dict] = {}

    for split in eval_splits:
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
        for key in ("precision", "recall", "f1", "f4", "auroc"):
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

        micro: dict[str, Any] = {
            "precision": float(
                precision_score(y_true_arr, y_pred_arr, zero_division=0)
            ),
            "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
            "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
            "f4": float(fbeta_score(y_true_arr, y_pred_arr, beta=4, zero_division=0)),
            "auroc": None,
        }
        try:
            micro["auroc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
        except ValueError:
            pass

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
            if (
                class_name in all_predictions
                and split_name in all_predictions[class_name]
            ):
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
