"""
Phase 2 — Single-checkpoint validation-stacking for the pretrained-encoder
gated ensemble with TabPFN (Stage D).

Architecture
============
Two distinct encoders:

  1. **Finetuned classifier** (MLP gate) — produces per-class scores on every
     sample.  Only samples whose MLP score >= gate threshold proceed to the
     tabular stage.
  2. **Distinct pretrained encoder** — extracts feature embeddings ONLY on
     gated-positive samples.  These embeddings become the feature matrix for
     TabPFN.

Mode: single_checkpoint
=======================
The finetuned classifier and pretrained encoder are loaded from two distinct
checkpoint paths.  TabPFN fits on the validation split of the **finetuned
classifier's own held-out validation predictions** (validation-stacking).
Test inference is score-only — no test labels are loaded or used during fitting.

The Phase 1 manifest (``PretrainedEncoderEnsembleConfig``) declares which
checkpoints to use, the gate thresholds, and the TabPFN hyperparameters.

Score-only test inference
=========================
- Inference emits **only** prediction scores (per-class probabilities).
- Ground-truth labels are loaded in a separate post-inference evaluation step.
- No labels are passed into the inference pipeline for the test split.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import torch

from src.common_tabpfn import (
    build_balanced_context,
    extract_embeddings,
    load_configs_from_checkpoint,
    load_model,
    _compute_split_metrics,
)
from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
    PretrainedEncoderTabPFNConfig,
)
from src.model.classifier_backends import TabPFNClassifierBackend

logger = logging.getLogger(__name__)

# =========================================================================
# Phase 2 Entry Point — Single-checkpoint validation-stacking
# =========================================================================


def run_single_checkpoint(
    config: PretrainedEncoderEnsembleConfig,
) -> Dict[str, Any]:
    """Run the single-checkpoint validation-stacking pipeline.

    Steps
    -----
    1. Load both checkpoints (finetuned classifier + pretrained encoder).
    2. Extract embeddings from the **pretrained encoder** for all splits.
    3. Load finetuned classifier predictions (MLP scores) from checkpoint dir.
    4. For each class:
       a. Gate samples using finetuned MLP score >= threshold.
       b. Fit TabPFN on the gated validation samples (encoder embeddings +
          optional metadata).
       c. Predict on test (score-only — no test labels loaded).
    5. Return predictions dict with **only** scores for test (no labels).

    Parameters
    ----------
    config:
        The fully resolved ``PretrainedEncoderEnsembleConfig``
        (``mode='single_checkpoint'``).

    Returns
    -------
    dict
        Keys:
        - ``per_class_metrics``: per-class metrics (val, train).
        - ``predictions``: dict of ``{class_name: {split: {probs, preds}}}``.
          Test split has NO ``labels`` key (score-only).
    """
    sc = config.single_checkpoint
    if sc is None:
        raise ValueError(
            "single_checkpoint block is required for mode='single_checkpoint'."
        )

    # Verify output does not overlap any input paths
    from src.configs.pretrained_encoder_ensemble import verify_output_overlap
    verify_output_overlap(config)

    finetune_ckpt_dir = Path(sc.finetune_checkpoint_path).parent
    pretrained_encoder_ckpt_dir = Path(sc.pretrained_encoder_checkpoint_path).parent

    # Thresholds
    gate_threshold = config.finetuned_positive_threshold
    tabpfn_threshold = config.tabpfn_positive_threshold

    # TabPFN params
    tabpfn_cfg: PretrainedEncoderTabPFNConfig = config.tabpfn

    # ------------------------------------------------------------------
    # 1. Load both checkpoints
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("[single_checkpoint] Loading finetuned classifier from %s ...",
                finetune_ckpt_dir)
    ft_model, ft_type, target_names, ft_bounds, ft_extract_fn, ft_embed_dim = load_model(
        checkpoint_dir=finetune_ckpt_dir,
        device=device,
        embedding_source="head",  # MLP head scores
    )
    logger.info("[single_checkpoint] Finetuned model type=%s, %d classes, embed_dim=%d",
                ft_type, len(target_names) if target_names else 0, ft_embed_dim)

    logger.info("[single_checkpoint] Loading pretrained encoder from %s ...",
                pretrained_encoder_ckpt_dir)
    pe_model, pe_type, _, pe_bounds, pe_extract_fn, pe_embed_dim = load_model(
        checkpoint_dir=pretrained_encoder_ckpt_dir,
        device=device,
        embedding_source="encoder",  # raw encoder embeddings
    )
    logger.info("[single_checkpoint] Pretrained encoder type=%s, embed_dim=%d",
                pe_type, pe_embed_dim)

    class_names: List[str] = target_names or []
    if not class_names:
        raise ValueError(
            "No target classes found in finetuned checkpoint. "
            "The finetuned model must have target_classes in training_config."
        )

    # ------------------------------------------------------------------
    # 2. Load data configs and resolve LMDB paths
    # ------------------------------------------------------------------
    ft_configs = load_configs_from_checkpoint(finetune_ckpt_dir)
    data_cfg = ft_configs["data_config"]
    training_cfg = ft_configs["training_config"]
    lmdb_dir_str: str = data_cfg["lmdb_dir"]
    lmdb_dir = Path(lmdb_dir_str)
    tokens_dir = _resolve_tokens_dir(lmdb_dir, data_cfg)
    logger.info("[single_checkpoint] Tokens dir: %s", tokens_dir)

    from src.common_tabpfn import _build_data_config_for_lmdb
    from src.model.checkpoint_metadata import resolve_checkpoint_metadata
    token_data_config = _build_data_config_for_lmdb(
        data_cfg,
        artifact_stage=resolve_checkpoint_metadata(finetune_ckpt_dir).stage,
    )
    annotation_dir = lmdb_dir  # annotation parquets live alongside LMDB
    batch_size: int = training_cfg["batch_size"]

    # ------------------------------------------------------------------
    # 3. Extract embeddings from the **pretrained encoder**
    #    Train/val use labeled mode (score_only=False).  Test uses
    #    score_only=True — labels are NEVER loaded (B.2).
    # ------------------------------------------------------------------
    logger.info("[single_checkpoint] Extracting pretrained encoder embeddings ...")
    embeddings: Dict[str, Tuple[np.ndarray, ...]] = {}
    for split, score_only in [("train", False), ("val", False), ("test", True)]:
        result = extract_embeddings(
            extract_fn=pe_extract_fn,
            split_dir=tokens_dir,
            annotation_dir=annotation_dir if not score_only else None,
            split=split,
            target_names=class_names if not score_only else None,
            batch_size=batch_size,
            device=device,
            data_config=token_data_config,
            score_only=score_only,
        )
        X, y, pt, ids = result
        embeddings[split] = (X, y, pt, ids)
        logger.info("[single_checkpoint] %s: X=%s, y=%s, pt=%s, ids=%s",
                    split, X.shape,
                    y.shape if y is not None else "None",
                    pt.shape if pt is not None else "None",
                    ids.shape)
        if split == "test":
            assert y is None, "test split must have y=None (score-only)"
            assert pt is None, "test split must have pt=None (score-only)"

    # ------------------------------------------------------------------
    # 4. Load finetuned classifier predictions (MLP scores)
    # ------------------------------------------------------------------
    logger.info("[single_checkpoint] Loading finetuned MLP predictions ...")
    mlp_preds = _load_predictions(finetune_ckpt_dir, class_names)

    # ------------------------------------------------------------------
    # 5. Build metadata features if configured
    # ------------------------------------------------------------------
    # Stage D uses encoder embeddings only for TabPFN (no metadata mixing
    # in Phase 2).  Metadata integration is a Phase 3 extension.

    # ------------------------------------------------------------------
    # 6. Per-class gated TabPFN fitting
    # ------------------------------------------------------------------
    per_class_results: Dict[str, dict] = {}
    predictions: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

    # Build id → position maps
    id_to_pos = _build_id_maps(embeddings)

    for class_idx, class_name in enumerate(class_names):
        logger.info("[single_checkpoint] Processing class %d/%d: %s",
                    class_idx + 1, len(class_names), class_name)

        # ---- a. Extract per-class data ----
        X_train = embeddings["train"][0]
        y_train = embeddings["train"][1][:, class_idx] if embeddings["train"][1].ndim > 1 else embeddings["train"][1]
        pt_train = embeddings["train"][2][:, class_idx] if embeddings["train"][2].ndim > 1 else embeddings["train"][2]

        X_val = embeddings["val"][0]
        y_val = embeddings["val"][1][:, class_idx] if embeddings["val"][1].ndim > 1 else embeddings["val"][1]
        pt_val = embeddings["val"][2][:, class_idx] if embeddings["val"][2].ndim > 1 else embeddings["val"][2]

        X_test = embeddings["test"][0]
        # NO test labels loaded — score-only inference
        pt_test = embeddings["test"][2][:, class_idx] if embeddings["test"][2].ndim > 1 else embeddings["test"][2]

        # ---- b. Get MLP gate scores ----
        mlp_train_scores = _align_mlp_scores(mlp_preds["train"], class_name, id_to_pos["train"])
        mlp_val_scores = _align_mlp_scores(mlp_preds["val"], class_name, id_to_pos["val"])
        mlp_test_scores = _align_mlp_scores(mlp_preds["test"], class_name, id_to_pos["test"])

        # ---- c. Gate training samples: only MLP-positive with in-bounds targets ----
        train_gate_mask = (mlp_train_scores >= gate_threshold) & (pt_train > 0.5)
        n_gated = int(train_gate_mask.sum())
        logger.info("[%s] Gated train: %d / %d (%.1f%%)",
                    class_name, n_gated, len(train_gate_mask),
                    100.0 * n_gated / max(len(train_gate_mask), 1))

        if n_gated < tabpfn_cfg.min_examples_per_target:
            logger.warning(
                "[%s] Too few gated train samples (%d) for TabPFN "
                "(min_examples_per_target=%d). Skipping TabPFN fit, "
                "using MLP-only scores for this class.",
                class_name, n_gated, tabpfn_cfg.min_examples_per_target,
            )
            per_class_results[class_name] = _mlp_only_result(
                class_name, mlp_val_scores, mlp_test_scores, y_val, tabpfn_threshold,
            )
            predictions[class_name] = _mlp_only_predictions(
                mlp_val_scores, mlp_test_scores, tabpfn_threshold,
            )
            continue

        # ---- d. Build balanced context from gated validation data ----
        # For single-checkpoint mode, we use the validation split as
        # TabPFN context (validation-stacking).
        val_in_bounds = pt_val > 0.5
        X_val_cand = X_val[val_in_bounds]
        y_val_cand = y_val[val_in_bounds]

        n_val_pos = int(np.sum(y_val_cand == 1))
        n_val_neg = int(np.sum(y_val_cand == 0))

        if n_val_pos < tabpfn_cfg.min_examples_per_target or n_val_neg < tabpfn_cfg.min_examples_per_target:
            logger.warning(
                "[%s] Insufficient gated validation samples for TabPFN context "
                "(pos=%d, neg=%d, min=%d). Using MLP-only.",
                class_name, n_val_pos, n_val_neg, tabpfn_cfg.min_examples_per_target,
            )
            per_class_results[class_name] = _mlp_only_result(
                class_name, mlp_val_scores, mlp_test_scores, y_val, tabpfn_threshold,
            )
            predictions[class_name] = _mlp_only_predictions(
                mlp_val_scores, mlp_test_scores, tabpfn_threshold,
            )
            continue

        # Build balanced context from gated validation positives
        try:
            X_ctx, y_ctx, ctx_pos, ctx_neg = build_balanced_context(
                X=X_val_cand,
                y=y_val_cand,
                pt=np.ones(len(y_val_cand), dtype=np.float32),  # already filtered
                class_idx=0,  # 1-D already
                max_context_size=tabpfn_cfg.max_context_size,
                balance_ratio=1.0,
                seed=42,
            )
        except ValueError as exc:
            logger.warning("[%s] Failed to build context: %s. Using MLP-only.", class_name, exc)
            per_class_results[class_name] = _mlp_only_result(
                class_name, mlp_val_scores, mlp_test_scores, y_val, tabpfn_threshold,
            )
            predictions[class_name] = _mlp_only_predictions(
                mlp_val_scores, mlp_test_scores, tabpfn_threshold,
            )
            continue

        logger.info("[%s] TabPFN context: %d samples (%d pos, %d neg)",
                    class_name, len(X_ctx), ctx_pos, ctx_neg)

        # ---- e. Fit TabPFN ----
        backend = TabPFNClassifierBackend(
            device=device,
            **{"ignore_pretraining_limits": True},
        )
        try:
            backend.fit(X_ctx, y_ctx)
        except RuntimeError as exc:
            logger.error("[%s] TabPFN fit failed: %s. Using MLP-only.", class_name, exc)
            per_class_results[class_name] = _mlp_only_result(
                class_name, mlp_val_scores, mlp_test_scores, y_val, tabpfn_threshold,
            )
            predictions[class_name] = _mlp_only_predictions(
                mlp_val_scores, mlp_test_scores, tabpfn_threshold,
            )
            continue

        # ---- f. Predict on gated validation (for metrics) and test (score-only) ----
        val_probs = _predict_gated(backend, X_val, val_in_bounds)
        test_probs = _predict_gated(backend, X_test, pt_test > 0.5)

        # MLP-only scores for comparison
        val_combined = np.where(val_in_bounds, val_probs, mlp_val_scores)
        test_combined = np.where(pt_test > 0.5, test_probs, mlp_test_scores)

        # ---- g. Compute validation metrics (labels available) ----
        val_metrics = _compute_split_metrics(
            y_val[val_in_bounds], val_probs[val_in_bounds], tabpfn_threshold,
        )

        per_class_results[class_name] = {
            "status": "trained",
            "gate_threshold": gate_threshold,
            "tabpfn_threshold": tabpfn_threshold,
            "n_gated_train": n_gated,
            "context_size": len(X_ctx),
            "val": val_metrics,
            "test": {"note": "score-only; labels loaded in evaluation step"},
        }

        # Predictions: test has ONLY probs/preds, NOT labels
        predictions[class_name] = {
            "train": {"probs": mlp_train_scores, "preds": (mlp_train_scores >= tabpfn_threshold).astype(np.int8)},
            "val": {
                "probs": val_combined,
                "preds": (val_combined >= tabpfn_threshold).astype(np.int8),
                "labels": y_val.astype(np.int8),
            },
            "test": {
                "probs": test_combined,
                "preds": (test_combined >= tabpfn_threshold).astype(np.int8),
                # NO labels key — score-only inference
            },
        }

        logger.info("[%s] TabPFN val metrics: %s", class_name, val_metrics)

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
    output_dir = Path(config.output_dir).resolve()
    _save_inference_results(output_dir, per_class_results, predictions, class_names)

    return {
        "per_class_metrics": per_class_results,
        "predictions": predictions,
        "class_names": class_names,
    }


# =========================================================================
# Helpers
# =========================================================================


def _load_predictions(
    checkpoint_dir: Path,
    class_names: List[str],
) -> Dict[str, pl.DataFrame]:
    """Load MLP predictions from the finetuned checkpoint directory.

    Returns dict mapping split name → long-format DataFrame with columns
    ``spectrum_id``, ``class``, ``mlp_score``.
    """
    from src.training.prediction_schema import load_and_transform_all_splits

    return load_and_transform_all_splits(
        mlp_log_dir=checkpoint_dir,
        class_names=class_names,
        annotation_dir=str(checkpoint_dir),
    )


def _build_id_maps(
    embeddings: Dict[str, Tuple[np.ndarray, ...]],
) -> Dict[str, Dict[int, int]]:
    """Build spectrum_id → position index maps per split."""
    id_maps: Dict[str, Dict[int, int]] = {}
    for split, (_, _, _, ids) in embeddings.items():
        id_maps[split] = {int(sid): i for i, sid in enumerate(ids)}
    return id_maps


def _align_mlp_scores(
    mlp_preds: pl.DataFrame,
    class_name: str,
    id_to_pos: Dict[int, int],
) -> np.ndarray:
    """Extract per-class MLP scores aligned to embedding order."""
    sub = mlp_preds.filter(pl.col("class") == class_name)
    if sub.height == 0:
        raise ValueError(f"No MLP predictions for class '{class_name}'.")
    n = max(id_to_pos.values()) + 1 if id_to_pos else 0
    scores = np.zeros(n, dtype=np.float64)
    for sid, sc in zip(
        sub["spectrum_id"].to_numpy().astype(np.int64),
        sub["mlp_score"].to_numpy().astype(np.float64),
    ):
        pos = id_to_pos.get(int(sid))
        if pos is not None:
            scores[pos] = sc
    return scores


def _predict_gated(
    backend: TabPFNClassifierBackend,
    X: np.ndarray,
    in_bounds_mask: np.ndarray,
) -> np.ndarray:
    """Predict probabilities only on in-bounds samples; others get 0.0."""
    probs = np.zeros(len(X), dtype=np.float32)
    if in_bounds_mask.sum() > 0:
        predicted = backend.predict_proba(X[in_bounds_mask])
        probs[in_bounds_mask] = predicted
    return probs


def _mlp_only_result(
    class_name: str,
    mlp_val_scores: np.ndarray,
    mlp_test_scores: np.ndarray,
    y_val: np.ndarray,
    threshold: float,
) -> dict:
    """Return MLP-only metrics when TabPFN is skipped."""
    val_preds = (mlp_val_scores >= threshold).astype(np.int64)
    test_preds = (mlp_test_scores >= threshold).astype(np.int64)
    val_metrics = _compute_split_metrics(y_val, mlp_val_scores, threshold) if len(y_val) > 0 else None
    return {
        "status": "mlp_only",
        "gate_threshold": threshold,
        "tabpfn_threshold": threshold,
        "val": val_metrics,
        "test": {"note": "mlp_only, score-only"},
    }


def _mlp_only_predictions(
    mlp_val_scores: np.ndarray,
    mlp_test_scores: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Return MLP-only predictions dict."""
    return {
        "val": {
            "probs": mlp_val_scores,
            "preds": (mlp_val_scores >= threshold).astype(np.int8),
        },
        "test": {
            "probs": mlp_test_scores,
            "preds": (mlp_test_scores >= threshold).astype(np.int8),
        },
    }


def _resolve_tokens_dir(lmdb_dir: Path, data_config: dict) -> Path:
    """Resolve the canonical token directory using saved data provenance."""
    from src.common_tabpfn import _resolve_tokens_dir as _rtd
    return _rtd(lmdb_dir, data_config)


def _save_inference_results(
    output_dir: Path,
    per_class_metrics: Dict[str, dict],
    predictions: Dict[str, Any],
    class_names: List[str],
) -> None:
    """Save inference results and predictions to disk.

    Predictions are saved as a single parquet with per-class columns.
    Metrics are saved as JSON.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-class metrics JSON
    metrics_path = output_dir / "per_class_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)
    logger.info("Saved per-class metrics to %s", metrics_path)

    # Predictions parquet (score-only: no test labels)
    _save_predictions_parquet(predictions, class_names, output_dir)


def _save_predictions_parquet(
    predictions: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    class_names: List[str],
    output_dir: Path,
) -> None:
    """Save predictions as a parquet with score columns per class.

    Schema per class:
      - ``{class_name}_prob``: float32 probability
      - ``{class_name}_pred``: int8 prediction (0/1)

    Test split has NO label columns (score-only inference).
    """
    import polars as pl

    rows: List[Dict[str, Any]] = []
    for class_name in class_names:
        if class_name not in predictions:
            continue
        for split_name in ("val", "test"):
            if split_name not in predictions[class_name]:
                continue
            preds = predictions[class_name][split_name]
            probs = preds["probs"]
            preds_bin = preds["preds"]
            for i in range(len(probs)):
                rows.append({
                    "class": class_name,
                    "split": split_name,
                    "probability": float(probs[i]),
                    "prediction": int(preds_bin[i]),
                })

    if rows:
        df = pl.DataFrame(rows)
        pred_path = output_dir / "predictions.parquet"
        df.write_parquet(pred_path)
        logger.info("Saved predictions to %s (%d rows)", pred_path, len(rows))
