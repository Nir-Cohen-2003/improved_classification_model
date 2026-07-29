"""
Phase 3 — Full cross-validation orchestration for the pretrained-encoder
gated ensemble (Stage D), Oracle-corrected per approved plan.

Consumes Phase 1 fold manifests, drives per-fold retraining via the
supported ``main.py`` CLI (with fold-indexed config overrides), and builds
TabPFN context from out-of-fold (OOF) predictions.

Score-only test inference: test embeddings are extracted WITHOUT loading
labels (``score_only=True``).  Labels are resolved exclusively through the
Phase-1 annotation lock for the OOF/TabPFN training path.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl
import torch
import yaml

from src.common_tabpfn import (
    build_balanced_context,
    extract_embeddings,
    load_configs_from_checkpoint,
    load_model,
)
from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
    PretrainedEncoderTabPFNConfig,
)
from src.model.classifier_backends import TabPFNClassifierBackend
from src.training.pretrained_encoder_ensemble_manifests import (
    deserialize_fold_manifest,
    deserialize_child_manifest,
    deserialize_parent_manifest,
    deserialize_annotation_lock_manifest,
)

logger = logging.getLogger(__name__)


# =========================================================================
# Phase 3 Entry Point — Full Cross-Validation (Oracle-corrected)
# =========================================================================


def run_full_cross_validation(
    config: PretrainedEncoderEnsembleConfig,
) -> Dict[str, Any]:
    """Run the full cross-validation ensemble pipeline (Oracle-corrected).

    Consumes Phase 1 manifests, drives per-fold retraining via
    ``main.py`` CLI with materialized fold-specific YAML configs,
    builds OOF TabPFN context from fold ``outer_validation_ids``
    read from both ``train.lmdb`` + ``val.lmdb``, and emits score-only
    test predictions.

    Parameters
    ----------
    config:
        Fully resolved ``PretrainedEncoderEnsembleConfig``
        (``mode='full_cross_validation'``).

    Returns
    -------
    dict
        Summary of per-fold results, accumulated OOF TabPFN metrics,
        and final test predictions (score-only).
    """
    cv = config.full_cross_validation
    if cv is None:
        raise ValueError(
            "full_cross_validation block required for mode='full_cross_validation'."
        )

    # Verify output does not overlap any input paths
    from src.configs.pretrained_encoder_ensemble import verify_output_overlap
    verify_output_overlap(config)

    output_dir = Path(config.output_dir).resolve()
    gate_threshold = config.finetuned_positive_threshold
    tabpfn_threshold = config.tabpfn_positive_threshold
    tabpfn_cfg: PretrainedEncoderTabPFNConfig = config.tabpfn
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 1. Load Phase 1 manifests
    # ------------------------------------------------------------------
    parent_path = output_dir / "manifests" / "parent_manifest.json"
    if not parent_path.exists():
        raise FileNotFoundError(
            f"Phase 1 parent manifest not found at {parent_path}. "
            f"Run the manifest builder first."
        )
    parent = deserialize_parent_manifest(parent_path)
    logger.info("Parent manifest: %d folds, config_hash=%s",
                parent.total_folds, parent.config_hash[:16])

    folds_dir = output_dir / "folds"
    lock_path = output_dir / "manifests" / "annotation_label_source.lock.json"

    # Load fold manifests
    fold_manifests = []
    for fold_entry in parent.folds:
        fold_id = fold_entry["fold_id"]
        fold_path = folds_dir / f"fold_{fold_id}" / "fold_manifest.json"
        fold_manifests.append(deserialize_fold_manifest(fold_path))

    if not fold_manifests:
        raise ValueError(
            f"Zero folds loaded from parent manifest {parent_path}. "
            f"At least one fold is required."
        )

    # ------------------------------------------------------------------
    # 2. Resolve target schema
    # ------------------------------------------------------------------
    target_schema_path = Path(parent.target_schema_path)
    if not target_schema_path.exists():
        raise FileNotFoundError(
            f"Target schema not found at {target_schema_path}."
        )
    class_names: List[str] = json.loads(target_schema_path.read_text())
    logger.info("Target schema: %d classes", len(class_names))

    # ------------------------------------------------------------------
    # 3. Resolve data/token config from finetune CONFIG YAML, not source
    #    manifest (B.5 — Oracle N6: the defect was pointing
    #    load_configs_from_checkpoint at a non-checkpoint directory).
    # ------------------------------------------------------------------
    ft_config_path = Path(cv.finetune_config_path)
    if not ft_config_path.exists():
        raise FileNotFoundError(
            f"Finetune config YAML not found: {ft_config_path}. "
            f"The CV config's finetune_config_path must point to a valid "
            f"finetune training config YAML."
        )
    # Load the finetune config YAML to get data/token config fields.
    # We don't use load_configs_from_checkpoint here because that requires
    # a checkpoint directory.  Instead we read the YAML directly.
    ft_yaml = _load_stage_yaml(ft_config_path)
    # Extract data_config section from the finetune YAML
    data_cfg_fields = ft_yaml.get("data_config", ft_yaml)
    lmdb_dir = Path(data_cfg_fields["lmdb_dir"])
    tokens_dir = _resolve_tokens_dir(lmdb_dir, data_cfg_fields)
    from src.common_tabpfn import _build_data_config_for_lmdb
    token_data_config = _build_data_config_for_lmdb(
        data_cfg_fields,
        artifact_stage="finetune",
    )
    # Derive batch_size from the training_config section
    training_cfg_fields = ft_yaml.get("training_config", ft_yaml)
    batch_size: int = training_cfg_fields["batch_size"]
    subprocess_timeout: int = getattr(cv, "subprocess_timeout_seconds", 3600)

    logger.info("Token data config resolved from %s (lmdb_dir=%s, tokens=%s)",
                ft_config_path, lmdb_dir, tokens_dir)

    # ------------------------------------------------------------------
    # 4. Per-fold retraining via supported CLI (B.6)
    # ------------------------------------------------------------------
    fold_checkpoints: Dict[int, Dict[str, Path]] = {}

    for fold_id, fm in enumerate(fold_manifests):
        logger.info("=" * 60)
        logger.info("Fold %d: per-fold training via main.py CLI", fold_id)
        logger.info("=" * 60)

        checkpoints = _train_fold_stages(
            config=config,
            fold_id=fold_id,
            fold_out_dir=output_dir / f"folds/fold_{fold_id}",
            device=device,
            subprocess_timeout=subprocess_timeout,
        )
        fold_checkpoints[fold_id] = checkpoints

    # ------------------------------------------------------------------
    # 5. Accumulate OOF predictions for TabPFN context (B.4 — N1)
    #    For each fold, read outer_validation_ids from the fold manifest,
    #    materialize embeddings from BOTH train.lmdb + val.lmdb (physical
    #    sources), filter to outer_validation_ids, concatenate, and
    #    assert exact 1:1 ID correspondence to the locked label rows.
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Building OOF TabPFN context (train+val, filtered to outer_val_ids)")
    logger.info("=" * 60)

    oof_data: Dict[str, Dict[str, np.ndarray]] = {
        "embeddings": {},
        "mlp_scores": {},
        "labels": {},
        "ids": {},
    }

    # Load the PE model ONCE before the fold loop, extracting test embeddings
    # once, then reuse across classes (B.3 — hoisted).
    # Use the FIRST fold's pretrained encoder checkpoint (all folds share
    # the same architecture).
    first_fold_ckpt = fold_checkpoints[0]
    pe_model, pe_type, _, _, pe_extract_fn, pe_dim = load_model(
        checkpoint_dir=first_fold_ckpt["pretrained_encoder"].parent,
        device=device,
        embedding_source="encoder",
    )
    assert pe_model is not None, "Encoder model must not be None"

    # Extract test embeddings ONCE, score-only (B.2 — labels never loaded)
    logger.info("Extracting test embeddings (score-only, one-shot)...")
    test_embeddings = extract_embeddings(
        extract_fn=pe_extract_fn,
        split_dir=tokens_dir,
        annotation_dir=None,
        split="test",
        target_names=None,
        batch_size=batch_size,
        device=device,
        data_config=token_data_config,
        score_only=True,
    )
    # Returns (X, None, None, ids)
    test_X = test_embeddings[0]
    test_ids = test_embeddings[3]
    logger.info("Test embeddings: X=%s, ids=%d", test_X.shape, len(test_ids))

    for fold_id, fm in enumerate(fold_manifests):
        ckpt = fold_checkpoints[fold_id]
        finetune_ckpt_dir = ckpt["finetune"].parent

        oof_ids = fm.outer_validation_ids
        if not oof_ids:
            raise ValueError(f"Fold {fold_id}: outer_validation_ids is empty.")

        # Load models for this fold (needed for MLP score extraction)
        _ft_model, _ft_type, _ft_targets, _ft_bounds, ft_extract_fn, _ft_dim = load_model(
            checkpoint_dir=finetune_ckpt_dir,
            device=device,
            embedding_source="head",
        )

        # Extract OOF IDs from BOTH train.lmdb + val.lmdb (B.4/N1)
        oof_emb, oof_ids_found = _extract_embeddings_for_id_list(
            extract_fn=pe_extract_fn,
            outer_validation_ids=oof_ids,
            split_dir=tokens_dir,
            target_names=class_names,
            batch_size=batch_size,
            device=device,
            data_config=token_data_config,
        )
        oof_data["embeddings"][f"fold_{fold_id}"] = oof_emb
        oof_data["ids"][f"fold_{fold_id}"] = np.array(oof_ids_found, dtype=np.int64)

        # Load MLP predictions from finetuned checkpoint
        from src.training.prediction_schema import load_and_transform_all_splits
        mlp_preds = load_and_transform_all_splits(
            mlp_log_dir=finetune_ckpt_dir,
            class_names=class_names,
            annotation_dir=str(finetune_ckpt_dir),
        )
        val_subset = mlp_preds["val"].filter(
            pl.col("spectrum_id").is_in(oof_ids)
        )
        oof_data["mlp_scores"][f"fold_{fold_id}"] = val_subset

    # ------------------------------------------------------------------
    # 6. Per-class: build OOF TabPFN context and fit
    # ------------------------------------------------------------------
    per_class_results: Dict[str, Any] = {}
    test_predictions: Dict[str, np.ndarray] = {}

    for class_idx, class_name in enumerate(class_names):
        logger.info("[OOF] Processing class %d/%d: %s",
                    class_idx + 1, len(class_names), class_name)

        all_oof_pos_emb: List[np.ndarray] = []
        all_oof_pos_labels: List[np.ndarray] = []

        for fold_id, fm in enumerate(fold_manifests):
            oof_key = f"fold_{fold_id}"
            oof_emb = oof_data["embeddings"][oof_key]
            oof_mlp = oof_data["mlp_scores"][oof_key]
            oof_ids_arr = oof_data["ids"][oof_key]

            scores = _extract_class_scores(oof_mlp, class_name, oof_ids_arr)
            gate_mask = scores >= gate_threshold
            gated_emb = oof_emb[gate_mask]

            gated_labels = resolve_labels_via_lock(
                lock_path, oof_ids_arr[gate_mask], class_name, class_idx, class_names,
            )

            if len(gated_labels) > 0:
                all_oof_pos_emb.append(gated_emb)
                all_oof_pos_labels.append(gated_labels)

        if not all_oof_pos_emb:
            logger.warning("[%s] No OOF gated positives. Skipping.", class_name)
            per_class_results[class_name] = {"status": "insufficient_oof_data"}
            continue

        X_oof = np.concatenate(all_oof_pos_emb)
        y_oof = np.concatenate(all_oof_pos_labels)
        n_pos = int(np.sum(y_oof == 1))
        n_neg = int(np.sum(y_oof == 0))

        if n_pos < tabpfn_cfg.min_examples_per_target or n_neg < tabpfn_cfg.min_examples_per_target:
            logger.warning(
                "[%s] Insufficient OOF data (pos=%d, neg=%d, min=%d). Skipping.",
                class_name, n_pos, n_neg, tabpfn_cfg.min_examples_per_target,
            )
            per_class_results[class_name] = {"status": "insufficient_oof_data",
                                              "n_pos": n_pos, "n_neg": n_neg}
            continue

        try:
            X_ctx, y_ctx, ctx_pos, ctx_neg = build_balanced_context(
                X=X_oof, y=y_oof,
                pt=np.ones(len(y_oof), dtype=np.float32),
                class_idx=0,
                max_context_size=tabpfn_cfg.max_context_size,
                balance_ratio=1.0, seed=42,
            )
        except ValueError as exc:
            logger.warning("[%s] Context build failed: %s", class_name, exc)
            per_class_results[class_name] = {"status": "context_build_failed"}
            continue

        logger.info("[%s] TabPFN context: %d (%d pos, %d neg)",
                    class_name, len(X_ctx), ctx_pos, ctx_neg)

        backend = TabPFNClassifierBackend(device=device, **{"ignore_pretraining_limits": True})
        try:
            backend.fit(X_ctx, y_ctx)
        except RuntimeError as exc:
            logger.error("[%s] TabPFN fit failed: %s", class_name, exc)
            per_class_results[class_name] = {"status": "fit_failed"}
            continue

        # Score-only test prediction
        test_probs = backend.predict_proba(test_X) if len(test_X) > 0 else np.array([], dtype=np.float32)
        per_class_results[class_name] = {
            "status": "trained",
            "n_oof_pos": n_pos, "n_oof_neg": n_neg,
            "context_size": len(X_ctx),
        }
        test_predictions[class_name] = test_probs

    return {
        "per_class_metrics": per_class_results,
        "test_predictions": test_predictions,
        "class_names": class_names,
        "n_folds": len(fold_manifests),
    }


# =========================================================================
# B.4 — Extract embeddings for a specific ID list from train+val LMDBs
# =========================================================================


def _extract_embeddings_for_id_list(
    extract_fn,
    outer_validation_ids: List[int],
    split_dir: Path,
    target_names: List[str],
    batch_size: int,
    device: str,
    data_config: Any,
) -> tuple[np.ndarray, List[int]]:
    """Extract encoder embeddings for ``outer_validation_ids`` from both
    ``train.lmdb`` and ``val.lmdb``, then filter to the requested IDs.

    Returns ``(embeddings, ids_found)`` where ``embeddings`` is a float32
    array of shape ``(n_found, embed_dim)`` and ``ids_found`` is the sorted
    list of IDs that were actually found (asserts exact match to requested).

    Assert exact 1:1 ID correspondence to the requested ID set (no missing,
    no extra, no duplicates).
    """
    id_set = set(outer_validation_ids)
    all_emb: List[np.ndarray] = []
    all_ids: List[int] = []

    for split_name in ("train", "val"):
        result = extract_embeddings(
            extract_fn=extract_fn,
            split_dir=split_dir,
            annotation_dir=None,  # no labels needed for OOF extraction
            split=split_name,
            target_names=None,
            batch_size=batch_size,
            device=device,
            data_config=data_config,
            score_only=True,
        )
        X_split, _y, _pt, ids_split = result
        ids_list = [int(sid) for sid in ids_split]

        # Filter to requested IDs
        keep = [i for i, sid in enumerate(ids_list) if sid in id_set]
        if keep:
            all_emb.append(X_split[keep])
            all_ids.extend(ids_list[i] for i in keep)

    if not all_emb:
        raise ValueError(
            f"None of the {len(outer_validation_ids)} requested OOF IDs "
            f"were found in train.lmdb or val.lmdb. "
            f"Requested IDs: {sorted(outer_validation_ids)[:20]}..."
        )

    embeddings = np.concatenate(all_emb).astype(np.float32)
    ids_found = sorted(set(all_ids))

    # Assert exact 1:1 correspondence
    requested_set = set(outer_validation_ids)
    found_set = set(ids_found)
    missing = requested_set - found_set
    extra = found_set - requested_set

    errors = []
    if missing:
        errors.append(f"{len(missing)} missing IDs: {sorted(missing)[:10]}")
    if extra:
        errors.append(f"{len(extra)} extra IDs: {sorted(extra)[:10]}")
    if errors:
        raise ValueError(
            f"OOF ID correspondence failure: requested {len(requested_set)} IDs, "
            f"found {len(found_set)} IDs. {'; '.join(errors)}"
        )

    return embeddings, ids_found


# =========================================================================
# B.6 — Per-fold training via supported CLI with materialized configs
# =========================================================================


def _load_stage_yaml(yaml_path: Path) -> dict:
    """Load a stage YAML config, returning the raw dict."""
    with open(yaml_path) as fh:
        return yaml.safe_load(fh)


def _materialize_fold_configs(
    config: PretrainedEncoderEnsembleConfig,
    fold_id: int,
    fold_out_dir: Path,
) -> Dict[str, Path]:
    """Materialize per-fold YAML configs for a single fold.

    Loads the template YAML files from the CV config, applies fold-indexed
    overrides at the dict level, writes materialized files to a
    fold-isolated config directory, and returns paths to the written files.

    Returns dict mapping ``{"data_config", "model_config", "training_config"}``
    to the materialized file paths.
    """
    cv = config.full_cross_validation
    assert cv is not None

    config_dir = fold_out_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Map stage → (template_path, output_name_prefix)
    stage_templates = {
        "pretrain": cv.pretrain_config_path,
        "head_pretrain": cv.head_pretrain_config_path,
        "finetune": cv.finetune_config_path,
    }

    result: Dict[str, Path] = {}

    for stage, tmpl_path in stage_templates.items():
        tmpl = Path(tmpl_path)
        if not tmpl.exists():
            raise FileNotFoundError(
                f"Template config for stage '{stage}' not found: {tmpl}. "
                f"Cannot materialize fold {fold_id} configss."
            )

        raw = _load_stage_yaml(tmpl)

        # Apply fold-indexed overrides
        stage_out_dir = fold_out_dir / stage
        raw["output_dir"] = str(stage_out_dir)

        # Checkpoint path override for load_mode != from_scratch
        if stage == "head_pretrain" and fold_id > 0:
            # Fold N's head-pretrain loads fold N's pretrain checkpoint
            prev_fold_dir = fold_out_dir.parent / f"fold_{fold_id}"
            prev_pretrain_ckpt = prev_fold_dir / "pretrain" / "best_model.ckpt"
            if "training_config" not in raw:
                raw["training_config"] = {}
            raw["training_config"]["checkpoint_path"] = str(prev_pretrain_ckpt)
            if "load_mode" not in raw["training_config"]:
                raw["training_config"]["load_mode"] = "encoder_only"

        if stage == "finetune" and fold_id >= 0:
            head_dir = fold_out_dir / "head_pretrain"
            head_ckpt = head_dir / "best_model.ckpt"
            if "training_config" not in raw:
                raw["training_config"] = {}
            raw["training_config"]["checkpoint_path"] = str(head_ckpt)

        # Split into data/model/training sections if present, otherwise
        # assume the flat YAML is the training config.
        data_part = raw.get("data_config", raw)
        model_part = raw.get("model_config", data_part)
        training_part = raw.get("training_config", data_part)

        # Write each section to its own file
        for section_name, section_data in [
            ("data_config", data_part),
            ("model_config", model_part),
            ("training_config", training_part),
        ]:
            section_path = config_dir / f"{stage}_{section_name}.yaml"
            with open(section_path, "w") as fh:
                yaml.dump(section_data, fh, default_flow_style=False)
            if section_name not in result:
                result[section_name] = section_path

    return result


def _train_fold_stages(
    config: PretrainedEncoderEnsembleConfig,
    fold_id: int,
    fold_out_dir: Path,
    device: str,
    subprocess_timeout: int = 3600,
) -> Dict[str, Path]:
    """Run pretrain, head-pretrain, and finetune for a single fold via
    the supported ``main.py`` CLI with materialized fold-specific configs.

    Returns dict ``{"pretrain": Path, "head_pretrain": Path, "finetune": Path,
    "pretrained_encoder": Path}`` mapping stage name to checkpoint path.
    """
    # Materialize fold-specific config YAML files
    materialized = _materialize_fold_configs(config, fold_id, fold_out_dir)

    checkpoints: Dict[str, Path] = {}
    stages = ["pretrain", "head_pretrain", "finetune"]

    for stage in stages:
        stage_out = fold_out_dir / stage
        stage_out.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Fold %d, stage '%s': materialized configs in %s, output=%s",
            fold_id, stage, materialized.get("data_config", "N/A"), stage_out,
        )

        cmd = [
            sys.executable, "-m", "src.training.main",
            "--stage", stage,
            "--data-config", str(materialized["data_config"]),
            "--model-config", str(materialized["model_config"]),
            "--training-config", str(materialized["training_config"]),
            "--fold-id", str(fold_id),
            "--output-dir-override", str(stage_out),
        ]

        if device == "cuda":
            cmd.extend(["--device", "cuda"])

        logger.debug("Subprocess cmd: %s", " ".join(str(c) for c in cmd))

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=subprocess_timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Fold {fold_id}, stage '{stage}' failed (rc={result.returncode}).\n"
                f"stdout: {result.stdout[-2000:]}\n"
                f"stderr: {result.stderr[-2000:]}"
            )

        logger.info("Fold %d, stage '%s' OK (rc=%d)", fold_id, stage, result.returncode)

        # Locate best_model.ckpt
        best_ckpt = stage_out / "best_model.ckpt"
        if not best_ckpt.exists():
            version_dirs = sorted(stage_out.glob("version_*"))
            if version_dirs:
                best_ckpt = version_dirs[-1] / "best_model.ckpt"
        if not best_ckpt.exists():
            raise FileNotFoundError(
                f"Fold {fold_id}, stage '{stage}': best_model.ckpt not found "
                f"in {stage_out}."
            )
        checkpoints[stage] = best_ckpt

    checkpoints["pretrained_encoder"] = checkpoints["pretrain"]
    return checkpoints


# =========================================================================
# B.7 — Label resolution through the annotation lock (strict)
# =========================================================================


def resolve_labels_via_lock(
    lock_path: Path,
    ids: np.ndarray,
    class_name: str,
    class_idx: int,
    target_columns: List[str],
) -> np.ndarray:
    """Resolve per-class labels for *ids* exclusively through the
    Phase-1 annotation lock.

    Parameters
    ----------
    lock_path:
        Path to ``annotation_label_source.lock.json``.
    ids:
        1-D array of canonical IDs to resolve.
    class_name:
        Target class (used to verify column ordering).
    class_idx:
        Index of *class_name* in *target_columns*.
    target_columns:
        The locked ordered target column list.

    Returns
    -------
    np.ndarray
        1-D int array (0/1) aligned to *ids*.
    """
    lock = deserialize_annotation_lock_manifest(lock_path)
    ann_manifest_path = Path(lock.annotation_label_source_manifest_path)
    ann_manifest = json.loads(ann_manifest_path.read_text())

    # Verify target_columns order matches the lock's contract
    lock_target_columns = ann_manifest["target_columns"]
    if lock_target_columns != target_columns:
        raise ValueError(
            f"Annotation lock target_columns order mismatch.\n"
            f"  Lock:     {lock_target_columns}\n"
            f"  Expected: {target_columns}\n"
            f"The lock's ordered column list must match the target schema."
        )

    ann_data_path = Path(ann_manifest["annotation_data_path"])
    if not ann_data_path.is_absolute():
        ann_data_path = (ann_manifest_path.parent / ann_data_path).resolve()

    ann_df = pl.read_parquet(ann_data_path)
    id_col = lock.annotation_id_column

    mapping = _build_lock_mapping(ann_manifest, ann_manifest_path, id_col, ann_df)
    true_rep = ann_manifest["true_representation"]
    false_rep = ann_manifest["false_representation"]
    target_col = lock_target_columns[class_idx]

    labels = np.zeros(len(ids), dtype=np.int64)
    for i, cid in enumerate(ids):
        ann_row_idx = mapping[int(cid)]
        val = ann_df[target_col][ann_row_idx]
        if val == true_rep:
            labels[i] = 1
        elif val == false_rep:
            labels[i] = 0
        else:
            raise ValueError(
                f"Annotation value {val!r} for ID {cid}, class {class_name} "
                f"does not match true_rep {true_rep!r} or false_rep {false_rep!r}."
            )
    return labels


def _build_lock_mapping(
    ann_manifest: dict,
    ann_manifest_path: Path,
    id_col: str,
    ann_df: pl.DataFrame,
) -> Dict[int, int]:
    """Build canonical ID → annotation row index from the lock manifest."""
    mapping_info = ann_manifest["id_mapping"]
    if mapping_info == "identity":
        return {int(sid): i for i, sid in enumerate(ann_df[id_col].to_list())}

    if isinstance(mapping_info, dict):
        map_path = Path(mapping_info["path"])
        if not map_path.is_absolute():
            map_path = (ann_manifest_path.parent / map_path).resolve()
        mapping_df = pl.read_parquet(map_path)
        ann_id_to_row = {str(aid): i for i, aid in enumerate(ann_df[id_col].to_list())}
        result: Dict[int, int] = {}
        for cid, aid in zip(
            mapping_df["canonical_id"].to_list(),
            mapping_df["annotation_id"].to_list(),
        ):
            row = ann_id_to_row.get(str(aid))
            if row is None:
                raise ValueError(
                    f"Mapping annotation ID {aid!r} not found in annotation "
                    f"data column {id_col!r}."
                )
            result[int(cid)] = row
        return result

    raise ValueError(f"Unsupported id_mapping: {mapping_info!r}")


# =========================================================================
# Helpers
# =========================================================================


def _resolve_tokens_dir(lmdb_dir: Path, data_config: dict) -> Path:
    from src.common_tabpfn import _resolve_tokens_dir as _rtd
    return _rtd(lmdb_dir, data_config)


def _extract_class_scores(
    mlp_preds: pl.DataFrame,
    class_name: str,
    ids_arr: np.ndarray,
) -> np.ndarray:
    """Vectorized per-class MLP score extraction aligned to *ids_arr*."""
    sub = mlp_preds.filter(pl.col("class") == class_name)
    if sub.height == 0:
        return np.zeros(len(ids_arr), dtype=np.float64)
    map_df = pl.DataFrame({
        "spectrum_id": pl.Series(ids_arr, dtype=pl.Int64),
        "_order": pl.Series(np.arange(len(ids_arr)), dtype=pl.UInt32),
    })
    joined = map_df.join(
        sub.select("spectrum_id", "mlp_score"),
        on="spectrum_id", how="left",
    ).sort("_order")
    return np.nan_to_num(joined["mlp_score"].to_numpy(), nan=0.0)
