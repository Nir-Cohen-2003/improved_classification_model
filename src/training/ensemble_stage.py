"""
Stage C ensemble orchestrator: gated precision-refinement ensemble
with tabular foundation models.

This module implements the core MVP (Phase 1.3) of the ensemble pipeline::

    1. Loads the MLP checkpoint to get the encoder model and config
    2. Creates a datamodule and extracts frozen encoder embeddings
    3. Loads Stage B MLP predictions (wide format) and transforms to long format
    4. Builds the tabular feature matrix (encoder embeddings + raw metadata)
    5. Computes per-class MLP precision on val to determine which classes can skip
    6. For each non-skipped class: filters training data to MLP-positives,
       fits a tabular backend, gates inference, combines scores, and optimises
       thresholds on val
    7. Aggregates results across classes and saves to disk

The single public entry point is :func:`run_ensemble_stage`, which is what
``train_from_configs()`` in ``trainer.py`` calls when ``stage == "ensemble"``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from src.common_tabpfn import load_configs_from_checkpoint, load_model
from src.configs.definitions import (
    EnsembleCombinationConfig,
    EnsembleFeatureConfig,
    EnsembleFilterConfig,
    EnsembleStageConfig,
    EnsembleThresholdConfig,
    FinetuneDataConfig,
)
from src.configs.validation import validate_ensemble_config
from src.data.lightning_spectral_datamodule import SpectralLightningDataModule
from src.model.classifier_backends import create_classifier_backend
from src.training.feature_extraction import (
    build_tabular_feature_matrix,
    load_mlp_predictions_long,
)
from src.training.threshold_optimization import (
    compute_precision_recall,
    optimize_per_class_thresholds,
    tune_filter_threshold,
)

logger = logging.getLogger(__name__)


# =========================================================================
# 0.  Checkpoint compatibility and helper functions
# =========================================================================


def _is_pretrain_checkpoint(model_config: dict) -> bool:
    """Detect whether *model_config* came from a pretrain (Stage 1) checkpoint.

    A pretrain checkpoint has ``"architecture"`` + ``"fingerprint_dim"`` keys;
    a finetuned checkpoint has ``"encoder_architecture"``.
    """
    return "architecture" in model_config and "fingerprint_dim" in model_config


def _is_single_target_fingerprint_pretrain(
    model_config: dict,
    training_config: dict,
) -> bool:
    """Detect whether a pretrain checkpoint is a single-target fingerprint model.

    Single-target fingerprint pretrain has ``train_annotation == "fingerprint"``
    in its training config and ``fingerprint_head`` in its model config.
    Multi-target or embedding-target pretrain checkpoints return ``False``.
    """
    if not _is_pretrain_checkpoint(model_config):
        return False
    train_ann = training_config.get("train_annotation")
    if train_ann != "fingerprint":
        return False
    # Must have a fingerprint_head with last_hidden_layer_dim
    fp_head = model_config.get("fingerprint_head")
    if fp_head is None:
        return False
    return True


def _resolve_embedding_source(
    effective_source: str,
    is_pretrain: bool,
    is_single_target_fingerprint: bool = False,
    fallback_source_description: Optional[str] = None,
) -> None:
    """Validate *effective_source* against the encoder checkpoint type.

    For a **pretrain** encoder checkpoint:
    - ``"encoder"`` — universally valid.
    - ``"head"`` — raises ``ValueError`` (semantic mismatch: on a pretrain
      SpectralTokenRegressor, ``head`` yields fingerprint predictions, not
      class logits).  The user must explicitly set ``embedding_source="encoder"``
      (or ``"last_hidden_layer"`` where valid).
    - ``"last_hidden_layer"`` — valid only for single-target fingerprint
      pretrain checkpoints (requires ``fingerprint_head``).  Raises
      ``ValueError`` otherwise.

    For a **finetuned** encoder checkpoint, all three settings retain their
    current semantics (no guard applies).

    Parameters
    ----------
    effective_source:
        The resolved embedding source (after MLP-fallback resolution).
    is_pretrain:
        Whether the encoder checkpoint is a pretrain (Stage 1) type.
    is_single_target_fingerprint:
        Whether the pretrain checkpoint is single-target fingerprint.
    fallback_source_description:
        If the effective source was resolved via MLP fallback, a short
        description of the fallback source (e.g. ``"MLP classifier.embedding_source"``).

    Raises
    ------
    ValueError
        If the combination is invalid, with a detailed message naming values,
        paths, and the recommended fix.
    """
    if not is_pretrain:
        # Finetuned encoder: all sources valid per current semantics
        return

    if effective_source == "encoder":
        return  # universally valid for pretrain

    if effective_source == "head":
        detail = (
            f"Cannot use embedding_source='head' with a pretrain encoder checkpoint. "
            f"On a SpectralTokenRegressor, 'head' yields fingerprint/embedding "
            f"predictions, not class logits (semantic mismatch). "
        )
        if fallback_source_description:
            detail += (
                f"The value 'head' was resolved via fallback from "
                f"{fallback_source_description}. "
            )
        detail += (
            f"To fix: explicitly set embedding_source='encoder' "
            f"(or 'last_hidden_layer' for single-target fingerprint pretrain) "
            f"in the ensemble feature config."
        )
        raise ValueError(detail)

    if effective_source == "last_hidden_layer":
        if not is_single_target_fingerprint:
            raise ValueError(
                f"Cannot use embedding_source='last_hidden_layer' with a "
                f"non-single-target-fingerprint pretrain checkpoint. "
                f"'last_hidden_layer' requires a single-target fingerprint "
                f"pretrain model with a fingerprint_head. "
                f"Use embedding_source='encoder' instead."
            )
        return  # valid for single-target fingerprint pretrain

    raise ValueError(f"Unknown embedding_source: {effective_source!r}")


def validate_checkpoint_pair(
    mlp_ckpt_dir: Path,
    encoder_ckpt_dir: Path,
) -> None:
    """Validate that the MLP and encoder checkpoints originate from the same
    training hierarchy.

    Loads ``configs_used.json`` from both checkpoint directories and asserts
    equality of the §B.4 critical fields that must match for safe two-checkpoint
    operation:

    - ``splitting_seed`` (data split reproducibility)
    - ``spectral_library_path`` (same spectral library)
    - ``mask_logic`` (token masking strategy)
    - ``formula_length`` (token feature layout)
    - ``target_classes`` order and membership (classification target alignment)
    - ``filter_collision_energy`` / ``use_collision_energy`` (energy handling)
    - ``lmdb_dir`` (dataset location)

    **Encoder output dimensions are intentionally NOT checked** — embeddings
    feed a dimension-agnostic tabular backend that is re-fitted per run.

    When ``mlp_ckpt_dir == encoder_ckpt_dir`` (single-checkpoint mode), the
    check is skipped entirely.

    Raises
    ------
    ValueError
        If any critical field differs, with the field name, both values, and
        both paths (see AGENTS.md §III — verbose assertions).
    """
    # Single-checkpoint mode: nothing to compare
    if mlp_ckpt_dir == encoder_ckpt_dir:
        logger.debug(
            "[validate_checkpoint_pair] Same dir for MLP and encoder — skipping pair check."
        )
        return

    logger.info(
        "[validate_checkpoint_pair] Comparing checkpoints: MLP=%s, encoder=%s",
        mlp_ckpt_dir, encoder_ckpt_dir,
    )

    def _load_json(path: Path) -> dict:
        with open(path, "r") as f:
            return json.load(f)

    def _raise_mismatch(
        field: str,
        val_a: Any,
        val_b: Any,
        path_a: Path,
        path_b: Path,
    ) -> None:
        raise ValueError(
            f"Checkpoint pair mismatch for field '{field}':\n"
            f"  MLP checkpoint ({path_a}):      {val_a!r}\n"
            f"  Encoder checkpoint ({path_b}):  {val_b!r}\n"
            f"The two checkpoints must share the same {field} to ensure "
            f"compatible tokenisation and data splits."
        )

    mlp_configs = _load_json(mlp_ckpt_dir / "configs_used.json")
    enc_configs = _load_json(encoder_ckpt_dir / "configs_used.json")

    mlp_data = mlp_configs.get("data_config", {})
    enc_data = enc_configs.get("data_config", {})

    mlp_model = mlp_configs.get("model_config", {})
    enc_model = enc_configs.get("model_config", {})

    mlp_training = mlp_configs.get("training_config", {})
    enc_training = enc_configs.get("training_config", {})

    # ------------------------------------------------------------------
    # Compare each critical field
    # ------------------------------------------------------------------

    # 1. splitting_seed
    seed_a = mlp_data.get("splitting_seed")
    seed_b = enc_data.get("splitting_seed")
    if seed_a != seed_b:
        _raise_mismatch("data_config.splitting_seed", seed_a, seed_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 2. spectral_library_path
    lib_a = mlp_data.get("spectral_library_path")
    lib_b = enc_data.get("spectral_library_path")
    if lib_a != lib_b:
        _raise_mismatch("data_config.spectral_library_path", lib_a, lib_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 3. mask_logic (from model_config)
    mask_a = mlp_model.get("mask_logic")
    mask_b = enc_model.get("mask_logic")
    if mask_a != mask_b:
        _raise_mismatch("model_config.mask_logic", mask_a, mask_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 4. formula_length
    fl_a = mlp_data.get("formula_length")
    fl_b = enc_data.get("formula_length")
    if fl_a != fl_b:
        _raise_mismatch("data_config.formula_length", fl_a, fl_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 5. target_classes (order and membership)
    # Pretrain checkpoints typically have target_classes=None while finetune
    # checkpoints have a concrete list.  This is expected and compatible as long
    # as one is None (only the MLP checkpoint's target_classes are used for
    # downstream training).  Flag only when BOTH are non-None AND differ.
    tc_a = mlp_training.get("target_classes")
    tc_b = enc_training.get("target_classes")
    if tc_a is not None and tc_b is not None and tc_a != tc_b:
        _raise_mismatch("training_config.target_classes", tc_a, tc_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 6. filter_collision_energy
    fce_a = mlp_data.get("filter_collision_energy")
    fce_b = enc_data.get("filter_collision_energy")
    if fce_a != fce_b:
        _raise_mismatch("data_config.filter_collision_energy", fce_a, fce_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 7. use_collision_energy (from model_config)
    uce_a = mlp_model.get("use_collision_energy")
    uce_b = enc_model.get("use_collision_energy")
    if uce_a != uce_b:
        _raise_mismatch("model_config.use_collision_energy", uce_a, uce_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    # 8. lmdb_dir
    lmdb_a = mlp_data.get("lmdb_dir")
    lmdb_b = enc_data.get("lmdb_dir")
    if lmdb_a != lmdb_b:
        _raise_mismatch("data_config.lmdb_dir", lmdb_a, lmdb_b,
                        mlp_ckpt_dir, encoder_ckpt_dir)

    logger.info(
        "[validate_checkpoint_pair] All critical fields match — checkpoints are compatible."
    )


def _check_id_alignment(
    split_name: str,
    extracted_ids: np.ndarray,
    predicted_ids: np.ndarray,
) -> None:
    """Assert that the set of spectrum IDs from embedding extraction exactly
    matches the set from the MLP predictions parquet.

    On mismatch, raises ``ValueError`` with the split name, expected/observed
    counts, and a sample of offending IDs (first ≤10 missing and ≤10 extra).
    """
    extracted_set = set(int(x) for x in extracted_ids)
    predicted_set = set(int(x) for x in predicted_ids)

    if extracted_set == predicted_set:
        return

    missing = extracted_set - predicted_set
    extra = predicted_set - extracted_set

    parts = [
        f"Split '{split_name}': spectrum-ID set mismatch between extracted embeddings "
        f"and MLP predictions parquet.",
        f"  Extracted embeddings: {len(extracted_ids)} IDs",
        f"  MLP predictions:     {len(predicted_ids)} IDs",
    ]
    if missing:
        sample = sorted(missing)[:10]
        parts.append(
            f"  IDs in embeddings but missing from predictions ({len(missing)} total): "
            f"{sample}{'...' if len(missing) > 10 else ''}"
        )
    if extra:
        sample = sorted(extra)[:10]
        parts.append(
            f"  IDs in predictions but missing from embeddings ({len(extra)} total): "
            f"{sample}{'...' if len(extra) > 10 else ''}"
        )
    raise ValueError("\n".join(parts))


# =========================================================================
# 1.  Main entry point
# =========================================================================


def run_ensemble_stage(config: EnsembleStageConfig) -> dict:
    """Stage C: Gated precision-refinement ensemble with tabular foundation models.

    This is the only public API — called from ``train_from_configs()`` when
    ``stage == "ensemble"``.

    Returns
    -------
    dict
        Keys: ``per_class_metrics``, ``aggregate_metrics``, ``skip_report``.
    """
    t_start = perf_counter()
    logger.info("=" * 60)
    logger.info("Stage C: Ensemble stage — starting")
    logger.info("=" * 60)

    # 1. Validate config
    logger.info("[run_ensemble_stage] Validating ensemble config ...")
    validate_ensemble_config(config)

    # ---------------------------------------------------------------
    # B.1 — Two-checkpoint path derivation
    # ---------------------------------------------------------------
    # ``mlp_checkpoint_dir`` is REQUIRED; fail fast with explicit ValueError
    # (not ``assert``, which disappears under ``python -O``).
    if config.mlp_checkpoint_dir is None:
        raise ValueError(
            "EnsembleStageConfig.mlp_checkpoint_dir is required but was not set. "
            "This field must point to the Stage B MLP output directory."
        )
    mlp_ckpt_dir = Path(config.mlp_checkpoint_dir)
    encoder_ckpt_dir = (
        Path(config.encoder_checkpoint_dir)
        if config.encoder_checkpoint_dir
        else mlp_ckpt_dir
    )
    logger.info("[run_ensemble_stage] MLP checkpoint dir: %s", mlp_ckpt_dir)
    if encoder_ckpt_dir != mlp_ckpt_dir:
        logger.info(
            "[run_ensemble_stage] Encoder checkpoint dir: %s (two-checkpoint mode)",
            encoder_ckpt_dir,
        )
    else:
        logger.info(
            "[run_ensemble_stage] Encoder checkpoint dir: same as MLP (single-checkpoint mode)"
        )

    # ---------------------------------------------------------------
    # B.2 — Validate checkpoint pair compatibility
    # ---------------------------------------------------------------
    validate_checkpoint_pair(mlp_ckpt_dir, encoder_ckpt_dir)

    # 2. Load MLP checkpoint info (always from MLP checkpoint dir)
    logger.info("[run_ensemble_stage] Loading MLP checkpoint ...")
    configs_dict = load_configs_from_checkpoint(mlp_ckpt_dir)
    data_cfg_dict = configs_dict.get("data_config", {})
    model_cfg_dict = configs_dict.get("model_config", {})
    training_cfg_dict = configs_dict.get("training_config", {})

    class_names: List[str] = training_cfg_dict.get("target_classes")
    if not class_names:
        raise ValueError(
            f"No target_classes found in MLP checkpoint's training_config. "
            f"training_config keys: {list(training_cfg_dict.keys())}. "
            f"configs_used.json: {mlp_ckpt_dir / 'configs_used.json'}"
        )
    logger.info(
        "[run_ensemble_stage] Loaded %d target classes from checkpoint.",
        len(class_names),
    )

    # 3. Create datamodule + extract frozen encoder embeddings
    #    Datamodule config sourced from MLP checkpoint (keeps spectrum-ID /
    #    split alignment with MLP predictions).  Model loaded from encoder
    #    checkpoint for live embedding extraction.
    logger.info("[run_ensemble_stage] Creating datamodule and extracting embeddings ...")
    embeddings = _create_datamodule_and_extract_embeddings(
        mlp_checkpoint_dir=mlp_ckpt_dir,
        encoder_checkpoint_dir=encoder_ckpt_dir,
        config=config,
    )

    # Validate all required splits exist
    for required_split in ("train", "val", "test"):
        if required_split not in embeddings:
            raise ValueError(
                f"Missing required split '{required_split}' in extracted embeddings. "
                f"Available splits: {list(embeddings.keys())}. "
                f"Check that the MLP checkpoint has all three splits."
            )

    ids_train = embeddings["train"][3]
    ids_val = embeddings["val"][3]
    ids_test = embeddings["test"][3]
    n_train, n_val, n_test = len(ids_train), len(ids_val), len(ids_test)
    logger.info(
        "[run_ensemble_stage] Embeddings extracted: train=%d, val=%d, test=%d",
        n_train, n_val, n_test,
    )

    # 4. Load MLP predictions and transform to long format
    logger.info(
        "[run_ensemble_stage] Loading MLP predictions from %s ...",
        mlp_ckpt_dir,
    )
    mlp_preds = load_mlp_predictions_long(
        predictions_dir=mlp_ckpt_dir,
        class_names=class_names,
        annotation_dir=str(mlp_ckpt_dir),  # predictions live inside MLP checkpoint dir
    )
    for split_name in ("train", "val", "test"):
        if split_name not in mlp_preds:
            raise ValueError(
                f"MLP predictions missing for split '{split_name}'. "
                f"Expected {split_name}_predictions.parquet in {mlp_ckpt_dir}. "
                f"Available splits in predictions: {list(mlp_preds.keys())}"
            )
        n_pred = mlp_preds[split_name].height
        expected = n_train if split_name == "train" else (n_val if split_name == "val" else n_test)
        n_samples_emb = len(embeddings[split_name][3])
        logger.info(
            "[run_ensemble_stage] MLP predictions '%s': %d rows (long format); "
            "embeddings: %d samples",
            split_name, n_pred, n_samples_emb,
        )

    # 5. Build tabular feature matrix X per split
    logger.info("[run_ensemble_stage] Building tabular feature matrix ...")
    lmdb_dir_str: str = data_cfg_dict.get("lmdb_dir", "data/lmdb_splits")
    annotation_paths = _resolve_annotation_paths(mlp_ckpt_dir, lmdb_dir_str)
    X_features = build_tabular_feature_matrix(
        embedding_dict=embeddings,
        annotation_paths=annotation_paths,
        feature_config=config.feature_config,
    )
    for split_name in ("train", "val", "test"):
        if split_name not in X_features:
            raise ValueError(
                f"Feature matrix missing for split '{split_name}'. "
                f"Available: {list(X_features.keys())}"
            )
        logger.info(
            "[run_ensemble_stage] Feature matrix '%s': shape %s",
            split_name, X_features[split_name].shape,
        )

    # 6. Compute per-class MLP precision on val
    logger.info("[run_ensemble_stage] Computing per-class MLP val precision ...")
    mlp_val_precision = _compute_mlp_val_precision(mlp_preds["val"], class_names)
    for c, prec in mlp_val_precision.items():
        logger.debug("  MLP val precision [%s]: %.4f", c, prec)

    # 7. Determine which classes to skip
    non_skipped_classes, skipped_classes = _determine_skip_classes(
        mlp_val_precision,
        config.filter_config,
        embeddings["val"][1],  # y_val
        class_names,
    )
    logger.info(
        "[run_ensemble_stage] Classes to train: %d, to skip: %d",
        len(non_skipped_classes), len(skipped_classes),
    )
    if skipped_classes:
        logger.info("  Skipped: %s", skipped_classes)
    if not non_skipped_classes:
        logger.warning(
            "[run_ensemble_stage] ALL classes skipped — no tabular training performed. "
            "Set filter_config.min_precision_to_skip to a higher value or None to train all classes."
        )

    # 8. Per-class ensemble loop
    per_class_metrics: Dict[str, dict] = {}
    skip_report: Dict[str, dict] = {}

    # Build id → position maps for MLP prediction alignment
    id_to_pos = _build_id_maps(embeddings)

    for class_name in skipped_classes:
        prec = mlp_val_precision.get(class_name, 0.0)
        skip_report[class_name] = {
            "status": "skipped",
            "reason": f"MLP val precision {prec:.4f} >= {config.filter_config.min_precision_to_skip}",
            "mlp_val_precision": prec,
        }
        # Still compute MLP-only metrics for completeness
        class_idx = class_names.index(class_name)
        metrics = _compute_mlp_only_metrics(
            class_name, class_idx, embeddings, mlp_preds, id_to_pos,
            config.threshold_config,
        )
        per_class_metrics[class_name] = {"status": "skipped", **metrics}

    for class_idx, class_name in enumerate(class_names):
        if class_name in skipped_classes:
            continue
        logger.info(
            "[run_ensemble_stage] Processing class %d/%d: %s",
            class_idx + 1, len(class_names), class_name,
        )
        result = _run_per_class_ensemble(
            config=config,
            class_name=class_name,
            class_idx=class_idx,
            embeddings=embeddings,
            mlp_preds=mlp_preds,
            X_features=X_features,
            id_to_pos=id_to_pos,
        )
        per_class_metrics[class_name] = result

    # 9. Aggregate metrics across all classes
    logger.info("[run_ensemble_stage] Computing aggregate metrics ...")
    aggregate_metrics = _compute_aggregate_metrics(
        per_class_metrics, class_names, config.threshold_config.beta,
    )

    # 10. Save results
    _save_ensemble_results(mlp_ckpt_dir, per_class_metrics, aggregate_metrics, skip_report)

    # 11. Print report table
    report_str = _build_report(per_class_metrics, skip_report, class_names)
    logger.info("\n%s", report_str)

    elapsed = perf_counter() - t_start
    logger.info("[run_ensemble_stage] Ensemble stage complete — took %.2fs", elapsed)

    return {
        "per_class_metrics": per_class_metrics,
        "aggregate_metrics": aggregate_metrics,
        "skip_report": skip_report,
    }


# =========================================================================
# 2.  Datamodule creation + embedding extraction
# =========================================================================


def _create_datamodule_and_extract_embeddings(
    mlp_checkpoint_dir: Path,
    encoder_checkpoint_dir: Path,
    config: EnsembleStageConfig,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Create a :class:`SpectralLightningDataModule` from the MLP checkpoint's
    data config and extract frozen encoder embeddings for all splits.

    The datamodule config is always sourced from *mlp_checkpoint_dir* (Option B
    from the plan) so that tokenisation matches the MLP predictions' spectrum IDs.
    The model for live embedding extraction is loaded from *encoder_checkpoint_dir*.

    Returns
    -------
    dict
        Mapping ``{split_name: (X, y, pt, ids, mol_labels)}`` — same format
        as ``_extract_embeddings_for_classifier`` in ``trainer.py``.
    """
    # 1. Load configs from MLP checkpoint (datamodule config source)
    configs_dict = load_configs_from_checkpoint(mlp_checkpoint_dir)
    data_cfg_dict: dict = configs_dict.get("data_config", {})
    model_cfg_dict: dict = configs_dict.get("model_config", {})
    training_cfg_dict: dict = configs_dict.get("training_config", {})

    # 2. Determine spectral_library path
    spectral_library_path = data_cfg_dict.get("spectral_library_path")
    if spectral_library_path is None:
        raise ValueError(
            f"spectral_library_path not found in MLP checkpoint's data_config. "
            f"data_config keys: {list(data_cfg_dict.keys())}. "
            f"MLP checkpoint dir: {mlp_checkpoint_dir}"
        )

    # 3. Determine lmdb_dir
    lmdb_dir: str = data_cfg_dict.get("lmdb_dir", "data/lmdb_splits")

    # 4. Determine batch_size
    batch_size: int = training_cfg_dict.get("batch_size", 128)

    # 5. Get mask_logic from model_config
    mask_logic_raw = configs_dict.get("mask_logic")
    if mask_logic_raw is None:
        raise ValueError(
            f"mask_logic missing from MLP checkpoint configs_used.json at "
            f"{mlp_checkpoint_dir}. "
            f"Keys in configs_dict: {list(configs_dict.keys())}"
        )
    mask_logic: str = mask_logic_raw

    # 6. Get train_annotation
    train_annotation: str = training_cfg_dict.get("train_annotation", "all_classes")

    # 7. Get class_names
    class_names: Optional[List[str]] = training_cfg_dict.get("target_classes")

    # 8. Reconstruct FinetuneDataConfig from the dict.
    #    We filter to only valid dataclass fields to avoid passing spurious keys.
    data_config = _dict_to_finetune_data_config(data_cfg_dict)

    # 9. Create datamodule pointing to existing data.
    #    pubchem_path is not needed because we are not regenerating data.
    logger.info(
        "[_create_datamodule] spectral_library=%s, lmdb_dir=%s, batch_size=%d, "
        "train_annotation=%s, target_classes=%s",
        spectral_library_path, lmdb_dir, batch_size,
        train_annotation, class_names,
    )
    datamodule = SpectralLightningDataModule(
        spectral_library_path=Path(spectral_library_path),
        pubchem_path=None,
        data_config=data_config,
        mask_logic=mask_logic,
        batch_size=batch_size,
        lmdb_dir=lmdb_dir,
        train_annotation=train_annotation,
        target_classes=class_names,
        pooling_strategy=None,
    )

    # 10. Prepare data (will validate existing LMDBs and skip if ready)
    logger.info("[_create_datamodule] prepare_data ...")
    datamodule.prepare_data()
    logger.info("[_create_datamodule] setup ...")
    datamodule.setup()
    logger.info(
        "[_create_datamodule] Datamodule ready: train=%s, val=%s, test=%s",
        "present" if datamodule.train_dataset is not None else "NONE",
        "present" if datamodule.val_dataset is not None else "NONE",
        "present" if datamodule.test_dataset is not None else "NONE",
    )

    # 11. Determine embedding_source and load the EXTRACTOR model
    #     (from encoder_checkpoint_dir, not mlp_checkpoint_dir).
    # ---------------------------------------------------------------
    # a. Resolve effective embedding_source:
    #    config.features.embedding_source → MLP fallback → default "encoder"
    effective_embedding_source = config.feature_config.embedding_source
    fallback_source_desc: Optional[str] = None
    if effective_embedding_source is None:
        classifier_cfg = model_cfg_dict.get("classifier", {})
        effective_embedding_source = classifier_cfg.get("embedding_source", "encoder")
        fallback_source_desc = (
            f"EnsembleFeatureConfig.embedding_source=None with MLP "
            f"classifier.embedding_source={effective_embedding_source!r}"
        )

    # b. Determine encoder checkpoint type from the encoder checkpoint's own
    #    config (loaded from encoder_checkpoint_dir).
    enc_configs_dict = load_configs_from_checkpoint(encoder_checkpoint_dir)
    enc_model_cfg: dict = enc_configs_dict.get("model_config", {})
    enc_training_cfg: dict = enc_configs_dict.get("training_config", {})
    is_pretrain = _is_pretrain_checkpoint(enc_model_cfg)
    is_single_target_fp = _is_single_target_fingerprint_pretrain(
        enc_model_cfg, enc_training_cfg,
    )

    logger.info(
        "[_create_datamodule] Encoder checkpoint type: %s%s",
        "pretrain" if is_pretrain else "finetuned",
        " (single-target fingerprint)" if is_single_target_fp else "",
    )

    # c. Validate embedding_source against encoder checkpoint type.
    #    Raises ValueError for invalid combinations (B.5).
    _resolve_embedding_source(
        effective_embedding_source,
        is_pretrain=is_pretrain,
        is_single_target_fingerprint=is_single_target_fp,
        fallback_source_description=fallback_source_desc,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(
        "[_create_datamodule] Loading model (embedding_source=%s) from %s on %s ...",
        effective_embedding_source, encoder_checkpoint_dir, device,
    )
    model, model_type, target_names, bounds, extract_fn, embed_dim = load_model(
        checkpoint_dir=encoder_checkpoint_dir,
        device=device,
        embedding_source=effective_embedding_source,
    )

    # 12. Extract embeddings for train/val/test
    logger.info("[_create_datamodule] Extracting embeddings ...")
    results: Dict[
        str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]
    ] = {}

    model.eval()
    model.to(device)
    with torch.no_grad():
        for split_name in ("train", "val", "test"):
            dataset = getattr(datamodule, f"{split_name}_dataset", None)
            if dataset is None or len(dataset) == 0:
                logger.warning(
                    "[_create_datamodule] %s dataset is empty or None, skipping.",
                    split_name,
                )
                continue

            loader = DataLoader(
                dataset,
                batch_size=datamodule.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=dataset.collate,
            )

            all_X: List[np.ndarray] = []
            all_y: List[np.ndarray] = []
            all_pt: List[np.ndarray] = []
            all_ids: List[np.ndarray] = []

            for batch in loader:
                batch = batch.to(device)
                emb = model.get_embedding(batch)
                all_X.append(emb.cpu().numpy())

                y = batch.y.cpu().numpy()
                if y.ndim == 2 and y.shape[1] == 1:
                    y = y.squeeze(1)
                all_y.append(y)

                if batch.possible_targets is not None:
                    pt = batch.possible_targets.cpu().numpy()
                    if pt.ndim == 2 and pt.shape[1] == 1:
                        pt = pt.squeeze(1)
                    all_pt.append(pt)
                else:
                    # If possible_targets is None for this batch, we'll handle
                    # it after the loop.
                    all_pt.append(None)

                all_ids.append(batch.spectrum_id.cpu().numpy())

            X = np.concatenate(all_X).astype(np.float32)
            y = np.concatenate(all_y).astype(np.float32)

            # Handle possible_targets: if any batch was None, fall back to ones
            if any(pt_i is None for pt_i in all_pt):
                pt = np.ones_like(y)
                logger.debug(
                    "[_create_datamodule] %s: possible_targets absent in some batches, "
                    "defaulting to ones.", split_name,
                )
            else:
                pt = np.concatenate(all_pt).astype(np.float32)  # type: ignore[arg-type]

            ids = np.concatenate(all_ids).astype(np.int64)

            results[split_name] = (X, y, pt, ids, None)  # mol_labels = None for MVP

            logger.info(
                "[_create_datamodule] %s: X=%s, y=%s, pt=%s, ids=%s",
                split_name, X.shape, y.shape, pt.shape, ids.shape,
            )

    # 13. Per-split spectrum-ID alignment invariant (B.4)
    #     Assert extracted IDs match MLP prediction parquet IDs for each split.
    for split_name in ("train", "val", "test"):
        extracted_ids = results[split_name][3]  # ids array
        pred_path = mlp_checkpoint_dir / f"{split_name}_predictions.parquet"
        if pred_path.exists():
            pred_df = pl.read_parquet(pred_path, columns=["spectrum_id"])
            predicted_ids = pred_df["spectrum_id"].to_numpy().astype(np.int64)
            _check_id_alignment(split_name, extracted_ids, predicted_ids)
        else:
            logger.warning(
                "[_create_datamodule] %s_predictions.parquet not found at %s — "
                "skipping ID alignment check for this split.",
                split_name, pred_path,
            )

    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("[_create_datamodule] Embedding extraction complete; model moved to CPU.")

    return results


# =========================================================================
# 3.  MLP val precision and skip-class logic
# =========================================================================


def _compute_mlp_val_precision(
    mlp_preds_val: pl.DataFrame,
    class_names: List[str],
) -> Dict[str, float]:
    """Compute per-class MLP precision on the validation set.

    Parameters
    ----------
    mlp_preds_val:
        Long-format DataFrame with columns ``class``, ``mlp_pred``, ``label``.
    class_names:
        Ordered list of class names.

    Returns
    -------
    dict
        Mapping ``class_name → precision``.
    """
    precision_map: Dict[str, float] = {}
    for c in class_names:
        sub = mlp_preds_val.filter(pl.col("class") == c)
        if sub.height == 0:
            logger.warning(
                "[_compute_mlp_val_precision] No validation predictions for class '%s'. "
                "Setting precision to 0.0.", c,
            )
            precision_map[c] = 0.0
            continue

        labels = sub["label"].to_numpy()
        mlp_pred = sub["mlp_pred"].to_numpy()

        tp = float(np.sum((mlp_pred == 1) & (labels == 1)))
        fp = float(np.sum((mlp_pred == 1) & (labels == 0)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        precision_map[c] = precision

    return precision_map


def _determine_skip_classes(
    mlp_val_precision: Dict[str, float],
    filter_config: EnsembleFilterConfig,
    y_val: np.ndarray,
    class_names: List[str],
) -> Tuple[List[str], List[str]]:
    """Determine which classes to skip tabular training.

    A class is skipped when:
      - ``min_precision_to_skip`` is not None AND MLP val precision >= threshold, OR
      - The class has fewer than ``min_negatives_per_class`` positives in val.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(non_skipped_classes, skipped_classes)`` — each ordered by ``class_names``.
    """
    min_precision = filter_config.min_precision_to_skip
    min_positives = filter_config.min_negatives_per_class

    # Compute per-class positive count in validation set
    if y_val.ndim == 1:
        val_pos_counts = {c: int(np.sum(y_val == 1)) for c in class_names}
    else:
        val_pos_counts = {}
        for idx, c in enumerate(class_names):
            val_pos_counts[c] = int(np.sum(y_val[:, idx] == 1))

    non_skipped: List[str] = []
    skipped: List[str] = []

    for c in class_names:
        prec = mlp_val_precision.get(c, 0.0)
        n_pos = val_pos_counts.get(c, 0)
        # Check insufficient positives
        if n_pos < min_positives:
            logger.info(
                "[_determine_skip_classes] Skipping '%s': only %d positives in val "
                "(min_negatives_per_class=%d).", c, n_pos, min_positives,
            )
            skipped.append(c)
            continue
        # Check precision threshold
        if min_precision is not None and prec >= min_precision:
            logger.info(
                "[_determine_skip_classes] Skipping '%s': MLP val precision %.4f >= %.4f.",
                c, prec, min_precision,
            )
            skipped.append(c)
            continue
        non_skipped.append(c)

    return non_skipped, skipped


# =========================================================================
# 4.  Per-class ensemble fitting
# =========================================================================


def _build_id_maps(
    embeddings: Dict[str, Tuple[np.ndarray, ...]],
) -> Dict[str, Dict[int, int]]:
    """Build spectrum_id → position maps for each split.

    Returns
    -------
    dict
        ``{split_name: {spectrum_id: row_index}}``
    """
    id_to_pos: Dict[str, Dict[int, int]] = {}
    for split_name, (_, _, _, ids, _) in embeddings.items():
        id_to_pos[split_name] = {int(sid): i for i, sid in enumerate(ids)}
    return id_to_pos


def _run_per_class_ensemble(
    config: EnsembleStageConfig,
    class_name: str,
    class_idx: int,
    embeddings: Dict[str, Tuple[np.ndarray, ...]],
    mlp_preds: Dict[str, pl.DataFrame],
    X_features: Dict[str, np.ndarray],
    id_to_pos: Dict[str, Dict[int, int]],
) -> dict:
    """Run the gated ensemble pipeline for a single class.

    Steps
    -----
    a. Extract per-class labels and features
    b. Compute MLP scores for each split from long-format predictions
    c. Tune filter threshold tau_filter on val
    d. Filter training data to MLP-positives
    e. Fit tabular backend on filtered training data
    f. Predict on val and test with the backend
    g. Apply gate + weighted average combination on val and test
    h. Tune final threshold tau_final on combined val scores
    i. Compute per-split metrics

    Returns
    -------
    dict
        Per-class metrics and metadata.
    """
    filter_cfg: EnsembleFilterConfig = config.filter_config
    combination_cfg: EnsembleCombinationConfig = config.combination_config
    threshold_cfg: EnsembleThresholdConfig = config.threshold_config

    # ---- a. Extract per-class arrays ----
    y_train = embeddings["train"][1]
    y_val = embeddings["val"][1]
    y_test = embeddings["test"][1]

    pt_train = embeddings["train"][2]
    pt_val = embeddings["val"][2]
    pt_test = embeddings["test"][2]

    # Handle 1-D vs 2-D labels
    if y_train.ndim == 1:
        y_train_c = y_train
        y_val_c = y_val
        y_test_c = y_test
        pt_train_c = pt_train
        pt_val_c = pt_val
        pt_test_c = pt_test
    else:
        if y_train.shape[1] <= class_idx:
            raise ValueError(
                f"class_idx={class_idx} is out of bounds for y_train.shape[1]={y_train.shape[1]}. "
                f"class_name='{class_name}', num_classes={y_train.shape[1]}"
            )
        y_train_c = y_train[:, class_idx]
        y_val_c = y_val[:, class_idx]
        y_test_c = y_test[:, class_idx]
        pt_train_c = pt_train[:, class_idx] if pt_train.ndim > 1 else pt_train
        pt_val_c = pt_val[:, class_idx] if pt_val.ndim > 1 else pt_val
        pt_test_c = pt_test[:, class_idx] if pt_test.ndim > 1 else pt_test

    X_train = X_features["train"]
    X_val = X_features["val"]
    X_test = X_features["test"]

    # ---- b. Get MLP scores per split (aligned via spectrum_id) ----
    mlp_train_scores = _align_mlp_scores(mlp_preds["train"], class_name, id_to_pos["train"])
    mlp_val_scores = _align_mlp_scores(mlp_preds["val"], class_name, id_to_pos["val"])
    mlp_test_scores = _align_mlp_scores(mlp_preds["test"], class_name, id_to_pos["test"])

    # ---- c. Tune tau_filter (filter threshold) on val ----
    if filter_cfg.tau_filter is not None:
        tau_filter = filter_cfg.tau_filter
        logger.debug("[%s] Using configured tau_filter=%.4f", class_name, tau_filter)
    else:
        # tune_filter_threshold expects (n, 1) arrays for per-class
        tau_filter = tune_filter_threshold(
            mlp_val_scores.reshape(-1, 1),
            y_val_c.reshape(-1, 1),
            target_recall=filter_cfg.target_recall,
            beta=threshold_cfg.beta,
            grid_points=threshold_cfg.grid_points,
        )
        logger.info(
            "[%s] Tuned tau_filter=%.4f (target_recall=%.2f)",
            class_name, tau_filter, filter_cfg.target_recall,
        )

    # ---- d. Gate threshold at inference (tau_gate defaults to tau_filter) ----
    tau_gate = filter_cfg.tau_gate if filter_cfg.tau_gate is not None else tau_filter
    logger.debug("[%s] tau_gate=%.4f", class_name, tau_gate)

    # ---- e. Filter training set: MLP-positive AND in-bounds (pt > 0.5) ----
    # pt_mask is TRAINING-ONLY — used to filter train data but NOT for inference gating.
    pt_mask_train = pt_train_c > 0.5
    train_filter_mask = (mlp_train_scores >= tau_filter) & pt_mask_train

    n_filtered = int(train_filter_mask.sum())
    n_total = len(train_filter_mask)
    n_pos_filtered = int(np.sum(y_train_c[train_filter_mask] == 1))
    n_neg_filtered = n_filtered - n_pos_filtered

    logger.info(
        "[%s] Filtered train set: %d / %d samples (%.1f%%) — %d positives, %d negatives",
        class_name, n_filtered, n_total, 100.0 * n_filtered / max(n_total, 1),
        n_pos_filtered, n_neg_filtered,
    )

    if n_neg_filtered < filter_cfg.min_negatives_per_class:
        logger.warning(
            "[%s] Too few negatives (%d) after filtering (min_negatives_per_class=%d). "
            "Falling back to MLP-only for this class.",
            class_name, n_neg_filtered, filter_cfg.min_negatives_per_class,
        )
        return _compute_mlp_only_metrics(
            class_name, class_idx, embeddings, mlp_preds, id_to_pos,
            threshold_cfg, skip_status="insufficient_negatives",
        )

    X_train_filt = X_train[train_filter_mask]
    y_train_filt = y_train_c[train_filter_mask]

    # ---- f. Fit tabular backend ----
    ctype = config.tabular_backend
    input_dim = X_train_filt.shape[1]

    backend = create_classifier_backend(
        classifier_type=ctype,
        input_dim=input_dim,
        num_classes=2,  # binary per class
        tabpfn_params=config.tabular_backend_config,
        tabicl_params=config.tabular_backend_config,
        tabfm_params=config.tabular_backend_config,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    try:
        backend.fit(X_train_filt, y_train_filt)
    except Exception as exc:
        logger.error(
            "[%s] Tabular backend fit failed: %s. Falling back to MLP-only.",
            class_name, exc,
        )
        return _compute_mlp_only_metrics(
            class_name, class_idx, embeddings, mlp_preds, id_to_pos,
            threshold_cfg, skip_status=f"fit_failed: {exc}",
        )

    # ---- g. Predict on val and test ----
    # For inference, we predict on ALL samples (not just gated ones), then
    # apply the gate + combine step.
    tabular_val_probs = backend.predict_proba(X_val)  # shape (n_val,)
    tabular_test_probs = backend.predict_proba(X_test)

    # Also predict on filtered train for metrics
    tabular_train_probs = backend.predict_proba(X_train_filt)

    # ---- h. Apply gate + weighted average combination ----
    # Gate: only use tabular scores where mlp_score >= tau_gate
    # For gated samples: combined = w_mlp * mlp_score + w_tab * tabular_score
    # For non-gated / pt-out-of-bounds samples: combined = mlp_score
    w_mlp = combination_cfg.w_mlp
    w_tab = combination_cfg.w_tab

    def combine_scores(
        mlp_s: np.ndarray,
        tab_s: np.ndarray,
        gate_thr: float,
    ) -> np.ndarray:
        # Gate mask: MLP score >= threshold (NO pt check at inference)
        gate_mask = mlp_s >= gate_thr
        combined = mlp_s.copy()
        combined[gate_mask] = w_mlp * mlp_s[gate_mask] + w_tab * tab_s[gate_mask]
        return combined

    combined_val = combine_scores(mlp_val_scores, tabular_val_probs, tau_gate)
    combined_test = combine_scores(mlp_test_scores, tabular_test_probs, tau_gate)
    combined_train = combine_scores(
        mlp_train_scores[train_filter_mask],
        tabular_train_probs,
        tau_gate,
    )

    # ---- i. Tune final threshold tau_final on val ----
    # optimize_per_class_thresholds expects (n, 1) arrays
    threshold_result = optimize_per_class_thresholds(
        combined_val.reshape(-1, 1),
        y_val_c.reshape(-1, 1),
        beta=threshold_cfg.beta,
        per_class=True,
        grid_points=threshold_cfg.grid_points,
        smoothing=threshold_cfg.smoothing,
    )
    tau_final = threshold_result.get("0", 0.5)
    logger.info("[%s] Tuned tau_final=%.4f", class_name, tau_final)

    # ---- j. Compute metrics ----
    # Also compute MLP-only metrics for comparison
    mlp_val_pred = (mlp_val_scores >= tau_final).astype(np.int64)
    mlp_test_pred = (mlp_test_scores >= tau_final).astype(np.int64)
    mlp_train_pred = (mlp_train_scores[train_filter_mask] >= tau_final).astype(np.int64)

    ensemble_val_pred = (combined_val >= tau_final).astype(np.int64)
    ensemble_test_pred = (combined_test >= tau_final).astype(np.int64)
    ensemble_train_pred = (combined_train >= tau_final).astype(np.int64)

    # MLP-only metrics on filtered train (for comparison)
    ensemble_train_metrics = _compute_binary_metrics(
        ensemble_train_pred, y_train_filt, combined_train, threshold_cfg.beta,
    )
    ensemble_val_metrics = _compute_binary_metrics(
        ensemble_val_pred, y_val_c, combined_val, threshold_cfg.beta,
    )
    ensemble_test_metrics = _compute_binary_metrics(
        ensemble_test_pred, y_test_c, combined_test, threshold_cfg.beta,
    )

    mlp_val_metrics = _compute_binary_metrics(
        mlp_val_pred, y_val_c, mlp_val_scores, threshold_cfg.beta,
    )
    mlp_test_metrics = _compute_binary_metrics(
        mlp_test_pred, y_test_c, mlp_test_scores, threshold_cfg.beta,
    )
    mlp_train_metrics = _compute_binary_metrics(
        mlp_train_pred, y_train_filt, mlp_train_scores[train_filter_mask], threshold_cfg.beta,
    )

    # ---- k. Save fitted classifier ----
    fitted_path: Optional[str] = None
    assert config.mlp_checkpoint_dir is not None  # type: guaranteed by validation
    save_dir = Path(config.mlp_checkpoint_dir) / "ensemble_classifiers"
    save_dir.mkdir(parents=True, exist_ok=True)
    safe_name = class_name.replace("/", "_").replace(" ", "_").replace(":", "_")
    clf_path = save_dir / f"class_{safe_name}.pkl"
    try:
        backend.save(clf_path)
        fitted_path = str(clf_path)
        logger.info("[%s] Saved fitted classifier to %s", class_name, clf_path)
    except Exception as exc:
        logger.warning("[%s] Failed to save classifier: %s", class_name, exc)

    metrics = {
        "status": "trained",
        "skip_status": None,
        "tau_filter": tau_filter,
        "tau_gate": tau_gate,
        "tau_final": tau_final,
        "w_mlp": w_mlp,
        "w_tab": w_tab,
        "n_train_total": n_total,
        "n_train_filtered": n_filtered,
        "n_train_pos_filtered": n_pos_filtered,
        "n_train_neg_filtered": n_neg_filtered,
        "fitted_path": fitted_path,
        "train": {
            "ensemble": ensemble_train_metrics,
            "mlp_only": mlp_train_metrics,
        },
        "val": {
            "ensemble": ensemble_val_metrics,
            "mlp_only": mlp_val_metrics,
        },
        "test": {
            "ensemble": ensemble_test_metrics,
            "mlp_only": mlp_test_metrics,
        },
    }

    logger.info(
        "[%s] Ensemble val fbeta=%.4f (MLP=%.4f), test fbeta=%.4f (MLP=%.4f)",
        class_name,
        ensemble_val_metrics.get("fbeta", -1),
        mlp_val_metrics.get("fbeta", -1),
        ensemble_test_metrics.get("fbeta", -1),
        mlp_test_metrics.get("fbeta", -1),
    )

    return metrics


# =========================================================================
# 5.  Helpers
# =========================================================================


def _align_mlp_scores(
    mlp_preds_split: pl.DataFrame,
    class_name: str,
    id_to_pos_split: Dict[int, int],
) -> np.ndarray:
    """Extract MLP scores for *class_name* from long-format predictions,
    aligned to the embedding order.

    Parameters
    ----------
    mlp_preds_split:
        Long-format DataFrame (one row per spectrum_id × class).
    class_name:
        Target class to filter for.
    id_to_pos_split:
        Mapping ``{spectrum_id: row_index}`` from the embedding extraction order.

    Returns
    -------
    np.ndarray
        1-D array of MLP scores in embedding order. Missing spectrum_ids
        are filled with 0.0.
    """
    sub = mlp_preds_split.filter(pl.col("class") == class_name)
    if sub.height == 0:
        raise ValueError(
            f"No MLP predictions found for class '{class_name}' in split. "
            f"Available classes in predictions: "
            f"{mlp_preds_split['class'].unique().to_list()}"
        )

    n = max(id_to_pos_split.values()) + 1 if id_to_pos_split else 0
    scores = np.zeros(n, dtype=np.float64)

    sid_arr = sub["spectrum_id"].to_numpy().astype(np.int64)
    score_arr = sub["mlp_score"].to_numpy().astype(np.float64)

    for sid, sc in zip(sid_arr, score_arr):
        pos = id_to_pos_split.get(int(sid))
        if pos is not None:
            scores[pos] = sc
        else:
            # The ID alignment invariant (B.4) guarantees that every spectrum_id
            # in the predictions parquet exists in the extracted embeddings.
            # If we reach here, something is wrong — fail with a clear message.
            raise ValueError(
                f"Spectrum ID {sid} from MLP predictions not found in extracted "
                f"embeddings. This should not happen — the per-split spectrum-ID "
                f"alignment invariant (checked in _check_id_alignment) should have "
                f"caught this. Available IDs: {sorted(id_to_pos_split.keys())[:20]}"
            )

    return scores


def _compute_binary_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    beta: float,
) -> Dict[str, Any]:
    """Compute precision, recall, f1, fbeta, AUROC for binary predictions.

    Parameters
    ----------
    preds:
        Binary predictions (0/1).
    labels:
        Ground-truth labels (0/1).
    scores:
        Continuous scores for AUROC.
    beta:
        F-beta weighting factor.

    Returns
    -------
    dict
        Keys include canonical confusion counts ``tp``, ``fp``, ``tn``, ``fn``
        and positive/negative supports, alongside derived metrics.
    """
    if preds.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: preds.shape={preds.shape}, labels.shape={labels.shape}. "
            f"Both must have identical shape."
        )
    if scores.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: scores.shape={scores.shape}, labels.shape={labels.shape}. "
            f"Both must have identical shape."
        )

    # Prevent division by zero metrics
    tp = float(np.sum((preds == 1) & (labels == 1)))
    fp = float(np.sum((preds == 1) & (labels == 0)))
    fn = float(np.sum((preds == 0) & (labels == 1)))
    tn = float(np.sum((preds == 0) & (labels == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    beta_sq = beta * beta
    fbeta_denom = beta_sq * precision + recall
    fbeta = (1.0 + beta_sq) * (precision * recall) / fbeta_denom if fbeta_denom > 0 else 0.0

    # AUROC
    from sklearn.metrics import roc_auc_score
    try:
        auroc = float(roc_auc_score(labels, scores))
    except Exception:
        auroc = None

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fbeta": fbeta,
        "auroc": auroc,
        "n_pos": int(tp + fn),
        "n_neg": int(tn + fp),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "support_positive": int(tp + fn),
        "support_negative": int(tn + fp),
    }


def _compute_mlp_only_metrics(
    class_name: str,
    class_idx: int,
    embeddings: Dict[str, Tuple[np.ndarray, ...]],
    mlp_preds: Dict[str, pl.DataFrame],
    id_to_pos: Dict[str, Dict[int, int]],
    threshold_cfg: EnsembleThresholdConfig,
    skip_status: Optional[str] = None,
) -> dict:
    """Compute MLP-only metrics for a class (no tabular backend fitted).

    Used as fallback when a class is skipped or training fails.
    """
    # Extract labels
    y_val = embeddings["val"][1]
    y_test = embeddings["test"][1]
    y_val_c = y_val[:, class_idx] if y_val.ndim > 1 else y_val
    y_test_c = y_test[:, class_idx] if y_test.ndim > 1 else y_test

    # Get aligned MLP scores
    mlp_val_scores = _align_mlp_scores(mlp_preds["val"], class_name, id_to_pos["val"])
    mlp_test_scores = _align_mlp_scores(mlp_preds["test"], class_name, id_to_pos["test"])

    # Optimise threshold on val
    threshold_result = optimize_per_class_thresholds(
        mlp_val_scores.reshape(-1, 1),
        y_val_c.reshape(-1, 1),
        beta=threshold_cfg.beta,
        per_class=True,
        grid_points=threshold_cfg.grid_points,
        smoothing=threshold_cfg.smoothing,
    )
    tau = threshold_result.get("0", 0.5)

    val_preds = (mlp_val_scores >= tau).astype(np.int64)
    test_preds = (mlp_test_scores >= tau).astype(np.int64)

    val_metrics = _compute_binary_metrics(val_preds, y_val_c, mlp_val_scores, threshold_cfg.beta)
    test_metrics = _compute_binary_metrics(test_preds, y_test_c, mlp_test_scores, threshold_cfg.beta)

    return {
        "status": "skipped" if skip_status else "mlp_only",
        "skip_status": skip_status,
        "tau_final": tau,
        "val": {"ensemble": val_metrics, "mlp_only": val_metrics},
        "test": {"ensemble": test_metrics, "mlp_only": test_metrics},
        "train": {},
        "fitted_path": None,
    }


def _resolve_annotation_paths(
    checkpoint_dir: Path,
    lmdb_dir_str: str,
) -> Dict[str, Union[str, Path]]:
    """Resolve paths to annotation parquet files for each split.

    The annotation parquets (``{train,val,test}.parquet``) are typically
    stored in the LMDB directory, but may also be found in the checkpoint
    directory (if copied there during training).

    Parameters
    ----------
    checkpoint_dir:
        MLP checkpoint directory (also holds predictions).
    lmdb_dir_str:
        LMDB base directory from the checkpoint's data config.

    Returns
    -------
    dict
        ``{split_name: path_to_annotation_parquet}``
    """
    lmdb_base = Path(lmdb_dir_str)
    paths: Dict[str, Union[str, Path]] = {}
    for split_name in ("train", "val", "test"):
        # First: check alongside predictions (checkpoint_dir)
        ann_path = checkpoint_dir / f"{split_name}.parquet"
        if ann_path.exists():
            paths[split_name] = ann_path
            continue

        # Second: check the LMDB directory
        ann_path = lmdb_base / f"{split_name}.parquet"
        if ann_path.exists():
            logger.debug(
                "[_resolve_annotation_paths] Found %s at LMDB fallback: %s",
                split_name, ann_path,
            )
            paths[split_name] = ann_path
            continue

        raise FileNotFoundError(
            f"Cannot locate annotation parquet for split '{split_name}'. "
            f"Tried:\n"
            f"  1. {checkpoint_dir / f'{split_name}.parquet'}\n"
            f"  2. {lmdb_base / f'{split_name}.parquet'}\n"
            f"Either copy the annotation parquet to {checkpoint_dir} or "
            f"provide a valid lmdb_dir in the checkpoint's data_config."
        )
    return paths


def _dict_to_finetune_data_config(cfg_dict: dict) -> FinetuneDataConfig:
    """Convert a raw dict (from checkpoint JSON) to a FinetuneDataConfig.

    Only passes keys that are valid FinetuneDataConfig fields.
    """
    from dataclasses import fields as dataclass_fields

    valid_keys = {f.name for f in dataclass_fields(FinetuneDataConfig)}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    return FinetuneDataConfig(**filtered)


# =========================================================================
# 6.  Aggregate metrics
# =========================================================================


def _compute_aggregate_metrics(
    per_class_metrics: Dict[str, dict],
    class_names: List[str],
    beta: float,
) -> Dict[str, Any]:
    """Aggregate metrics across all classes.

    Returns
    -------
    dict
        Keys: macro metrics per split, plus overall summary.
    """
    aggregate: Dict[str, Any] = {}

    for split in ("train", "val", "test"):
        valid_classes = [
            c for c in class_names
            if c in per_class_metrics
            and split in per_class_metrics[c]
            and per_class_metrics[c][split].get("ensemble", {}).get("fbeta") is not None
        ]
        if not valid_classes:
            aggregate[split] = {
                "macro_fbeta": None,
                "macro_precision": None,
                "macro_recall": None,
                "n_classes": 0,
            }
            continue

        # Macro average
        fbetas = [
            per_class_metrics[c][split]["ensemble"]["fbeta"]
            for c in valid_classes
        ]
        precisions = [
            per_class_metrics[c][split]["ensemble"]["precision"]
            for c in valid_classes
        ]
        recalls = [
            per_class_metrics[c][split]["ensemble"]["recall"]
            for c in valid_classes
        ]

        macro_fbeta = float(np.mean(fbetas))
        macro_precision = float(np.mean(precisions))
        macro_recall = float(np.mean(recalls))

        n_skipped = sum(
            1 for c in class_names
            if c in per_class_metrics
            and per_class_metrics[c].get("status") == "skipped"
        )

        aggregate[split] = {
            "macro_fbeta": macro_fbeta,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "n_classes": len(valid_classes),
            "n_classes_skipped": n_skipped,
        }

    return aggregate


# =========================================================================
# 7.  Save results
# =========================================================================


def _save_ensemble_results(
    save_dir: Path,
    per_class_metrics: Dict[str, dict],
    aggregate_metrics: Dict[str, Any],
    skip_report: Dict[str, dict],
) -> None:
    """Save ensemble results to disk."""
    # Per-class metrics
    metrics_path = save_dir / "ensemble_per_class_metrics.json"
    try:
        with open(metrics_path, "w") as fh:
            json.dump(per_class_metrics, fh, indent=2, default=_json_fallback)
        logger.info("[_save_ensemble_results] Saved per-class metrics to %s", metrics_path)
    except Exception as exc:
        logger.warning("[_save_ensemble_results] Failed to save per-class metrics: %s", exc)

    # Aggregate metrics
    agg_path = save_dir / "ensemble_aggregate_metrics.json"
    try:
        with open(agg_path, "w") as fh:
            json.dump(aggregate_metrics, fh, indent=2, default=_json_fallback)
        logger.info("[_save_ensemble_results] Saved aggregate metrics to %s", agg_path)
    except Exception as exc:
        logger.warning("[_save_ensemble_results] Failed to save aggregate metrics: %s", exc)

    # Skip report
    skip_path = save_dir / "ensemble_skip_report.json"
    try:
        with open(skip_path, "w") as fh:
            json.dump(skip_report, fh, indent=2, default=_json_fallback)
        logger.info("[_save_ensemble_results] Saved skip report to %s", skip_path)
    except Exception as exc:
        logger.warning("[_save_ensemble_results] Failed to save skip report: %s", exc)


def _json_fallback(obj: Any) -> Any:
    """JSON serializer fallback for non-serializable types."""
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


# =========================================================================
# 8.  Report
# =========================================================================


def _build_report(
    per_class_metrics: Dict[str, dict],
    skip_report: Dict[str, dict],
    class_names: List[str],
) -> str:
    """Build a human-readable report table.

    Parameters
    ----------
    per_class_metrics:
        Full per-class metrics dict from ``run_ensemble_stage``.
    skip_report:
        Skip report dict.
    class_names:
        Ordered list of class names.

    Returns
    -------
    str
        Formatted report string.
    """
    lines: List[str] = []
    lines.append("")
    lines.append("=" * 70)
    lines.append("Stage C Ensemble Report")
    lines.append("=" * 70)
    lines.append("")

    # === Trained classes ===
    trained = [
        c for c in class_names
        if c in per_class_metrics
        and per_class_metrics[c].get("status") == "trained"
    ]
    lines.append(f"Classes trained with tabular backend ({len(trained)}):")
    if trained:
        # Header
        lines.append(
            f"  {'Class':<25} {'MLP Val Prec':>13} {'MLP Val Rec':>13} "
            f"{'Tau_Filter':>11} {'Tau_Gate':>9} {'Ensemble F2':>12} {'MLP F2':>10}"
        )
        lines.append("  " + "-" * 93)
        for c in trained:
            m = per_class_metrics[c]
            val_ens = m.get("val", {}).get("ensemble", {})
            val_mlp = m.get("val", {}).get("mlp_only", {})
            prec = val_mlp.get("precision", 0)
            rec = val_mlp.get("recall", 0)
            tau_f = m.get("tau_filter", "N/A")
            tau_g = m.get("tau_gate", "N/A")
            ens_f2 = val_ens.get("fbeta", 0)
            mlp_f2 = val_mlp.get("fbeta", 0)
            tau_f_str = f"{tau_f:.4f}" if isinstance(tau_f, float) else str(tau_f)
            tau_g_str = f"{tau_g:.4f}" if isinstance(tau_g, float) else str(tau_g)
            lines.append(
                f"  {c:<25} {prec:>13.4f} {rec:>13.4f} "
                f"{tau_f_str:>11} {tau_g_str:>9} {ens_f2:>12.4f} {mlp_f2:>10.4f}"
            )
    else:
        lines.append("  (none)")
    lines.append("")

    # === Skipped classes ===
    skipped = [
        c for c in class_names
        if c in per_class_metrics
        and per_class_metrics[c].get("status") == "skipped"
    ]
    lines.append(f"Classes skipped ({len(skipped)}):")
    if skipped:
        lines.append(
            f"  {'Class':<25} {'MLP Val Prec':>13}  Reason"
        )
        lines.append("  " + "-" * 70)
        for c in skipped:
            sr = skip_report.get(c, {})
            m = per_class_metrics.get(c, {})
            val_mlp = m.get("val", {}).get("mlp_only", {})
            prec = val_mlp.get("precision", sr.get("mlp_val_precision", 0))
            reason = sr.get("reason", "unknown")
            lines.append(
                f"  {c:<25} {prec:>13.4f}  {reason}"
            )
    else:
        lines.append("  (none)")
    lines.append("")

    # === Aggregate comparison ===
    # Compute macro F2 across all classes for both ensemble and MLP-only
    val_ens_f2s = []
    val_mlp_f2s = []
    test_ens_f2s = []
    test_mlp_f2s = []
    for c in class_names:
        m = per_class_metrics.get(c, {})
        if m.get("status") == "skipped":
            # For skipped classes, ensemble == mlp_only
            val_mlp_f2 = m.get("val", {}).get("mlp_only", {}).get("fbeta")
            test_mlp_f2 = m.get("test", {}).get("mlp_only", {}).get("fbeta")
            if val_mlp_f2 is not None:
                val_ens_f2s.append(val_mlp_f2)
                val_mlp_f2s.append(val_mlp_f2)
            if test_mlp_f2 is not None:
                test_ens_f2s.append(test_mlp_f2)
                test_mlp_f2s.append(test_mlp_f2)
        elif m.get("status") == "trained":
            val_ens = m.get("val", {}).get("ensemble", {}).get("fbeta")
            val_mlp = m.get("val", {}).get("mlp_only", {}).get("fbeta")
            test_ens = m.get("test", {}).get("ensemble", {}).get("fbeta")
            test_mlp = m.get("test", {}).get("mlp_only", {}).get("fbeta")
            if val_ens is not None:
                val_ens_f2s.append(val_ens)
            if val_mlp is not None:
                val_mlp_f2s.append(val_mlp)
            if test_ens is not None:
                test_ens_f2s.append(test_ens)
            if test_mlp is not None:
                test_mlp_f2s.append(test_mlp)

    def _safe_mean(vals: List[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    macro_val_ens = _safe_mean(val_ens_f2s)
    macro_val_mlp = _safe_mean(val_mlp_f2s)
    macro_test_ens = _safe_mean(test_ens_f2s)
    macro_test_mlp = _safe_mean(test_mlp_f2s)

    lines.append("Aggregate (macro-F2):")
    lines.append(f"  Validation: ensemble={macro_val_ens:.4f} vs MLP-only={macro_val_mlp:.4f}")
    lines.append(f"  Test:       ensemble={macro_test_ens:.4f} vs MLP-only={macro_test_mlp:.4f}")
    lines.append("")

    if test_ens_f2s:
        improved = sum(
            1 for e, m in zip(test_ens_f2s, test_mlp_f2s) if e > m
        )
        declined = sum(
            1 for e, m in zip(test_ens_f2s, test_mlp_f2s) if e < m
        )
        lines.append(f"  Per-class test F2: {improved} improved, {declined} declined")
    lines.append("=" * 70)

    return "\n".join(lines)
