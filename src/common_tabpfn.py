"""Common utilities for TabPFN / TabICL / TabFM classification pipelines.

This module provides checkpoint loading, model loading, embedding extraction,
classifier I/O wrappers, and metric helpers shared across tabpfn/tabicl/tabfm scripts.
"""

import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import token_loader
import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, f1_score, fbeta_score, log_loss, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.threshold_calibration import calibrate_threshold
from src.embedding_store import ParquetEmbeddingSource
from src.configs.definitions import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    EncoderArchitectureConfig,
    MLPHeadConfig,
    PretrainEncoderConfig,
)
from src.data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from src.data.ood_split_metadata import validate_ood_cache
from src.data.run_dir_manager import _token_graph_dir, get_split_dir_name
from src.data.split_manifest import read_and_validate as validate_split_manifest
from src.data.token_dataloader import (
    AnnotatedLMDBTokenDataset,
    LMDBTokenDataset,
    TokenBatch,
    pack_samples,
)
from src.model.simple_token_classifier import SimpleTokenClassifier
from src.model.checkpoint_metadata import (
    build_effective_finetune_model_config,
    materialize_checkpoint,
    resolve_checkpoint_source,
    thaw_checkpoint_value,
)
from src.model.representation_checkpoint import build_representation_head
from src.model.stage1_model import SpectralTokenRegressor
from src.training.trainer import load_weights

logger = logging.getLogger(__name__)


def _build_tabpfn_constructor_kwargs(
    device: str,
    checkpoint_path: Optional[str],
    tabpfn_kwargs: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build native TabPFN kwargs with config device precedence.

    ``device`` from ``tabpfn_kwargs`` is the classifier config's explicit
    choice; the function argument remains the trainer/runtime default. The
    checkpoint path is always supplied from the selected local path so model
    selection stays path-based.
    """
    kwargs = {
        "device": device,
        "ignore_pretraining_limits": True,
        **(tabpfn_kwargs or {}),
    }
    if checkpoint_path is not None:
        kwargs["model_path"] = checkpoint_path
    return kwargs


def _cleanup_cuda_after_runtime_error() -> None:
    """Consume deferred CUDA errors and free GPU memory after a RuntimeError.

    A ``RuntimeError`` caught during a CUDA operation (e.g. ``clf.fit`` or
    ``clf.predict`` executed on GPU) often leaves a deferred error on the
    CUDA stream.  If the error is not drained before calling
    :func:`torch.cuda.empty_cache`, the deferred error may surface as a
    fatal exception on the *next* unrelated CUDA API call.

    Call this helper inside every ``except RuntimeError`` handler that
    wraps a CUDA operation to ensure the context is clean before
    continuing to the next chunk / instance.
    """
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except RuntimeError:
        # ``synchronize`` consumed the deferred error; the CUDA context
        # is now clean.
        pass
    torch.cuda.empty_cache()


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


class _TabFMWrapper:
    """Thin wrapper around TabFMClassifier that converts NumPy arrays to
    pandas DataFrames with string column names (feat_0, feat_1, ...).

    This lets the common fit/evaluate pipeline use TabFMClassifier without
    changing every call site.
    """

    def __init__(self, inner):
        self._inner = inner

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> None:
        import pandas as pd
        X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        self._inner.fit(X_df, y, **kwargs)

    def predict_proba(self, X: np.ndarray):
        import pandas as pd
        X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        return self._inner.predict_proba(X_df)

    def save(self, path: str, **kwargs) -> None:
        import pickle
        with open(path, "wb") as fh:
            pickle.dump(self._inner, fh)  # pragma: no cover

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _get_safe_cname(cname: str) -> str:
    return re.sub(r"[^\w\-]", "_", cname)


class _LoadModelOnce:
    """Picklable callable to ensure a TabICL model is loaded only once."""

    def __init__(self, clf, original_load_model):
        self.clf = clf
        self.original_load_model = original_load_model

    def __call__(self):
        if hasattr(self.clf, "model_") and self.clf.model_ is not None:
            return
        self.original_load_model()


def load_configs_from_checkpoint(checkpoint_dir: Path, metadata_payload: Optional[dict] = None) -> dict:
    configs_path = checkpoint_dir / "configs_used.json"
    if not configs_path.exists():
        raise FileNotFoundError(
            f"configs_used.json not found in {checkpoint_dir}. "
            f"Expected files: configs_used.json, featurizer_meta.json, bounds_meta.json"
        )
    if metadata_payload is None:
        with open(configs_path, "r") as fh:
            payload = json.load(fh)
    else:
        payload = metadata_payload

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
        "mask_logic": payload.get("model_config", {}).get("mask_logic"),
        "bounds": bounds,
    }


def _get_finetuned_embedding_extractor(
    model: SimpleTokenClassifier, embedding_source: str, checkpoint_path: Path
):
    """Return a source-aware embedding extractor for a finetuned classifier.

    The source is supplied by the caller, so it must not be silently replaced
    by ``model.config.classifier``.  The model validates head provenance and
    dimensions for the explicit source.
    """
    if model.encoder is None:
        raise ValueError(
            f"Encoder is None in checkpoint {checkpoint_path}. "
            f"Expected model.encoder to be a non-None submodule when "
            f"embedding_source={embedding_source!r}. The checkpoint may be missing "
            f"the encoder weights or was not saved correctly."
        )
    # Validate the requested source before returning a callable.  Calling the
    # model method with the explicit source is essential: get_embedding's
    # no-override behavior intentionally follows the model configuration.
    embed_dim = model.embedding_dim_for_source(embedding_source)
    return (
        lambda batch: model.get_embedding(batch, embedding_source=embedding_source),
        embed_dim,
    )


def load_model(checkpoint_dir: Path, device: str, embedding_source: str):
    ckpt_path = checkpoint_dir / "best_model.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"best_model.ckpt not found in {checkpoint_dir}. "
            f"Training must produce this file."
        )

    resolved_source = resolve_checkpoint_source(ckpt_path)
    configs = load_configs_from_checkpoint(
        checkpoint_dir,
        metadata_payload=thaw_checkpoint_value(resolved_source.metadata_payload),
    )
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]
    training_kwargs = configs.get("training_config", {})

    # Resolve checkpoint-owned metadata before touching mask semantics.  The
    # configs_used payload for cleaned Stage 3 artifacts intentionally omits
    # duplicated encoder fields, including mask_logic.
    materialized_checkpoint = materialize_checkpoint(resolved_source)
    resolved_checkpoint = resolved_source
    mask_logic = resolved_source.mask_logic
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
    mask_logic_str = str(mask_logic)

    is_finetuned = resolved_checkpoint.stage == "finetune"
    is_pretrain = resolved_checkpoint.stage == "pretrain"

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
            model_kwargs["encoder_architecture"] = EncoderArchitectureConfig(
                **_filter_kwargs(
                    EncoderArchitectureConfig, model_kwargs["encoder_architecture"]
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
        model_cfg = build_effective_finetune_model_config(
            model_cfg, resolved_checkpoint
        )

        if model_cfg.encoder_architecture.formula_length != data_cfg.formula_length:
            raise ValueError(
                "Formula length mismatch while loading TabPFN artifact: "
                f"checkpoint value={model_cfg.encoder_architecture.formula_length!r} "
                f"from {str(resolved_checkpoint.metadata_path)!r}, "
                f"data value={data_cfg.formula_length!r}."
            )

        target_names = training_kwargs.get("target_classes")
        if target_names is None and "all_classes" in data_cfg.annotations_to_generate:
            target_names = FLAT_CLASSES

        num_classes = len(target_names) if target_names is not None else 0
        pretraining_head = None
        if embedding_source in ("head", "last_hidden_layer"):
            pretraining_head = build_representation_head(
                materialized_checkpoint,
                max_formula_vec,
                max_dbe_val,
                device=device,
            )
        model = SimpleTokenClassifier(
            model_cfg,
            norm_vec_formula_elements=max_formula_vec,
            max_dbe_val=max_dbe_val,
            num_classes=num_classes,
            mask_logic=mask_logic_str,
            pretraining_head=pretraining_head,
        )
        load_weights(model, materialized_checkpoint, mode="finetuned_full")
        model_type = "finetuned"

        extract_fn, embed_dim = _get_finetuned_embedding_extractor(
            model, embedding_source, ckpt_path
        )

    else:
        if "architecture" in model_kwargs and isinstance(
            model_kwargs["architecture"], dict
        ):
            model_kwargs["architecture"] = EncoderArchitectureConfig(
                **_filter_kwargs(EncoderArchitectureConfig, model_kwargs["architecture"])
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

        if embedding_source in ("head", "last_hidden_layer"):
            has_target_heads = any(
                key.startswith("target_heads.") for key in materialized_checkpoint.state_dict
            )
            if resolved_checkpoint.head_provenance is None or has_target_heads:
                raise ValueError(
                    "Head-derived embeddings require explicitly attested single-target "
                    "fingerprint or known embedding representation-head provenance and "
                    "no target_heads; "
                    f"checkpoint={str(ckpt_path)!r}, "
                    f"metadata_path={str(resolved_checkpoint.metadata_path)!r}, "
                    f"has_target_heads={has_target_heads}."
                )

        if model_cfg.architecture.formula_length != data_cfg.formula_length:
            raise ValueError(
                "Formula length mismatch while loading Stage 1 artifact: "
                f"checkpoint value={model_cfg.architecture.formula_length!r}, "
                f"data value={data_cfg.formula_length!r}."
            )

        target_names = training_kwargs.get("target_classes")
        train_ann = training_kwargs.get("train_annotation")
        if target_names is None:
            if train_ann == "all_classes":
                target_names = FLAT_CLASSES

        # Resolve target_dim the same way training does
        if train_ann and train_ann in EMBEDDING_DIMS:
            model_name = train_ann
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

        model = SpectralTokenRegressor(
            model_cfg,
            norm_vec_formula_elements=max_formula_vec,
            max_dbe_val=max_dbe_val,
            target_dim=target_dim,
            mask_logic=mask_logic_str,
        )
        load_weights(model, materialized_checkpoint, mode="strict")
        model_type = "pretrain"

        if embedding_source == "encoder":
            if model.encoder is None:
                raise ValueError(
                    f"Encoder is None in checkpoint {ckpt_path}. "
                    f"Expected model.encoder to be a non-None submodule when "
                    f"embedding_source='encoder'."
                )
            extract_fn = lambda batch: model.encoder(batch)
            embed_dim = model.encoder.output_dim
        elif embedding_source == "head":
            extract_fn = lambda batch: model(batch)[0]
            embed_dim = target_dim
        elif embedding_source == "last_hidden_layer":
            if hasattr(model, "target_heads"):
                raise ValueError(
                    "embedding_source='last_hidden_layer' is not supported for multi-target "
                    f"pretrained checkpoints. Available target heads: {sorted(model.target_heads.keys())}. "
                    "Use embedding_source='encoder' or 'head' instead."
                )
            extract_fn = lambda batch: model.fingerprint_head.get_last_hidden_layer(model.encoder(batch))
            embed_dim = model.fingerprint_head.last_hidden_layer_dim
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
    search_dir: Path,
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

    if not search_dir.exists():
        raise FileNotFoundError(f"search_dir not found: {search_dir}")

    # Fast path: flat layout where parquets live next to LMDBs
    direct_parquet = search_dir / "train.parquet"
    if direct_parquet.exists():
        try:
            schema = pl.scan_parquet(str(direct_parquet)).collect_schema()
            if expected_ann_col in schema:
                return search_dir
        except Exception:
            pass

    # New nested layout: graphs_<hash>/<split>/<target>/train.parquet
    # Search recursively for target directories containing train.parquet
    candidates = [
        p
        for p in search_dir.rglob("train.parquet")
        if p.parent != search_dir  # exclude flat layout
    ]

    matches = []
    for cand in candidates:
        target_dir = cand.parent
        try:
            schema = pl.scan_parquet(str(cand)).collect_schema()
            if expected_ann_col in schema:
                matches.append(target_dir)
        except Exception:
            continue

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No target directory under {search_dir} contains train.parquet "
            f"with expected annotation column '{expected_ann_col}'. "
            f"Please ensure data was prepared with annotation '{expected_ann_col}'."
        )

    if len(matches) == 1:
        return matches[0]

    # Disambiguation strategy 1: prefer directory whose name matches the target annotation
    name_matches = [
        m for m in matches
        if m.name == target_annotation or m.name.startswith(f"{target_annotation}_")
    ]
    if len(name_matches) == 1:
        logger.info(
            f"Selected targets directory via name match: {name_matches[0].name}"
        )
        return name_matches[0]
    if len(name_matches) > 1:
        matches = name_matches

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

    raise ValueError(
        f"Multiple target directories under {split_dir} contain annotation {expected_ann_col!r}; "
        f"canonical target provenance is ambiguous: {[str(path) for path in matches]}. "
        "Select the exact canonical target directory explicitly with --targets-dir."
    )


def _resolve_split_dir(graphs_dir: Path, data_config: Dict[str, Any]) -> Path:
    """Resolve and validate the one canonical retained-method split directory."""
    if not graphs_dir.is_dir():
        raise FileNotFoundError(f"Canonical token directory does not exist: {graphs_dir}")
    method = data_config["splitting_method"]
    if method not in {"bitbirch_stratified", "bitbirch_ood"}:
        raise ValueError(f"Unsupported ordinary splitting_method={method!r}; only BitBirch methods have canonical provenance")
    from types import SimpleNamespace
    config = SimpleNamespace(**data_config)
    split_dir = (graphs_dir / get_split_dir_name(config, config.test_fraction, config.val_fraction)).resolve()
    missing_lmdb = [str(split_dir / f"{split}.lmdb") for split in ("train", "val", "test") if not (split_dir / f"{split}.lmdb").exists()]
    if missing_lmdb:
        raise FileNotFoundError(f"Canonical split {split_dir} is missing LMDB artifacts={missing_lmdb}; refusing to select another cache")
    if method == "bitbirch_stratified":
        validate_split_manifest(split_dir, expected_config={"seed": int(config.splitting_seed), "test_fraction": float(config.test_fraction), "validate_fraction": float(config.val_fraction), "bitbirch_threshold": float(config.bitbirch_threshold), "bitbirch_fp_kind": config.bitbirch_fp_kind, "bitbirch_fp_size": int(config.bitbirch_fp_size), "bitbirch_branching_factor": int(config.bitbirch_branching_factor), "bitbirch_tolerance": float(config.bitbirch_tolerance)})
    else:
        validate_ood_cache(split_dir, config)
    return split_dir


def _resolve_tokens_dir(lmdb_dir: Path, data_config: Dict[str, Any]) -> Path:
    """Resolve token storage from complete canonical source provenance."""
    if not lmdb_dir.is_dir():
        raise FileNotFoundError(f"lmdb_dir not found: {lmdb_dir}; data preparation must run first")
    from types import SimpleNamespace
    config = SimpleNamespace(**data_config)
    spectral = Path(config.spectral_library_path)
    if not spectral.is_absolute():
        spectral = Path.cwd() / spectral
    tokens_dir = _token_graph_dir(lmdb_dir, config, spectral)
    if not tokens_dir.is_dir():
        raise FileNotFoundError(f"Canonical token directory does not exist: {tokens_dir}; refusing to walk candidate directories")
    return tokens_dir


_resolve_graphs_dir = _resolve_tokens_dir


def _build_data_config_for_lmdb(
    data_cfg_dict: Dict[str, Any],
    *,
    artifact_stage: str,
) -> Union[EncoderPretrainDataConfig, FinetuneDataConfig]:
    """Reconstruct token data config using resolved artifact stage.

    Encoder architecture ownership belongs to model metadata and may be absent
    from both checkpoint-backed Stage-3 model and data configs. Stage identity
    must therefore come from the shared checkpoint resolver, never from the
    presence of an unrelated config key.
    """
    if artifact_stage == "finetune":
        cls = FinetuneDataConfig
    elif artifact_stage == "pretrain":
        cls = EncoderPretrainDataConfig
    else:
        raise ValueError(
            "Unsupported checkpoint artifact stage for token data config: "
            f"{artifact_stage!r}; expected 'pretrain' or 'finetune'."
        )
    cfg = cls(**_filter_kwargs(cls, data_cfg_dict))
    return cfg


def extract_embeddings(
    extract_fn: Callable,
    split_dir: Path,
    annotation_dir: Optional[Path],
    split: str,
    target_names: Optional[List[str]],
    batch_size: int,
    device: str,
    annotation_type: Optional[str] = None,
    data_config: Optional[Union[EncoderPretrainDataConfig, FinetuneDataConfig]] = None,
    score_only: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    lmdb_path = split_dir / f"{split}.lmdb"

    if not lmdb_path.exists():
        raise FileNotFoundError(
            f"LMDB split not found: {lmdb_path}. Expected {split}.lmdb in {split_dir}."
        )

    if data_config is None:
        raise ValueError(
            "extract_embeddings requires a token data_config (FinetuneDataConfig "
            "or EncoderPretrainDataConfig) to open the token LMDB. Pass it via "
            "the data_config kwarg (callers typically obtain it from "
            "load_configs_from_checkpoint)."
        )

    if score_only:
        # Score-only mode: load ONLY embeddings from the LMDB, no annotation
        # parquet, no labels, no possible_targets.  Reject any annotation_dir
        # or annotation_type or target_names that is non-None (mode conflict).
        if annotation_dir is not None or annotation_type is not None or target_names is not None:
            raise ValueError(
                f"score_only=True but got non-None annotation_dir={annotation_dir!r}, "
                f"annotation_type={annotation_type!r}, target_names={target_names!r}. "
                f"In score-only mode no annotation parquet is opened. "
                f"Pass these as None to confirm the intent."
            )
        lmdb_ds = LMDBTokenDataset(str(lmdb_path), data_config)
        if len(lmdb_ds) == 0:
            raise ValueError(f"Split '{split}' has 0 samples in LMDB at {lmdb_path}.")

        loader = DataLoader(
            lmdb_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=lmdb_ds.collate,
        )
        all_X: List[np.ndarray] = []
        all_ids: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                assert isinstance(batch, TokenBatch)
                batch = batch.to(device)
                emb = extract_fn(batch)
                all_X.append(emb.cpu().numpy())
                all_ids.append(batch.spectrum_id.cpu().numpy())
        X = np.concatenate(all_X).astype(np.float32)
        ids = np.concatenate(all_ids).astype(np.int64)
        return X, None, None, ids

    # --- Labeled mode (score_only=False, default) ---
    assert annotation_dir is not None, (
        "annotation_dir must be non-None in labeled mode (score_only=False)."
    )
    parquet_path = annotation_dir / f"{split}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Split parquet not found: {parquet_path}. Expected {split}.parquet in {annotation_dir}."
        )

    annotation_columns = pl.scan_parquet(parquet_path).collect_schema().names()

    resolved_annotation_type: str
    if annotation_type is not None:
        ann_col = annotation_column_name(annotation_type)
        if ann_col not in annotation_columns:
            raise ValueError(
                f"Explicit annotation_type='{annotation_type}' maps to column '{ann_col}', "
                f"but '{ann_col}' not found in {parquet_path}. "
                f"Available columns: {annotation_columns}"
            )
        resolved_annotation_type = annotation_type
    else:
        if "mol_annotation_all_classes" in annotation_columns:
            resolved_annotation_type = "all_classes"
        else:
            ann_cols = [
                c
                for c in annotation_columns
                if c.startswith("mol_annotation_class_")
            ]
            if ann_cols:
                resolved_annotation_type = ann_cols[0].replace("mol_annotation_", "")
            else:
                raise ValueError(
                    f"No annotation columns found in {parquet_path}. "
                    f"Expected 'mol_annotation_all_classes' or 'mol_annotation_class_*'. "
                    f"Available columns: {annotation_columns}"
                )

    projected_columns = ["spectrum_id", annotation_column_name(resolved_annotation_type)]
    if "possible_targets" in annotation_columns:
        projected_columns.append("possible_targets")
    annotation_df = pl.scan_parquet(parquet_path).select(projected_columns)
    possible_targets_df = annotation_df if "possible_targets" in annotation_columns else None

    lmdb_ds = LMDBTokenDataset(str(lmdb_path), data_config)
    annotated = AnnotatedLMDBTokenDataset(
        lmdb_dataset=lmdb_ds,
        annotation_df=annotation_df,
        annotation_type=resolved_annotation_type,
        possible_targets_df=possible_targets_df,
        target_classes=target_names,
        flat_classes=FLAT_CLASSES,
        ingestion_batch_size=min(int(data_config.dataprep_batch_size), 65536),
    )

    try:
        if len(annotated) == 0:
            raise ValueError(f"Split '{split}' has 0 samples in LMDB at {lmdb_path}.")

        loader = DataLoader(
            annotated,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=annotated.collate,
        )

        all_X, all_y, all_pt, all_ids = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                assert isinstance(batch, TokenBatch)
                batch = batch.to(device)
                emb = extract_fn(batch)
                all_X.append(emb.cpu().numpy())

                if batch.y is None:
                    raise RuntimeError(
                        f"TokenBatch for split '{split}' is missing 'y' (annotation_type="
                        f"{resolved_annotation_type}). The LMDB / annotation pair is inconsistent."
                    )
                y = batch.y.cpu().numpy()
                if y.ndim == 2 and y.shape[1] == 1:
                    y = y.squeeze(1)
                all_y.append(y)

                if batch.possible_targets is None:
                    raise RuntimeError(
                        f"TokenBatch for split '{split}' is missing 'possible_targets'. "
                        f"This is required for TabPFN/TabICL bounds-aware evaluation."
                    )
                pt = batch.possible_targets.cpu().numpy()
                if pt.ndim == 2 and pt.shape[1] == 1:
                    pt = pt.squeeze(1)
                all_pt.append(pt)

                all_ids.append(batch.spectrum_id.cpu().numpy())
    finally:
        annotated.annotation_store.close(dispose=True)
    X = np.concatenate(all_X).astype(np.float32)
    y = np.concatenate(all_y).astype(np.float32)
    pt = np.concatenate(all_pt).astype(np.float32)
    ids = np.concatenate(all_ids).astype(np.int64)
    return X, y, pt, ids


def embed_tokens(
    extract_fn: Callable,
    data: pl.DataFrame,
    data_config: Union[EncoderPretrainDataConfig, FinetuneDataConfig],
    mask_logic: str,
    batch_size: int,
    device: str,
    inference: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run extract_fn over a chromatogram (or any per-spectrum DataFrame) and
    return embeddings + spectrum_ids.

    Builds token batches via the Rust ``token_loader.build_samples_from_dataframe``
    (the same path used during inference), packs each into a :class:`TokenBatch`,
    and runs ``extract_fn`` on it. This is the token analogue of the previous
    ``embed_graphs`` helper.
    """
    n = data.height
    if n == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

    all_emb: List[np.ndarray] = []
    all_ids: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_df = data[start:end]
            samples = token_loader.build_samples_from_dataframe(
                batch_df, data_config.formula_length, mask_logic, store_mask=False, inference=inference
            )
            batch_tb = pack_samples(samples, with_labels=False).to(torch.device(device))
            emb = extract_fn(batch_tb)
            all_emb.append(emb.cpu().numpy())
            all_ids.append(batch_tb.spectrum_id.cpu().numpy())

    emb_arr = np.concatenate(all_emb).astype(np.float32)
    ids_arr = np.concatenate(all_ids).astype(np.int64)
    return emb_arr, ids_arr


# Backwards-compatibility alias: ``embed_graphs`` was the PyG-flavoured
# helper. New callers should use ``embed_tokens``; the alias exists so any
# straggler import sites (or tests) keep working.
def embed_graphs(  # pragma: no cover - backwards-compat shim
    extract_fn: Callable,
    *args: Any,
    **kwargs: Any,
) -> Any:
    raise NotImplementedError(
        "embed_graphs is deprecated; use embed_tokens(extract_fn, data, "
        "data_config, batch_size, device) instead. The token dataloader no "
        "longer carries PyG Data objects."
    )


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


def _pr_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    """Compute average precision from finite continuous scores when defined."""
    if len(y_true) == 0 or int((np.asarray(y_true) == 1).sum()) == 0:
        return None
    probabilities = np.asarray(y_prob, dtype=np.float64)
    if not np.isfinite(probabilities).all():
        return None
    try:
        value = float(average_precision_score(y_true, probabilities))
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def _compute_split_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Optional[dict]:
    if len(y_true) == 0:
        return None

    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    specificity = _specificity_score(y_true, y_pred)

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = None
    pr_auc = _pr_auc_score(y_true, y_prob)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "pr_auc": pr_auc,
        "specificity": specificity,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
        "n_in_bounds": len(y_true),
        "threshold": threshold,
    }


def _compute_metrics_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, beta: float = 1.0
) -> Optional[dict]:
    """Compute thresholded rates plus AUROC and score-based PR-AUC."""
    if len(y_true) == 0:
        return None

    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    fbeta_val = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))
    specificity = _specificity_score(y_true, y_pred)
    fpr = 1.0 - specificity

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = None
    pr_auc = _pr_auc_score(y_true, y_prob)

    return {
        "precision": precision,
        "recall": recall,
        "fbeta": fbeta_val,
        "auroc": auroc,
        "pr_auc": pr_auc,
        "specificity": specificity,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
        "n_in_bounds": len(y_true),
        "threshold": threshold,
        "beta": beta,
    }


def _predict_proba_batched(clf, X: np.ndarray, batch_size: int) -> np.ndarray:
    if len(X) == 0:
        return np.array([], dtype=np.float32)
    if len(X) <= batch_size:
        proba = np.asarray(clf.predict_proba(X))
        classes = np.asarray(getattr(clf, "classes_", []))
        if proba.ndim == 2 and set(classes.tolist()) == {0, 1}:
            return _positive_probability(clf, proba)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)
    outputs = []
    for i in range(0, len(X), batch_size):
        chunk = X[i : i + batch_size]
        proba = np.asarray(clf.predict_proba(chunk))
        classes = np.asarray(getattr(clf, "classes_", []))
        if proba.ndim == 2 and set(classes.tolist()) == {0, 1}:
            outputs.append(_positive_probability(clf, proba))
        elif proba.ndim == 2 and proba.shape[1] >= 2:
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
    """Predict probabilities, failing immediately on RuntimeError.

    OOM during predict is a context-size problem, not a batch-size problem.
    Halving the batch size is wasted time — raise with a clear recommendation.
    """
    try:
        return _predict_proba_batched(clf, X, batch_size)
    except RuntimeError as exc:
        raise RuntimeError(
            f"[{class_name}] CUDA OOM during predict for instance {instance_idx} on {split_name}. "
            f"The fitted context is too large for available GPU memory. "
            f"Reduce max_context_size and/or negatives_per_instance in the config. "
            f"Original error: {exc}"
        ) from exc


def save_classifier(clf, path: Path, backend: str) -> None:
    import pickle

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
    elif backend == "tabfm":
        # Unwrap _TabFMWrapper if present to store the raw TabFMClassifier
        inner = clf._inner if hasattr(clf, "_inner") else clf
        with open(path, "wb") as fh:
            pickle.dump(inner, fh)
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn', 'tabicl', or 'tabfm'.")


def load_classifier(path: Path, backend: str, device: str):
    import json
    import pickle

    if backend == "tabpfn":
        from tabpfn.model_loading import load_fitted_tabpfn_model

        return load_fitted_tabpfn_model(str(path), device=device)
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        return TabICLClassifier.load(str(path), device=device)
    elif backend == "tabfm":
        meta_path = path.with_suffix(".json")
        backend_variant = "pytorch"
        tabfm_kwargs = {}
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            backend_variant = meta.get("backend_variant", backend_variant)
            tabfm_kwargs = meta.get("kwargs", {})

        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend

        model = tabfm_backend.load()
        if hasattr(model, "to"):
            model = model.to(device)
        clf = TabFMClassifier(model=model, **tabfm_kwargs)

        # Unpickle the fitted state into the classifier
        with open(path, "rb") as fh:
            fitted = pickle.load(fh)
        # Transfer fitted attributes from the unpickled object to our new instance
        if hasattr(fitted, "__dict__"):
            clf.__dict__.update(fitted.__dict__)
        return clf
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn', 'tabicl', or 'tabfm'.")


def compute_aggregate_metrics(
    per_class_metrics: Dict[str, dict],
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
                "macro": None,
                "n_classes_evaluated": 0,
                "n_classes_skipped": n_skipped,
            }
            continue

        # Macro average
        macro: Dict[str, float | None] = {}
        for key in ("precision", "recall", "f1", "auroc", "pr_auc"):
            vals = [
                per_class_metrics[c][split][key]
                for c in valid_classes
                if per_class_metrics[c][split].get(key) is not None
            ]
            macro[key] = float(np.mean(vals)) if vals else None

        aggregate[split] = {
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
    """Publish prediction fields through strict keyed joins.

    Prediction records must carry their own ``ids``.  This deliberately rejects
    historical positional-only records rather than guessing that equal lengths
    imply equal ordering.
    """
    split_order = ("train", "val", "test")
    frames = []
    for split_name in split_order:
        ids = np.asarray(ids_per_split[split_name], dtype=np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Prediction publication split={split_name!r} has duplicate IDs: count={len(ids)}, unique={len(np.unique(ids))}.")
        frames.append(pl.DataFrame({"spectrum_id": ids, "split": [split_name] * len(ids)}))
    df = pl.concat(frames, how="vertical")
    for class_name in target_names:
        safe = _get_safe_cname(class_name)
        pieces = []
        for split_name in split_order:
            base_ids = np.asarray(ids_per_split[split_name], dtype=np.int64)
            record = all_predictions.get(class_name, {}).get(split_name)
            if record is None:
                record = {"ids": base_ids, "probs": np.zeros(len(base_ids), dtype=np.float32), "preds": np.zeros(len(base_ids), dtype=np.int8), "labels": np.zeros(len(base_ids), dtype=np.int8), "in_bounds": np.zeros(len(base_ids), dtype=bool)}
            record_ids = record.get("ids")
            if record_ids is None:
                raise ValueError(f"Prediction publication class={class_name!r}, split={split_name!r} lacks keyed ids; positional fallback is forbidden.")
            record_ids = np.asarray(record_ids, dtype=np.int64)
            if len(np.unique(record_ids)) != len(record_ids):
                raise ValueError(f"Prediction publication class={class_name!r}, split={split_name!r} has duplicate IDs: count={len(record_ids)}, unique={len(np.unique(record_ids))}.")
            index = {int(value): position for position, value in enumerate(record_ids.tolist())}
            missing = sorted(set(int(value) for value in base_ids.tolist()) - set(index))
            extra = sorted(set(index) - set(int(value) for value in base_ids.tolist()))
            if missing or extra:
                raise ValueError(f"Prediction publication class={class_name!r}, split={split_name!r} keyed ID coverage mismatch: missing={missing[:10]!r}, extra={extra[:10]!r}.")
            order = np.asarray([index[int(value)] for value in base_ids.tolist()], dtype=np.int64)
            fields = {key: np.asarray(record[key])[order] for key in ("probs", "preds", "labels", "in_bounds")}
            if any(len(value) != len(base_ids) for value in fields.values()):
                raise ValueError(f"Prediction publication class={class_name!r}, split={split_name!r} field lengths do not match keyed IDs: expected={len(base_ids)}.")
            pieces.append(pl.DataFrame({"spectrum_id": base_ids, "split": [split_name] * len(base_ids), f"prob_{safe}": fields["probs"].astype(np.float32), f"pred_{safe}": fields["preds"].astype(np.int8), f"label_{safe}": fields["labels"].astype(np.int8), f"in_bounds_{safe}": fields["in_bounds"].astype(bool)}))
        df = df.join(pl.concat(pieces, how="vertical"), on=["spectrum_id", "split"], how="left", validate="1:1")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)


def _positive_probability(clf: Any, proba: np.ndarray) -> np.ndarray:
    """Return probability for native class label 1, never a positional column."""
    classes = np.asarray(getattr(clf, "classes_", []))
    if classes.ndim != 1 or 1 not in classes:
        raise ValueError(
            f"Binary classifier must expose native classes_ containing label 1; got {classes.tolist()}."
        )
    positive_idx = int(np.flatnonzero(classes == 1)[0])
    if proba.ndim != 2 or proba.shape[1] != len(classes):
        raise ValueError(
            f"Classifier probability shape {proba.shape} does not match native classes_ {classes.tolist()}."
        )
    return proba[:, positive_idx].astype(np.float32)


def _predict_proba_batched_positive(
    clf: Any,
    X: np.ndarray,
    batch_size: int,
    on_batch: Optional[Callable[[int, int, float, int], None]] = None,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError(f"predict_batch_size must be positive, got {batch_size}.")
    if len(X) == 0:
        return np.empty(0, dtype=np.float32)
    outputs = []
    total_batches = math.ceil(len(X) / batch_size)
    for batch_idx, start in enumerate(range(0, len(X), batch_size), start=1):
        chunk = X[start:start + batch_size]
        started = time.perf_counter()
        raw = np.asarray(clf.predict_proba(chunk))
        elapsed = time.perf_counter() - started
        outputs.append(_positive_probability(clf, raw))
        if on_batch is not None:
            on_batch(batch_idx, total_batches, elapsed, len(chunk))
    return np.concatenate(outputs).astype(np.float32)


def _build_independent_binary_context_indices(
    y: np.ndarray,
    possible_targets: np.ndarray,
    class_idx: int,
    max_context_size: int,
    negatives_per_instance: int,
    seed: int,
    use_formula_filter_for_negatives: bool = True,
) -> list[dict[str, Any]]:
    """Select deterministic binary context indices without copying features."""
    if max_context_size < 2:
        raise ValueError(f"class_idx={class_idx}: max_context_size must be >= 2, got {max_context_size}.")
    if negatives_per_instance < 1:
        raise ValueError(f"class_idx={class_idx}: negatives_per_instance must be >= 1, got {negatives_per_instance}.")
    if y.ndim != 2 or possible_targets.ndim != 2 or y.shape != possible_targets.shape:
        raise ValueError(f"Expected matching binary matrices for class_idx={class_idx}; y.shape={y.shape}, possible_targets.shape={possible_targets.shape}.")
    values = np.unique(y)
    if not np.all(np.isin(values, (0, 1))):
        raise ValueError(f"class_idx={class_idx}: labels must be binary {{0,1}}, got {values.tolist()}.")
    eligible = possible_targets[:, class_idx].astype(bool)
    positives = np.flatnonzero(eligible & (y[:, class_idx] == 1))
    negative_mask = eligible & (y[:, class_idx] == 0) if use_formula_filter_for_negatives else (y[:, class_idx] == 0)
    negatives = np.flatnonzero(negative_mask)
    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError(
            f"class_idx={class_idx}: eligible positives={len(positives)}, "
            f"selected negatives={len(negatives)}, "
            f"formula negative filter={'ON' if use_formula_filter_for_negatives else 'OFF'}; "
            "both labels are required."
        )
    rng = np.random.RandomState(seed)
    positives = positives.copy()
    negatives = negatives.copy()
    rng.shuffle(positives)
    rng.shuffle(negatives)
    # Every context has at least one positive and one negative, even when the
    # positive population is larger than the configured context limit.
    pos_per_context = min(len(positives), max_context_size - 1)
    contexts = []
    room = max_context_size - pos_per_context
    # The context capacity, rather than the requested chunk size, determines
    # how far the negative cursor advances. Otherwise a large
    # negatives_per_instance silently skips negatives after truncation.
    negative_chunk_size = min(negatives_per_instance, room)
    for start in range(0, len(negatives), negative_chunk_size):
        neg_idx = negatives[start:start + negative_chunk_size]
        idx = np.concatenate([positives[:pos_per_context], neg_idx])
        local_rng = np.random.RandomState(seed + len(contexts))
        idx = idx[local_rng.permutation(len(idx))]
        labels = y[idx, class_idx].astype(np.int64)
        contexts.append({
            "y": labels, "indices": idx,
            "n_positive": int((labels == 1).sum()), "n_negative": int((labels == 0).sum()),
        })
    if not contexts:
        raise ValueError(f"class_idx={class_idx}: no contexts produced from positives={len(positives)}, negatives={len(negatives)}, max_context_size={max_context_size}.")
    return contexts


def build_independent_binary_contexts(
    X: np.ndarray,
    y: np.ndarray,
    possible_targets: np.ndarray,
    class_idx: int,
    max_context_size: int,
    negatives_per_instance: int,
    seed: int,
    use_formula_filter_for_negatives: bool = True,
) -> list[dict[str, Any]]:
    """Build deterministic binary contexts while reserving both labels."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"class_idx={class_idx}: X shape={X.shape} does not align with labels={y.shape}.")
    contexts = _build_independent_binary_context_indices(
        y, possible_targets, class_idx, max_context_size, negatives_per_instance,
        seed, use_formula_filter_for_negatives,
    )
    for context in contexts:
        context["X"] = X[context["indices"]]
    return contexts


def independent_binary_metrics(y_true: np.ndarray, probs: np.ndarray, valid: np.ndarray, threshold: float) -> dict:
    mask = np.asarray(valid, dtype=bool)
    y = np.asarray(y_true, dtype=np.int64)[mask]
    p = np.asarray(probs, dtype=np.float64)[mask]
    if len(y) == 0:
        return {"valid_count": 0, "n_valid": 0, "support_positive": 0, "support_negative": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "precision": None, "recall": None, "f1": None, "specificity": None, "auroc": None, "pr_auc": None, "log_loss": None}
    pred = (p >= threshold).astype(np.int64)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    specificity = float(tn / (tn + fp)) if (tn + fp) else None
    try:
        auroc_value = float(roc_auc_score(y, p))
        auroc = auroc_value if np.isfinite(auroc_value) else None
    except ValueError: auroc = None
    # Average precision is score/ranking based (unlike F1, it must not use the
    # thresholded predictions).  A positive-only population is valid for AP;
    # an empty or negative-only population is not.
    pr_auc = _pr_auc_score(y, p)
    try: ll = float(log_loss(y, np.column_stack([1.0 - p, p]), labels=[0, 1]))
    except ValueError: ll = None
    return {"valid_count": len(y), "n_valid": len(y), "support_positive": tp + fn, "support_negative": tn + fp,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "specificity": specificity, "auroc": auroc, "pr_auc": pr_auc, "log_loss": ll}


def _atomic_json(path: Path, value: dict) -> None:
    """Write JSON to a temporary sibling before publishing it."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(value, indent=2, sort_keys=True))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _validate_independent_binary_inputs(
    X_by_split: dict[str, np.ndarray | ParquetEmbeddingSource], y_by_split: dict[str, np.ndarray],
    possible_by_split: dict[str, np.ndarray], ids_by_split: Optional[dict[str, np.ndarray]],
    target_names: list[str], required_splits: tuple[str, ...] = ("train", "val", "test"),
) -> None:
    expected_splits = required_splits
    for source_name, source in (("X", X_by_split), ("y", y_by_split), ("possible_targets", possible_by_split)):
        missing = [split for split in expected_splits if split not in source]
        if missing:
            raise ValueError(f"{source_name} inputs are missing required splits {missing}; got keys={sorted(source)}.")
    if ids_by_split is None:
        raise ValueError(
            "fit_independent_binary_tabpfn requires ids_by_split for keyed publication; "
            "derive authoritative spectrum_id or mol_label keys before fitting."
        )
    missing = [split for split in expected_splits if split not in ids_by_split]
    if missing:
        raise ValueError(f"ids_by_split is missing required splits {missing}; got keys={sorted(ids_by_split)}.")
    for split in expected_splits:
        X, y, possible = X_by_split[split], y_by_split[split], possible_by_split[split]
        x_shape = X.shape
        if len(x_shape) != 2 or y.ndim != 2 or possible.ndim != 2:
            raise ValueError(f"split={split}: expected X/y/possible 2-D inputs, got shapes X={x_shape}, y={y.shape}, possible={possible.shape}.")
        if y.shape != possible.shape or y.shape[1] != len(target_names) or x_shape[0] != y.shape[0]:
            raise ValueError(f"split={split}: alignment mismatch X={x_shape}, y={y.shape}, possible={possible.shape}, target_count={len(target_names)}.")
        if isinstance(X, ParquetEmbeddingSource):
            if not np.array_equal(np.asarray(ids_by_split[split], dtype=np.int64), X.classifier_ids):
                raise ValueError(f"split={split}: deferred source IDs do not match metadata order; source_head={X.classifier_ids[:5].tolist()}, metadata_head={np.asarray(ids_by_split[split])[:5].tolist()}.")
        elif not np.isfinite(X).all():
            raise ValueError(f"split={split}: non-finite feature values found; shape={X.shape}.")
        if not np.isfinite(y).all() or not np.isfinite(possible).all():
            raise ValueError(f"split={split}: non-finite label/mask values; y={y.shape}, possible={possible.shape}.")
        if not np.all(np.isin(y, (0, 1))) or not np.all(np.isin(possible, (0, 1))):
            raise ValueError(f"split={split}: expected binary y and possible_targets values in {{0,1}}, got y_values={np.unique(y).tolist()}, possible_values={np.unique(possible).tolist()}.")
        if ids_by_split is not None:
            ids = np.asarray(ids_by_split[split])
            if ids.ndim != 1 or len(ids) != x_shape[0] or not np.isfinite(ids).all() or len(np.unique(ids)) != len(ids):
                raise ValueError(f"split={split}: {len(ids)} IDs for {x_shape[0]} rows must be finite, one-dimensional, and unique; shape={ids.shape}, unique_count={len(np.unique(ids))}.")


def fit_independent_binary_tabpfn_training_only(
    X: np.ndarray,
    y: np.ndarray,
    possible_targets: np.ndarray,
    target_names: list[str],
    *,
    max_context_size: int,
    negatives_per_instance: int,
    seed: int,
    device: str = "cpu",
    checkpoint_path: Optional[str] = None,
    tabpfn_kwargs: Optional[dict[str, Any]] = None,
    use_formula_filter_for_negatives: bool = True,
) -> dict[str, list[Any]]:
    """Fit independent-binary contexts on training rows only.

    Unlike :func:`fit_independent_binary_tabpfn`, this primitive deliberately
    has no threshold, validation/test inputs, prediction, or calibration.  It
    is the only independent-binary helper used by the CV classifier path.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    possible_targets = np.asarray(possible_targets)
    if X.ndim != 2 or y.ndim != 2 or possible_targets.shape != y.shape or y.shape[1] != len(target_names):
        raise ValueError(f"Training-only independent-binary inputs are misaligned: X={X.shape}, y={y.shape}, possible_targets={possible_targets.shape}, target_count={len(target_names)}.")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(possible_targets).all():
        raise ValueError(f"Training-only independent-binary inputs contain non-finite values: X={X.shape}, y={y.shape}, possible_targets={possible_targets.shape}.")
    from tabpfn import TabPFNClassifier
    fitted: dict[str, list[Any]] = {}
    for class_idx, class_name in enumerate(target_names):
        contexts = build_independent_binary_contexts(
            X, y, possible_targets, class_idx, max_context_size,
            negatives_per_instance, seed + class_idx,
            use_formula_filter_for_negatives=use_formula_filter_for_negatives,
        )
        models: list[Any] = []
        for context in contexts:
            kwargs = _build_tabpfn_constructor_kwargs(device, checkpoint_path, tabpfn_kwargs)
            clf = TabPFNClassifier(**kwargs)
            clf.fit(context["X"], context["y"])
            models.append(clf)
        if not models:
            raise ValueError(f"Training-only independent-binary class={class_name!r} produced no fitted contexts.")
        fitted[class_name] = models
    return fitted


def fit_independent_binary_tabpfn(
    X_by_split: dict[str, np.ndarray | ParquetEmbeddingSource], y_by_split: dict[str, np.ndarray], possible_by_split: dict[str, np.ndarray],
    target_names: list[str], threshold: float, max_context_size: int, negatives_per_instance: int,
    seed: int, device: str, checkpoint_path: Optional[str], predict_batch_size: int, output_dir: Path,
    tabpfn_kwargs: Optional[dict[str, Any]] = None, ids_by_split: Optional[dict[str, np.ndarray]] = None,
    id_col_name: str = "spectrum_id", use_formula_filter_for_negatives: bool = True,
    beta: float = 1.0, eval_splits: Optional[List[str]] = None,
    threshold_policy: str = "validation_calibrated",
) -> tuple[dict, dict, dict]:
    """Fit independent-binary contexts on train and publish selected role predictions.

    ``validation_calibrated`` preserves the historical validation/test (or
    train/validation/test) contract. ``fixed`` permits test-only or train/test
    evaluation, never consumes validation, and publishes no calibration file.
    """
    if threshold_policy not in {"validation_calibrated", "fixed"}:
        raise ValueError(f"Unknown threshold_policy={threshold_policy!r}; expected 'validation_calibrated' or 'fixed'.")
    if threshold_policy == "validation_calibrated" and float(beta) != 1.0:
        raise ValueError(f"fit_independent_binary_tabpfn requires beta=1.0 (validation_macro_f1_v1), got {beta!r}.")
    split_order = tuple(("train", "val", "test") if eval_splits is None else eval_splits)
    if len(split_order) != len(set(split_order)):
        raise ValueError(f"Independent-binary evaluation roles must be unique; got eval_splits={list(split_order)!r}.")
    allowed_roles = ({"val", "test"}, {"train", "val", "test"}) if threshold_policy == "validation_calibrated" else ({"test"}, {"train", "test"})
    if set(split_order) not in allowed_roles:
        raise ValueError(f"Independent-binary evaluation roles are invalid for threshold_policy={threshold_policy!r}: eval_splits={list(split_order)!r}.")
    if len(split_order) != len(set(split_order)):
        raise ValueError(f"Independent-binary TabPFN evaluation splits must be unique; got eval_splits={list(split_order)!r}.")
    root = Path(output_dir).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir).resolve()
    manifest_path = root / "tabpfn_manifest.json"
    # A previous complete manifest must not remain consumable if this attempt fails.
    if manifest_path.exists():
        if not manifest_path.is_file():
            raise ValueError(f"Expected manifest path to be a file or absent, got {manifest_path}.")
        manifest_path.unlink()
    for stale_name in (
        "predictions.parquet",
        "per_class_metrics.json",
        "aggregate_metrics.json",
        "threshold_calibration.json",
    ):
        stale_path = root / stale_name
        if stale_path.exists():
            if not stale_path.is_file():
                raise ValueError(f"Expected stale output path to be a file or absent, got {stale_path}.")
            stale_path.unlink()
    required_splits = tuple(dict.fromkeys(("train", *split_order)))
    _validate_independent_binary_inputs(
        X_by_split, y_by_split, possible_by_split, ids_by_split, target_names,
        required_splits=required_splits,
    )
    if ids_by_split is None:
        raise ValueError("Independent-binary keyed publication requires ids_by_split.")

    run_dir = Path(tempfile.mkdtemp(prefix=".tabpfn-run-", dir=root))
    from tabpfn import TabPFNClassifier

    per_class: dict[str, dict] = {}
    predictions: dict[str, dict] = {}
    manifest_classes: list[dict[str, Any]] = []
    observed_instances = 0
    observed_prediction_batches = 0
    logger.info(
        "[TabPFN independent_binary] Preflight: classes total=%d, formula negative filter=%s",
        len(target_names), "ON" if use_formula_filter_for_negatives else "OFF",
    )

    for class_idx, class_name in enumerate(target_names):
        contexts = _build_independent_binary_context_indices(
            y_by_split["train"], possible_by_split["train"], class_idx,
            max_context_size, negatives_per_instance, seed + class_idx,
            use_formula_filter_for_negatives=use_formula_filter_for_negatives,
        )
        split_probs: dict[str, list[np.ndarray]] = {}
        native_classes: np.ndarray | None = None
        for inst_idx, context in enumerate(contexts):
            train_source = X_by_split["train"]
            train_ids = np.asarray(ids_by_split["train"], dtype=np.int64)
            context_X = (train_source.load_rows(train_ids[context["indices"]])
                         if isinstance(train_source, ParquetEmbeddingSource)
                         else train_source[context["indices"]])
            clf = None
            started = time.perf_counter()
            try:
                kwargs = _build_tabpfn_constructor_kwargs(device, checkpoint_path, tabpfn_kwargs)
                clf = TabPFNClassifier(**kwargs)
                clf.fit(context_X, context["y"])
                native_classes = np.asarray(clf.classes_).copy()
                if set(native_classes.tolist()) != {0, 1}:
                    raise ValueError(f"class={class_name}, instance={inst_idx}: native classes_ must contain exactly {{0,1}}, got {native_classes.tolist()}.")
                for split in split_order:
                    Xs = X_by_split[split]
                    eligible = possible_by_split[split][:, class_idx].astype(bool)
                    probs = np.zeros(Xs.shape[0], dtype=np.float32)

                    def _count_prediction_batch(batch_idx: int, total: int, elapsed: float, rows: int) -> None:
                        nonlocal observed_prediction_batches
                        observed_prediction_batches += 1
                        logger.info(
                            "[TabPFN independent_binary] Prediction batch class %d/%d (%s), instance=%d/%d, split=%s batch=%d/%d, predict_proba_seconds=%.3f, rows=%d",
                            class_idx + 1, len(target_names), class_name, inst_idx + 1,
                            len(contexts), split, batch_idx, total, elapsed, rows,
                        )

                    if eligible.any():
                        selected = (Xs.load_rows(np.asarray(ids_by_split[split])[eligible])
                                    if isinstance(Xs, ParquetEmbeddingSource)
                                    else Xs[eligible])
                        try:
                            probs[eligible] = _predict_proba_batched_positive(
                                clf, selected, predict_batch_size, on_batch=_count_prediction_batch
                            )
                        finally:
                            del selected
                    split_probs.setdefault(split, []).append(probs)
                observed_instances += 1
                logger.info(
                    "[TabPFN independent_binary] Instance complete class=%d/%d (%s), instance=%d/%d, seconds=%.3f",
                    class_idx + 1, len(target_names), class_name, inst_idx + 1, len(contexts),
                    time.perf_counter() - started,
                )
            finally:
                del context_X
                if clf is not None:
                    del clf

        if not contexts or native_classes is None:
            raise ValueError(f"Class {class_name!r} produced no fitted TabPFN instances.")
        class_predictions: dict[str, dict] = {}
        class_metrics: dict[str, dict] = {}
        for split in split_order:
            eligible = possible_by_split[split][:, class_idx].astype(bool)
            probs = np.mean(np.stack(split_probs[split]), axis=0).astype(np.float32)
            class_predictions[split] = {
                "ids": np.asarray(ids_by_split[split], dtype=np.int64),
                "probs": probs,
                "preds": (probs >= threshold).astype(np.int8),
                "labels": y_by_split[split][:, class_idx].astype(np.int8),
                "valid": eligible,
            }
            class_metrics[split] = independent_binary_metrics(
                class_predictions[split]["labels"], probs, eligible, threshold
            )
        per_class[class_name], predictions[class_name] = class_metrics, class_predictions
        manifest_classes.append({
            "class_name": class_name,
            "class_idx": class_idx,
            "classes": [int(v) for v in native_classes.tolist()],
            "n_instances": len(contexts),
            "context_sizes": [{"positive": c["n_positive"], "negative": c["n_negative"]} for c in contexts],
        })
        logger.info(
            "[TabPFN independent_binary] Class complete %d/%d: %s; evaluated_splits=%s; %s",
            class_idx + 1, len(target_names), class_name, list(split_order), ", ".join(
                f"{split} F1={class_metrics[split]['f1']:.4f} (valid={class_metrics[split]['n_valid']})"
                if class_metrics[split]["f1"] is not None
                else f"{split} F1=N/A (valid={class_metrics[split]['n_valid']})"
                for split in split_order
            ),
        )

    calibration = None
    if threshold_policy == "validation_calibrated":
        # Keep calibration local to the legacy validation-bearing policy.
        validation_labels = np.concatenate([predictions[class_name]["val"]["labels"] for class_name in target_names])
        validation_probs = np.concatenate([predictions[class_name]["val"]["probs"] for class_name in target_names])
        validation_masks = np.concatenate([predictions[class_name]["val"]["valid"] for class_name in target_names])
        validation_class_ids = np.concatenate([
            np.full(len(predictions[class_name]["val"]["labels"]), class_name, dtype=object)
            for class_name in target_names
        ])
        calibration = calibrate_threshold(
            validation_labels, validation_probs, validation_masks,
            beta=float(beta), class_ids=validation_class_ids,
        )
        threshold = float(calibration["threshold"])
    for class_name in target_names:
        for split in split_order:
            item = predictions[class_name][split]
            item["preds"] = (item["probs"] >= threshold).astype(np.int8)
            per_class[class_name][split] = independent_binary_metrics(item["labels"], item["probs"], item["valid"], threshold)
    # Shared backend-neutral publisher owns keyed wide artifact construction.
    from src.classification_reporting import publish_wide_predictions
    publish_wide_predictions(
        predictions, target_names, ids_by_split, run_dir / "predictions.parquet",
        id_col_name=id_col_name, splits=split_order,
    )
    df = pl.read_parquet(run_dir / "predictions.parquet")

    aggregate = {"per_class": per_class, "macro": {}}
    for split in split_order:
        class_metrics = [per_class[c][split] for c in target_names]
        for key in ("precision", "recall", "f1", "specificity", "auroc", "pr_auc", "log_loss"):
            vals = [m[key] for m in class_metrics if m[key] is not None]
            aggregate["macro"].setdefault(split, {})[key] = float(np.mean(vals)) if vals else None

    if calibration is not None:
        (run_dir / "threshold_calibration.json").write_text(json.dumps({
            **calibration, "source": "independent-binary validation probabilities", "scope": "global",
        }, indent=2))
    predictions_tmp = run_dir / "predictions.parquet"
    df.write_parquet(predictions_tmp)
    per_class_tmp = run_dir / "per_class_metrics.json"
    aggregate_tmp = run_dir / "aggregate_metrics.json"
    _atomic_json(per_class_tmp, per_class)
    _atomic_json(aggregate_tmp, aggregate)

    manifest = {
        "mode": "independent_binary",
        "evaluated_splits": list(split_order),
        "schema": "tabpfn_independent_binary",
        "version": 2,
        "complete": True,
        "completion": "complete",
        "target_order": target_names,
        "threshold": threshold,
        "threshold_policy": threshold_policy,
        "id_col_name": id_col_name,
        "mask_policy": "possible_targets_false_excluded_zero_prob_pred_valid_false",
        "use_formula_filter_for_negatives": use_formula_filter_for_negatives,
        "negative_selection_policy": "possible_targets_true_and_y_zero" if use_formula_filter_for_negatives else "all_y_zero",
        "predictions_path": "predictions.parquet",
        "classes": manifest_classes,
    }
    # Publish only after every class and all final artifacts have been built.
    os.replace(predictions_tmp, root / "predictions.parquet")
    os.replace(per_class_tmp, root / "per_class_metrics.json")
    os.replace(aggregate_tmp, root / "aggregate_metrics.json")
    if calibration is not None:
        os.replace(run_dir / "threshold_calibration.json", root / "threshold_calibration.json")
    _atomic_json(manifest_path, manifest)
    run_dir.rmdir()
    logger.info(
        "[TabPFN independent_binary] Complete: classes=%d, instances=%d, prediction_batches=%d",
        len(target_names), observed_instances, observed_prediction_batches,
    )
    return per_class, predictions, aggregate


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
    backend_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
) -> Tuple[dict, dict]:
    """Fit and evaluate one class without persisting its fitted estimator.

    ``save_dir`` is retained as a caller-compatibility argument; predictions
    and evaluation metrics are returned to the caller as before.
    """
    try:
        X_ctx, y_ctx, ctx_pos, ctx_neg = build_balanced_context(
            X_train, y_train, pt_train, class_idx, max_context_size, balance_ratio, seed
        )
    except ValueError as exc:
        raise ValueError(f"Class '{class_name}': {exc}") from exc

    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(
            **_build_tabpfn_constructor_kwargs(device, checkpoint_path, backend_kwargs)
        )
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(kv_cache=True, device=device, model_path=checkpoint_path)
    elif backend == "tabfm":
        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend

        model = tabfm_backend.load(checkpoint_path=checkpoint_path)
        if hasattr(model, "to"):
            model = model.to(device)
        bk = backend_kwargs or {}
        clf = _TabFMWrapper(TabFMClassifier(model=model, **bk))
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn', 'tabicl', or 'tabfm'.")

    logger.info(
        f"[{class_name}] Fitting {backend} on context size {len(X_ctx)} "
        f"({ctx_pos} pos, {ctx_neg} neg)"
    )
    clf.fit(X_ctx, y_ctx)

    all_splits = {
        "train": (X_train, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }
    predictions: Dict[str, dict] = {}
    metrics: Dict[str, dict] = {}

    for split_name in eval_splits:
        X_split, y_split, pt_split = all_splits[split_name]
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

        if mask.sum() > 0:
            m = _compute_split_metrics(y_c[mask], probs[mask], threshold)
            if m is not None:
                metrics[split_name] = m
        else:
            logger.info(
                f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
            )

    result = {
        **metrics,
        "context_size": len(X_ctx),
        "context_pos": ctx_pos,
        "context_neg": ctx_neg,
        "insufficient_data": False,
    }
    return result, predictions


def build_generic_ensemble_context_indices(
    y: np.ndarray,
    possible_targets: np.ndarray,
    class_idx: int,
    max_context_size: int,
    negatives_per_instance: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Reproduce generic foundation negative-chunk contexts as row indices."""
    y = np.asarray(y)
    possible_targets = np.asarray(possible_targets)
    y_class = y if y.ndim == 1 else y[:, class_idx]
    possible_class = possible_targets if possible_targets.ndim == 1 else possible_targets[:, class_idx]
    if y_class.shape != possible_class.shape:
        raise ValueError(f"Generic context target/mask shape mismatch: class_idx={class_idx}, labels={y_class.shape}, possible={possible_class.shape}.")
    mask = possible_class > 0.5
    if not np.any(mask):
        raise ValueError(f"Class index {class_idx} has 0 candidate samples within bounds. Cannot build context.")
    positives = np.flatnonzero(mask & (y_class == 1))
    negatives = np.flatnonzero(mask & (y_class == 0))
    if len(positives) == 0:
        raise ValueError(f"Class index {class_idx} has 0 positive samples within bounds in training split. Cannot build context.")
    if len(negatives) and negatives_per_instance <= 0:
        raise ValueError(f"Generic context negatives_per_instance must be positive when negatives exist, got {negatives_per_instance}.")
    chunks = [negatives[start : start + negatives_per_instance] for start in range(0, len(negatives), negatives_per_instance)] if len(negatives) else []
    if not chunks:
        chunks = [np.empty(0, dtype=np.int64)]
    contexts = []
    for instance, negative_chunk in enumerate(chunks):
        if len(positives) >= max_context_size:
            selected_pos = positives[:max_context_size]
            selected_neg = np.empty(0, dtype=np.int64)
        else:
            selected_pos = positives
            selected_neg = negative_chunk[: max_context_size - len(positives)]
        indices = np.concatenate([selected_pos, selected_neg])
        if len(indices) > 1:
            indices = indices[np.random.RandomState(seed + instance).permutation(len(indices))]
        labels = y_class[indices].astype(np.int64)
        contexts.append({
            "indices": indices,
            "y": labels,
            "n_positive": int((labels == 1).sum()),
            "n_negative": int((labels == 0).sum()),
            "n_population_positive": len(positives),
            "n_population_negative": len(negatives),
        })
    return contexts


def fit_and_evaluate_ensemble(
    backend: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pt_train: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    pt_val: Optional[np.ndarray],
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
    X_train_predict: Optional[np.ndarray] = None,
    backend_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
) -> Tuple[dict, dict]:
    """Fit an ensemble of classifiers on chunks of negatives and average predictions.

    Args:
        X_train: Features used to build the training context (e.g. stacked samples).
        X_train_predict: Optional separate features for predicting on the train split.
            If None, defaults to X_train. Useful when training context differs from
            inference features (e.g. training on both true and predicted fingerprints
            but inferring only on predicted fingerprints).

    NOTE: ``save_dir`` and ``balance_ratio`` are kept for API compatibility but are
    unused in ensemble mode (fitted estimators are not persisted and balancing is
    replaced by chunking).
    """
    allowed_eval_roles = {"train", "val", "test"}
    if not eval_splits or len(eval_splits) != len(set(eval_splits)) or not set(eval_splits) <= allowed_eval_roles:
        raise ValueError(f"Invalid ensemble eval_splits={eval_splits!r}; expected unique roles from {sorted(allowed_eval_roles)}.")
    if "val" in eval_splits and (X_val is None or y_val is None or pt_val is None):
        raise ValueError("Validation evaluation was requested but X_val/y_val/pt_val is absent.")
    contexts = build_generic_ensemble_context_indices(
        y_train, pt_train, class_idx, max_context_size, negatives_per_instance, seed
    )
    n_pos = contexts[0]["n_population_positive"]
    n_neg_total = contexts[0]["n_population_negative"]
    n_chunks = len(contexts)
    if n_neg_total == 0:
        logger.warning(
            f"[{class_name}] No negatives found. Falling back to single instance with only positives."
        )

    instance_dir = ensemble_predictions_dir / _get_safe_cname(class_name)
    instance_dir.mkdir(parents=True, exist_ok=True)

    # Create classifier once and reuse across chunks to avoid reloading model weights
    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(
            **_build_tabpfn_constructor_kwargs(device, checkpoint_path, backend_kwargs)
        )
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(kv_cache=True, device=device, model_path=checkpoint_path)
        # Monkey-patch _load_model so the checkpoint is only loaded on the first fit()
        clf._load_model = _LoadModelOnce(clf, clf._load_model)
    elif backend == "tabfm":
        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend

        model = tabfm_backend.load(checkpoint_path=checkpoint_path)
        if hasattr(model, "to"):
            model = model.to(device)
        bk = backend_kwargs or {}
        clf = _TabFMWrapper(TabFMClassifier(model=model, **bk))
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn', 'tabicl', or 'tabfm'.")

    # Loop deterministic indexed contexts shared with artifact replay.
    for i, context in enumerate(tqdm(contexts, desc=f"[{class_name}] ensemble instances")):
        if n_pos >= max_context_size:
            logger.warning(
                f"[{class_name}] Positives ({n_pos}) exceed max_context_size ({max_context_size}). "
                f"Truncating positives for instance {i}."
            )
        X_ctx = X_train[context["indices"]]
        y_ctx = context["y"]
        n_neg_context = context["n_negative"]

        logger.info(
            f"[{class_name}] Fitting instance {i+1}/{n_chunks} on context size {len(X_ctx)} "
            f"({n_pos} pos, {n_neg_context} neg)"
        )

        try:
            clf.fit(X_ctx, y_ctx)
        except RuntimeError as exc:
            logger.error(
                f"[{class_name}] RuntimeError during fit of instance {i}: {exc}. Skipping chunk."
            )
            _cleanup_cuda_after_runtime_error()
            continue

        # Predict only on eval_splits
        X_train_infer = X_train if X_train_predict is None else X_train_predict
        all_splits = {
            "train": (X_train_infer, y_train, pt_train),
            "val": (X_val, y_val, pt_val),
            "test": (X_test, y_test, pt_test),
        }
        splits = {k: v for k, v in all_splits.items() if k in eval_splits}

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
            _cleanup_cuda_after_runtime_error()
            continue

        for split_name, probs in instance_probs.items():
            np.save(str(instance_dir / f"instance_{i:04d}_{split_name}.npy"), probs)

        # Release VRAM between instances
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Average predictions only over eval_splits
    X_train_infer = X_train if X_train_predict is None else X_train_predict
    all_splits = {
        "train": (X_train_infer, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }
    averaged_predictions: Dict[str, np.ndarray] = {}

    for split_name in eval_splits:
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

    # Build predictions dict and compute metrics only for eval_splits
    predictions: Dict[str, dict] = {}
    metrics: Dict[str, dict] = {}

    for split_name in eval_splits:
        X_split, y_split, pt_split = all_splits[split_name]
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

        if mask.sum() > 0:
            m = _compute_split_metrics(y_c[mask], probs[mask], threshold)
            if m is not None:
                metrics[split_name] = m
        else:
            logger.info(
                f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
            )

    # Report context size of the first instance as representative.
    first_context = contexts[0]
    ctx_size = len(first_context["indices"])
    ctx_neg = first_context["n_negative"]

    result = {
        **metrics,
        "context_size": ctx_size,
        "context_pos": n_pos,
        "context_neg": ctx_neg,
        "n_instances": n_chunks,
        "insufficient_data": False,
    }
    return result, predictions


def _select_hard_negatives(
    distance_vectors: np.ndarray,
    y_cand: np.ndarray,
    hard_negative_cap_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select hard negatives based on cosine distance to nearest positive.

    For each negative sample, compute its cosine similarity to all positive
    samples and take the maximum (nearest positive). Negatives are ranked by
    this score; the top ``min(n_pos * hard_negative_cap_ratio, n_neg)`` are
    returned as hard negatives.

    Args:
        distance_vectors: Feature vectors of shape (n_candidates, n_features)
            used for distance computation.
        y_cand: Binary labels of shape (n_candidates,). 1 = positive, 0 = negative.
        hard_negative_cap_ratio: Max hard negatives as a multiple of n_pos.

    Returns:
        hard_neg_mask: Boolean mask of length n_candidates over the candidate set.
        easy_neg_mask: Boolean mask of length n_candidates over the candidate set.
    """
    pos_mask = y_cand == 1
    neg_mask = y_cand == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    if n_neg == 0 or n_pos == 0:
        return np.zeros(len(y_cand), dtype=bool), neg_mask.copy()

    # Normalize in-place to avoid extra copies
    norms = np.linalg.norm(distance_vectors, axis=1, keepdims=True) + 1e-10
    np.divide(distance_vectors, norms, out=distance_vectors)

    # Chunked computation to avoid huge intermediate matrices
    chunk_size = 10000
    nearest_sim = np.empty(n_neg, dtype=np.float32)
    neg_indices = np.where(neg_mask)[0]
    pos_indices = np.where(pos_mask)[0]

    for i in range(0, n_neg, chunk_size):
        chunk_neg_idx = neg_indices[i : i + chunk_size]
        chunk = distance_vectors[chunk_neg_idx]
        sim = chunk @ distance_vectors[pos_indices].T  # (chunk_size, n_pos)
        nearest_sim[i : i + chunk_size] = sim.max(axis=1)

    # Rank negatives by closeness to positives (highest similarity = hardest)
    sorted_neg_indices = neg_indices[np.argsort(-nearest_sim)]

    n_hard = min(int(n_pos * hard_negative_cap_ratio), n_neg)

    hard_neg_set = set(sorted_neg_indices[:n_hard])
    hard_neg_mask = np.array([i in hard_neg_set for i in range(len(y_cand))], dtype=bool)
    easy_neg_mask = neg_mask & ~hard_neg_mask

    return hard_neg_mask, easy_neg_mask


def fit_and_evaluate_hard_negative_ensemble(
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
    hard_negative_mode: Optional[str] = None,
    X_train_ground_truth: Optional[np.ndarray] = None,
    hard_negative_cap_ratio: float = 5.0,
    backend_kwargs: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
) -> Tuple[dict, dict]:
    """Fit an ensemble with hard negative mining without persisting estimators.

    Each instance receives:
      - All positive samples
      - All hard negatives (capped at ``hard_negative_cap_ratio * n_pos``)
      - A chunk of easy negatives (if space remains within ``max_context_size``)

    If ``hard_negative_mode`` is None, falls back to the standard ensemble
    behaviour (no hard-negative prioritisation).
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

    cand_mask = pt_c > 0.5
    cand_idx = np.where(cand_mask)[0]
    y_cand = y_c[cand_mask]

    if len(y_cand) == 0:
        raise ValueError(
            f"Class index {class_idx} has 0 candidate samples within bounds. "
            f"Cannot build context."
        )

    pos_mask_cand = y_cand == 1
    neg_mask_cand = y_cand == 0
    n_pos = int(pos_mask_cand.sum())
    n_neg = int(neg_mask_cand.sum())

    if n_pos == 0:
        raise ValueError(
            f"Class index {class_idx} has 0 positive samples within bounds in training split. "
            f"Cannot build context."
        )

    pos_idx = cand_idx[pos_mask_cand]
    neg_idx = cand_idx[neg_mask_cand]

    # Hard negative selection
    hard_neg_idx = np.array([], dtype=cand_idx.dtype)
    easy_neg_idx = neg_idx.copy()
    n_hard = 0

    if hard_negative_mode is not None and n_neg > 0:
        if hard_negative_mode == "predicted":
            dist_vecs = X_train[cand_idx].copy()
        elif hard_negative_mode == "ground_truth":
            if X_train_ground_truth is None:
                raise ValueError(
                    f"hard_negative_mode='ground_truth' but X_train_ground_truth is None. "
                    f"Ground truth vectors must be provided for this mode."
                )
            dist_vecs = X_train_ground_truth[cand_idx].copy()
        else:
            raise ValueError(
                f"Unknown hard_negative_mode: {hard_negative_mode}. "
                f"Must be 'predicted' or 'ground_truth'."
            )

        hard_neg_mask, easy_neg_mask = _select_hard_negatives(
            dist_vecs, y_cand, hard_negative_cap_ratio
        )
        hard_neg_idx = cand_idx[hard_neg_mask]
        easy_neg_idx = cand_idx[easy_neg_mask]
        n_hard = len(hard_neg_idx)
        del dist_vecs

    # Determine how many easy negatives fit per instance
    if n_pos >= max_context_size:
        logger.warning(
            f"[{class_name}] Positives ({n_pos}) exceed max_context_size ({max_context_size}). "
            f"Truncating positives; no negatives will be included."
        )
        n_hard = 0
        hard_neg_idx = hard_neg_idx[:0]
        max_easy = 0
    else:
        room_after_pos = max_context_size - n_pos
        if n_hard > room_after_pos:
            logger.warning(
                f"[{class_name}] Hard negatives ({n_hard}) + positives ({n_pos}) "
                f"exceed max_context_size ({max_context_size}). Truncating hard negatives."
            )
            n_hard = room_after_pos
            hard_neg_idx = hard_neg_idx[:room_after_pos]
        max_easy = max_context_size - n_pos - n_hard

    n_easy_total = len(easy_neg_idx)

    if n_easy_total == 0 and n_hard == 0:
        logger.warning(
            f"[{class_name}] No negatives found. Falling back to single instance with only positives."
        )
        n_chunks = 1
        chunks_idx = [np.array([], dtype=cand_idx.dtype)]
    else:
        # Build chunks: each chunk is hard negatives + a slice of easy negatives
        n_per_chunk = min(negatives_per_instance, max_easy) if max_easy > 0 else 0
        if n_easy_total == 0:
            n_chunks = 1
            chunks_idx = [hard_neg_idx]
        elif n_per_chunk <= 0:
            # Only hard negatives fit
            n_chunks = 1
            chunks_idx = [hard_neg_idx]
        else:
            n_chunks = math.ceil(n_easy_total / n_per_chunk)
            chunks_idx = []
            for i in range(n_chunks):
                start = i * n_per_chunk
                end = min(start + n_per_chunk, n_easy_total)
                chunks_idx.append(np.concatenate([hard_neg_idx, easy_neg_idx[start:end]]))

    instance_dir = ensemble_predictions_dir / _get_safe_cname(class_name)
    instance_dir.mkdir(parents=True, exist_ok=True)

    # Create classifier once and reuse across chunks to avoid reloading model weights
    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        clf = TabPFNClassifier(
            **_build_tabpfn_constructor_kwargs(device, checkpoint_path, backend_kwargs)
        )
    elif backend == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(kv_cache=True, device=device, model_path=checkpoint_path)
        # Monkey-patch _load_model so the checkpoint is only loaded on the first fit()
        clf._load_model = _LoadModelOnce(clf, clf._load_model)
    elif backend == "tabfm":
        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend

        model = tabfm_backend.load(checkpoint_path=checkpoint_path)
        if hasattr(model, "to"):
            model = model.to(device)
        bk = backend_kwargs or {}
        clf = _TabFMWrapper(TabFMClassifier(model=model, **bk))
    else:
        raise ValueError(f"Unknown backend: {backend}. Must be 'tabpfn', 'tabicl', or 'tabfm'.")

    # Loop chunks
    for i, chunk_idx in enumerate(tqdm(chunks_idx, desc=f"[{class_name}] ensemble instances")):
        rng = np.random.RandomState(seed + i)

        if n_pos >= max_context_size:
            ctx_idx = pos_idx[:max_context_size]
            X_ctx = X_train[ctx_idx]
            y_ctx = np.ones(len(ctx_idx), dtype=np.int64)
        else:
            ctx_idx = np.concatenate([pos_idx, chunk_idx])
            shuffle_idx = None
            if len(ctx_idx) > 1:
                shuffle_idx = rng.permutation(len(ctx_idx))
                ctx_idx = ctx_idx[shuffle_idx]
            X_ctx = X_train[ctx_idx]
            y_ctx = np.concatenate([
                np.ones(n_pos, dtype=np.int64),
                np.zeros(len(chunk_idx), dtype=np.int64)
            ])
            if shuffle_idx is not None:
                y_ctx = y_ctx[shuffle_idx]

        logger.info(
            f"[{class_name}] Fitting instance {i+1}/{n_chunks} on context size {len(X_ctx)} "
            f"({n_pos} pos, {len(chunk_idx)} neg, {n_hard} hard)"
        )

        try:
            clf.fit(X_ctx, y_ctx)
        except RuntimeError as exc:
            logger.error(
                f"[{class_name}] RuntimeError during fit of instance {i}: {exc}. Skipping chunk."
            )
            _cleanup_cuda_after_runtime_error()
            continue

        # Predict only on eval_splits
        all_splits = {
            "train": (X_train, y_train, pt_train),
            "val": (X_val, y_val, pt_val),
            "test": (X_test, y_test, pt_test),
        }
        splits = {k: v for k, v in all_splits.items() if k in eval_splits}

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
            _cleanup_cuda_after_runtime_error()
            continue

        for split_name, probs in instance_probs.items():
            np.save(str(instance_dir / f"instance_{i:04d}_{split_name}.npy"), probs)

        # Release VRAM between instances
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Average predictions only over eval_splits
    all_splits = {
        "train": (X_train, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }
    averaged_predictions: Dict[str, np.ndarray] = {}

    for split_name in eval_splits:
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

    # Build predictions dict and compute metrics only for eval_splits
    predictions: Dict[str, dict] = {}
    metrics: Dict[str, dict] = {}

    for split_name in eval_splits:
        X_split, y_split, pt_split = all_splits[split_name]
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

        if mask.sum() > 0:
            m = _compute_split_metrics(y_c[mask], probs[mask], threshold)
            if m is not None:
                metrics[split_name] = m
        else:
            logger.info(
                f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
            )

    first_chunk_neg = len(chunks_idx[0]) if chunks_idx else 0
    if n_pos >= max_context_size:
        ctx_size = max_context_size
        ctx_neg = 0
        ctx_hard = 0
    else:
        ctx_size = n_pos + min(first_chunk_neg, max_context_size - n_pos)
        ctx_neg = min(first_chunk_neg, max_context_size - n_pos)
        ctx_hard = min(n_hard, ctx_neg)

    result = {
        **metrics,
        "context_size": ctx_size,
        "context_pos": n_pos,
        "context_neg": ctx_neg,
        "context_hard_neg": ctx_hard,
        "n_instances": n_chunks,
        "insufficient_data": False,
        "hard_negative_mode": hard_negative_mode,
    }
    return result, predictions


def load_ground_truth_vectors(
    annotation_dir: Path,
    split: str,
    annotation_type: str,
    spectrum_ids: np.ndarray,
) -> np.ndarray:
    """Load ground-truth annotation vectors aligned to ``spectrum_ids``.

    Args:
        annotation_dir: Directory containing ``{split}.parquet`` files.
        split: Data split name (e.g. ``train``).
        annotation_type: Annotation type (e.g. ``fingerprint``,
            ``chemberta-v2``).
        spectrum_ids: Array of spectrum IDs in the desired order.

    Returns:
        Numpy array of shape ``(len(spectrum_ids), n_features)``.
    """
    from src.data.mol_annotation import annotation_column_name

    parquet_path = annotation_dir / f"{split}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Annotation parquet not found: {parquet_path}"
        )

    ann_col = annotation_column_name(annotation_type)
    df = pl.read_parquet(parquet_path)

    if ann_col not in df.columns:
        raise ValueError(
            f"Ground truth column '{ann_col}' not found in {parquet_path}. "
            f"Available columns: {df.columns}"
        )

    ids_df = pl.DataFrame({"spectrum_id": spectrum_ids})
    joined = ids_df.join(
        df.select(["spectrum_id", ann_col]), on="spectrum_id", how="left"
    )

    null_count = joined[ann_col].is_null().sum()
    if null_count > 0:
        raise ValueError(
            f"Ground truth column '{ann_col}' has {null_count} null values "
            f"after joining on spectrum_id for {split} split."
        )

    raw_arr = joined[ann_col].to_numpy()

    # Polars Array columns yield 2-D numpy arrays directly.
    # Polars List columns yield an object array of 1-D arrays; stack them.
    if raw_arr.ndim == 1 and raw_arr.dtype == object:
        try:
            arr = np.stack(raw_arr.tolist()).astype(np.float32)
        except ValueError as exc:
            raise ValueError(
                f"Could not stack ground truth vectors from column '{ann_col}' "
                f"into a 2-D array. First element type: {type(raw_arr[0])}, "
                f"shape attempt failed: {exc}"
            ) from exc
    else:
        arr = raw_arr.astype(np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)

    return arr


def fit_tab_classifiers(
    checkpoint_path: Path,
    data_config_path: Path,
    fitted_classifiers_dir: Path,
    target_classes: Optional[List[str]],
    backend: str,
    device: str,
    batch_size: int,
    predict_batch_size: int,
    max_context_size: int,
    balance_ratio: float,
    negatives_per_instance: int,
    neg_ensemble_seed: int,
    embedding_source: str,
    targets_dir_override: Optional[Path] = None,
    ensemble_predictions_dir: Optional[Path] = None,
    backend_kwargs: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Fit TabPFN/TabICL/TabFM classifiers for target classes using a pretrained encoder.

    Loads the model from ``checkpoint_path``, extracts embeddings from the
    train/val/test LMDB splits described by ``data_config_path``, and fits
    (optionally ensemble) classifiers for each class. Fitted estimators are not
    persisted; ``fitted_classifiers_dir`` remains a compatibility argument.

    Returns the list of class names that were fitted.
    """
    import yaml

    with open(data_config_path, "r") as fh:
        raw_config = yaml.safe_load(fh)

    if raw_config is None:
        raise ValueError(f"data_config '{data_config_path}' is empty.")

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

    lmdb_tokens_dir = _resolve_tokens_dir(lmdb_dir, data_config_dict)
    split_dir = _resolve_split_dir(lmdb_tokens_dir, data_config_dict)

    ckpt_configs = load_configs_from_checkpoint(checkpoint_path)
    resolved_artifact = resolve_checkpoint_source(checkpoint_path)
    training_kwargs = ckpt_configs.get("training_config", {})
    train_annotation = training_kwargs.get("train_annotation")

    if train_annotation is None:
        annotations_to_generate = data_config_dict.get("annotations_to_generate", ["all_classes"])
        train_annotation = annotations_to_generate[0] if annotations_to_generate else "all_classes"
        logger.info(
            f"train_annotation not found in checkpoint config; falling back to "
            f"data_config.annotations_to_generate[0]='{train_annotation}'"
        )

    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    annotation_dir = _resolve_targets_dir(
        split_dir,
        expected_ann_col,
        data_config=ckpt_configs["data_config"],
        target_annotation=target_annotation,
        targets_dir_override=targets_dir_override,
    )
    logger.info(f"Using LMDB tokens: {lmdb_tokens_dir}")
    logger.info(f"Using split dir: {split_dir}")
    logger.info(f"Using annotations: {annotation_dir}")

    logger.info("Loading model from checkpoint...")
    model, model_type, checkpoint_target_names, bounds, extract_fn, embed_dim = load_model(
        checkpoint_path, device, embedding_source
    )
    logger.info(
        f"Loaded {model_type} checkpoint. Embedding source='{embedding_source}', "
        f"embedding_dim={embed_dim}."
    )

    if target_classes is not None:
        target_names = target_classes
        if expected_ann_col == "mol_annotation_all_classes":
            invalid = [c for c in target_names if c not in FLAT_CLASSES]
            if invalid:
                raise ValueError(
                    f"Invalid target classes not found in FLAT_CLASSES: {invalid}. "
                    f"Available classes: {FLAT_CLASSES}"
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
            f"Using annotation-derived names for fitting."
        )

    logger.info(f"Target classes ({len(target_names)}): {target_names}")

    # Reconstruct the token data config (FinetuneDataConfig for finetuned
    # checkpoints, EncoderPretrainDataConfig for pretrain checkpoints) so we
    # can pass it to LMDBTokenDataset / get_tokens_batch downstream.
    token_data_config = _build_data_config_for_lmdb(
        ckpt_configs["data_config"],
        artifact_stage=resolved_artifact.stage,
    )

    # Resolve split directory (contains LMDBs)
    split_dir = _resolve_split_dir(lmdb_tokens_dir, ckpt_configs["data_config"])
    logger.info(f"Using split directory: {split_dir}")

    logger.info("Extracting embeddings...")
    embeddings = {}
    for split in ("train", "val", "test"):
        logger.info(f"  Processing {split}...")
        X, y, pt, ids = extract_embeddings(
            extract_fn,
            split_dir,
            annotation_dir,
            split,
            target_names,
            batch_size,
            device,
            annotation_type=target_annotation,
            data_config=token_data_config,
        )
        embeddings[split] = (X, y, pt)
        logger.info(f"  {split}: X={X.shape}, y={y.shape}, pt={pt.shape}, ids={ids.shape}")

    X_train, y_train, pt_train = embeddings["train"]
    X_val, y_val, pt_val = embeddings["val"]
    X_test, y_test, pt_test = embeddings["test"]

    if ensemble_predictions_dir is None:
        ensemble_predictions_dir = fitted_classifiers_dir.parent / "ensemble_instances"
    ensemble_predictions_dir.mkdir(parents=True, exist_ok=True)

    fitted_classes: List[str] = []

    for class_idx, class_name in tqdm(
        enumerate(target_names),
        total=len(target_names),
        desc=f"Fitting {backend} classes",
    ):
        logger.info(
            f"Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )
        try:
            metrics, predictions = fit_and_evaluate_ensemble(
                backend=backend,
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
                threshold=0.5,
                save_dir=fitted_classifiers_dir,
                max_context_size=max_context_size,
                negatives_per_instance=negatives_per_instance,
                balance_ratio=balance_ratio,
                seed=neg_ensemble_seed,
                device=device,
                eval_splits=["val", "test"],
                predict_batch_size=predict_batch_size,
                ensemble_predictions_dir=ensemble_predictions_dir,
                backend_kwargs=backend_kwargs,
            )
            fitted_classes.append(class_name)
            ctx_info = (
                f"Context: {metrics['context_size']} "
                f"({metrics['context_pos']} pos, {metrics['context_neg']} neg)"
            )
            if metrics.get("n_instances") is not None:
                ctx_info += f" | Instances: {metrics['n_instances']}"
            logger.info(f"[{class_name}] Done. {ctx_info}")
        except (ValueError, RuntimeError) as exc:
            logger.warning(f"[{class_name}] Skipped: {exc}")

    logger.info(f"Fitted classifiers for {len(fitted_classes)}/{len(target_names)} classes.")
    return fitted_classes
