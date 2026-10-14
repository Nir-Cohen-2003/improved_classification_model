import argparse
import copy
import hashlib
import logging
import os
import pickle
import shutil
import tempfile

import torch

logger = logging.getLogger(__name__)

# Enable full fp32 matmul precision for numerical stability.
# "highest" avoids TF32 precision loss in the flex_attention softmax backward
# pass, which can produce Inf/NaN gradients with the Triton Flex kernel.
try:
    torch.set_float32_matmul_precision("medium")
except Exception as e:
    # older PyTorch / unsupported backends will raise
    logger.warning(f"Failed to set float32 matmul precision: {e}")
import csv
import json
from dataclasses import fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union, cast

import lightning as ptl
from tqdm import tqdm
import numpy as np
import polars as pl
import torch.nn as nn
import torchmetrics as tm
from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger

from ..configs import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    HeadPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    PretrainHeadConfig,
    PretrainHeadTrainingConfig,
)
from .muon import build_muon_optimizer
from ..data.head_pretrain_data import (
    HeadPretrainDataset,
    load_smiles_and_labels_from_file,
)
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..data.mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
)
from ..threshold_calibration import calibrate_threshold
from .mlp_threshold import (
    calibrate_mlp_prediction_artifacts,
    canonical_mlp_metrics_from_artifacts,
    pool_mlp_prediction_artifacts,
)
from ..model.classifier_backends import (
    BACKEND_REGISTRY,
    ClassifierBackend,
    create_classifier_backend,
)
from ..data.token_dataloader import TokenBatch
from ..model.head_pretrain_mlp import HeadPretrainMLP
from ..model.simple_token_classifier import SimpleTokenClassifier
from ..model.stage1_model import SpectralTokenRegressor
from ..configs.validation import (
    FINETUNE_ENCODER_LOADING_MODES,
    validate_config_compatibility,
    validate_finetune_data_config_against_checkpoint,
    validate_list_exclude_cv_training_contract,
    validate_stage1_target_contract,
)
from ..data.run_dir_manager import resolve_requested_split_dir
from ..data.split_manifest import read_and_validate as validate_split_manifest
from .cv_artifacts import sha256_file
from .head_pretrain_module import HeadPretrainLitModule
from .losses import AsymmetricLoss
from .stage1_module import (
    EmbeddingCosineLoss,
    EmbeddingMSECosineLoss,
    Stage1LitModule,
)

try:
    from torch._inductor.exc import InductorError
except Exception:
    InductorError = Exception  # type: ignore[misc,assignment]


def _stage1_artifact_metadata(
    model_cfg: PretrainEncoderConfig,
    training_cfg: PretrainEncoderTrainingConfig,
    target_dim: Any,
    metadata_path: Path,
) -> dict[str, Any]:
    """Publish the physical Stage 1 head width resolved during model construction."""
    resolved_model = {
        "encoder_architecture": _dataclass_to_dict(model_cfg.architecture),
        "mask_logic": model_cfg.mask_logic,
        "use_collision_energy": model_cfg.use_collision_energy,
    }
    annotation = training_cfg.train_annotation
    is_single_representation = (
        isinstance(target_dim, int)
        and not training_cfg.multi_target
        and annotation in ("fingerprint", *EMBEDDING_DIMS)
    )
    head = None
    if is_single_representation:
        head = {
            "target_kind": "FINGERPRINT" if annotation == "fingerprint" else "EMBEDDING",
            "single_target": True,
            "head_config": _dataclass_to_dict(model_cfg.fingerprint_head),
            "output_dim": target_dim,
            "source_stage": "pretrain",
            "source_path": str(metadata_path),
        }
        if annotation != "fingerprint":
            head["target_name"] = annotation
    return {
        "schema_version": 1,
        "stage": "pretrain",
        "resolved_model": resolved_model,
        "pretrained_head": head,
    }


def _stage3_artifact_metadata(
    model_cfg: FinetuneModelConfig,
    training_cfg: FinetuneTrainingConfig,
    resolved_checkpoint: Any,
) -> dict[str, Any]:
    """Build self-describing Stage 3 metadata from the effective model."""
    if resolved_checkpoint is not None:
        resolved_model = resolved_checkpoint.resolved_model
        source = {
            "path": str(resolved_checkpoint.checkpoint_path),
            "checkpoint": str(resolved_checkpoint.checkpoint_path),
            "metadata_path": str(resolved_checkpoint.metadata_path),
            "metadata": str(resolved_checkpoint.metadata_path),
            "stage": resolved_checkpoint.stage,
            "checkpoint_sha256": getattr(resolved_checkpoint, "checkpoint_sha256", None),
            "metadata_sha256": getattr(resolved_checkpoint, "metadata_sha256", None),
        }
    else:
        resolved_model = {
            "encoder_architecture": _dataclass_to_dict(model_cfg.encoder_architecture),
            "mask_logic": model_cfg.mask_logic,
            "use_collision_energy": model_cfg.use_collision_energy,
        }
        source = None
    return {
        "schema_version": 1,
        "stage": "finetune",
        "load_mode": training_cfg.load_mode,
        "checkpoint": source,
        "resolved_model": resolved_model,
        "embedding_fidelity": (
            {
                "fraction": model_cfg.classifier.ablation_ground_truth_embedding_fraction,
                "representation": "head_output",
                "target": resolved_checkpoint.head_provenance["target_name"],
                "target_dimension": resolved_checkpoint.head_provenance["output_dim"],
                "pooling": "mean",
                "mix_order": "molecule_mean_before_mix",
            }
            if model_cfg.classifier.ablation_ground_truth_embedding_fraction is not None
            and resolved_checkpoint is not None
            else None
        ),
    }


def _write_experiment_attempt_marker(log_dir: Path, training_cfg: Any) -> None:
    """Write the runner provenance marker before training artifacts appear."""
    attempt_id = os.environ.get("EXPERIMENT_ATTEMPT_ID")
    if not attempt_id:
        return
    marker = {
        "attempt_id": attempt_id,
        "phase": os.environ.get("EXPERIMENT_PHASE"),
        "phase_digest": os.environ.get("EXPERIMENT_PHASE_DIGEST"),
        "semantic_identity": os.environ.get("EXPERIMENT_SEMANTIC_IDENTITY"),
        "random_seed": training_cfg.random_seed,
        "upstream_checkpoint": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT"),
        "upstream_checkpoint_sha256": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256"),
    }
    (log_dir / "experiment_attempt.json").write_text(json.dumps(marker, indent=2) + "\n")


def _create_csv_logger(save_dir: str, log_name: str) -> CSVLogger:
    if "CUSTOM_LOG_VERSION" in os.environ:
        requested_version = os.environ["CUSTOM_LOG_VERSION"]
        raise ValueError(
            "CUSTOM_LOG_VERSION is unsupported; got "
            f"{requested_version!r}. Unset it to let Lightning allocate an automatic version_N log directory."
        )
    return CSVLogger(save_dir=save_dir, name=log_name)


def _gather_test_step_outputs(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gather all test prediction rows before the single artifact write."""
    distributed = torch.distributed
    if not (distributed.is_available() and distributed.is_initialized()):
        return outputs

    gathered: list[list[dict[str, Any]] | None] = [None] * distributed.get_world_size()
    distributed.all_gather_object(gathered, outputs)
    return [output for rank_outputs in gathered for output in (rank_outputs or [])]


def _canonical_mlp_split_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    possible_targets: torch.Tensor,
    target_names: list[str],
    threshold: float,
) -> dict[str, dict]:
    """Return canonical metrics for all classes in a single train/val/test split."""
    if logits.ndim != 2 or labels.ndim != 2 or possible_targets.ndim != 2:
        raise ValueError(
            "MLP canonical metric inputs must be 2-D: "
            f"logits={tuple(logits.shape)}, labels={tuple(labels.shape)}, "
            f"possible_targets={tuple(possible_targets.shape)}."
        )
    if logits.shape != labels.shape or logits.shape != possible_targets.shape or logits.shape[1] != len(target_names):
        raise ValueError(
            "MLP canonical metric class alignment failed: "
            f"logits={tuple(logits.shape)}, labels={tuple(labels.shape)}, "
            f"possible_targets={tuple(possible_targets.shape)}, target_count={len(target_names)}."
        )
    from ..common_tabpfn import independent_binary_metrics

    probs = torch.sigmoid(logits).numpy()
    y = labels.numpy()
    valid = possible_targets.bool().numpy()
    return {
        class_name: independent_binary_metrics(y[:, class_idx], probs[:, class_idx], valid[:, class_idx], threshold)
        for class_idx, class_name in enumerate(target_names)
    }


def _write_canonical_mlp_metrics(
    log_dir: Path,
    split_metrics: dict[str, dict[str, dict]],
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> None:
    """Publish the canonical independent-binary MLP metric artifacts."""
    expected_splits = splits
    missing = [split for split in expected_splits if split not in split_metrics]
    if missing:
        raise RuntimeError(
            f"MLP canonical metrics are missing required splits {missing}; "
            f"collected={sorted(split_metrics)}."
        )
    per_class = {}
    for class_name, metrics in split_metrics["train"].items():
        missing_class_splits = [split for split in expected_splits if class_name not in split_metrics[split]]
        if missing_class_splits:
            raise RuntimeError(
                f"MLP canonical metrics are missing class {class_name!r} in splits {missing_class_splits}; "
                f"available_classes={ {split: sorted(split_metrics[split]) for split in expected_splits} }."
            )
        per_class[class_name] = {split: split_metrics[split][class_name] for split in expected_splits}
    aggregate = {"per_class": per_class, "macro": {}}
    for split in expected_splits:
        macro = {}
        for key in ("precision", "recall", "f1", "specificity", "auroc", "pr_auc", "log_loss"):
            values = [per_class[class_name][split][key] for class_name in per_class if per_class[class_name][split][key] is not None]
            macro[key] = float(np.mean(values)) if values else None
        aggregate["macro"][split] = macro
    log_dir.mkdir(parents=True, exist_ok=True)
    # Stage the complete pair before removing the previous pair.  The final
    # paths are never written directly, so a failed serialization cannot leave
    # a partially-written report.  Startup cleanup removes the old pair before
    # this function is reached in a finetune run; the replacement cleanup below
    # also makes direct calls stale-safe.
    staging_dir = Path(tempfile.mkdtemp(prefix=".mlp-metrics-", dir=log_dir))
    per_class_path = log_dir / "per_class_metrics.json"
    aggregate_path = log_dir / "aggregate_metrics.json"
    try:
        (staging_dir / per_class_path.name).write_text(json.dumps(per_class, indent=2))
        (staging_dir / aggregate_path.name).write_text(json.dumps(aggregate, indent=2))
        # Remove both old paths before either new path is published.  If the
        # process is interrupted during publication, consumers see at most one
        # canonical file, never an old/new pair that looks complete.
        for path in (per_class_path, aggregate_path):
            if path.exists():
                if not path.is_file():
                    raise ValueError(f"Expected canonical metric path to be a file or absent, got {path}.")
                path.unlink()
        try:
            os.replace(staging_dir / per_class_path.name, per_class_path)
            os.replace(staging_dir / aggregate_path.name, aggregate_path)
        except Exception:
            # A failed publication must not leave a pair that downstream code
            # could mistake for a completed run.
            for path in (per_class_path, aggregate_path):
                if path.is_file() or path.is_symlink():
                    path.unlink()
            raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _clean_legacy_mlp_metric_artifacts(log_dir: Path) -> None:
    """Remove stale artifacts from the MLP finetuning metric contract."""
    for name in (
        "final_metrics.json",
        "final_test_metrics.json",
        "per_class_metrics.json",
        "aggregate_metrics.json",
    ):
        path = log_dir / name
        if path.exists():
            if not path.is_file():
                raise ValueError(f"Expected legacy metric path to be a file or absent, got {path}.")
            path.unlink()
    per_class_dir = log_dir / "per_class_metrics"
    if per_class_dir.exists():
        if not per_class_dir.is_dir():
            raise ValueError(f"Expected legacy per-class metric path to be a directory or absent, got {per_class_dir}.")
        shutil.rmtree(per_class_dir)
    for staging_path in log_dir.glob(".mlp-metrics-*"):
        if staging_path.is_dir():
            shutil.rmtree(staging_path)
        else:
            raise ValueError(f"Expected MLP metric staging path to be a directory or absent, got {staging_path}.")


def _clean_mlp_artifacts_before_fit(
    trainer: ptl.Trainer, log_dir: Path, *, list_exclusion: bool = False
) -> None:
    """Clean stale metric/publication artifacts once before a new fit."""
    if trainer.strategy.is_global_zero:
        _clean_legacy_mlp_metric_artifacts(log_dir)
        if list_exclusion:
            for name in ("val_predictions.parquet", "threshold_calibration.json"):
                (log_dir / name).unlink(missing_ok=True)
    trainer.strategy.barrier("mlp_legacy_metric_artifact_cleanup")


def _publish_calibrated_mlp_artifacts(
    trainer: ptl.Trainer,
    log_dir: Path,
    beta: float,
    *,
    annotation_dir: Path | None = None,
    outputs_are_spectrum_level: bool = True,
    prediction_threshold: float = 0.5,
) -> None:
    """Pool (when needed), calibrate and publish MLP artifacts on global zero."""
    error: str | None = None
    if trainer.strategy.is_global_zero:
        try:
            if outputs_are_spectrum_level:
                if annotation_dir is None:
                    raise ValueError(
                        "Spectrum-level MLP publication requires annotation_dir for "
                        "spectrum_id-to-mol_label pooling."
                    )
                pool_mlp_prediction_artifacts(
                    log_dir, annotation_dir, threshold=prediction_threshold
                )
            calibration = calibrate_mlp_prediction_artifacts(log_dir, beta)
            split_metrics = canonical_mlp_metrics_from_artifacts(
                log_dir, float(calibration["threshold"])
            )
            _write_canonical_mlp_metrics(log_dir, split_metrics)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    # Broadcast failures before the barrier so a rank-zero exception cannot
    # strand the other ranks waiting for a publication that will never occur.
    error = trainer.strategy.broadcast(error)
    trainer.strategy.barrier("mlp_threshold_calibration_publication")
    if error is not None:
        raise RuntimeError(f"Global-zero MLP threshold publication failed: {error}")


def _write_attested_empty_prediction(log_dir: Path, split: str) -> None:
    """Create a typed zero-row prediction artifact from a fitted role schema."""
    template_path = log_dir / "train_predictions.parquet"
    if not template_path.is_file():
        raise ValueError(f"Cannot attest empty split={split!r}: train prediction schema is absent at {template_path}.")
    pl.read_parquet(template_path).head(0).write_parquet(log_dir / f"{split}_predictions.parquet")


def _role_population(dm: Any, split: str) -> Any:
    return getattr(getattr(dm, "engine", None), "prepared_role_populations", {}).get(split)


def _role_artifact_attestation(path: Path, role: str, *, id_column: str) -> dict[str, Any]:
    frame = pl.read_parquet(path)
    ids = frame.get_column(id_column).to_list()
    if len(set(ids)) != len(ids):
        raise ValueError(f"Role artifact has duplicate IDs: role={role!r}, path={path}, id_column={id_column!r}.")
    ordered_hash = hashlib.sha256()
    for value in ids:
        ordered_hash.update(int(value).to_bytes(8, "little", signed=True))
    ordered_digest = ordered_hash.hexdigest()
    return {
        "file": path.name, "sha256": sha256_file(path),
        "row_count": frame.height, "schema": {name: str(dtype) for name, dtype in frame.schema.items()},
        "id_column": id_column, "ordered_id_digest": ordered_digest,
        "population": {
            "role": role, "survivor_count": frame.height,
            "survivor_ordered_id_digest": ordered_digest,
            "status": "present" if frame.height else "attested_empty",
        },
    }


def _publish_role_artifact_manifest(
    path: Path, roles: tuple[str, ...], *, suffix: str, id_column: str,
    shared_file: bool = False,
) -> dict[str, Any]:
    role_artifacts = {}
    for role in roles:
        role_path = path if shared_file else path.parent / f"{role}{suffix}"
        attestation = _role_artifact_attestation(role_path, role, id_column=id_column)
        if shared_file:
            frame = pl.read_parquet(role_path).filter(pl.col("split") == role)
            ids = frame.get_column(id_column).to_list()
            ordered_hash = hashlib.sha256()
            for value in ids:
                ordered_hash.update(int(value).to_bytes(8, "little", signed=True))
            ordered_digest = ordered_hash.hexdigest()
            attestation.update({"row_count": frame.height, "ordered_id_digest": ordered_digest,
                                "population": {"role": role, "survivor_count": frame.height,
                                               "survivor_ordered_id_digest": ordered_digest,
                                               "status": "present" if frame.height else "attested_empty"}})
        role_artifacts[role] = attestation
    return {"schema": "list-exclusion-role-artifacts-v1", "evaluated_splits": list(roles),
            "role_artifacts": role_artifacts}


def _publish_fixed_mlp_artifacts(
    trainer: ptl.Trainer,
    log_dir: Path,
    *,
    annotation_dir: Path,
    outputs_are_spectrum_level: bool,
    prediction_threshold: float,
) -> None:
    """Publish train/test MLP metrics at the configured threshold, without calibration."""
    error: str | None = None
    if trainer.strategy.is_global_zero:
        try:
            (log_dir / "threshold_calibration.json").unlink(missing_ok=True)
            if outputs_are_spectrum_level:
                pool_mlp_prediction_artifacts(
                    log_dir, annotation_dir, threshold=prediction_threshold,
                    splits=("train", "test"),
                )
            metrics = canonical_mlp_metrics_from_artifacts(
                log_dir, prediction_threshold, splits=("train", "test")
            )
            prediction_frame = pl.read_parquet(log_dir / "train_predictions.parquet")
            id_column = "mol_label" if "mol_label" in prediction_frame.columns else "spectrum_id"
            manifest = _publish_role_artifact_manifest(
                log_dir / "train_predictions.parquet", ("train", "test"),
                suffix="_predictions.parquet", id_column=id_column,
            )
            checkpoint_path = log_dir / "best_model.ckpt"
            metadata_path = log_dir / "configs_used.json"
            manifest.update({
                "checkpoint_sha256": sha256_file(checkpoint_path),
                "metadata_sha256": sha256_file(metadata_path),
            })
            (log_dir / "predictions.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            _write_canonical_mlp_metrics(log_dir, metrics, splits=("train", "test"))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    error = trainer.strategy.broadcast(error)
    trainer.strategy.barrier("list_exclusion_fixed_mlp_publication")
    if error is not None:
        raise RuntimeError(f"Global-zero fixed-threshold MLP publication failed: {error}")


def _cleanup_cuda_after_compile_failure() -> None:
    """Consume deferred CUDA errors from a failed torch.compile probe.

    A failed compile probe can leave the CUDA context in an error state
    (e.g. a device-side assert in a compiled kernel).  If the error is
    not consumed, the next CUDA API call (including :func:`torch.cuda.empty_cache`)
    will surface it as a fatal exception that looks unrelated to the
    original failure.  This helper drains and discards the deferred error
    so the uncompiled fallback can proceed cleanly.
    """
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except RuntimeError:
        # The synchronize call consumed the deferred error; the CUDA
        # context is now clean.
        pass
    torch.cuda.empty_cache()


def _disable_flex_attention_compile(encoder: torch.nn.Module) -> None:
    """Switch this encoder to its eager Flex Attention path after probe failure.

    The encoder-level compile probe can fail after the module-level Flex
    Attention callable has been created.  Merely returning ``encoder`` then
    leaves its layers configured to call that failed callable on the next
    batch.  Change the runtime dispatch flag on every transformer layer so the
    returned encoder has an explicit, known fallback path.
    """
    transformer = encoder.transformer
    for layer in transformer.layers:
        layer.flex_attention_compile = False


def _compile_encoder(encoder: torch.nn.Module) -> torch.nn.Module:
    """Compile the encoder submodule for faster training/inference.

    Compiling the whole LightningModule fights the Trainer's orchestration,
    so we compile only the encoder. The cache size limit is bumped to reduce
    recompilation storms from dropout masks, train/eval modes, and SSL views.

    Compilation is skipped when ``DISABLE_TORCH_COMPILE`` is set in the
    environment. If the compile probe fails, the exception and traceback are
    logged, and the uncompiled encoder is returned.
    """
    if os.environ.get("DISABLE_TORCH_COMPILE", "").lower() in ("1", "true", "yes"):
        print("[train_from_configs] DISABLE_TORCH_COMPILE is set; using uncompiled encoder.")
        _disable_flex_attention_compile(encoder)
        return encoder

    try:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = 64

        # Skip CUDA graph capture for subgraphs with dynamic input shapes.
        # Packed variable-length sequences produce many distinct total lengths
        # (T) per batch, so each recorded graph would rarely be reused.
        # Skipping capture avoids graph-recording overhead and silences the
        # "observed N distinct sizes" inductor warning.
        torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True

        # The encoder is typically still on CPU here (Lightning moves it to
        # the accelerator later during ``Trainer.fit``). Move it to the probe
        # device now so the compiled encoder and the dummy batch below share a
        # device; otherwise nn.Embedding sees cuda:0 indices but cpu weights
        # and the compile probe aborts with a fake-tensor device-propagation
        # error.
        device = next(encoder.parameters()).device
        if device.type == "cpu" and torch.cuda.is_available():
            device = torch.device("cuda")
        encoder = encoder.to(device)

        # Let Dynamo infer dynamic dimensions while retaining guards for static
        # block geometry. Default mode avoids reduce-overhead CUDA Graph
        # recordings for every distinct packed sequence length.
        # ``flash_attn`` is not installed, so the ``AUTO`` backend in
        # ``flex_attention`` will fall back to the Triton Flex kernel.
        compiled = torch.compile(encoder, mode="default")

        # Probe-compile the encoder on a tiny dummy batch. This catches
        # environment issues (e.g. missing cuda.h for Triton) before training
        # starts, so we can fall back cleanly.

        B, F = 2, encoder.formula_length
        # Read feature dimensions from the encoder rather than hardcoding
        # values that drift when config or featurizer metadata changes.
        cls_cont_dim = encoder.cls_cont_proj.in_features
        cont_dim = encoder.cont_proj.in_features
        lengths = torch.tensor([3, 5], dtype=torch.int64, device=device)
        offsets = torch.cat([
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.cumsum(1 + lengths, dim=0),
        ])
        T = int(offsets[-1].item())
        T_frag = int(lengths.sum().item())
        position_ids = torch.zeros(T, dtype=torch.int64, device=device)
        for i in range(B):
            position_ids[offsets[i] : offsets[i + 1]] = torch.arange(
                offsets[i + 1].item() - offsets[i].item(),
                dtype=torch.int64,
                device=device,
            )

        dummy = TokenBatch(
            formula=torch.zeros(T, F, dtype=torch.int32, device=device),
            cont=torch.zeros(T_frag, cont_dim, dtype=torch.float32, device=device),
            cls_cont=torch.zeros(B, cls_cont_dim, dtype=torch.float32, device=device),
            offsets=offsets,
            position_ids=position_ids,
            lengths=lengths,
            spectrum_id=torch.arange(B, dtype=torch.int64, device=device),
            y=None,
            possible_targets=None,
        )
        compiled.train()
        _ = compiled(dummy)
        print("[train_from_configs] torch.compile probe passed; encoder is compiled.")
        return compiled
    except InductorError as exc:
        logger.warning(
            f"torch.compile probe failed with {type(exc).__name__}: {exc}; "
            "using uncompiled encoder with eager Flex Attention.",
            exc_info=True,
        )
        _disable_flex_attention_compile(encoder)
        _cleanup_cuda_after_compile_failure()
        return encoder
    except Exception as exc:
        logger.warning(
            f"Failed to torch.compile encoder with {type(exc).__name__}: {exc}; "
            "proceeding with uncompiled encoder and eager Flex Attention.",
            exc_info=True,
        )
        _disable_flex_attention_compile(encoder)
        _cleanup_cuda_after_compile_failure()
        return encoder


class NaNGuardCallback(Callback):
    """Callback that detects NaN/Inf in training outputs and dumps the offending batch."""

    def on_train_batch_end(
        self,
        trainer: ptl.Trainer,
        pl_module: ptl.LightningModule,
        outputs: torch.Tensor | dict | None,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # outputs can be a tensor (the loss) or a dict with "loss".
        if isinstance(outputs, dict):
            loss_val = outputs.get("loss", None)
        else:
            loss_val = outputs

        if loss_val is not None:
            loss_t = loss_val if isinstance(loss_val, torch.Tensor) else torch.tensor(loss_val)
            if not torch.isfinite(loss_t).all():
                epoch = trainer.current_epoch
                log_dir = Path(trainer.logger.log_dir) if trainer.logger is not None else Path(".")
                dump_path = log_dir / f"nan_batch_{epoch}_{batch_idx}.pkl"

                # Move batch to CPU for pickling
                try:
                    cpu_batch = {}
                    if hasattr(batch, "__dataclass_fields__"):
                        for field_name in batch.__dataclass_fields__:
                            val = getattr(batch, field_name)
                            if isinstance(val, torch.Tensor):
                                cpu_batch[field_name] = val.detach().cpu()
                            else:
                                cpu_batch[field_name] = val
                    elif isinstance(batch, dict):
                        for k, v in batch.items():
                            if isinstance(v, torch.Tensor):
                                cpu_batch[k] = v.detach().cpu()
                            else:
                                cpu_batch[k] = v
                    else:
                        cpu_batch = str(batch)
                    with open(dump_path, "wb") as fh:
                        pickle.dump(cpu_batch, fh)
                except Exception as exc:
                    logger.error(f"Failed to dump NaN batch to {dump_path}: {exc}")

                raise RuntimeError(
                    f"NaN/Inf detected in training loss at "
                    f"epoch={epoch}, batch_idx={batch_idx}, "
                    f"loss_value={loss_t.item() if loss_t.numel() == 1 else loss_t.tolist()}. "
                    f"Batch dumped to {dump_path}"
                )


class FocalLoss(nn.Module):
    """
    Focal Loss for hard example mining with per-sample focusing.

    This implementation focuses on samples where the model is confident but wrong
    (hard negatives/positives), helping to reduce false positives while maintaining recall.

    The loss applies (1 - p_max)^gamma weighting to each sample based on the
    maximum predicted probability, down-weighting easy examples and focusing on hard ones.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss with per-sample hard example mining.

        Args:
            logits: [batch_size, num_classes] raw model outputs
            targets: [batch_size] class indices or [batch_size, num_classes] one-hot

        Returns:
            Scalar loss value
        """
        # Convert targets to class indices if one-hot encoded
        if targets.dim() > 1 and targets.size(1) > 1:
            targets = targets.argmax(dim=1)
        else:
            targets = targets.view(-1).long()

        # Compute log probabilities for numerical stability
        log_probs = torch.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Get probabilities of true classes
        batch_size = logits.size(0)
        p_t = probs[torch.arange(batch_size), targets]
        log_p_t = log_probs[torch.arange(batch_size), targets]

        # Per-sample focal weight: (1 - p_t)^gamma
        # This down-weights easy examples (high p_t) and focuses on hard ones (low p_t)
        focal_weight = torch.pow(1.0 - p_t, self.gamma)

        # Apply class weights (alpha) if provided for false negative penalty
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = -alpha_t * focal_weight * log_p_t
        else:
            focal_loss = -focal_weight * log_p_t

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class GNNLitModule(ptl.LightningModule):
    # Pyrefly does not infer the inherited nn.Module.__call__ as a callable on
    # `Self@GNNLitModule`, so `self(batch)` reports "not-callable".
    # This declaration makes the type explicit; runtime behaviour is identical
    # to nn.Module.__call__ (which invokes forward with hooks).
    __call__: Any

    def __init__(
        self,
        model: torch.nn.Module,
        training_config: FinetuneTrainingConfig,
        class_weight: torch.Tensor | None = None,
        batch_size: int = 32,
        target_indices: list[int] | None = None,
        flat_classes: list[str] | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "class_weight"])
        self.model = model
        self.training_config = training_config
        self.flat_classes = flat_classes
        self.joint_enabled = training_config.embedding_loss_fraction > 0
        self.prev_class_loss = 1.0
        self.prev_embedding_loss = 1.0
        self._train_raw_loss_sums = {"class": 0.0, "embedding": 0.0}
        self._train_raw_loss_counts = {"class": 0, "embedding": 0}
        self._last_class_loss_count = 0
        if self.joint_enabled:
            if not hasattr(model, "embedding_head") or model.embedding_head is None:
                raise ValueError(
                    "Joint finetuning is enabled but model.embedding_head is missing."
                )
            loss_name = training_config.embedding_loss
            if loss_name == "cosine":
                self.embedding_loss_fn = EmbeddingCosineLoss()
            elif loss_name == "mse":
                self.embedding_loss_fn = nn.MSELoss()
            elif loss_name == "cosine_mse":
                self.embedding_loss_fn = EmbeddingMSECosineLoss()
            else:
                raise ValueError(
                    f"Joint finetuning requires a real embedding loss, got {loss_name!r}."
                )
        else:
            self.embedding_loss_fn = None
        if target_indices is not None:
            self.register_buffer(
                "target_indices", torch.tensor(target_indices, dtype=torch.long)
            )
            self.num_targets = len(target_indices)
            # If we are slicing, we ALWAYS use multi-label (BCEWithLogitsLoss) logic
            # even if num_targets == 1, for consistency and simpler code.
            self.is_multilabel = True
            if flat_classes is not None:
                self.target_names = [flat_classes[i] for i in target_indices]
            else:
                self.target_names = [f"class_{i}" for i in range(self.num_targets)]
        else:
            self.target_indices = None
            self.num_targets = 0
            self.is_multilabel = self.flat_classes is not None
            self.target_names = self.flat_classes or []

        if class_weight is not None:
            class_weight = class_weight.float()
            self.register_buffer("class_weight", class_weight)
            print(f"[GNNLitModule] Using provided class weights: {self.class_weight}")
        else:
            self.class_weight = None
            print("[GNNLitModule] No class weights provided; using unweighted loss.")

        self.loss_fn = None
        self.batch_size = int(batch_size)

        self.current_gamma = 0.0
        self._using_focal_loss = False

        self.fbeta_beta = float(self.training_config.fbeta_beta)
        self.fbeta_metric_name = f"fbeta_{self.fbeta_beta:.1f}"

        print(
            f"[GNNLitModule] Using F-beta score with beta={self.fbeta_beta} (metric name: {self.fbeta_metric_name})"
        )

        def metric_set(threshold: float, beta: float):
            return nn.ModuleDict(
                {
                    "precision": tm.Precision(
                        task="binary", threshold=threshold, ignore_index=-1
                    ),
                    "recall": tm.Recall(
                        task="binary", threshold=threshold, ignore_index=-1
                    ),
                    "auroc": tm.AUROC(task="binary", ignore_index=-1),
                    "specificity": tm.Specificity(
                        task="binary", threshold=threshold, ignore_index=-1
                    ),
                    "f1": tm.F1Score(
                        task="binary", threshold=threshold, ignore_index=-1
                    ),
                    "fbeta": tm.FBetaScore(
                        beta=beta, task="binary", threshold=threshold, ignore_index=-1
                    ),
                }
            )

        def multi_metric_set(threshold: float, beta: float, num_labels: int):
            return nn.ModuleDict(
                {
                    "precision": tm.Precision(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                    ),
                    "recall": tm.Recall(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                    ),
                    "auroc": tm.AUROC(
                        task="multilabel",
                        num_labels=num_labels,
                        average="none",
                        ignore_index=-1,
                    ),
                    "specificity": tm.Specificity(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                    ),
                    "f1": tm.F1Score(
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                    ),
                    "fbeta": tm.FBetaScore(
                        beta=beta,
                        task="multilabel",
                        num_labels=num_labels,
                        threshold=threshold,
                        average="none",
                        ignore_index=-1,
                    ),
                }
            )

        thr = float(self.training_config.positive_threshold)

        if self.is_multilabel:
            n_labels = (
                self.num_targets
                if self.num_targets > 0
                else (len(self.flat_classes) if self.flat_classes is not None else 0)
            )
            self.metrics = nn.ModuleDict(
                {
                    "train_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                    "val_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                    "test_split": multi_metric_set(thr, self.fbeta_beta, n_labels),
                }
            )
        else:
            self.metrics = nn.ModuleDict(
                {
                    "train_split": metric_set(thr, self.fbeta_beta),
                    "val_split": metric_set(thr, self.fbeta_beta),
                    "test_split": metric_set(thr, self.fbeta_beta),
                }
            )

        self._split_key = {
            "train": "train_split",
            "val": "val_split",
            "test": "test_split",
        }

        self._confusion_counts: Dict[str, list[list[int]]] = {
            split: [[0, 0, 0, 0] for _ in range(max(len(self.target_names), 1))]
            for split in ("train", "val", "test")
        }

        self.last_epoch_metrics: Dict[str, Dict[str, float]] = {
            "train": {},
            "val": {},
            "test": {},
        }
        # ``on_validation_epoch_end`` is the authoritative lifecycle point:
        # Lightning invokes callbacks before that module hook, so callbacks
        # must not be used to capture the current epoch's per-class state.
        self.finalized_epoch_metrics: list[dict[str, Any]] = []
        self.finalized_test_metrics: dict[str, Any] = {}
        self.canonical_split_metrics: dict[str, dict[str, dict]] = {}
        self.test_step_outputs = []
        self.prediction_prefix = "test"
        self._skip_prediction_metrics = False

    def _get_loss(self) -> Callable[..., torch.Tensor]:
        if self.loss_fn is None:
            if self.is_multilabel:
                cfg = self.training_config
                if cfg.use_asl:
                    pos_penalty = cfg.false_negative_penalty_factor
                    if isinstance(pos_penalty, dict):
                        raise ValueError(
                            f"ASymmetricLoss does not support per-class false_negative_penalty_factor. "
                            f"Got dict with keys {list(pos_penalty.keys())}. Use a float instead."
                        )
                    # Request unreduced ASL when formula masking will be applied
                    # in _compute_loss(); otherwise use the default mean reduction.
                    asl_reduction = "none" if cfg.use_formula_to_mask_loss else "mean"
                    self.loss_fn = AsymmetricLoss(
                        gamma_neg=cfg.asl_gamma_neg,
                        gamma_pos=cfg.asl_gamma_pos,
                        clip=cfg.asl_clip,
                        pos_penalty=pos_penalty,
                        reduction=asl_reduction,
                    )
                    self._using_focal_loss = False
                    print(
                        f"[GNNLitModule] Using AsymmetricLoss (gamma_neg={cfg.asl_gamma_neg}, gamma_pos={cfg.asl_gamma_pos}, clip={cfg.asl_clip}, pos_penalty={pos_penalty}, reduction={asl_reduction})"
                    )
                else:
                    weight = self.class_weight if self.class_weight is not None else None
                    self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight, reduction="none")
                    self._using_focal_loss = False
            else:
                cfg = self.training_config
                # `GNNLitModule` is only used in the finetune stage, so the
                # legacy `cfg.stage == "finetune"` guard was always true.
                if cfg.use_focal_loss:
                    self.loss_fn = FocalLoss(
                        alpha=self.class_weight,
                        gamma=self.current_gamma,
                        reduction="mean",
                    )
                    self._using_focal_loss = True
                    print(
                        f"[GNNLitModule] Using FocalLoss with gamma={self.current_gamma:.4f}"
                    )
                else:
                    if self.class_weight is not None:
                        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weight)
                    else:
                        self.loss_fn = nn.CrossEntropyLoss()
                    self._using_focal_loss = False
        elif self._using_focal_loss and not self.is_multilabel:
            self.loss_fn.gamma = self.current_gamma
        if self.loss_fn is None:
            # Defensive guard: all branches above assign self.loss_fn, so this
            # should be unreachable. Raise explicitly rather than letting a None
            # callable crash inside forward() with a confusing TypeError.
            raise RuntimeError(
                f"[GNNLitModule] _get_loss() returned None: loss_fn was not "
                f"initialised. is_multilabel={self.is_multilabel}, "
                f"class_weight_is_None={self.class_weight is not None}, "
                f"_using_focal_loss={self._using_focal_loss}."
            )
        return self.loss_fn

    def forward(self, batch):
        return self.model(batch)

    def _split_model_output(self, output):
        if not self.joint_enabled:
            return output, None
        if not isinstance(output, dict) or "class_logits" not in output or "embedding_pred" not in output:
            raise RuntimeError(
                "Joint finetuning model output must be a dict with 'class_logits' and "
                f"'embedding_pred'; got {type(output).__name__}."
            )
        return output["class_logits"], output["embedding_pred"]

    def _embedding_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                f"Embedding prediction/target shape mismatch: prediction={list(prediction.shape)}, "
                f"target={list(target.shape)}, target_name={self.training_config.embedding_target!r}."
            )
        if not torch.isfinite(target).all():
            raise ValueError(
                f"Non-finite embedding target values: shape={list(target.shape)}, "
                f"spectrum_ids unavailable after pooling."
            )
        return self.embedding_loss_fn(prediction, target)

    def _joint_losses(self, logits, y, pt, embedding_pred, embedding_target):
        class_loss, self._last_class_loss_count = self._compute_loss_with_count(logits, y, pt)
        embedding_loss = self._embedding_loss(embedding_pred, embedding_target)
        fraction = self.training_config.embedding_loss_fraction
        if (1.0 - fraction) > 0 and self.prev_class_loss <= 0:
            raise RuntimeError(
                f"Previous class loss must be positive for joint normalization; "
                f"got class={self.prev_class_loss}."
            )
        if fraction > 0 and self.prev_embedding_loss <= 0:
            raise RuntimeError(
                f"Previous embedding loss must be positive for joint normalization; "
                f"got embedding={self.prev_embedding_loss}."
            )
        class_weight = (
            (1.0 - fraction) / self.prev_class_loss if (1.0 - fraction) > 0 else 0.0
        )
        embedding_weight = fraction / self.prev_embedding_loss if fraction > 0 else 0.0
        total = class_weight * class_loss + embedding_weight * embedding_loss
        if not torch.isfinite(total):
            raise RuntimeError(
                f"Non-finite joint loss: class_loss={class_loss.item()}, embedding_loss={embedding_loss.item()}, "
                f"previous_class_loss={self.prev_class_loss}, previous_embedding_loss={self.prev_embedding_loss}."
            )
        return total, class_loss, embedding_loss

    def _reduce_embedding_target(self, target, mol_label, strat):
        if strat is None:
            return target
        unique_labels, inverse = torch.unique(mol_label, sorted=True, return_inverse=True)
        reduced = torch.zeros(
            (unique_labels.numel(), target.shape[1]), device=target.device, dtype=target.dtype
        )
        reduced.index_add_(0, inverse, target)
        counts = torch.bincount(inverse, minlength=unique_labels.numel()).to(target.dtype).unsqueeze(1)
        return reduced / counts

    def on_save_checkpoint(self, checkpoint):
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        for key in loss_fn_keys:
            del state_dict[key]

    def on_load_checkpoint(self, checkpoint):
        state_dict = checkpoint.get("state_dict", {})
        loss_fn_keys = [k for k in state_dict.keys() if k.startswith("loss_fn.")]
        if loss_fn_keys:
            for key in loss_fn_keys:
                del state_dict[key]
        self.loss_fn = None

    def _update_metrics(
        self,
        split: str,
        logits: torch.Tensor,
        y: torch.Tensor,
        possible_targets: torch.Tensor = None,
    ):
        m = self.metrics[self._split_key[split]]

        if self.is_multilabel:
            probs = torch.sigmoid(logits)
            y_bin = y.int()

            # Apply possible_targets mask: set impossible labels to -1 (ignored)
            if possible_targets is not None:
                # -1 tells torchmetrics to ignore this label
                y_bin = torch.where(
                    possible_targets.bool(),
                    y_bin,
                    torch.tensor(-1, dtype=torch.int32, device=y_bin.device),
                )

            valid_mask = possible_targets.bool() if possible_targets is not None else torch.ones_like(y_bin, dtype=torch.bool)
            pred_bin = (probs >= self.training_config.positive_threshold).int()
            for class_idx in range(y_bin.shape[1]):
                yt = y_bin[:, class_idx][valid_mask[:, class_idx]]
                yp = pred_bin[:, class_idx][valid_mask[:, class_idx]]
                self._confusion_counts[split][class_idx][0] += int(((yt == 1) & (yp == 1)).sum().item())
                self._confusion_counts[split][class_idx][1] += int(((yt == 0) & (yp == 1)).sum().item())
                self._confusion_counts[split][class_idx][2] += int(((yt == 0) & (yp == 0)).sum().item())
                self._confusion_counts[split][class_idx][3] += int(((yt == 1) & (yp == 0)).sum().item())

            m["precision"].update(probs, y_bin)
            m["recall"].update(probs, y_bin)
            try:
                m["auroc"].update(probs, y_bin)
            except Exception as e:
                logger.warning(f"Failed to update AUROC metric: {e}")
                _cleanup_cuda_after_compile_failure()
            m["specificity"].update(probs, y_bin)
            m["f1"].update(probs, y_bin)
            m["fbeta"].update(probs, y_bin)

        else:
            probs = torch.softmax(logits, dim=1)
            neg_idx = probs.size(1) - 1
            probs_pos = 1.0 - probs[:, neg_idx]

            if y.dim() > 1 and y.size(1) > 1:
                y_idx = y.argmax(dim=1)
            else:
                y_idx = y.view(-1).long()

            y_bin = (y_idx != neg_idx).to(torch.int)

            pred_bin = (probs_pos >= self.training_config.positive_threshold).int()
            yt = y_bin.view(-1)
            yp = pred_bin.view(-1)
            self._confusion_counts[split][0][0] += int(((yt == 1) & (yp == 1)).sum().item())
            self._confusion_counts[split][0][1] += int(((yt == 0) & (yp == 1)).sum().item())
            self._confusion_counts[split][0][2] += int(((yt == 0) & (yp == 0)).sum().item())
            self._confusion_counts[split][0][3] += int(((yt == 1) & (yp == 0)).sum().item())

            m["precision"].update(probs_pos, y_bin)
            m["recall"].update(probs_pos, y_bin)
            m["auroc"].update(probs_pos, y_bin)
            m["specificity"].update(probs_pos, y_bin)
            m["f1"].update(probs_pos, y_bin)
            m["fbeta"].update(probs_pos, y_bin)

    def on_train_epoch_start(self):
        cfg = self.training_config
        if cfg.use_focal_loss and not self.is_multilabel:
            start_epoch = cfg.start_focal_loss
            target_gamma = cfg.focal_gamma
            total_epochs = cfg.epochs
            current_epoch = self.current_epoch

            if current_epoch < start_epoch:
                self.current_gamma = 0.0
            elif current_epoch >= total_epochs - 1:
                self.current_gamma = target_gamma
            else:
                epochs_in_ramp = (total_epochs - 1) - start_epoch
                if epochs_in_ramp <= 0:
                    self.current_gamma = target_gamma
                else:
                    progress = (current_epoch - start_epoch) / epochs_in_ramp
                    self.current_gamma = target_gamma * min(1.0, progress)

            self.log(
                "train/focal_gamma",
                self.current_gamma,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )

    def _record_joint_epoch_losses(
        self,
        class_loss: torch.Tensor,
        embedding_loss: torch.Tensor,
        class_count: int,
        embedding_count: int,
    ) -> None:
        """Accumulate each raw loss with the denominator it actually uses.

        Formula-masked multilabel class loss is averaged over valid label
        elements, whereas embedding losses are averaged over output rows.
        Keeping separate denominators makes the epoch averages exact even when
        batches have different mask densities. The sums and counts are reduced
        across DDP ranks in ``on_train_epoch_end``.
        """
        if class_count < 0 or embedding_count <= 0:
            raise RuntimeError(
                "Joint finetuning loss denominators must be non-negative for class "
                f"and positive for embedding; got class={class_count}, "
                f"embedding={embedding_count}."
            )
        if class_count > 0:
            self._train_raw_loss_sums["class"] += float(class_loss.detach().item()) * class_count
            self._train_raw_loss_counts["class"] += class_count
        self._train_raw_loss_sums["embedding"] += float(embedding_loss.detach().item()) * embedding_count
        self._train_raw_loss_counts["embedding"] += embedding_count

    def _compute_loss(self, logits, y, possible_targets=None):
        loss, _ = self._compute_loss_with_count(logits, y, possible_targets)
        return loss

    def _compute_loss_with_count(self, logits, y, possible_targets=None):
        """Return the reduced class loss and its scalar-term denominator.

        Formula masking reduces multilabel losses over valid label elements, not
        over output rows. Keeping that denominator with the scalar loss makes
        the epoch average exact when batches have different mask densities.
        """
        if self.is_multilabel:
            unreduced_loss = self._get_loss()(logits, y.float())

            if possible_targets is not None and self.training_config.use_formula_to_mask_loss:
                loss = unreduced_loss * possible_targets.float()
                valid_elements = int(possible_targets.sum().item())
                if valid_elements > 0:
                    loss = loss.sum() / valid_elements
                else:
                    loss = loss.sum() * 0.0
                return loss, valid_elements

            # ASL without formula masking is already reduced to a scalar, while
            # BCE returns one value per label. Both represent a mean over all
            # multilabel elements for this batch.
            return unreduced_loss.mean(), int(y.numel())

        return self._get_loss()(logits, y), int(logits.shape[0])

    def _align_class_targets(self, logits, y, possible_targets, step_name):
        """Align labels and validity masks with classifier output columns."""
        if not self.is_multilabel:
            return y, possible_targets
        if y.ndim != 2 or logits.ndim != 2:
            raise ValueError(
                f"Invalid multilabel shapes in {step_name}: logits={tuple(logits.shape)}, "
                f"y={tuple(y.shape)}, possible_targets={None if possible_targets is None else tuple(possible_targets.shape)}."
            )
        selected = len(self.target_indices) if self.target_indices is not None else logits.shape[1]
        if logits.shape[1] != selected:
            raise ValueError(
                f"Classifier target width mismatch in {step_name}: logits={tuple(logits.shape)}, "
                f"selected_indices={None if self.target_indices is None else self.target_indices.tolist()}, "
                f"target_names={len(self.target_names)}."
            )
        def align(value, name):
            if value is None:
                return None
            if value.ndim != 2 or value.shape[0] != y.shape[0]:
                raise ValueError(
                    f"Invalid {name} shape in {step_name}: shape={tuple(value.shape)}, "
                    f"expected rows={y.shape[0]}, selected_width={selected}."
                )
            if value.shape[1] == selected:
                return value
            if self.target_indices is not None and value.shape[1] > int(self.target_indices.max().item()):
                return value[:, self.target_indices]
            raise ValueError(
                f"Cannot align {name} in {step_name}: shape={tuple(value.shape)}, "
                f"selected_indices={self.target_indices.tolist() if self.target_indices is not None else None}, "
                f"selected_width={selected}."
            )
        return align(y, "labels"), align(possible_targets, "possible_targets")

    def training_step(self, batch, batch_idx):
        logits, embedding_pred = self._split_model_output(self(batch))
        y = batch.y.to(logits.device)
        pt = batch.possible_targets
        if pt is not None:
            pt = pt.to(logits.device)

        embedding_target = None
        if self.joint_enabled:
            if batch.multi_y is None or self.training_config.embedding_target not in batch.multi_y:
                raise RuntimeError(
                    f"Joint batch is missing embedding target {self.training_config.embedding_target!r}; "
                    f"available targets={list(batch.multi_y or {})}."
                )
            embedding_target = batch.multi_y[self.training_config.embedding_target].to(logits.device)

        # Row-wise reduction by molecule when pooling is on
        strat = self.model.config.classifier.pooling_strategy
        if strat is not None:
            from src.model.pooling import reduce_labels_by_mol_torch

            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            mol_label = batch.mol_label.to(logits.device)
            # logits already [M, C] from forward() (pooling inside forward);
            # y, pt reduced to [M, C]
            y, pt, _ = reduce_labels_by_mol_torch(y, pt, mol_label)
            if embedding_target is not None:
                embedding_target = self._reduce_embedding_target(embedding_target, mol_label, strat)

        y, pt = self._align_class_targets(logits, y, pt, "training_step")
        # Assert shapes match (both must be M or B)
        assert logits.shape[0] == y.shape[0], (
            f"Shape mismatch in training_step: logits={logits.shape}, y={y.shape}. "
            f"Ensure pooling reduction and target slicing produce aligned tensors."
        )

        if self.joint_enabled:
            loss, class_loss, embedding_loss = self._joint_losses(
                logits, y, pt, embedding_pred, embedding_target
            )
            self._record_joint_epoch_losses(
                class_loss,
                embedding_loss,
                class_count=self._last_class_loss_count,
                embedding_count=int(logits.shape[0]),
            )
        else:
            loss = self._compute_loss(logits, y, pt)
        self._update_metrics("train", logits, y, pt)
        bs_for_log = logits.shape[0] if strat is not None else self.batch_size
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=bs_for_log,
            sync_dist=True,
        )
        if self.joint_enabled:
            self.log(
                "train/class_loss",
                class_loss,
                batch_size=bs_for_log,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                "train/embedding_loss",
                embedding_loss,
                batch_size=bs_for_log,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        return loss

    def on_train_epoch_end(self):
        if self.joint_enabled:
            # Reduce weighted raw-loss sums and their per-head denominators so
            # every DDP rank freezes identical values for the following epoch.
            reduced = torch.tensor(
                [
                    self._train_raw_loss_sums["class"],
                    self._train_raw_loss_sums["embedding"],
                    float(self._train_raw_loss_counts["class"]),
                    float(self._train_raw_loss_counts["embedding"]),
                ],
                dtype=torch.float64,
                device=self.device,
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
            (
                reduced_class_sum,
                reduced_embedding_sum,
                reduced_class_count,
                reduced_embedding_count,
            ) = reduced.tolist()
            if reduced_class_count <= 0 or reduced_embedding_count <= 0:
                raise RuntimeError(
                    "Reduced joint epoch loss denominators must be positive; "
                    f"got class={reduced_class_count}, embedding={reduced_embedding_count}."
                )
            self.prev_class_loss = reduced_class_sum / reduced_class_count
            self.prev_embedding_loss = reduced_embedding_sum / reduced_embedding_count
            if not torch.isfinite(
                torch.tensor([self.prev_class_loss, self.prev_embedding_loss])
            ).all():
                raise RuntimeError(
                    f"Non-finite previous epoch losses after distributed reduction: "
                    f"class={self.prev_class_loss}, embedding={self.prev_embedding_loss}."
                )
            self._train_raw_loss_sums = {"class": 0.0, "embedding": 0.0}
            self._train_raw_loss_counts = {"class": 0, "embedding": 0}
        self._finalize_epoch_split("train")

    def validation_step(self, batch, batch_idx):
        logits, embedding_pred = self._split_model_output(self(batch))
        y = batch.y.to(logits.device)
        pt = batch.possible_targets
        if pt is not None:
            pt = pt.to(logits.device)

        embedding_target = None
        if self.joint_enabled:
            if batch.multi_y is None or self.training_config.embedding_target not in batch.multi_y:
                raise RuntimeError(
                    f"Validation batch is missing embedding target {self.training_config.embedding_target!r}."
                )
            embedding_target = batch.multi_y[self.training_config.embedding_target].to(logits.device)

        # Row-wise reduction by molecule when pooling is on
        strat = self.model.config.classifier.pooling_strategy
        if strat is not None:
            from src.model.pooling import reduce_labels_by_mol_torch

            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            mol_label = batch.mol_label.to(logits.device)
            y, pt, _ = reduce_labels_by_mol_torch(y, pt, mol_label)
            if embedding_target is not None:
                embedding_target = self._reduce_embedding_target(embedding_target, mol_label, strat)

        y, pt = self._align_class_targets(logits, y, pt, "validation_step")

        assert logits.shape[0] == y.shape[0], (
            f"Shape mismatch in validation_step: logits={logits.shape}, y={y.shape}."
        )

        if self.joint_enabled:
            loss, class_loss, embedding_loss = self._joint_losses(
                logits, y, pt, embedding_pred, embedding_target
            )
        else:
            loss = self._compute_loss(logits, y, pt)
        self._update_metrics("val", logits, y, pt)
        bs_for_log = logits.shape[0] if strat is not None else self.batch_size
        self.log(
            "val/loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=bs_for_log,
            sync_dist=True,
        )
        if self.joint_enabled:
            self.log(
                "val/class_loss",
                class_loss,
                batch_size=bs_for_log,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                "val/embedding_loss",
                embedding_loss,
                batch_size=bs_for_log,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def on_validation_epoch_end(self):
        self._finalize_epoch_split("val")
        trainer = getattr(self, "_trainer", None)
        if trainer is None or not getattr(trainer, "sanity_checking", False):
            self.finalized_epoch_metrics.append(
                json.loads(
                    json.dumps(
                        {
                            "epoch": int(self.current_epoch),
                            "train": self.last_epoch_metrics.get("train", {}),
                            "val": self.last_epoch_metrics.get("val", {}),
                        }
                    )
                )
            )

    def test_step(self, batch, batch_idx):
        logits, embedding_pred = self._split_model_output(self(batch))
        y = batch.y.to(logits.device)
        pt = batch.possible_targets
        if pt is not None:
            pt = pt.to(logits.device)

        embedding_target = None
        if self.joint_enabled:
            if batch.multi_y is None or self.training_config.embedding_target not in batch.multi_y:
                raise RuntimeError(
                    f"Test batch is missing embedding target {self.training_config.embedding_target!r}."
                )
            embedding_target = batch.multi_y[self.training_config.embedding_target].to(logits.device)

        # Row-wise reduction by molecule when pooling is on
        strat = self.model.config.classifier.pooling_strategy
        mol_labels_unique = None
        if strat is not None:
            from src.model.pooling import reduce_labels_by_mol_torch

            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            mol_label = batch.mol_label.to(logits.device)
            y, pt, mol_labels_unique = reduce_labels_by_mol_torch(y, pt, mol_label)
            if embedding_target is not None:
                embedding_target = self._reduce_embedding_target(embedding_target, mol_label, strat)

        y, pt = self._align_class_targets(logits, y, pt, "test_step")

        assert logits.shape[0] == y.shape[0], (
            f"Shape mismatch in test_step: logits={logits.shape}, y={y.shape}."
        )

        if self.joint_enabled:
            loss, class_loss, embedding_loss = self._joint_losses(
                logits, y, pt, embedding_pred, embedding_target
            )
        else:
            loss = self._compute_loss(logits, y, pt)
        if not self._skip_prediction_metrics:
            self._update_metrics("test", logits, y, pt)
            bs_for_log = logits.shape[0] if strat is not None else self.batch_size
            self.log(
                "test/loss",
                loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                batch_size=bs_for_log,
                sync_dist=True,
            )
            if self.joint_enabled:
                self.log(
                    "test/class_loss",
                    class_loss,
                    batch_size=bs_for_log,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
                self.log(
                    "test/embedding_loss",
                    embedding_loss,
                    batch_size=bs_for_log,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )

        # Store outputs: when pooling, use mol_labels_unique instead of spectrum_id
        if strat is not None:
            assert mol_labels_unique is not None, "mol_labels_unique must be set when pooling is on"
            self.test_step_outputs.append({
                "logits": logits.detach().cpu(),
                "y": y.detach().cpu(),
                "possible_targets": pt.detach().cpu() if pt is not None else None,
                "mol_labels": mol_labels_unique.detach().cpu(),
            })
        else:
            ids = batch.spectrum_id
            if isinstance(ids, torch.Tensor):
                ids = ids.cpu()
            self.test_step_outputs.append({
                "logits": logits.detach().cpu(),
                "y": y.detach().cpu(),
                "possible_targets": pt.detach().cpu() if pt is not None else None,
                "ids": ids,
            })

    def on_test_epoch_start(self):
        self.finalized_test_metrics = {}

    def on_test_epoch_end(self):
        if not self._skip_prediction_metrics:
            self._finalize_epoch_split("test")
            self.finalized_test_metrics = json.loads(
                json.dumps(self.last_epoch_metrics.get("test", {}))
            )

        # Every rank participates in the gather, then only global zero builds
        # and writes the complete prediction artifact. Writing local shards from
        # each rank would race on the same path and leave a partial parquet.
        all_test_step_outputs = _gather_test_step_outputs(self.test_step_outputs)
        is_global_zero = getattr(self.trainer, "is_global_zero", True)
        if not is_global_zero:
            self.test_step_outputs.clear()
            return
        if not all_test_step_outputs:
            self.test_step_outputs.clear()
            return

        all_logits = torch.cat([x["logits"] for x in all_test_step_outputs]).float()
        all_y = torch.cat([x["y"] for x in all_test_step_outputs]).float()
        possible_parts = [x["possible_targets"] for x in all_test_step_outputs]
        if any(p is not None for p in possible_parts) and not all(p is not None for p in possible_parts):
            raise RuntimeError(
                "Inconsistent possible_targets export across test batches: "
                f"present={sum(p is not None for p in possible_parts)}, total={len(possible_parts)}."
            )
        all_possible = (
            torch.cat(possible_parts).bool()
            if possible_parts and possible_parts[0] is not None
            else torch.ones_like(all_y, dtype=torch.bool)
        )
        # Persisted canonical metrics are computed after publication pooling and
        # threshold calibration in _publish_calibrated_mlp_artifacts.  Do not
        # retain spectrum-level metrics here as canonical state.

        # Determine if pooling was used — check for "mol_labels" key
        strat = self.model.config.classifier.pooling_strategy
        if strat is not None:
            all_mol_labels = torch.cat(
                [x["mol_labels"] for x in all_test_step_outputs]
            ).numpy()
            data: Dict[str, Any] = {"mol_label": all_mol_labels}
        else:
            first_ids = all_test_step_outputs[0]["ids"]
            if isinstance(first_ids, torch.Tensor):
                all_ids = torch.cat([x["ids"] for x in all_test_step_outputs]).numpy()
            else:
                all_ids = [item for x in all_test_step_outputs for item in x["ids"]]
            data = {"spectrum_id": all_ids}

        if self.is_multilabel:
            probs = torch.sigmoid(all_logits).numpy()
            preds = (probs >= self.training_config.positive_threshold).astype(int)
            targets = all_y.numpy()
        else:
            probs = torch.softmax(all_logits, dim=1).numpy()
            preds = all_logits.argmax(dim=1).numpy()
            if all_y.dim() > 1 and all_y.size(1) > 1:
                targets = all_y.argmax(dim=1).numpy()
            else:
                targets = all_y.view(-1).long().numpy()

        if self.is_multilabel:
            # Binary/multilabel MLPs use the same keyed publisher as every
            # other classifier backend.  The publisher reorders each class by
            # ID and emits target_*, prob_*, pred_* and valid_* columns.
            current_classes = (
                self.target_names
                if self.target_names is not None
                else [f"class_{i}" for i in range(targets.shape[1])]
            )
            if self.logger and self.logger.log_dir:
                from src.classification_reporting import publish_wide_predictions
                output_path = Path(self.logger.log_dir) / f"{self.prediction_prefix}_predictions.parquet"
                ids_array = np.asarray(data.get("mol_label", data.get("spectrum_id")), dtype=np.int64)
                records = {
                    class_name: {
                        self.prediction_prefix: {
                            "ids": ids_array,
                            "probs": probs[:, index],
                            "preds": preds[:, index],
                            "labels": targets[:, index],
                            "valid": all_possible.numpy()[:, index],
                        }
                    }
                    for index, class_name in enumerate(current_classes)
                }
                publish_wide_predictions(
                    records,
                    current_classes,
                    {self.prediction_prefix: ids_array},
                    output_path,
                    id_col_name="mol_label" if strat is not None else "spectrum_id",
                    splits=(self.prediction_prefix,),
                )
                print(f"[GNNLitModule] Saved {self.prediction_prefix} predictions to {output_path}")
        else:
            data["target"] = targets
            data["prediction"] = preds
            for i in range(probs.shape[1]):
                data[f"prob_class_{i}"] = probs[:, i]
            df = pl.DataFrame(data)
            if self.logger and self.logger.log_dir:
                out_path = Path(self.logger.log_dir) / f"{self.prediction_prefix}_predictions.parquet"
                df.write_parquet(out_path)
                print(f"[GNNLitModule] Saved {self.prediction_prefix} predictions to {out_path}")

        self.test_step_outputs.clear()

    def _finalize_epoch_split(self, split: str):
        m = self.metrics[self._split_key[split]]

        out = {}
        try:
            if self.is_multilabel:
                precisions = m["precision"].compute()
                recalls = m["recall"].compute()
                try:
                    aurocs = m["auroc"].compute()
                except Exception:
                    aurocs = torch.zeros_like(precisions)
                    _cleanup_cuda_after_compile_failure()
                specificities = m["specificity"].compute()
                f1s = m["f1"].compute()
                fbetas = m["fbeta"].compute()

                # Reduce exact confusion counts across ranks before serializing them.
                count_tensor = torch.tensor(self._confusion_counts[split], dtype=torch.long, device=precisions.device)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
                count_rows = count_tensor.cpu().tolist()

                n_classes = precisions.size(0)
                if len(count_rows) != n_classes or len(self.target_names) != n_classes:
                    raise RuntimeError(
                        f"Confusion-count/class mismatch for {split}: counts={len(count_rows)}, "
                        f"metrics={n_classes}, target_names={len(self.target_names)}, "
                        f"logits metric shape={tuple(precisions.shape)}."
                    )
                valid_indices = list(range(n_classes))
                per_class_records = {}

                if n_classes > 0:
                    vi = torch.tensor(valid_indices, device=precisions.device)

                    def safe_mean(tensor):
                        valid = tensor[~torch.isnan(tensor)]
                        if len(valid) == 0:
                            return 0.0
                        return valid.mean().item()

                    out["precision"] = safe_mean(precisions[vi])
                    out["recall"] = safe_mean(recalls[vi])
                    out["auroc"] = safe_mean(aurocs[vi])
                    out["fpr"] = 1.0 - safe_mean(specificities[vi])
                    out["f1"] = safe_mean(f1s[vi])
                    out[self.fbeta_metric_name] = safe_mean(fbetas[vi])

                    # If we have class names, log per-class metrics
                    if self.target_names is not None:
                        target_names = self.target_names
                        for idx, cname in enumerate(target_names):
                            if idx < n_classes:
                                # Safe item conversion helper
                                def get_val(tensor_list, i):
                                    val = tensor_list[i].item()
                                    return (
                                        val if not torch.isnan(tensor_list[i]) else 0.0
                                    )

                                f1_v = get_val(f1s, idx)
                                prec_v = get_val(precisions, idx)
                                rec_v = get_val(recalls, idx)
                                fb_v = get_val(fbetas, idx)
                                fpr_v = 1.0 - get_val(specificities, idx)
                                tp_v, fp_v, tn_v, fn_v = (int(v) for v in count_rows[idx])
                                class_record = {
                                    "precision": prec_v,
                                    "recall": rec_v,
                                    "fpr": fpr_v,
                                    "f1": f1_v,
                                    self.fbeta_metric_name: fb_v,
                                    "tp": tp_v,
                                    "fp": fp_v,
                                    "tn": tn_v,
                                    "fn": fn_v,
                                    "support_positive": tp_v + fn_v,
                                    "support_negative": tn_v + fp_v,
                                }
                                per_class_records[cname] = class_record
                                for count_name in ("tp", "fp", "tn", "fn", "support_positive", "support_negative"):
                                    self.log(
                                        f"{split}/{count_name}_{cname}",
                                        class_record[count_name],
                                        on_step=False,
                                        on_epoch=True,
                                        prog_bar=False,
                                        sync_dist=True,
                                    )

                                self.log(
                                    f"{split}/f1_{cname}",
                                    f1_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/precision_{cname}",
                                    prec_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/recall_{cname}",
                                    rec_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/fpr_{cname}",
                                    fpr_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                                self.log(
                                    f"{split}/{self.fbeta_metric_name}_{cname}",
                                    fb_v,
                                    on_step=False,
                                    on_epoch=True,
                                    prog_bar=False,
                                    sync_dist=True,
                                )
                    out["per_class"] = per_class_records
                else:
                    out = {
                        "precision": 0.0,
                        "recall": 0.0,
                        "auroc": 0.0,
                        "fpr": 0.0,
                        "f1": 0.0,
                        self.fbeta_metric_name: 0.0,
                        "per_class": {},
                    }
            else:
                out = {
                    "precision": m["precision"].compute().item(),
                    "recall": m["recall"].compute().item(),
                    "auroc": m["auroc"].compute().item(),
                    "fpr": float(1.0 - m["specificity"].compute().item()),
                    "f1": m["f1"].compute().item(),
                    self.fbeta_metric_name: m["fbeta"].compute().item(),
                }
        except Exception as e:
            print(f"[Warning] Metric computation failed for {split}: {e}")
            out = {
                "precision": 0.0,
                "recall": 0.0,
                "auroc": 0.0,
                "fpr": 0.0,
                "f1": 0.0,
                self.fbeta_metric_name: 0.0,
            }

        for k, v in out.items():
            if k == "per_class":
                continue
            self.log(
                f"{split}/{k}",
                v,
                on_step=False,
                on_epoch=True,
                prog_bar=(split != "train"),
                sync_dist=True,
            )

        self.last_epoch_metrics[split] = out

        for metric in m.values():
            metric.reset()
        self._confusion_counts[split] = [[0, 0, 0, 0] for _ in range(max(len(self.target_names), 1))]

    def configure_optimizers(self):
        cfg = self.training_config
        optimizer_name = cfg.optimizer.lower()
        if optimizer_name == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        elif optimizer_name == "sgd":
            opt = torch.optim.SGD(self.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        elif optimizer_name == "muon":
            opt = build_muon_optimizer(
                self.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                momentum=cfg.momentum,
                nesterov=cfg.muon_nesterov,
                ns_steps=cfg.muon_ns_steps,
                adamw_betas=(float(cfg.muon_adamw_betas[0]), float(cfg.muon_adamw_betas[1])),
                adamw_eps=cfg.muon_adamw_eps,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer '{cfg.optimizer}' in finetuning training config. "
                f"Supported optimizers: adam, sgd, muon."
            )
        return opt


class EpochMetricsLogger(Callback):
    """
    Callback to log per-epoch metrics to CSV files.
    - epoch_metrics.csv: General metrics (macro averages, loss)
    """

    def __init__(self):
        self.epoch_metrics = []
        self.per_class_metrics = []
        self.csv_path = None

    def _record_finalized_epoch(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        if not getattr(trainer, "is_global_zero", True):
            return
        if trainer.logger is None:
            return
        log_dir = Path(trainer.logger.log_dir)
        if self.csv_path is None:
            self.csv_path = log_dir / "epoch_metrics.csv"
        history = getattr(pl_module, "finalized_epoch_metrics", [])
        while len(self.epoch_metrics) < len(history):
            record = history[len(self.epoch_metrics)]
            general_data = {"epoch": int(record["epoch"]) + 1}
            for split in ("train", "val"):
                for key, value in record.get(split, {}).items():
                    if key != "per_class" and isinstance(value, (int, float)):
                        general_data[f"{split}_{key}"] = value
            self.epoch_metrics.append(general_data)
            self.per_class_metrics.append(json.loads(json.dumps(record)))
        self._write_csv(self.csv_path, self.epoch_metrics)

    def on_train_epoch_end(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        """Wait until validation has finalized the epoch before snapshotting."""
        return None

    def on_validation_epoch_end(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        if getattr(trainer, "sanity_checking", False):
            return
        self._record_finalized_epoch(trainer, pl_module)

    def on_fit_end(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        if not getattr(trainer, "sanity_checking", False):
            self._record_finalized_epoch(trainer, pl_module)

    def _write_csv(self, path: Path, data_list: list[dict]):
        """Write metrics data to a CSV file."""
        if not data_list:
            return

        # Determine fieldnames
        fieldnames = ["epoch"]
        all_metrics: set[str] = set()
        for row in data_list:
            all_metrics.update(row.keys())
        all_metrics.discard("epoch")

        # Sort: train_ then val_
        train_metrics = sorted([m for m in all_metrics if m.startswith("train_")])
        val_metrics = sorted([m for m in all_metrics if m.startswith("val_")])
        fieldnames.extend(train_metrics + val_metrics)

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data_list)


class FinalMetricsWriter(Callback):
    """Write reports for the single globally selected checkpoint."""

    def on_fit_end(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        if not getattr(trainer, "is_global_zero", True):
            return
        if trainer.logger is None:
            raise RuntimeError("No logger configured; cannot write final metrics.")
        history = getattr(pl_module, "finalized_epoch_metrics", None)
        if history is None or not getattr(pl_module, "final_metrics_history_enabled", True):
            # Pretraining modules have a separate reporting lifecycle; preserve its
            # scalar artifact without applying the GNN global-best contract.
            payload = {
                "train": pl_module.last_epoch_metrics.get("train", {}),
                "val": pl_module.last_epoch_metrics.get("val", {}),
                "hparams": dict(pl_module.training_config.__dict__),
                "epoch": int(pl_module.current_epoch),
            }
            (Path(trainer.logger.log_dir) / "final_metrics.json").write_text(
                json.dumps(payload, indent=2)
            )
            return
        if not history:
            raise RuntimeError("No finalized validation history is available for final_metrics.json.")
        ckpt_cb = next(
            (cb for cb in trainer.callbacks
             if isinstance(cb, ModelCheckpoint) and cb.filename == "best_model"),
            None,
        )
        if ckpt_cb is None or ckpt_cb.monitor != f"val/{pl_module.fbeta_metric_name}" or ckpt_cb.mode != "max":
            raise RuntimeError(
                "Global checkpoint configuration is invalid: "
                f"monitor={None if ckpt_cb is None else ckpt_cb.monitor!r}, "
                f"mode={None if ckpt_cb is None else ckpt_cb.mode!r}, "
                f"expected=val/{pl_module.fbeta_metric_name!r}, mode='max'."
            )

        best_record = None
        best_value = float("-inf")
        for record in history:
            value = record.get("val", {}).get(pl_module.fbeta_metric_name)
            # Strictly larger only: ties retain the first (earliest) epoch,
            # matching ModelCheckpoint's save_top_k=1 behavior.
            if value is not None and value > best_value:
                best_value = float(value)
                best_record = record
        if best_record is None:
            raise RuntimeError(
                f"Finalized validation history has no {pl_module.fbeta_metric_name!r}: "
                f"epochs={[record.get('epoch') for record in history]}"
            )

        payload = {
            "train": best_record.get("train", {}),
            "val": best_record.get("val", {}),
            "hparams": dict(pl_module.training_config.__dict__),
            "epoch": int(best_record["epoch"]),
        }
        if getattr(pl_module, "is_multilabel", False):
            payload["per_class"] = {
                cname: {
                    split: best_record.get(split, {}).get("per_class", {}).get(cname, {})
                    for split in ("train", "val")
                }
                for cname in pl_module.target_names
            }
        (Path(trainer.logger.log_dir) / "final_metrics.json").write_text(
            json.dumps(payload, indent=2)
        )
        print(
            f"[FinalMetricsWriter] Identified best epoch {int(best_record['epoch']) + 1} "
            f"using val/{pl_module.fbeta_metric_name}={best_value:.4f}"
        )

    def on_test_end(self, trainer: ptl.Trainer, pl_module: ptl.LightningModule):
        if not getattr(trainer, "is_global_zero", True):
            return
        # GNNLitModule writes this only after its on_test_epoch_end finalization.
        # Other modules retain their pre-existing callback-owned scalar report.
        if hasattr(pl_module, "finalized_test_metrics"):
            return None
        if trainer.logger is None:
            raise RuntimeError("No logger configured; cannot write final test metrics.")
        payload = {
            "test": pl_module.last_epoch_metrics.get("test", {}),
            "epoch": int(pl_module.current_epoch),
        }
        (Path(trainer.logger.log_dir) / "final_test_metrics.json").write_text(
            json.dumps(payload, indent=2)
        )


def compute_class_weight_from_meta(
    meta: dict,
    false_negative_penalty: Union[float, Dict[str, float]] = 1.0,
    class_names: Optional[List[str]] = None,
):
    """
    Compute class weights from metadata written by the datamodule.
    Handles both binary/multi-class (returns weights for CrossEntropy)
    and multi-label (returns pos_weight for BCEWithLogitsLoss).
    """
    if not meta:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)

    is_multilabel = meta.get("is_multilabel", False)
    counts = meta.get("counts")
    if counts is None:
        counts = [] if is_multilabel else {}
    total = meta.get("total", 0)
    num_classes = meta.get("num_classes", 0)
    eps = 1e-6

    if total == 0:
        actual_num_classes = max(2, num_classes)
        if is_multilabel and class_names:
            actual_num_classes = max(actual_num_classes, len(class_names))
        return torch.tensor([1.0] * actual_num_classes, dtype=torch.float32)

    if is_multilabel:
        # For multi-label, counts is a list of positive counts per class
        # We return a pos_weight vector for BCEWithLogitsLoss
        pos_counts = np.array(counts, dtype=np.float64).ravel()
        num_classes_from_counts = len(pos_counts)

        # Robustness: use the actual length of counts if num_classes in meta is wrong or missing
        if num_classes <= 0 or (
            num_classes_from_counts > 0 and num_classes != num_classes_from_counts
        ):
            num_classes = num_classes_from_counts

        if num_classes == 0 and class_names:
            num_classes = len(class_names)

        weights = np.ones(num_classes, dtype=np.float32)

        for i in range(num_classes):
            if i < len(pos_counts):
                pos_c = pos_counts[i]
            else:
                pos_c = 0  # fallback if counts is shorter than expected
            neg_c = total - pos_c

            # Base weight: ratio of negative to positive
            if pos_c <= 0:
                w = 10.0  # fallback for extremely rare classes
            else:
                w = neg_c / (pos_c + eps)

            # Apply penalty
            penalty = 1.0
            if class_names and i < len(class_names):
                cname = class_names[i]
                top_level = CLASS_TO_TOPLEVEL.get(cname, cname)
                if isinstance(false_negative_penalty, dict):
                    penalty = false_negative_penalty.get(top_level, 1.0)
                else:
                    penalty = false_negative_penalty
            else:
                if not isinstance(false_negative_penalty, dict):
                    penalty = false_negative_penalty

            weights[i] = float(w * penalty)

        return torch.tensor(weights, dtype=torch.float32)

    else:
        # Binary or standard multi-class (CrossEntropy)
        # counts is a dict of {str(idx): count}
        if isinstance(counts, dict):
            norm_counts = {int(k): int(v) for k, v in counts.items()}
        else:
            norm_counts = {}

        # `meta.get` may return None when the key is present but the value is
        # None, so normalise to an int with a documented fallback (the negative
        # class defaults to the last index, which matches the binary
        # configuration used throughout this project).
        raw_neg_idx = meta.get("neg_idx", num_classes - 1)
        if raw_neg_idx is None:
            raw_neg_idx = num_classes - 1
        neg_idx: int = int(raw_neg_idx)

        raw_neg_count = meta.get("neg_count", norm_counts.get(neg_idx, 0))
        if raw_neg_count is None:
            raw_neg_count = 0
        neg_count: int = int(raw_neg_count)

        weights = np.ones(num_classes, dtype=np.float32)
        for i in range(num_classes):
            if i == neg_idx:
                weights[i] = 1.0
                continue

            c_count = norm_counts.get(i, 0)
            if c_count <= 0:
                w = 10.0
            else:
                w = neg_count / (c_count + eps)

            penalty = 1.0
            if class_names and i < len(class_names):
                cname = class_names[i]
                top_level = CLASS_TO_TOPLEVEL.get(cname, cname)
                if isinstance(false_negative_penalty, dict):
                    penalty = false_negative_penalty.get(top_level, 1.0)
                else:
                    penalty = false_negative_penalty
            else:
                if not isinstance(false_negative_penalty, dict):
                    penalty = false_negative_penalty

            weights[i] = float(w * penalty)

        return torch.tensor(weights, dtype=torch.float32)


def _normalize_checkpoint_state_dict_keys(
    state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Compatibility wrapper around the shared checkpoint key normalizer."""
    from ..model.checkpoint_metadata import normalize_state_dict

    return normalize_state_dict(state_dict)


def _load_stage1_export_model(lit: Any, checkpoint_path: str | Path, *, norm_vec_formula_elements: Any, max_dbe_val: Any) -> nn.Module:
    """Rebuild an uncompiled Stage-1 model and strictly restore the selected checkpoint."""
    from ..model.stage1_model import SpectralTokenRegressor
    if not hasattr(lit, "model") or not hasattr(lit, "model_config"):
        raise ValueError(f"Cannot restore Stage-1 export model from object={type(lit).__name__}; missing model/model_config.")
    live = lit.model
    if bool(getattr(live, "is_multi_target", False)):
        target_dim = {str(name): int(head.output_dim) for name, head in live.target_heads.items()}
    else:
        target_dim = int(live.fingerprint_head.output_dim)
    restored = SpectralTokenRegressor(
        config=lit.model_config,
        norm_vec_formula_elements=norm_vec_formula_elements,
        max_dbe_val=max_dbe_val,
        mask_logic=lit.model_config.mask_logic,
        target_dim=target_dim,
        projection_dim=lit.model_config.projection_dim,
        use_projection_head=live.projection_head is not None,
    )
    load_weights(restored, checkpoint_path, mode="strict")
    restored.eval()
    return restored


def load_weights(model: nn.Module, checkpoint_path: str | Any, mode: str):
    """
    Load weights into the model based on the mode.
    """
    from ..model.checkpoint_metadata import MaterializedCheckpoint, normalize_state_dict
    source_label = str(checkpoint_path.checkpoint_path if isinstance(checkpoint_path, MaterializedCheckpoint) else checkpoint_path)
    print(f"[load_weights] Loading weights from {source_label} with mode='{mode}'")
    if isinstance(checkpoint_path, MaterializedCheckpoint):
        new_state_dict = checkpoint_path.state_dict
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict")
        if state_dict is None:
            raise ValueError(
                "Checkpoint does not contain 'state_dict'; cannot load weights. "
                f"checkpoint_path={checkpoint_path}, keys={list(checkpoint.keys())}"
            )
        new_state_dict = normalize_state_dict(state_dict)

    if mode == "strict":
        model.load_state_dict(new_state_dict, strict=True)
        print("[load_weights] Strict load successful.")

    elif mode == "encoder_only":
        # Load only encoder weights from a pretraining checkpoint
        # Assumption: both source and target models have an 'encoder' attribute (SpectralTokenEncoder)
        encoder_dict = {
            k: v for k, v in new_state_dict.items() if k.startswith("encoder.")
        }

        if not encoder_dict:
            target_encoder_keys = sorted(
                key for key in model.state_dict() if key.startswith("encoder.")
            )
            raise ValueError(
                "No 'encoder.' keys found in checkpoint for encoder_only load; "
                f"checkpoint_path={checkpoint_path}, "
                f"target_encoder_keys={target_encoder_keys}"
            )

        target_encoder_keys = {
            key for key in model.state_dict() if key.startswith("encoder.")
        }
        source_encoder_keys = set(encoder_dict)
        matched_encoder_keys = source_encoder_keys & target_encoder_keys
        if not matched_encoder_keys:
            raise ValueError(
                "No encoder tensors matched the target model during encoder_only load. "
                f"checkpoint_path={checkpoint_path}, "
                f"source_encoder_keys={sorted(source_encoder_keys)}, "
                f"missing_target_encoder_keys={sorted(target_encoder_keys - source_encoder_keys)}, "
                f"unexpected_source_encoder_keys={sorted(source_encoder_keys - target_encoder_keys)}"
            )

        missing, unexpected = model.load_state_dict(encoder_dict, strict=False)
        loaded_encoder_keys = source_encoder_keys - set(unexpected)
        if not loaded_encoder_keys:
            raise ValueError(
                "No encoder tensors were accepted by the target model during encoder_only load. "
                f"checkpoint_path={checkpoint_path}, "
                f"missing_keys={sorted(missing)}, unexpected_keys={sorted(unexpected)}"
            )
        print(
            f"[load_weights] Encoder load complete (from pretrain). "
            f"Loaded encoder keys: {len(loaded_encoder_keys)}, "
            f"Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}"
        )
        # Missing classifier/head keys are expected for encoder_only.

    elif mode == "finetuned_encoder":
        # Load only encoder weights from a finetuned model (Stage 2 checkpoint)
        encoder_dict = {
            k: v for k, v in new_state_dict.items() if k.startswith("encoder.")
        }

        if not encoder_dict:
            raise ValueError(
                "No 'encoder.' keys found in finetuned checkpoint for finetuned_encoder load; "
                f"checkpoint_path={checkpoint_path}"
            )

        missing, unexpected = model.load_state_dict(encoder_dict, strict=False)
        print(
            f"[load_weights] Encoder load complete (from finetuned model). Missing keys: {len(missing)}, "
            f"Unexpected keys: {len(unexpected)}"
        )
        # We expect missing keys (the classifier head from the new model)

    elif mode == "finetuned_full":
        # Load full model (encoder + classifier) from a finetuned checkpoint
        # This loads everything and allows fine-tuning from a previous finetuned state
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        print(
            f"[load_weights] Full model load complete (from finetuned model). Missing keys: {len(missing)}, "
            f"Unexpected keys: {len(unexpected)}"
        )

    elif mode == "encoder_and_representation_head":
        from ..model.representation_checkpoint import load_encoder_and_representation_head
        if not isinstance(checkpoint_path, MaterializedCheckpoint):
            raise TypeError(
                "encoder_and_representation_head requires a caller-provided MaterializedCheckpoint; "
                f"received {type(checkpoint_path).__name__} from {source_label!r}."
            )
        load_encoder_and_representation_head(model, checkpoint_path)
        print("[load_weights] Coupled encoder and representation-head load complete.")
        return
    else:
        raise ValueError(
            f"Unsupported checkpoint load mode={mode!r}. Supported modes are: "
            "from_scratch, resume, encoder_only, strict, finetuned_encoder, "
            "finetuned_full, encoder_and_representation_head. checkpoint_path="
            f"{checkpoint_path!r}."
        )


def _compute_class_weights_from_labels(
    labels: torch.Tensor,
    false_negative_penalty: Union[float, Dict[str, float]] = 1.0,
    class_names: Optional[List[str]] = None,
) -> torch.Tensor:
    """
    Compute class weights from label distribution.

    Args:
        labels: Tensor of labels, shape (N,) for binary or (N, num_classes) for multi-label
        false_negative_penalty: Weight factor for false negatives (can be per-class dict)
        class_names: Optional list of class names for mapping per-class penalties

    Returns:
        Tensor of class weights
    """
    if labels.dim() == 1 or labels.size(1) == 1:
        # Binary classification
        n_pos = (labels == 1).sum().item()
        n_neg = (labels == 0).sum().item()
        total = n_pos + n_neg

        if n_pos == 0 or n_neg == 0:
            # Only one class present
            return None

        # Compute weights
        weight_pos = total / (2.0 * n_pos)
        weight_neg = total / (2.0 * n_neg)

        # Apply false negative penalty
        if isinstance(false_negative_penalty, dict):
            penalty = false_negative_penalty.get("positive", 1.0)
        else:
            penalty = false_negative_penalty

        weight_pos *= penalty

        return torch.tensor([weight_neg, weight_pos], dtype=torch.float32)
    else:
        # Multi-label classification
        num_classes = labels.size(1)
        weights = []

        for i in range(num_classes):
            n_pos = (labels[:, i] == 1).sum().item()
            n_neg = (labels[:, i] == 0).sum().item()
            total = n_pos + n_neg

            if n_pos == 0 or n_neg == 0:
                # Only one class present for this label
                weights.append(1.0)
                continue

            # Compute weight for positive class
            weight_pos = total / (2.0 * n_pos)
            weight_neg = total / (2.0 * n_neg)

            # Apply false negative penalty
            if isinstance(false_negative_penalty, dict):
                if class_names is not None:
                    class_name = class_names[i] if i < len(class_names) else f"class_{i}"
                    penalty = false_negative_penalty.get(class_name, 1.0)
                else:
                    # false_negative_penalty is a per-class dict but we have no
                    # class_names to look up the penalty - fall back to neutral
                    # weight of 1.0. Raising here would break the contract of
                    # `_compute_class_weights_from_labels` which promises to
                    # return a tensor for valid label inputs.
                    penalty = 1.0
            else:
                penalty = float(false_negative_penalty)

            # The weight ratio between positive and negative
            weight_ratio = weight_pos / weight_neg * penalty
            weights.append(weight_ratio)

        return torch.tensor(weights, dtype=torch.float32)


def _load_pretraining_head_from_checkpoint(
    checkpoint_path: str,
    norm_vec: torch.Tensor,
    max_dbe: torch.Tensor,
    mask_logic: str,
    device: str = "cpu",
) -> nn.Module:
    """Compatibility wrapper around the canonical representation loader."""
    from ..model.checkpoint_metadata import materialize_checkpoint, resolve_checkpoint_source
    from ..model.representation_checkpoint import build_representation_head

    materialized = materialize_checkpoint(resolve_checkpoint_source(checkpoint_path))
    return build_representation_head(materialized, norm_vec, max_dbe, device=device)


def _log_class_metrics(class_name: str, class_idx: int, metrics: Dict[str, dict]) -> None:
    """Log a one-line summary of per-class metrics immediately after fitting."""
    parts: List[str] = []
    for split in ("train", "val", "test"):
        m = metrics.get(split)
        if m is not None and m.get("f1") is not None:
            parts.append(f"{split}_f1={m['f1']:.4f}")
        elif m is not None:
            parts.append(f"{split}_f1=N/A")
    summary = " ".join(parts)
    logger.info(f"[{class_name}] [{class_idx}] Metrics -> {summary}")


def _save_incremental_metrics(ckpt_dir: Path, per_class_metrics: Dict[str, dict]) -> None:
    """Save per_class_metrics incrementally so partial results survive crashes."""
    out_path = ckpt_dir / "per_class_metrics.json"
    try:
        with open(out_path, "w") as fh:
            json.dump(per_class_metrics, fh, indent=2, default=str)
    except Exception:
        logger.warning(f"Failed to save incremental metrics to {out_path}")


def _canonicalize_keyed_values(values: np.ndarray, ids: np.ndarray, association: Any, split: str) -> np.ndarray:
    """Align one keyed value array to canonical association order."""
    values = np.asarray(values)
    ids = np.asarray(ids, dtype=np.int64)
    if values.shape[0] != ids.shape[0]:
        raise ValueError(f"Keyed extraction values split={split!r} row mismatch: values_shape={values.shape}, ids_shape={ids.shape}.")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Keyed extraction values split={split!r} have duplicate spectrum IDs: count={len(ids)}, unique={len(np.unique(ids))}.")
    canonical_ids = np.asarray(association.spectrum_id, dtype=np.int64)
    if len(np.unique(canonical_ids)) != len(canonical_ids) or len(canonical_ids) != len(ids):
        raise ValueError(f"Keyed extraction association mismatch split={split!r}: canonical_rows={len(canonical_ids)}, canonical_unique={len(np.unique(canonical_ids))}, value_rows={len(ids)}.")
    positions = {int(spectrum_id): index for index, spectrum_id in enumerate(ids.tolist())}
    missing = [int(spectrum_id) for spectrum_id in canonical_ids if int(spectrum_id) not in positions]
    if missing:
        raise ValueError(f"Keyed extraction values split={split!r} do not cover canonical spectrum IDs: missing_ids={missing[:5]}.")
    return values[np.asarray([positions[int(spectrum_id)] for spectrum_id in canonical_ids], dtype=np.int64)]


def _canonicalize_extraction_rows(
    split: str,
    X: np.ndarray,
    y: np.ndarray,
    pt: np.ndarray,
    ids: np.ndarray,
    mol_labels: Optional[np.ndarray],
    association: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Restore every extracted array to the canonical LMDB spectrum-key order.

    Arrays produced by caches, dataloaders, and classifier backends are never
    aligned by their incidental row order.  ``association`` is the sole order
    authority; duplicate, missing, and extra spectrum keys are rejected.
    """
    ids = np.asarray(ids, dtype=np.int64)
    arrays = {"X": np.asarray(X), "y": np.asarray(y), "possible_targets": np.asarray(pt)}
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Extraction split={split!r} has non-unique spectrum IDs: shape={ids.shape}, unique={len(np.unique(ids))}.")
    if len(association.spectrum_id) != len(ids):
        raise ValueError(f"Extraction split={split!r} association row count mismatch: association={len(association.spectrum_id)}, extracted={len(ids)}.")
    index_by_id = {int(sid): index for index, sid in enumerate(ids.tolist())}
    order = association.align_values(index_by_id)
    order_np = np.asarray(order, dtype=np.int64)
    for name, values in arrays.items():
        if len(values) != len(ids):
            raise ValueError(f"Extraction split={split!r} array {name!r} row count mismatch: rows={len(values)}, spectrum_ids={len(ids)}.")
        arrays[name] = values[order_np]
    ordered_ids = ids[order_np]
    ordered_mol = None
    if mol_labels is not None:
        mol_labels = np.asarray(mol_labels, dtype=np.int64)
        if len(mol_labels) != len(ids):
            raise ValueError(f"Extraction split={split!r} mol_label row count mismatch: mol_labels={len(mol_labels)}, spectrum_ids={len(ids)}.")
        ordered_mol = mol_labels[order_np]
    if not np.array_equal(ordered_ids, np.asarray(association.spectrum_id, dtype=np.int64)):
        raise ValueError(f"Extraction split={split!r} failed canonical spectrum ordering: first_ids={ordered_ids[:5].tolist()}, expected={list(association.spectrum_id[:5])}.")
    return arrays["X"], arrays["y"], arrays["possible_targets"], ordered_ids, ordered_mol


def _pool_classifier_embedding_results(
    results: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    pooling_strategy: Optional[str],
    associations: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Apply the single molecule-pooling epilogue to cache and live results."""
    from src.utils.pooling import pool_embeddings_numpy, reduce_labels_by_mol_numpy

    for split, (X, y, pt, ids, mol_labels) in results.items():
        if associations is not None:
            if split not in associations:
                raise ValueError(f"Missing canonical association for extraction split={split!r}; available={sorted(associations)!r}.")
            X, y, pt, ids, mol_labels = _canonicalize_extraction_rows(split, X, y, pt, ids, mol_labels, associations[split])
            results[split] = (X, y, pt, ids, mol_labels)
        lengths = {"X": len(X), "y": len(y), "possible_targets": len(pt), "ids": len(ids)}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Embedding alignment failed for split={split}: lengths={lengths}. "
                "All cached/live arrays must describe the same rows."
            )
        if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(pt).all():
            raise ValueError(
                f"Non-finite cached/live classifier arrays for split={split}: "
                f"X_shape={X.shape}, y_shape={y.shape}, possible_targets_shape={pt.shape}."
            )
        if len(np.unique(ids)) != len(ids):
            raise ValueError(
                f"Spectrum IDs for split={split} are not unique: count={len(ids)}, "
                f"unique={len(np.unique(ids))}."
            )
        if pooling_strategy is None:
            continue
        if mol_labels is None:
            raise ValueError(
                f"pooling_strategy='{pooling_strategy}' requires non-null mol_label values "
                f"for split={split}, but mol_labels is None."
            )
        if len(mol_labels) != len(X) or not np.isfinite(mol_labels).all():
            raise ValueError(
                f"Invalid mol_label alignment for split={split}: X_rows={len(X)}, "
                f"mol_label_rows={len(mol_labels)}, finite={bool(np.isfinite(mol_labels).all())}."
            )
        X_pooled, mol_unique = pool_embeddings_numpy(X, mol_labels, pooling_strategy)
        y_pooled, pt_pooled = reduce_labels_by_mol_numpy(y, pt, mol_labels)
        if len(mol_unique) != len(X_pooled) or len(mol_unique) != len(y_pooled):
            raise ValueError(
                f"Molecule pooling alignment failed for split={split}: "
                f"pooled_X={X_pooled.shape}, pooled_y={y_pooled.shape}, pooled_ids={mol_unique.shape}."
            )
        if len(np.unique(mol_unique)) != len(mol_unique):
            raise ValueError(
                f"Pooled molecule IDs for split={split} are not unique: "
                f"count={len(mol_unique)}, unique={len(np.unique(mol_unique))}."
            )
        results[split] = (X_pooled, y_pooled, pt_pooled, mol_unique.astype(np.int64), mol_unique.astype(np.int64))
        logger.info(
            f"[_extract_embeddings] Pooled {split}: X={X_pooled.shape}, y={y_pooled.shape}, "
            f"mol_labels={mol_unique.shape} (strategy='{pooling_strategy}')"
        )
    return results


def _apply_embedding_fidelity_fraction(
    results: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    raw_targets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    fraction: float,
    pooling_strategy: Optional[str],
    associations: Optional[Mapping[str, Any]] = None,
    *,
    expected_dim: int,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Pool raw predictions, then mix them with pooled targets.

    ``results`` must contain raw predicted embeddings. Keeping this epilogue
    after cache writes ensures a fraction run can never persist its mixed
    representation for a later fraction.
    """
    from src.training.embedding_ablation import mix_embeddings_numpy, pool_consistent_targets_numpy

    pooled = _pool_classifier_embedding_results(results, pooling_strategy, associations)
    if pooling_strategy != "mean":
        raise ValueError(
            "Embedding-fidelity mixing requires mean molecule pooling; "
            f"got pooling_strategy={pooling_strategy!r}."
        )
    for split, (X, y, pt, ids, mol_labels) in pooled.items():
        if mol_labels is None or split not in raw_targets:
            raise ValueError(
                f"Embedding-fidelity mixing requires raw molecule targets for split={split!r}; "
                f"mol_labels={mol_labels!r}, target_splits={sorted(raw_targets)!r}."
            )
        target_rows, target_molecules = raw_targets[split]
        target = pool_consistent_targets_numpy(target_rows, target_molecules)
        if target.shape != X.shape:
            raise ValueError(
                f"Embedding-fidelity pooled target shape mismatch for split={split}: "
                f"predicted_shape={X.shape!r}, target_shape={target.shape!r}."
            )
        mixed = mix_embeddings_numpy(X, target, fraction, expected_dim=expected_dim)
        pooled[split] = (mixed, y, pt, ids, mol_labels)
    return pooled


def _stage1_profile_feature(
    profile: Mapping[str, Any], embedding_source: str, fidelity_target: Any,
    requested_target: str | None = None,
) -> tuple[str, int]:
    """Resolve profile columns using the Stage-1 export target contract."""
    if embedding_source == "encoder":
        return "encoder_embedding", int(profile["encoder_dim"])
    targets = tuple(profile["targets"])
    if fidelity_target is not None:
        target = fidelity_target.target_name
    elif requested_target is not None:
        target = requested_target
    elif len(targets) == 1:
        target = targets[0]
    else:
        raise ValueError(
            f"Stage-1 {embedding_source!r} cache needs an explicit target for a multi-target profile; "
            f"available_targets={targets!r}."
        )
    columns_key, dims_key = (
        ("output_columns", "output_dims") if embedding_source == "head"
        else ("hidden_columns", "hidden_dims") if embedding_source == "last_hidden_layer"
        else (None, None)
    )
    if columns_key is None:
        raise ValueError(f"Unsupported Stage-1 embedding source={embedding_source!r}.")
    try:
        return str(profile[columns_key][target]), int(profile[dims_key][target])
    except KeyError as exc:
        raise ValueError(
            f"Stage-1 profile lacks selected {embedding_source!r} target={target!r}; "
            f"available_targets={targets!r}."
        ) from exc


def _extract_deferred_embeddings_for_classifier(
    model: SimpleTokenClassifier,
    datamodule: SpectralLightningDataModule,
    training_cfg: FinetuneTrainingConfig,
    device: str,
    materialized_checkpoint: Any,
    split_identity: Optional[Mapping[str, Any]],
    scratch_dir: Path,
) -> Dict[str, Tuple[Any, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Prepare scalar metadata and keyed raw-feature stores without split matrices.

    Live batches already carry labels/masks in configured target order; annotation
    parquet retains canonical ``FLAT_CLASSES`` order. Raw feature stores contain
    no selected label columns, so projection is determined by the metadata source.
    """
    from torch.utils.data import DataLoader
    from src.embedding_store import ParquetEmbeddingSource, ParquetEmbeddingWriter
    from src.utils.pooling import reduce_labels_by_mol_numpy

    scratch_dir.mkdir(parents=True, exist_ok=True)
    classifier = model.config.classifier
    embedding_source = classifier.embedding_source
    pooling_strategy = classifier.pooling_strategy
    if pooling_strategy not in (None, "mean"):
        raise ValueError(f"Deferred extraction supports mean or no pooling, got {pooling_strategy!r}.")
    fraction = classifier.ablation_ground_truth_embedding_fraction
    fidelity_target = model.fidelity_target
    if fraction is not None and (embedding_source != "head" or pooling_strategy != "mean" or fidelity_target is None):
        raise ValueError("Deferred fidelity extraction requires validated head provenance and mean pooling.")
    emb_col = {"encoder": "encoder_embedding", "last_hidden_layer": "last_hidden_layer_embedding", "head": "head_output"}.get(embedding_source, f"embedding_{embedding_source}")
    ann_col = annotation_column_name(training_cfg.train_annotation)
    project_all_classes = (
        training_cfg.train_annotation == "all_classes"
        and training_cfg.target_classes is not None
        and len(training_cfg.target_classes) > 0
    )
    target_indices = (
        [FLAT_CLASSES.index(name) for name in training_cfg.target_classes]
        if project_all_classes
        else None
    )
    target_col = None
    fidelity_target_name = None
    fidelity_target_dim = None
    if fraction is not None:
        if fidelity_target is None:
            raise ValueError("Deferred fidelity extraction lacks validated target provenance.")
        fidelity_target_name = fidelity_target.target_name
        fidelity_target_dim = int(fidelity_target.output_dim)
        target_col = annotation_column_name(fidelity_target_name)
    output_dim = int(model.embedding_dim_for_source(embedding_source))
    required_splits = ("train", "test") if (split_identity or {}).get("split_validation") == "absent" else ("train", "val", "test")
    associations = {split: datamodule.engine.dataset_index_association(split) for split in required_splits}
    source_dir = (Path(training_cfg.precomputed_embeddings_path) if training_cfg.precomputed_embeddings_path is not None
                  else Path(training_cfg.checkpoint_path).parent / "precomputed_embeddings" if training_cfg.checkpoint_path is not None else None)
    save_dir = source_dir
    stage1_cache = False
    if source_dir is not None and (source_dir / "manifest.json").is_file():
        try:
            stage1_payload = json.loads((source_dir / "manifest.json").read_text())
        except (OSError, json.JSONDecodeError):
            stage1_payload = {}
        stage1_cache = "profile" in stage1_payload and "role_artifacts" in stage1_payload
        if stage1_cache:
            save_dir = source_dir.with_name("classifier_features")
    cache_dir = save_dir if save_dir is not None and save_dir.is_dir() else source_dir
    expected_manifest = None
    if save_dir is not None and training_cfg.checkpoint_path is not None and materialized_checkpoint is not None:
        source = materialized_checkpoint.source
        expected_manifest = {
            "schema_version": 2 if required_splits == ("train", "test") else 1,
            "required_splits": list(required_splits), "checkpoint_path": str(source.checkpoint_path),
            "checkpoint_sha256": source.checkpoint_sha256, "metadata_path": str(source.metadata_path),
            "metadata_sha256": source.metadata_sha256, "embedding_source": embedding_source,
            "output_dim": output_dim, "split_dir": str(Path(datamodule.split_dir).expanduser().resolve()),
            "split_manifest_schema": (split_identity or {}).get("split_manifest_schema"),
            "split_publication_id": (split_identity or {}).get("split_publication_id"),
            "split_manifest_id": (split_identity or {}).get("split_manifest_id"),
            "split_assignment_digest": (split_identity or {}).get("split_assignment_digest"),
        }
    if cache_dir is not None and any((cache_dir / f"{split}_embeddings.parquet").exists() for split in associations):
        if training_cfg.checkpoint_path is None or materialized_checkpoint is None:
            raise ValueError("Precomputed embedding Parquets require canonical checkpoint provenance.")
    cache_valid = False
    if cache_dir is not None and expected_manifest is not None and all((cache_dir / f"{s}_embeddings.parquet").is_file() for s in associations):
        try:
            cached_manifest = json.loads((cache_dir / "manifest.json").read_text())
            profile = cached_manifest.get("profile")
            if profile is None:
                cache_valid = all(cached_manifest.get(k) == v for k, v in expected_manifest.items())
            else:
                profile_column, profile_dim = _stage1_profile_feature(
                    profile, embedding_source, fidelity_target,
                )
                cache_valid = all(
                    cached_manifest.get(k) == v for k, v in expected_manifest.items()
                    if k not in {"output_dim", "embedding_source"}
                )
                cache_valid = cache_valid and (
                    profile_column == emb_col
                    and profile_dim == output_dim
                    and isinstance(cached_manifest.get("role_artifacts"), dict)
                )
            if required_splits == ("train", "test"):
                cache_valid = cache_valid and not (cache_dir / "val_embeddings.parquet").exists()
            if cache_valid:
                for split in associations:
                    if emb_col not in pl.scan_parquet(cache_dir / f"{split}_embeddings.parquet").collect_schema():
                        cache_valid = False
                        break
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            cache_valid = False

    staging_dir = (save_dir.with_name(save_dir.name + ".tmp") if save_dir is not None else scratch_dir / "raw")
    live_metadata = {}
    if not cache_valid:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        model.to(device)
        for param in model.parameters():
            param.requires_grad = False
        try:
            datasets = {"train": datamodule.train_dataset, "val": datamodule.val_dataset, "test": datamodule.test_dataset}
            for split, association in associations.items():
                dataset = datasets[split]
                if dataset is None or len(dataset) == 0:
                    if split == "test" and required_splits == ("train", "test"):
                        empty_writer = ParquetEmbeddingWriter(staging_dir / f"{split}_embeddings.parquet", emb_col, output_dim)
                        empty_writer.finish(np.asarray(association.spectrum_id, dtype=np.int64))
                        if fraction is not None:
                            if fidelity_target_dim is None:
                                raise ValueError("Deferred fidelity extraction lacks a validated target dimension.")
                            empty_target_writer = ParquetEmbeddingWriter(
                                scratch_dir / "fidelity-targets" / f"{split}_targets.parquet",
                                "ground_truth_target", fidelity_target_dim,
                            )
                            empty_target_writer.finish(np.asarray(association.spectrum_id, dtype=np.int64))
                        train_ids, train_y, train_possible, train_molecules = live_metadata["train"]
                        live_metadata[split] = (
                            np.empty((0,), dtype=np.int64),
                            np.empty((0,) + train_y.shape[1:], dtype=np.float32),
                            np.empty((0,) + train_possible.shape[1:], dtype=np.float32),
                            np.empty((0,), dtype=np.int64) if train_molecules is not None else None,
                        )
                    continue
                writer = ParquetEmbeddingWriter(staging_dir / f"{split}_embeddings.parquet", emb_col, output_dim)
                metadata_ids, metadata_y, metadata_possible, metadata_molecules = [], [], [], []
                possible_present = True
                target_writer = None
                if fraction is not None:
                    if fidelity_target_dim is None:
                        raise ValueError("Deferred fidelity extraction lacks a validated target dimension.")
                    target_dir = scratch_dir / "fidelity-targets"
                    target_writer = ParquetEmbeddingWriter(
                        target_dir / f"{split}_targets.parquet", "ground_truth_target", fidelity_target_dim
                    )
                try:
                    loader = DataLoader(dataset, batch_size=datamodule.batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate)
                    with torch.no_grad():
                        for batch in loader:
                            batch = batch.to(device)
                            features = model.get_embedding(batch).detach().cpu().numpy()
                            batch_ids = batch.spectrum_id.detach().cpu().numpy()
                            writer.write(batch_ids, features)
                            batch_y = batch.y.detach().cpu().numpy()
                            if not project_all_classes and batch_y.ndim == 2 and batch_y.shape[1] == 1:
                                batch_y = batch_y.squeeze(1)
                            metadata_ids.append(batch_ids)
                            metadata_y.append(batch_y.astype(np.float32, copy=False))
                            if batch.possible_targets is not None:
                                batch_possible = batch.possible_targets.detach().cpu().numpy()
                                if not project_all_classes and batch_possible.ndim == 2 and batch_possible.shape[1] == 1:
                                    batch_possible = batch_possible.squeeze(1)
                                metadata_possible.append(batch_possible.astype(np.float32, copy=False))
                            else:
                                possible_present = False
                            if pooling_strategy is not None:
                                metadata_molecules.append(batch.mol_label.detach().cpu().numpy().astype(np.int64, copy=False))
                            if target_writer is not None:
                                if batch.multi_y is None or fidelity_target_name not in batch.multi_y:
                                    raise ValueError(
                                        f"Deferred fidelity extraction requires batch.multi_y[{fidelity_target_name!r}]; "
                                        f"available_targets={sorted(batch.multi_y or {})!r}."
                                    )
                                target_values = batch.multi_y[fidelity_target_name].detach().cpu().numpy()
                                target_writer.write(batch_ids, target_values)
                                del target_values
                            del batch_ids, features, batch, batch_y
                    if not possible_present:
                        possible_values = np.ones_like(np.concatenate(metadata_y))
                    else:
                        possible_values = np.concatenate(metadata_possible).astype(np.float32, copy=False)
                    live_metadata[split] = (
                        np.concatenate(metadata_ids).astype(np.int64, copy=False),
                        np.concatenate(metadata_y).astype(np.float32, copy=False),
                        possible_values,
                        np.concatenate(metadata_molecules).astype(np.int64, copy=False) if metadata_molecules else None,
                    )
                    expected_ids = np.asarray(association.spectrum_id, dtype=np.int64)
                    writer.finish(expected_ids)
                    if target_writer is not None:
                        target_writer.finish(expected_ids)
                except BaseException:
                    writer.abort()
                    if target_writer is not None:
                        target_writer.abort()
                    raise
                finally:
                    del loader
            feature_dir = staging_dir
        except BaseException:
            if staging_dir.exists() and (save_dir is not None or staging_dir != scratch_dir):
                shutil.rmtree(staging_dir)
            raise
        finally:
            model.cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        feature_dir = cache_dir
    if feature_dir is None:
        raise ValueError("Deferred extraction did not resolve a raw-feature store directory.")

    try:
        results = {}
        # Metadata is deliberately narrow and comes from the batches that produced
        # each cold raw feature store; cache hits use persisted annotations instead.
        for split, association in associations.items():
            annotation_path = Path(datamodule.lmdb_dir) / f"{split}.parquet"
            ann_scan = pl.scan_parquet(annotation_path) if cache_valid else None
            schema = ann_scan.collect_schema() if ann_scan is not None else pl.Schema()
            required = ["spectrum_id", ann_col]
            if "possible_targets" in schema:
                required.append("possible_targets")
            if pooling_strategy is not None:
                required.append("mol_label")
            if cache_valid:
                missing_columns = [col for col in required if col not in schema]
                if missing_columns:
                    raise ValueError(f"Deferred metadata columns missing for split={split}: missing={missing_columns}, available={schema.names()}.")
            canonical_ids = np.asarray(association.spectrum_id, dtype=np.int64)
            if cache_valid:
                assert ann_scan is not None
                if target_col is not None and target_col not in schema:
                    raise ValueError(f"Cached fidelity target column missing for split={split}: required={target_col!r}, available={schema.names()}.")
                annotation_ids = ann_scan.select("spectrum_id").collect()["spectrum_id"].to_numpy().astype(np.int64, copy=False)
                missing_ids = np.setdiff1d(canonical_ids, annotation_ids)[:5].tolist()
                extra_ids = np.setdiff1d(annotation_ids, canonical_ids)[:5].tolist()
                if len(annotation_ids) != len(canonical_ids) or len(np.unique(annotation_ids)) != len(annotation_ids) or missing_ids or extra_ids:
                    raise ValueError(f"Deferred annotation coverage mismatch split={split}: association_rows={len(canonical_ids)}, annotation_rows={len(annotation_ids)}, unique_annotation_ids={len(np.unique(annotation_ids))}, missing_ids={missing_ids}, extra_ids={extra_ids}.")
                ordered = (pl.DataFrame({"spectrum_id": canonical_ids, "__ordinal": np.arange(len(canonical_ids), dtype=np.int64)})
                           .lazy().join(ann_scan.select(required), on="spectrum_id", how="left").sort("__ordinal").collect())
                if ordered.height != len(canonical_ids) or ordered[ann_col].null_count():
                    raise ValueError(f"Deferred metadata coverage mismatch for split={split}: expected_rows={len(canonical_ids)}, observed_rows={ordered.height}, null_labels={ordered[ann_col].null_count()}.")
                yraw = ordered[ann_col].to_list()
                first = next((value for value in yraw if value is not None), None)
                if not yraw:
                    train_sample = pl.read_parquet(Path(datamodule.lmdb_dir) / "train.parquet")[ann_col][0]
                    sample_array = np.asarray(train_sample)
                    y = np.empty((0, sample_array.size), dtype=np.float32) if sample_array.ndim else np.empty((0,), dtype=np.float32)
                else:
                    y = np.vstack(yraw).astype(np.float32) if first is not None and hasattr(first, "__len__") and not isinstance(first, (str, bytes)) else np.asarray(yraw, dtype=np.float32)
                if project_all_classes:
                    expected_width = len(FLAT_CLASSES)
                    if y.ndim != 2 or y.shape[1] != expected_width:
                        raise ValueError(
                            f"Deferred target shape mismatch split={split}, source=cached annotations, field={ann_col!r}, "
                            f"observed_shape={y.shape}, expected_width={expected_width}, configured_names={training_cfg.target_classes!r}."
                        )
                if "possible_targets" in ordered.columns:
                    praw = ordered["possible_targets"].to_list()
                    pfirst = next((value for value in praw if value is not None), None)
                    if not praw:
                        possible = np.empty_like(y)
                    else:
                        possible = np.vstack(praw).astype(np.float32) if pfirst is not None and hasattr(pfirst, "__len__") and not isinstance(pfirst, (str, bytes)) else np.asarray(praw, dtype=np.float32)
                else:
                    possible = np.ones_like(y)
                if project_all_classes:
                    expected_width = len(FLAT_CLASSES)
                    if possible.ndim != 2 or possible.shape[1] != expected_width:
                        raise ValueError(
                            f"Deferred target shape mismatch split={split}, source=cached annotations, field='possible_targets', "
                            f"observed_shape={possible.shape}, expected_width={expected_width}, configured_names={training_cfg.target_classes!r}."
                        )
                    possible = possible[:, target_indices]
                    y = y[:, target_indices]
            else:
                raw_ids, y, possible, raw_molecules = live_metadata[split]
                y = _canonicalize_keyed_values(y, raw_ids, association, split)
                possible = _canonicalize_keyed_values(possible, raw_ids, association, split)
                if project_all_classes:
                    expected_width = len(training_cfg.target_classes)
                    for field, values in ((ann_col, y), ("possible_targets", possible)):
                        if values.ndim != 2 or values.shape[1] != expected_width:
                            raise ValueError(
                                f"Deferred target shape mismatch split={split}, source=live batches, field={field!r}, "
                                f"observed_shape={values.shape}, expected_width={expected_width}, configured_names={training_cfg.target_classes!r}."
                            )
                if raw_molecules is not None:
                    raw_molecules = _canonicalize_keyed_values(raw_molecules, raw_ids, association, split)
                ordered = pl.DataFrame({"spectrum_id": canonical_ids})
                if raw_molecules is not None:
                    ordered = ordered.with_columns(pl.Series("mol_label", raw_molecules))
            if pooling_strategy is not None and ordered["mol_label"].null_count():
                raise ValueError(f"Deferred molecule metadata contains null mol_label values: split={split}, nulls={ordered['mol_label'].null_count()}, rows={ordered.height}.")
            molecules = ordered["mol_label"].to_numpy().astype(np.int64) if pooling_strategy is not None else None
            if molecules is not None:
                y, possible = reduce_labels_by_mol_numpy(y, possible, molecules)
                classifier_ids = np.unique(molecules)
            else:
                classifier_ids = canonical_ids
            target_path = None
            target_column_source = None
            if target_col is not None:
                if cache_valid:
                    target_path, target_column_source = annotation_path, target_col
                else:
                    target_path = scratch_dir / "fidelity-targets" / f"{split}_targets.parquet"
                    target_column_source = "ground_truth_target"
            source = ParquetEmbeddingSource(
                feature_dir / f"{split}_embeddings.parquet", emb_col, output_dim,
                classifier_ids, canonical_ids, molecules, pooling_strategy,
                target_path=target_path, target_column=target_column_source,
                target_dim=None if fidelity_target is None else fidelity_target.output_dim,
                fidelity_fraction=fraction,
            )
            if len(y) != source.shape[0] or len(possible) != source.shape[0]:
                raise ValueError(f"Deferred metadata/source alignment mismatch split={split}: source={source.shape}, y={y.shape}, possible={possible.shape}.")
            results[split] = (source, y, possible, classifier_ids, classifier_ids if molecules is not None else None)
        if not cache_valid and save_dir is not None:
            if expected_manifest is None:
                raise ValueError("Embedding cache publication requires canonical checkpoint provenance.")
            (staging_dir / "manifest.json").write_text(json.dumps(expected_manifest, indent=2) + "\n")
            backup = save_dir.with_name(save_dir.name + ".old")
            if backup.exists():
                shutil.rmtree(backup)
            had_previous_cache = save_dir.exists()
            if had_previous_cache:
                save_dir.replace(backup)
            try:
                staging_dir.replace(save_dir)
            except BaseException:
                if had_previous_cache and backup.exists() and not save_dir.exists():
                    backup.replace(save_dir)
                raise
            for feature_source, *_ in results.values():
                feature_source.path = save_dir / feature_source.path.name
            if backup.exists():
                shutil.rmtree(backup)
        return results
    except BaseException:
        if not cache_valid and save_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise


def _extract_embeddings_for_classifier(
    model: SimpleTokenClassifier,
    datamodule: SpectralLightningDataModule,
    training_cfg: FinetuneTrainingConfig,
    device: str,
    materialized_checkpoint: Any = None,
    split_identity: Optional[Mapping[str, Any]] = None,
    *,
    deferred_features: bool = False,
    scratch_dir: Optional[Path] = None,
) -> Dict[str, Tuple[Any, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Extract embeddings and labels from all splits for non-MLP classifiers.

    Returns a dict with keys ``train``, ``val``, ``test``.  Each value is a
    tuple ``(X, y, pt, ids, mol_labels)`` where:
    - ``X``  : embedding matrix  (n_samples, embed_dim)
    - ``y``  : labels            (n_samples, n_classes) or (n_samples,)
    - ``pt`` : possible_targets  (n_samples, n_classes) or (n_samples,)
    - ``ids``: spectrum_ids      (n_samples,)
    - ``mol_labels``: molecule labels (n_samples,) or None when pooling is off
    """
    if deferred_features:
        if scratch_dir is None:
            raise ValueError("Deferred embedding extraction requires a caller-owned scratch_dir.")
        return _extract_deferred_embeddings_for_classifier(
            model, datamodule, training_cfg, device, materialized_checkpoint,
            split_identity, Path(scratch_dir),
        )

    # ------------------------------------------------------------------
    # Fast path: load precomputed embeddings from Stage 1
    # ------------------------------------------------------------------
    no_validation = (split_identity or {}).get("split_validation") == "absent"
    embedding_source = model.config.classifier.embedding_source
    pooling_strategy = model.config.classifier.pooling_strategy
    ablation_fraction = model.config.classifier.ablation_ground_truth_embedding_fraction
    if ablation_fraction is not None and (embedding_source != "head" or pooling_strategy != "mean"):
        raise ValueError(
            "Embedding-fidelity extraction requires embedding_source='head' and pooling_strategy='mean'; "
            f"got embedding_source={embedding_source!r}, pooling_strategy={pooling_strategy!r}."
        )
    fidelity_target = model.fidelity_target
    if ablation_fraction is not None and fidelity_target is None:
        raise ValueError("Active embedding-fidelity extraction lacks validated head target provenance.")
    ablation_target_col = annotation_column_name(fidelity_target.target_name) if fidelity_target is not None else None
    emb_col = {"encoder": "encoder_embedding", "last_hidden_layer": "last_hidden_layer_embedding", "head": "head_output"}.get(embedding_source, f"embedding_{embedding_source}")
    required_splits = ("train", "test") if no_validation else ("train", "val", "test")
    associations = {
        split: datamodule.engine.dataset_index_association(split)
        for split in required_splits
    }

    # Determine where to look for precomputed embeddings.
    # The primary location is always <encoder_checkpoint_dir>/precomputed_embeddings.
    # An explicit override via precomputed_embeddings_path is respected.
    if training_cfg.precomputed_embeddings_path is not None:
        embeddings_dir = Path(training_cfg.precomputed_embeddings_path)
        dir_source = "precomputed_embeddings_path config override"
    elif training_cfg.checkpoint_path is not None:
        encoder_ckpt_dir = Path(training_cfg.checkpoint_path).parent
        embeddings_dir = encoder_ckpt_dir / "precomputed_embeddings"
        dir_source = f"encoder checkpoint dir ({encoder_ckpt_dir})"
    else:
        embeddings_dir = None
        dir_source = ""

    derived_embeddings_dir = None
    if embeddings_dir is not None:
        source_manifest_path = embeddings_dir / "manifest.json"
        if source_manifest_path.is_file():
            try:
                source_manifest = json.loads(source_manifest_path.read_text())
            except (OSError, json.JSONDecodeError):
                source_manifest = {}
            if "profile" in source_manifest and "role_artifacts" in source_manifest:
                derived_embeddings_dir = embeddings_dir.with_name("classifier_features")
                if derived_embeddings_dir.is_dir():
                    embeddings_dir = derived_embeddings_dir

    if embeddings_dir is not None:
        required_files = [
            embeddings_dir / f"{split}_embeddings.parquet"
            for split in required_splits
        ]
        all_found = all(f.exists() for f in required_files)
        manifest_path = embeddings_dir / "manifest.json"
        if all_found and (training_cfg.checkpoint_path is None or materialized_checkpoint is None):
            raise ValueError(
                "Precomputed embedding Parquets require a canonical checkpoint source and source-bound manifest; "
                f"checkpoint_path={training_cfg.checkpoint_path!r}, materialized_checkpoint={materialized_checkpoint is not None}."
            )
        manifest_valid = False
        if all_found:
            if training_cfg.checkpoint_path is None or materialized_checkpoint is None:
                # A parquet without a canonical checkpoint identity is never a
                # reusable cache, even when all split files happen to exist.
                manifest_valid = False
            elif not manifest_path.is_file():
                manifest_valid = False
            else:
                cache_source = materialized_checkpoint.source
                try:
                    manifest = json.loads(manifest_path.read_text())
                    expected_manifest = {
                        "schema_version": 2 if no_validation else 1,
                        "required_splits": ["train", "test"] if no_validation else ["train", "val", "test"],
                        "checkpoint_path": str(cache_source.checkpoint_path),
                        "checkpoint_sha256": cache_source.checkpoint_sha256,
                        "metadata_path": str(cache_source.metadata_path),
                        "metadata_sha256": cache_source.metadata_sha256,
                        "embedding_source": embedding_source,
                        "output_dim": int(model.embedding_dim_for_source(embedding_source)),
                        "split_dir": str(Path(datamodule.split_dir).expanduser().resolve()),
                        "split_manifest_schema": (split_identity or {}).get("split_manifest_schema"),
                        "split_publication_id": (split_identity or {}).get("split_publication_id"),
                        "split_manifest_id": (split_identity or {}).get("split_manifest_id"),
                        "split_assignment_digest": (split_identity or {}).get("split_assignment_digest"),
                    }
                    profile = manifest.get("profile")
                    manifest_valid = all(
                        manifest.get(key) == value
                        for key, value in expected_manifest.items()
                        if profile is None or key not in {"output_dim", "embedding_source"}
                    )
                    if profile is not None:
                        profile_column, profile_dim = _stage1_profile_feature(
                            profile, embedding_source, fidelity_target,
                        )
                        manifest_valid = manifest_valid and (
                            profile_column == emb_col
                            and profile_dim == int(model.embedding_dim_for_source(embedding_source))
                            and isinstance(manifest.get("role_artifacts"), dict)
                        )
                    if no_validation:
                        manifest_valid = manifest_valid and not (embeddings_dir / "val_embeddings.parquet").exists()
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    manifest_valid = False
            all_found = all_found and manifest_valid

        if embeddings_dir.exists():
            if all_found:
                print(
                    f"[_extract_embeddings] Precomputed embeddings FOUND at {embeddings_dir} "
                    f"(inferred from {dir_source}). Loading from disk — skipping live extraction."
                )
            else:
                missing = [f.name for f in required_files if not f.exists()]
                found = [f.name for f in required_files if f.exists()]
                print(
                    f"[_extract_embeddings] Precomputed embeddings dir exists at {embeddings_dir} "
                    f"(inferred from {dir_source}) but cache files or manifest are invalid. "
                    f"Found: {found or 'none'}. Missing: {missing}. Will compute and save."
                )
        else:
            print(
                f"[_extract_embeddings] Precomputed embeddings dir NOT FOUND at {embeddings_dir} "
                f"(inferred from {dir_source}). Will compute from scratch and save."
            )

        if all_found:
            results: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
            raw_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            ann_col = annotation_column_name(training_cfg.train_annotation)
            cache_miss = False

            for split in required_splits:
                embeddings_df = pl.read_parquet(embeddings_dir / f"{split}_embeddings.parquet")
                annotations_df = pl.read_parquet(datamodule.lmdb_dir / f"{split}.parquet")

                # Select only needed columns from annotations
                needed_cols = ["spectrum_id", ann_col]
                if ablation_target_col is not None:
                    if ablation_target_col not in annotations_df.columns:
                        raise ValueError(
                            f"Embedding-fidelity requires annotation column={ablation_target_col!r}; "
                            f"available_columns={annotations_df.columns!r}, split={split!r}."
                        )
                    needed_cols.append(ablation_target_col)
                if "possible_targets" in annotations_df.columns:
                    needed_cols.append("possible_targets")
                if pooling_strategy is not None:
                    needed_cols.append("mol_label")

                # Validate annotation column exists
                if ann_col not in annotations_df.columns:
                    raise ValueError(
                        f"Annotation column '{ann_col}' not found in {datamodule.lmdb_dir / f'{split}.parquet'}. "
                        f"Available columns: {annotations_df.columns!r}. "
                        f"train_annotation='{training_cfg.train_annotation}'"
                    )

                annotations_df = annotations_df.select(needed_cols)
                joined = embeddings_df.join(annotations_df, on="spectrum_id", how="inner")

                if len(joined) != len(embeddings_df):
                    raise ValueError(
                        f"Embedding/annotation join mismatch for {split}: "
                        f"embeddings={len(embeddings_df)}, joined={len(joined)}. "
                        f"Splits or featurization may have changed since pretraining."
                    )
                if len(joined) != len(annotations_df):
                    raise ValueError(
                        f"Embedding/annotation coverage mismatch for {split}: "
                        f"annotations={len(annotations_df)}, joined={len(joined)}. "
                        f"Some spectra in the split are missing precomputed embeddings."
                    )

                if pooling_strategy is not None and "mol_label" not in joined.columns:
                    raise ValueError(
                        f"pooling_strategy='{pooling_strategy}' requires 'mol_label' column in "
                        f"{datamodule.lmdb_dir / f'{split}.parquet'}, but it is missing. "
                        f"Ensure the split parquet was generated with pooling support. "
                        f"Available columns: {joined.columns.tolist()}"
                    )

                # Select the profile-attested Stage-1 feature column.
                # Graceful fall-through if expected column is not in cached file
                if emb_col not in joined.columns:
                    logger.warning(
                        f"[_extract_embeddings] Expected column '{emb_col}' not found in cached "
                        f"{split}_embeddings.parquet (available: {[c for c in joined.columns if c != 'spectrum_id']}). "
                        f"Falling through to live computation."
                    )
                    cache_miss = True
                    break

                X = (
                    np.vstack(joined[emb_col].to_list()).astype(np.float32)
                    if joined.height else np.empty((0, int(model.embedding_dim_for_source(embedding_source))), dtype=np.float32)
                )
                ids = joined["spectrum_id"].to_numpy().astype(np.int64)

                # Extract mol_label if pooling; null IDs cannot be pooled safely.
                if pooling_strategy is not None:
                    if joined["mol_label"].null_count() != 0:
                        raise ValueError(
                            f"Null mol_label values for cached split={split}: "
                            f"null_count={joined['mol_label'].null_count()}, rows={len(joined)}."
                        )
                    mol_labels = joined["mol_label"].to_numpy().astype(np.int64)
                else:
                    mol_labels = None

                # Extract labels
                y_raw = joined[ann_col].to_list()
                if not y_raw:
                    annotation_meta = pl.read_parquet(datamodule.lmdb_dir / f"train.parquet")[ann_col]
                    sample_target = np.asarray(annotation_meta[0])
                    y = np.empty((0, sample_target.size), dtype=np.float32) if sample_target.ndim else np.empty((0,), dtype=np.float32)
                elif hasattr(y_raw[0], "__len__") and not isinstance(y_raw[0], (str, bytes)):
                    y = np.vstack(y_raw).astype(np.float32)
                else:
                    y = np.array(y_raw, dtype=np.float32)

                if ablation_target_col is not None:
                    if ablation_target_col not in joined.columns:
                        raise ValueError(
                            f"Embedding-fidelity target column {ablation_target_col!r} is missing for split={split}; "
                            f"available_columns={joined.columns!r}."
                        )
                    target_raw = joined[ablation_target_col].to_list()
                    target = (
                        np.vstack(target_raw).astype(np.float32)
                        if target_raw
                        else np.empty((0, int(fidelity_target.output_dim)), dtype=np.float32)
                    )
                    if "mol_label" not in joined.columns:
                        raise ValueError(
                            f"Embedding-fidelity target validation requires mol_label for split={split}; "
                            f"available_columns={joined.columns!r}."
                        )
                    target_ids = joined["spectrum_id"].to_numpy().astype(np.int64)
                    target = _canonicalize_keyed_values(target, target_ids, associations[split], split)
                    target_molecules = _canonicalize_keyed_values(joined["mol_label"].to_numpy().astype(np.int64), target_ids, associations[split], split)
                    raw_targets[split] = (target, target_molecules)

                # Extract possible_targets
                if "possible_targets" in joined.columns:
                    pt_raw = joined["possible_targets"].to_list()
                    if not pt_raw:
                        pt = np.empty_like(y, dtype=np.float32)
                    elif hasattr(pt_raw[0], "__len__") and not isinstance(pt_raw[0], (str, bytes)):
                        pt = np.vstack(pt_raw).astype(np.float32)
                    else:
                        pt = np.array(pt_raw, dtype=np.float32)
                else:
                    pt = np.ones_like(y)

                # Apply target_classes slicing if configured
                if training_cfg.target_classes is not None and y.ndim > 1:
                    target_indices = [
                        FLAT_CLASSES.index(c)
                        for c in training_cfg.target_classes
                        if c in FLAT_CLASSES
                    ]
                    if target_indices:
                        y = y[:, target_indices]
                        if pt.ndim > 1:
                            pt = pt[:, target_indices]
                        elif pt.ndim == 1 and len(pt) == y.shape[0]:
                            # pt is per-sample scalar (unlikely), keep as-is
                            pass

                # Shape assertion
                expected_dim = model.classifier_input_dim
                actual_dim = X.shape[1]
                if actual_dim != expected_dim:
                    raise ValueError(
                        f"Precomputed embedding dim mismatch for {split}: expected {expected_dim} "
                        f"(embedding_source='{embedding_source}'), got {actual_dim}. "
                        f"Checkpoint may have been trained with a different head or encoder config."
                    )

                results[split] = (X, y, pt, ids, mol_labels)
                logger.info(
                    f"[_extract_embeddings] {split} (loaded from cache): X={X.shape}, y={y.shape}, "
                    f"pt={pt.shape}, ids={ids.shape}, mol_labels={mol_labels.shape if mol_labels is not None else None}"
                )

            if not cache_miss:
                if ablation_fraction is not None:
                    if fidelity_target is None:
                        raise ValueError("Active embedding-fidelity cache extraction lacks validated target provenance.")
                    return _apply_embedding_fidelity_fraction(
                        results, raw_targets, ablation_fraction, pooling_strategy, associations,
                        expected_dim=fidelity_target.output_dim,
                    )
                return _pool_classifier_embedding_results(results, pooling_strategy, associations)

    # ------------------------------------------------------------------
    # Compute embeddings from scratch via the frozen encoder + dataloader.
    # (No TabPFN fitting yet — we are just extracting embeddings.)
    # ------------------------------------------------------------------
    from torch.utils.data import DataLoader

    print(
        "[_extract_embeddings] Computing embeddings from scratch via frozen encoder. "
        "(No classifier fitting yet.)"
    )
    model.eval()
    model.to(device)
    for param in model.parameters():
        param.requires_grad = False

    results: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    raw_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    available_datasets = {"train": datamodule.train_dataset, "val": datamodule.val_dataset, "test": datamodule.test_dataset}
    for split_name in required_splits:
        split_dataset = available_datasets[split_name]
        if split_dataset is None or len(split_dataset) == 0:
            if no_validation and split_name == "test":
                train_result = results["train"]
                empty_ids = np.asarray(associations["test"].spectrum_id, dtype=np.int64)
                results["test"] = (
                    np.empty((0, train_result[0].shape[1]), dtype=np.float32),
                    np.empty((0,) + train_result[1].shape[1:], dtype=np.float32),
                    np.empty((0,) + train_result[2].shape[1:], dtype=np.float32),
                    empty_ids,
                    np.empty((0,), dtype=np.int64) if train_result[4] is not None else None,
                )
                if ablation_fraction is not None:
                    raw_targets["test"] = (np.empty((0, fidelity_target.output_dim), dtype=np.float32), empty_ids)
                continue
            logger.warning(f"[_extract_embeddings] {split_name} dataset is empty or None, skipping.")
            continue

        loader = DataLoader(
            split_dataset,
            batch_size=datamodule.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=split_dataset.collate,
        )

        all_X, all_y, all_pt, all_ids = [], [], [], []
        all_targets: List[np.ndarray] = []
        all_mol_labels: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                emb = model.get_embedding(batch)
                all_X.append(emb.cpu().numpy())
                if ablation_fraction is not None:
                    if fidelity_target is None:
                        raise ValueError("Active embedding-fidelity live extraction lacks validated target provenance.")
                    target_name = fidelity_target.target_name
                    if batch.multi_y is None or target_name not in batch.multi_y:
                        raise ValueError(
                            f"Embedding-fidelity live extraction requires batch.multi_y[{target_name!r}]; "
                            f"available_targets={sorted(batch.multi_y or {})!r}."
                        )
                    all_targets.append(batch.multi_y[target_name].cpu().numpy())

                y = batch.y.cpu().numpy()
                if y.ndim == 2 and y.shape[1] == 1:
                    y = y.squeeze(1)
                all_y.append(y)

                if batch.possible_targets is not None:
                    pt = batch.possible_targets.cpu().numpy()
                    if pt.ndim == 2 and pt.shape[1] == 1:
                        pt = pt.squeeze(1)
                    all_pt.append(pt)

                all_ids.append(batch.spectrum_id.cpu().numpy())

                if pooling_strategy is not None:
                    all_mol_labels.append(batch.mol_label.cpu().numpy())  # type: ignore[union-attr]

        X = np.concatenate(all_X).astype(np.float32)
        if ablation_fraction is not None:
            target = np.concatenate(all_targets).astype(np.float32)
            if not all_mol_labels:
                raise ValueError("Embedding-fidelity live extraction collected no molecule labels for target validation.")
            raw_ids = np.concatenate(all_ids).astype(np.int64)
            raw_targets[split_name] = (
                _canonicalize_keyed_values(target, raw_ids, associations[split_name], split_name),
                _canonicalize_keyed_values(np.concatenate(all_mol_labels).astype(np.int64), raw_ids, associations[split_name], split_name),
            )
        y = np.concatenate(all_y).astype(np.float32)
        pt = (
            np.concatenate(all_pt).astype(np.float32)
            if all_pt
            else np.ones_like(y)
        )
        ids = np.concatenate(all_ids).astype(np.int64)
        mol_labels = (
            np.concatenate(all_mol_labels).astype(np.int64)
            if pooling_strategy is not None
            else None
        )
        results[split_name] = (X, y, pt, ids, mol_labels)
        logger.info(
            f"[_extract_embeddings] {split_name} (computed from scratch): X={X.shape}, y={y.shape}, "
            f"pt={pt.shape}, ids={ids.shape}, mol_labels={mol_labels.shape if mol_labels is not None else None}"
        )

    # ------------------------------------------------------------------
    # Save extracted embeddings for reuse on future runs.
    # Save to the same dir we would have loaded from (encoder checkpoint dir).
    # ------------------------------------------------------------------
    save_dir: Optional[Path] = derived_embeddings_dir
    if save_dir is None:
        if training_cfg.precomputed_embeddings_path is not None:
            save_dir = Path(training_cfg.precomputed_embeddings_path)
        elif training_cfg.checkpoint_path is not None:
            save_dir = Path(training_cfg.checkpoint_path).parent / "precomputed_embeddings"

    if save_dir is not None:
        if training_cfg.checkpoint_path is None or materialized_checkpoint is None:
            raise ValueError(
                "Embedding cache publication requires a canonical checkpoint source and source-bound manifest; "
                f"checkpoint_path={training_cfg.checkpoint_path!r}, materialized_checkpoint={materialized_checkpoint is not None}."
            )
        staging_dir = save_dir.with_name(save_dir.name + ".tmp")
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        if embedding_source == "encoder":
            emb_col = "encoder_embedding"
        elif embedding_source == "last_hidden_layer":
            emb_col = "last_hidden_layer_embedding"
        elif embedding_source == "head":
            emb_col = "head_output"
        else:
            emb_col = f"embedding_{embedding_source}"
        for split_name, (X_s, _y_s, _pt_s, ids_s, _mol_labels_s) in results.items():
            out_path = staging_dir / f"{split_name}_embeddings.parquet"
            if len(ids_s):
                df = pl.DataFrame({
                    "spectrum_id": ids_s.astype(np.int64),
                    emb_col: X_s.tolist(),
                })
            else:
                df = pl.DataFrame([
                    pl.Series("spectrum_id", [], dtype=pl.Int64),
                    pl.Series(emb_col, [], dtype=pl.List(pl.Float32)),
                ])
            df.write_parquet(out_path)
            logger.info(
                f"[_extract_embeddings] Staged {split_name} embeddings ({emb_col}) at {out_path} "
                f"(shape: {X_s.shape})"
            )
        if training_cfg.checkpoint_path is not None:
            cache_source = materialized_checkpoint.source
            manifest = {
                "schema_version": 2 if (split_identity or {}).get("split_validation") == "absent" else 1,
                "required_splits": ["train", "test"] if (split_identity or {}).get("split_validation") == "absent" else ["train", "val", "test"],
                "checkpoint_path": str(cache_source.checkpoint_path),
                "checkpoint_sha256": cache_source.checkpoint_sha256,
                "metadata_path": str(cache_source.metadata_path),
                "metadata_sha256": cache_source.metadata_sha256,
                "embedding_source": embedding_source,
                "output_dim": int(model.embedding_dim_for_source(embedding_source)),
                "split_dir": str(Path(datamodule.split_dir).expanduser().resolve()),
                "split_manifest_schema": (split_identity or {}).get("split_manifest_schema"),
                "split_publication_id": (split_identity or {}).get("split_publication_id"),
                "split_manifest_id": (split_identity or {}).get("split_manifest_id"),
                "split_assignment_digest": (split_identity or {}).get("split_assignment_digest"),
            }
            (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if save_dir.exists():
            backup_dir = save_dir.with_name(save_dir.name + ".old")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            save_dir.replace(backup_dir)
            staging_dir.replace(save_dir)
            shutil.rmtree(backup_dir)
        else:
            staging_dir.replace(save_dir)
    else:
        logger.info(
            "[_extract_embeddings] No checkpoint_path configured; embeddings not saved to disk."
        )

    # Free encoder from VRAM — embeddings are now on CPU as numpy arrays.
    # Classifier fitting will operate on these numpy arrays directly.
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info(
        "[_extract_embeddings] Embedding extraction complete. Encoder moved to CPU; "
        "VRAM freed for downstream classifier fitting."
    )

    if ablation_fraction is not None:
        if fidelity_target is None:
            raise ValueError("Active embedding-fidelity extraction lacks validated target provenance.")
        return _apply_embedding_fidelity_fraction(
            results, raw_targets, ablation_fraction, pooling_strategy, associations,
            expected_dim=fidelity_target.output_dim,
        )
    return _pool_classifier_embedding_results(results, pooling_strategy, associations)


def _train_non_mlp_classifier(
    model: SimpleTokenClassifier,
    datamodule: SpectralLightningDataModule | None,
    training_cfg: FinetuneTrainingConfig,
    target_names: List[str],
    ckpt_dir: Path,
    device: str = "cuda",
    embedding_results: Optional[Dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]]] = None,
    force_molecule_ids: bool = False,
    materialized_checkpoint: Any = None,
    split_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train non-MLP classifier backends on frozen encoder embeddings.

    This implements the full fit/eval/save loop for tree-based and
    in-context classifiers (XGBoost, Random Forest, TabPFN, TabICL, TabFM).

    Returns:
        Dict with keys ``per_class_metrics``, ``all_predictions``,
        ``aggregate_metrics``, ``fitted_paths``.
    """
    from sklearn.metrics import (
        f1_score,
        fbeta_score,
        precision_score,
        recall_score,
        average_precision_score,
        roc_auc_score,
    )

    classifier_cfg = model.config.classifier
    ctype = classifier_cfg.classifier_type
    xgb_cache_root: Optional[Path] = None
    ext_cfg: Any = None
    if ctype == "xgboost":
        classifier_cfg.validate_xgboost_config()
        ext_cfg = classifier_cfg.xgboost_external_memory
        if ext_cfg is None:
            raise ValueError("Validated XGBoost configuration unexpectedly has no external-memory settings.")
        xgb_cache_root = ckpt_dir / ext_cfg.cache_dir
        xgb_cache_root.mkdir(parents=True, exist_ok=True)
        logger.info(
            "XGBoost external-memory policy: cache_root=%s batch_size=%d on_host=true "
            "min_cache_page_bytes=0 cache_host_ratio=1.0 max_quantile_batches=%r version=%s",
            xgb_cache_root,
            ext_cfg.batch_size,
            ext_cfg.max_quantile_batches,
            __import__("xgboost").__version__,
        )

    logger.info(
        f"[_train_non_mlp_classifier] Step 1/2: Extracting frozen embeddings for {ctype} classifier. "
        f"(classifier fitting starts after extraction.)"
    )

    # ------------------------------------------------------------------
    # 1. Extract embeddings
    # ------------------------------------------------------------------
    embeddings = (
        embedding_results
        if embedding_results is not None
        else _extract_embeddings_for_classifier(
            model,
            datamodule,
            training_cfg=training_cfg,
            device=device,
            materialized_checkpoint=materialized_checkpoint,
            split_identity=split_identity,
        )
    )
    X_train, y_train, pt_train, ids_train, mol_labels_train = embeddings["train"]
    no_validation = (split_identity or {}).get("split_validation") == "absent"
    if no_validation:
        X_val = y_val = pt_val = ids_val = mol_labels_val = None
    else:
        X_val, y_val, pt_val, ids_val, mol_labels_val = embeddings["val"]
    X_test, y_test, pt_test, ids_test, mol_labels_test = embeddings["test"]
    eval_splits = (("train", "test") if classifier_cfg.predict_train_split else ("test",)) if no_validation else ("train", "val", "test")
    if not no_validation and ctype == "tabpfn" and not classifier_cfg.predict_train_split:
        eval_splits = ("val", "test")

    if ctype == "tabpfn" and classifier_cfg.output_mode == "independent_binary":
        from src.common_tabpfn import fit_independent_binary_tabpfn

        use_molecule_ids = force_molecule_ids or classifier_cfg.pooling_strategy is not None
        ids_by_split = {"train": mol_labels_train if use_molecule_ids else ids_train,
                        "test": mol_labels_test if use_molecule_ids else ids_test}
        if not no_validation:
            ids_by_split["val"] = mol_labels_val if use_molecule_ids else ids_val
        id_col_name = "mol_label" if use_molecule_ids else "spectrum_id"
        per_class, predictions, aggregate = fit_independent_binary_tabpfn(
            X_by_split={"train": X_train, **({} if no_validation else {"val": X_val}), "test": X_test},
            y_by_split={"train": y_train, **({} if no_validation else {"val": y_val}), "test": y_test},
            possible_by_split={"train": pt_train, **({} if no_validation else {"val": pt_val}), "test": pt_test},
            target_names=target_names,
            threshold=float(training_cfg.positive_threshold),
            max_context_size=classifier_cfg.max_context_size,
            negatives_per_instance=classifier_cfg.negatives_per_instance,
            seed=classifier_cfg.ensemble_seed,
            device=device,
            checkpoint_path=classifier_cfg.local_checkpoint,
            predict_batch_size=classifier_cfg.predict_batch_size,
            use_formula_filter_for_negatives=classifier_cfg.use_formula_filter_for_negatives,
            output_dir=ckpt_dir / "fitted_classifier",
            tabpfn_kwargs=classifier_cfg.tabpfn_params,
            ids_by_split=ids_by_split,
            id_col_name=id_col_name,
            beta=float(training_cfg.fbeta_beta),
            eval_splits=list(eval_splits),
            threshold_policy="fixed" if no_validation else "validation_calibrated",
        )
        if no_validation:
            manifest = _publish_role_artifact_manifest(
                ckpt_dir / "predictions.parquet", tuple(eval_splits), suffix=".parquet",
                id_column=id_col_name, shared_file=True,
            )
            metadata_path = ckpt_dir / "configs_used.json"
            if metadata_path.is_file():
                manifest["metadata_sha256"] = sha256_file(metadata_path)
            (ckpt_dir / "predictions.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            return {"per_class_metrics": per_class, "all_predictions": predictions,
                    "aggregate_metrics": aggregate, "fitted_paths": {}}
        validation_labels = []
        validation_probs = []
        validation_masks = []
        validation_class_ids = []
        for class_name, class_predictions in predictions.items():
            item = class_predictions["val"]
            valid = np.asarray(item.get("in_bounds", item.get("valid")), dtype=bool)
            if not valid.any():
                continue
            # Only successfully fitted classes with valid validation cells are
            # calibration inputs; skipped classes must never contribute their
            # zero-filled placeholder probabilities.
            valid_count = int(valid.sum())
            validation_labels.append(np.asarray(item["labels"])[valid])
            validation_probs.append(np.asarray(item["probs"])[valid])
            validation_masks.append(np.ones(valid_count, dtype=bool))
            validation_class_ids.append(np.full(valid_count, class_name, dtype=object))
        if not validation_labels:
            raise ValueError(
                "Independent-binary threshold calibration found no successfully fitted valid validation cells; "
                f"classes={list(predictions)!r}."
            )
        calibration = calibrate_threshold(
            np.concatenate(validation_labels), np.concatenate(validation_probs), np.concatenate(validation_masks),
            beta=float(training_cfg.fbeta_beta), class_ids=np.concatenate(validation_class_ids),
        )
        threshold = float(calibration["threshold"])
        calibration.update({"source": "independent-binary validation probabilities", "scope": "global"})
        for class_name, class_predictions in predictions.items():
            for item in class_predictions.values():
                item["preds"] = (np.asarray(item["probs"]) >= threshold).astype(np.int8)
            for split_name, metric in per_class.get(class_name, {}).items():
                if isinstance(metric, dict):
                    metric["threshold"] = threshold
                    metric["beta"] = float(training_cfg.fbeta_beta)
        with open(ckpt_dir / "threshold_calibration.json", "w") as fh:
            json.dump(calibration, fh, indent=2)
        return {
            "per_class_metrics": per_class,
            "all_predictions": predictions,
            "aggregate_metrics": aggregate,
            "fitted_paths": {},
        }

    # ------------------------------------------------------------------
    # 2. Fit one backend per class
    # ------------------------------------------------------------------
    logger.info(
        f"[_train_non_mlp_classifier] Step 2/2: Embedding extraction done. "
        f"Now fitting {ctype} classifier per class on frozen embeddings."
    )
    per_class_metrics: Dict[str, dict] = {}
    all_predictions: Dict[str, Dict[str, dict]] = {}
    fitted_paths: Dict[str, Path] = {}

    foundation_backend = ctype in {"tabpfn", "tabicl", "tabfm"}
    fitted_dir = ckpt_dir / "fitted_classifiers"
    if not foundation_backend:
        fitted_dir.mkdir(parents=True, exist_ok=True)

    threshold = float(training_cfg.positive_threshold)
    beta = float(training_cfg.fbeta_beta)

    class_iterator = enumerate(target_names)
    if ctype in ("tabpfn", "tabicl", "tabfm"):
        class_iterator = tqdm(
            list(class_iterator),
            total=len(target_names),
            desc=f"Fitting {ctype} classes",
        )

    for class_idx, class_name in class_iterator:
        logger.info(
            f"[_train_non_mlp_classifier] Fitting {ctype} for class {class_idx + 1}/{len(target_names)}: {class_name}"
        )

        # Slice labels for this class
        if y_train.ndim == 1:
            y_train_c = y_train
            y_val_c = None if y_val is None else y_val
            y_test_c = y_test
            pt_train_c = pt_train
            pt_val_c = None if pt_val is None else pt_val
            pt_test_c = pt_test
        else:
            y_train_c = y_train[:, class_idx]
            y_val_c = None if y_val is None else y_val[:, class_idx]
            y_test_c = y_test[:, class_idx]
            pt_train_c = pt_train[:, class_idx]
            pt_val_c = None if pt_val is None else pt_val[:, class_idx]
            pt_test_c = pt_test[:, class_idx]

        # Build context mask (in-bounds samples)
        train_mask = pt_train_c > 0.5
        if train_mask.sum() == 0:
            logger.warning(
                f"[{class_name}] No in-bounds training samples. Skipping."
            )
            per_class_metrics[class_name] = {
                "insufficient_data": True,
                "error": "No in-bounds training samples.",
            }
            all_predictions[class_name] = {}
            for split_name, (X_s, y_s, pt_s) in [
                ("train", (X_train, y_train_c, pt_train_c)),
                ("val", (X_val, y_val_c, pt_val_c)),
                ("test", (X_test, y_test_c, pt_test_c)),
            ]:
                if split_name not in eval_splits:
                    continue
                mask = pt_s > 0.5
                all_predictions[class_name][split_name] = {
                    "probs": np.zeros(len(y_s), dtype=np.float32),
                    "preds": np.zeros(len(y_s), dtype=np.int8),
                    "labels": y_s.astype(np.int8),
                    "in_bounds": mask,
                }
            continue

        # Instantiate backend
        backend = create_classifier_backend(
            classifier_type=ctype,
            input_dim=(
                int(X_train.shape[1])
                if embedding_results is not None
                else model.classifier_input_dim
            ),
            num_classes=2,  # binary per class
            mlp_head_config=classifier_cfg.mlp_head,
            xgboost_params=classifier_cfg.xgboost_params,
            xgboost_num_boost_round=classifier_cfg.xgboost_num_boost_round,
            xgboost_external_memory=(
                {
                    "batch_size": ext_cfg.batch_size,
                    "on_host": ext_cfg.on_host,
                    "cache_dir": ext_cfg.cache_dir,
                    "min_cache_page_bytes": ext_cfg.min_cache_page_bytes,
                    "max_quantile_batches": ext_cfg.max_quantile_batches,
                    "cache_host_ratio": ext_cfg.cache_host_ratio,
                    "compute_device": ext_cfg.compute_device,
                    "iterator_array_backend": ext_cfg.iterator_array_backend,
                    "cuda_oom_fallback": ext_cfg.cuda_oom_fallback,
                }
                if ctype == "xgboost" else None
            ),
            random_forest_params=classifier_cfg.random_forest_params,
            tabpfn_params=classifier_cfg.tabpfn_params,
            tabicl_params=classifier_cfg.tabicl_params,
            tabfm_params=classifier_cfg.tabfm_params,
            local_checkpoint=classifier_cfg.local_checkpoint,
            device=device,
        )

        # ------------------------------------------------------------------
        # Branch: ensemble backends (TabPFN / TabICL / TabFM) vs single-fit backends
        # ------------------------------------------------------------------
        from ..model.classifier_backends import EnsembleClassifierBackend

        if isinstance(backend, EnsembleClassifierBackend):
            # Ensemble mode: chunk negatives, fit multiple instances, average
            ensemble_preds_dir = ckpt_dir / "ensemble_instances"
            ensemble_preds_dir.mkdir(parents=True, exist_ok=True)

            try:
                predictions, metrics = backend.fit_and_predict_ensemble(
                    X_train=X_train,
                    y_train=y_train_c,
                    pt_train=pt_train_c,
                    X_val=X_val,
                    y_val=y_val_c,
                    pt_val=pt_val_c,
                    X_test=X_test,
                    y_test=y_test_c,
                    pt_test=pt_test_c,
                    class_idx=class_idx,
                    class_name=class_name,
                    threshold=threshold,
                    max_context_size=classifier_cfg.max_context_size,
                    negatives_per_instance=classifier_cfg.negatives_per_instance,
                    seed=classifier_cfg.ensemble_seed,
                    predict_batch_size=classifier_cfg.predict_batch_size,
                    save_dir=None if foundation_backend else fitted_dir,
                    ensemble_predictions_dir=ensemble_preds_dir,
                    eval_splits=list(eval_splits),
                )
            except (ValueError, RuntimeError) as exc:
                logger.error(f"[{class_name}] Ensemble fit failed: {exc}")
                per_class_metrics[class_name] = {
                    "insufficient_data": True,
                    "error": str(exc),
                }
                all_predictions[class_name] = {}
                for split_name, (X_s, y_s, pt_s) in [
                    ("train", (X_train, y_train_c, pt_train_c)),
                    ("val", (X_val, y_val_c, pt_val_c)),
                    ("test", (X_test, y_test_c, pt_test_c)),
                ]:
                    if split_name not in eval_splits:
                        continue
                    mask = pt_s > 0.5
                    all_predictions[class_name][split_name] = {
                        "probs": np.zeros(len(y_s), dtype=np.float32),
                        "preds": np.zeros(len(y_s), dtype=np.int8),
                        "labels": y_s.astype(np.int8),
                        "in_bounds": mask,
                    }
                continue

            # Preserve lightweight ensemble configuration metadata; fitted
            # foundation estimators are intentionally not persisted.
            fitted_dir.mkdir(parents=True, exist_ok=True)
            safe_name = class_name.replace("/", "_").replace(" ", "_").replace(":", "_")
            meta_path = fitted_dir / f"class_{safe_name}_ensemble_meta.json"
            ensemble_meta = {
                "backend": ctype,
                "class_name": class_name,
                "class_idx": class_idx,
                "max_context_size": classifier_cfg.max_context_size,
                "negatives_per_instance": classifier_cfg.negatives_per_instance,
                "seed": classifier_cfg.ensemble_seed,
                "predict_batch_size": classifier_cfg.predict_batch_size,
            }
            with open(meta_path, "w") as fh:
                json.dump(ensemble_meta, fh, indent=2)
            logger.info(f"[{class_name}] Saved ensemble metadata to {meta_path}")

            per_class_metrics[class_name] = {
                **metrics,
                "insufficient_data": False,
            }
            all_predictions[class_name] = predictions

            _log_class_metrics(class_name, class_idx, metrics)
            _save_incremental_metrics(ckpt_dir, per_class_metrics)
            continue

        # ------------------------------------------------------------------
        # Single-fit backends (XGBoost, Random Forest, or TabPFN/TabICL/TabFM in
        # non-ensemble mode when called via fit() directly)
        # ------------------------------------------------------------------
        try:
            if ctype == "xgboost":
                assert xgb_cache_root is not None
                backend.fit(
                    X_train,
                    y_train_c,
                    mask=train_mask,
                    cache_root=xgb_cache_root,
                    class_name=class_name,
                )
            else:
                backend.fit(X_train[train_mask], y_train_c[train_mask])
        except Exception as exc:
            if ctype == "xgboost":
                raise RuntimeError(
                    f"XGBoost systemic fit failure for class={class_name!r}, "
                    f"selected_count={int(train_mask.sum())}: {exc}"
                ) from exc
            logger.error(f"[{class_name}] Fit failed: {exc}")
            per_class_metrics[class_name] = {
                "insufficient_data": True,
                "error": str(exc),
            }
            all_predictions[class_name] = {}
            for split_name, (X_s, y_s, pt_s) in [
                ("train", (X_train, y_train_c, pt_train_c)),
                ("val", (X_val, y_val_c, pt_val_c)),
                ("test", (X_test, y_test_c, pt_test_c)),
            ]:
                if split_name not in eval_splits:
                    continue
                mask = pt_s > 0.5
                all_predictions[class_name][split_name] = {
                    "probs": np.zeros(len(y_s), dtype=np.float32),
                    "preds": np.zeros(len(y_s), dtype=np.int8),
                    "labels": y_s.astype(np.int8),
                    "in_bounds": mask,
                }
            continue

        # Predict on all splits
        predictions: Dict[str, dict] = {}
        metrics: Dict[str, dict] = {}

        for split_name, (X_s, y_s, pt_s) in [
            ("train", (X_train, y_train_c, pt_train_c)),
            ("val", (X_val, y_val_c, pt_val_c)),
            ("test", (X_test, y_test_c, pt_test_c)),
        ]:
            if split_name not in eval_splits:
                continue
            mask = pt_s > 0.5
            probs = np.zeros(len(y_s), dtype=np.float32)

            if mask.sum() > 0:
                probs_masked = backend.predict_proba(X_s[mask])
                probs[mask] = probs_masked

            preds = (probs >= threshold).astype(np.int8)
            predictions[split_name] = {
                "probs": probs,
                "preds": preds,
                "labels": y_s.astype(np.int8),
                "in_bounds": mask,
            }

            if mask.sum() > 0:
                y_true_m = y_s[mask].astype(np.int64)
                y_pred_m = preds[mask].astype(np.int64)
                y_prob_m = probs[mask]

                precision = float(precision_score(y_true_m, y_pred_m, zero_division=0))
                recall = float(recall_score(y_true_m, y_pred_m, zero_division=0))
                f1 = float(f1_score(y_true_m, y_pred_m, zero_division=0))
                fbeta_val = float(fbeta_score(y_true_m, y_pred_m, beta=beta, zero_division=0))
                tp = int(((y_true_m == 1) & (y_pred_m == 1)).sum())
                fp = int(((y_true_m == 0) & (y_pred_m == 1)).sum())
                tn = int(((y_true_m == 0) & (y_pred_m == 0)).sum())
                fn = int(((y_true_m == 1) & (y_pred_m == 0)).sum())
                specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0

                try:
                    auroc = float(roc_auc_score(y_true_m, y_prob_m))
                    auroc = auroc if np.isfinite(auroc) else None
                except ValueError:
                    auroc = None
                if int((y_true_m == 1).sum()) == 0 or not np.isfinite(y_prob_m).all():
                    pr_auc = None
                else:
                    try:
                        pr_auc = float(average_precision_score(y_true_m, y_prob_m))
                        pr_auc = pr_auc if np.isfinite(pr_auc) else None
                    except ValueError:
                        pr_auc = None

                metrics[split_name] = {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "fbeta": fbeta_val,
                    "specificity": specificity,
                    "auroc": auroc,
                    "pr_auc": pr_auc,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "support_positive": tp + fn,
                    "support_negative": tn + fp,
                    "threshold": threshold,
                    "beta": beta,
                }
            else:
                logger.info(
                    f"[{class_name}] {split_name}: 0 in-bounds samples, skipping metrics."
                )

        if foundation_backend:
            logger.info(f"[{class_name}] Fitted {ctype} estimator persistence is disabled")
        else:
            safe_name = class_name.replace("/", "_").replace(" ", "_").replace(":", "_")
            # xgboost / random_forest use .ubj to avoid collision with .json metadata.
            clf_path = fitted_dir / f"class_{safe_name}.ubj"
            backend.save(clf_path)
            fitted_paths[class_name] = clf_path
            logger.info(f"[{class_name}] Saved fitted {ctype} to {clf_path}")

        per_class_metrics[class_name] = {
            **metrics,
            "insufficient_data": False,
            **({"xgboost_execution": backend.execution_outcome} if ctype == "xgboost" else {}),
        }
        all_predictions[class_name] = predictions

        _log_class_metrics(class_name, class_idx, metrics)
        _save_incremental_metrics(ckpt_dir, per_class_metrics)

    # Validation-based calibration is preserved for ordinary methods only.
    if no_validation:
        (ckpt_dir / "threshold_calibration.json").unlink(missing_ok=True)
        threshold = float(training_cfg.positive_threshold)
        for class_predictions in all_predictions.values():
            for item in class_predictions.values():
                item["preds"] = (np.asarray(item["probs"]) >= threshold).astype(np.int8)
        calibration = None
    else:
        validation_labels = []
        validation_probs = []
        validation_masks = []
        validation_class_ids = []
    if not no_validation:
        for class_name, class_predictions in all_predictions.items():
            status = per_class_metrics.get(class_name, {})
            if status.get("insufficient_data", False) or "val" not in class_predictions:
                continue
            item = class_predictions["val"]
            valid = np.asarray(item.get("in_bounds", item.get("valid")), dtype=bool)
            if not valid.any():
                continue
            # Slice to valid cells before concatenating so skipped/insufficient
            # classes and their zero placeholders cannot enter calibration.
            valid_count = int(valid.sum())
            validation_labels.append(np.asarray(item["labels"])[valid])
            validation_probs.append(np.asarray(item["probs"])[valid])
            validation_masks.append(np.ones(valid_count, dtype=bool))
            validation_class_ids.append(np.full(valid_count, class_name, dtype=object))
        if not validation_labels:
            raise ValueError(
                "Final classifier threshold calibration found no successfully fitted valid validation cells; "
                f"per_class_status={per_class_metrics!r}."
            )
        calibration = calibrate_threshold(
            np.concatenate(validation_labels), np.concatenate(validation_probs), np.concatenate(validation_masks),
            beta=beta, class_ids=np.concatenate(validation_class_ids),
        )
        threshold = float(calibration["threshold"])
        calibration.update({"source": "final classifier validation probabilities", "scope": "global"})
        for class_name, class_predictions in all_predictions.items():
            if per_class_metrics.get(class_name, {}).get("insufficient_data", False):
                continue
            for split_name, item in class_predictions.items():
                item["preds"] = (np.asarray(item["probs"]) >= threshold).astype(np.int8)
                metric = per_class_metrics.get(class_name, {}).get(split_name)
                mask = np.asarray(item["in_bounds"], dtype=bool)
                if metric is not None and mask.any():
                    yt = np.asarray(item["labels"])[mask].astype(np.int64)
                    yp = item["preds"][mask].astype(np.int64)
                    metric["precision"] = float(precision_score(yt, yp, zero_division=0))
                    metric["recall"] = float(recall_score(yt, yp, zero_division=0))
                    metric["f1"] = float(f1_score(yt, yp, zero_division=0))
                    metric["fbeta"] = float(fbeta_score(yt, yp, beta=beta, zero_division=0))
                    tp = int(((yt == 1) & (yp == 1)).sum())
                    fp = int(((yt == 0) & (yp == 1)).sum())
                    tn = int(((yt == 0) & (yp == 0)).sum())
                    fn = int(((yt == 1) & (yp == 0)).sum())
                    metric["tp"] = tp
                    metric["fp"] = fp
                    metric["tn"] = tn
                    metric["fn"] = fn
                    metric["support_positive"] = tp + fn
                    metric["support_negative"] = tn + fp
                    metric["specificity"] = float(tn / (tn + fp)) if (tn + fp) else 0.0
                    metric["threshold"] = threshold
                    metric["beta"] = beta
        with open(ckpt_dir / "threshold_calibration.json", "w") as fh:
            json.dump(calibration, fh, indent=2)

    # 3. Aggregate metrics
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

        # Per-metric mean across valid classes; None when no class contributed
        # a finite value for that key (e.g. AUROC when only one class is present).
        macro: Dict[str, Optional[float]] = {}
        for key in ("precision", "recall", "f1", "fbeta", "specificity", "auroc", "pr_auc"):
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

    # Save predictions parquet
    # When pooling is enabled, save mol_label (per-molecule ID) instead of spectrum_id.
    pooling_strategy = classifier_cfg.pooling_strategy
    if force_molecule_ids:
        ids_per_split = {
            "train": mol_labels_train,
            "val": mol_labels_val,
            "test": mol_labels_test,
        }
        id_col_name = "mol_label"
    elif pooling_strategy is not None:
        ids_per_split = {
            "train": mol_labels_train,
            "val": mol_labels_val,
            "test": mol_labels_test,
        }
        id_col_name = "mol_label"
    else:
        ids_per_split = {
            "train": ids_train,
            "val": ids_val,
            "test": ids_test,
        }
        id_col_name = "spectrum_id"
    for class_predictions in all_predictions.values():
        for split_name, item in class_predictions.items():
            item["ids"] = np.asarray(ids_per_split[split_name], dtype=np.int64).copy()
    _save_non_mlp_predictions(
        all_predictions, target_names, ids_per_split,
        ckpt_dir / "predictions.parquet",
        id_col_name=id_col_name,
        splits=eval_splits,
    )
    if (split_identity or {}).get("split_validation") == "absent":
        manifest = _publish_role_artifact_manifest(
            ckpt_dir / "predictions.parquet", tuple(eval_splits), suffix=".parquet",
            id_column=id_col_name, shared_file=True,
        )
        metadata_path = ckpt_dir / "configs_used.json"
        if metadata_path.is_file():
            manifest["metadata_sha256"] = sha256_file(metadata_path)
        (ckpt_dir / "predictions.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Save metrics JSONs
    with open(ckpt_dir / "per_class_metrics.json", "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)
    with open(ckpt_dir / "aggregate_metrics.json", "w") as fh:
        json.dump(aggregate, fh, indent=2, default=str)

    # Save classifier meta
    classifier_meta = {
        "backend": ctype,
        "embedding_source": classifier_cfg.embedding_source,
        "classifier_input_dim": model.classifier_input_dim,
        "target_names": target_names,
        "evaluated_splits": list(eval_splits),
        "fitted_paths": {k: str(v) for k, v in fitted_paths.items()},
        "xgboost_execution": ({k: v.get("xgboost_execution") for k, v in per_class_metrics.items() if "xgboost_execution" in v} if ctype == "xgboost" else {}),
    }
    with open(ckpt_dir / "classifier_meta.json", "w") as fh:
        json.dump(classifier_meta, fh, indent=2)
    if ctype == "tabpfn":
        _write_tabpfn_manifest(
            ckpt_dir,
            mode=classifier_cfg.output_mode,
            evaluated_splits=eval_splits,
            target_names=target_names,
            id_col_name=id_col_name,
        )

    return {
        "per_class_metrics": per_class_metrics,
        "all_predictions": all_predictions,
        "aggregate_metrics": aggregate,
        "fitted_paths": fitted_paths,
    }


def _save_non_mlp_predictions(
    all_predictions: Dict[str, Dict[str, dict]],
    target_names: List[str],
    ids_per_split: Dict[str, np.ndarray],
    output_path: Path,
    id_col_name: str = "spectrum_id",
    splits: Tuple[str, ...] = ("train", "val", "test"),
) -> None:
    """Publish predictions through the backend-neutral keyed publisher."""
    from src.classification_reporting import publish_wide_predictions
    publish_wide_predictions(
        all_predictions, target_names, ids_per_split, output_path,
        id_col_name=id_col_name, splits=splits,
    )


def _write_tabpfn_manifest(
    output_dir: Path,
    *,
    mode: str,
    evaluated_splits: Tuple[str, ...],
    target_names: List[str],
    id_col_name: str,
) -> None:
    """Atomically attest a completed generic TabPFN prediction artifact.

    The manifest is deliberately published only after predictions and metrics
    have been written.  Analysis uses this marker to accept a val/test-only
    artifact without treating an incomplete or metadata-only run as usable.
    """
    if mode != "categorical":
        raise ValueError(f"Generic TabPFN manifest requires mode='categorical', got mode={mode!r}.")
    if tuple(evaluated_splits) not in (("train", "val", "test"), ("val", "test")):
        raise ValueError(
            "Generic TabPFN manifest requires evaluated_splits=('train', 'val', 'test') "
            f"or ('val', 'test'), got {evaluated_splits!r}."
        )
    manifest = {
        "mode": mode,
        "evaluated_splits": list(evaluated_splits),
        "schema": "tabpfn_categorical",
        "version": 1,
        "complete": True,
        "completion": "complete",
        "target_order": list(target_names),
        "id_col_name": id_col_name,
        "predictions_path": "predictions.parquet",
    }
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "tabpfn_manifest.json"
    fd, temp_path = tempfile.mkstemp(prefix=f".{manifest_path.name}.", dir=output_dir)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(temp_path, manifest_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def _train_head_pretrain(
    data_cfg: HeadPretrainDataConfig,
    model_cfg: PretrainHeadConfig,
    training_cfg: PretrainHeadTrainingConfig,
) -> Tuple[ptl.Trainer, ptl.LightningModule, None]:
    """
    Train MLP head on molecular embeddings (Stage 2).

    Args:
        data_cfg: Data configuration
        model_cfg: Model configuration
        training_cfg: Training configuration

    Returns:
        Tuple of (trainer, lightning_module, None)
    """
    import numpy as np
    from torch.utils.data import DataLoader, random_split

    print(f"[train_head_pretrain] Starting Stage 2 head pretraining")

    # 1. Validate data config has source_file
    if not data_cfg.source_file:
        raise ValueError(
            f"head_pretrain stage requires data_cfg.source_file to be set. "
            f"Current value: {data_cfg.source_file}"
        )

    source_file = Path(data_cfg.source_file)
    if not source_file.exists():
        raise FileNotFoundError(
            f"Source file not found: {source_file}. "
            f"Please provide a valid CSV or Parquet file with SMILES and labels."
        )

    # 2. Load SMILES and labels from source_file
    print(f"[train_head_pretrain] Loading data from {source_file}")
    smiles, labels, class_names = load_smiles_and_labels_from_file(
        source_file=source_file,
        smiles_column=data_cfg.smiles_column,
        label_column=data_cfg.label_column,
    )
    print(
        f"[train_head_pretrain] Loaded {len(smiles)} samples with {labels.shape[1] if labels.dim() > 1 else 1} classes"
    )

    # 3. Determine target classes and num_classes
    target_indices = None
    if training_cfg.target_classes is not None:
        # Multi-label mode with specific classes
        target_indices = [FLAT_CLASSES.index(t) for t in training_cfg.target_classes]
        num_classes = len(training_cfg.target_classes)
        target_names = training_cfg.target_classes
        print(f"[train_head_pretrain] Using target classes: {target_names}")
    else:
        # Use dimensions from labels
        if labels.dim() > 1 and labels.shape[1] > 1:
            num_classes = labels.shape[1]
            target_names = (
                class_names
                if class_names
                else [f"class_{i}" for i in range(num_classes)]
            )
        else:
            num_classes = 2
            target_names = None

    # 4. Determine embedding type and parameters
    embedding_type = model_cfg.embedding_type
    print(f"[train_head_pretrain] Using embedding type: {embedding_type}")

    # 5. Create train/val split
    train_ratio = data_cfg.train_split_ratio
    val_ratio = data_cfg.val_split_ratio

    total_samples = len(smiles)
    train_size = int(total_samples * train_ratio)
    val_size = total_samples - train_size

    # Create random split
    indices = np.random.permutation(total_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_smiles = [smiles[i] for i in train_indices]
    val_smiles = [smiles[i] for i in val_indices]
    train_labels = labels[train_indices]
    val_labels = labels[val_indices]

    print(
        f"[train_head_pretrain] Train split: {len(train_smiles)}, Val split: {len(val_smiles)}"
    )

    # 6. Create datasets
    train_dataset = HeadPretrainDataset(
        smiles=train_smiles,
        labels=train_labels,
        embedding_type=embedding_type,
        embedding_cache_dir=data_cfg.cache_dir,
        fingerprint_params=data_cfg.fingerprint_params,
        batch_size=data_cfg.embedding_batch_size,
        device=data_cfg.embedding_device,
    )

    val_dataset = HeadPretrainDataset(
        smiles=val_smiles,
        labels=val_labels,
        embedding_type=embedding_type,
        embedding_cache_dir=data_cfg.cache_dir,
        fingerprint_params=data_cfg.fingerprint_params,
        batch_size=data_cfg.embedding_batch_size,
        device=data_cfg.embedding_device,
    )

    # 7. Create dataloaders
    batch_size = training_cfg.batch_size

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Embedding datasets are already in memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # 8. Build MLP model
    input_dim = model_cfg.input_dim
    print(
        f"[train_head_pretrain] Building MLP with input_dim={input_dim}, num_classes={num_classes}"
    )

    model = HeadPretrainMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        head_config=model_cfg.head,
    )

    print(f"[train_head_pretrain] Model has {model.get_num_parameters():,} parameters")

    # 9. Compute class weights for loss
    class_weight = _compute_class_weights_from_labels(
        labels=train_labels,
        false_negative_penalty=training_cfg.false_negative_penalty_factor,
        class_names=target_names,
    )

    if class_weight is not None:
        print(f"[train_head_pretrain] Computed class weights: {class_weight}")

    # 10. Create HeadPretrainLitModule
    lit = HeadPretrainLitModule(
        model=model,
        training_config=training_cfg,
        class_weight=class_weight,
        batch_size=batch_size,
        target_indices=target_indices,
        flat_classes=FLAT_CLASSES if target_indices else None,
    )

    # 11. Setup training callbacks
    fbeta_metric_name = f"fbeta_{training_cfg.fbeta_beta:.1f}"
    monitor_metric = f"val/{fbeta_metric_name}"
    monitor_mode = "max"

    print(
        f"[train_head_pretrain] Monitoring metric: {monitor_metric} (mode: {monitor_mode})"
    )

    # Create logger

    save_dir = os.environ.get("CUSTOM_LOG_DIR", "logs")
    logger = _create_csv_logger(save_dir=save_dir, log_name="head_pretrain")
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save configs
    configs_path = ckpt_dir / "configs_used.json"
    cfg_payload = {
        "data_config": _dataclass_to_dict(data_cfg),
        "model_config": _dataclass_to_dict(model_cfg),
        "training_config": _dataclass_to_dict(training_cfg),
    }
    with open(configs_path, "w") as fh:
        json.dump(cfg_payload, fh, indent=2)

    # Checkpoint callback
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        filename="best_model",
    )

    # Learning rate monitor
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    # Early stopping
    early_stop_cb = EarlyStopping(
        monitor=monitor_metric,
        patience=training_cfg.early_stop_patience,
        mode=monitor_mode,
        min_delta=training_cfg.min_delta,
        verbose=True,
    )

    # Epoch metrics logger
    epoch_metrics_cb = EpochMetricsLogger()
    final_metrics_cb = FinalMetricsWriter()

    callbacks = [ckpt_cb, lr_cb, early_stop_cb, epoch_metrics_cb, final_metrics_cb]

    # Handle resume logic
    ckpt_path = None
    max_epochs = training_cfg.epochs

    if training_cfg.load_mode == "resume" and training_cfg.checkpoint_path:
        # Load weights but start fresh training
        print(f"[train_head_pretrain] Resuming from {training_cfg.checkpoint_path}")
        checkpoint = torch.load(training_cfg.checkpoint_path, map_location="cpu")
        lit.load_state_dict(checkpoint["state_dict"], strict=False)
        print(f"[train_head_pretrain] Loaded weights from checkpoint")

    # Create trainer
    trainer = ptl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        precision=training_cfg.precision,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    # 12. Train
    print(f"[train_head_pretrain] Starting training for {max_epochs} epochs")
    trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # 13. Save val predictions and test with best model
    if ckpt_cb.best_model_path:
        print(
            f"[train_head_pretrain] Saving val predictions with best model at {ckpt_cb.best_model_path}"
        )
        lit.prediction_prefix = "val"
        lit._skip_prediction_metrics = True
        trainer.test(lit, dataloaders=val_loader, ckpt_path=ckpt_cb.best_model_path, weights_only=False)
        lit.prediction_prefix = "test"
        lit._skip_prediction_metrics = False

        print(
            f"[train_head_pretrain] Testing with best model at {ckpt_cb.best_model_path}"
        )
        trainer.test(lit, dataloaders=val_loader, ckpt_path=ckpt_cb.best_model_path, weights_only=False)
    else:
        print(
            "[train_head_pretrain] No best checkpoint recorded; testing with current weights."
        )
        trainer.test(lit, dataloaders=val_loader)

    # 14. Save head checkpoint
    head_ckpt_path = ckpt_dir / "head_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": _dataclass_to_dict(model_cfg),
            "metrics": lit.last_epoch_metrics,
            "target_names": lit.target_names,
            "num_classes": num_classes,
        },
        head_ckpt_path,
    )
    print(f"[train_head_pretrain] Saved head checkpoint to {head_ckpt_path}")

    return trainer, lit, None


def _dataclass_to_dict(obj):
    """Recursively convert a dataclass (or plain object) to plain dicts/lists."""
    if is_dataclass(obj):
        result = {}
        for field_name in obj.__dataclass_fields__:
            value = obj.__dict__[field_name]
            result[field_name] = _dataclass_to_dict(value)
        return result
    elif isinstance(obj, (list, tuple)):
        return [_dataclass_to_dict(x) for x in obj]
    elif isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, Path):
        return str(obj)
    elif hasattr(obj, "__dict__"):
        return {k: _dataclass_to_dict(v) for k, v in vars(obj).items()}
    else:
        # Primitives (str, int, float, bool, None) and other JSON-serializable
        # scalars are returned as-is.
        return obj


def _split_checkpoint_provenance(dm, data_cfg) -> dict:
    """Persist exact split identity for encoder-producing checkpoints."""
    payload = {"resolved_split_dir": str(Path(dm.split_dir).resolve())}
    if data_cfg.splitting_method == "list_exclusion":
        manifest = getattr(getattr(dm, "engine", None), "list_exclusion_manifest", None)
        if manifest is None:
            from ..data.list_exclusion_manifest import validate_list_exclusion_publication
            manifest = validate_list_exclusion_publication(
                Path(dm.split_dir), source_path=data_cfg.spectral_library_path,
                exclusion_csv=data_cfg.exclusion_list_csv,
            )
        payload.update({
            "split_manifest_schema": manifest["schema"],
            "split_manifest_id": manifest["manifest_id"],
            "split_publication_id": manifest["publication_id"],
            "split_assignment_digest": manifest["assignment_digest"],
            "split_source_bytes_sha256": manifest["source_bytes_sha256"],
            "split_prepared_source_digest": manifest["prepared_source_digest"],
            "split_exclusion_keys_digest": manifest["exclusion_keys_digest"],
            "split_preparation_digest": manifest["preparation_digest"],
            "split_validation": "absent",
        })
    if data_cfg.splitting_method == "list_exclude_cv":
        publication = getattr(getattr(dm, "engine", None), "cv_native_publication", None)
        if publication is None:
            raise ValueError("CV checkpoint provenance requires the validated native publication descriptor.")
        from ..data.cv_split_manifest import cv_split_semantic_identity
        payload.update({
            "split_manifest_schema": publication.manifest.schema,
            "split_manifest_id": cv_split_semantic_identity(publication.manifest),
            "split_publication_id": publication.manifest.publication_id,
            "split_assignment_digest": publication.manifest.assignment_digest,
            "split_exclusion_keys_digest": publication.manifest.exclusion["key_set_digest"],
            "split_source_digest": publication.manifest.source_digest,
            "split_native_schema": "cv-native-v2",
            "split_cv_folds": publication.manifest.cv_folds,
            "split_seed": publication.manifest.seed,
        })
    if data_cfg.splitting_method == "bitbirch_stratified":
        manifest = validate_split_manifest(Path(dm.split_dir), expected_config={
            "seed": int(data_cfg.splitting_seed),
            "test_fraction": float(data_cfg.test_fraction),
            "validate_fraction": float(data_cfg.val_fraction),
            "bitbirch_threshold": float(data_cfg.bitbirch_threshold),
            "bitbirch_fp_kind": data_cfg.bitbirch_fp_kind,
            "bitbirch_fp_size": int(data_cfg.bitbirch_fp_size),
            "bitbirch_branching_factor": int(data_cfg.bitbirch_branching_factor),
            "bitbirch_tolerance": float(data_cfg.bitbirch_tolerance),
        })
        payload.update({
            "split_manifest_schema": manifest["schema"],
            "split_publication_id": manifest["publication_id"],
            "split_manifest_id": manifest["manifest_id"],
            "split_assignment_digest": manifest["assignment_digest"],
        })
    return payload


def _validate_formula_cls_mlp_training_contract(
    model_cfg: FinetuneModelConfig,
    training_cfg: FinetuneTrainingConfig,
) -> None:
    """Reject checkpoint/upstream inputs that would make the formula ablation non-standalone.

    Formula-based loss masking only restricts valid target elements; it does not
    introduce an upstream model or otherwise change the standalone contract.
    """
    if model_cfg.model_kind != "formula_cls_mlp":
        return

    incompatible = {
        "training.load_mode": training_cfg.load_mode,
        "training.checkpoint_path": training_cfg.checkpoint_path,
        "training.checkpoint_sha256": training_cfg.checkpoint_sha256,
        "training.encoder_checkpoint": training_cfg.encoder_checkpoint,
        "training.head_checkpoint": training_cfg.head_checkpoint,
        "training.freeze_encoder": training_cfg.freeze_encoder,
        "training.precomputed_embeddings_path": training_cfg.precomputed_embeddings_path,
        "training.embedding_loss": training_cfg.embedding_loss,
        "training.embedding_loss_fraction": training_cfg.embedding_loss_fraction,
        "training.embedding_target": training_cfg.embedding_target,
        "EXPERIMENT_UPSTREAM_CHECKPOINT": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT"),
        "EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256"),
    }
    active = {
        name: value for name, value in incompatible.items()
        if value is not None
        and value is not False
        and value != "none"
        and value != 0.0
        and not (name == "training.load_mode" and value == "from_scratch")
        and not (name == "training.embedding_target" and value == "fingerprint")
    }
    if active:
        raise ValueError(
            "model_kind='formula_cls_mlp' requires a standalone from-scratch run; "
            f"incompatible training/upstream settings={active!r}."
        )


class _CVFoldLifecycle:
    """Own a concrete CV fold until ``train_from_configs`` returns it."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.datamodule: Any | None = None
        self.transferred = False
        self.cleaned = False

    def register(self, datamodule: Any) -> None:
        self.datamodule = datamodule

    def transfer(self) -> None:
        self.transferred = True

    def cleanup_after_failure(self, original: BaseException) -> None:
        if self.transferred or self.cleaned or self.datamodule is None:
            return
        self.cleaned = True
        try:
            self.datamodule.teardown()
        except BaseException as cleanup_error:
            # Never replace the training/construction exception with cleanup
            # noise, but retain both failures for diagnosis and retry repair.
            original.add_note(
                "CV fold teardown also failed: "
                f"type={type(cleanup_error).__name__}, error={cleanup_error}"
            )


def _train_from_configs_impl(
    data_cfg: EncoderPretrainDataConfig
    | HeadPretrainDataConfig
    | FinetuneDataConfig,
    model_cfg: PretrainEncoderConfig | PretrainHeadConfig | FinetuneModelConfig,
    training_cfg: PretrainEncoderTrainingConfig
    | PretrainHeadTrainingConfig
    | FinetuneTrainingConfig,
    stage: str = "finetune",
    spectral_library: Optional[Path] = None,
    pubchem: Optional[Path] = None,
    lmdb_dir: Optional[str] = None,
    generate_data_only: bool = False,
    reverse_config=None,  # ReverseAblationConfig, for stage="reverse_ablation"
    _cv_heldout_fold: int | None = None,
    _cv_native_root: Optional[Path] = None,
    _cv_native_publication: Any | None = None,
    _cv_cleanup: _CVFoldLifecycle | None = None,
) -> Tuple[
    Optional[ptl.Trainer],
    Optional[ptl.LightningModule],
    Optional[SpectralLightningDataModule],
]:
    """
    Programmatic training entrypoint. Preferred API: provide dataclass instances.
    """
    # Reverse ablation is deliberately isolated from the encoder/token training
    # branches. It consumes only published molecular target parquets.
    if stage == "reverse_ablation":
        from .reverse_ablation import run_reverse_ablation
        if reverse_config is None:
            raise ValueError("stage='reverse_ablation' requires reverse_config.")
        reverse_training_cfg = cast(Any, reverse_config.training_config)
        random_seed = reverse_training_cfg.random_seed
        if random_seed is None or isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
            raise ValueError(
                "reverse_ablation training_config.random_seed must be a non-boolean integer >= 0; "
                f"received {random_seed!r}."
            )
        # Seed before target preparation and backend construction, matching the
        # normal training stages while keeping reverse ablation encoder-free.
        ptl.seed_everything(random_seed, workers=True)
        run_reverse_ablation(reverse_config)
        return None, None, None

    if stage == "pretrain":
        if not isinstance(data_cfg, EncoderPretrainDataConfig):
            raise TypeError(
                f"stage='pretrain' requires EncoderPretrainDataConfig, "
                f"got {type(data_cfg).__name__}"
            )
        if not isinstance(model_cfg, PretrainEncoderConfig):
            raise TypeError(
                f"stage='pretrain' requires PretrainEncoderConfig, "
                f"got {type(model_cfg).__name__}"
            )
        if not isinstance(training_cfg, PretrainEncoderTrainingConfig):
            raise TypeError(
                f"stage='pretrain' requires PretrainEncoderTrainingConfig, "
                f"got {type(training_cfg).__name__}"
            )
        validate_stage1_target_contract(data_cfg, training_cfg)

    list_exclusion = bool(
        stage in {"pretrain", "finetune"}
        and data_cfg is not None
        and data_cfg.splitting_method == "list_exclusion"
    )
    if list_exclusion and stage == "finetune":
        from .list_exclusion_policy import validate_fixed_threshold
        validate_fixed_threshold(training_cfg)

    # Reject unsupported CV classifier paths before resolving splits,
    # constructing datamodules, or constructing models.  CV has a distinct
    # lifecycle (complete checkpoint set, no classifier validation role), so it
    # must not fall through to the ordinary three-way trainer below.
    if _cv_heldout_fold is None and stage == "finetune" and isinstance(data_cfg, FinetuneDataConfig) and isinstance(model_cfg, FinetuneModelConfig) and isinstance(training_cfg, FinetuneTrainingConfig) and data_cfg.splitting_method == "list_exclude_cv":
        validate_list_exclude_cv_training_contract(data_cfg, model_cfg, training_cfg)
        validate_config_compatibility(data_cfg, model_cfg)
        from .cv_training import train_cv_finetune
        return train_cv_finetune(
            data_config=data_cfg,
            model_config=model_cfg,
            training_config=training_cfg,
            spectral_library=spectral_library,
            pubchem=pubchem,
            lmdb_dir=lmdb_dir,
            generate_data_only=generate_data_only,
        )

    # CV pretraining is coordinated separately as well.  Keeping this dispatch
    # before split/model construction prevents an ordinary train/val/test cache
    # from being mistaken for a fold-native publication.
    if _cv_heldout_fold is None and stage == "pretrain" and isinstance(data_cfg, EncoderPretrainDataConfig) and data_cfg.splitting_method == "list_exclude_cv":
        from .cv_training import train_cv_pretraining_from_configs
        return train_cv_pretraining_from_configs(
            data_config=data_cfg,
            model_config=model_cfg,
            training_config=training_cfg,
            spectral_library=spectral_library,
            pubchem=pubchem,
            lmdb_dir=lmdb_dir,
            generate_data_only=generate_data_only,
        )

    # Seed before resolving splits, constructing datamodules, or constructing models.
    # Experiment runs always provide this field explicitly; legacy checkpoint
    # readers do not call this training entrypoint.
    if stage in {"pretrain", "finetune"}:
        random_seed = training_cfg.random_seed
        if random_seed is None or isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
            raise ValueError(
                f"training_config.random_seed must be a non-boolean integer >= 0 for stage={stage!r}; "
                f"received {random_seed!r}."
            )
        ptl.seed_everything(random_seed, workers=True)

    if stage == "finetune" and spectral_library is not None:
        raise ValueError(
            "Stage 3 finetuning does not accept a runtime spectral-library source. "
            "Set data_config.spectral_library_path in the FinetuneDataConfig; "
            f"received runtime spectral_library={str(spectral_library)!r}."
        )

    # The configured data source is authoritative for Stage 3. Other stages
    # retain the legacy argument because their data config types differ.
    if stage == "finetune" or spectral_library is None:
        if data_cfg.spectral_library_path:
            spectral_library = Path(data_cfg.spectral_library_path)
        else:
            raise ValueError(
                "FinetuneDataConfig.spectral_library_path is required for Stage 3 "
                "finetuning; no runtime spectral-library source is accepted."
                if stage == "finetune"
                else "spectral_library must be provided either as argument or in "
                "data_cfg.spectral_library_path"
            )

    # Determine LMDB directory (ensure it's a string, never None)
    if lmdb_dir is None:
        if data_cfg.lmdb_dir and data_cfg.lmdb_dir:
            lmdb_dir = data_cfg.lmdb_dir
        else:
            lmdb_dir = "data/lmdb_splits"

    # Ensure lmdb_dir is not None (for type checker)
    assert lmdb_dir is not None, "lmdb_dir should never be None at this point"

    requested_finetune_model_cfg = None
    resolved_checkpoint = None
    resolved_fidelity_target = None
    materialized_checkpoint = None
    requested_split_dir = None

    # Validate stage and narrow config types before accessing stage-specific fields.
    # Each branch copies data fields into the appropriate architecture config and
    # decides whether molecule-exclusive batches are needed.
    if stage == "pretrain":
        requested_split_dir = resolve_requested_split_dir(
            Path(lmdb_dir), data_cfg, spectral_library
        )
        logging.getLogger(__name__).info(
            "Resolved split directory: %s", requested_split_dir
        )
        print(f"[train_from_configs] Resolved split directory: {requested_split_dir}")
        # The architecture is authoritative; data/tokenization metadata must
        # match it rather than silently overwriting it.
        if model_cfg.architecture.formula_length != data_cfg.formula_length:
            raise ValueError(
                "Formula length mismatch for Stage 1: "
                f"model value={model_cfg.architecture.formula_length!r}, "
                f"data value={data_cfg.formula_length!r}."
            )
        use_exclusive_batches = training_cfg.ssl_method == "barlow_twins"
        pooling_strategy = getattr(model_cfg, 'pooling_strategy', None)
        if pooling_strategy is not None and training_cfg.ssl_method == "barlow_twins":
            raise ValueError(
                f"pooling_strategy='{pooling_strategy}' is incompatible with "
                f"ssl_method='barlow_twins'. Barlow Twins uses "
                f"MoleculeExclusiveSampler (one spectrum per molecule), so "
                f"molecule-level pooling is a no-op. Either set "
                f"pooling_strategy=None or use a different SSL method."
            )
    elif stage == "finetune":
        if not isinstance(data_cfg, FinetuneDataConfig):
            raise TypeError(
                f"stage='finetune' requires FinetuneDataConfig, "
                f"got {type(data_cfg).__name__}"
            )
        if not isinstance(model_cfg, FinetuneModelConfig):
            raise TypeError(
                f"stage='finetune' requires FinetuneModelConfig, "
                f"got {type(model_cfg).__name__}"
            )
        if not isinstance(training_cfg, FinetuneTrainingConfig):
            raise TypeError(
                f"stage='finetune' requires FinetuneTrainingConfig, "
                f"got {type(training_cfg).__name__}"
            )

        # This ablation is deliberately standalone.  Validate its execution
        # contract before split/checkpoint/upstream resolution so a formula-only
        # run cannot accidentally acquire pretrained or coupled-transfer state.
        _validate_formula_cls_mlp_training_contract(model_cfg, training_cfg)

        requested_split_dir = resolve_requested_split_dir(
            Path(lmdb_dir), data_cfg, spectral_library
        )
        logging.getLogger(__name__).info(
            "Resolved split directory: %s", requested_split_dir
        )
        print(f"[train_from_configs] Resolved split directory: {requested_split_dir}")
        requested_finetune_model_cfg = cast(FinetuneModelConfig, copy.deepcopy(model_cfg))
        embedding_source = model_cfg.classifier.embedding_source
        checkpoint_required = (
            training_cfg.load_mode != "from_scratch"
            or embedding_source in ("head", "last_hidden_layer")
        )
        # Resolve checkpoint-owned fields before checking data compatibility,
        # data preparation, or model construction. This makes metadata errors
        # and legacy config conflicts deterministic for every entry point.
        if checkpoint_required:
            if not training_cfg.checkpoint_path:
                raise ValueError(
                    "Checkpoint-backed finetuning requires checkpoint_path; "
                    f"load_mode={training_cfg.load_mode!r}, "
                    f"embedding_source={model_cfg.classifier.embedding_source!r}."
                )
            # Resolve the canonical metadata-only source, validate provenance, and
            # only then materialize tensors.  This ordering prevents invalid split
            # requests from constructing a datamodule/model or touching torch.load.
            from ..model.checkpoint_metadata import (
                build_effective_finetune_model_config,
                materialize_checkpoint,
                resolve_checkpoint_source,
            )
            bound_path = os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT")
            bound_sha = os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256")
            if (bound_path is None) != (bound_sha is None):
                raise ValueError(
                    "Upstream checkpoint binding requires both EXPERIMENT_UPSTREAM_CHECKPOINT and "
                    f"EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256; path={bound_path!r}, sha256={bound_sha!r}."
                )
            configured_sha = training_cfg.checkpoint_sha256
            if configured_sha is not None and bound_sha is not None and configured_sha != bound_sha:
                raise ValueError(
                    "Configured checkpoint_sha256 does not match experiment binding: "
                    f"configured={configured_sha!r}, bound={bound_sha!r}."
                )
            expected_sha = configured_sha or bound_sha
            if bound_path is not None:
                configured_path = Path(training_cfg.checkpoint_path).expanduser().resolve()
                if configured_path != Path(bound_path).expanduser().resolve():
                    raise ValueError(
                        "Configured checkpoint_path does not match the experiment upstream binding: "
                        f"configured={configured_path!r}, bound={Path(bound_path).expanduser().resolve()!r}."
                    )
                expected_sha = bound_sha
            resolved_checkpoint = resolve_checkpoint_source(
                training_cfg.checkpoint_path,
                requested_model_config=model_cfg,
                expected_checkpoint_sha256=expected_sha,
            )
            if model_cfg.classifier.ablation_ground_truth_embedding_fraction is not None:
                from src.training.embedding_ablation import validate_fidelity_head_provenance
                resolved_fidelity_target = validate_fidelity_head_provenance(resolved_checkpoint.head_provenance)
                required_annotations = {training_cfg.train_annotation, resolved_fidelity_target.target_name}
                missing_annotations = required_annotations.difference(data_cfg.annotations_to_generate)
                if missing_annotations:
                    raise ValueError(
                        "Embedding-fidelity annotations must include the class and selected head targets: "
                        f"required={sorted(required_annotations)!r}, missing={sorted(missing_annotations)!r}, "
                        f"configured={data_cfg.annotations_to_generate!r}."
                    )
            # The checkpoint owns mask_logic; source resolution already rejected explicit conflicts.
            validate_finetune_data_config_against_checkpoint(
                data_config=data_cfg,
                checkpoint_path=resolved_checkpoint,
                requested_split_dir=requested_split_dir,
                mask_logic=resolved_checkpoint.mask_logic,
            )
            if training_cfg.load_mode == "encoder_and_representation_head" and resolved_checkpoint.stage != "pretrain":
                raise ValueError(
                    "Fresh coupled representation transfer requires a Stage-1 source; "
                    f"checkpoint={resolved_checkpoint.checkpoint_path!r}, source_stage={resolved_checkpoint.stage!r}."
                )
            if training_cfg.load_mode in {"strict", "finetuned_full", "resume"} and resolved_checkpoint.stage != "finetune":
                raise ValueError(
                    "Self-contained Stage-3 restore requires a finetune artifact source; "
                    f"checkpoint={resolved_checkpoint.checkpoint_path!r}, source_stage={resolved_checkpoint.stage!r}."
                )
            if embedding_source in ("head", "last_hidden_layer") and training_cfg.load_mode not in {"encoder_and_representation_head", "strict", "finetuned_full", "resume"}:
                raise ValueError(
                    "Head-derived embeddings require coupled transfer or self-contained Stage-3 restore; "
                    f"received mode={training_cfg.load_mode!r}, embedding_source={embedding_source!r}."
                )
            if embedding_source == "encoder" and training_cfg.load_mode == "encoder_and_representation_head":
                raise ValueError(
                    "load_mode='encoder_and_representation_head' requires embedding_source='head' or 'last_hidden_layer'; "
                    f"received embedding_source={embedding_source!r}."
                )
            if training_cfg.load_mode == "encoder_and_representation_head":
                alternate_sources = {
                    name: value for name, value in {
                        "encoder_checkpoint": training_cfg.encoder_checkpoint,
                        "head_checkpoint": training_cfg.head_checkpoint,
                    }.items() if value is not None
                }
                if alternate_sources:
                    raise ValueError(
                        "Coupled representation transfer accepts checkpoint_path as its only tensor source; "
                        f"alternate sources={alternate_sources!r}."
                    )
            materialized_checkpoint = materialize_checkpoint(resolved_checkpoint)
            model_cfg = build_effective_finetune_model_config(
                model_cfg,
                resolved_checkpoint,
                from_scratch=training_cfg.load_mode == "from_scratch",
            )
        else:
            from ..model.checkpoint_metadata import build_effective_finetune_model_config
            model_cfg = build_effective_finetune_model_config(model_cfg, None, from_scratch=True)

        validate_config_compatibility(data_cfg, model_cfg)
        if model_cfg.encoder_architecture.formula_length != data_cfg.formula_length:
            checkpoint_source = (
                str(resolved_checkpoint.metadata_path)
                if resolved_checkpoint is not None
                else "finetune model config"
            )
            raise ValueError(
                "Formula length mismatch: "
                f"checkpoint/config value={model_cfg.encoder_architecture.formula_length!r} "
                f"from {checkpoint_source!r}, data value={data_cfg.formula_length!r}. "
                f"data_config path={getattr(data_cfg, '_source_path', '<in-memory>')!r}."
            )
        ablation_fraction = model_cfg.classifier.ablation_ground_truth_embedding_fraction
        if ablation_fraction is not None:
            if training_cfg.train_annotation != "all_classes":
                raise ValueError(
                    "Embedding-fidelity ablation requires train_annotation='all_classes'; "
                    f"got {training_cfg.train_annotation!r}."
                )
            if training_cfg.embedding_loss_fraction != 0.0 or training_cfg.embedding_loss != "none":
                raise ValueError(
                    "Embedding-fidelity ablation is an auxiliary input path and cannot enable joint loss; "
                    f"got embedding_loss_fraction={training_cfg.embedding_loss_fraction!r}, "
                    f"embedding_loss={training_cfg.embedding_loss!r}."
                )
            if model_cfg.embedding_head is not None:
                raise ValueError(
                    "Embedding-fidelity ablation must not construct model_config.embedding_head; "
                    f"got embedding_head={model_cfg.embedding_head!r}."
                )
        if training_cfg.embedding_loss_fraction > 0:
            if model_cfg.classifier.classifier_type != "mlp":
                raise ValueError(
                    "embedding_loss_fraction > 0 requires classifier_type='mlp'; "
                    f"got {model_cfg.classifier.classifier_type!r}."
                )
            if model_cfg.embedding_head is None:
                raise ValueError(
                    "embedding_loss_fraction > 0 requires an explicit model_config.embedding_head."
                )
            if model_cfg.classifier.mlp_head is None:
                raise ValueError(
                    "embedding_loss_fraction > 0 requires an explicit classifier.mlp_head."
                )
            if training_cfg.train_annotation == training_cfg.embedding_target:
                raise ValueError(
                    f"embedding_target must differ from train_annotation when joint training "
                    f"is enabled; both are {training_cfg.train_annotation!r}."
                )
        use_exclusive_batches = False
        pooling_strategy = model_cfg.classifier.pooling_strategy
    elif stage == "head_pretrain":
        if not isinstance(data_cfg, HeadPretrainDataConfig):
            raise TypeError(
                f"stage='head_pretrain' requires HeadPretrainDataConfig, "
                f"got {type(data_cfg).__name__}"
            )
        if not isinstance(model_cfg, PretrainHeadConfig):
            raise TypeError(
                f"stage='head_pretrain' requires PretrainHeadConfig, "
                f"got {type(model_cfg).__name__}"
            )
        if not isinstance(training_cfg, PretrainHeadTrainingConfig):
            raise TypeError(
                f"stage='head_pretrain' requires PretrainHeadTrainingConfig, "
                f"got {type(training_cfg).__name__}"
            )
        # Cast to the narrower type for the call below.
        head_data_cfg = cast(HeadPretrainDataConfig, data_cfg)
        head_model_cfg = cast(PretrainHeadConfig, model_cfg)
        head_training_cfg = cast(PretrainHeadTrainingConfig, training_cfg)
        return _train_head_pretrain(head_data_cfg, head_model_cfg, head_training_cfg)
    else:
        raise ValueError(
            f"Unknown stage '{stage}'. Must be one of: pretrain, head_pretrain, finetune."
        )

    if stage == "finetune":
        # Validate every checkpoint that can provide encoder or pretraining-head
        # weights before data preparation or model construction.  In particular,
        # embedding_source='head'/'last_hidden_layer' loads a checkpoint even
        # when load_mode='from_scratch'.
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_model_cfg = cast(FinetuneModelConfig, model_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        loads_pretrained_weights = (
            finetune_training_cfg.load_mode in FINETUNE_ENCODER_LOADING_MODES
            or finetune_model_cfg.classifier.embedding_source
            in ("head", "last_hidden_layer")
        )
        if loads_pretrained_weights and not finetune_training_cfg.checkpoint_path:
            raise ValueError(
                f"Finetune configuration requires checkpoint_path because "
                f"load_mode='{finetune_training_cfg.load_mode}' or "
                f"embedding_source='{finetune_model_cfg.classifier.embedding_source}' "
                f"loads pretrained encoder/head weights, but checkpoint_path="
                f"{finetune_training_cfg.checkpoint_path!r}."
            )

    if use_exclusive_batches:
        print(
            f"[train_from_configs] Using molecule-exclusive batches for Barlow Twins pretraining"
        )

    multi_target: list[str] | None
    if stage == "finetune":
        finetune_model_for_targets = cast(FinetuneModelConfig, model_cfg)
        finetune_training_for_targets = cast(FinetuneTrainingConfig, training_cfg)
        if finetune_model_for_targets.classifier.ablation_ground_truth_embedding_fraction is not None:
            if resolved_fidelity_target is None:
                raise ValueError("Active embedding-fidelity requires a resolved checkpoint target before datamodule construction.")
            multi_target = [finetune_training_for_targets.train_annotation, resolved_fidelity_target.target_name]
        elif finetune_training_for_targets.embedding_loss_fraction > 0:
            multi_target = [finetune_training_for_targets.train_annotation, finetune_training_for_targets.embedding_target]
        else:
            multi_target = getattr(finetune_training_for_targets, "multi_target", None)
    else:
        multi_target = getattr(training_cfg, "multi_target", None)

    dm = SpectralLightningDataModule(
        spectral_library_path=spectral_library,
        pubchem_path=pubchem,
        data_config=data_cfg,
        mask_logic=model_cfg.mask_logic,
        test_fraction=data_cfg.test_fraction,
        val_fraction=data_cfg.val_fraction,
        batch_size=training_cfg.batch_size,
        lmdb_dir=lmdb_dir,
        barlow_exclusive_batches=use_exclusive_batches,
        train_annotation=training_cfg.train_annotation,
        target_classes=training_cfg.target_classes,
        multi_target=multi_target,
        pooling_strategy=pooling_strategy,
        cv_heldout_fold=_cv_heldout_fold,
        cv_native_root=_cv_native_root,
        cv_native_publication=_cv_native_publication,
    )
    assert requested_split_dir is not None
    # Register ownership immediately after concrete datamodule construction;
    # every subsequent model/logger/callback/Trainer phase is covered by the
    # public wrapper's single failure boundary.
    if _cv_cleanup is not None:
        _cv_cleanup.register(dm)
    actual_split_dir = Path(dm.split_dir).resolve()
    if _cv_heldout_fold is None and actual_split_dir != requested_split_dir:
        raise AssertionError(
            "Datamodule resolved a different split directory than the preflight "
            f"path: requested={requested_split_dir}, actual={actual_split_dir}."
        )

    dm.prepare_data()
    dm.setup()

    # If only generating data, return early
    if generate_data_only:
        print(
            "[train_from_configs] Data generation complete (generate_data_only=True). Skipping training."
        )
        return None, None, dm

    # featurizer meta -> model
    meta = dm.featurizer_meta
    norm_vec = meta.get("norm_vec_formula_elements")
    max_dbe = meta.get("max_dbe_val")
    # --- Select Model based on Stage ---
    print(f"[train_from_configs] Initializing model for stage='{stage}'")
    target_dim: Any = None

    if stage == "pretrain":
        # Stage 1: Pre-training (Fingerprints / SSL / Embeddings)
        # Types were validated above; cast so pyrefly narrows within this branch.
        pretrain_model_cfg = cast(PretrainEncoderConfig, model_cfg)
        pretrain_training_cfg = cast(PretrainEncoderTrainingConfig, training_cfg)
        pretrain_data_cfg = cast(EncoderPretrainDataConfig, data_cfg)

        # Resolve target dimension based on annotation type
        train_annotation = pretrain_training_cfg.train_annotation
        if pretrain_training_cfg.multi_target:
            target_dims = {}
            for target in pretrain_training_cfg.multi_target:
                if target in EMBEDDING_DIMS:
                    target_dims[target] = EMBEDDING_DIMS[target]
                elif target == "fingerprint":
                    if not pretrain_data_cfg.fingerprint_params:
                        raise ValueError(
                            "data_cfg.fingerprint_params must be defined for Stage 1 multi-target pretraining "
                            "when 'fingerprint' is in multi_target."
                        )
                    target_dims[target] = pretrain_data_cfg.fingerprint_params.fpSize
                else:
                    raise ValueError(
                        f"Unsupported target '{target}' in multi_target for Stage 1. "
                        f"Only fingerprint and embedding targets are supported."
                    )
            target_dim = target_dims
            print(f"[train_from_configs] Multi-target: {target_dims}")
        elif train_annotation in EMBEDDING_DIMS:
            model_name = train_annotation
            target_dim = EMBEDDING_DIMS[model_name]
            print(f"[train_from_configs] Embedding target: {model_name}, dim={target_dim}")
        elif train_annotation == "fingerprint":
            if not pretrain_data_cfg.fingerprint_params:
                raise ValueError(
                    "data_cfg.fingerprint_params must be defined for Stage 1 pretraining when train_annotation='fingerprint'. "
                    "Ensure that fingerprint_params is configured in your data config."
                )
            target_dim = pretrain_data_cfg.fingerprint_params.fpSize
            print(f"[train_from_configs] Fingerprint target: dim={target_dim}")
        elif train_annotation == "class":
            target_dim = 2
            print(f"[train_from_configs] Class target: dim={target_dim}")
        elif train_annotation == "all_classes":
            target_dim = (
                len(FLAT_CLASSES)
                if pretrain_training_cfg.target_classes is None
                else len(pretrain_training_cfg.target_classes)
            )
            print(f"[train_from_configs] All-class target: dim={target_dim}")
        else:
            raise ValueError(
                "Unsupported Stage 1 train_annotation for target dimension: "
                f"{train_annotation!r}; expected 'class', 'all_classes', "
                "'fingerprint', or a known embedding target."
            )

        model = SpectralTokenRegressor(
            config=pretrain_model_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            mask_logic=model_cfg.mask_logic,
            target_dim=target_dim,
            projection_dim=pretrain_model_cfg.projection_dim,
        )

        # Load weights if requested (for Stage 1 pretraining)
        if (
            pretrain_training_cfg.load_mode != "from_scratch"
            and pretrain_training_cfg.load_mode != "resume"
        ):
            if not pretrain_training_cfg.checkpoint_path:
                raise ValueError(
                    f"load_mode='{pretrain_training_cfg.load_mode}' requires checkpoint_path but none was provided. "
                    f"checkpoint_path={pretrain_training_cfg.checkpoint_path}"
                )
            # For Stage 1, only encoder loading makes sense (to initialize encoder from previous pretraining)
            if pretrain_training_cfg.load_mode in ["encoder_only", "strict"]:
                load_weights(
                    model, pretrain_training_cfg.checkpoint_path, pretrain_training_cfg.load_mode
                )
            else:
                raise ValueError(
                    f"load_mode='{pretrain_training_cfg.load_mode}' is not supported for Stage 1 (pretrain). "
                    f"Stage 1 only supports: 'from_scratch', 'resume', 'encoder_only', 'strict'. "
                    f"Use 'encoder_only' to load encoder weights from a previous pretraining checkpoint."
                )

        model.encoder = _compile_encoder(model.encoder)

        lit = Stage1LitModule(
            model_config=pretrain_model_cfg,
            training_config=pretrain_training_cfg,
            data_config=pretrain_data_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            target_dim=target_dim,
            model=model,
        )

        val_record = getattr(getattr(dm, "engine", None), "prepared_role_populations", {}).get("val")
        val_is_attested_empty = (
            _cv_heldout_fold is not None
            and val_record is not None
            and int(val_record.survivor_count) == 0
            and getattr(val_record, "status", None) in {"empty_native_role", "empty_after_canonical_filter"}
        )
        if _cv_heldout_fold is not None and "val" not in dm.datasets and not val_is_attested_empty:
            raise ValueError("CV validation dataset is missing without an attested zero-survivor role population: fold=%s, records=%r." % (_cv_heldout_fold, getattr(getattr(dm, "engine", None), "prepared_role_populations", {})))
        if list_exclusion:
            monitor_metric = "train/loss"
            monitor_mode = "min"
        elif pretrain_training_cfg.multi_target:
            monitor_metric = "train/loss" if val_is_attested_empty else "val/loss"
            monitor_mode = "min"
        else:
            monitor_metric = "train/loss_fp" if val_is_attested_empty else "val/loss_fp"
            monitor_mode = "min"
        if val_is_attested_empty:
            print(
                f"[train_from_configs] CV fold={_cv_heldout_fold} has an explicitly "
                f"empty validation survivor role; monitoring {monitor_metric} instead."
            )

    elif stage == "head_pretrain":
        # Stage 2: Head pretraining on embeddings
        # Cast to the narrower type for the call below.
        head_data_cfg = cast(HeadPretrainDataConfig, data_cfg)
        head_model_cfg = cast(PretrainHeadConfig, model_cfg)
        head_training_cfg = cast(PretrainHeadTrainingConfig, training_cfg)
        return _train_head_pretrain(
            data_cfg=head_data_cfg,
            model_cfg=head_model_cfg,
            training_cfg=head_training_cfg,
        )

    else:
        # Stage 3: Fine-tuning / Classification
        # Types were validated above; cast so pyrefly narrows within this branch.
        model_cfg = cast(FinetuneModelConfig, model_cfg)
        training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        data_cfg = cast(FinetuneDataConfig, data_cfg)

        target_indices = None
        if training_cfg.target_classes is not None:
            # Slicing mode: we assume LMDB has all_classes labels
            target_indices = []
            for t in training_cfg.target_classes:
                if t in FLAT_CLASSES:
                    target_indices.append(FLAT_CLASSES.index(t))
                else:
                    raise ValueError(f"Target class '{t}' not found in FLAT_CLASSES")

            class_names = training_cfg.target_classes
            num_classes = len(target_indices)
        elif "all_classes" in data_cfg.annotations_to_generate:
            # Multi-label mode: predict all 25 classes from FLAT_CLASSES
            class_names = FLAT_CLASSES
            num_classes = len(FLAT_CLASSES)
        else:
            # Standard mode (legacy fallback if mol_annotation="class")
            class_name = "amphetamine"
            class_names = [class_name, "negative"]
            num_classes = 2

        train_meta = dm.split_meta["train"]
        if training_cfg.embedding_loss_fraction > 0 and dm.multi_target:
            primary_meta = train_meta.get("per_target", {}).get(training_cfg.train_annotation)
            if primary_meta is None:
                raise ValueError(
                    f"Missing class metadata for primary target {training_cfg.train_annotation!r}; "
                    f"available per-target metadata={list(train_meta.get('per_target', {}).keys())}."
                )
            train_meta = primary_meta

        # If we have target_indices, we need to extract the specific weights for those classes
        if target_indices is not None and train_meta.get("is_multilabel"):
            full_weights = compute_class_weight_from_meta(
                train_meta,
                false_negative_penalty=training_cfg.false_negative_penalty_factor,
                class_names=FLAT_CLASSES,
            )
            class_weight = full_weights[target_indices]
        else:
            class_weight = compute_class_weight_from_meta(
                train_meta,
                false_negative_penalty=training_cfg.false_negative_penalty_factor,
                class_names=class_names,
            )

        print(
            f"[train_from_configs] Using class weights computed from datamodule metadata (train split). Classes: {class_names}"
        )

        embedding_target_dim = None
        if training_cfg.embedding_loss_fraction > 0:
            target = training_cfg.embedding_target
            if target in EMBEDDING_DIMS:
                embedding_target_dim = EMBEDDING_DIMS[target]
            elif target == "fingerprint":
                if data_cfg.fingerprint_params is None:
                    raise ValueError(
                        "embedding_target='fingerprint' requires data_cfg.fingerprint_params "
                        "with a positive fpSize."
                    )
                embedding_target_dim = int(data_cfg.fingerprint_params.fpSize)
            elif target == "all_classes":
                embedding_target_dim = len(FLAT_CLASSES)
            elif target == "class":
                embedding_target_dim = 2
            else:
                raise ValueError(
                    f"Unsupported embedding_target={target!r}; expected one of the "
                    "Stage 1 annotation targets."
                )
            if embedding_target_dim <= 0:
                raise ValueError(
                    f"Resolved embedding target dimension must be positive, got "
                    f"{embedding_target_dim} for target={target!r}."
                )

        # ------------------------------------------------------------------
        # Optionally load pretraining head for "head" or "last_hidden_layer" embedding source
        # ------------------------------------------------------------------
        pretraining_head: Optional[nn.Module] = None
        if model_cfg.classifier.embedding_source in ("head", "last_hidden_layer"):
            if training_cfg.load_mode not in {"encoder_and_representation_head", "strict", "finetuned_full", "resume"}:
                raise ValueError(
                    "Head-derived embeddings require coupled transfer or self-contained Stage-3 restore; "
                    f"received load_mode={training_cfg.load_mode!r}, embedding_source={model_cfg.classifier.embedding_source!r}."
                )
            if materialized_checkpoint is None:
                raise ValueError("Coupled representation transfer requires a resolved materialized checkpoint source.")
            from ..model.representation_checkpoint import build_representation_head
            pretraining_head = build_representation_head(
                materialized_checkpoint,
                norm_vec,
                max_dbe,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

        model = SimpleTokenClassifier(
            model_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            num_classes=num_classes,
            mask_logic=model_cfg.mask_logic,
            pretraining_head=pretraining_head,
            embedding_target_dim=embedding_target_dim,
        )

        # Load weights if requested (for Stage 2 finetuning)
        if (
            training_cfg.load_mode != "from_scratch"
            and training_cfg.load_mode != "resume"
        ):
            if not training_cfg.checkpoint_path:
                raise ValueError(
                    f"load_mode='{training_cfg.load_mode}' requires checkpoint_path but none was provided. "
                    f"checkpoint_path={training_cfg.checkpoint_path}"
                )
            # Stage 3 supports explicit encoder-only, coupled representation,
            # self-contained strict/full, and finetuned encoder transfers.
            valid_stage2_modes = [
                "encoder_only",
                "encoder_and_representation_head",
                "strict",
                "finetuned_encoder",
                "finetuned_full",
            ]
            if training_cfg.load_mode in valid_stage2_modes:
                if materialized_checkpoint is None:
                    raise ValueError("Checkpoint load requested without a materialized canonical source.")
                load_weights(model, materialized_checkpoint, training_cfg.load_mode)
            else:
                raise ValueError(
                    f"load_mode='{training_cfg.load_mode}' is not supported for Stage 2 (finetune). "
                    f"Stage 2 supports: {valid_stage2_modes}."
                )

        if model_cfg.model_kind != "formula_cls_mlp":
            model.encoder = _compile_encoder(model.encoder)

        # ------------------------------------------------------------------
        # Branch: non-MLP backends (XGBoost, RF, TabPFN, TabICL)
        # ------------------------------------------------------------------
        if model_cfg.classifier.classifier_type != "mlp":
            # Non-MLP classifiers always require a frozen encoder
            print(
                f"[train_from_configs] Non-MLP backend '{model_cfg.classifier.classifier_type}' detected. "
                f"Freezing encoder. Will extract embeddings, then fit classifier per class."
            )
            for param in model.encoder.parameters():
                param.requires_grad = False
            if model.pretraining_head is not None:
                for param in model.pretraining_head.parameters():
                    param.requires_grad = False

            # Derive checkpoint directory early (same logic as below)

            save_dir = os.environ.get("CUSTOM_LOG_DIR", "logs")
            log_name = os.environ.get("CUSTOM_LOG_NAME", f"gnn_{stage}")
            logger_csv = _create_csv_logger(save_dir=save_dir, log_name=log_name)
            ckpt_dir = Path(logger_csv.log_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_experiment_attempt_marker(ckpt_dir, training_cfg)

            # Save metadata
            target_bounds_path = ckpt_dir / "bounds_meta.json"
            if not target_bounds_path.exists():
                with open(target_bounds_path, "w") as fh:
                    json.dump(dm.bounds, fh, indent=2)

            target_featurizer_meta_path = ckpt_dir / "featurizer_meta.json"
            if not target_featurizer_meta_path.exists():
                with open(target_featurizer_meta_path, "w") as fh:
                    json.dump(dm.featurizer_meta, fh, indent=2)

            configs_path = ckpt_dir / "configs_used.json"
            cfg_payload = {
                **_split_checkpoint_provenance(dm, data_cfg),
                "data_config": _dataclass_to_dict(data_cfg),
                "model_config": _dataclass_to_dict(requested_finetune_model_cfg),
                "training_config": _dataclass_to_dict(training_cfg),
                "artifact_metadata": _stage3_artifact_metadata(
                    model_cfg, training_cfg, resolved_checkpoint
                ),
            }
            if not configs_path.exists():
                with open(configs_path, "w") as fh:
                    json.dump(cfg_payload, fh, indent=2)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            use_deferred_tabpfn = (
                model_cfg.classifier.classifier_type == "tabpfn"
                and model_cfg.classifier.output_mode == "independent_binary"
                and model_cfg.classifier.pooling_strategy in (None, "mean")
            )
            if use_deferred_tabpfn:
                from types import SimpleNamespace
                import gc
                with tempfile.TemporaryDirectory(prefix="tabpfn-raw-embeddings-") as scratch:
                    deferred_results = _extract_embeddings_for_classifier(
                        model, dm, training_cfg, device,
                        materialized_checkpoint=materialized_checkpoint,
                        split_identity=_split_checkpoint_provenance(dm, data_cfg),
                        deferred_features=True, scratch_dir=Path(scratch),
                    )
                    # Extraction is the final use of the encoder; the returned
                    # datamodule remains caller-owned and is deliberately kept.
                    model.cpu()
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    fit_config = SimpleNamespace(config=SimpleNamespace(classifier=model_cfg.classifier))
                    _train_non_mlp_classifier(
                        model=fit_config,
                        datamodule=None,
                        training_cfg=training_cfg,
                        target_names=class_names,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        embedding_results=deferred_results,
                        materialized_checkpoint=materialized_checkpoint,
                        split_identity=_split_checkpoint_provenance(dm, data_cfg),
                    )
            else:
                _train_non_mlp_classifier(
                    model=model,
                    datamodule=dm,
                    training_cfg=training_cfg,
                    target_names=class_names,
                    ckpt_dir=ckpt_dir,
                    device=device,
                    materialized_checkpoint=materialized_checkpoint,
                    split_identity=_split_checkpoint_provenance(dm, data_cfg),
                )

            print(
                f"[train_from_configs] Non-MLP classifier training complete. Results saved to {ckpt_dir}"
            )
            return None, None, dm

        # ------------------------------------------------------------------
        # MLP backend (default, backward-compatible)
        # ------------------------------------------------------------------
        # If pooling_strategy is set, ensure the datamodule has pooling enabled
        # (MoleculeGroupingBatchSampler for all splits).
        if model_cfg.classifier.pooling_strategy is not None:
            assert dm.pooling_strategy is not None, (
                f"MLP pooling requires pooling_strategy to be set on the datamodule. "
                f"model_cfg.classifier.pooling_strategy='{model_cfg.classifier.pooling_strategy}' "
                f"but dm.pooling_strategy is None. "
                f"Ensure pooling_strategy is propagated via the data config or training config."
            )

        # Validate and apply encoder freezing
        if training_cfg.freeze_encoder:
            allowed_modes = [
                "encoder_only",
                "encoder_and_representation_head",
                "strict",
                "finetuned_encoder",
                "finetuned_full",
            ]
            if training_cfg.load_mode not in allowed_modes:
                raise ValueError(
                    f"Invalid configuration: freeze_encoder=True requires loading from a checkpoint. "
                    f"Allowed load_modes: {allowed_modes}. "
                    f"Current configuration: load_mode={training_cfg.load_mode}, freeze_encoder={training_cfg.freeze_encoder}"
                )
            print("[train_from_configs] Freezing encoder parameters.")
            for param in model.encoder.parameters():
                param.requires_grad = False
            if model.pretraining_head is not None:
                print("[train_from_configs] Freezing pretraining head parameters.")
                for param in model.pretraining_head.parameters():
                    param.requires_grad = False

        if target_indices is not None:
            lit = GNNLitModule(
                model,
                training_cfg,
                class_weight=class_weight,
                batch_size=training_cfg.batch_size,
                target_indices=target_indices,
                flat_classes=FLAT_CLASSES,
            )
        elif "all_classes" in data_cfg.annotations_to_generate:
            lit = GNNLitModule(
                model,
                training_cfg,
                class_weight=class_weight,
                batch_size=training_cfg.batch_size,
                flat_classes=FLAT_CLASSES,
            )
        else:
            lit = GNNLitModule(
                model,
                training_cfg,
                class_weight=class_weight,
                batch_size=training_cfg.batch_size,
            )

        fbeta_metric_name = f"fbeta_{training_cfg.fbeta_beta:.1f}"
        monitor_metric = "train/loss" if list_exclusion else f"val/{fbeta_metric_name}"
        monitor_mode = "min" if list_exclusion else "max"
        print(
            f"[train_from_configs] Model selection metric: {monitor_metric} (mode: {monitor_mode})"
        )

    # --- Create logger first to lock in version so we can derive checkpoint dir early ---
    save_dir = os.environ.get("CUSTOM_LOG_DIR", "logs")
    log_name = os.environ.get("CUSTOM_LOG_NAME", f"gnn_{stage}")
    logger = _create_csv_logger(save_dir=save_dir, log_name=log_name)
    # CHANGED: place checkpoints directly in logger.log_dir (next to metrics.csv)
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Publish the attempt marker before substantive artifacts.  The runner uses
    # this marker, together with its generated config and provenance, to adopt a
    # complete orphan safely after a process crash.
    attempt_id = os.environ.get("EXPERIMENT_ATTEMPT_ID")
    if attempt_id:
        marker = {
            "attempt_id": attempt_id,
            "phase": os.environ.get("EXPERIMENT_PHASE"),
            "phase_digest": os.environ.get("EXPERIMENT_PHASE_DIGEST"),
            "semantic_identity": os.environ.get("EXPERIMENT_SEMANTIC_IDENTITY"),
            "seed": int(training_cfg.random_seed),
            "log_dir": str(ckpt_dir),
            "upstream_checkpoint": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT"),
            "upstream_checkpoint_sha256": os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256"),
        }
        marker_path = ckpt_dir / "experiment_attempt.json"
        marker_path.write_text(json.dumps(marker, indent=2) + "\n")

    # --- Save bounds + configs BEFORE training ---
    target_bounds_path = ckpt_dir / "bounds_meta.json"
    if not target_bounds_path.exists():
        with open(target_bounds_path, "w") as fh:
            json.dump(dm.bounds, fh, indent=2)

    target_featurizer_meta_path = ckpt_dir / "featurizer_meta.json"
    if not target_featurizer_meta_path.exists():
        with open(target_featurizer_meta_path, "w") as fh:
            json.dump(dm.featurizer_meta, fh, indent=2)

    configs_path = ckpt_dir / "configs_used.json"
    cfg_payload = {
        **_split_checkpoint_provenance(dm, data_cfg),
        "data_config": _dataclass_to_dict(data_cfg),
        "model_config": (
            _dataclass_to_dict(requested_finetune_model_cfg)
            if stage == "finetune"
            else _dataclass_to_dict(model_cfg)
        ),
        "training_config": _dataclass_to_dict(training_cfg),
    }
    if stage == "finetune":
        cfg_payload["artifact_metadata"] = _stage3_artifact_metadata(
            model_cfg, training_cfg, resolved_checkpoint
        )
    elif stage == "pretrain":
        cfg_payload["artifact_metadata"] = _stage1_artifact_metadata(
            cast(PretrainEncoderConfig, model_cfg),
            cast(PretrainEncoderTrainingConfig, training_cfg),
            target_dim,
            configs_path,
        )
    if stage == "pretrain" and _cv_heldout_fold is not None:
        cfg_payload["cv_role_populations"] = {
            role: (record.as_dict() if hasattr(record, "as_dict") else dict(record))
            for role, record in getattr(dm.engine, "prepared_role_populations", {}).items()
        }
        cfg_payload["selection_monitor"] = {
            "metric": monitor_metric,
            "mode": monitor_mode,
            "reason": "empty validation survivor role" if "val" not in dm.datasets else "nonempty validation survivor role",
        }
        publication = getattr(dm.engine, "cv_native_publication", None)
        if publication is None:
            raise ValueError(f"CV fold={_cv_heldout_fold} lacks native publication while finalizing metadata.")
        from ..data.cv_split_manifest import cv_split_semantic_identity
        heldout_path = publication.fold_path(_cv_heldout_fold)
        heldout_keys = pl.scan_parquet(heldout_path).select("base_inchikey").unique().collect()["base_inchikey"].to_list()
        assignment = pl.scan_parquet(publication.assignment_path).select(["base_inchikey", "heldout_fold_id"])
        complement_keys = assignment.filter(pl.col("heldout_fold_id") != _cv_heldout_fold).select("base_inchikey").unique().collect()["base_inchikey"].to_list()
        key_digest = lambda values: hashlib.sha256(json.dumps(sorted(str(value) for value in values), separators=(",", ":")).encode()).hexdigest()
        cfg_payload.update({
            "fold_id": _cv_heldout_fold,
            "cv_schema": publication.manifest.schema,
            "native_schema": "cv-native-v2",
            "cv_folds": publication.manifest.cv_folds,
            "split_manifest_id": cv_split_semantic_identity(publication.manifest),
            "assignment_digest": publication.manifest.assignment_digest,
            "exclusion_keys_digest": publication.manifest.exclusion["key_set_digest"],
            "source_digest": publication.manifest.source_digest,
            "splitting_seed": publication.manifest.seed,
            "heldout_key_digest": key_digest(heldout_keys),
            "complement_key_digest": key_digest(complement_keys),
        })
        cfg_payload["cv_context"] = {
            "fold_id": _cv_heldout_fold,
            "native_schema": "cv-native-v2",
            "split_dir": str(Path(dm.split_dir).resolve()),
        }
        cfg_payload["native_identity"] = {
            **_split_checkpoint_provenance(dm, data_cfg),
            "native_schema": "cv-native-v2",
        }
        cfg_payload["cache_manifest_path"] = str((ckpt_dir / "precomputed_embeddings" / "cache_manifest.json").resolve())
    if not configs_path.exists():
        if stage == "pretrain" and _cv_heldout_fold is not None:
            temporary = configs_path.with_name(f".{configs_path.name}.{os.getpid()}.tmp")
            with temporary.open("w") as fh:
                json.dump(cfg_payload, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temporary, configs_path)
            parent_fd = os.open(configs_path.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        else:
            with open(configs_path, "w") as fh:
                json.dump(cfg_payload, fh, indent=2)

    # list_exclusion deliberately has no metric-selected checkpoint or stopping callback.
    ckpt_cb = None if list_exclusion else ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        filename="best_model",
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    early_stop_cb = None if list_exclusion else EarlyStopping(
        monitor=monitor_metric,
        patience=training_cfg.early_stop_patience,
        mode=monitor_mode,
        min_delta=training_cfg.min_delta,
        verbose=True,
    )
    epoch_metrics_cb = EpochMetricsLogger()
    final_metrics_cb = FinalMetricsWriter()

    callbacks = [cb for cb in (ckpt_cb, lr_cb, early_stop_cb, epoch_metrics_cb) if cb is not None]
    if stage != "finetune":
        callbacks.append(final_metrics_cb)

    # Add NaN-guard callback for pretraining (debug NaN explosions)
    if stage == "pretrain":
        callbacks.append(NaNGuardCallback())

    # Handle Resume logic - when resuming, we load weights but start fresh training
    # based on current config only (epoch 0, gamma scheduling from scratch, etc.)
    ckpt_path = None
    max_epochs = training_cfg.epochs
    if training_cfg.load_mode == "resume" and training_cfg.checkpoint_path:
        # Resume is a self-contained Stage-3 restore. The canonical source was
        # already materialized during preflight; never reopen its raw path.
        if materialized_checkpoint is None:
            raise ValueError("Resume requested without the preflight materialized checkpoint.")
        load_weights(lit.model, materialized_checkpoint, mode="finetuned_full")
        print(
            f"[train_from_configs] Loaded weights from {training_cfg.checkpoint_path}"
        )
        print(
            f"[train_from_configs] Starting fresh training for {training_cfg.epochs} epochs based on current config"
        )

    # Enable PyTorch autograd anomaly detection when the environment variable
    # TORCH_ANOMALY_DETECT=1 or TORCH_ANOMALY_DETECT=true is set. This causes
    # the autograd engine to record the full backward graph and detect NaN/Inf
    # gradients at the source operation (slower, but invaluable for debugging).
    if os.environ.get("TORCH_ANOMALY_DETECT", "").lower() in ("1", "true"):
        print("[train_from_configs] TORCH_ANOMALY_DETECT enabled; turning on autograd anomaly detection.")
        torch.autograd.set_detect_anomaly(True, check_nan=True)

    # Gradient clipping: only the pretrain encoder config carries the field;
    # finetune and head-pretrain configs do not have it.
    gradient_clip_val: Optional[float] = None
    if hasattr(training_cfg, "gradient_clip_val"):
        gradient_clip_val = training_cfg.gradient_clip_val

    trainer = ptl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        precision=training_cfg.precision,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
        gradient_clip_val=gradient_clip_val,
        enable_checkpointing=not list_exclusion,
        limit_val_batches=0 if list_exclusion else 1.0,
        num_sanity_val_steps=0 if list_exclusion else 2,
    )

    if stage == "finetune":
        # Logger artifacts are shared across DDP ranks.  Let global zero remove
        # stale MLP artifacts, then use Lightning's strategy barrier so no rank
        # starts fitting before cleanup has completed.
        _clean_mlp_artifacts_before_fit(
            trainer, Path(logger.log_dir), list_exclusion=list_exclusion
        )

    try:
        trainer.fit(lit, datamodule=dm, ckpt_path=ckpt_path, weights_only=False)
        if list_exclusion:
            from .list_exclusion_policy import finalize_checkpoint
            best_path = str(ckpt_dir / "best_model.ckpt")
            finalize_checkpoint(
                trainer, Path(best_path), configs_path, epochs=int(training_cfg.epochs)
            )
        else:
            best_path = ckpt_cb.best_model_path if ckpt_cb is not None else ""

        # Run post-fit evaluation with the selected policy's checkpoint.
        if best_path:
            if stage == "pretrain":
                pretrain_lit = cast(Stage1LitModule, lit)
                print(
                    f"[train_from_configs] Evaluating pretrain model on roles: "
                    f"{('train', 'test') if list_exclusion else ('train', 'val', 'test')}: {best_path}"
                )
                pretrain_lit.eval_prefix = "train"
                trainer.test(pretrain_lit, dataloaders=dm.train_dataloader(), ckpt_path=best_path, weights_only=False)
                train_metrics = {
                    k.replace("train/", ""): (v.item() if isinstance(v, torch.Tensor) else float(v))
                    for k, v in trainer.callback_metrics.items()
                    if k.startswith("train/")
                }

                val_metrics = {}
                if not list_exclusion:
                    pretrain_lit.eval_prefix = "val"
                    trainer.test(pretrain_lit, dataloaders=dm.val_dataloader(), ckpt_path=best_path, weights_only=False)
                    val_metrics = {
                        k.replace("val/", ""): (v.item() if isinstance(v, torch.Tensor) else float(v))
                        for k, v in trainer.callback_metrics.items()
                        if k.startswith("val/")
                    }

                pretrain_lit.eval_prefix = "test"
                test_population = _role_population(dm, "test") if list_exclusion else None
                if list_exclusion and test_population is not None and int(test_population["survivor_count"]) == 0:
                    test_metrics = {"evaluated": False, "valid_count": 0}
                else:
                    trainer.test(pretrain_lit, datamodule=dm, ckpt_path=best_path, weights_only=False)
                    test_metrics = {
                        k.replace("test/", ""): (v.item() if isinstance(v, torch.Tensor) else float(v))
                        for k, v in trainer.callback_metrics.items()
                        if k.startswith("test/")
                    }

                payload = {
                    "train": train_metrics,
                    **({} if list_exclusion else {"val": val_metrics}),
                    "test": test_metrics,
                    "epoch": pretrain_lit.current_epoch,
                    "hparams": dict(pretrain_lit.training_config.__dict__),
                }
                out_path = Path(logger.log_dir) / "final_metrics.json"
                out_path.write_text(json.dumps(payload, indent=2))
                print(
                    f"[train_from_configs] Saved combined best-model metrics to {out_path}"
                )

                # --- Save frozen-encoder reusable embeddings ---
                # Always write into a private directory first.  A partially
                # written train/val/test set must never look adoptable after a
                # worker interruption.
                from .list_exclusion_policy import _distributed_error
                export_error = None
                if not list_exclusion or trainer.is_global_zero:
                    cache_stage = None
                    try:
                        final_embeddings_dir = ckpt_dir / "precomputed_embeddings"
                        from ..utils.cv_artifact_lifecycle import OwnedCVStage
                        cache_stage = OwnedCVStage.create(
                            ckpt_dir,
                            artifact_kind="embedding-cache",
                            owner=f"{os.getpid()}:{ckpt_dir.resolve()}",
                        )
                        cache_stage.__enter__()
                        embeddings_dir = cache_stage.path
                        from .stage1_export import build_stage1_export_profile
                        export_model = _load_stage1_export_model(
                            pretrain_lit, best_path,
                            norm_vec_formula_elements=norm_vec,
                            max_dbe_val=max_dbe,
                        )
                        export_profile = build_stage1_export_profile(export_model, pretrain_lit.training_config)
                        try:
                            for split_name in (("train", "test") if list_exclusion else ("train", "val", "test")):
                                if hasattr(dm, "embedding_dataloader"):
                                    dl = dm.embedding_dataloader(split_name)
                                else:
                                    dl = dm.engine.embedding_dataloader(split_name)
                                pretrain_lit.save_split_embeddings(
                                    dataloader=dl,
                                    split_name=split_name,
                                    output_dir=embeddings_dir,
                                    device=str(trainer.strategy.root_device) if trainer.strategy else "cuda",
                                    export_model=export_model,
                                    export_profile=export_profile,
                                    expected_role_population=(
                                        (
                                            getattr(dm.engine, "prepared_role_populations", {})[split_name].as_dict()
                                            if hasattr(getattr(dm.engine, "prepared_role_populations", {}).get(split_name), "as_dict")
                                            else dict(getattr(dm.engine, "prepared_role_populations", {})[split_name])
                                        )
                                        if split_name in getattr(dm.engine, "prepared_role_populations", {})
                                        else None
                                    ),
                                )
                        finally:
                            del export_model
                        cache_source = type("CheckpointSource", (), {
                            "checkpoint_path": Path(best_path).resolve(),
                            "checkpoint_sha256": sha256_file(best_path),
                            "metadata_path": configs_path.resolve(),
                            "metadata_sha256": sha256_file(configs_path),
                        })()
                        from .cv_embedding_cache import publish_cv_embedding_cache
                        profile_payload = export_profile.as_dict()
                        profile_payload["required_columns"] = [
                            name for _, name in export_profile.output_columns
                        ] + [name for _, name in export_profile.hidden_columns]
                        cache_manifest = {
                            "schema_version": 2,
                            "required_splits": ["train", "test"] if list_exclusion else ["train", "val", "test"],
                            "checkpoint_path": str(cache_source.checkpoint_path),
                            "checkpoint_sha256": cache_source.checkpoint_sha256,
                            "metadata_path": str(cache_source.metadata_path),
                            "metadata_sha256": cache_source.metadata_sha256,
                            "embedding_source": "encoder",
                            "profile": profile_payload,
                            "split_dir": str(Path(dm.split_dir).resolve()),
                            **_split_checkpoint_provenance(dm, data_cfg),
                        }
                        if list_exclusion:
                            role_artifacts = {}
                            for role in ("train", "test"):
                                attestation = _role_artifact_attestation(
                                    embeddings_dir / f"{role}_embeddings.parquet", role, id_column="spectrum_id"
                                )
                                population_record = _role_population(dm, role)
                                population = (
                                    population_record.as_dict() if hasattr(population_record, "as_dict")
                                    else dict(population_record)
                                )
                                if (
                                    population.get("survivor_count") != attestation["row_count"]
                                    or population.get("survivor_ordered_id_digest") != attestation["ordered_id_digest"]
                                ):
                                    raise ValueError(
                                        f"Encoder cache role population mismatch: role={role!r}, "
                                        f"artifact={attestation!r}, prepared_population={population!r}."
                                    )
                                attestation["population"] = population
                                role_artifacts[role] = attestation
                            cache_manifest["role_artifacts"] = role_artifacts
                        if _cv_heldout_fold is not None:
                            manifest_path = publish_cv_embedding_cache(
                                embeddings_dir,
                                final_embeddings_dir,
                                checkpoint_sha256=cache_source.checkpoint_sha256,
                                metadata_sha256=cache_source.metadata_sha256,
                                checkpoint_path=cache_source.checkpoint_path,
                                metadata_path=cache_source.metadata_path,
                                profile=profile_payload,
                                native_identity={**_split_checkpoint_provenance(dm, data_cfg), "native_schema": "cv-native-v2"},
                                role_populations={
                                    role: record.as_dict() if hasattr(record, "as_dict") else dict(record)
                                    for role, record in getattr(dm.engine, "prepared_role_populations", {}).items()
                                },
                            )
                            cache_stage.release_after_transfer()
                            embeddings_dir = final_embeddings_dir
                        else:
                            manifest_path = embeddings_dir / "manifest.json"
                            manifest_path.write_text(json.dumps(cache_manifest, indent=2) + "\n")
                            if list_exclusion:
                                backup_dir = final_embeddings_dir.with_name(final_embeddings_dir.name + ".old")
                                if backup_dir.exists():
                                    shutil.rmtree(backup_dir)
                                if final_embeddings_dir.exists():
                                    os.replace(final_embeddings_dir, backup_dir)
                                os.replace(embeddings_dir, final_embeddings_dir)
                                if backup_dir.exists():
                                    shutil.rmtree(backup_dir)
                            else:
                                final_embeddings_dir.mkdir(parents=True, exist_ok=True)
                                for path in embeddings_dir.iterdir():
                                    os.replace(path, final_embeddings_dir / path.name)
                            cache_stage.release_after_transfer()
                        print(f"[train_from_configs] Saved precomputed embeddings and manifest to {embeddings_dir}")
                    except BaseException as exc:
                        if not list_exclusion:
                            raise
                        failures = [f"{type(exc).__name__}: {exc}"]
                        if cache_stage is not None and cache_stage._entered:
                            try:
                                cache_stage.__exit__(type(exc), exc, exc.__traceback__)
                            except BaseException as cleanup_error:
                                failures.append(f"cleanup {type(cleanup_error).__name__}: {cleanup_error}")
                        export_error = "; ".join(failures)
                if list_exclusion:
                    export_error = _distributed_error(trainer, export_error)
                    if export_error is not None:
                        raise RuntimeError(f"Encoder cache publication failed: {export_error}")
            else:
                finetune_lit = cast(GNNLitModule, lit)
                print(
                    f"[train_from_configs] Saving train predictions with best model at {best_path}"
                )
                finetune_lit.prediction_prefix = "train"
                finetune_lit._skip_prediction_metrics = True
                trainer.test(finetune_lit, dataloaders=dm.train_dataloader(), ckpt_path=best_path, weights_only=False)

                if not list_exclusion:
                    print(f"[train_from_configs] Saving val predictions with best model at {best_path}")
                    finetune_lit.prediction_prefix = "val"
                    finetune_lit._skip_prediction_metrics = True
                    trainer.test(finetune_lit, dataloaders=dm.val_dataloader(), ckpt_path=best_path, weights_only=False)
                finetune_lit.prediction_prefix = "test"
                finetune_lit._skip_prediction_metrics = False

                print(
                    f"[train_from_configs] Testing with best model at {best_path}"
                )
                # All ranks have completed the requested role calls; only global zero owns publication.
                test_population = _role_population(dm, "test") if list_exclusion else None
                if list_exclusion and test_population is not None and int(test_population["survivor_count"]) == 0:
                    if trainer.strategy.is_global_zero:
                        _write_attested_empty_prediction(ckpt_dir, "test")
                    trainer.strategy.barrier("list_exclusion_empty_test_artifact")
                else:
                    trainer.test(lit, datamodule=dm, ckpt_path=best_path, weights_only=False)
                if list_exclusion:
                    _publish_fixed_mlp_artifacts(
                        trainer, ckpt_dir, annotation_dir=dm.lmdb_dir,
                        outputs_are_spectrum_level=(finetune_lit.model.config.classifier.pooling_strategy is None),
                        prediction_threshold=float(finetune_lit.training_config.positive_threshold),
                    )
                else:
                    _publish_calibrated_mlp_artifacts(
                        trainer, ckpt_dir, float(finetune_lit.training_config.fbeta_beta),
                        annotation_dir=dm.lmdb_dir,
                        outputs_are_spectrum_level=(finetune_lit.model.config.classifier.pooling_strategy is None),
                        prediction_threshold=float(finetune_lit.training_config.positive_threshold),
                    )
        else:
            print(
                "[train_from_configs] No best checkpoint recorded; testing with current weights."
            )
            if stage == "finetune":
                finetune_lit = cast(GNNLitModule, lit)
                for prefix, dataloader in (
                    ("train", dm.train_dataloader()),
                    ("val", dm.val_dataloader()),
                ):
                    finetune_lit.prediction_prefix = prefix
                    finetune_lit._skip_prediction_metrics = True
                    trainer.test(finetune_lit, dataloaders=dataloader, weights_only=False)
                finetune_lit.prediction_prefix = "test"
                finetune_lit._skip_prediction_metrics = False
                # All ranks have completed the three test calls above; only
                # global zero owns the canonical filesystem publication.
                trainer.test(finetune_lit, datamodule=dm, weights_only=False)
                if list_exclusion:
                    _publish_fixed_mlp_artifacts(
                        trainer, ckpt_dir, annotation_dir=dm.lmdb_dir,
                        outputs_are_spectrum_level=(finetune_lit.model.config.classifier.pooling_strategy is None),
                        prediction_threshold=float(finetune_lit.training_config.positive_threshold),
                    )
                else:
                    _publish_calibrated_mlp_artifacts(
                        trainer, ckpt_dir, float(finetune_lit.training_config.fbeta_beta),
                        annotation_dir=dm.lmdb_dir,
                        outputs_are_spectrum_level=(finetune_lit.model.config.classifier.pooling_strategy is None),
                        prediction_threshold=float(finetune_lit.training_config.positive_threshold),
                    )
            else:
                trainer.test(lit, datamodule=dm)

    except BaseException as original:
        cache_stage = locals().get("cache_stage")
        if cache_stage is not None and not cache_stage._transferred:
            import sys
            try:
                cache_stage.__exit__(*sys.exc_info())
            except BaseException as cleanup_error:
                original.add_note(
                    "Embedding-cache staging cleanup also failed: "
                    f"type={type(cleanup_error).__name__}, error={cleanup_error}"
                )
        raise

    return trainer, lit, dm


def train_from_configs(*args: Any, **kwargs: Any) -> Tuple[
    Optional[ptl.Trainer],
    Optional[ptl.LightningModule],
    Optional[SpectralLightningDataModule],
]:
    """Run one training lifecycle with dataset cleanup on every failed attempt."""
    # The concrete CV coordinator passes this private control argument by
    # keyword, but retain the positional index for older programmatic callers
    # that used the original public signature.
    fold = kwargs.get("_cv_heldout_fold")
    if fold is None and len(args) > 9:
        fold = args[9]
    lifecycle = _CVFoldLifecycle(enabled=fold is not None)
    kwargs["_cv_cleanup"] = lifecycle
    try:
        result = _train_from_configs_impl(*args, **kwargs)
    except BaseException as original:
        lifecycle.cleanup_after_failure(original)
        raise
    lifecycle.transfer()
    return result
