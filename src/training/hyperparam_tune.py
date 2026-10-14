import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Literal, Union, cast

logger = logging.getLogger(__name__)

import lightning as pl
import optuna
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from ..configs import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    EncoderArchitectureConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    TuningConfig,
    load_yaml_to_dataclass,
)
from ..configs.validation import (
    FINETUNE_ENCODER_LOADING_MODES,
    validate_config_compatibility,
    validate_finetune_data_config_against_checkpoint,
)
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..data.run_dir_manager import resolve_requested_split_dir
from ..data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES
from ..model.simple_token_classifier import SimpleTokenClassifier
from ..model.stage1_model import SpectralTokenRegressor
from .stage1_module import Stage1LitModule
from .trainer import (
    GNNLitModule,
    compute_class_weight_from_meta,
    load_weights,
)
from ..model.checkpoint_metadata import (
    CheckpointSource,
    materialize_checkpoint,
    resolve_checkpoint_source,
)
from ..model.representation_checkpoint import build_representation_head
from .tuning_logger import TuningStudyLogger

# Union type for configs that may be either pretrain or finetune variants
DataConfigT = Union[EncoderPretrainDataConfig, FinetuneDataConfig]
ModelConfigT = Union[FinetuneModelConfig, PretrainEncoderConfig]
TrainingConfigT = Union[FinetuneTrainingConfig, PretrainEncoderTrainingConfig]

# Literal type for valid load_mode values in FinetuneTrainingConfig.
# The runtime validator in build_objective checks against this same set.
FinetuneLoadMode = Literal[
    "from_scratch",
    "resume",
    "encoder_only",
    "strict",
    "finetuned_encoder",
    "finetuned_full",
    "encoder_and_representation_head",
]


def _copy_tuned_model_config(
    base_model_cfg: FinetuneModelConfig,
    encoder_architecture: EncoderArchitectureConfig,
) -> FinetuneModelConfig:
    """Copy the configured model and replace only the tuned architecture."""
    from copy import deepcopy

    model_cfg = deepcopy(base_model_cfg)
    # Checkpoint-backed encoder ownership is resolved by train_from_configs;
    # do not reintroduce a duplicated architecture into generated configs.
    if base_model_cfg.encoder_architecture is not None:
        model_cfg.encoder_architecture = encoder_architecture
    return model_cfg


def _validate_checkpoint_source_stage_for_tuning(
    source: CheckpointSource,
    load_mode: str | None,
) -> None:
    """Reject incompatible checkpoint stages before loading checkpoint tensors."""
    if load_mode == "encoder_and_representation_head" and source.stage != "pretrain":
        raise ValueError(
            "Fresh coupled tuning requires a Stage-1 source; "
            f"checkpoint={source.checkpoint_path!r}, source_stage={source.stage!r}."
        )
    if load_mode in {"strict", "finetuned_full", "resume"} and source.stage != "finetune":
        raise ValueError(
            "Self-contained Stage-3 tuning restore requires a finetune artifact source; "
            f"checkpoint={source.checkpoint_path!r}, source_stage={source.stage!r}."
        )


def _validate_checkpoint_source_model_config(
    source: CheckpointSource,
    model_cfg: FinetuneModelConfig,
) -> None:
    """Apply encoder-owned model checks without resolving the source again."""
    mismatches = []
    if (
        model_cfg.encoder_architecture is not None
        and model_cfg.encoder_architecture != source.architecture
    ):
        mismatches.append(
            "encoder_architecture: "
            f"config={model_cfg.encoder_architecture!r}, checkpoint={source.architecture!r}"
        )
    if model_cfg.mask_logic is not None and model_cfg.mask_logic != source.mask_logic:
        mismatches.append(
            f"mask_logic: config={model_cfg.mask_logic!r}, checkpoint={source.mask_logic!r}"
        )
    if (
        model_cfg.use_collision_energy is not None
        and model_cfg.use_collision_energy != source.use_collision_energy
    ):
        mismatches.append(
            "use_collision_energy: "
            f"config={model_cfg.use_collision_energy!r}, checkpoint={source.use_collision_energy!r}"
        )
    if mismatches:
        raise ValueError(
            "Finetune encoder-owned fields do not match the canonical checkpoint source; "
            f"checkpoint_path={source.checkpoint_path!r};\n"
            + "\n".join(f"  - {item}" for item in mismatches)
        )


def _validate_finetune_checkpoint_before_tuning(
    data_cfg: FinetuneDataConfig,
    checkpoint_path: Path | None,
    load_mode: str | None,
    model_cfg: FinetuneModelConfig | None = None,
    requested_split_dir: Path | str | None = None,
    expected_checkpoint_sha256: str | None = None,
) -> CheckpointSource | None:
    """Validate checkpoint provenance before tuning allocates any data objects.

    ``head`` and ``last_hidden_layer`` consume a pretrained Stage 1 head even
    when the encoder itself is configured ``from_scratch``.  They therefore
    require the same provenance validation as explicit encoder load modes.
    """
    embedding_source = (
        model_cfg.classifier.embedding_source if model_cfg is not None else "encoder"
    )
    uses_pretrained_head = embedding_source in ("head", "last_hidden_layer")
    if uses_pretrained_head and load_mode not in {"encoder_and_representation_head", "strict", "finetuned_full", "resume"}:
        raise ValueError(
            "Head-derived tuning requires coupled transfer or self-contained Stage-3 restore; "
            f"received load_mode={load_mode!r}, embedding_source={embedding_source!r}."
        )
    if embedding_source == "encoder" and load_mode == "encoder_and_representation_head":
        raise ValueError(
            "load_mode='encoder_and_representation_head' requires a head-derived embedding source; "
            f"received embedding_source={embedding_source!r}."
        )
    consumes_checkpoint = (
        load_mode in FINETUNE_ENCODER_LOADING_MODES or uses_pretrained_head
    )
    allowed_load_modes = FINETUNE_ENCODER_LOADING_MODES | {"from_scratch"}
    if load_mode is not None and load_mode not in allowed_load_modes:
        raise ValueError(
            f"Invalid load_mode for finetune tuning: {load_mode!r}. "
            f"Supported modes are {sorted(allowed_load_modes)!r}."
        )

    if checkpoint_path is not None and load_mode is None:
        raise ValueError(
            f"checkpoint_path was provided ({checkpoint_path}) but load_mode is None. "
            "Please specify a load_mode (e.g., 'encoder_only', 'strict', 'resume')."
        )

    if consumes_checkpoint and checkpoint_path is None:
        reason = (
            f"embedding_source='{embedding_source}' requires a checkpoint"
            if uses_pretrained_head
            else f"load_mode='{load_mode}' requires a checkpoint"
        )
        raise ValueError(
            f"Finetune tuning configuration cannot start: {reason}; "
            f"requires checkpoint_path, but checkpoint_path={checkpoint_path!r}. "
            "A pretrained path cannot be used without a checkpoint whose data "
            "provenance can be verified."
        )

    if consumes_checkpoint:
        if checkpoint_path is None:
            raise ValueError(
                "Checkpoint-backed tuning reached provenance validation without a checkpoint; "
                f"load_mode={load_mode!r}, embedding_source={embedding_source!r}."
            )
        # This runs before logger creation, datamodule construction, and Optuna
        # study creation so no trial can use unverified pretrained weights.
        bound_path = os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT")
        bound_sha = os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256")
        if (bound_path is None) != (bound_sha is None):
            raise ValueError(
                "Tuning upstream binding requires both checkpoint path and SHA-256 environment values; "
                f"path={bound_path!r}, sha256={bound_sha!r}."
            )
        if bound_path is not None and Path(bound_path).expanduser().resolve() != Path(checkpoint_path).expanduser().resolve():
            raise ValueError(
                "Tuning checkpoint_path does not match EXPERIMENT_UPSTREAM_CHECKPOINT: "
                f"configured={Path(checkpoint_path).expanduser().resolve()!r}, bound={Path(bound_path).expanduser().resolve()!r}."
            )
        if expected_checkpoint_sha256 is not None and bound_sha is not None and expected_checkpoint_sha256 != bound_sha:
            raise ValueError(
                "Tuning checkpoint SHA-256 does not match its environment binding: "
                f"configured={expected_checkpoint_sha256!r}, bound={bound_sha!r}."
            )
        source = resolve_checkpoint_source(
            str(checkpoint_path),
            requested_model_config=model_cfg,
            expected_checkpoint_sha256=expected_checkpoint_sha256 or bound_sha,
        )
        _validate_checkpoint_source_stage_for_tuning(source, load_mode)
        # The checkpoint owns mask_logic; source resolution already rejected explicit conflicts.
        validate_finetune_data_config_against_checkpoint(
            data_config=data_cfg,
            checkpoint_path=source,
            requested_split_dir=requested_split_dir,
            mask_logic=source.mask_logic,
        )
        return source

    return None


def parse_args():
    p = argparse.ArgumentParser(
        description="Hyperparameter tuning (maximize val fbeta or val cosine_sim)"
    )
    p.add_argument(
        "--stage",
        type=str,
        default="finetune",
        choices=["pretrain", "finetune"],
        help="Training stage to tune: pretrain (encoder) or finetune (classifier)",
    )
    p.add_argument(
        "--spectral-library", dest="spectral_library", type=Path, default=None
    )
    p.add_argument("--pubchem", dest="pubchem", type=Path, default=None)
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, default=None)
    p.add_argument("--data-config", type=Path, default=None)
    p.add_argument("--model-config", type=Path, default=None)
    p.add_argument("--training-config", type=Path, default=None)
    p.add_argument("--tuning-config", type=Path, default=None)
    # Checkpoint loading for tuning from pre-trained encoder
    p.add_argument("--checkpoint-path", dest="checkpoint_path", type=Path, default=None)
    p.add_argument("--load-mode", dest="load_mode", type=str, default=None)
    return p.parse_args()


def build_objective(
    dm: SpectralLightningDataModule,
    base_data_cfg: FinetuneDataConfig,
    base_model_cfg: FinetuneModelConfig,
    base_training_cfg: FinetuneTrainingConfig,
    tuning_cfg: TuningConfig,
    study_logger: TuningStudyLogger,
    checkpoint_path: Path | None = None,
    load_mode: str | None = None,
    canonical_checkpoint_source: CheckpointSource | None = None,
):

    embedding_source = base_model_cfg.classifier.embedding_source
    uses_pretrained_head = embedding_source in ("head", "last_hidden_layer")

    def objective(trial: optuna.Trial):
        # Checkpoint provenance is validated once in main before study creation.
        # A pretraining-head embedding source consumes checkpoint weights even
        # when the encoder load mode is explicitly ``from_scratch``.
        loading_from_checkpoint = (
            checkpoint_path is not None
            and (load_mode != "from_scratch" or uses_pretrained_head)
        )

        # Sample hyperparameters
        lr = trial.suggest_float("lr", tuning_cfg.lr_min, tuning_cfg.lr_max, log=True)
        dropout = trial.suggest_float(
            "dropout", tuning_cfg.dropout_min, tuning_cfg.dropout_max
        )
        optimizer = trial.suggest_categorical(
            "optimizer", list(tuning_cfg.optimizer_choices)
        )
        momentum = trial.suggest_float(
            "momentum", tuning_cfg.momentum_min, tuning_cfg.momentum_max
        )
        weight_decay = trial.suggest_float(
            "weight_decay", tuning_cfg.weight_decay_min, tuning_cfg.weight_decay_max
        )
        batch_size = trial.suggest_categorical(
            "batch_size", list(tuning_cfg.batch_size_choices)
        )
        false_neg_penalty = trial.suggest_float(
            "false_negative_penalty_factor",
            tuning_cfg.false_neg_penalty_min,
            tuning_cfg.false_neg_penalty_max,
            log=True,
        )

        positive_threshold = base_training_cfg.positive_threshold
        fbeta_beta = base_training_cfg.fbeta_beta
        freeze_encoder = base_training_cfg.freeze_encoder

        # Scratch tuning samples an explicit architecture. Checkpoint-backed
        # tuning uses a temporary resolved snapshot only for validation; the
        # generated model config remains architecture-free.
        encoder_arch = base_model_cfg.encoder_architecture
        resolved_source = canonical_checkpoint_source
        if encoder_arch is None:
            if checkpoint_path is None:
                raise ValueError("Checkpoint-backed tuning requires checkpoint_path.")
            # Resolve metadata once and retain this SHA-bound source through model
            # construction. Tensor materialization happens only after all checks.
            if resolved_source is None:
                resolved_source = resolve_checkpoint_source(
                    checkpoint_path,
                    expected_checkpoint_sha256=(
                        base_training_cfg.checkpoint_sha256
                        or os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256")
                    ),
                )
                _validate_checkpoint_source_stage_for_tuning(
                    resolved_source, load_mode
                )
            encoder_arch = resolved_source.architecture

        # Helper: only sample categorical if explicit choices are provided
        def _tune_cat(trial, name, choices, base_value):
            if choices:
                return trial.suggest_categorical(name, list(choices))
            return base_value

        if loading_from_checkpoint:
            # When loading from checkpoint, encoder architecture is FIXED
            # Use base model config values - do not tune these
            print(
                f"[Trial {trial.number}] Loading from checkpoint: using fixed encoder architecture from checkpoint"
            )
            formula_featurizer_type = encoder_arch.formula_featurizer_type
            hidden_dim = encoder_arch.hidden_dim
            depth = encoder_arch.depth
            pooling = encoder_arch.pooling
            heads = encoder_arch.heads
        else:
            # When training from scratch, encoder architecture IS tunable,
            # but ONLY for parameters that have explicit choices in tuning_cfg.
            formula_featurizer_type = _tune_cat(
                trial,
                "formula_featurizer_type",
                tuning_cfg.formula_featurizer_type_choices,
                encoder_arch.formula_featurizer_type,
            )
            hidden_dim = _tune_cat(
                trial, "hidden_dim", tuning_cfg.hidden_dim_choices, encoder_arch.hidden_dim
            )
            depth = trial.suggest_int(
                "depth", tuning_cfg.depth_min, tuning_cfg.depth_max
            )
            pooling = _tune_cat(
                trial, "pooling", tuning_cfg.pooling_choices, encoder_arch.pooling
            )
            heads = _tune_cat(
                trial, "heads", tuning_cfg.heads_choices, encoder_arch.heads
            )

        # Clone configs
        from copy import deepcopy

        data_cfg = deepcopy(base_data_cfg)

        # Create encoder architecture config with tuned parameters.
        # Token-only fields: nn.TransformerEncoder requires hidden_dim % heads == 0.
        encoder_arch_cfg = EncoderArchitectureConfig(
            formula_featurizer_type=formula_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            dropout=dropout,
            heads=heads,
            formula_length=data_cfg.formula_length,
        )


        # Validate architecture compatibility before model construction
        if encoder_arch_cfg.hidden_dim % encoder_arch_cfg.heads != 0:
            raise ValueError(
                f"Architecture validation failed: hidden_dim "
                f"({encoder_arch_cfg.hidden_dim}) must be divisible by "
                f"heads ({encoder_arch_cfg.heads}) because nn.TransformerEncoder "
                f"requires d_model % nhead == 0. Adjust hidden_dim_choices or "
                f"heads_choices in the tuning config."
            )

        # Preserve the complete configured model (classifier embedding source,
        # legacy head, mask logic, and any auxiliary head) while replacing only
        # the architecture fields sampled for this trial. Dropping these fields
        # would silently turn a head/last_hidden_layer trial into encoder mode.
        model_cfg = _copy_tuned_model_config(base_model_cfg, encoder_arch_cfg)

        # Validate load_mode is one of the allowed values
        allowed_load_modes = (
            "from_scratch",
            "resume",
            "encoder_only",
            "strict",
            "finetuned_encoder",
            "finetuned_full",
            "encoder_and_representation_head",
        )
        if load_mode is not None and load_mode not in allowed_load_modes:
            raise ValueError(
                f"Invalid load_mode: {load_mode}. Must be one of: {allowed_load_modes}"
            )
        # `load_mode` is typed as plain `str` on build_objective, but the membership
        # check above and the FinetuneTrainingConfig constructor both expect the
        # Literal union. Cast here so the type matches without changing behaviour.
        validated_load_mode: FinetuneLoadMode = cast(
            FinetuneLoadMode, load_mode if load_mode else "from_scratch"
        )

        training_cfg = FinetuneTrainingConfig(
            epochs=tuning_cfg.epochs_per_trial,
            lr=lr,
            optimizer=optimizer,
            momentum=momentum,
            weight_decay=weight_decay,
            scheduler=None,
            false_negative_penalty_factor=false_neg_penalty,
            positive_threshold=positive_threshold,
            early_stop_patience=base_training_cfg.early_stop_patience,
            batch_size=batch_size,
            fbeta_beta=fbeta_beta,
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
            checkpoint_sha256=base_training_cfg.checkpoint_sha256,
            load_mode=validated_load_mode,
            target_classes=base_training_cfg.target_classes,
            freeze_encoder=freeze_encoder,
        )

        # Ensure reproducibility per trial
        if tuning_cfg.seed is not None:
            pl.seed_everything(tuning_cfg.seed + trial.number, workers=True)

        # Update datamodule batch size (reusing same underlying data)
        dm.batch_size = training_cfg.batch_size
        # If datamodule caches loaders, re-run setup
        dm.setup()

        # Build model + class weights. Checkpoint-backed architecture is
        # resolved from the source metadata; scratch architecture is explicit.
        materialized_checkpoint = None
        resolved = None
        if loading_from_checkpoint:
            from ..model.checkpoint_metadata import build_effective_finetune_model_config
            if resolved_source is None:
                if checkpoint_path is None:
                    raise ValueError(
                        "Checkpoint-backed tuning requires checkpoint_path."
                    )
                resolved_source = resolve_checkpoint_source(
                    checkpoint_path,
                    model_cfg,
                    expected_checkpoint_sha256=(
                        training_cfg.checkpoint_sha256
                        or os.environ.get("EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256")
                    ),
                )
            # All stage/mode and encoder-owned model checks must be decided
            # against the same canonical source before its tensors are loaded.
            _validate_checkpoint_source_stage_for_tuning(
                resolved_source, load_mode
            )
            _validate_checkpoint_source_model_config(resolved_source, model_cfg)
            resolved = resolved_source
            model_cfg = build_effective_finetune_model_config(model_cfg, resolved)
            materialized_checkpoint = materialize_checkpoint(resolved)
        if model_cfg.encoder_architecture.formula_length != data_cfg.formula_length:
            raise ValueError(
                "Formula length mismatch in tuning: "
                f"model={model_cfg.encoder_architecture.formula_length!r}, "
                f"data={data_cfg.formula_length!r}."
            )

        target_indices = None
        num_classes = 2  # Default
        if training_cfg.target_classes is not None:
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
        if target_indices is not None and train_meta["is_multilabel"]:
            full_weights = compute_class_weight_from_meta(
                train_meta,
                false_negative_penalty=false_neg_penalty,
                class_names=FLAT_CLASSES,
            )
            class_weight = full_weights[target_indices]
        else:
            class_weight = compute_class_weight_from_meta(
                train_meta,
                false_negative_penalty=false_neg_penalty,
                class_names=class_names,
            )

        norm_vec = dm.featurizer_meta["norm_vec_formula_elements"]
        max_dbe = dm.featurizer_meta["max_dbe_val"]
        pretraining_head = None
        if uses_pretrained_head:
            if checkpoint_path is None:
                raise ValueError(
                    f"classifier.embedding_source='{embedding_source}' requires "
                    "checkpoint_path during tuning, but checkpoint_path=None."
                )
            if materialized_checkpoint is None:
                raise ValueError("Tuning head transfer requires one materialized checkpoint source.")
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
        )

        # Load weights from checkpoint if specified
        if (
            checkpoint_path is not None
            and load_mode is not None
            and load_mode != "from_scratch"
        ):
            if materialized_checkpoint is None:
                raise ValueError("Tuning checkpoint transfer requires one materialized checkpoint source.")
            effective_mode = "finetuned_full" if load_mode == "resume" else load_mode
            load_weights(model, materialized_checkpoint, effective_mode)

        # Freeze encoder if requested
        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False

        lit = GNNLitModule(
            model,
            training_cfg,
            class_weight=class_weight,
            batch_size=training_cfg.batch_size,
            target_indices=target_indices,
            flat_classes=FLAT_CLASSES
            if "all_classes" in data_cfg.annotations_to_generate
            else None,
        )

        # Create checkpoint callback for this trial
        trial_ckpt_dir = study_logger.get_log_dir() / f"trial_{trial.number}"
        trial_ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Persist provenance before training can emit a checkpoint, matching
        # direct training's configs_used.json contract.
        resolved_split_dir = Path(dm.split_dir).expanduser().resolve()
        print(
            f"[Tuning] Trial {trial.number} resolved split directory: "
            f"{resolved_split_dir}"
        )
        study_logger.save_trial_config(
            trial_number=trial.number,
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            resolved_split_dir=resolved_split_dir,
        )
        fbeta_metric_name = f"fbeta_{fbeta_beta:.1f}"
        val_fbeta_key = f"val/{fbeta_metric_name}"

        trial_ckpt_cb = ModelCheckpoint(
            dirpath=str(trial_ckpt_dir),
            monitor=val_fbeta_key,
            mode="max",
            save_top_k=1,
            filename="best_model",
        )

        # Trainer with checkpoint callback (but no logger to keep it fast)
        trainer = pl.Trainer(
            max_epochs=training_cfg.epochs,
            accelerator="auto",
            devices="auto",
            precision=training_cfg.precision,
            enable_progress_bar=False,
            logger=False,
            callbacks=[trial_ckpt_cb],
        )
        trainer.fit(lit, datamodule=dm)
        if resolved is not None:
            study_logger.save_trial_artifact_metadata(
                trial_number=trial.number,
                model_cfg=model_cfg,
                training_cfg=training_cfg,
                source=resolved,
            )
        # Ensure validation was run and get ALL validation metrics
        val_results = trainer.validate(lit, datamodule=dm, verbose=False)
        val_metrics_raw = (
            val_results[0]
            if isinstance(val_results, (list, tuple)) and len(val_results) > 0
            else {}
        )

        # Extract all validation metrics from both val_results and callback_metrics
        val_metrics: Dict[str, float] = {}

        # Combine both sources
        combined_sources = {}
        combined_sources.update(trainer.callback_metrics)
        combined_sources.update(val_metrics_raw)

        for key, value in combined_sources.items():
            if key.startswith("val/") or key.startswith("test/"):
                val_metrics[key] = (
                    float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                )

        # Get the objective value (fbeta) for optuna
        if val_fbeta_key not in val_metrics:
            raise RuntimeError(
                f"Objective metric '{val_fbeta_key}' not found in validation metrics. "
                f"Available metrics: {sorted(val_metrics.keys())}"
            )
        fbeta_value = val_metrics[val_fbeta_key]

        # Save trial config and results thread-safely.
        # Values are scalars (int/float/str) for the token-based search space.
        trial_params: Dict[str, Any] = {
            "lr": lr,
            "dropout": dropout,
            "optimizer": optimizer,
            "batch_size": batch_size,
            "false_negative_penalty_factor": false_neg_penalty,
        }

        # Add token-architecture params if tuned
        if not loading_from_checkpoint:
            trial_params.update(
                {
                    "hidden_dim": hidden_dim,
                    "depth": depth,
                    "pooling": pooling,
                    "formula_featurizer_type": formula_featurizer_type,
                    "heads": heads,
                }
            )

        checkpoint_path_str = (
            str(trial_ckpt_cb.best_model_path)
            if trial_ckpt_cb.best_model_path
            else None
        )

        study_logger.append_trial_result(
            trial_number=trial.number,
            params=trial_params,
            val_metrics=val_metrics,
            checkpoint_path=checkpoint_path_str,
        )

        return fbeta_value

    return objective


def build_pretrain_objective(
    dm: SpectralLightningDataModule,
    base_data_cfg: EncoderPretrainDataConfig,
    base_model_cfg: PretrainEncoderConfig,
    base_training_cfg: PretrainEncoderTrainingConfig,
    tuning_cfg: TuningConfig,
    study_logger: TuningStudyLogger,
):
    """Build Optuna objective for Stage 1 (encoder pretraining)."""

    def _tune_cat(trial, name, choices, base_value):
        if choices:
            return trial.suggest_categorical(name, list(choices))
        return base_value

    def objective(trial: optuna.Trial):
        # Sample hyperparameters
        lr = trial.suggest_float("lr", tuning_cfg.lr_min, tuning_cfg.lr_max, log=True)
        dropout = trial.suggest_float(
            "dropout", tuning_cfg.dropout_min, tuning_cfg.dropout_max
        )
        optimizer = trial.suggest_categorical(
            "optimizer", list(tuning_cfg.optimizer_choices)
        )
        momentum = trial.suggest_float(
            "momentum", tuning_cfg.momentum_min, tuning_cfg.momentum_max
        )
        weight_decay = trial.suggest_float(
            "weight_decay", tuning_cfg.weight_decay_min, tuning_cfg.weight_decay_max
        )
        batch_size = trial.suggest_categorical(
            "batch_size", list(tuning_cfg.batch_size_choices)
        )

        # Architecture params
        encoder_arch = base_model_cfg.architecture
        # Token encoder architecture (sample only what has explicit choices)
        formula_featurizer_type = _tune_cat(
            trial,
            "formula_featurizer_type",
            tuning_cfg.formula_featurizer_type_choices,
            encoder_arch.formula_featurizer_type,
        )
        hidden_dim = _tune_cat(
            trial, "hidden_dim", tuning_cfg.hidden_dim_choices, encoder_arch.hidden_dim
        )
        depth = trial.suggest_int("depth", tuning_cfg.depth_min, tuning_cfg.depth_max)
        pooling = _tune_cat(
            trial, "pooling", tuning_cfg.pooling_choices, encoder_arch.pooling
        )
        heads = _tune_cat(
            trial, "heads", tuning_cfg.heads_choices, encoder_arch.heads
        )

        # Embedding loss type (Stage 1 only)
        embedding_loss_type = _tune_cat(
            trial,
            "embedding_loss_type",
            tuning_cfg.embedding_loss_type_choices,
            base_training_cfg.embedding_loss_type,
        )

        # Clone configs
        from copy import deepcopy

        data_cfg = deepcopy(base_data_cfg)

        # Create encoder architecture config with tuned parameters.
        # Token-only fields: nn.TransformerEncoder requires hidden_dim % heads == 0.
        encoder_arch_cfg = EncoderArchitectureConfig(
            formula_featurizer_type=formula_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            dropout=dropout,
            heads=heads,
            formula_length=data_cfg.formula_length,
        )


        # Validate architecture compatibility before model construction
        if encoder_arch_cfg.hidden_dim % encoder_arch_cfg.heads != 0:
            raise ValueError(
                f"Architecture validation failed: hidden_dim "
                f"({encoder_arch_cfg.hidden_dim}) must be divisible by "
                f"heads ({encoder_arch_cfg.heads}) because nn.TransformerEncoder "
                f"requires d_model % nhead == 0. Adjust hidden_dim_choices or "
                f"heads_choices in the tuning config."
            )

        model_cfg = PretrainEncoderConfig(
            architecture=encoder_arch_cfg,
            projection_dim=base_model_cfg.projection_dim,
            projection_head=base_model_cfg.projection_head,
            fingerprint_dim=base_model_cfg.fingerprint_dim,
            fingerprint_head=base_model_cfg.fingerprint_head,
        )

        training_cfg = PretrainEncoderTrainingConfig(
            epochs=tuning_cfg.epochs_per_trial,
            lr=lr,
            optimizer=optimizer,
            momentum=momentum,
            weight_decay=weight_decay,
            scheduler=None,
            batch_size=batch_size,
            early_stop_patience=base_training_cfg.early_stop_patience,
            min_delta=base_training_cfg.min_delta,
            train_annotation=base_training_cfg.train_annotation,
            embedding_loss_type=embedding_loss_type,
            fingerprint_loss_type=base_training_cfg.fingerprint_loss_type,
            asl_gamma_neg=base_training_cfg.asl_gamma_neg,
            asl_gamma_pos=base_training_cfg.asl_gamma_pos,
            asl_clip=base_training_cfg.asl_clip,
            asl_pos_penalty=base_training_cfg.asl_pos_penalty,
            prediction_clip=base_training_cfg.prediction_clip,
            tanimoto_threshold=base_training_cfg.tanimoto_threshold,
            use_ssl=base_training_cfg.use_ssl,
            ssl_method=base_training_cfg.ssl_method,
            ssl_weight=base_training_cfg.ssl_weight,
            ssl_start_epoch=base_training_cfg.ssl_start_epoch,
            temperature=base_training_cfg.temperature,
            positive_mode=base_training_cfg.positive_mode,
            aug_prob=base_training_cfg.aug_prob,
            aug_noise_std=base_training_cfg.aug_noise_std,
            checkpoint_dir=None,
            checkpoint_path=None,
            load_mode="from_scratch",
            multi_target=base_training_cfg.multi_target,
            multi_target_weights=base_training_cfg.multi_target_weights,
            normalize_losses=base_training_cfg.normalize_losses,
        )

        # Ensure reproducibility per trial
        if tuning_cfg.seed is not None:
            pl.seed_everything(tuning_cfg.seed + trial.number, workers=True)

        # Update datamodule batch size
        dm.batch_size = training_cfg.batch_size
        dm.setup()

        # Resolve target dimension
        train_annotation = training_cfg.train_annotation
        if training_cfg.multi_target:
            target_dims = {}
            for target in training_cfg.multi_target:
                if target in EMBEDDING_DIMS:
                    target_dims[target] = EMBEDDING_DIMS[target]
                elif target == "fingerprint":
                    if data_cfg.fingerprint_params is None:
                        raise ValueError(
                            "data_cfg.fingerprint_params is required for fingerprint pretraining tuning "
                            "when 'fingerprint' is in multi_target."
                        )
                    target_dims[target] = data_cfg.fingerprint_params.fpSize
                else:
                    raise ValueError(
                        f"Unsupported target '{target}' in multi_target for Stage 1 tuning. "
                        f"Only fingerprint and embedding targets are supported."
                    )
            target_dim = target_dims
            print(f"[Tuning] Multi-target: {target_dims}")
        elif train_annotation in EMBEDDING_DIMS:
            target_dim = EMBEDDING_DIMS[train_annotation]
        elif train_annotation == "fingerprint":
            if data_cfg.fingerprint_params is None:
                raise ValueError(
                    "fingerprint_params is required for fingerprint pretraining tuning"
                )
            target_dim = data_cfg.fingerprint_params.fpSize
        else:
            target_dim = 2

        meta = dm.featurizer_meta
        norm_vec = meta.get("norm_vec_formula_elements")
        max_dbe = meta.get("max_dbe_val")

        model = SpectralTokenRegressor(
            config=model_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            mask_logic=model_cfg.mask_logic,
            target_dim=target_dim,
            projection_dim=model_cfg.projection_dim,
        )

        lit = Stage1LitModule(
            model_config=model_cfg,
            training_config=training_cfg,
            data_config=data_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            target_dim=target_dim,
            model=model,
        )

        trial_ckpt_dir = study_logger.get_log_dir() / f"trial_{trial.number}"
        trial_ckpt_dir.mkdir(parents=True, exist_ok=True)
        # Persist provenance before training can emit a checkpoint, matching
        # direct training's configs_used.json contract.
        resolved_split_dir = Path(dm.split_dir).expanduser().resolve()
        print(
            f"[Tuning] Trial {trial.number} resolved split directory: "
            f"{resolved_split_dir}"
        )
        study_logger.save_trial_config(
            trial_number=trial.number,
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            resolved_split_dir=resolved_split_dir,
        )
        if training_cfg.multi_target:
            monitor_metric = "val/loss"
            monitor_mode = "min"
        else:
            monitor_metric = "val/cosine_sim"
            monitor_mode = "max"

        trial_ckpt_cb = ModelCheckpoint(
            dirpath=str(trial_ckpt_dir),
            monitor=monitor_metric,
            mode=monitor_mode,
            save_top_k=1,
            filename="best_model",
        )

        trainer = pl.Trainer(
            max_epochs=training_cfg.epochs,
            accelerator="auto",
            devices="auto",
            precision=training_cfg.precision,
            enable_progress_bar=False,
            logger=False,
            callbacks=[trial_ckpt_cb],
        )
        trainer.fit(lit, datamodule=dm)
        val_results = trainer.validate(lit, datamodule=dm, verbose=False)
        val_metrics_raw = (
            val_results[0]
            if isinstance(val_results, (list, tuple)) and len(val_results) > 0
            else {}
        )

        val_metrics: Dict[str, float] = {}
        combined_sources = {}
        combined_sources.update(trainer.callback_metrics)
        combined_sources.update(val_metrics_raw)

        for key, value in combined_sources.items():
            if key.startswith("val/") or key.startswith("test/"):
                val_metrics[key] = (
                    float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                )

        if monitor_metric not in val_metrics:
            raise RuntimeError(
                f"Objective metric '{monitor_metric}' not found in validation metrics. "
                f"Available metrics: {sorted(val_metrics.keys())}"
            )
        cosine_value = val_metrics[monitor_metric]

        trial_params = {
            "lr": lr,
            "dropout": dropout,
            "optimizer": optimizer,
            "batch_size": batch_size,
            "embedding_loss_type": embedding_loss_type,
            "hidden_dim": hidden_dim,
            "depth": depth,
            "pooling": pooling,
            "formula_featurizer_type": formula_featurizer_type,
            "heads": heads,
        }

        checkpoint_path_str = (
            str(trial_ckpt_cb.best_model_path)
            if trial_ckpt_cb.best_model_path
            else None
        )

        study_logger.append_trial_result(
            trial_number=trial.number,
            params=trial_params,
            val_metrics=val_metrics,
            checkpoint_path=checkpoint_path_str,
        )

        return cosine_value

    return objective


def validate_architecture_config(arch: EncoderArchitectureConfig) -> None:
    """Validate architecture hyperparameter compatibility before model construction.

    For the token-based encoder, ``nn.TransformerEncoder`` requires
    ``hidden_dim`` to be divisible by ``heads``. Raises ``ValueError`` with the
    actual values if not. In tuning mode, Optuna catches this and marks the
    trial as failed.
    """
    if arch.hidden_dim % arch.heads != 0:
        raise ValueError(
            f"Architecture validation failed: hidden_dim ({arch.hidden_dim}) "
            f"must be divisible by heads ({arch.heads}) because "
            f"nn.TransformerEncoder requires d_model % nhead == 0. "
            f"Please adjust hidden_dim_choices or heads_choices in the tuning config."
        )


def run_test_evaluation(
    study: optuna.Study,
    study_logger: TuningStudyLogger,
    dm: SpectralLightningDataModule,
    base_data_cfg: FinetuneDataConfig,
    base_model_cfg: FinetuneModelConfig,
    base_training_cfg: FinetuneTrainingConfig,
    tuning_cfg: TuningConfig,
    checkpoint_path: Path | None,
) -> None:
    """Evaluate best model on test set and save results.

    Reconstructs the best model configuration from the best trial and runs
    test evaluation using the saved checkpoint.
    """
    if checkpoint_path is None or not checkpoint_path.exists():
        print(f"[Tuning] Skipping test evaluation: no checkpoint available")
        return

    best_trial = study.best_trial
    best_params = best_trial.params

    # Reconstruct best configs
    data_cfg = FinetuneDataConfig(**base_data_cfg.__dict__)

    # Helper: use tuned value if present, otherwise fall back to base explicitly
    def _best_or_base(name, base_value):
        return best_params[name] if name in best_params else base_value

    # Resolve the effective checkpoint-owned model before reading the
    # architecture. Cleaned configs intentionally have no architecture triple.
    # Keep classifier and encoder-owned semantics from the resolved artifact;
    # only scratch runs may use tuned architecture values.
    from copy import deepcopy
    from ..model.checkpoint_metadata import (
        build_effective_finetune_model_config,
        resolve_checkpoint_source,
    )

    # The winning Stage-3 artifact is the sole runtime tensor and architecture
    # source. Any upstream checkpoint recorded in the base config is lineage.
    source_checkpoint = checkpoint_path
    checkpoint_backed = source_checkpoint is not None and (
        base_model_cfg.encoder_architecture is None
        or base_training_cfg.load_mode != "from_scratch"
        or base_model_cfg.classifier.embedding_source in ("head", "last_hidden_layer")
    )
    if checkpoint_backed:
        resolved_checkpoint = resolve_checkpoint_source(source_checkpoint)
        effective_base_model_cfg = build_effective_finetune_model_config(
            base_model_cfg, resolved_checkpoint
        )
    else:
        effective_base_model_cfg = deepcopy(base_model_cfg)

    base_arch = effective_base_model_cfg.encoder_architecture
    if base_arch is None:
        raise ValueError(
            "Test evaluation requires an effective encoder architecture, but both "
            f"base config and checkpoint are missing it; checkpoint={source_checkpoint!r}."
        )
    if checkpoint_backed:
        encoder_arch_cfg = deepcopy(base_arch)
    else:
        encoder_arch_cfg = EncoderArchitectureConfig(
            formula_featurizer_type=_best_or_base(
                "formula_featurizer_type", base_arch.formula_featurizer_type
            ),
            hidden_dim=_best_or_base("hidden_dim", base_arch.hidden_dim),
            depth=_best_or_base("depth", base_arch.depth),
            pooling=_best_or_base("pooling", base_arch.pooling),
            dropout=_best_or_base("dropout", base_arch.dropout),
            heads=_best_or_base("heads", base_arch.heads),
            formula_length=data_cfg.formula_length,
        )

    validate_architecture_config(encoder_arch_cfg)
    model_cfg = deepcopy(effective_base_model_cfg)
    model_cfg.encoder_architecture = encoder_arch_cfg

    training_cfg = FinetuneTrainingConfig(
        epochs=base_training_cfg.epochs,  # Use full epochs for test, not tuning epochs
        lr=_best_or_base("lr", base_training_cfg.lr),
        optimizer=_best_or_base("optimizer", base_training_cfg.optimizer),
        momentum=_best_or_base("momentum", base_training_cfg.momentum),
        weight_decay=_best_or_base("weight_decay", base_training_cfg.weight_decay),
        scheduler=None,
        false_negative_penalty_factor=_best_or_base(
            "false_negative_penalty_factor",
            base_training_cfg.false_negative_penalty_factor,
        ),
        positive_threshold=base_training_cfg.positive_threshold,
        early_stop_patience=base_training_cfg.early_stop_patience,
        batch_size=_best_or_base("batch_size", base_training_cfg.batch_size),
        fbeta_beta=base_training_cfg.fbeta_beta,
        freeze_encoder=False,  # Don't freeze for evaluation
        target_classes=base_training_cfg.target_classes,
    )

    # Ensure datamodule has correct batch size
    dm.batch_size = training_cfg.batch_size
    dm.setup()

    # Build model
    # These are already set in encoder_architecture during model_cfg construction above

    target_indices = None
    if training_cfg.target_classes is not None:
        target_indices = []
        for t in training_cfg.target_classes:
            if t in FLAT_CLASSES:
                target_indices.append(FLAT_CLASSES.index(t))
            else:
                raise ValueError(f"Target class '{t}' not found in FLAT_CLASSES")
        class_names = training_cfg.target_classes
        num_classes = len(target_indices)
    elif "all_classes" in data_cfg.annotations_to_generate:
        class_names = FLAT_CLASSES
        num_classes = len(FLAT_CLASSES)
    else:
        class_name = "amphetamine"
        class_names = [class_name, "negative"]
        num_classes = 2

    train_meta = dm.split_meta["train"]
    if target_indices is not None and train_meta["is_multilabel"]:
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

    norm_vec = dm.featurizer_meta["norm_vec_formula_elements"]
    max_dbe = dm.featurizer_meta["max_dbe_val"]
    evaluation_source = resolve_checkpoint_source(checkpoint_path, model_cfg)
    evaluation_materialized = materialize_checkpoint(evaluation_source)
    pretraining_head = None
    if model_cfg.classifier.embedding_source in ("head", "last_hidden_layer"):
        pretraining_head = build_representation_head(
            evaluation_materialized,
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
    )

    # Load checkpoint
    model.load_state_dict(evaluation_materialized.state_dict, strict=True)
    print(f"[Tuning] Loaded best model checkpoint from {checkpoint_path}")

    # Create lightning module
    lit = GNNLitModule(
        model,
        training_cfg,
        class_weight=class_weight,
        batch_size=training_cfg.batch_size,
        target_indices=target_indices,
        flat_classes=FLAT_CLASSES
        if "all_classes" in data_cfg.annotations_to_generate
        else None,
    )

    # Create trainer for testing
    test_trainer = pl.Trainer(
        accelerator="auto",
        devices="auto",
        precision=training_cfg.precision,
        enable_progress_bar=False,
        logger=False,
    )

    # Run test
    try:
        test_results = test_trainer.test(lit, datamodule=dm, verbose=False)
        test_metrics = (
            test_results[0]
            if isinstance(test_results, (list, tuple)) and len(test_results) > 0
            else {}
        )

        # Convert tensors to floats
        test_metrics_converted = {}
        for key, value in test_metrics.items():
            if value is not None:
                test_metrics_converted[key] = (
                    float(value.item())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )

        # Save test results
        study_logger.save_test_results(
            best_trial_number=best_trial.number,
            test_metrics=test_metrics_converted,
        )

        # Print summary
        print("\n[Tuning] Test Results:")
        print("-" * 40)
        for key, value in test_metrics_converted.items():
            print(f"  {key}: {value:.4f}")
        print("-" * 40)
        print(
            f"[Tuning] Test results saved to: {study_logger.get_log_dir() / 'test_results.json'}"
        )

    except Exception as e:
        print(f"[Tuning] Error during test evaluation: {e}")
        return


def main():
    args = parse_args()

    # Load configs from YAML files based on stage.
    # Use Union types so downstream code can see the per-stage attributes
    # (e.g. ssl_method on PretrainEncoderTrainingConfig) after isinstance narrowing.
    if args.stage == "pretrain":
        data_cfg: DataConfigT = load_yaml_to_dataclass(
            args.data_config, EncoderPretrainDataConfig
        )
        model_cfg: ModelConfigT = load_yaml_to_dataclass(
            args.model_config, PretrainEncoderConfig
        )
        training_cfg: TrainingConfigT = load_yaml_to_dataclass(
            args.training_config, PretrainEncoderTrainingConfig
        )
    else:
        data_cfg = load_yaml_to_dataclass(args.data_config, FinetuneDataConfig)
        model_cfg = load_yaml_to_dataclass(args.model_config, FinetuneModelConfig)
        training_cfg = load_yaml_to_dataclass(
            args.training_config, FinetuneTrainingConfig
        )

    # Explicit phase RNG must precede split/datamodule/model construction.
    phase_seed = training_cfg.random_seed
    if isinstance(phase_seed, bool) or not isinstance(phase_seed, int) or phase_seed < 0:
        raise ValueError(
            "training_config.random_seed must be a non-boolean integer >= 0; "
            f"received {phase_seed!r}."
        )
    pl.seed_everything(phase_seed, workers=True)

    # Cross-config validation for collision energy flags
    validate_config_compatibility(data_cfg, model_cfg)

    tuning_cfg = load_yaml_to_dataclass(args.tuning_config, TuningConfig)
    # Use the phase seed as the deterministic base for every tuning trial.
    tuning_cfg.seed = phase_seed

    # Stage 3 source paths are configuration-only. Keep the legacy CLI source
    # argument available for pretraining, but reject it before any setup.
    if args.stage == "finetune" and args.spectral_library is not None:
        raise ValueError(
            "Stage 3 finetuning does not accept --spectral-library. "
            "Set data_config.spectral_library_path in the FinetuneDataConfig."
        )
    if args.stage == "finetune" or args.spectral_library is None:
        if data_cfg.spectral_library_path:
            spectral_library = Path(data_cfg.spectral_library_path)
        else:
            raise ValueError(
                "FinetuneDataConfig.spectral_library_path is required for Stage 3 "
                "finetuning; no --spectral-library override is accepted."
                if args.stage == "finetune"
                else "spectral_library must be provided either via --spectral-library "
                f"or in data config (spectral_library_path), but got None. data_config={args.data_config}"
            )
    else:
        spectral_library = args.spectral_library

    # Resolve LMDB directory from CLI or data config
    lmdb_dir = args.lmdb_dir
    if lmdb_dir is None:
        if data_cfg.lmdb_dir:
            lmdb_dir = Path(data_cfg.lmdb_dir)
        else:
            lmdb_dir = Path("data/lmdb_splits")

    requested_split_dir = resolve_requested_split_dir(
        lmdb_dir, data_cfg, spectral_library
    )
    print(f"[Tuning] Resolved split directory: {requested_split_dir}")

    effective_checkpoint_path: Path | None = args.checkpoint_path
    effective_load_mode: str | None = args.load_mode
    canonical_checkpoint_source: CheckpointSource | None = None
    if args.stage == "finetune":
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        if effective_checkpoint_path is None and finetune_training_cfg.checkpoint_path:
            effective_checkpoint_path = Path(finetune_training_cfg.checkpoint_path)
        if effective_load_mode is None:
            effective_load_mode = finetune_training_cfg.load_mode
        # This must remain before study creation and datamodule preparation:
        # ValueError here must abort tuning, not become a failed Optuna trial.
        canonical_checkpoint_source = _validate_finetune_checkpoint_before_tuning(
            data_cfg=finetune_data_cfg,
            checkpoint_path=effective_checkpoint_path,
            load_mode=effective_load_mode,
            model_cfg=cast(FinetuneModelConfig, model_cfg),
            requested_split_dir=requested_split_dir,
            expected_checkpoint_sha256=finetune_training_cfg.checkpoint_sha256,
        )

    # Create study logger for versioning and structured output
    study_logger = TuningStudyLogger(study_name=tuning_cfg.study_name)
    print(f"[Tuning] Logging to: {study_logger.get_log_dir()}")

    # Save study metadata
    study_logger.save_study_metadata(
        tuning_cfg=tuning_cfg,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
    )

    # Build datamodule once
    if args.stage == "pretrain":
        # Narrow the Union types to the pretrain variants so we can access
        # pretrain-only attributes (ssl_method, use_ssl, ssl_weight, ...).
        pretrain_data_cfg = cast(EncoderPretrainDataConfig, data_cfg)
        pretrain_training_cfg = cast(
            PretrainEncoderTrainingConfig, training_cfg
        )
        # For pretrain, determine if Barlow Twins exclusive batches are needed
        use_exclusive_batches = (
            pretrain_training_cfg.ssl_method == "barlow_twins"
            and pretrain_training_cfg.use_ssl
            and pretrain_training_cfg.ssl_weight > 0
        )
        if use_exclusive_batches:
            print(
                "[Tuning] Using molecule-exclusive batches for Barlow Twins pretraining"
            )
        dm = SpectralLightningDataModule(
            spectral_library_path=spectral_library,
            pubchem_path=args.pubchem,
            data_config=pretrain_data_cfg,
            mask_logic=model_cfg.mask_logic,
            test_fraction=pretrain_data_cfg.test_fraction,
            val_fraction=pretrain_data_cfg.val_fraction,
            batch_size=pretrain_training_cfg.batch_size,
            lmdb_dir=str(lmdb_dir),
            barlow_exclusive_batches=use_exclusive_batches,
            train_annotation=pretrain_training_cfg.train_annotation,
            target_classes=pretrain_training_cfg.target_classes,
            multi_target=pretrain_training_cfg.multi_target,
        )
    else:
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        dm = SpectralLightningDataModule(
            spectral_library_path=spectral_library,
            pubchem_path=args.pubchem,
            data_config=finetune_data_cfg,
            mask_logic=model_cfg.mask_logic,
            test_fraction=finetune_data_cfg.test_fraction,
            val_fraction=finetune_data_cfg.val_fraction,
            batch_size=finetune_training_cfg.batch_size,
            lmdb_dir=str(lmdb_dir),
            train_annotation=finetune_training_cfg.train_annotation,
            target_classes=finetune_training_cfg.target_classes,
        )
    actual_split_dir = Path(dm.split_dir).resolve()
    if actual_split_dir != requested_split_dir:
        raise AssertionError(
            "Datamodule resolved a different split directory than the preflight "
            f"path: requested={requested_split_dir}, actual={actual_split_dir}."
        )
    dm.prepare_data()
    dm.setup()

    if tuning_cfg.seed is not None:
        pl.seed_everything(tuning_cfg.seed, workers=True)

    study = optuna.create_study(
        study_name=tuning_cfg.study_name,
        direction=tuning_cfg.direction,
        storage=tuning_cfg.storage,
        load_if_exists=bool(tuning_cfg.storage),
    )

    if args.stage == "pretrain":
        pretrain_data_cfg = cast(EncoderPretrainDataConfig, data_cfg)
        pretrain_model_cfg = cast(PretrainEncoderConfig, model_cfg)
        pretrain_training_cfg = cast(
            PretrainEncoderTrainingConfig, training_cfg
        )
        obj = build_pretrain_objective(
            dm,
            pretrain_data_cfg,
            pretrain_model_cfg,
            pretrain_training_cfg,
            tuning_cfg,
            study_logger,
        )
        metric_name = "cosine_sim"
    else:
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_model_cfg = cast(FinetuneModelConfig, model_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        obj = build_objective(
            dm,
            finetune_data_cfg,
            finetune_model_cfg,
            finetune_training_cfg,
            tuning_cfg,
            study_logger,
            effective_checkpoint_path,
            effective_load_mode,
            canonical_checkpoint_source,
        )
        metric_name = f"fbeta_{finetune_training_cfg.fbeta_beta:.1f}"

    study.optimize(
        obj,
        n_trials=tuning_cfg.trials,
        n_jobs=tuning_cfg.n_jobs,
        catch=(ValueError, RuntimeError),
    )

    # Check if any trials completed successfully
    completed_trials = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed_trials:
        print("\n" + "=" * 60)
        print("TUNING COMPLETE - NO SUCCESSFUL TRIALS")
        print("=" * 60)
        print(
            f"All {len(study.trials)} trial(s) failed. Check logs and tuning config compatibility."
        )
        print(f"Log directory: {study_logger.get_log_dir()}")
        print("=" * 60)
        return

    print("\n" + "=" * 60)
    print("TUNING COMPLETE")
    print("=" * 60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best params: {study.best_trial.params}")
    print(f"Best val {metric_name}: {study.best_value:.4f}")
    print(f"Log directory: {study_logger.get_log_dir()}")
    print("=" * 60)

    # Save study summary
    study_logger.save_study_summary(
        best_trial_number=study.best_trial.number,
        best_value=study.best_value,
        best_params=study.best_trial.params,
        direction=tuning_cfg.direction,
        n_trials=len(study.trials),
    )

    # Revalidate the winning trial's captured identity immediately before
    # publishing anything at study scope. Never derive a replacement split from
    # the current datamodule/configuration at this boundary.
    winning_trial_dir = study_logger.get_log_dir() / f"trial_{study.best_trial.number}"
    winning_configs_path = winning_trial_dir / "configs_used.json"
    if not winning_configs_path.is_file():
        raise FileNotFoundError(
            f"Winning trial {study.best_trial.number} is missing captured split provenance: "
            f"{winning_configs_path}."
        )
    winning_payload = json.loads(winning_configs_path.read_text())
    study_logger.validate_captured_split_provenance(winning_payload)
    best_ckpt_path = study_logger.copy_checkpoint_to_study(
        trial_number=study.best_trial.number,
        trial_checkpoint_path=str(winning_trial_dir / "best_model.ckpt"),
    )

    if best_ckpt_path:
        # Check again after the copy and publish the exact winning payload;
        # metadata is never reconstructed from a potentially changed live path.
        study_logger.validate_captured_split_provenance(winning_payload)
        study_logger.save_best_trial_config(
            trial_number=study.best_trial.number,
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            resolved_split_dir=actual_split_dir,
            captured_provenance=winning_payload,
        )
        print(f"[Tuning] Copied best model checkpoint to: {best_ckpt_path}")
        print(f"[Tuning] Best checkpoint resolved split directory: {actual_split_dir}")
    else:
        print(
            f"[Tuning] Warning: Could not find best model checkpoint for trial {study.best_trial.number}"
        )

    # Also save legacy tuning_results.json for backwards compatibility
    out = {
        "best_params": study.best_trial.params,
        f"best_val_{metric_name}": study.best_value,
        "study_name": tuning_cfg.study_name,
        "log_dir": str(study_logger.get_log_dir()),
    }
    if args.stage != "pretrain":
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        out["fbeta_beta"] = finetune_training_cfg.fbeta_beta
    out_path = Path("tuning_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Tuning] Saved summary to {out_path}")

    # Run test evaluation with best model (finetune only for now)
    if args.stage != "pretrain":
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_model_cfg = cast(FinetuneModelConfig, model_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        print("\n[Tuning] Running test evaluation with best model...")
        run_test_evaluation(
            study=study,
            study_logger=study_logger,
            dm=dm,
            base_data_cfg=finetune_data_cfg,
            base_model_cfg=finetune_model_cfg,
            base_training_cfg=finetune_training_cfg,
            tuning_cfg=tuning_cfg,
            checkpoint_path=best_ckpt_path,
        )


if __name__ == "__main__":
    main()
