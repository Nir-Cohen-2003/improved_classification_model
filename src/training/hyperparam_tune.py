import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Union, cast

import lightning as pl
import optuna
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from ..configs import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    GNNArchitectureConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    TuningConfig,
    load_yaml_to_dataclass,
)
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES
from ..model.simple_gnn import SimpleGNNClassifier
from ..model.stage1_model import SpectralFingerprintRegressor
from .stage1_module import Stage1LitModule
from .trainer import GNNLitModule, compute_class_weight_from_meta, load_weights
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
    "encoder_and_head",
    "head_only",
]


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
):

    def objective(trial: optuna.Trial):
        # Determine if we're loading from checkpoint (any mode that loads weights)
        if checkpoint_path is not None and load_mode is None:
            raise ValueError(
                f"checkpoint_path was provided ({checkpoint_path}) but load_mode is None. "
                f"Please specify a load_mode (e.g., 'encoder_only', 'strict', 'resume')."
            )
        loading_from_checkpoint = (
            checkpoint_path is not None and load_mode != "from_scratch"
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

        # Get encoder architecture config
        encoder_arch = base_model_cfg.encoder_architecture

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
            hidden_dim = encoder_arch.hidden_dim
            depth = encoder_arch.depth
            conv_type = encoder_arch.conv_type
            pooling = encoder_arch.pooling
            node_featurizer_type = encoder_arch.node_featurizer_type
            edge_featurizer_type = encoder_arch.edge_featurizer_type
            gnn_heads = encoder_arch.gnn_heads
            pooling_transformer_heads = encoder_arch.pooling_transformer_heads
            pooling_transformer_dim_feedforward = (
                encoder_arch.pooling_transformer_dim_feedforward
            )
            pooling_gt_ffn_expansion = encoder_arch.pooling_gt_ffn_expansion
            pooling_gt_concat_heads = encoder_arch.pooling_gt_concat_heads
            gt_pooling_aggregators = encoder_arch.gt_pooling_aggregators
            transformer_gate = encoder_arch.transformer_gate
            transformer_qkv_bias = encoder_arch.transformer_qkv_bias
            tgt_pair_hidden_dim = encoder_arch.tgt_pair_hidden_dim
            rgt_iterations = encoder_arch.rgt_iterations
        else:
            # When training from scratch, encoder architecture IS tunable,
            # but ONLY for parameters that have explicit choices in tuning_cfg.
            hidden_dim = _tune_cat(
                trial, "hidden_dim", tuning_cfg.hidden_dim_choices, encoder_arch.hidden_dim
            )
            depth = trial.suggest_int(
                "depth", tuning_cfg.depth_min, tuning_cfg.depth_max
            )
            conv_type = _tune_cat(
                trial, "conv_type", tuning_cfg.conv_type_choices, encoder_arch.conv_type
            )
            pooling = _tune_cat(
                trial, "pooling", tuning_cfg.pooling_choices, encoder_arch.pooling
            )
            node_featurizer_type = _tune_cat(
                trial,
                "node_featurizer_type",
                tuning_cfg.node_featurizer_type_choices,
                encoder_arch.node_featurizer_type,
            )
            edge_featurizer_type = _tune_cat(
                trial,
                "edge_featurizer_type",
                tuning_cfg.edge_featurizer_type_choices,
                encoder_arch.edge_featurizer_type,
            )

            # gnn_heads is required by Transformer, GTConv, TGTConv, and RGTConv
            head_using_convs = {"Transformer", "GTConv", "TGTConv", "RGTConv"}
            if conv_type in head_using_convs and tuning_cfg.gnn_heads_choices:
                gnn_heads = trial.suggest_categorical(
                    "gnn_heads", list(tuning_cfg.gnn_heads_choices)
                )
            else:
                gnn_heads = encoder_arch.gnn_heads

            # Pooling transformer params: Transformer, GTPool, and TGTPool all use heads
            transformer_poolings = {"Transformer", "GTPool", "TGTPool"}
            if pooling in transformer_poolings and tuning_cfg.pooling_transformer_heads_choices:
                pooling_transformer_heads = trial.suggest_categorical(
                    "pooling_transformer_heads",
                    list(tuning_cfg.pooling_transformer_heads_choices),
                )
            else:
                pooling_transformer_heads = encoder_arch.pooling_transformer_heads

            if pooling == "Transformer" and tuning_cfg.pooling_transformer_dim_feedforward_choices:
                pooling_transformer_dim_feedforward = trial.suggest_categorical(
                    "pooling_transformer_dim_feedforward",
                    list(tuning_cfg.pooling_transformer_dim_feedforward_choices),
                )
            else:
                pooling_transformer_dim_feedforward = (
                    encoder_arch.pooling_transformer_dim_feedforward
                )

            # GTPool / TGTPool shared params
            if pooling in ("GTPool", "TGTPool"):
                if tuning_cfg.pooling_gt_ffn_expansion_choices:
                    pooling_gt_ffn_expansion = trial.suggest_categorical(
                        "pooling_gt_ffn_expansion",
                        list(tuning_cfg.pooling_gt_ffn_expansion_choices),
                    )
                else:
                    pooling_gt_ffn_expansion = encoder_arch.pooling_gt_ffn_expansion

                if tuning_cfg.pooling_gt_concat_heads_choices:
                    pooling_gt_concat_heads = trial.suggest_categorical(
                        "pooling_gt_concat_heads",
                        list(tuning_cfg.pooling_gt_concat_heads_choices),
                    )
                else:
                    pooling_gt_concat_heads = encoder_arch.pooling_gt_concat_heads

                if pooling == "GTPool" and tuning_cfg.gt_pooling_aggregators_choices:
                    # optuna's type stubs only allow atomic categorical choices
                    # (None/bool/int/float/str), so cast the list-of-lists through Any.
                    # Runtime behaviour is unchanged: one of the inner lists is sampled.
                    gt_pooling_aggregators = cast(
                        List[str],
                        trial.suggest_categorical(
                            "gt_pooling_aggregators",
                            cast(
                                Sequence[Any],
                                list(tuning_cfg.gt_pooling_aggregators_choices),
                            ),
                        ),
                    )
                else:
                    gt_pooling_aggregators = encoder_arch.gt_pooling_aggregators
            else:
                pooling_gt_ffn_expansion = encoder_arch.pooling_gt_ffn_expansion
                pooling_gt_concat_heads = encoder_arch.pooling_gt_concat_heads
                gt_pooling_aggregators = encoder_arch.gt_pooling_aggregators

            # Transformer-like gate / qkv_bias (used by GTConv, TGTConv, RGTConv, GTPool, TGTPool)
            transformer_using = conv_type in ("GTConv", "TGTConv", "RGTConv") or pooling in ("GTPool", "TGTPool")
            if transformer_using and tuning_cfg.transformer_gate_choices:
                transformer_gate = trial.suggest_categorical(
                    "transformer_gate", list(tuning_cfg.transformer_gate_choices)
                )
            else:
                transformer_gate = encoder_arch.transformer_gate

            if transformer_using and tuning_cfg.transformer_qkv_bias_choices:
                transformer_qkv_bias = trial.suggest_categorical(
                    "transformer_qkv_bias", list(tuning_cfg.transformer_qkv_bias_choices)
                )
            else:
                transformer_qkv_bias = encoder_arch.transformer_qkv_bias

            # TGT-specific pair hidden dim (used by TGTConv conv and TGTPool pooling)
            tgt_using = conv_type == "TGTConv" or pooling == "TGTPool"
            if tgt_using and tuning_cfg.tgt_pair_hidden_dim_choices:
                tgt_pair_hidden_dim = trial.suggest_categorical(
                    "tgt_pair_hidden_dim", list(tuning_cfg.tgt_pair_hidden_dim_choices)
                )
            else:
                tgt_pair_hidden_dim = encoder_arch.tgt_pair_hidden_dim

            # RGTConv-specific iterations
            rgt_using = conv_type == "RGTConv"
            if rgt_using and tuning_cfg.rgt_iterations_choices:
                rgt_iterations = trial.suggest_categorical(
                    "rgt_iterations", list(tuning_cfg.rgt_iterations_choices)
                )
            else:
                rgt_iterations = encoder_arch.rgt_iterations

        # Clone configs
        from copy import deepcopy

        data_cfg = deepcopy(base_data_cfg)

        # Create encoder architecture config with tuned parameters
        encoder_arch_cfg = GNNArchitectureConfig(
            conv_type=conv_type,
            node_featurizer_type=node_featurizer_type,
            edge_featurizer_type=edge_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            dropout=dropout,
            gnn_heads=gnn_heads,
            pooling_transformer_heads=pooling_transformer_heads,
            pooling_transformer_dim_feedforward=pooling_transformer_dim_feedforward,
            pooling_gt_ffn_expansion=pooling_gt_ffn_expansion,
            pooling_gt_concat_heads=pooling_gt_concat_heads,
            gt_pooling_aggregators=gt_pooling_aggregators,
            transformer_gate=transformer_gate,
            transformer_qkv_bias=transformer_qkv_bias,
            tgt_pair_hidden_dim=tgt_pair_hidden_dim,
            rgt_iterations=rgt_iterations,
        )

        # Copy remaining architecture params from base config
        base_arch = encoder_arch
        encoder_arch_cfg.formula_length = data_cfg.formula_length
        encoder_arch_cfg.graph_type = data_cfg.graph_type
        encoder_arch_cfg.gnn_ffn_expansion = base_arch.gnn_ffn_expansion
        encoder_arch_cfg.gnn_concat_heads = base_arch.gnn_concat_heads
        encoder_arch_cfg.gt_aggregators = base_arch.gt_aggregators

        # Validate architecture compatibility before model construction
        validate_architecture_config(encoder_arch_cfg)

        # Create model config with nested encoder architecture
        model_cfg = FinetuneModelConfig(
            encoder_architecture=encoder_arch_cfg,
        )

        # Validate load_mode is one of the allowed values
        allowed_load_modes = (
            "from_scratch",
            "resume",
            "encoder_only",
            "strict",
            "finetuned_encoder",
            "finetuned_full",
            "encoder_and_head",
            "head_only",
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

        # Build model + class weights
        # Update encoder architecture with data config values
        model_cfg.encoder_architecture.formula_length = data_cfg.formula_length
        model_cfg.encoder_architecture.graph_type = data_cfg.graph_type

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
        model = SimpleGNNClassifier(
            model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe, num_classes=num_classes
        )

        # Load weights from checkpoint if specified
        if (
            checkpoint_path is not None
            and load_mode is not None
            and load_mode != "from_scratch"
        ):
            load_weights(model, str(checkpoint_path), load_mode)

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
            enable_progress_bar=False,
            logger=False,
            callbacks=[trial_ckpt_cb],
        )
        trainer.fit(lit, datamodule=dm)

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
        # Values include scalars (int/float/str) and architecture params like
        # gt_pooling_aggregators (list[str]); use Any to reflect the real mix.
        trial_params: Dict[str, Any] = {
            "lr": lr,
            "dropout": dropout,
            "optimizer": optimizer,
            "batch_size": batch_size,
            "false_negative_penalty_factor": false_neg_penalty,
        }

        # Add architecture params if tuned
        if not loading_from_checkpoint:
            trial_params.update(
                {
                    "hidden_dim": hidden_dim,
                    "depth": depth,
                    "conv_type": conv_type,
                    "pooling": pooling,
                    "node_featurizer_type": node_featurizer_type,
                    "edge_featurizer_type": edge_featurizer_type,
                    "gnn_heads": gnn_heads,
                    "pooling_transformer_heads": pooling_transformer_heads,
                    "pooling_transformer_dim_feedforward": pooling_transformer_dim_feedforward,
                    "pooling_gt_ffn_expansion": pooling_gt_ffn_expansion,
                    "pooling_gt_concat_heads": pooling_gt_concat_heads,
                    "gt_pooling_aggregators": gt_pooling_aggregators,
                    "transformer_gate": transformer_gate,
                    "transformer_qkv_bias": transformer_qkv_bias,
                    "tgt_pair_hidden_dim": tgt_pair_hidden_dim,
                    "rgt_iterations": rgt_iterations,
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

        # Save trial config separately
        study_logger.save_trial_config(
            trial_number=trial.number,
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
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
        hidden_dim = _tune_cat(
            trial, "hidden_dim", tuning_cfg.hidden_dim_choices, encoder_arch.hidden_dim
        )
        depth = trial.suggest_int("depth", tuning_cfg.depth_min, tuning_cfg.depth_max)
        conv_type = _tune_cat(
            trial, "conv_type", tuning_cfg.conv_type_choices, encoder_arch.conv_type
        )
        pooling = _tune_cat(
            trial, "pooling", tuning_cfg.pooling_choices, encoder_arch.pooling
        )
        node_featurizer_type = _tune_cat(
            trial,
            "node_featurizer_type",
            tuning_cfg.node_featurizer_type_choices,
            encoder_arch.node_featurizer_type,
        )
        edge_featurizer_type = _tune_cat(
            trial,
            "edge_featurizer_type",
            tuning_cfg.edge_featurizer_type_choices,
            encoder_arch.edge_featurizer_type,
        )

        # gnn_heads is required by Transformer, GTConv, TGTConv, and RGTConv
        head_using_convs = {"Transformer", "GTConv", "TGTConv", "RGTConv"}
        if conv_type in head_using_convs and tuning_cfg.gnn_heads_choices:
            gnn_heads = trial.suggest_categorical(
                "gnn_heads", list(tuning_cfg.gnn_heads_choices)
            )
        else:
            gnn_heads = encoder_arch.gnn_heads

        # Pooling transformer params
        transformer_poolings = {"Transformer", "GTPool", "TGTPool"}
        if pooling in transformer_poolings and tuning_cfg.pooling_transformer_heads_choices:
            pooling_transformer_heads = trial.suggest_categorical(
                "pooling_transformer_heads",
                list(tuning_cfg.pooling_transformer_heads_choices),
            )
        else:
            pooling_transformer_heads = encoder_arch.pooling_transformer_heads

        if pooling == "Transformer" and tuning_cfg.pooling_transformer_dim_feedforward_choices:
            pooling_transformer_dim_feedforward = trial.suggest_categorical(
                "pooling_transformer_dim_feedforward",
                list(tuning_cfg.pooling_transformer_dim_feedforward_choices),
            )
        else:
            pooling_transformer_dim_feedforward = (
                encoder_arch.pooling_transformer_dim_feedforward
            )

        # GTPool / TGTPool shared params
        if pooling in ("GTPool", "TGTPool"):
            if tuning_cfg.pooling_gt_ffn_expansion_choices:
                pooling_gt_ffn_expansion = trial.suggest_categorical(
                    "pooling_gt_ffn_expansion",
                    list(tuning_cfg.pooling_gt_ffn_expansion_choices),
                )
            else:
                pooling_gt_ffn_expansion = encoder_arch.pooling_gt_ffn_expansion

            if tuning_cfg.pooling_gt_concat_heads_choices:
                pooling_gt_concat_heads = trial.suggest_categorical(
                    "pooling_gt_concat_heads",
                    list(tuning_cfg.pooling_gt_concat_heads_choices),
                )
            else:
                pooling_gt_concat_heads = encoder_arch.pooling_gt_concat_heads

            if pooling == "GTPool" and tuning_cfg.gt_pooling_aggregators_choices:
                # optuna's type stubs only allow atomic categorical choices
                # (None/bool/int/float/str), so cast the list-of-lists through Any.
                # Runtime behaviour is unchanged: one of the inner lists is sampled.
                gt_pooling_aggregators = cast(
                    List[str],
                    trial.suggest_categorical(
                        "gt_pooling_aggregators",
                        cast(
                            Sequence[Any],
                            list(tuning_cfg.gt_pooling_aggregators_choices),
                        ),
                    ),
                )
            else:
                gt_pooling_aggregators = encoder_arch.gt_pooling_aggregators
        else:
            pooling_gt_ffn_expansion = encoder_arch.pooling_gt_ffn_expansion
            pooling_gt_concat_heads = encoder_arch.pooling_gt_concat_heads
            gt_pooling_aggregators = encoder_arch.gt_pooling_aggregators

        # Transformer-like gate / qkv_bias
        transformer_using = conv_type in ("GTConv", "TGTConv", "RGTConv") or pooling in (
            "GTPool",
            "TGTPool",
        )
        if transformer_using and tuning_cfg.transformer_gate_choices:
            transformer_gate = trial.suggest_categorical(
                "transformer_gate", list(tuning_cfg.transformer_gate_choices)
            )
        else:
            transformer_gate = encoder_arch.transformer_gate

        if transformer_using and tuning_cfg.transformer_qkv_bias_choices:
            transformer_qkv_bias = trial.suggest_categorical(
                "transformer_qkv_bias", list(tuning_cfg.transformer_qkv_bias_choices)
            )
        else:
            transformer_qkv_bias = encoder_arch.transformer_qkv_bias

        # TGT-specific pair hidden dim
        tgt_using = conv_type == "TGTConv" or pooling == "TGTPool"
        if tgt_using and tuning_cfg.tgt_pair_hidden_dim_choices:
            tgt_pair_hidden_dim = trial.suggest_categorical(
                "tgt_pair_hidden_dim", list(tuning_cfg.tgt_pair_hidden_dim_choices)
            )
        else:
            tgt_pair_hidden_dim = encoder_arch.tgt_pair_hidden_dim

        # RGTConv-specific iterations
        rgt_using = conv_type == "RGTConv"
        if rgt_using and tuning_cfg.rgt_iterations_choices:
            rgt_iterations = trial.suggest_categorical(
                "rgt_iterations", list(tuning_cfg.rgt_iterations_choices)
            )
        else:
            rgt_iterations = encoder_arch.rgt_iterations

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

        # Create encoder architecture config with tuned parameters
        encoder_arch_cfg = GNNArchitectureConfig(
            conv_type=conv_type,
            node_featurizer_type=node_featurizer_type,
            edge_featurizer_type=edge_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            dropout=dropout,
            gnn_heads=gnn_heads,
            pooling_transformer_heads=pooling_transformer_heads,
            pooling_transformer_dim_feedforward=pooling_transformer_dim_feedforward,
            pooling_gt_ffn_expansion=pooling_gt_ffn_expansion,
            pooling_gt_concat_heads=pooling_gt_concat_heads,
            gt_pooling_aggregators=gt_pooling_aggregators,
            transformer_gate=transformer_gate,
            transformer_qkv_bias=transformer_qkv_bias,
            tgt_pair_hidden_dim=tgt_pair_hidden_dim,
            rgt_iterations=rgt_iterations,
        )

        # Copy remaining architecture params from base config
        base_arch = encoder_arch
        encoder_arch_cfg.formula_length = data_cfg.formula_length
        encoder_arch_cfg.graph_type = data_cfg.graph_type
        encoder_arch_cfg.gnn_ffn_expansion = base_arch.gnn_ffn_expansion
        encoder_arch_cfg.gnn_concat_heads = base_arch.gnn_concat_heads
        encoder_arch_cfg.gt_aggregators = base_arch.gt_aggregators

        # Validate architecture compatibility before model construction
        validate_architecture_config(encoder_arch_cfg)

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
        )

        # Ensure reproducibility per trial
        if tuning_cfg.seed is not None:
            pl.seed_everything(tuning_cfg.seed + trial.number, workers=True)

        # Update datamodule batch size
        dm.batch_size = training_cfg.batch_size
        dm.setup()

        # Resolve target dimension
        train_annotation = training_cfg.train_annotation
        if train_annotation in EMBEDDING_DIMS:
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
        node_feature_dim = meta.get("node_feature_dim")
        edge_feature_dim = meta.get("edge_feature_dim")

        model = SpectralFingerprintRegressor(
            config=model_cfg,
            norm_vec_formula_elements=norm_vec,
            max_dbe_val=max_dbe,
            target_dim=target_dim,
            projection_dim=model_cfg.projection_dim,
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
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
        monitor_metric = "val/cosine_sim"

        trial_ckpt_cb = ModelCheckpoint(
            dirpath=str(trial_ckpt_dir),
            monitor=monitor_metric,
            mode="max",
            save_top_k=1,
            filename="best_model",
        )

        trainer = pl.Trainer(
            max_epochs=training_cfg.epochs,
            accelerator="auto",
            devices="auto",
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
            "conv_type": conv_type,
            "pooling": pooling,
            "node_featurizer_type": node_featurizer_type,
            "edge_featurizer_type": edge_featurizer_type,
            "gnn_heads": gnn_heads,
            "pooling_transformer_heads": pooling_transformer_heads,
            "pooling_transformer_dim_feedforward": pooling_transformer_dim_feedforward,
            "pooling_gt_ffn_expansion": pooling_gt_ffn_expansion,
            "pooling_gt_concat_heads": pooling_gt_concat_heads,
            "gt_pooling_aggregators": gt_pooling_aggregators,
            "transformer_gate": transformer_gate,
            "transformer_qkv_bias": transformer_qkv_bias,
            "tgt_pair_hidden_dim": tgt_pair_hidden_dim,
            "rgt_iterations": rgt_iterations,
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

        study_logger.save_trial_config(
            trial_number=trial.number,
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
        )

        return cosine_value

    return objective


def validate_architecture_config(arch: GNNArchitectureConfig) -> None:
    """Validate architecture hyperparameter compatibility before model construction.

    Raises ValueError with detailed context if sampled parameters are incompatible.
    In tuning mode, Optuna catches this and marks the trial as failed.
    In training mode, this same validation is enforced inside the model layers.
    """
    head_convs = {"GAT", "Transformer", "GTConv", "TGTConv", "RGTConv"}

    # Head-based convolutions require hidden_dim to be divisible by gnn_heads when concat=False
    if arch.conv_type in head_convs and not arch.gnn_concat_heads:
        if arch.hidden_dim % arch.gnn_heads != 0:
            raise ValueError(
                f"Architecture validation failed: hidden_dim ({arch.hidden_dim}) must be divisible by "
                f"gnn_heads ({arch.gnn_heads}) when conv_type='{arch.conv_type}' and "
                f"gnn_concat_heads=False. "
                f"Please adjust hidden_dim_choices or gnn_heads in tuning config."
            )

    # Determine the output dimension of the final conv layer
    if arch.conv_type in head_convs and arch.gnn_concat_heads:
        final_dim = arch.hidden_dim * arch.gnn_heads
    else:
        final_dim = arch.hidden_dim

    # Transformer-based poolings require final_dim to be divisible by pooling_transformer_heads
    transformer_poolings = {"Transformer", "GTPool", "TGTPool"}
    if arch.pooling in transformer_poolings:
        if final_dim % arch.pooling_transformer_heads != 0:
            raise ValueError(
                f"Architecture validation failed: final_dim ({final_dim}) must be divisible by "
                f"pooling_transformer_heads ({arch.pooling_transformer_heads}) when pooling='{arch.pooling}'. "
                f"final_dim is determined by hidden_dim={arch.hidden_dim}, conv_type='{arch.conv_type}', "
                f"gnn_heads={arch.gnn_heads}, and gnn_concat_heads={arch.gnn_concat_heads}. "
                f"Please adjust pooling_transformer_heads or hidden_dim in tuning config."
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

    # Model config - use base or tuned values
    # Build encoder architecture config with tuned parameters
    base_arch = base_model_cfg.encoder_architecture
    encoder_arch_cfg = GNNArchitectureConfig(
        conv_type=_best_or_base("conv_type", base_arch.conv_type),
        node_featurizer_type=_best_or_base(
            "node_featurizer_type", base_arch.node_featurizer_type
        ),
        edge_featurizer_type=_best_or_base(
            "edge_featurizer_type", base_arch.edge_featurizer_type
        ),
        hidden_dim=_best_or_base("hidden_dim", base_arch.hidden_dim),
        depth=_best_or_base("depth", base_arch.depth),
        pooling=_best_or_base("pooling", base_arch.pooling),
        formula_length=data_cfg.formula_length,
        graph_type=data_cfg.graph_type,
        dropout=_best_or_base("dropout", base_arch.dropout),
        gnn_heads=_best_or_base("gnn_heads", base_arch.gnn_heads),
        pooling_transformer_heads=_best_or_base(
            "pooling_transformer_heads", base_arch.pooling_transformer_heads
        ),
        pooling_transformer_dim_feedforward=_best_or_base(
            "pooling_transformer_dim_feedforward",
            base_arch.pooling_transformer_dim_feedforward,
        ),
        pooling_gt_ffn_expansion=_best_or_base(
            "pooling_gt_ffn_expansion", base_arch.pooling_gt_ffn_expansion
        ),
        pooling_gt_concat_heads=_best_or_base(
            "pooling_gt_concat_heads", base_arch.pooling_gt_concat_heads
        ),
        gt_pooling_aggregators=_best_or_base(
            "gt_pooling_aggregators", base_arch.gt_pooling_aggregators
        ),
        transformer_gate=_best_or_base(
            "transformer_gate", base_arch.transformer_gate
        ),
        transformer_qkv_bias=_best_or_base(
            "transformer_qkv_bias", base_arch.transformer_qkv_bias
        ),
        tgt_pair_hidden_dim=_best_or_base(
            "tgt_pair_hidden_dim", base_arch.tgt_pair_hidden_dim
        ),
        rgt_iterations=_best_or_base(
            "rgt_iterations", base_arch.rgt_iterations
        ),
    )

    # Copy remaining architecture params from base config
    encoder_arch_cfg.gnn_ffn_expansion = base_arch.gnn_ffn_expansion
    encoder_arch_cfg.gnn_concat_heads = base_arch.gnn_concat_heads
    encoder_arch_cfg.gt_aggregators = base_arch.gt_aggregators

    validate_architecture_config(encoder_arch_cfg)

    model_cfg = FinetuneModelConfig(
        encoder_architecture=encoder_arch_cfg,
    )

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
    model = SimpleGNNClassifier(
        model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe, num_classes=num_classes
    )

    # Load checkpoint
    checkpoint = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}. "
            f"checkpoint_path={checkpoint_path}"
        )
    state_dict = checkpoint.get("state_dict")
    if state_dict is None:
        raise ValueError(
            f"Checkpoint does not contain 'state_dict'. "
            f"checkpoint_path={checkpoint_path}, keys={list(checkpoint.keys())}"
        )

    # Remove 'model.' prefix if present and only keep model keys
    new_state_dict = {}
    is_lightning = any(k.startswith("model.") for k in state_dict.keys())
    for k, v in state_dict.items():
        if is_lightning:
            if k.startswith("model."):
                new_state_dict[k.replace("model.", "", 1)] = v
        else:
            new_state_dict[k] = v


    model.load_state_dict(new_state_dict, strict=True)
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
    tuning_cfg = load_yaml_to_dataclass(args.tuning_config, TuningConfig)

    # Resolve spectral library path from CLI or data config
    spectral_library = args.spectral_library
    if spectral_library is None:
        if data_cfg.spectral_library_path:
            spectral_library = Path(data_cfg.spectral_library_path)
        else:
            raise ValueError(
                "spectral_library must be provided either via --spectral-library "
                f"or in data config (spectral_library_path), but got None. data_config={args.data_config}"
            )

    # Resolve LMDB directory from CLI or data config
    lmdb_dir = args.lmdb_dir
    if lmdb_dir is None:
        if data_cfg.lmdb_dir:
            lmdb_dir = Path(data_cfg.lmdb_dir)
        else:
            lmdb_dir = Path("data/lmdb_splits")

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
            test_fraction=pretrain_data_cfg.test_fraction,
            val_fraction=pretrain_data_cfg.val_fraction,
            batch_size=pretrain_training_cfg.batch_size,
            lmdb_dir=str(lmdb_dir),
            barlow_exclusive_batches=use_exclusive_batches,
            train_annotation=pretrain_training_cfg.train_annotation,
            target_classes=pretrain_training_cfg.target_classes,
        )
    else:
        finetune_data_cfg = cast(FinetuneDataConfig, data_cfg)
        finetune_training_cfg = cast(FinetuneTrainingConfig, training_cfg)
        dm = SpectralLightningDataModule(
            spectral_library_path=spectral_library,
            pubchem_path=args.pubchem,
            data_config=finetune_data_cfg,
            test_fraction=finetune_data_cfg.test_fraction,
            val_fraction=finetune_data_cfg.val_fraction,
            batch_size=finetune_training_cfg.batch_size,
            lmdb_dir=str(lmdb_dir),
            train_annotation=finetune_training_cfg.train_annotation,
            target_classes=finetune_training_cfg.target_classes,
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
            args.checkpoint_path,
            args.load_mode,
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

    # Copy best model checkpoint to study root
    best_ckpt_path = study_logger.copy_checkpoint_to_study(
        trial_number=study.best_trial.number,
        trial_checkpoint_path=str(
            study_logger.get_log_dir()
            / f"trial_{study.best_trial.number}"
            / "best_model.ckpt"
        ),
    )

    if best_ckpt_path:
        print(f"[Tuning] Copied best model checkpoint to: {best_ckpt_path}")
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
