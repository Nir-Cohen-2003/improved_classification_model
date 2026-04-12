import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Literal

import lightning as pl
import optuna
import torch
from lightning.pytorch.callbacks import ModelCheckpoint

from ..configs import (
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    GNNArchitectureConfig,
    TuningConfig,
    load_yaml_to_dataclass,
)
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..data.mol_annotation import FLAT_CLASSES
from ..model.simple_gnn import SimpleGNNClassifier
from .trainer import GNNLitModule, compute_class_weight_from_meta, load_weights
from .tuning_logger import TuningStudyLogger


def parse_args():
    p = argparse.ArgumentParser(
        description="Hyperparameter tuning (maximize val fbeta)"
    )
    p.add_argument(
        "--spectral-library", dest="spectral_library", type=Path, required=True
    )
    p.add_argument("--pubchem", dest="pubchem", type=Path, required=False)
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, required=True)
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
        # Determine if we're loading from checkpoint (encoder-only or strict mode)
        loading_from_checkpoint = checkpoint_path is not None and load_mode in (
            "encoder_only",
            "strict",
        )

        # Sample hyperparameters
        lr = trial.suggest_float("lr", tuning_cfg.lr_min, tuning_cfg.lr_max, log=True)
        dropout = trial.suggest_float(
            "dropout", tuning_cfg.dropout_min, tuning_cfg.dropout_max
        )
        optimizer = trial.suggest_categorical(
            "optimizer", list(tuning_cfg.optimizer_choices)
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
        fbeta_beta = getattr(base_training_cfg, "fbeta_beta", 3.0)
        freeze_encoder = getattr(base_training_cfg, "freeze_encoder", False)

        # Get encoder architecture config (handles both old and new config structures)
        encoder_arch = getattr(base_model_cfg, "encoder_architecture", base_model_cfg)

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
        else:
            # When training from scratch, encoder architecture IS tunable
            hidden_dim = trial.suggest_categorical(
                "hidden_dim", list(tuning_cfg.hidden_dim_choices)
            )
            depth = trial.suggest_int(
                "depth", tuning_cfg.depth_min, tuning_cfg.depth_max
            )
            conv_type = trial.suggest_categorical(
                "conv_type", list(tuning_cfg.conv_type_choices)
            )
            pooling = trial.suggest_categorical(
                "pooling", list(tuning_cfg.pooling_choices)
            )
            node_featurizer_type = trial.suggest_categorical(
                "node_featurizer_type", list(tuning_cfg.node_featurizer_type_choices)
            )
            edge_featurizer_type = trial.suggest_categorical(
                "edge_featurizer_type", list(tuning_cfg.edge_featurizer_type_choices)
            )

            # Sample gnn_heads ONLY if Transformer is among conv_type choices
            # and validate it's only given when conv_type is Transformer
            if conv_type == "Transformer":
                gnn_heads = trial.suggest_categorical(
                    "gnn_heads", list(tuning_cfg.gnn_heads_choices)
                )
            else:
                gnn_heads = encoder_arch.gnn_heads

            # Sample pooling transformer parameters
            if pooling == "Transformer":
                pooling_transformer_heads = trial.suggest_categorical(
                    "pooling_transformer_heads",
                    list(tuning_cfg.pooling_transformer_heads_choices),
                )
                pooling_transformer_dim_feedforward = trial.suggest_categorical(
                    "pooling_transformer_dim_feedforward",
                    list(tuning_cfg.pooling_transformer_dim_feedforward_choices),
                )
            else:
                pooling_transformer_heads = encoder_arch.pooling_transformer_heads
                pooling_transformer_dim_feedforward = (
                    encoder_arch.pooling_transformer_dim_feedforward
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
        )

        # Copy other architecture params from base config
        base_arch = encoder_arch
        encoder_arch_cfg.formula_length = data_cfg.formula_length
        encoder_arch_cfg.graph_type = data_cfg.graph_type
        encoder_arch_cfg.gnn_dropout = getattr(base_arch, "gnn_dropout", None)
        encoder_arch_cfg.gnn_ffn_expansion = getattr(base_arch, "gnn_ffn_expansion", 4)
        encoder_arch_cfg.gnn_concat_heads = getattr(
            base_arch, "gnn_concat_heads", False
        )
        encoder_arch_cfg.gt_gate = getattr(base_arch, "gt_gate", True)
        encoder_arch_cfg.gt_qkv_bias = getattr(base_arch, "gt_qkv_bias", False)
        encoder_arch_cfg.gt_aggregators = getattr(base_arch, "gt_aggregators", ["sum"])
        encoder_arch_cfg.gt_pooling_aggregators = getattr(
            base_arch, "gt_pooling_aggregators", ["sum"]
        )
        encoder_arch_cfg.tgt_gate = getattr(base_arch, "tgt_gate", True)
        encoder_arch_cfg.tgt_bias = getattr(base_arch, "tgt_bias", True)
        encoder_arch_cfg.tgt_qkv_bias = getattr(base_arch, "tgt_qkv_bias", False)
        encoder_arch_cfg.tgt_pair_hidden_dim = getattr(
            base_arch, "tgt_pair_hidden_dim", 64
        )
        encoder_arch_cfg.pooling_gt_ffn_expansion = getattr(
            base_arch, "pooling_gt_ffn_expansion", 4
        )
        encoder_arch_cfg.pooling_gt_concat_heads = getattr(
            base_arch, "pooling_gt_concat_heads", False
        )

        # Create model config with nested encoder architecture
        model_cfg = FinetuneModelConfig(
            encoder_architecture=encoder_arch_cfg,
            num_classes=getattr(base_model_cfg, "num_classes", 2),
        )

        # Validate load_mode is one of the allowed values
        if load_mode is not None and load_mode not in (
            "from_scratch",
            "resume",
            "encoder_only",
            "strict",
        ):
            raise ValueError(
                f"Invalid load_mode: {load_mode}. Must be one of: from_scratch, resume, encoder_only, strict"
            )
        validated_load_mode: Literal[
            "from_scratch", "resume", "encoder_only", "strict"
        ] = load_mode if load_mode else "from_scratch"

        training_cfg = FinetuneTrainingConfig(
            epochs=tuning_cfg.epochs_per_trial,
            lr=lr,
            optimizer=optimizer,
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
        elif "all_classes" in getattr(data_cfg, 'annotations_to_generate', []):
            class_names = FLAT_CLASSES
            num_classes = len(FLAT_CLASSES)
        else:
            class_name = "amphetamine"
            class_names = [class_name, "negative"]
            num_classes = 2

        # Update model config with the correct number of classes
        model_cfg.num_classes = num_classes

        train_meta = dm.split_meta["train"]
        if target_indices is not None and train_meta.get("is_multilabel"):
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

        norm_vec = dm.featurizer_meta.get("norm_vec_formula_elements")
        max_dbe = dm.featurizer_meta.get("max_dbe_val")
        model = SimpleGNNClassifier(
            model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe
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
            if "all_classes" in getattr(data_cfg, "annotations_to_generate", [])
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
        try:
            val_results = trainer.validate(lit, datamodule=dm, verbose=False)
            val_metrics_raw = (
                val_results[0]
                if isinstance(val_results, (list, tuple)) and len(val_results) > 0
                else {}
            )
        except Exception:
            val_metrics_raw = {}

        # Extract all validation metrics from both val_results and callback_metrics
        val_metrics: Dict[str, float] = {}

        # Combine both sources
        combined_sources = {}
        combined_sources.update(trainer.callback_metrics)
        combined_sources.update(val_metrics_raw)

        for key, value in combined_sources.items():
            if key.startswith("val/") or key.startswith("test/"):
                val_metrics[key] = (
                    float(value.item()) if hasattr(value, "item") else float(value)
                )

        # Get the objective value (fbeta) for optuna
        fbeta_value = val_metrics.get(val_fbeta_key, float("-inf"))

        # Save trial config and results thread-safely
        trial_params = {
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

    # Determine if we were loading from checkpoint during tuning
    loading_from_checkpoint = checkpoint_path is not None

    # Reconstruct best configs
    data_cfg = FinetuneDataConfig(**base_data_cfg.__dict__)

    # Model config - use base or tuned values
    # Build encoder architecture config with tuned parameters
    base_arch = getattr(base_model_cfg, "encoder_architecture", base_model_cfg)
    encoder_arch_cfg = GNNArchitectureConfig(
        conv_type=best_params.get("conv_type", base_arch.conv_type),
        node_featurizer_type=best_params.get(
            "node_featurizer_type", base_arch.node_featurizer_type
        ),
        edge_featurizer_type=best_params.get(
            "edge_featurizer_type", base_arch.edge_featurizer_type
        ),
        hidden_dim=best_params.get("hidden_dim", base_arch.hidden_dim),
        depth=best_params.get("depth", base_arch.depth),
        pooling=best_params.get("pooling", base_arch.pooling),
        formula_length=data_cfg.formula_length,
        graph_type=data_cfg.graph_type,
        dropout=best_params.get("dropout", base_arch.dropout),
        gnn_heads=best_params.get("gnn_heads", base_arch.gnn_heads),
        pooling_transformer_heads=best_params.get(
            "pooling_transformer_heads", base_arch.pooling_transformer_heads
        ),
        pooling_transformer_dim_feedforward=best_params.get(
            "pooling_transformer_dim_feedforward",
            base_arch.pooling_transformer_dim_feedforward,
        ),
    )

    model_cfg = FinetuneModelConfig(
        encoder_architecture=encoder_arch_cfg,
        num_classes=getattr(base_model_cfg, "num_classes", 2),
    )

    training_cfg = FinetuneTrainingConfig(
        epochs=base_training_cfg.epochs,  # Use full epochs for test, not tuning epochs
        lr=best_params.get("lr", base_training_cfg.lr),
        optimizer=best_params.get("optimizer", base_training_cfg.optimizer),
        scheduler=None,
        false_negative_penalty_factor=best_params.get(
            "false_negative_penalty_factor",
            base_training_cfg.false_negative_penalty_factor,
        ),
        positive_threshold=base_training_cfg.positive_threshold,
        early_stop_patience=base_training_cfg.early_stop_patience,
        batch_size=best_params.get("batch_size", base_training_cfg.batch_size),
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
        model_cfg.num_classes = len(target_indices)
    elif "all_classes" in getattr(data_cfg, "annotations_to_generate", []):
        class_names = FLAT_CLASSES
        model_cfg.num_classes = len(FLAT_CLASSES)
    else:
        class_name = "amphetamine"
        class_names = [class_name, "negative"]
        model_cfg.num_classes = 2

    train_meta = dm.split_meta["train"]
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

    norm_vec = dm.featurizer_meta.get("norm_vec_formula_elements")
    max_dbe = dm.featurizer_meta.get("max_dbe_val")
    model = SimpleGNNClassifier(
        model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe
    )

    # Load checkpoint
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)

        # Remove 'model.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("model."):
                new_state_dict[k.replace("model.", "")] = v
            else:
                new_state_dict[k] = v

        model.load_state_dict(new_state_dict, strict=True)
        print(f"[Tuning] Loaded best model checkpoint from {checkpoint_path}")
    except Exception as e:
        print(f"[Tuning] Error loading checkpoint: {e}")
        return

    # Create lightning module
    lit = GNNLitModule(
        model,
        training_cfg,
        class_weight=class_weight,
        batch_size=training_cfg.batch_size,
        target_indices=target_indices,
        flat_classes=FLAT_CLASSES
        if "all_classes" in getattr(data_cfg, "annotations_to_generate", [])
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

    # Load configs from YAML files
    data_cfg = load_yaml_to_dataclass(args.data_config, FinetuneDataConfig)
    model_cfg = load_yaml_to_dataclass(args.model_config, FinetuneModelConfig)
    training_cfg = load_yaml_to_dataclass(args.training_config, FinetuneTrainingConfig)
    tuning_cfg = load_yaml_to_dataclass(args.tuning_config, TuningConfig)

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
    dm = SpectralLightningDataModule(
        spectral_library_path=args.spectral_library,
        pubchem_path=args.pubchem,
        data_config=data_cfg,
        batch_size=training_cfg.batch_size,
        lmdb_dir=str(args.lmdb_dir),
        train_annotation=getattr(training_cfg, "train_annotation", None),
        target_classes=getattr(training_cfg, "target_classes", None),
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

    obj = build_objective(
        dm,
        data_cfg,
        model_cfg,
        training_cfg,
        tuning_cfg,
        study_logger,
        args.checkpoint_path,
        args.load_mode,
    )
    study.optimize(obj, n_trials=tuning_cfg.trials, n_jobs=tuning_cfg.n_jobs)

    fbeta_metric_name = f"fbeta_{training_cfg.fbeta_beta:.1f}"
    print("\n" + "=" * 60)
    print("TUNING COMPLETE")
    print("=" * 60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best params: {study.best_trial.params}")
    print(f"Best val {fbeta_metric_name}: {study.best_value:.4f}")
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
        f"best_val_{fbeta_metric_name}": study.best_value,
        "fbeta_beta": training_cfg.fbeta_beta,
        "study_name": tuning_cfg.study_name,
        "log_dir": str(study_logger.get_log_dir()),
    }
    out_path = Path("tuning_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[Tuning] Saved summary to {out_path}")

    # Run test evaluation with best model
    print("\n[Tuning] Running test evaluation with best model...")
    run_test_evaluation(
        study=study,
        study_logger=study_logger,
        dm=dm,
        base_data_cfg=data_cfg,
        base_model_cfg=model_cfg,
        base_training_cfg=training_cfg,
        tuning_cfg=tuning_cfg,
        checkpoint_path=best_ckpt_path,
    )


if __name__ == "__main__":
    main()
