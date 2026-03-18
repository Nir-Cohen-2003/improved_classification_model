import argparse
from pathlib import Path
import optuna
import torch
import lightning as pl
from typing import Literal, Dict, Any
from dataclasses import asdict
from lightning.pytorch.callbacks import ModelCheckpoint
from ..configs.definitions import TuningConfig, load_yaml_to_dataclass
from .trainer import compute_class_weight_from_meta, GNNLitModule, load_weights
from .tuning_logger import TuningStudyLogger
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import SimpleGNNClassifier



def parse_args():
    p = argparse.ArgumentParser(description="Hyperparameter tuning (maximize val fbeta)")
    p.add_argument("--stage", type=str, required=True, choices=["pretrain", "head_pretrain", "finetune"],
                   help="Training stage (required). Determines which config classes to use.")
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, required=True)
    p.add_argument("--data-config", type=Path, default=None)
    p.add_argument("--model-config", type=Path, default=None)
    p.add_argument("--training-config", type=Path, default=None)
    p.add_argument("--tuning-config", type=Path, default=None)
    # Checkpoint loading for tuning from pre-trained encoder
    p.add_argument("--checkpoint-path", dest="checkpoint_path", type=Path, default=None)
    p.add_argument("--load-mode", dest="load_mode", type=str, default=None)
    return p.parse_args()

def build_objective(dm: SpectralLightningDataModule,
                    base_data_cfg: Any,
                    base_model_cfg: Any,
                    base_training_cfg: Any,
                    tuning_cfg: Any,
                    study_logger: Any,
                    checkpoint_path: Path | None = None,
                    load_mode: str | None = None):

    def objective(trial: optuna.Trial):
        # Determine if we're loading from checkpoint (encoder-only or strict mode)
        loading_from_checkpoint = checkpoint_path is not None and load_mode in ("encoder_only", "strict")
        
        # Sample hyperparameters
        lr = trial.suggest_float("lr", tuning_cfg.lr_min, tuning_cfg.lr_max, log=True)
        dropout = trial.suggest_float("dropout", tuning_cfg.dropout_min, tuning_cfg.dropout_max)
        optimizer = trial.suggest_categorical("optimizer", list(tuning_cfg.optimizer_choices))
        batch_size = trial.suggest_categorical("batch_size", list(tuning_cfg.batch_size_choices))
        false_neg_penalty = trial.suggest_float("false_negative_penalty_factor",
                                                tuning_cfg.false_neg_penalty_min,
                                                tuning_cfg.false_neg_penalty_max, log=True)

        positive_threshold = base_training_cfg.positive_threshold
        fbeta_beta = getattr(base_training_cfg, 'fbeta_beta', 3.0)
        freeze_encoder = getattr(base_training_cfg, 'freeze_encoder', False)

        if loading_from_checkpoint:
            # When loading from checkpoint, encoder architecture is FIXED
            # Use base model config values - do not tune these
            print(f"[Trial {trial.number}] Loading from checkpoint: using fixed encoder architecture from checkpoint")
            hidden_dim = base_model_cfg.hidden_dim
            depth = base_model_cfg.depth
            conv_type = base_model_cfg.conv_type
            pooling = base_model_cfg.pooling
            node_featurizer_type = base_model_cfg.node_featurizer_type
            edge_featurizer_type = base_model_cfg.edge_featurizer_type
            transformer_heads = base_model_cfg.transformer_heads
            pooling_transformer_heads = base_model_cfg.pooling_transformer_heads
            pooling_transformer_dim_feedforward = base_model_cfg.pooling_transformer_dim_feedforward
        else:
            # When training from scratch, encoder architecture IS tunable
            hidden_dim = trial.suggest_categorical("hidden_dim", list(tuning_cfg.hidden_dim_choices))
            depth = trial.suggest_int("depth", tuning_cfg.depth_min, tuning_cfg.depth_max)
            conv_type = trial.suggest_categorical("conv_type", list(tuning_cfg.conv_type_choices))
            pooling = trial.suggest_categorical("pooling", list(tuning_cfg.pooling_choices))
            node_featurizer_type = trial.suggest_categorical(
                "node_featurizer_type",
                list(tuning_cfg.node_featurizer_type_choices)
            )
            edge_featurizer_type = trial.suggest_categorical(
                "edge_featurizer_type",
                list(tuning_cfg.edge_featurizer_type_choices)
            )

            # Sample transformer heads ONLY if Transformer is among conv_type choices
            # and validate it's only given when conv_type is Transformer
            if conv_type == "Transformer":
                transformer_heads = trial.suggest_categorical(
                    "transformer_heads", 
                    list(tuning_cfg.transformer_heads_choices)
                )
            else:
                transformer_heads = base_model_cfg.transformer_heads

            # Sample pooling transformer parameters
            if pooling == "Transformer":
                pooling_transformer_heads = trial.suggest_categorical(
                    "pooling_transformer_heads",
                    list(tuning_cfg.pooling_transformer_heads_choices)
                )
                pooling_transformer_dim_feedforward = trial.suggest_categorical(
                    "pooling_transformer_dim_feedforward",
                    list(tuning_cfg.pooling_transformer_dim_feedforward_choices)
                )
            else:
                pooling_transformer_heads = base_model_cfg.pooling_transformer_heads
                pooling_transformer_dim_feedforward = base_model_cfg.pooling_transformer_dim_feedforward

        # Clone configs
        data_cfg = DataConfig(**base_data_cfg.__dict__)
        model_cfg = ModelConfig(
            conv_type=conv_type,
            node_featurizer_type=node_featurizer_type,
            edge_featurizer_type=edge_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            formula_length=data_cfg.formula_length,
            graph_type=data_cfg.graph_type,
            dropout=dropout,
            transformer_heads=transformer_heads,
            pooling_transformer_heads=pooling_transformer_heads if not loading_from_checkpoint else base_model_cfg.pooling_transformer_heads,
            pooling_transformer_dim_feedforward=pooling_transformer_dim_feedforward if not loading_from_checkpoint else base_model_cfg.pooling_transformer_dim_feedforward
        )
        # Validate load_mode is one of the allowed values
        if load_mode is not None and load_mode not in ("from_scratch", "resume", "encoder_only", "strict"):
            raise ValueError(
                f"Invalid load_mode: {load_mode}. Must be one of: from_scratch, resume, encoder_only, strict"
            )
        validated_load_mode: Literal["from_scratch", "resume", "encoder_only", "strict"] = (
            load_mode if load_mode else "from_scratch"
        )
        
        training_cfg = TrainingConfig(
            epochs=tuning_cfg.epochs_per_trial,
            lr=lr,
            optimizer=optimizer,
            scheduler=None,
            false_negative_penalty_factor=false_neg_penalty,
            positive_threshold=positive_threshold,
            early_stop_patience=base_training_cfg.early_stop_patience,
            batch_size=batch_size,
            fbeta_beta=fbeta_beta,
            freeze_encoder=freeze_encoder,
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
            load_mode=validated_load_mode
        )

        # Ensure reproducibility per trial
        if tuning_cfg.seed is not None:
            pl.seed_everything(tuning_cfg.seed + trial.number, workers=True)

        # Update datamodule batch size (reusing same underlying data)
        dm.batch_size = training_cfg.batch_size
        # If datamodule caches loaders, re-run setup
        dm.setup()

        # Build model + class weights
        model_cfg.formula_length = data_cfg.formula_length
        model_cfg.graph_type = data_cfg.graph_type

        train_meta = dm.split_meta["train"]
        class_weight = compute_class_weight_from_meta(
            train_meta,
            false_negative_penalty=training_cfg.false_negative_penalty_factor
        )

        norm_vec = dm.featurizer_meta.get("norm_vec_formula_elements")
        max_dbe = dm.featurizer_meta.get("max_dbe_val")
        model = SimpleGNNClassifier(model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe)
        
        # Load weights from checkpoint if specified
        if checkpoint_path is not None and load_mode is not None and load_mode != "from_scratch":
            load_weights(model, str(checkpoint_path), load_mode)
        
        # Freeze encoder if requested
        if freeze_encoder:
            for param in model.encoder.parameters():
                param.requires_grad = False
        
        lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=training_cfg.batch_size)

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
            val_metrics_raw = val_results[0] if isinstance(val_results, (list, tuple)) and len(val_results) > 0 else {}
        except Exception:
            val_metrics_raw = {}

        # Extract all validation metrics from both val_results and callback_metrics
        val_metrics: Dict[str, float] = {}
        
        # Metrics to extract
        metric_keys = [
            "val/loss",
            "val/precision", 
            "val/recall",
            "val/auroc",
            "val/f1",
            val_fbeta_key,
        ]
        
        for key in metric_keys:
            # Try val_results first
            value = val_metrics_raw.get(key)
            # Fall back to callback_metrics
            if value is None:
                value = trainer.callback_metrics.get(key)
            if value is not None:
                val_metrics[key] = float(value.item()) if isinstance(value, torch.Tensor) else float(value)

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
            trial_params.update({
                "hidden_dim": hidden_dim,
                "depth": depth,
                "conv_type": conv_type,
                "pooling": pooling,
                "node_featurizer_type": node_featurizer_type,
                "edge_featurizer_type": edge_featurizer_type,
                "transformer_heads": transformer_heads,
                "pooling_transformer_heads": pooling_transformer_heads,
                "pooling_transformer_dim_feedforward": pooling_transformer_dim_feedforward,
            })
        
        checkpoint_path_str = str(trial_ckpt_cb.best_model_path) if trial_ckpt_cb.best_model_path else None
        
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
    study_logger: Any,
    dm: SpectralLightningDataModule,
    base_data_cfg: Any,
    base_model_cfg: Any,
    base_training_cfg: Any,
    tuning_cfg: Any,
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
    data_cfg = DataConfig(**base_data_cfg.__dict__)
    
    # Model config - use base or tuned values
    model_cfg = ModelConfig(
        conv_type=best_params.get("conv_type", base_model_cfg.conv_type),
        node_featurizer_type=best_params.get("node_featurizer_type", base_model_cfg.node_featurizer_type),
        edge_featurizer_type=best_params.get("edge_featurizer_type", base_model_cfg.edge_featurizer_type),
        hidden_dim=best_params.get("hidden_dim", base_model_cfg.hidden_dim),
        depth=best_params.get("depth", base_model_cfg.depth),
        pooling=best_params.get("pooling", base_model_cfg.pooling),
        formula_length=data_cfg.formula_length,
        graph_type=data_cfg.graph_type,
        dropout=best_params.get("dropout", base_model_cfg.dropout),
        transformer_heads=best_params.get("transformer_heads", base_model_cfg.transformer_heads),
        pooling_transformer_heads=best_params.get("pooling_transformer_heads", base_model_cfg.pooling_transformer_heads),
        pooling_transformer_dim_feedforward=best_params.get("pooling_transformer_dim_feedforward", base_model_cfg.pooling_transformer_dim_feedforward),
    )
    
    training_cfg = TrainingConfig(
        epochs=base_training_cfg.epochs,  # Use full epochs for test, not tuning epochs
        lr=best_params.get("lr", base_training_cfg.lr),
        optimizer=best_params.get("optimizer", base_training_cfg.optimizer),
        scheduler=None,
        false_negative_penalty_factor=best_params.get("false_negative_penalty_factor", base_training_cfg.false_negative_penalty_factor),
        positive_threshold=base_training_cfg.positive_threshold,
        early_stop_patience=base_training_cfg.early_stop_patience,
        batch_size=best_params.get("batch_size", base_training_cfg.batch_size),
        fbeta_beta=base_training_cfg.fbeta_beta,
        freeze_encoder=False,  # Don't freeze for evaluation
    )

    # Ensure datamodule has correct batch size
    dm.batch_size = training_cfg.batch_size
    dm.setup()

    # Build model
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type
    
    train_meta = dm.split_meta["train"]
    class_weight = compute_class_weight_from_meta(
        train_meta,
        false_negative_penalty=training_cfg.false_negative_penalty_factor
    )
    
    norm_vec = dm.featurizer_meta.get("norm_vec_formula_elements")
    max_dbe = dm.featurizer_meta.get("max_dbe_val")
    model = SimpleGNNClassifier(model_cfg, norm_vec_formula_elements=norm_vec, max_dbe_val=max_dbe)
    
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
    lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=training_cfg.batch_size)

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
        test_metrics = test_results[0] if isinstance(test_results, (list, tuple)) and len(test_results) > 0 else {}
        
        # Convert tensors to floats
        test_metrics_converted = {}
        for key, value in test_metrics.items():
            if value is not None:
                test_metrics_converted[key] = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
        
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
        print(f"[Tuning] Test results saved to: {study_logger.get_log_dir() / 'test_results.yaml'}")
        
    except Exception as e:
        print(f"[Tuning] Error during test evaluation: {e}")
        return


def main():
    args = parse_args()
    stage = args.stage

    # Import stage-specific config classes based on the stage
    if stage == "finetune":
        from ..configs.definitions import (
            FinetuneDataConfig as DataConfig,
            FinetuneModelConfig as ModelConfig,
            FinetuneTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 3 (finetune) config classes for tuning")
    elif stage == "head_pretrain":
        from ..configs.definitions import (
            HeadPretrainDataConfig as DataConfig,
            PretrainHeadConfig as ModelConfig,
            PretrainHeadTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 2 (head_pretrain) config classes for tuning")
    elif stage == "pretrain":
        from ..configs.definitions import (
            EncoderPretrainDataConfig as DataConfig,
            PretrainEncoderConfig as ModelConfig,
            PretrainEncoderTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 1 (pretrain) config classes for tuning")
    else:
        raise ValueError(f"Unknown stage: {stage}. Must be one of: pretrain, head_pretrain, finetune")

    data_cfg = load_yaml_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_yaml_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_yaml_to_dataclass(args.training_config, TrainingConfig)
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
        spectral_library_path=data_cfg.spectral_library_path,
        data_config=data_cfg,
        training_config=training_cfg,
        batch_size=training_cfg.batch_size,
        lmdb_dir=str(args.lmdb_dir),
    )
    dm.prepare_data()
    dm.setup()

    if tuning_cfg.seed is not None:
        pl.seed_everything(tuning_cfg.seed, workers=True)

    study = optuna.create_study(
        study_name=tuning_cfg.study_name,
        direction=tuning_cfg.direction,
        storage=tuning_cfg.storage,
        load_if_exists=bool(tuning_cfg.storage)
    )

    obj = build_objective(dm, data_cfg, model_cfg, training_cfg, tuning_cfg, study_logger, args.checkpoint_path, args.load_mode)
    study.optimize(obj, n_trials=tuning_cfg.trials, n_jobs=tuning_cfg.n_jobs)

    fbeta_metric_name = f"fbeta_{training_cfg.fbeta_beta:.1f}"
    print("\n" + "="*60)
    print("TUNING COMPLETE")
    print("="*60)
    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best params: {study.best_trial.params}")
    print(f"Best val {fbeta_metric_name}: {study.best_value:.4f}")
    print(f"Log directory: {study_logger.get_log_dir()}")
    print("="*60)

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
        trial_checkpoint_path=str(study_logger.get_log_dir() / f"trial_{study.best_trial.number}" / "best_model.ckpt")
    )
    
    if best_ckpt_path:
        print(f"[Tuning] Copied best model checkpoint to: {best_ckpt_path}")
    else:
        print(f"[Tuning] Warning: Could not find best model checkpoint for trial {study.best_trial.number}")

    # Also save legacy tuning_results.yaml for backwards compatibility
    out = {
        "best_params": study.best_trial.params,
        f"best_val_{fbeta_metric_name}": study.best_value,
        "fbeta_beta": training_cfg.fbeta_beta,
        "study_name": tuning_cfg.study_name,
        "log_dir": str(study_logger.get_log_dir()),
    }
    out_path = Path("tuning_results.yaml")
    import yaml
    with open(out_path, "w") as f:
        yaml.dump(out, f, sort_keys=False)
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