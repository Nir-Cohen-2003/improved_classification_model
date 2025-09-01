import argparse
import json
from pathlib import Path
import optuna
import torch
import lightning as pl
from ..config import DataConfig, ModelConfig, TrainingConfig, TuningConfig
from .trainer import compute_class_weight_from_meta, GNNLitModule
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import SimpleGNNClassifier

def load_json_to_dataclass(path: Path | None, cls):
    if path is None:
        return cls()
    data = json.loads(Path(path).read_text())
    inst = cls()
    for k, v in data.items():
        if hasattr(inst, k):
            setattr(inst, k, v)
    return inst

def parse_args():
    p = argparse.ArgumentParser(description="Hyperparameter tuning (maximize val f3)")
    p.add_argument("--spectral-library", dest="spectral_library", type=Path, required=True)
    p.add_argument("--pubchem", dest="pubchem", type=Path, required=True)
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, required=True)
    p.add_argument("--data-config", type=Path, default=None)
    p.add_argument("--model-config", type=Path, default=None)
    p.add_argument("--training-config", type=Path, default=None)
    p.add_argument("--tuning-config", type=Path, default=None)
    return p.parse_args()

def build_objective(dm: SpectralLightningDataModule,
                    base_data_cfg: DataConfig,
                    base_model_cfg: ModelConfig,
                    base_training_cfg: TrainingConfig,
                    tuning_cfg: TuningConfig):

    def objective(trial: optuna.Trial):
        # Sample hyperparameters
        lr = trial.suggest_float("lr", tuning_cfg.lr_min, tuning_cfg.lr_max, log=True)
        hidden_dim = trial.suggest_categorical("hidden_dim", list(tuning_cfg.hidden_dim_choices))
        depth = trial.suggest_int("depth", tuning_cfg.depth_min, tuning_cfg.depth_max)
        dropout = trial.suggest_float("dropout", tuning_cfg.dropout_min, tuning_cfg.dropout_max)
        optimizer = trial.suggest_categorical("optimizer", list(tuning_cfg.optimizer_choices))
        conv_type = trial.suggest_categorical("conv_type", list(tuning_cfg.conv_type_choices))
        pooling = trial.suggest_categorical("pooling", list(tuning_cfg.pooling_choices))
        batch_size = trial.suggest_categorical("batch_size", list(tuning_cfg.batch_size_choices))
        false_neg_penalty = trial.suggest_float("false_negative_penalty_factor",
                                                tuning_cfg.false_neg_penalty_min,
                                                tuning_cfg.false_neg_penalty_max, log=True)

        # Handle legacy single featurizer list
        if getattr(tuning_cfg, "node_featurizer_type_choices", None):
            node_featurizer_type = trial.suggest_categorical(
                "node_featurizer_type",
                list(tuning_cfg.node_featurizer_type_choices)
            )
        else:
            node_featurizer_type = trial.suggest_categorical(
                "node_featurizer_type",
                list(getattr(tuning_cfg, "featurizer_type_choices", ["pos-cos"]))
            )

        if getattr(tuning_cfg, "edge_featurizer_type_choices", None):
            edge_featurizer_type = trial.suggest_categorical(
                "edge_featurizer_type",
                list(tuning_cfg.edge_featurizer_type_choices)
            )
        else:
            edge_featurizer_type = "none"

        positive_threshold = base_training_cfg.positive_threshold

        # Clone configs
        data_cfg = DataConfig(**{**base_data_cfg.__dict__, "batch_size": batch_size})
        model_cfg = ModelConfig(
            conv_type=conv_type,
            node_featurizer_type=node_featurizer_type,
            edge_featurizer_type=edge_featurizer_type,
            hidden_dim=hidden_dim,
            depth=depth,
            pooling=pooling,
            formula_length=data_cfg.formula_length,
            graph_type=data_cfg.graph_type,
            dropout=dropout
        )
        training_cfg = TrainingConfig(
            epochs=tuning_cfg.epochs_per_trial,
            lr=lr,
            optimizer=optimizer,
            scheduler=None,
            false_negative_penalty_factor=false_neg_penalty,
            positive_threshold=positive_threshold,
            early_stop_patience=base_training_cfg.early_stop_patience
        )

        # Ensure reproducibility per trial
        if tuning_cfg.seed is not None:
            pl.seed_everything(tuning_cfg.seed + trial.number, workers=True)

        # Update datamodule batch size (reusing same underlying data)
        dm.batch_size = data_cfg.batch_size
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
        lit = GNNLitModule(model, training_cfg, class_weight=class_weight, batch_size=data_cfg.batch_size)

        # Trainer (no need for checkpointing during tuning; keeps speed)
        trainer = pl.Trainer(
            max_epochs=training_cfg.epochs,
            accelerator="auto",
            devices="auto",
            enable_progress_bar=False,
            logger=False
        )
        trainer.fit(lit, datamodule=dm)

        # Ensure validation was run and get validation metrics (explicit validate is more reliable)
        try:
            val_results = trainer.validate(lit, datamodule=dm, verbose=False)
            val_metrics = val_results[0] if isinstance(val_results, (list, tuple)) and len(val_results) > 0 else {}
        except Exception:
            val_metrics = {}

        # Try common metric keys, then fall back to callback_metrics
        metric = None
        for k in ("val/f3", "val_f3", "f3"):
            if k in val_metrics:
                metric = val_metrics[k]
                break
        if metric is None:
            metric = trainer.callback_metrics.get("val/f3") or trainer.callback_metrics.get("val_f3") or trainer.callback_metrics.get("f3")

        if metric is None:
            return float("-inf")
        return float(metric.item()) if isinstance(metric, torch.Tensor) else float(metric)

    return objective

def main():
    args = parse_args()

    data_cfg = load_json_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_json_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_json_to_dataclass(args.training_config, TrainingConfig)
    tuning_cfg = load_json_to_dataclass(args.tuning_config, TuningConfig)

    # Build datamodule once
    dm = SpectralLightningDataModule(
        spectral_library_path=args.spectral_library,
        pubchem_path=args.pubchem,
        data_config=data_cfg,
        batch_size=data_cfg.batch_size,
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

    obj = build_objective(dm, data_cfg, model_cfg, training_cfg, tuning_cfg)
    study.optimize(obj, n_trials=tuning_cfg.trials, n_jobs=tuning_cfg.n_jobs)

    print("Best trial params:", study.best_trial.params)
    print("Best val f3:", study.best_value)

    out = {
        "best_params": study.best_trial.params,
        "best_val_f3": study.best_value,
        "study_name": tuning_cfg.study_name
    }
    out_path = Path("tuning_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved results to {out_path}")

if __name__ == "__main__":
    main()