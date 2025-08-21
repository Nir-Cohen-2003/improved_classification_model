import argparse
import json
import sys
from pathlib import Path
import optuna
import torch
import numpy as np
from ..config import DataConfig, ModelConfig, TrainingConfig
from .trainer import train_from_configs
import lightning as pl

def objective(trial, args):
    # sample hyperparameters
    lr = trial.suggest_loguniform("lr", 1e-5, 1e-2)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
    depth = trial.suggest_int("depth", 2, 5)
    dropout = trial.suggest_uniform("dropout", 0.0, 0.5)
    optimizer = trial.suggest_categorical("optimizer", ["adam", "sgd"])
    false_neg_penalty = trial.suggest_loguniform("false_negative_penalty_factor", 0.5, 5.0)
    conv_type = trial.suggest_categorical("conv_type", ["GCN", "GAT", "GIN", "Transformer"])
    pooling = trial.suggest_categorical("pooling", ["TopK", "SAG", "Transformer"])

    # Build configs (override relevant fields)
    data_cfg = DataConfig(batch_size=batch_size, formula_length=args.formula_length, graph_type=args.graph_type)
    model_cfg = ModelConfig(
        conv_type=conv_type,
        featurizer_type="onehot",
        hidden_dim=hidden_dim,
        depth=depth,
        pooling=pooling,
        formula_length=data_cfg.formula_length,
        node_feature_dim=getattr(model_cfg_defaults(), "node_feature_dim", 13),
        edge_feature_dim=getattr(model_cfg_defaults(), "edge_feature_dim", 12),
        dropout=dropout,
        graph_type=data_cfg.graph_type,
    )
    training_cfg = TrainingConfig(
        epochs=args.epochs,
        lr=lr,
        optimizer=optimizer,
        scheduler=None,
        false_negative_penalty_factor=false_neg_penalty,
    )

    # seed per trial for reproducibility
    pl.seed_everything(trial.number, workers=True)
    try:
        trainer, lit, dm = train_from_configs(
            data_cfg=data_cfg,
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            spectral_library=Path(args.spectral_library),
            pubchem=Path(args.pubchem),
            lmdb_dir=args.lmdb_dir,
        )

        # try to find ModelCheckpoint in trainer callbacks
        best_val = None
        for cb in trainer.callbacks:
            if cb.__class__.__name__ == "ModelCheckpoint":
                # best_model_score is None when checkpointing not yet set; handle safely
                best_val = cb.best_model_score
                break

        if best_val is not None:
            val_loss = float(best_val) if not isinstance(best_val, torch.Tensor) else float(best_val.item())
            return val_loss

        # fallback to trainer.callback_metrics
        m = trainer.callback_metrics.get("val/loss")
        if m is not None:
            return float(m) if not isinstance(m, torch.Tensor) else float(m.item())

    except Exception as e:
        # crashing trial -> return large loss
        print(f"Trial crashed: {e}", file=sys.stderr)
        return float("inf")

    # final fallback
    return float("inf")

def model_cfg_defaults():
    # helper to provide defaults in case config signature changes
    return ModelConfig()

def parse_args():
    p = argparse.ArgumentParser(description="Hyperparameter tuning for GNN training using Optuna")
    p.add_argument("--spectral-library", required=True, help="Path to spectral library file")
    p.add_argument("--pubchem", required=True, help="Path to pubchem data")
    p.add_argument("--lmdb-dir", default="data/lmdb_splits", help="LMDB splits directory")
    p.add_argument("--trials", type=int, default=20, help="Number of Optuna trials")
    p.add_argument("--epochs", type=int, default=10, help="Epochs per trial (make small for tuning)")
    p.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs for Optuna (1 = sequential)")
    p.add_argument("--study-name", default="gnn_tuning", help="Optuna study name")
    p.add_argument("--storage", default=None, help="Optuna storage URL (e.g. sqlite:///example.db)")
    p.add_argument("--direction", choices=["minimize", "maximize"], default="minimize")
    p.add_argument("--formula-length", type=int, default=6)
    p.add_argument("--graph-type", choices=["undirected_tree", "anti_directed_tree"], default="undirected_tree")
    return p.parse_args()

def main():
    args = parse_args()

    if args.storage:
        study = optuna.create_study(study_name=args.study_name, storage=args.storage, load_if_exists=True, direction=args.direction)
    else:
        study = optuna.create_study(study_name=args.study_name, direction=args.direction)

    func = lambda trial: objective(trial, args)
    study.optimize(func, n_trials=args.trials, n_jobs=args.n_jos if hasattr(args, "n_jos") else args.n_jobs)

    print("Best trial:")
    print(study.best_trial.params)
    print("Best value:", study.best_value)

    out = {
        "best_params": study.best_trial.params,
        "best_value": study.best_value,
    }
    out_path = repo_root / "tuning_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results to {out_path}")

if __name__ == "__main__":
    main()