"""
Trainer for Stage 1: Pretrain
"""

from pathlib import Path
from typing import Tuple, Optional

import torch
import lightning as pl
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import CSVLogger

from ...configs.definitions import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
)
from ...data.lightning_spectral_datamodule import SpectralLightningDataModule
from ...model.stage1_model import SpectralFingerprintRegressor
from ..callbacks import EpochMetricsLogger, FinalMetricsWriter
from ..weights import load_weights
from .module import Stage1LitModule


def train_pretrain(
    data_cfg: EncoderPretrainDataConfig,
    model_cfg: PretrainEncoderConfig,
    training_cfg: PretrainEncoderTrainingConfig,
    lmdb_dir: str = "data/lmdb_splits",
) -> Tuple[pl.Trainer, Stage1LitModule, SpectralLightningDataModule]:
    """
    Stage 1: Pretrain encoder on spectra → fingerprints/embeddings.
    
    This is the first stage of the three-stage training pipeline:
    1. Pretrain: Train encoder on spectral data to predict fingerprints or embeddings
    2. Head Pretrain: Train classifier head on molecular embeddings (Stage 2)
    3. Finetune: Fine-tune full model on classification task (Stage 3)
    
    Args:
        data_cfg: Data configuration (includes spectral_library_path)
        model_cfg: Model configuration
        training_cfg: Training configuration (stage must be "pretrain")
        lmdb_dir: Directory for LMDB cache
        
    Returns:
        Tuple of (trainer, lit_module, datamodule)
    """
    if training_cfg.stage != "pretrain":
        raise ValueError(
            f"train_pretrain() called with stage='{training_cfg.stage}', "
            f"but expected stage='pretrain'"
        )
    
    # Ensure model has fields expected by model builder
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type
    
    # Automatically determine if we need molecule-exclusive batches (only for Barlow Twins pretraining)
    use_exclusive_batches = training_cfg.ssl_method == "barlow_twins"
    if use_exclusive_batches:
        print(
            f"[train_pretrain] Using molecule-exclusive batches for Barlow Twins pretraining"
        )
    
    # Extract metadata using the new method without doing full setup yet
    meta_info = SpectralLightningDataModule.get_metadata(
        spectral_library_path=data_cfg.spectral_library_path,
        data_config=data_cfg,
        training_config=training_cfg,
        lmdb_dir=lmdb_dir,
    )
    
    # Featurizer meta -> model
    meta = meta_info["featurizer_meta"]
    norm_vec = meta.get("norm_vec_formula_elements")
    max_dbe = meta.get("max_dbe_val")
    
    # Determine output dimension
    if training_cfg.train_annotation == "fingerprint":
        fp_dim = 2048  # default
        if data_cfg.fingerprint_params:
            fp_dim = getattr(data_cfg.fingerprint_params, "n_bits", 2048)
            if getattr(data_cfg.fingerprint_params, "fingerprint_type", "") == "maccs":
                fp_dim = 167
        output_dim = fp_dim
    elif training_cfg.train_annotation in [
        "chemberta-v1", "chemberta-v2", "chemberta-v3", 
        "molformer", "cddd", "chemformer"
    ]:
        from ...data.mol_annotation import EMBEDDING_MODELS
        output_dim = EMBEDDING_MODELS[training_cfg.train_annotation]
    else:
        output_dim = model_cfg.head_output_dim
    
    print(f"[train_pretrain] Output dimension for pretraining: {output_dim}")
    
    # Build model: SpectralFingerprintRegressor
    model = SpectralFingerprintRegressor(
        config=model_cfg,
        norm_vec_formula_elements=norm_vec,
        max_dbe_val=max_dbe,
        fingerprint_dim=output_dim,
        projection_dim=model_cfg.projection_dim,
        use_projection_head=training_cfg.use_ssl,
        apply_sigmoid=(training_cfg.train_annotation == "fingerprint"),
    )
    
    # Load weights if requested (for Stage 1 pretraining)
    if (
        training_cfg.load_mode != "from_scratch"
        and training_cfg.load_mode != "resume"
    ):
        if not training_cfg.checkpoint_path:
            raise ValueError(
                f"load_mode='{training_cfg.load_mode}' requires checkpoint_path but none was provided. "
                f"checkpoint_path={training_cfg.checkpoint_path}"
            )
        # For Stage 1, only encoder loading makes sense
        if training_cfg.load_mode in ["encoder_only", "strict"]:
            load_weights(
                model, training_cfg.checkpoint_path, training_cfg.load_mode
            )
        else:
            raise ValueError(
                f"load_mode='{training_cfg.load_mode}' is not supported for Stage 1 (pretrain). "
                f"Stage 1 only supports: 'from_scratch', 'resume', 'encoder_only', 'strict'. "
                f"Use 'encoder_only' to load encoder weights from a previous pretraining checkpoint."
            )
    
    # Create lit module
    lit = Stage1LitModule(
        model_config=model_cfg,
        training_config=training_cfg,
        data_config=data_cfg,
        norm_vec_formula_elements=norm_vec,
        max_dbe_val=max_dbe,
        fingerprint_dim=output_dim,
        model=model,
    )
    
    # Create logger and checkpoint directory
    logger = CSVLogger(save_dir="logs", name="gnn_pretrain")
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save bounds + configs BEFORE training
    target_bounds_path = ckpt_dir / "bounds_meta.yaml"
    if not target_bounds_path.exists():
        import yaml
        from dataclasses import asdict
        with open(target_bounds_path, "w") as fh:
            yaml.dump(meta_info["bounds"], fh, sort_keys=False)
    
    configs_path = ckpt_dir / "configs_used.yaml"
    cfg_payload = {
        "data_config": asdict(data_cfg),
        "model_config": asdict(model_cfg),
        "training_config": asdict(training_cfg),
    }
    if not configs_path.exists():
        import yaml
        with open(configs_path, "w") as fh:
            yaml.dump(cfg_payload, fh, sort_keys=False)
    
    # Callbacks
    monitor_metric = "val/loss_fp"
    monitor_mode = "min"
    
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor=monitor_metric,
        mode=monitor_mode,
        save_top_k=1,
        filename="best_model",
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    early_stop_cb = EarlyStopping(
        monitor=monitor_metric,
        patience=training_cfg.early_stop_patience,
        mode=monitor_mode,
        min_delta=training_cfg.min_delta,
        verbose=True,
    )
    epoch_metrics_cb = EpochMetricsLogger()
    final_metrics_cb = FinalMetricsWriter()
    
    # Handle Resume logic
    ckpt_path = None
    max_epochs = training_cfg.epochs
    if training_cfg.load_mode == "resume" and training_cfg.checkpoint_path:
        load_weights(lit.model, training_cfg.checkpoint_path, mode="finetuned_full")
        print(
            f"[train_pretrain] Loaded weights from {training_cfg.checkpoint_path}"
        )
        print(
            f"[train_pretrain] Starting fresh training for {training_cfg.epochs} epochs based on current config"
        )
    
    # Setup datamodule
    dm = SpectralLightningDataModule(
        spectral_library_path=data_cfg.spectral_library_path,
        data_config=data_cfg,
        training_config=training_cfg,
        batch_size=training_cfg.batch_size,
        lmdb_dir=lmdb_dir,
        barlow_exclusive_batches=use_exclusive_batches,
    )
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[ckpt_cb, lr_cb, early_stop_cb, epoch_metrics_cb, final_metrics_cb],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    
    # Train
    trainer.fit(lit, datamodule=dm, ckpt_path=ckpt_path)
    
    # Test with best model
    if ckpt_cb.best_model_path:
        print(
            f"[train_pretrain] Testing with best model at {ckpt_cb.best_model_path}"
        )
        trainer.test(lit, datamodule=dm, ckpt_path=ckpt_cb.best_model_path)
    else:
        print(
            "[train_pretrain] No best checkpoint recorded; testing with current weights."
        )
        trainer.test(lit, datamodule=dm)
    
    return trainer, lit, dm
