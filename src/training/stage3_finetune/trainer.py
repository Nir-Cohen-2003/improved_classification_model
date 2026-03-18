"""
Trainer for Stage 3: Finetune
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
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
)
from ...data.lightning_spectral_datamodule import SpectralLightningDataModule
from ...model.simple_gnn import SimpleGNNClassifier
from ..callbacks import EpochMetricsLogger, FinalMetricsWriter
from ..weights import load_weights, verify_compatibility
from .module import GNNLitModule


def train_finetune(
    data_cfg: FinetuneDataConfig,
    model_cfg: FinetuneModelConfig,
    training_cfg: FinetuneTrainingConfig,
    lmdb_dir: str = "data/lmdb_splits",
) -> Tuple[pl.Trainer, GNNLitModule, SpectralLightningDataModule]:
    """
    Stage 3: Fine-tune full model on classification task.
    
    Can load encoder from Stage 1, head from Stage 2, or both.
    This is the final stage of the three-stage training pipeline:
    1. Pretrain: Train encoder on spectral data (Stage 1)
    2. Head Pretrain: Train classifier head on molecular embeddings (Stage 2)
    3. Finetune: Fine-tune complete model (Stage 3) <- This function
    
    Args:
        data_cfg: Data configuration (includes spectral_library_path)
        model_cfg: Model configuration
        training_cfg: Training configuration (stage must be "finetune")
        lmdb_dir: Directory for LMDB cache
        
    Returns:
        Tuple of (trainer, lit_module, datamodule)
    """
    if training_cfg.stage != "finetune":
        raise ValueError(
            f"train_finetune() called with stage='{training_cfg.stage}', "
            f"but expected stage='finetune'"
        )
    
    # Ensure model has fields expected by model builder
    model_cfg.formula_length = data_cfg.formula_length
    model_cfg.graph_type = data_cfg.graph_type
    
    # Extract metadata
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
    if training_cfg.train_annotation == "all_classes":
        from ...data.mol_annotation import FLAT_CLASSES
        model_cfg.head_output_dim = len(FLAT_CLASSES)
    elif training_cfg.train_annotation.startswith("class_") or training_cfg.train_annotation == "class":
        model_cfg.head_output_dim = 2
    else:
        model_cfg.head_output_dim = 2

    # 1. Setup datamodule
    dm = SpectralLightningDataModule(
        spectral_library_path=data_cfg.spectral_library_path,
        data_config=data_cfg,
        training_config=training_cfg,
        batch_size=training_cfg.batch_size,
        lmdb_dir=lmdb_dir,
    )
    
    # 2. Build model: SimpleGNNClassifier
    model = SimpleGNNClassifier(
        config=model_cfg,
        norm_vec_formula_elements=norm_vec,
        max_dbe_val=max_dbe,
    )
    
    # 3. Load weights based on configuration
    encoder_loaded = False
    head_loaded = False
    
    # Load encoder from Stage 1 checkpoint
    if training_cfg.encoder_checkpoint:
        print(f"[train_finetune] Loading encoder from {training_cfg.encoder_checkpoint}")
        load_weights(
            model,
            training_cfg.encoder_checkpoint,
            mode="encoder_only"
        )
        encoder_loaded = True
    
    # Load head from Stage 2 checkpoint
    if training_cfg.head_checkpoint:
        print(f"[train_finetune] Loading head from {training_cfg.head_checkpoint}")
        # Load only classifier weights
        checkpoint = torch.load(training_cfg.head_checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", {})
        
        # Filter for classifier weights
        classifier_dict = {
            k.replace("model.classifier.", "classifier."): v 
            for k, v in state_dict.items() 
            if k.startswith("model.classifier.")
        }
        
        if classifier_dict:
            model.classifier.load_state_dict(classifier_dict, strict=False)
            head_loaded = True
            print(f"[train_finetune] Loaded {len(classifier_dict)} classifier parameters")
        else:
            print(f"[train_finetune] Warning: No classifier parameters found in checkpoint")
    
    # If both loaded, verify compatibility
    if encoder_loaded and head_loaded:
        encoder_out_dim = model.encoder.output_dim
        head_in_dim = model.classifier[0].in_features if hasattr(model.classifier, '__getitem__') else model.classifier.in_features
        verify_compatibility(encoder_out_dim, head_in_dim)
    
    # 4. Freeze encoder if requested
    if training_cfg.freeze_encoder:
        if not encoder_loaded:
            raise ValueError(
                f"freeze_encoder=True requires encoder_checkpoint to be provided. "
                f"encoder_checkpoint={training_cfg.encoder_checkpoint}"
            )
        print("[train_finetune] Freezing encoder parameters")
        for param in model.encoder.parameters():
            param.requires_grad = False
    
    # 5. Compute class weights
    train_meta = meta_info["train_meta"]
    
    if training_cfg.train_annotation == "all_classes":
        print(
            "[train_finetune] Multilabel task detected. Bypassing multiclass weight computation."
        )
        from ...data.mol_annotation import FLAT_CLASSES
        
        if training_cfg.false_negative_penalty_factor != 1.0:
            class_weight = torch.full(
                (len(FLAT_CLASSES),),
                float(training_cfg.false_negative_penalty_factor),
            )
            print(
                f"[train_finetune] Using fixed false_negative_penalty_factor={training_cfg.false_negative_penalty_factor} for all classes."
            )
        else:
            class_weight = None
    else:
        from ..weights import compute_class_weight_from_meta
        class_weight = compute_class_weight_from_meta(
            train_meta,
            false_negative_penalty=training_cfg.false_negative_penalty_factor,
        )
        print(
            "[train_finetune] Using class weights computed from datamodule metadata (train split)."
        )
    
    # 6. Create lit module
    if training_cfg.train_annotation == "all_classes":
        from ...data.mol_annotation import FLAT_CLASSES
        target_classes = (
            training_cfg.target_classes
            if training_cfg.target_classes
            else FLAT_CLASSES
        )
        lit = GNNLitModule(
            model=model,
            training_config=training_cfg,
            class_weight=class_weight,
            batch_size=training_cfg.batch_size,
            target_classes=target_classes,
            flat_classes=FLAT_CLASSES,
        )
    else:
        lit = GNNLitModule(
            model=model,
            training_config=training_cfg,
            class_weight=class_weight,
            batch_size=training_cfg.batch_size,
        )
    
    # 7. Setup callbacks and logger
    logger = CSVLogger(save_dir="logs", name="gnn_finetune")
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save bounds + configs BEFORE training
    target_bounds_path = ckpt_dir / "bounds_meta.yaml"
    if not target_bounds_path.exists():
        import yaml
        with open(target_bounds_path, "w") as fh:
            yaml.dump(meta_info["bounds"], fh, sort_keys=False)
    
    configs_path = ckpt_dir / "configs_used.yaml"
    if not configs_path.exists():
        import yaml
        from dataclasses import asdict
        cfg_payload = {
            "data_config": asdict(data_cfg),
            "model_config": asdict(model_cfg),
            "training_config": asdict(training_cfg),
        }
        with open(configs_path, "w") as fh:
            yaml.dump(cfg_payload, fh, sort_keys=False)
    
    # Use the configured F-beta metric for model selection
    fbeta_metric_name = f"fbeta_{training_cfg.fbeta_beta:.1f}"
    monitor_metric = f"val/{fbeta_metric_name}"
    monitor_mode = "max"
    print(
        f"[train_finetune] Model selection metric: {monitor_metric} (mode: {monitor_mode})"
    )
    
    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            monitor=monitor_metric,
            mode=monitor_mode,
            save_top_k=1,
            filename="best_model",
        ),
        EarlyStopping(
            monitor=monitor_metric,
            patience=training_cfg.early_stop_patience,
            mode=monitor_mode,
            min_delta=training_cfg.min_delta,
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        EpochMetricsLogger(),
        FinalMetricsWriter(),
    ]
    
    # Handle Resume logic
    ckpt_path = None
    max_epochs = training_cfg.epochs
    if training_cfg.load_mode == "resume" and training_cfg.checkpoint_path:
        from ..weights import load_weights
        load_weights(lit.model, training_cfg.checkpoint_path, mode="finetuned_full")
        print(
            f"[train_finetune] Loaded weights from {training_cfg.checkpoint_path}"
        )
        print(
            f"[train_finetune] Starting fresh training for {training_cfg.epochs} epochs based on current config"
        )
    
    # 8. Train
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator="auto",
        devices="auto",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    
    trainer.fit(lit, datamodule=dm, ckpt_path=ckpt_path)
    
    # 9. Test
    ckpt_cb = callbacks[0]  # ModelCheckpoint is first callback
    if ckpt_cb.best_model_path:
        print(
            f"[train_finetune] Testing with best model at {ckpt_cb.best_model_path}"
        )
        trainer.test(lit, datamodule=dm, ckpt_path=ckpt_cb.best_model_path)
    else:
        print(
            "[train_finetune] No best checkpoint recorded; testing with current weights."
        )
        trainer.test(lit, datamodule=dm)
    
    return trainer, lit, dm
