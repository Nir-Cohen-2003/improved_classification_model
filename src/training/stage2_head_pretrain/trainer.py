"""
Trainer for Stage 2: Head Pretrain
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

from ...config import DataConfig, ModelConfig, TrainingConfig
from ..callbacks import EpochMetricsLogger, FinalMetricsWriter
from ..base import compute_class_weight_from_labels
from .models import SimpleHeadClassifier
from .datamodule import EmbeddingDataModule
from .module import HeadPretrainLitModule


def train_head_pretrain(
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
    embedding_file: Optional[Path] = None,
    **kwargs
) -> Tuple[pl.Trainer, HeadPretrainLitModule, EmbeddingDataModule]:
    """
    Stage 2: Train classification head on external molecular embeddings.
    
    Unlike Stage 1 and 3, this does NOT use spectral data or the Stage 1 model.
    Instead, it uses precomputed embeddings from external models (ChemBERTa, 
    MolFormer, fingerprints, etc.) to train a classifier head. This enables
    training on millions of molecules, not just those with mass spectra.
    
    This is the second stage of the three-stage training pipeline:
    1. Pretrain: Train encoder on spectral data (Stage 1)
    2. Head Pretrain: Train classifier head on molecular embeddings (Stage 2) <- This function
    3. Finetune: Fine-tune full model on spectral → classes (Stage 3)
    
    Args:
        data_cfg: Data configuration (minimal - not used for spectral processing)
        model_cfg: Model configuration (only head_num_layers, dropout, etc. used)
        training_cfg: Training configuration with head_pretrain_* parameters
        embedding_file: Path to parquet file with embeddings and labels
        **kwargs: Additional arguments passed to EmbeddingDataModule
        
    Returns:
        Tuple of (trainer, lit_module, datamodule)
    """
    if training_cfg.stage != "head_pretrain":
        raise ValueError(
            f"train_head_pretrain() called with stage='{training_cfg.stage}', "
            f"but expected stage='head_pretrain'"
        )
    
    # 1. Setup embedding datamodule
    # No spectral_library needed - embeddings are standalone
    dm = EmbeddingDataModule(
        data_config=data_cfg,
        training_config=training_cfg,
        embedding_file=embedding_file or training_cfg.head_pretrain_embedding_file,
        batch_size=training_cfg.head_pretrain_batch_size,
        **kwargs
    )
    dm.prepare_data()
    dm.setup()
    
    # 2. Build model: SimpleHeadClassifier
    model = SimpleHeadClassifier(
        input_dim=dm.embedding_dim,
        output_dim=dm.num_classes,
        config=model_cfg,
    )
    
    print(f"[train_head_pretrain] Training head with {dm.num_molecules} molecules")
    print(f"[train_head_pretrain] Embedding dimension: {dm.embedding_dim}")
    print(f"[train_head_pretrain] Output classes: {dm.num_classes}")
    
    # 3. Compute class weights from label distribution
    class_weight = compute_class_weight_from_labels(
        dm._labels, 
        false_negative_penalty=training_cfg.false_negative_penalty_factor
    )
    
    # 4. Determine if multilabel
    is_multilabel = training_cfg.train_annotation == "all_classes"
    if is_multilabel:
        from ...data.mol_annotation import FLAT_CLASSES
        flat_classes = FLAT_CLASSES
        target_classes = training_cfg.target_classes or FLAT_CLASSES
    else:
        flat_classes = None
        target_classes = None
    
    # 5. Create lit module
    lit = HeadPretrainLitModule(
        model=model,
        training_config=training_cfg,
        class_weight=class_weight,
        is_multilabel=is_multilabel,
        flat_classes=flat_classes,
        target_classes=target_classes,
    )
    
    # 6. Setup callbacks and logger
    logger = CSVLogger(save_dir="logs", name="gnn_head_pretrain")
    ckpt_dir = Path(logger.log_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configs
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
    
    monitor_metric = f"val/{training_cfg.fbeta_beta:.1f}"
    monitor_mode = "max"
    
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
    
    # 7. Train - simple tensor data, no PyTorch Geometric
    trainer = pl.Trainer(
        max_epochs=training_cfg.head_pretrain_epochs,
        callbacks=callbacks,
        accelerator="auto",
        devices="auto",
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    
    trainer.fit(lit, datamodule=dm)
    
    # 8. Test
    ckpt_cb = callbacks[0]  # ModelCheckpoint is first callback
    if ckpt_cb.best_model_path:
        print(
            f"[train_head_pretrain] Testing with best model at {ckpt_cb.best_model_path}"
        )
        trainer.test(lit, datamodule=dm, ckpt_path=ckpt_cb.best_model_path)
    else:
        print(
            "[train_head_pretrain] No best checkpoint recorded; testing with current weights."
        )
        trainer.test(lit, datamodule=dm)
    
    return trainer, lit, dm
