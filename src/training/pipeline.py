import argparse
from pathlib import Path
from typing import Optional, Literal
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from lightning.pytorch.loggers import CSVLogger

from ..config import DataConfig, ModelConfig, TrainingConfig, PhaseConfig, load_dataclass_yaml
from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
from ..model.simple_gnn import SimpleGNNClassifier
from .trainer import GNNLitModule, compute_class_weight_from_meta


def run_training_phase(
    model: SimpleGNNClassifier,
    phase_name: str,
    data_module: SpectralLightningDataModule,
    phase_config: PhaseConfig,
    global_training_config: TrainingConfig,
    prediction_head: str,
    logger: CSVLogger,
):
    # Merge global training hyperparams with phase-specific overrides
    merged = TrainingConfig(**{**global_training_config.to_dict(), **phase_config.to_dict()})

    # Compute class weights if classification
    class_weight = None
    if prediction_head == "classification":
        train_meta = data_module.split_meta.get("train", {})
        class_weight = compute_class_weight_from_meta(
            train_meta, false_negative_penalty=merged.false_negative_penalty_factor
        )

    lit = GNNLitModule(model, merged, class_weight=class_weight, batch_size=data_module.batch_size, prediction_head=prediction_head)

    # Trainer per phase
    ckpt_dir = Path(logger.log_dir) / phase_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir), monitor="val/loss", mode="min", save_top_k=1, filename="best_model"
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")
    early_stop_cb = EarlyStopping(
        monitor="val/f3" if prediction_head == "classification" else "val/loss",
        patience=global_training_config.early_stop_patience,
        mode="max" if prediction_head == "classification" else "min",
        min_delta=0.001,
        verbose=True,
    )

    trainer = pl.Trainer(
        max_epochs=phase_config.epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[ckpt_cb, lr_cb, early_stop_cb],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )
    trainer.fit(lit, datamodule=data_module)
    return trainer, lit


def run_training_pipeline(
    spectral_library: Path,
    pubchem: Optional[Path],
    lmdb_dir: Path,
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    training_cfg: TrainingConfig,
):
    # Build a persistent logger for the entire pipeline
    logger = CSVLogger(save_dir="logs", name="gnn_pipeline")

    # Prepare model once using featurizer metadata from a quick datamodule setup on first phase
    def make_dm(mode: Literal["fingerprint","classify_all","classify_bounded","classify_fragment_match"], dc: DataConfig) -> SpectralLightningDataModule:
        return SpectralLightningDataModule(
            spectral_library_path=spectral_library,
            pubchem_path=pubchem,
            data_config=dc,
            data_preparation_mode=mode,
            batch_size=dc.batch_size,
            lmdb_dir=str(lmdb_dir),
        )

    # Decide enabled phases
    phases = []
    if training_cfg.run_phase1_fingerprint:
        phases.append(("phase1_fingerprint", "fingerprint", training_cfg.phase1_config))
    if training_cfg.run_phase2_classify_all:
        phases.append(("phase2_classify_all", "classify_all", training_cfg.phase2_config))
    if training_cfg.run_phase3_classify_bounded:
        phases.append(("phase3_classify_bounded", "classify_bounded", training_cfg.phase3_config))
    if training_cfg.run_phase4_classify_fragment_match:
        phases.append(("phase4_classify_fragment_match", "classify_fragment_match", training_cfg.phase4_config))

    assert phases, "No phases enabled in TrainingConfig"

    model = None
    for phase_name, mode, phase_cfg in phases:
        # Set annotation per phase without hardcoding class names beyond request
        local_dc = DataConfig(**data_cfg.to_dict())
        if mode == "fingerprint":
            local_dc.mol_annotation = "fingerprint"
        else:
            # keep whatever class label the user chose (e.g., amphetamine or future classes)
            pass

        dm = make_dm("fingerprint" if mode == "fingerprint" else mode, local_dc)
        dm.prepare_data()
        dm.setup()

        # Build model once with featurizer metadata from first prepared dm
        if model is None:
            meta = dm.featurizer_meta
            norm_vec = meta.get("norm_vec_formula_elements")
            max_dbe = meta.get("max_dbe_val")
            # helper to get fingerprint output dimension safely
            def _fp_dim(dc: DataConfig) -> int:
                fp = getattr(dc, "fingerprint_params", None)
                nb = getattr(fp, "nBits", None)
                if nb is None:
                    nb = getattr(fp, "n_bits", None)
                try:
                    return int(nb) if nb is not None else 1024
                except Exception:
                    return 1024
            model = SimpleGNNClassifier(
                model_cfg,
                norm_vec_formula_elements=norm_vec,
                max_dbe_val=max_dbe,
                prediction_head="fingerprint" if mode == "fingerprint" else "classification",
                fingerprint_output_dim=_fp_dim(local_dc),
            )
        else:
            # Switch head if needed
            if mode == "fingerprint":
                fp_dim = _fp_dim(local_dc)
                model.prediction_head = "fingerprint"
                model.reset_output_head(fp_dim)
            else:
                model.prediction_head = "classification"
                model.reset_output_head(2)

        pred_head = "fingerprint" if mode == "fingerprint" else "classification"
        run_training_phase(model, phase_name, dm, phase_cfg, training_cfg, pred_head, logger)


def main(argv=None):
    p = argparse.ArgumentParser(description="Run multi-phase training pipeline")
    p.add_argument("--spectral-library", dest="spectral_library", type=Path, required=True)
    p.add_argument("--pubchem", dest="pubchem", type=Path, required=False)
    p.add_argument("--lmdb-dir", dest="lmdb_dir", type=Path, required=True)
    p.add_argument("--data-config", dest="data_config", type=Path, default=None)
    p.add_argument("--model-config", dest="model_config", type=Path, default=None)
    p.add_argument("--training-config", dest="training_config", type=Path, default=None)
    args = p.parse_args(argv)

    data_cfg = load_dataclass_yaml(DataConfig, str(args.data_config)) if args.data_config else DataConfig()
    model_cfg = load_dataclass_yaml(ModelConfig, str(args.model_config)) if args.model_config else ModelConfig()
    training_cfg = load_dataclass_yaml(TrainingConfig, str(args.training_config)) if args.training_config else TrainingConfig()

    run_training_pipeline(
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=args.lmdb_dir,
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
    )


if __name__ == "__main__":
    main()
