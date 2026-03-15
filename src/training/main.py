import argparse
from pathlib import Path
from dataclasses import asdict, is_dataclass, fields as dataclass_fields, MISSING as DATACLASS_MISSING, Field
from typing import get_origin, get_args, Union
from ..config import DataConfig, ModelConfig, TrainingConfig, load_yaml_to_dataclass
from .orchestrator import run_training





def validate_configs(data_cfg: DataConfig, model_cfg: ModelConfig, training_cfg: TrainingConfig):
    """
    Dynamically validate dataclass-based configs.

    For each dataclass field:
      - If the field's value is None and the field is NOT marked optional
        (via typing.Optional / Union[..., None] OR has a default of None OR its
        default_factory returns None), report it as missing.

    This avoids hardcoding field names and adapts to changes in the config dataclasses.
    """
    missing = {"data": [], "model": [], "training": []}



    for name, cfg in (("data", data_cfg), ("model", model_cfg), ("training", training_cfg)):
        if not is_dataclass(cfg):
            raise RuntimeError(f"{cfg} is not a dataclass instance")
        for f in dataclass_fields(cfg):
            val = getattr(cfg, f.name, None)
            if val is None and not field_is_optional(f):
                missing[name].append(f.name)

    any_missing = any(len(v) for v in missing.values())
    if any_missing:
        print("[config validation] Missing or None configuration fields detected:")
        if missing["data"]:
            print("  data config: " + ", ".join(missing["data"]))
        if missing["model"]:
            print("  model config: " + ", ".join(missing["model"]))
        if missing["training"]:
            print("  training config: " + ", ".join(missing["training"]))
        print("Please provide these values in the appropriate dataclass or JSON config file.")
    else:
        print("[config validation] All required fields present (basic check).")

    # return boolean indicating if any missing
    return not any_missing

def field_is_optional(f:Field) -> bool:
    # Check type annotation for Optional[...] or Union[..., None]
    ann = f.type
    try:
        origin = get_origin(ann)
        if origin is Union:
            args = get_args(ann)
            if type(None) in args:
                return True
    except Exception:
        # If introspection fails, continue checking defaults
        pass

    # If the declared default is explicitly None, treat as optional
    if f.default is None:
        return True

    # If there's a default_factory, attempt to call it to see if it yields None.
    if f.default is DATACLASS_MISSING and getattr(f, "default_factory", DATACLASS_MISSING) is not DATACLASS_MISSING:
        try:
            default_val = f.default_factory()
            if default_val is None:
                return True
        except Exception:
            # If calling the factory fails, assume it's not optional
            pass

    return False

def main():
    p = argparse.ArgumentParser(
        description="Run end-to-end training using dataclasses in src/config.py. "
                    "Supports three-stage training: pretrain, head_pretrain, finetune"
    )

    # Data paths - spectral_library is optional for Stage 2 (head_pretrain)
    p.add_argument(
        "--spectral-library",
        dest="spectral_library",
        type=Path,
        default=None,
        help="Path to spectral library parquet file (required for Stage 1 & 3)",
    )
    p.add_argument(
        "--embedding-file",
        dest="embedding_file",
        type=Path,
        default=None,
        help="Path to embedding parquet file (required for Stage 2 head_pretrain)",
    )
    p.add_argument(
        "--lmdb-dir",
        dest="lmdb_dir",
        type=Path,
        default="data/lmdb_splits",
        help="LMDB base directory (default: data/lmdb_splits)",
    )

    p.add_argument("--data-config", type=Path, default=None, help="Optional YAML file to override DataConfig fields")
    p.add_argument("--model-config", type=Path, default=None, help="Optional YAML file to override ModelConfig fields")
    p.add_argument("--training-config", type=Path, default=None, help="Optional YAML file to override TrainingConfig fields")
    
    # Stage selection and overrides
    p.add_argument("--stage", type=str, default=None, help="Override stage (pretrain/head_pretrain/finetune)")
    
    # CLI Overrides for flexible Stage 1 (pretrain) configuration
    p.add_argument("--ssl-method", type=str, default=None, help="Override SSL method (barlow_twins/contrastive)")
    p.add_argument("--ssl-weight", type=float, default=None, help="Override SSL weight")
    p.add_argument("--ssl-start-epoch", type=int, default=None, help="Override SSL start epoch")
    p.add_argument("--fingerprint-weight", type=float, default=None, help="Override fingerprint loss weight")
    
    # CLI Overrides for Stage 2 (head_pretrain) configuration
    p.add_argument("--head-pretrain-epochs", type=int, default=None, help="Override head pretrain epochs")
    p.add_argument("--head-pretrain-lr", type=float, default=None, help="Override head pretrain learning rate")
    p.add_argument("--head-pretrain-batch-size", type=int, default=None, help="Override head pretrain batch size")
    
    # Checkpoint loading options
    p.add_argument("--checkpoint-path", type=Path, default=None, help="Optional checkpoint path for resume/transfer")
    p.add_argument("--encoder-checkpoint", type=Path, default=None, help="Path to Stage 1 encoder checkpoint (for Stage 3)")
    p.add_argument("--head-checkpoint", type=Path, default=None, help="Path to Stage 2 head checkpoint (for Stage 3)")
    p.add_argument("--load-mode", type=str, default=None, help="Load mode: from_scratch/resume/encoder_only/strict/finetuned_encoder/finetuned_full")
    p.add_argument("--freeze-encoder", action="store_true", help="Freeze encoder during finetuning (requires --encoder-checkpoint)")
    
    p.add_argument("--generate-data-only", action="store_true", help="Only run data preparation (generate LMDBs) then exit")

    args = p.parse_args()

    # Load dataclass instances. If JSON paths provided, white-list keys will be applied.
    data_cfg = load_yaml_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_yaml_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_yaml_to_dataclass(args.training_config, TrainingConfig)

    # Apply CLI overrides to training_cfg
    if args.stage is not None:
        training_cfg.stage = args.stage
    if args.ssl_method is not None:
        training_cfg.ssl_method = args.ssl_method
    if args.ssl_weight is not None:
        training_cfg.ssl_weight = args.ssl_weight
    if args.ssl_start_epoch is not None:
        training_cfg.ssl_start_epoch = args.ssl_start_epoch
    if args.fingerprint_weight is not None:
        training_cfg.fingerprint_weight = args.fingerprint_weight
    if args.load_mode is not None:
        training_cfg.load_mode = args.load_mode
    
    # Stage 2 (head_pretrain) overrides
    if args.head_pretrain_epochs is not None:
        training_cfg.head_pretrain_epochs = args.head_pretrain_epochs
    if args.head_pretrain_lr is not None:
        training_cfg.head_pretrain_lr = args.head_pretrain_lr
    if args.head_pretrain_batch_size is not None:
        training_cfg.head_pretrain_batch_size = args.head_pretrain_batch_size
    
    # Checkpoint paths
    if args.checkpoint_path is not None:
        training_cfg.checkpoint_path = str(args.checkpoint_path)
    if args.encoder_checkpoint is not None:
        training_cfg.encoder_checkpoint = str(args.encoder_checkpoint)
    if args.head_checkpoint is not None:
        training_cfg.head_checkpoint = str(args.head_checkpoint)
    if args.freeze_encoder:
        training_cfg.freeze_encoder = True

    # Validate based on stage
    stage = training_cfg.stage
    
    # Stage 2 (head_pretrain) doesn't need spectral_library
    if stage == "head_pretrain":
        if args.embedding_file is None and training_cfg.head_pretrain_embedding_file is None:
            print("[error] Stage 2 (head_pretrain) requires --embedding-file or head_pretrain_embedding_file in config")
            raise SystemExit(2)
        if args.embedding_file is not None:
            embedding_file = args.embedding_file
        else:
            embedding_file = Path(training_cfg.head_pretrain_embedding_file)
        spectral_library = None
    else:
        # Stage 1 (pretrain) and Stage 3 (finetune) need spectral_library
        if args.spectral_library is None:
            print(f"[error] Stage '{stage}' requires --spectral-library")
            raise SystemExit(2)
        spectral_library = args.spectral_library
        embedding_file = None
    
    if args.generate_data_only:
        # For data generation, we only care about DataConfig
        if not is_dataclass(data_cfg):
             raise RuntimeError(f"{data_cfg} is not a dataclass instance")
        valid = True
    else:
        valid = validate_configs(data_cfg, model_cfg, training_cfg)
        
    if not valid:
        print("[error] Abort: please fix missing configuration fields before running.")
        raise SystemExit(2)

    if args.generate_data_only:
        if stage == "head_pretrain":
            print("[run] Data generation not applicable for Stage 2 (head_pretrain). Exiting.")
            return
        print("[run] Starting data generation only.")
        from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
        dm = SpectralLightningDataModule(
            spectral_library_path=args.spectral_library,
            data_config=data_cfg,
            training_config=training_cfg,
            lmdb_dir=str(args.lmdb_dir),
        )
        dm.prepare_data()
        print("[run] Data generation complete. Exiting.")
        return

    print("[run] Starting training run with the following effective configs:")
    print("  stage:", stage)
    print("  data_config:", asdict(data_cfg))
    print("  model_config:", asdict(model_cfg))
    print("  training_config:", asdict(training_cfg))
    if spectral_library:
        print("  spectral_library:", str(spectral_library))
    if embedding_file:
        print("  embedding_file:", str(embedding_file))
    print("  lmdb_dir:", str(args.lmdb_dir))

    # Call the training entrypoint. This will:
    #  - prepare data (build LMDBs or load embeddings)
    #  - setup datamodule
    #  - build the model and LightningModule
    #  - run trainer.fit and trainer.test
    run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        spectral_library=spectral_library,
        embedding_file=embedding_file,
        lmdb_dir=str(args.lmdb_dir),
    )


if __name__ == "__main__":
    main()
