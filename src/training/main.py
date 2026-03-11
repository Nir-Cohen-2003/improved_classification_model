import argparse
from pathlib import Path
from dataclasses import asdict, is_dataclass, fields as dataclass_fields, MISSING as DATACLASS_MISSING, Field
from typing import get_origin, get_args, Union
from ..config import DataConfig, ModelConfig, TrainingConfig, load_yaml_to_dataclass
from .trainer import train_from_configs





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
    p = argparse.ArgumentParser(description="Run end-to-end training using dataclasses in src/config.py")

    # Changed: make these required named arguments instead of positional args
    p.add_argument(
        "--spectral-library",
        dest="spectral_library",
        type=Path,
        required=True,
        help="Path to spectral library parquet file",
    )
    p.add_argument(
        "--lmdb-dir",
        dest="lmdb_dir",
        type=Path,
        required=True,
        help="LMDB base directory (no defaults set here)",
    )

    p.add_argument("--data-config", type=Path, default=None, help="Optional JSON file to override DataConfig fields")
    p.add_argument("--model-config", type=Path, default=None, help="Optional JSON file to override ModelConfig fields")
    p.add_argument("--training-config", type=Path, default=None, help="Optional JSON file to override TrainingConfig fields")
    
    # CLI Overrides for flexible Stage 1 configuration
    p.add_argument("--stage", type=str, default=None, help="Override stage (pretrain/finetune)")
    p.add_argument("--ssl-method", type=str, default=None, help="Override SSL method (barlow_twins/contrastive)")
    p.add_argument("--ssl-weight", type=float, default=None, help="Override SSL weight")
    p.add_argument("--ssl-start-epoch", type=int, default=None, help="Override SSL start epoch")
    p.add_argument("--fingerprint-weight", type=float, default=None, help="Override fingerprint loss weight")
    p.add_argument("--checkpoint-path", type=Path, default=None, help="Optional checkpoint path for resume/transfer")
    p.add_argument("--load-mode", type=str, default=None, help="Load mode: from_scratch/resume/encoder_only/strict")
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

    # Only apply checkpoint_path from CLI if NOT resuming (resume uses config file path)
    if args.checkpoint_path is not None and training_cfg.load_mode != "resume":
        training_cfg.checkpoint_path = str(args.checkpoint_path)

    # trainer.train_from_configs expects model_cfg.formula_length to be set (it copies from data_cfg if missing),
    # but we still perform a basic validation and print any missing fields.
    # Note: we do not set any defaults here — defaults belong in config.py dataclasses.
    
    if args.generate_data_only:
        # For data generation, we only care about DataConfig
        if not is_dataclass(data_cfg):
             raise RuntimeError(f"{data_cfg} is not a dataclass instance")
        # Check required fields in data_cfg manually or via a partial validate_configs
        valid = True # simplified for now
    else:
        valid = validate_configs(data_cfg, model_cfg, training_cfg)
        
    if not valid:
        print("[error] Abort: please fix missing configuration fields before running.")
        raise SystemExit(2)

    if args.generate_data_only:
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
    print("  data_config:", asdict(data_cfg))
    print("  model_config:", asdict(model_cfg))
    print("  training_config:", asdict(training_cfg))
    print("  spectral_library:", str(args.spectral_library))
    print("  lmdb_dir:", str(args.lmdb_dir))

    # Call the training entrypoint. This will:
    #  - prepare data (build LMDBs)
    #  - setup datamodule
    #  - build the model and LightningModule
    #  - run trainer.fit and trainer.test
    train_from_configs(
        data_cfg,
        model_cfg,
        training_cfg,
        spectral_library=args.spectral_library,
        lmdb_dir=str(args.lmdb_dir),
    )


if __name__ == "__main__":
    main()
