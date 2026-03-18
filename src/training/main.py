import argparse
from pathlib import Path
from dataclasses import asdict, is_dataclass, fields as dataclass_fields, MISSING as DATACLASS_MISSING, Field
from typing import get_origin, get_args, Union, Any


def validate_configs(data_cfg: Any, model_cfg: Any, training_cfg: Any):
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

    return not any_missing


def field_is_optional(f: Field) -> bool:
    """Check if a dataclass field is optional (can be None)."""
    ann = f.type
    try:
        origin = get_origin(ann)
        if origin is Union:
            args = get_args(ann)
            if type(None) in args:
                return True
    except Exception:
        pass

    if f.default is None:
        return True

    if f.default is DATACLASS_MISSING and getattr(f, "default_factory", DATACLASS_MISSING) is not DATACLASS_MISSING:
        try:
            default_val = f.default_factory()
            if default_val is None:
                return True
        except Exception:
            pass

    return False


def main():
    p = argparse.ArgumentParser(
        description="Run end-to-end training using stage-specific configs. "
                    "Supports three-stage training: pretrain, head_pretrain, finetune"
    )

    # Stage selection - REQUIRED
    p.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["pretrain", "head_pretrain", "finetune"],
        help="Training stage (required). Determines which config classes to use."
    )

    p.add_argument(
        "--lmdb-dir",
        dest="lmdb_dir",
        type=Path,
        default="data/lmdb_splits",
        help="LMDB base directory (default: data/lmdb_splits)",
    )

    p.add_argument("--data-config", type=Path, default=None, help="Path to data config YAML file")
    p.add_argument("--model-config", type=Path, default=None, help="Path to model config YAML file")
    p.add_argument("--training-config", type=Path, default=None, help="Path to training config YAML file")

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
    stage = args.stage

    # Import stage-specific config classes based on the stage
    from ..configs.definitions import load_yaml_to_dataclass

    if stage == "finetune":
        from ..configs.definitions import (
            FinetuneDataConfig as DataConfig,
            FinetuneModelConfig as ModelConfig,
            FinetuneTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 3 (finetune) config classes")
    elif stage == "head_pretrain":
        from ..configs.definitions import (
            HeadPretrainDataConfig as DataConfig,
            PretrainHeadConfig as ModelConfig,
            PretrainHeadTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 2 (head_pretrain) config classes")
    elif stage == "pretrain":
        from ..configs.definitions import (
            EncoderPretrainDataConfig as DataConfig,
            PretrainEncoderConfig as ModelConfig,
            PretrainEncoderTrainingConfig as TrainingConfig,
        )
        print(f"[config] Using Stage 1 (pretrain) config classes")
    else:
        raise ValueError(f"Unknown stage: {stage}. Must be one of: pretrain, head_pretrain, finetune")

    # Load dataclass instances with the correct types
    data_cfg = load_yaml_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_yaml_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_yaml_to_dataclass(args.training_config, TrainingConfig)

    # Apply CLI overrides to training_cfg (only if the attribute exists for this stage)
    if args.ssl_method is not None and hasattr(training_cfg, 'ssl_method'):
        setattr(training_cfg, 'ssl_method', args.ssl_method)
    if args.ssl_weight is not None and hasattr(training_cfg, 'ssl_weight'):
        setattr(training_cfg, 'ssl_weight', args.ssl_weight)
    if args.ssl_start_epoch is not None and hasattr(training_cfg, 'ssl_start_epoch'):
        setattr(training_cfg, 'ssl_start_epoch', args.ssl_start_epoch)
    if args.fingerprint_weight is not None and hasattr(training_cfg, 'fingerprint_weight'):
        setattr(training_cfg, 'fingerprint_weight', args.fingerprint_weight)
    if args.load_mode is not None:
        training_cfg.load_mode = args.load_mode

    # Stage 2 (head_pretrain) overrides (only apply if attributes exist)
    if args.head_pretrain_epochs is not None and hasattr(training_cfg, 'head_pretrain_epochs'):
        setattr(training_cfg, 'head_pretrain_epochs', args.head_pretrain_epochs)
    if args.head_pretrain_lr is not None and hasattr(training_cfg, 'head_pretrain_lr'):
        setattr(training_cfg, 'head_pretrain_lr', args.head_pretrain_lr)
    if args.head_pretrain_batch_size is not None and hasattr(training_cfg, 'head_pretrain_batch_size'):
        setattr(training_cfg, 'head_pretrain_batch_size', args.head_pretrain_batch_size)

    # Checkpoint paths (only apply if attributes exist)
    if args.checkpoint_path is not None:
        training_cfg.checkpoint_path = str(args.checkpoint_path)
    if args.encoder_checkpoint is not None and hasattr(training_cfg, 'encoder_checkpoint'):
        setattr(training_cfg, 'encoder_checkpoint', str(args.encoder_checkpoint))
    if args.head_checkpoint is not None and hasattr(training_cfg, 'head_checkpoint'):
        setattr(training_cfg, 'head_checkpoint', str(args.head_checkpoint))
    if args.freeze_encoder and hasattr(training_cfg, 'freeze_encoder'):
        setattr(training_cfg, 'freeze_encoder', True)

    # Stage 2 (head_pretrain) doesn't need spectral_library - uses source_file for SMILES
    if stage == "head_pretrain":
        spectral_library = None
    else:
        # Stage 1 (pretrain) and Stage 3 (finetune) get spectral_library from data_config
        spectral_library = Path(data_cfg.spectral_library_path)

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
            spectral_library_path=data_cfg.spectral_library_path,
            data_config=data_cfg,
            training_config=training_cfg,
            lmdb_dir=str(args.lmdb_dir),
        )
        dm.prepare_data()
        print("[run] Data generation complete. Exiting.")
        return

    from .orchestrator import run_training

    print("[run] Starting training run with the following effective configs:")
    print("  stage:", stage)
    print("  data_config:", asdict(data_cfg))
    print("  model_config:", asdict(model_cfg))
    print("  training_config:", asdict(training_cfg))
    if spectral_library:
        print("  spectral_library:", str(spectral_library))
    print("  lmdb_dir:", str(args.lmdb_dir))

    # Call the training entrypoint
    run_training(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        spectral_library=spectral_library,
        lmdb_dir=str(args.lmdb_dir),
    )


if __name__ == "__main__":
    main()
