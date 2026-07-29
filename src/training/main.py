import argparse
import logging
import warnings
from pathlib import Path
from dataclasses import asdict, is_dataclass, fields as dataclass_fields, MISSING as DATACLASS_MISSING, Field
from typing import get_origin, get_args, Union

logger = logging.getLogger(__name__)

from ..configs import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    HeadPretrainDataConfig,
    PretrainHeadConfig,
    PretrainHeadTrainingConfig,
    ReverseAblationConfig,
    load_yaml_to_dataclass,
)
from ..configs.validation import validate_config_compatibility
from .trainer import train_from_configs


def validate_configs(data_cfg, model_cfg, training_cfg, stage: str, ensemble_config=None):
    """
    Dynamically validate dataclass-based configs.

    For each dataclass field:
      - If the field's value is None and the field is NOT marked optional
        (via typing.Optional / Union[..., None] OR has a default of None OR its
        default_factory returns None), report it as missing.

    This avoids hardcoding field names and adapts to changes in the config dataclasses.
    """
    # Ensemble stages use a single-stage config — validate separately and
    # skip the three-config missing-field checks.
    if stage in ("ensemble", "pretrained_encoder_ensemble"):
        if ensemble_config is not None and stage == "ensemble":
            try:
                from src.configs.validation import validate_ensemble_config

                validate_ensemble_config(ensemble_config)
            except ImportError:
                pass
        print(f"[config validation] Single-stage config validated for stage '{stage}'.")
        return True

    missing = {"data": [], "model": [], "training": []}

    for name, cfg in (("data", data_cfg), ("model", model_cfg), ("training", training_cfg)):
        if not is_dataclass(cfg):
            raise RuntimeError(f"{cfg} is not a dataclass instance")
        for f in dataclass_fields(cfg):
            val = vars(cfg)[f.name]
            if val is None and not field_is_optional(f):
                missing[name].append(f.name)

    any_missing = any(len(v) for v in missing.values())
    if any_missing:
        print(f"[config validation] Missing or None configuration fields detected for stage '{stage}':")
        if missing["data"]:
            print("  data config: " + ", ".join(missing["data"]))
        if missing["model"]:
            print("  model config: " + ", ".join(missing["model"]))
        if missing["training"]:
            print("  training config: " + ", ".join(missing["training"]))
        print("Please provide these values in the appropriate dataclass or YAML config file.")
    else:
        print(f"[config validation] All required fields present for stage '{stage}' (basic check).")

    # return boolean indicating if any missing
    return not any_missing


def field_is_optional(f: Field) -> bool:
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
    if f.default is DATACLASS_MISSING:
        default_factory = f.default_factory
        if default_factory is not DATACLASS_MISSING and callable(default_factory):
            try:
                default_val = default_factory()
                if default_val is None:
                    return True
            except Exception:
                # If calling the factory fails, assume it's not optional
                pass

    return False


def detect_config_format(path: Path) -> str:
    """Detect whether a config file is YAML or JSON based on extension."""
    if path.suffix.lower() in ['.yaml', '.yml']:
        return 'yaml'
    elif path.suffix.lower() == '.json':
        return 'json'
    else:
        # Try to read and detect
        try:
            content = path.read_text().strip()
            if content.startswith('{'):
                return 'json'
            else:
                return 'yaml'
        except Exception:
            return 'yaml'  # Default to YAML


def load_config_with_fallback(path: Path | None, cls):
    """Load config from YAML file."""
    if path is None:
        return cls()
    return load_yaml_to_dataclass(path, cls)


def main():
    p = argparse.ArgumentParser(
        description="Run end-to-end training using stage-specific YAML configs",
        epilog="""
Examples:
  # Stage 1: Pretrain encoder
  python -m src.training.main --stage pretrain \\
      --data-config configs/pretrain_encoder/data.yaml \\
      --model-config configs/pretrain_encoder/model.yaml \\
      --training-config configs/pretrain_encoder/training.yaml

  # Stage 3: Finetune from encoder checkpoint
  python -m src.training.main --stage finetune \\
      --data-config configs/finetune/data.yaml \\
      --model-config configs/finetune/model.yaml \\
      --training-config configs/finetune/training_from_encoder.yaml
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Required arguments
    p.add_argument(
        "--stage",
        type=str,
        required=True,
    choices=["pretrain", "head_pretrain", "finetune", "reverse_ablation", "ensemble", "pretrained_encoder_ensemble"],
    help="Training stage: pretrain (encoder), head_pretrain (head), finetune, ensemble (legacy Stage C), or pretrained_encoder_ensemble (Stage D)"
    )
    
    # Config file paths (YAML format) — required for non-ensemble stages
    p.add_argument("--data-config", type=Path, default=None,
                   help="Path to data config YAML file (required except for ensemble)")
    p.add_argument("--model-config", type=Path, default=None,
                   help="Path to model config YAML file (required except for ensemble)")
    p.add_argument("--training-config", type=Path, default=None,
                   help="Path to training config YAML file (required except for ensemble)")
    
    # Ensemble stage config (replaces the three stage-specific configs above)
    p.add_argument("--config", type=Path, default=None,
                   help="Path to ensemble config YAML file (ensemble stage only)")

    # Pretraining may still use this legacy source argument. Stage 3
    # finetuning always reads spectral_library_path from FinetuneDataConfig.
    p.add_argument("--spectral-library", type=Path, default=None,
                   help="Legacy source path for pretraining only; Stage 3 finetuning uses data_config.spectral_library_path")
    p.add_argument("--lmdb-dir", type=Path, default=None,
                   help="LMDB base directory (overrides config)")
    
    # Legacy arguments (deprecated)
    p.add_argument("--pubchem", type=Path, default=None,
                   help="[DEPRECATED] Path to pubchem parquet file")

    # CLI Overrides for flexible configuration
    p.add_argument("--ssl-method", type=str, default=None, 
                   help="Override SSL method (barlow_twins/contrastive)")
    p.add_argument("--ssl-weight", type=float, default=None, 
                   help="Override SSL weight")
    p.add_argument("--ssl-start-epoch", type=int, default=None, 
                   help="Override SSL start epoch")
    p.add_argument("--checkpoint-path", type=Path, default=None, 
                   help="Optional checkpoint path for resume/transfer")
    p.add_argument("--load-mode", type=str, default=None, 
                   help="Load mode: from_scratch/resume/encoder_only/strict/encoder_and_head/finetuned_encoder/finetuned_full")
    p.add_argument("--encoder-checkpoint-dir", type=str, default=None,
                   help="Path to encoder checkpoint directory (for finetune)")
    p.add_argument("--head-checkpoint-dir", type=str, default=None,
                   help="Path to head checkpoint directory (for finetune)")
    p.add_argument("--generate-data-only", action="store_true",
                   help="Only generate data, do not train")
    
    # Fold-isolated training overrides (for Stage D cross-validation subprocess)
    p.add_argument("--fold-id", type=int, default=None,
                   help="Fold index for fold-isolated training (0-based, Stage D CV only)")
    p.add_argument("--output-dir-override", type=str, default=None,
                   help="Override output directory for fold-isolated training")
    p.add_argument("--checkpoint-path-override", type=str, default=None,
                   help="Override checkpoint path for fold-local init (Stage D CV)")

    # Stage 2 specific arguments
    group_stage2 = p.add_argument_group("Stage 2: Head Pretraining")
    group_stage2.add_argument(
        "--source-file",
        type=str,
        help="Path to SMILES file (CSV or Parquet) for Stage 2"
    )
    group_stage2.add_argument(
        "--embedding-type",
        type=str,
        choices=[
            "fingerprint",
            "chemberta-v1", "chemberta-v2", "chemberta-v3",
            "cddd", "chemformer", "molformer"
        ],
        help="Type of embedding to use for Stage 2"
    )
    group_stage2.add_argument(
        "--cache-dir",
        type=str,
        help="Directory to cache embeddings for Stage 2"
    )

    args = p.parse_args()

    # Single-stage config placeholders.
    ensemble_config = None
    reverse_config = None

    # Load appropriate config classes based on stage
    if args.stage == "pretrain":
        if args.data_config is None or args.model_config is None or args.training_config is None:
            raise ValueError("--data-config, --model-config, --training-config are required for pretrain stage")
        data_cfg = load_config_with_fallback(
            args.data_config, EncoderPretrainDataConfig
        )
        model_cfg = load_config_with_fallback(
            args.model_config, PretrainEncoderConfig
        )
        training_cfg = load_config_with_fallback(
            args.training_config, PretrainEncoderTrainingConfig
        )
        
        # Override CLI args for pretrain stage
        if args.ssl_method is not None:
            training_cfg.ssl_method = args.ssl_method
        if args.ssl_weight is not None:
            training_cfg.ssl_weight = args.ssl_weight
        if args.ssl_start_epoch is not None:
            training_cfg.ssl_start_epoch = args.ssl_start_epoch
            
    elif args.stage == "head_pretrain":
        if args.data_config is None or args.model_config is None or args.training_config is None:
            raise ValueError("--data-config, --model-config, --training-config are required for head_pretrain stage")
        data_cfg = load_config_with_fallback(
            args.data_config, HeadPretrainDataConfig
        )
        model_cfg = load_config_with_fallback(
            args.model_config, PretrainHeadConfig
        )
        training_cfg = load_config_with_fallback(
            args.training_config, PretrainHeadTrainingConfig
        )
        
        # Override CLI args for head_pretrain stage
        if args.source_file is not None:
            data_cfg.source_file = args.source_file
        if args.embedding_type is not None:
            model_cfg.embedding_type = args.embedding_type
        if args.cache_dir is not None:
            data_cfg.cache_dir = args.cache_dir
        if args.load_mode is not None:
            training_cfg.load_mode = args.load_mode
            
    elif args.stage == "finetune":
        if args.data_config is None or args.model_config is None or args.training_config is None:
            raise ValueError("--data-config, --model-config, --training-config are required for finetune stage")
        data_cfg = load_config_with_fallback(
            args.data_config, FinetuneDataConfig
        )
        model_cfg = load_config_with_fallback(
            args.model_config, FinetuneModelConfig
        )
        training_cfg = load_config_with_fallback(
            args.training_config, FinetuneTrainingConfig
        )
        
        if args.spectral_library is not None:
            raise ValueError(
                "Stage 3 finetuning does not accept --spectral-library. "
                "Set data_config.spectral_library_path in the FinetuneDataConfig."
            )

        # Override CLI args for finetune stage
        if args.load_mode is not None:
            training_cfg.load_mode = args.load_mode
        if args.encoder_checkpoint_dir is not None:
            model_cfg.encoder_checkpoint_dir = args.encoder_checkpoint_dir
        if args.head_checkpoint_dir is not None:
            model_cfg.head_checkpoint_dir = args.head_checkpoint_dir

    elif args.stage == "reverse_ablation":
        if args.config is None:
            raise ValueError("--config is required for reverse_ablation stage")
        reverse_config = load_yaml_to_dataclass(args.config, ReverseAblationConfig, strict=True)
        data_cfg = model_cfg = training_cfg = None

    elif args.stage == "ensemble":
        from ..configs import EnsembleStageConfig

        if args.config is None:
            raise ValueError("--config is required for ensemble stage")
        ensemble_config = load_config_with_fallback(args.config, EnsembleStageConfig)
        logger.warning(
            "[DEPRECATED] Stage C ensemble (stage='ensemble') is deprecated. "
            "Use stage='pretrained_encoder_ensemble' for the new gated ensemble."
        )
        data_cfg = model_cfg = training_cfg = None

    elif args.stage == "pretrained_encoder_ensemble":
        if args.config is None:
            raise ValueError("--config is required for pretrained_encoder_ensemble stage")
        from ..configs import PretrainedEncoderEnsembleConfig
        ensemble_config = load_yaml_to_dataclass(
            args.config, PretrainedEncoderEnsembleConfig, strict=True,
        )
        data_cfg = model_cfg = training_cfg = None

    else:
        raise ValueError(f"Unknown stage: {args.stage}")

    # Encoder-owned finetune fields are validated after checkpoint resolution
    # in train_from_configs; architecture-free checkpoint-backed YAML must be
    # accepted by this CLI boundary.
    # Common CLI overrides (not applicable to ensemble stages)
    if args.stage not in ("ensemble", "pretrained_encoder_ensemble", "reverse_ablation"):
        assert data_cfg is not None and training_cfg is not None  # type: narrow
        if args.checkpoint_path is not None:
            # Only set checkpoint_path if load_mode is not resume or if explicitly provided
            if training_cfg.load_mode != "resume":
                training_cfg.checkpoint_path = str(args.checkpoint_path)

        # Fold-indexed overrides for Stage D CV subprocess
        if args.fold_id is not None:
            training_cfg.fold_id = args.fold_id
        if args.output_dir_override is not None:
            training_cfg.output_dir_override = str(args.output_dir_override)
        if args.checkpoint_path_override is not None:
            training_cfg.checkpoint_path_override = str(args.checkpoint_path_override)

        # Keep the configured spectral-library source immutable; Stage 3 uses
        # only data_cfg.spectral_library_path.
        if args.lmdb_dir is not None:
            data_cfg.lmdb_dir = str(args.lmdb_dir)

    # Validate configs
    valid = True if args.stage == "reverse_ablation" else validate_configs(
        data_cfg, model_cfg, training_cfg, args.stage,
        ensemble_config=ensemble_config if args.stage in ("ensemble", "pretrained_encoder_ensemble") else None,
    )
    if not valid:
        print("[error] Abort: please fix missing configuration fields before running.")
        raise SystemExit(2)

    print(f"[run] Starting training run for stage: {args.stage}")
    if args.stage == "reverse_ablation":
        assert reverse_config is not None
        print("  reverse_ablation_config:", asdict(reverse_config))
    elif args.stage not in ("ensemble", "pretrained_encoder_ensemble"):
        assert data_cfg is not None and model_cfg is not None and training_cfg is not None
        print("  data_config:", asdict(data_cfg))
        print("  model_config:", asdict(model_cfg))
        print("  training_config:", asdict(training_cfg))

    # Call the training entrypoint
    # Stage 2 (head_pretrain) doesn't require spectral_library
    if args.stage == "head_pretrain":
        assert data_cfg is not None and model_cfg is not None and training_cfg is not None  # type: narrow
        train_from_configs(
            data_cfg,
            model_cfg,
            training_cfg,
            stage=args.stage,
            spectral_library=None,
            lmdb_dir=None,
            pubchem=None,
            generate_data_only=args.generate_data_only,
            ensemble_config=ensemble_config,
        )
    elif args.stage == "reverse_ablation":
        train_from_configs(
            None, None, None,  # type: ignore[arg-type]
            stage=args.stage, reverse_config=reverse_config,
        )
    elif args.stage in ("ensemble", "pretrained_encoder_ensemble"):
        # For ensemble stages, data/model/training configs are None;
        # train_from_configs handles dispatching.
        train_from_configs(
            data_cfg,  # type: ignore[arg-type]  # intentionally None
            model_cfg,  # type: ignore[arg-type]
            training_cfg,  # type: ignore[arg-type]
            stage=args.stage,
            ensemble_config=ensemble_config,
        )
    else:
        assert data_cfg is not None and model_cfg is not None and training_cfg is not None  # type: narrow
        train_from_configs(
            data_cfg,
            model_cfg,
            training_cfg,
            stage=args.stage,
            spectral_library=(args.spectral_library if args.stage == "pretrain" else None),
            lmdb_dir=str(args.lmdb_dir) if args.lmdb_dir else None,
            pubchem=args.pubchem,
            generate_data_only=args.generate_data_only,
            ensemble_config=ensemble_config,
        )


if __name__ == "__main__":
    main()
