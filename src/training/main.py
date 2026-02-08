import argparse
import json
import sys
from pathlib import Path
from dataclasses import asdict, is_dataclass, fields as dataclass_fields, MISSING as DATACLASS_MISSING, Field
from typing import get_origin, get_args, Union
from ..config import DataConfig, ModelConfig, TrainingConfig
from .trainer import train_from_configs


def load_json_to_dataclass(path: Path, cls):
    """
    Load a JSON object and apply keys to a dataclass instance.
    Only sets keys that already exist on the dataclass.
    
    Handles both flat JSON and nested JSON where the config is under a key 
    matching the dataclass name (e.g. DataConfig -> data_config).
    """
    if path is None:
        return cls()
    
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"[error] Failed to read config file {path}: {e}")
        return cls()

    # Check for nested config structure
    # Map class to expected key in the JSON file
    key_map = {
        DataConfig: "data_config",
        ModelConfig: "model_config",
        TrainingConfig: "training_config"
    }
    
    if cls in key_map and key_map[cls] in data:
        # If we find the specific section, use that sub-dictionary
        print(f"[config] Loading {cls.__name__} from section '{key_map[cls]}' in {path}")
        data = data[key_map[cls]]
    
    inst = cls()
    if not is_dataclass(inst):
        raise RuntimeError(f"{cls} is not a dataclass")
    
    for k, v in data.items():
        if hasattr(inst, k):
            setattr(inst, k, v)
        else:
            # Only warn if we are looking at the relevant section or a flat file
            # If we are loading DataConfig but the file contains "model_config" (and we are at top level),
            # we shouldn't warn about "model_config" being unknown field of DataConfig.
            # But here 'data' is either the sub-dict or the whole dict.
            # If it's the whole dict and contains sibling configs, this warning is annoying.
            # We can silence it for known sibling keys.
            known_siblings = {"data_config", "model_config", "training_config"}
            if k not in known_siblings:
                print(f"[warning] Unknown field in {path} for {cls.__name__}: '{k}' (ignoring)")
            
    return inst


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
        "--pubchem",
        dest="pubchem",
        type=Path,
        required=False,
        help="Path to pubchem parquet file",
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

    args = p.parse_args()

    # Load dataclass instances. If JSON paths provided, white-list keys will be applied.
    data_cfg = load_json_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_json_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_json_to_dataclass(args.training_config, TrainingConfig)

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
    if args.checkpoint_path is not None:
        training_cfg.checkpoint_path = str(args.checkpoint_path)
    if args.load_mode is not None:
        training_cfg.load_mode = args.load_mode

    # trainer.train_from_configs expects model_cfg.formula_length to be set (it copies from data_cfg if missing),
    # but we still perform a basic validation and print any missing fields.
    # Note: we do not set any defaults here — defaults belong in config.py dataclasses.
    valid = validate_configs(data_cfg, model_cfg, training_cfg)
    if not valid:
        print("[error] Abort: please fix missing configuration fields before running.")
        raise SystemExit(2)

    print("[run] Starting training run with the following effective configs:")
    print("  data_config:", asdict(data_cfg))
    print("  model_config:", asdict(model_cfg))
    print("  training_config:", asdict(training_cfg))
    print("  spectral_library:", str(args.spectral_library))
    print("  pubchem:", str(args.pubchem))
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
        pubchem=args.pubchem,
        lmdb_dir=str(args.lmdb_dir),
    )


if __name__ == "__main__":
    main()
