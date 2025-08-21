import argparse
import json
import sys
from pathlib import Path
from dataclasses import asdict, is_dataclass
from .config import DataConfig, ModelConfig, TrainingConfig
from .training.trainer import train_from_configs


def load_json_to_dataclass(path: Path, cls):
    """
    Load a JSON object and apply keys to a dataclass instance.
    Only sets keys that already exist on the dataclass.
    """
    if path is None:
        return cls()
    data = json.loads(path.read_text())
    inst = cls()
    if not is_dataclass(inst):
        raise RuntimeError(f"{cls} is not a dataclass")
    for k, v in data.items():
        if hasattr(inst, k):
            setattr(inst, k, v)
        else:
            print(f"[warning] Unknown field in {path}: '{k}' (ignoring)")
    return inst


def validate_configs(data_cfg: DataConfig, model_cfg: ModelConfig, training_cfg: TrainingConfig):
    """
    Check for obviously missing/None required fields and report them.
    This does not attempt exhaustive validation of semantics.
    """
    missing = {"data": [], "model": [], "training": []}

    for f in ("formula_length", "graph_type", "batch_size"):
        if not hasattr(data_cfg, f) or getattr(data_cfg, f) is None:
            missing["data"].append(f)

    for f in (
        "formula_length",
        "node_feature_dim",
        "edge_feature_dim",
        "featurizer_type",
        "use_node_featurizer",
        "use_edge_featurizer",
        "conv_type",
        "hidden_dim",
        "depth",
        "pooling",
        "dropout",
        "graph_type",
    ):
        if not hasattr(model_cfg, f) or getattr(model_cfg, f) is None:
            missing["model"].append(f)

    for f in ("epochs", "lr", "optimizer"):
        if not hasattr(training_cfg, f) or getattr(training_cfg, f) is None:
            missing["training"].append(f)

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
        required=True,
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

    args = p.parse_args()

    # Load dataclass instances. If JSON paths provided, white-list keys will be applied.
    data_cfg = load_json_to_dataclass(args.data_config, DataConfig)
    model_cfg = load_json_to_dataclass(args.model_config, ModelConfig)
    training_cfg = load_json_to_dataclass(args.training_config, TrainingConfig)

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