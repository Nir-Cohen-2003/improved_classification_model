import argparse
import sys
import json
from pathlib import Path
from dataclasses import asdict, fields as dataclass_fields
from typing import Optional, Dict, Any, Literal, cast

from lightning.pytorch.callbacks import ModelCheckpoint

from .configs import (
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    load_yaml_to_dataclass,
)
from .configs.validation import validate_config_compatibility
from .training.trainer import train_from_configs

def load_config_from_yaml(path: Path, cls):
    """Load config from YAML file using the standard loader."""
    return load_yaml_to_dataclass(path, cls)

def run_stage(
    stage_name: str,
    data_config_path: Path,
    model_config_path: Path,
    training_config_path: Path,
    spectral_library: Path,
    pubchem: Path,
    lmdb_dir: Path,
    checkpoint_path: Optional[str] = None,
    load_mode: Optional[Literal["from_scratch", "resume", "encoder_only", "strict"]] = None,
    override_training_args: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Runs a single training stage and returns the path to the best checkpoint.
    """
    print(f"\n{'='*80}")
    print(f"Running Stage: {stage_name}")
    print(f"{'='*80}")

    # Load Configs from YAML
    data_cfg = load_config_from_yaml(data_config_path, FinetuneDataConfig)
    model_cfg = load_config_from_yaml(model_config_path, FinetuneModelConfig)
    training_cfg = load_config_from_yaml(training_config_path, FinetuneTrainingConfig)

    # Cross-config validation for collision energy flags
    validate_config_compatibility(data_cfg, model_cfg)

    # Apply Overrides
    if load_mode is not None:
        training_cfg.load_mode = load_mode

    # Only apply checkpoint_path from CLI if NOT resuming (resume uses config file path)
    if checkpoint_path and training_cfg.load_mode != "resume":
        training_cfg.checkpoint_path = checkpoint_path

    if override_training_args:
        valid_fields = {f.name for f in dataclass_fields(training_cfg)}
        for k, v in override_training_args.items():
            if k in valid_fields:
                setattr(training_cfg, k, v)
                print(f"  [Override] training_config.{k} = {v}")

    # Run Training
    stage = "pretrain" if "stage1" in stage_name.lower() else "finetune"
    trainer_result: Any = train_from_configs(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        stage=stage,
        spectral_library=spectral_library,
        pubchem=pubchem,
        lmdb_dir=str(lmdb_dir)
    )
    trainer: Any = trainer_result[0]

    # Return Best Model Path
    if trainer is None:
        raise RuntimeError(
            f"train_from_configs returned None for trainer. "
            f"This usually happens when training was not actually executed "
            f"(e.g. generate_data_only=True). stage={stage}, stage_name={stage_name}"
        )
    checkpoint_callback_obj = trainer.checkpoint_callback
    if checkpoint_callback_obj is None:
        raise RuntimeError(
            f"Trainer checkpoint_callback is None. "
            f"This usually happens when ModelCheckpoint callback was not configured. "
            f"Please ensure checkpointing is enabled in the training configuration."
        )
    checkpoint_callback = cast(ModelCheckpoint, checkpoint_callback_obj)
    best_model_path = checkpoint_callback.best_model_path
    if not best_model_path:
        raise RuntimeError(
            f"No best model path found in checkpoint_callback. "
            f"This may happen if training was interrupted before any checkpoint was saved."
        )
    print(f"\n[Stage: {stage_name}] Complete. Best model: {best_model_path}")
    return best_model_path

def main():
    p = argparse.ArgumentParser(description="Run High-Level Multi-Stage Pipeline")
    p.add_argument("--spectral-library", type=Path, required=True)
    p.add_argument("--pubchem", type=Path, required=True)
    p.add_argument("--lmdb-dir", type=Path, default=Path("data/lmdb_pipeline"))
    p.add_argument("--configs-dir", type=Path, default=Path("configs"), help="Directory containing config files")
    p.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "stage2_only"],
        help="Pipeline mode: full (stage1 -> stage2) or stage2_only (from scratch)",
    )
    p.add_argument("--stage1-dir", type=Path, default=None, help="Optional override for stage1 config directory")
    p.add_argument("--stage2-dir", type=Path, default=None, help="Optional override for stage2 config directory")
    p.add_argument("--stage1-training", type=str, default="training.yaml", help="Stage1 training config filename")
    p.add_argument(
        "--stage2-training",
        type=str,
        default=None,
        help="Stage2 training config filename (defaults based on mode)",
    )
    p.add_argument("--stage1-dir", type=Path, default=None, help="Optional override for stage1 config directory (default: configs/pretrain_encoder)")
    p.add_argument("--stage2-dir", type=Path, default=None, help="Optional override for stage2 config directory (default: configs/finetune)")

    args = p.parse_args()

    configs_dir = args.configs_dir
    if not configs_dir.exists():
        print(f"Configs directory {configs_dir} not found. Please create it and add config files.")
        return

    stage1_dir = args.stage1_dir or (configs_dir / "pretrain_encoder")
    stage2_dir = args.stage2_dir or (configs_dir / "finetune")

    if not stage1_dir.exists():
        print(f"Stage1 configs directory {stage1_dir} not found.")
        return
    if not stage2_dir.exists():
        print(f"Stage2 configs directory {stage2_dir} not found.")
        return

    stage2_training_file = args.stage2_training
    if stage2_training_file is None:
        stage2_training_file = (
            "training_from_encoder.yaml" if args.mode == "full" else "training_from_scratch.yaml"
        )

    stage1_data = stage1_dir / "data.yaml"
    stage1_model = stage1_dir / "model.yaml"
    stage1_training = stage1_dir / args.stage1_training

    stage2_data = stage2_dir / "data.yaml"
    stage2_model = stage2_dir / "model.yaml"
    stage2_training = stage2_dir / stage2_training_file

    if args.mode == "full":
        print("\n>>> Pipeline Step 1: Stage 1 Pre-training")
        ckpt_stage1 = run_stage(
            stage_name="01_pretrain",
            data_config_path=stage1_data,
            model_config_path=stage1_model,
            training_config_path=stage1_training,
            spectral_library=args.spectral_library,
            pubchem=args.pubchem,
            lmdb_dir=args.lmdb_dir,
            load_mode="from_scratch",
        )

        print("\n>>> Pipeline Step 2: Stage 2 Fine-tuning (encoder_only)")
        ckpt_final = run_stage(
            stage_name="02_finetune",
            data_config_path=stage2_data,
            model_config_path=stage2_model,
            training_config_path=stage2_training,
            spectral_library=args.spectral_library,
            pubchem=args.pubchem,
            lmdb_dir=args.lmdb_dir,
            checkpoint_path=ckpt_stage1,
            load_mode="encoder_only",
        )
    else:
        print("\n>>> Pipeline Step: Stage 2 Fine-tuning (from scratch)")
        ckpt_final = run_stage(
            stage_name="01_finetune",
            data_config_path=stage2_data,
            model_config_path=stage2_model,
            training_config_path=stage2_training,
            spectral_library=args.spectral_library,
            pubchem=args.pubchem,
            lmdb_dir=args.lmdb_dir,
            load_mode="from_scratch",
        )

    print("\nPipeline Finished Successfully!")
    print(f"Final Model: {ckpt_final}")

if __name__ == "__main__":
    main()
