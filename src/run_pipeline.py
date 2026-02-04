import argparse
import sys
import json
from pathlib import Path
from dataclasses import asdict
from typing import Optional, Dict, Any

from src.config import DataConfig, ModelConfig, TrainingConfig
from src.training.trainer import train_from_configs

def load_config_from_json(path: Path, cls):
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = json.loads(path.read_text())
    return cls(**{k: v for k, v in data.items() if hasattr(cls, k)})

def run_stage(
    stage_name: str,
    data_config_path: Path,
    model_config_path: Path,
    training_config_path: Path,
    spectral_library: Path,
    pubchem: Path,
    lmdb_dir: Path,
    checkpoint_path: Optional[str] = None,
    load_mode: str = "from_scratch",
    override_training_args: Optional[Dict[str, Any]] = None
) -> str:
    """
    Runs a single training stage and returns the path to the best checkpoint.
    """
    print(f"\n{'='*80}")
    print(f"Running Stage: {stage_name}")
    print(f"{'='*80}")

    # Load Configs
    data_cfg = load_config_from_json(data_config_path, DataConfig)
    model_cfg = load_config_from_json(model_config_path, ModelConfig)
    training_cfg = load_config_from_json(training_config_path, TrainingConfig)

    # Apply Overrides
    if checkpoint_path:
        training_cfg.checkpoint_path = checkpoint_path
    if load_mode:
        training_cfg.load_mode = load_mode
        
    if override_training_args:
        for k, v in override_training_args.items():
            if hasattr(training_cfg, k):
                setattr(training_cfg, k, v)
                print(f"  [Override] training_config.{k} = {v}")

    # Run Training
    trainer, _, _ = train_from_configs(
        data_cfg=data_cfg,
        model_cfg=model_cfg,
        training_cfg=training_cfg,
        spectral_library=spectral_library,
        pubchem=pubchem,
        lmdb_dir=str(lmdb_dir)
    )

    # Return Best Model Path
    best_model_path = trainer.checkpoint_callback.best_model_path
    print(f"\n[Stage: {stage_name}] Complete. Best model: {best_model_path}")
    return best_model_path

def main():
    # Hardcoded paths for now, or could parse args
    # For a real "orchestrator", you might want to define the pipeline in a separate script or here.
    
    p = argparse.ArgumentParser(description="Run High-Level Multi-Stage Pipeline")
    p.add_argument("--spectral-library", type=Path, required=True)
    p.add_argument("--pubchem", type=Path, required=True)
    p.add_argument("--lmdb-dir", type=Path, default=Path("data/lmdb_pipeline"))
    p.add_argument("--configs-dir", type=Path, default=Path("configs"), help="Directory containing config files")
    
    args = p.parse_args()
    
    configs_dir = args.configs_dir
    if not configs_dir.exists():
        print(f"Configs directory {configs_dir} not found. Please create it and add config files.")
        return

    # Example Pipeline: 
    # 1. Pretrain Fingerprint (MSE)
    # 2. Pretrain Barlow Twins (start from scratch or continue? User said "run ... then ...", usually implies sequential improvement or comparison)
    #    Let's assume sequential improvement: Pretrain FP -> Continue with Barlow Twins -> Continue with NT-Xent -> Finetune
    
    # Stage 1: Fingerprint Prediction (Supervised Pre-training)
    print("\n>>> Pipeline Step 1: Fingerprint Prediction")
    ckpt_1 = run_stage(
        stage_name="01_fingerprint_pretrain",
        data_config_path=configs_dir / "stage1_fp.json",
        model_config_path=configs_dir / "stage1_fp.json",
        training_config_path=configs_dir / "stage1_fp.json",
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=args.lmdb_dir,
        load_mode="from_scratch"
    )

    # Stage 2: Barlow Twins (Self-Supervised + FP)
    # Initialize from Stage 1 weights? 
    # load_mode="resume" would resume optimizer states too (if compatible).
    # load_mode="encoder_only" (or strict) keeps weights but resets optimizer/scheduler for new task.
    # Let's use "strict" since architecture is likely same (Stage1Model), just loss function changing in config.
    print("\n>>> Pipeline Step 2: Barlow Twins Refinement")
    ckpt_2 = run_stage(
        stage_name="02_barlow_twins",
        data_config_path=configs_dir / "stage1_barlow.json",
        model_config_path=configs_dir / "stage1_barlow.json",
        training_config_path=configs_dir / "stage1_barlow.json",
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=args.lmdb_dir,
        checkpoint_path=ckpt_1,
        load_mode="strict" # Load full Stage1 model
    )

    # Stage 3: NT-Xent (Contrastive Refinement)
    print("\n>>> Pipeline Step 3: Contrastive (NT-Xent) Refinement")
    ckpt_3 = run_stage(
        stage_name="03_ntxent",
        data_config_path=configs_dir / "stage1_ntxent.json",
        model_config_path=configs_dir / "stage1_ntxent.json",
        training_config_path=configs_dir / "stage1_ntxent.json",
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=args.lmdb_dir,
        checkpoint_path=ckpt_2,
        load_mode="strict"
    )

    # Stage 4: Fine-tuning (Classification)
    # Load Encoder from Stage 3 into Classifier
    print("\n>>> Pipeline Step 4: Fine-tuning for Amphetamine Classification")
    ckpt_final = run_stage(
        stage_name="04_finetune",
        data_config_path=configs_dir / "stage2_finetune.json",
        model_config_path=configs_dir / "stage2_finetune.json",
        training_config_path=configs_dir / "stage2_finetune.json",
        spectral_library=args.spectral_library,
        pubchem=args.pubchem,
        lmdb_dir=args.lmdb_dir,
        checkpoint_path=ckpt_3,
        load_mode="encoder_only" # Transfer learning: load encoder, init classifier head
    )

    print(f"\nPipeline Finished Successfully!")
    print(f"Final Model: {ckpt_final}")

if __name__ == "__main__":
    main()
