import itertools
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

# =============================================================================
# Exploration Configuration
# Edit these lists to change the hyperparameter grid
# =============================================================================

STUDY_NAME = "loss_exploration"
EPOCHS = 60

# Learning Rates (applied to both BCE and ASL)
LEARNING_RATES = [5e-4]  # [1e-3, 3e-4]

# BCE Parameters
BCE_THRESHOLDS = []  # [0.3, 0.5, 0.7]
BCE_PENALTIES = []  # [1.0, 1.5, 2.0]

# ASL Parameters
ASL_GAMMA_POS = [0.0, 1.0]
ASL_GAMMA_NEG = [4.0, 6.0]
ASL_FN_PENALTIES = [1.0, 2.0]
ASL_FBETA_ALPHAS = [0.0, 0.5]

# =============================================================================
# Setup Directories and Runs
# =============================================================================


def main():
    date_str = datetime.now().strftime("%Y_%m_%d")
    master_dir = Path(f"logs/{STUDY_NAME}_{date_str}")
    master_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Saving exploration runs to: {master_dir}")

    # Generate BCE Runs
    runs = []
    for lr, thresh, penalty in itertools.product(
        LEARNING_RATES, BCE_THRESHOLDS, BCE_PENALTIES
    ):
        name = f"bce_lr{lr}_th{thresh}_pen{penalty}"
        updates = {
            "lr": lr,
            "use_asl": False,
            "use_focal_loss": False,
            "positive_threshold": thresh,
            "false_negative_penalty_factor": penalty,
            "fbeta_loss_alpha": 0.0,  # disable fbeta for BCE
            "epochs": EPOCHS,
        }
        runs.append((name, updates))

    # Generate ASL Runs
    for lr, g_pos, g_neg, fn_pen, alpha in itertools.product(
        LEARNING_RATES, ASL_GAMMA_POS, ASL_GAMMA_NEG, ASL_FN_PENALTIES, ASL_FBETA_ALPHAS
    ):
        name = f"asl_lr{lr}_gpos{g_pos}_gneg{g_neg}_fnpen{fn_pen}_alpha{alpha}"
        updates = {
            "lr": lr,
            "use_asl": True,
            "use_focal_loss": False,
            "asl_gamma_pos": g_pos,
            "asl_gamma_neg": g_neg,
            "asl_false_negative_penalty_factor": fn_pen,
            "fbeta_loss_alpha": alpha,
            "positive_threshold": 0.5,  # standard threshold for ASL metrics
            "epochs": EPOCHS,
        }
        runs.append((name, updates))

    print(f"[*] Total configurations to run: {len(runs)}")

    base_config_path = "configs/finetune/training_from_scratch.yaml"
    temp_config_path = "configs/finetune/temp_explore_config.yaml"

    with open(base_config_path, "r") as f:
        base_config = yaml.safe_load(f)

    for i, (name, updates) in enumerate(runs, 1):
        target_dir = master_dir / name
        if target_dir.exists():
            print(f"[{i}/{len(runs)}] Skipping {name} (already exists)")
            continue

        print(
            f"\n======================================================================="
        )
        print(f"[{i}/{len(runs)}] Running: {name}")
        print(
            f"======================================================================="
        )

        # Prepare temporary config
        config = base_config.copy()
        if "training_config" not in config:
            config["training_config"] = {}

        for k, v in updates.items():
            config["training_config"][k] = v

        with open(temp_config_path, "w") as f:
            yaml.dump(config, f)


        # Build command
        cmd = [
            "python",
            "-m",
            "src.training.main",
            "--stage",
            "finetune",
            "--data-config",
            "configs/finetune/data.yaml",
            "--model-config",
            "configs/finetune/model.yaml",
            "--training-config",
            temp_config_path,
            "--load-mode",
            "from_scratch",
        ]

# Run subprocess
        env = os.environ.copy()
        env["MKL_THREADING_LAYER"] = "GNU"
        env["CUSTOM_LOG_DIR"] = "logs"
        env["CUSTOM_LOG_NAME"] = f"{STUDY_NAME}_{date_str}"
        env["CUSTOM_LOG_VERSION"] = name
        
        try:
            subprocess.run(cmd, env=env, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[!] Run {name} failed with exit code {e.returncode}")
            continue



    # Cleanup temporary config
    if os.path.exists(temp_config_path):
        os.remove(temp_config_path)

    print(f"\n[*] Exploration complete. Results saved in {master_dir}")


if __name__ == "__main__":
    main()
