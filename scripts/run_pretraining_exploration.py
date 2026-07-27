import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

# =============================================================================
# Exploration Configuration
# =============================================================================

EXPERIMENT_NAME = "pretraining_exploration_2026_05_12"

TARGET_CLASSES = [
    "amphetamine",
    "cathinone",
    "fentanyl_common",
    "cannabinoid_aminoalkylindole",
    "benzodiazepine_1,4",
    "benzodiazepine_thein",
]

ENCODER_TARGETS = [
    # "fingerprint",
    "chemberta-v1",
    "chemberta-v2",
    "chemberta-v3",
    "cddd",
    # "chemformer",
    # "molformer",
]

BASE_PRETRAIN_DATA = Path("configs/pretrain_encoder/data.yaml")
BASE_PRETRAIN_MODEL = Path("configs/pretrain_encoder/model.yaml")
BASE_PRETRAIN_TRAINING = Path("configs/pretrain_encoder/training.yaml")

BASE_FINETUNE_DATA = Path("configs/finetune/data.yaml")
BASE_FINETUNE_MODEL = Path("configs/finetune/model.yaml")
BASE_FINETUNE_TRAINING_ENCODER = Path("configs/finetune/training_from_encoder.yaml")
BASE_FINETUNE_TRAINING_SCRATCH = Path("configs/finetune/training_from_scratch.yaml")

MASTER_LOG_DIR = Path("logs") / EXPERIMENT_NAME
TEMP_CONFIG_DIR = Path("configs/temp") / EXPERIMENT_NAME


# =============================================================================
# YAML helpers
# =============================================================================


def load_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def deep_update(d: dict, u: dict) -> dict:
    """Recursively update dictionary *d* with values from *u*."""
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            deep_update(d[k], v)
        else:
            d[k] = v
    return d


def make_temp_config(base_path: Path, overrides: dict, temp_path: Path) -> Path:
    config = load_yaml(base_path)
    deep_update(config, overrides)
    save_yaml(temp_path, config)
    return temp_path


# =============================================================================
# Execution helpers
# =============================================================================


def build_base_env() -> dict:
    env = os.environ.copy()
    env["MKL_THREADING_LAYER"] = "GNU"
    env["CUSTOM_LOG_DIR"] = str(MASTER_LOG_DIR)
    return env


def run_command(cmd: list[str], env: dict, run_name: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"Running: {run_name}")
    print(f"{'=' * 70}")
    try:
        subprocess.run(cmd, env=env, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Run {run_name} failed with exit code {e.returncode}"
        ) from e


def get_run_log_dir(run_name: str) -> Path:
    run_root = MASTER_LOG_DIR / run_name
    versions = [
        path
        for path in run_root.glob("version_*")
        if path.is_dir() and path.name.removeprefix("version_").isdigit()
    ]
    if not versions:
        return run_root
    return max(versions, key=lambda path: int(path.name.removeprefix("version_")))


def find_best_ckpt(log_dir: Path) -> Path | None:
    ckpt = log_dir / "best_model.ckpt"
    return ckpt if ckpt.exists() else None


# =============================================================================
# Training phases
# =============================================================================


def run_pretrain(
    target: str,
    env: dict,
    loss_type: str | None = None,
    clip: float | None = None,
) -> Path:
    if target == "fingerprint":
        if loss_type is None or clip is None:
            raise ValueError(
                f"Fingerprint target requires both loss_type and clip. "
                f"Got loss_type={loss_type}, clip={clip}."
            )
        run_name = f"pretrain_{target}_loss_{loss_type}_clip_{clip}"
    else:
        if loss_type is None:
            raise ValueError(
                f"Non-fingerprint target '{target}' requires loss_type. "
                f"Got loss_type={loss_type}."
            )
        run_name = f"pretrain_{target}_loss_{loss_type}"

    log_dir = get_run_log_dir(run_name)
    ckpt = find_best_ckpt(log_dir)
    if ckpt is not None:
        print(f"[skip] Pretrain run {run_name} already exists at {ckpt}")
        return ckpt

    train_annotation = target if target == "fingerprint" else f"embedding_{target}"
    annotations = [train_annotation]

    data_overrides = {"data_config": {"annotations_to_generate": annotations}}
    if target == "fingerprint":
        training_overrides = {
            "training_config": {
                "train_annotation": train_annotation,
                "early_stop_patience": 10,
                "fingerprint_loss_type": loss_type,
                "prediction_clip": clip,
            }
        }
    else:
        training_overrides = {
            "training_config": {
                "train_annotation": train_annotation,
                "early_stop_patience": 10,
                "embedding_loss_type": loss_type,
            }
        }

    if target == "fingerprint":
        temp_data = TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_{clip}_data.yaml"
        temp_model = (
            TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_{clip}_model.yaml"
        )
        temp_training = (
            TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_{clip}_training.yaml"
        )
    else:
        temp_data = TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_data.yaml"
        temp_model = TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_model.yaml"
        temp_training = TEMP_CONFIG_DIR / f"pretrain_{target}_{loss_type}_training.yaml"

    make_temp_config(BASE_PRETRAIN_DATA, data_overrides, temp_data)
    shutil.copy(BASE_PRETRAIN_MODEL, temp_model)
    make_temp_config(BASE_PRETRAIN_TRAINING, training_overrides, temp_training)

    cmd = [
        "python",
        "-m",
        "src.training.main",
        "--stage",
        "pretrain",
        "--data-config",
        str(temp_data),
        "--model-config",
        str(temp_model),
        "--training-config",
        str(temp_training),
    ]

    run_env = env.copy()
    run_env["CUSTOM_LOG_NAME"] = run_name
    run_command(cmd, run_env, run_name)

    actual_log_dir = get_run_log_dir(run_name)
    ckpt = find_best_ckpt(actual_log_dir)
    if ckpt is None:
        raise FileNotFoundError(
            f"Expected checkpoint not found in {actual_log_dir} after pretrain run {run_name}"
        )
    return ckpt


def run_finetune_from_encoder(encoder_target: str, ckpt_path: Path, env: dict) -> None:
    run_name = f"finetune_from_encoder_{encoder_target}"
    log_dir = get_run_log_dir(run_name)
    if (log_dir / "per_class_metrics.json").exists() and (log_dir / "aggregate_metrics.json").exists():
        print(f"[skip] Finetune run {run_name} already exists")
        return

    training_overrides = {
        "training_config": {
            "target_classes": TARGET_CLASSES,
            "early_stop_patience": 20,
            "load_mode": "encoder_only",
        }
    }

    temp_data = TEMP_CONFIG_DIR / f"finetune_enc_{encoder_target}_data.yaml"
    temp_model = TEMP_CONFIG_DIR / f"finetune_enc_{encoder_target}_model.yaml"
    temp_training = TEMP_CONFIG_DIR / f"finetune_enc_{encoder_target}_training.yaml"

    shutil.copy(BASE_FINETUNE_DATA, temp_data)
    shutil.copy(BASE_FINETUNE_MODEL, temp_model)
    make_temp_config(BASE_FINETUNE_TRAINING_ENCODER, training_overrides, temp_training)

    cmd = [
        "python",
        "-m",
        "src.training.main",
        "--stage",
        "finetune",
        "--data-config",
        str(temp_data),
        "--model-config",
        str(temp_model),
        "--training-config",
        str(temp_training),
        "--load-mode",
        "encoder_only",
        "--checkpoint-path",
        str(ckpt_path),
    ]

    run_env = env.copy()
    run_env["CUSTOM_LOG_NAME"] = run_name
    run_command(cmd, run_env, run_name)


def run_finetune_from_scratch(env: dict) -> None:
    run_name = "finetune_from_scratch"
    log_dir = get_run_log_dir(run_name)
    if (log_dir / "per_class_metrics.json").exists() and (log_dir / "aggregate_metrics.json").exists():
        print(f"[skip] Finetune run {run_name} already exists")
        return

    training_overrides = {
        "training_config": {
            "target_classes": TARGET_CLASSES,
            "early_stop_patience": 20,
            "load_mode": "from_scratch",
        }
    }

    temp_data = TEMP_CONFIG_DIR / "finetune_scratch_data.yaml"
    temp_model = TEMP_CONFIG_DIR / "finetune_scratch_model.yaml"
    temp_training = TEMP_CONFIG_DIR / "finetune_scratch_training.yaml"

    shutil.copy(BASE_FINETUNE_DATA, temp_data)
    shutil.copy(BASE_FINETUNE_MODEL, temp_model)
    make_temp_config(BASE_FINETUNE_TRAINING_SCRATCH, training_overrides, temp_training)

    cmd = [
        "python",
        "-m",
        "src.training.main",
        "--stage",
        "finetune",
        "--data-config",
        str(temp_data),
        "--model-config",
        str(temp_model),
        "--training-config",
        str(temp_training),
        "--load-mode",
        "from_scratch",
    ]

    run_env = env.copy()
    run_env["CUSTOM_LOG_NAME"] = run_name
    run_command(cmd, run_env, run_name)


# =============================================================================
# Result parsing
# =============================================================================


def parse_run_metrics(log_dir: Path) -> dict:
    per_class_path = log_dir / "per_class_metrics.json"
    aggregate_path = log_dir / "aggregate_metrics.json"
    config_path = log_dir / "configs_used.json"
    if not per_class_path.is_file() or not aggregate_path.is_file():
        raise FileNotFoundError(
            f"Canonical MLP metric artifacts are required in {log_dir}: "
            f"per_class={per_class_path.exists()}, aggregate={aggregate_path.exists()}."
        )
    with open(per_class_path) as f:
        per_class = json.load(f)
    with open(aggregate_path) as f:
        aggregate = json.load(f)
    result = {
        "val": dict(aggregate["macro"]["val"], per_class={name: values["val"] for name, values in per_class.items()}),
        "test": dict(aggregate["macro"]["test"], per_class={name: values["test"] for name, values in per_class.items()}),
        "hparams": {},
        "epoch": None,
    }
    if config_path.is_file():
        with open(config_path) as f:
            result["hparams"] = json.load(f).get("training_config", {})
    return result


def extract_global(metrics: dict, prefix: str) -> dict:
    m = metrics.get(prefix, {})
    specificity = m.get("specificity")
    return {
        f"{prefix}_loss": m.get("log_loss"),
        f"{prefix}_precision": m.get("precision"),
        f"{prefix}_recall": m.get("recall"),
        f"{prefix}_auroc": m.get("auroc"),
        f"{prefix}_fpr": None if specificity is None else 1.0 - specificity,
        f"{prefix}_f1": m.get("f1"),
        f"{prefix}_fbeta_4.0": None,
    }


def extract_class(metrics: dict, prefix: str, class_name: str) -> dict:
    m = metrics.get(prefix, {})
    suffix = class_name
    class_metrics = m.get("per_class", {}).get(suffix, {})
    specificity = class_metrics.get("specificity")
    return {
        f"{prefix}_f1": class_metrics.get("f1"),
        f"{prefix}_precision": class_metrics.get("precision"),
        f"{prefix}_recall": class_metrics.get("recall"),
        f"{prefix}_fpr": None if specificity is None else 1.0 - specificity,
        f"{prefix}_fbeta_4.0": None,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"[!] No rows to write for {path}")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[+] Wrote {path}")


def generate_csvs() -> None:
    # ------------------------------------------------------------------
    # Global metrics
    # ------------------------------------------------------------------
    global_rows = []
    for target in ENCODER_TARGETS:
        if target == "fingerprint":
            for loss_type in ["bce", "cosine", "mse"]:
                for clip in [0.0, 0.05]:
                    run_key = f"{target}_loss_{loss_type}_clip_{clip}"
                    run_name = f"finetune_from_encoder_{run_key}"
                    metrics = parse_run_metrics(get_run_log_dir(run_name))
                    global_rows.append(
                        {
                            "run_name": run_name,
                            "run_type": "from_encoder",
                            "encoder_target": target,
                            "pretrain_loss": loss_type,
                            "pretrain_clip": clip,
                            "epoch": metrics["epoch"],
                            **extract_global(metrics, "val"),
                            **extract_global(metrics, "test"),
                        }
                    )
        else:
            for loss_type in ["cosine", "mse"]:
                run_key = f"{target}_loss_{loss_type}"
                run_name = f"finetune_from_encoder_{run_key}"
                metrics = parse_run_metrics(get_run_log_dir(run_name))
                global_rows.append(
                    {
                        "run_name": run_name,
                        "run_type": "from_encoder",
                        "encoder_target": target,
                        "pretrain_loss": loss_type,
                        "pretrain_clip": None,
                        "epoch": metrics["epoch"],
                        **extract_global(metrics, "val"),
                        **extract_global(metrics, "test"),
                    }
                )

    run_name = "finetune_from_scratch"
    metrics = parse_run_metrics(get_run_log_dir(run_name))
    global_rows.append(
        {
            "run_name": run_name,
            "run_type": "from_scratch",
            "encoder_target": None,
            "pretrain_loss": None,
            "pretrain_clip": None,
            "epoch": metrics["epoch"],
            **extract_global(metrics, "val"),
            **extract_global(metrics, "test"),
        }
    )

    global_path = MASTER_LOG_DIR / "global_metrics.csv"
    write_csv(global_path, global_rows)

    # ------------------------------------------------------------------
    # Per-class metrics (one file per class)
    # ------------------------------------------------------------------
    for class_name in TARGET_CLASSES:
        rows = []
        for target in ENCODER_TARGETS:
            if target == "fingerprint":
                for loss_type in ["bce", "cosine", "mse"]:
                    for clip in [0.0, 0.05]:
                        run_key = f"{target}_loss_{loss_type}_clip_{clip}"
                        run_name = f"finetune_from_encoder_{run_key}"
                        metrics = parse_run_metrics(get_run_log_dir(run_name))
                        rows.append(
                            {
                                "run_name": run_name,
                                "run_type": "from_encoder",
                                "encoder_target": target,
                                "pretrain_loss": loss_type,
                                "pretrain_clip": clip,
                                "epoch": metrics["epoch"],
                                **extract_class(metrics, "val", class_name),
                                **extract_class(metrics, "test", class_name),
                            }
                        )
            else:
                for loss_type in ["cosine", "mse"]:
                    run_key = f"{target}_loss_{loss_type}"
                    run_name = f"finetune_from_encoder_{run_key}"
                    metrics = parse_run_metrics(get_run_log_dir(run_name))
                    rows.append(
                        {
                            "run_name": run_name,
                            "run_type": "from_encoder",
                            "encoder_target": target,
                            "pretrain_loss": loss_type,
                            "pretrain_clip": None,
                            "epoch": metrics["epoch"],
                            **extract_class(metrics, "val", class_name),
                            **extract_class(metrics, "test", class_name),
                        }
                    )

        run_name = "finetune_from_scratch"
        metrics = parse_run_metrics(get_run_log_dir(run_name))
        rows.append(
            {
                "run_name": run_name,
                "run_type": "from_scratch",
                "encoder_target": None,
                "pretrain_loss": None,
                "pretrain_clip": None,
                "epoch": metrics["epoch"],
                **extract_class(metrics, "val", class_name),
                **extract_class(metrics, "test", class_name),
            }
        )

        safe_name = class_name.replace(",", "_")
        class_path = MASTER_LOG_DIR / f"per_class_{safe_name}.csv"
        write_csv(class_path, rows)


# =============================================================================
# Main
# =============================================================================


def main():
    MASTER_LOG_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    base_env = build_base_env()
    encoder_ckpts: dict[str, Path] = {}

    # Phase A: Pretrain encoders
    print("\n" + "=" * 70)
    print("PHASE A: Pretrain encoders")
    print("=" * 70)
    for target in ENCODER_TARGETS:
        if target == "fingerprint":
            for loss_type in ["bce", "cosine", "mse"]:
                for clip in [0.0, 0.05]:
                    run_key = f"{target}_loss_{loss_type}_clip_{clip}"
                    encoder_ckpts[run_key] = run_pretrain(
                        target, base_env, loss_type=loss_type, clip=clip
                    )
        else:
            for loss_type in ["cosine", "mse"]:
                run_key = f"{target}_loss_{loss_type}"
                encoder_ckpts[run_key] = run_pretrain(
                    target, base_env, loss_type=loss_type
                )

    # Phase B: Finetune from each encoder
    print("\n" + "=" * 70)
    print("PHASE B: Finetune from pretrained encoders")
    print("=" * 70)
    for target in ENCODER_TARGETS:
        if target == "fingerprint":
            for loss_type in ["bce", "cosine", "mse"]:
                for clip in [0.0, 0.05]:
                    run_key = f"{target}_loss_{loss_type}_clip_{clip}"
                    run_finetune_from_encoder(run_key, encoder_ckpts[run_key], base_env)
        else:
            for loss_type in ["cosine", "mse"]:
                run_key = f"{target}_loss_{loss_type}"
                run_finetune_from_encoder(run_key, encoder_ckpts[run_key], base_env)

    # Phase C: Finetune from scratch
    print("\n" + "=" * 70)
    print("PHASE C: Finetune from scratch")
    print("=" * 70)
    run_finetune_from_scratch(base_env)

    # Phase D: Generate result CSVs
    print("\n" + "=" * 70)
    print("PHASE D: Generating comparison CSVs")
    print("=" * 70)
    generate_csvs()

    print("\n[*] Experiment complete.")


if __name__ == "__main__":
    main()
