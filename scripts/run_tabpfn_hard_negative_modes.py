#!/usr/bin/env python
"""Run TabPFN/TabICL classification across three hard-negative modes.

Modes:
  1. **baseline** — Standard negative ensemble (no hard negative mining).
  2. **predicted** — Hard negatives selected using predicted embeddings / fingerprints.
  3. **ground_truth** — Hard negatives selected using ground-truth annotation vectors.

Each mode is executed in a separate subprocess to avoid GPU memory contention.
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def _build_base_cmd(
    script: Path,
    args,
    output_dir: Path,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct the common command line for a classification run."""
    cmd = [
        sys.executable,
        str(script),
        "--checkpoint-path", str(args.checkpoint_path),
        "--data-config", str(args.data_config),
        "--output-dir", str(output_dir),
        "--backend", args.backend,
        "--embedding-source", args.embedding_source,
        "--max-context-size", str(args.max_context_size),
        "--balance-ratio", str(args.balance_ratio),
        "--positive-threshold", str(args.positive_threshold),
        "--device", args.device,
        "--batch-size", str(args.batch_size),
        "--predict-batch-size", str(args.predict_batch_size),
        "--seed", str(args.seed),
        "--negatives-per-instance", str(args.negatives_per_instance),
        "--neg-ensemble-seed", str(args.neg_ensemble_seed),
    ]

    if args.targets_dir is not None:
        cmd += ["--targets-dir", str(args.targets_dir)]
    if args.target_classes is not None:
        cmd += ["--target-classes"] + args.target_classes
    if args.eval_splits is not None:
        cmd += ["--eval-splits"] + args.eval_splits
    if args.no_save_classifiers:
        cmd.append("--no-save-classifiers")
    if args.ensemble_predictions_dir is not None:
        cmd += ["--ensemble-predictions-dir", str(args.ensemble_predictions_dir)]
    if args.force:
        cmd.append("--force")
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Run TabPFN/TabICL with three hard-negative mining modes."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Path to Stage 3 finetune or Stage 1 pretrain checkpoint directory",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="Path to the YAML data config used during training",
    )
    parser.add_argument(
        "--targets-dir",
        type=Path,
        default=None,
        help="Optional explicit path to targets_* directory",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Base directory to save all results"
    )
    parser.add_argument(
        "--target-classes",
        nargs="+",
        default=None,
        help="Space-separated class names",
    )
    parser.add_argument(
        "--backend",
        choices=["tabpfn", "tabicl"],
        default="tabicl",
        help="Which in-context model to use",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["encoder", "head"],
        default="head",
        help="What vector to feed to TabPFN/TabICL",
    )
    parser.add_argument(
        "--ground-truth-annotation-type",
        type=str,
        default=None,
        help=(
            "Explicit annotation type for ground-truth vectors in mode 3. "
            "If omitted, inferred from checkpoint config or auto-detected."
        ),
    )
    parser.add_argument(
        "--max-context-size",
        type=int,
        default=20000,
        help="Max samples in context per class",
    )
    parser.add_argument(
        "--balance-ratio",
        type=float,
        default=1.0,
        help="Ratio of negatives to positives in context",
    )
    parser.add_argument(
        "--positive-threshold",
        type=float,
        default=0.5,
        help="Threshold for binary prediction",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Device for encoder inference",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for embedding extraction",
    )
    parser.add_argument(
        "--predict-batch-size",
        type=int,
        default=4096,
        help="Batch size for predict_proba to avoid OOM",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["val", "test"],
        help="Splits on which to compute metrics",
    )
    parser.add_argument(
        "--no-save-classifiers",
        action="store_true",
        help="Skip saving fitted classifiers",
    )
    parser.add_argument(
        "--negatives-per-instance",
        type=int,
        default=50000,
        help="Max negatives per ensemble instance",
    )
    parser.add_argument(
        "--neg-ensemble-seed",
        type=int,
        default=42,
        help="Base RNG seed for negative ensemble",
    )
    parser.add_argument(
        "--ensemble-predictions-dir",
        type=Path,
        default=None,
        help="Optional base directory for intermediate instance predictions",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output directories"
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip the baseline run (mode 1)",
    )
    parser.add_argument(
        "--skip-predicted",
        action="store_true",
        help="Skip the predicted hard-negative run (mode 2)",
    )
    parser.add_argument(
        "--skip-ground-truth",
        action="store_true",
        help="Skip the ground-truth hard-negative run (mode 3)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root)

    runs = []
    if not args.skip_baseline:
        runs.append((
            "baseline",
            project_root / "scripts" / "tabpfn_classify.py",
            args.output_dir / "baseline",
            [],
        ))
    if not args.skip_predicted:
        runs.append((
            "hard_neg_predicted",
            project_root / "scripts" / "tabpfn_hard_negatives.py",
            args.output_dir / "hard_neg_predicted",
            ["--hard-negative-mode", "predicted"],
        ))
    if not args.skip_ground_truth:
        extra = ["--hard-negative-mode", "ground_truth"]
        if args.ground_truth_annotation_type is not None:
            extra += ["--ground-truth-annotation-type", args.ground_truth_annotation_type]
        runs.append((
            "hard_neg_ground_truth",
            project_root / "scripts" / "tabpfn_hard_negatives.py",
            args.output_dir / "hard_neg_ground_truth",
            extra,
        ))

    if not runs:
        logger.warning("All modes skipped. Nothing to do.")
        return

    for mode_name, script, out_dir, extra_args in runs:
        logger.info(f"{'='*60}")
        logger.info(f"Starting mode: {mode_name}")
        logger.info(f"Output: {out_dir}")
        logger.info(f"{'='*60}")

        cmd = _build_base_cmd(script, args, out_dir, extra_args)
        logger.info(f"Command: {' '.join(cmd)}")

        try:
            subprocess.run(cmd, check=True, env=env)
        except subprocess.CalledProcessError as exc:
            logger.error(
                f"Mode '{mode_name}' failed with exit code {exc.returncode}. "
                f"Continuing with remaining modes."
            )
            continue

        logger.info(f"Mode '{mode_name}' completed successfully.")

    logger.info(f"All requested modes finished. Results in {args.output_dir}")


if __name__ == "__main__":
    main()
