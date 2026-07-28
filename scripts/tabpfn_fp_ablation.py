#!/usr/bin/env python
"""TabPFN / TabICL classification ablation comparing predicted vs ground-truth fingerprints.

Compares four training/inference configurations:
  1. pred_FP -> pred_FP : Train and infer on predicted fingerprints (current approach)
  2. true_FP -> pred_FP : Train on ground-truth fingerprints, infer on predicted
  3. both_FP -> pred_FP : Train on concatenated [true_FP, pred_FP], infer on predicted
  4. true_FP -> true_FP : Train and infer on ground-truth fingerprints (reverse ablation)

Results are saved per-case, plus a combined summary CSV and text file.
If --run-analysis is passed (default), the companion analysis script is invoked
automatically for each case that infers on pred_FP (cases 1-3).
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import yaml
from tqdm import tqdm

from src.common_tabpfn import (
    _build_data_config_for_lmdb,
    _resolve_graphs_dir,
    _resolve_split_dir,
    _resolve_targets_dir,
    compute_aggregate_metrics,
    extract_embeddings,
    fit_and_evaluate_ensemble,
    load_configs_from_checkpoint,
    load_model,
    save_predictions,
)
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name

logger = logging.getLogger(__name__)


def _get_safe_cname(cname: str) -> str:
    import re
    return re.sub(r"[^\w\-]", "_", cname)


def _resolve_fingerprint_targets_dir(
    search_dir: Path,
    data_config: Dict[str, Any],
    targets_dir_override: Optional[Path] = None,
) -> Path:
    """Resolve the directory containing fingerprint annotations."""
    expected_ann_col = annotation_column_name("fingerprint")

    if targets_dir_override is not None:
        if not targets_dir_override.exists():
            raise FileNotFoundError(
                f"Explicit fingerprint targets-dir not found: {targets_dir_override}"
            )
        if not (targets_dir_override / "train.parquet").exists():
            raise FileNotFoundError(
                f"No train.parquet in explicit fingerprint targets-dir: {targets_dir_override}"
            )
        return targets_dir_override

    if not search_dir.exists():
        raise FileNotFoundError(f"search_dir not found: {search_dir}")

    # Fast path: flat layout
    direct_parquet = search_dir / "train.parquet"
    if direct_parquet.exists():
        try:
            schema = pl.scan_parquet(str(direct_parquet)).collect_schema()
            if expected_ann_col in schema:
                return search_dir
        except Exception:
            pass

    # New nested layout: graphs_<hash>/<split>/<target>/train.parquet
    # Search recursively for target directories containing train.parquet
    candidates = [
        p
        for p in search_dir.rglob("train.parquet")
        if p.parent != search_dir  # exclude flat layout
    ]

    matches = []
    for cand in candidates:
        target_dir = cand.parent
        try:
            schema = pl.scan_parquet(str(cand)).collect_schema()
            if expected_ann_col in schema:
                matches.append(target_dir)
        except Exception:
            continue

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No target directory under {search_dir} contains train.parquet "
            f"with fingerprint annotation column '{expected_ann_col}'. "
            f"Candidate directories: {[c.parent.name for c in candidates] or 'none'}. "
            f"Please ensure data was prepared with fingerprint annotation."
        )

    if len(matches) == 1:
        return matches[0]

    # Disambiguation: prefer directory that also has all_classes (most complete)
    all_classes_col = annotation_column_name("all_classes")
    scored = []
    for cand in matches:
        try:
            schema = pl.scan_parquet(str(cand / "train.parquet")).collect_schema()
            score = sum(1 for col in [expected_ann_col, all_classes_col] if col in schema)
            scored.append((score, cand))
        except Exception:
            continue

    if scored:
        max_score = max(s for s, _ in scored)
        best = [c for s, c in scored if s == max_score]
        if len(best) == 1:
            logger.info(
                f"Selected fingerprint targets directory via completeness: {best[0].name}"
            )
            return best[0]
        matches = best

    # Fallback: most recent
    most_recent = max(matches, key=lambda p: p.stat().st_mtime)
    logger.warning(
        f"Multiple fingerprint targets_* directories found. "
        f"Choosing the most recent: {most_recent.name}. "
        f"To override, pass --fingerprint-targets-dir {most_recent}"
    )
    return most_recent


def extract_true_fingerprints(
    fingerprint_dir: Path,
    split: str,
    ids: np.ndarray,
) -> np.ndarray:
    """Load true fingerprints from annotation parquet, aligned by spectrum_id.

    Args:
        fingerprint_dir: Directory containing {split}.parquet with fingerprint column.
        split: One of 'train', 'val', 'test'.
        ids: Array of spectrum_ids expected in order.

    Returns:
        Float32 array of shape (len(ids), fp_size) with true fingerprints.
    """
    parquet_path = fingerprint_dir / f"{split}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Fingerprint parquet not found: {parquet_path}. "
            f"Expected {split}.parquet in {fingerprint_dir}."
        )

    df = pl.read_parquet(parquet_path)
    fp_col = annotation_column_name("fingerprint")
    if fp_col not in df.columns:
        raise ValueError(
            f"Fingerprint column '{fp_col}' not found in {parquet_path}. "
            f"Available columns: {df.columns}"
        )

    id_col = "spectrum_id"
    if id_col not in df.columns:
        raise ValueError(
            f"spectrum_id column not found in {parquet_path}. "
            f"Available columns: {df.columns}"
        )

    # Build lookup dict
    sid_arr = df[id_col].to_numpy()
    fp_arr = df[fp_col].to_numpy()

    if len(fp_arr) == 0:
        raise ValueError(f"No fingerprint rows in {parquet_path}.")

    # fp_arr may be object dtype containing arrays; convert to 2D float32
    if fp_arr.dtype == object:
        fp_arr = np.vstack(fp_arr).astype(np.float32)
    else:
        fp_arr = fp_arr.astype(np.float32)

    id_to_fp = dict(zip(sid_arr, fp_arr))

    missing = [sid for sid in ids if sid not in id_to_fp]
    if missing:
        raise ValueError(
            f"{len(missing)} spectrum_ids from {split} split are missing in fingerprint "
            f"annotation parquet {parquet_path}. Missing IDs (first 10): {missing[:10]}. "
            f"Expected {len(ids)} rows, found {len(id_to_fp)} unique IDs."
        )

    result = np.stack([id_to_fp[sid] for sid in ids]).astype(np.float32)
    return result


def build_case_features(
    case: int,
    pred_fp: Dict[str, np.ndarray],
    true_fp: Dict[str, np.ndarray],
    y_train: np.ndarray,
    pt_train: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Build train and inference feature matrices for a given case.

    For case 3 (both_FP -> pred_FP), the training set is vertically stacked
    (true_FP_train + pred_FP_train) so the classifier sees more diverse samples,
    while inference is performed on pred_FP only.

    Returns:
        (X_train_dict, X_infer_dict, y_train_out, pt_train_out) where each dict
        maps split -> features. X_infer_dict is used for all inference splits.
        y_train_out and pt_train_out are duplicated for case 3 to match the
        stacked training samples.
    """
    splits = ("train", "val", "test")

    if case == 1:
        # pred_FP -> pred_FP
        X_train = {s: pred_fp[s] for s in splits}
        X_infer = {s: pred_fp[s] for s in splits}
        y_out = y_train
        pt_out = pt_train
    elif case == 2:
        # true_FP -> pred_FP
        X_train = {s: true_fp[s] for s in splits}
        X_infer = {s: pred_fp[s] for s in splits}
        y_out = y_train
        pt_out = pt_train
    elif case == 3:
        # both_FP -> pred_FP: stack training samples, infer on pred_FP only
        X_train = {"train": np.vstack([true_fp["train"], pred_fp["train"]]).astype(np.float32)}
        # For val/test, we don't need X_train entries since inference uses X_infer
        X_train["val"] = pred_fp["val"]
        X_train["test"] = pred_fp["test"]
        X_infer = {s: pred_fp[s] for s in splits}

        # Duplicate labels and possible_targets to match stacked training samples
        if y_train.ndim == 1:
            y_out = np.tile(y_train, 2)
            pt_out = np.tile(pt_train, 2)
        else:
            y_out = np.vstack([y_train, y_train])
            pt_out = np.vstack([pt_train, pt_train])
    elif case == 4:
        # true_FP -> true_FP
        X_train = {s: true_fp[s] for s in splits}
        X_infer = {s: true_fp[s] for s in splits}
        y_out = y_train
        pt_out = pt_train
    else:
        raise ValueError(f"Invalid case number: {case}. Expected 1-4.")

    return X_train, X_infer, y_out, pt_out


def run_case(
    case: int,
    case_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    pt_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pt_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pt_test: np.ndarray,
    target_names: List[str],
    args: argparse.Namespace,
    case_output_dir: Path,
    ids_per_split: Dict[str, np.ndarray],
    X_train_predict: Optional[np.ndarray] = None,
) -> Dict[str, dict]:
    """Run a single ablation case and save results.

    Args:
        X_train: Features used to build the training context.
        X_train_predict: Optional separate features for predicting on the train split.
            If provided, inference on the train split uses these features instead of X_train.

    Returns per_class_metrics for this case.
    """
    case_output_dir.mkdir(parents=True, exist_ok=True)
    classifiers_dir = case_output_dir / "fitted_classifiers"
    if not args.no_save_classifiers:
        classifiers_dir.mkdir(parents=True, exist_ok=True)

    ensemble_predictions_dir = case_output_dir / "ensemble_instances"
    ensemble_predictions_dir.mkdir(parents=True, exist_ok=True)

    per_class_metrics: Dict[str, dict] = {}
    all_predictions: Dict[str, Dict[str, dict]] = {}

    embeddings = {
        "train": (X_train, y_train, pt_train),
        "val": (X_val, y_val, pt_val),
        "test": (X_test, y_test, pt_test),
    }

    for class_idx, class_name in tqdm(
        enumerate(target_names),
        total=len(target_names),
        desc=f"[{case_name}] Fitting {args.backend} classes",
    ):
        logger.info(
            f"[{case_name}] Processing class {class_idx + 1}/{len(target_names)}: {class_name}"
        )
        try:
            metrics, predictions = fit_and_evaluate_ensemble(
                backend=args.backend,
                X_train=X_train,
                y_train=y_train,
                pt_train=pt_train,
                X_val=X_val,
                y_val=y_val,
                pt_val=pt_val,
                X_test=X_test,
                y_test=y_test,
                pt_test=pt_test,
                class_idx=class_idx,
                class_name=class_name,
                threshold=args.positive_threshold,
                save_dir=classifiers_dir if not args.no_save_classifiers else None,
                max_context_size=args.max_context_size,
                negatives_per_instance=args.negatives_per_instance,
                balance_ratio=args.balance_ratio,
                seed=args.neg_ensemble_seed,
                device=args.device,
                eval_splits=args.eval_splits,
                predict_batch_size=args.predict_batch_size,
                ensemble_predictions_dir=ensemble_predictions_dir,
                X_train_predict=X_train_predict,
            )
            per_class_metrics[class_name] = metrics
            all_predictions[class_name] = predictions
            ctx_info = (
                f"Context: {metrics['context_size']} "
                f"({metrics['context_pos']} pos, {metrics['context_neg']} neg)"
            )
            if metrics.get("n_instances") is not None:
                ctx_info += f" | Instances: {metrics['n_instances']}"
            logger.info(f"[{case_name}][{class_name}] Done. {ctx_info}")
        except (ValueError, RuntimeError) as exc:
            logger.warning(f"[{case_name}][{class_name}] Skipped: {exc}")
            per_class_metrics[class_name] = {
                "insufficient_data": True,
                "error": str(exc),
            }
            all_predictions[class_name] = {}
            for split in ("train", "val", "test"):
                X_split, y_split, pt_split = embeddings[split]
                if y_split.ndim == 1:
                    y_c = y_split
                    pt_c = pt_split
                else:
                    y_c = y_split[:, class_idx]
                    pt_c = pt_split[:, class_idx]
                mask = pt_c > 0.5
                all_predictions[class_name][split] = {
                    "probs": np.zeros(len(y_c), dtype=np.float32),
                    "preds": np.zeros(len(y_c), dtype=np.int8),
                    "labels": y_c.astype(np.int8),
                    "in_bounds": mask,
                }

    logger.info(f"[{case_name}] Computing aggregate metrics...")
    aggregate_metrics = compute_aggregate_metrics(
        per_class_metrics, eval_splits=args.eval_splits
    )

    # Save outputs
    logger.info(f"[{case_name}] Saving results...")
    save_predictions(
        all_predictions,
        target_names,
        ids_per_split=ids_per_split,
        output_path=case_output_dir / "predictions.parquet",
    )

    with open(case_output_dir / "per_class_metrics.json", "w") as fh:
        json.dump(per_class_metrics, fh, indent=2, default=str)

    with open(case_output_dir / "aggregate_metrics.json", "w") as fh:
        json.dump(aggregate_metrics, fh, indent=2, default=str)

    logger.info(f"[{case_name}] Results saved to {case_output_dir}")
    return per_class_metrics


def save_combined_results(
    all_case_metrics: Dict[int, Dict[str, dict]],
    target_names: List[str],
    eval_splits: List[str],
    output_dir: Path,
):
    """Save combined CSV and text summary across all cases."""
    metrics_keys = ["precision", "recall", "f1", "f4", "auroc", "specificity"]

    # Build per-class CSV
    rows = []
    for class_name in target_names:
        row = {"class": class_name}
        for case_num in sorted(all_case_metrics.keys()):
            case_metrics = all_case_metrics[case_num]
            if class_name not in case_metrics:
                continue
            cm = case_metrics[class_name]
            for split in eval_splits:
                if split not in cm or cm.get("insufficient_data"):
                    continue
                for mk in metrics_keys:
                    col_name = f"case_{case_num}_{split}_{mk}"
                    row[col_name] = cm[split].get(mk)
        rows.append(row)

    if rows:
        df = pl.DataFrame(rows)
        df.write_csv(output_dir / "results_summary.csv")

    # Build text summary
    summary_lines = [
        "TabPFN/TabICL Fingerprint Ablation Summary",
        "=" * 60,
        "",
    ]

    case_names = {
        1: "pred_FP -> pred_FP (baseline)",
        2: "true_FP -> pred_FP",
        3: "both_FP -> pred_FP",
        4: "true_FP -> true_FP (ablation)",
    }

    for case_num in sorted(all_case_metrics.keys()):
        summary_lines.append(f"Case {case_num}: {case_names[case_num]}")
        summary_lines.append("-" * 40)
        case_metrics = all_case_metrics[case_num]

        for split in eval_splits:
            valid_classes = [
                c for c in target_names
                if c in case_metrics and not case_metrics[c].get("insufficient_data")
                and split in case_metrics[c]
            ]
            if not valid_classes:
                summary_lines.append(f"  {split}: No valid classes evaluated.")
                continue

            summary_lines.append(f"  {split}:")
            for mk in metrics_keys:
                vals = [
                    case_metrics[c][split][mk]
                    for c in valid_classes
                    if case_metrics[c][split].get(mk) is not None
                ]
                if vals:
                    avg = float(np.mean(vals))
                    summary_lines.append(f"    avg_{mk}: {avg:.4f}")
            summary_lines.append("")

        summary_lines.append("")

    summary_text = "\n".join(summary_lines)
    with open(output_dir / "results_summary.txt", "w") as fh:
        fh.write(summary_text)

    logger.info(f"Combined results saved to {output_dir}")


def save_fingerprint_data(
    true_fp: Dict[str, np.ndarray],
    pred_fp: Dict[str, np.ndarray],
    ids_per_split: Dict[str, np.ndarray],
    output_dir: Path,
):
    """Save true/pred fingerprints and spectrum IDs as numpy arrays per split."""
    fp_dir = output_dir / "fingerprint_data"
    fp_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        np.save(fp_dir / f"true_fp_{split}.npy", true_fp[split])
        np.save(fp_dir / f"pred_fp_{split}.npy", pred_fp[split])
        np.save(fp_dir / f"spectrum_ids_{split}.npy", ids_per_split[split])

    logger.info(f"Fingerprint data saved to {fp_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="TabPFN/TabICL fingerprint ablation study."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Path to Stage 1 pretrained encoder checkpoint directory",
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
        help="Optional explicit path to targets_* directory for class annotations",
    )
    parser.add_argument(
        "--fingerprint-targets-dir",
        type=Path,
        default=None,
        help="Optional explicit path to targets_* directory for fingerprint annotations",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Directory to save results"
    )
    parser.add_argument(
        "--target-classes",
        nargs="+",
        default=None,
        help="Space-separated class names (default: all classes)",
    )
    parser.add_argument(
        "--backend",
        choices=["tabpfn", "tabicl", "tabfm"],
        default="tabicl",
        help="Which in-context model to use",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        type=int,
        choices=[1, 2, 3, 4],
        default=[1, 2, 3, 4],
        help="Which ablation cases to run (default: all)",
    )
    parser.add_argument(
        "--max-context-size",
        type=int,
        default=20000,
        help="Max samples in TabPFN/TabICL context per class",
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
        help="Batch size for TabPFN/TabICL predict_proba to avoid OOM",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for context sampling"
    )
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["val", "test"],
        help="Splits on which to compute per-class and aggregate metrics",
    )
    parser.add_argument(
        "--no-save-classifiers",
        action="store_true",
        help="Skip saving fitted classifiers to disk",
    )
    parser.add_argument(
        "--negatives-per-instance",
        type=int,
        default=50000,
        help="Max negatives per ensemble instance.",
    )
    parser.add_argument(
        "--neg-ensemble-seed",
        type=int,
        default=42,
        help="Base RNG seed for negative ensemble shuffling.",
    )
    parser.add_argument(
        "--ensemble-predictions-dir",
        type=Path,
        default=None,
        help="Optional base directory for ensemble instance predictions",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output directory if it exists"
    )
    parser.add_argument(
        "--no-run-analysis",
        action="store_true",
        help="Skip running the companion analysis script after training",
    )
    parser.add_argument(
        "--analysis-script",
        type=Path,
        default=None,
        help="Path to the analysis script (default: scripts/analyze_fp_ablation.py)",
    )
    args = parser.parse_args()

    if args.balance_ratio <= 0:
        raise ValueError(f"balance_ratio must be > 0, got {args.balance_ratio}.")
    if args.max_context_size < 2:
        raise ValueError(f"max_context_size must be >= 2, got {args.max_context_size}.")
    if args.predict_batch_size < 1:
        raise ValueError(
            f"predict_batch_size must be >= 1, got {args.predict_batch_size}."
        )
    if args.negatives_per_instance < 1:
        raise ValueError(
            f"negatives_per_instance must be >= 1, got {args.negatives_per_instance}."
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    if args.output_dir.exists() and not args.force:
        raise FileExistsError(
            f"Output directory {args.output_dir} already exists. "
            f"Use --force to overwrite."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data config and resolve directories
    # ------------------------------------------------------------------
    with open(args.data_config, "r") as fh:
        raw_config = yaml.safe_load(fh)

    if raw_config is None:
        raise ValueError(f"data_config '{args.data_config}' is empty.")

    data_config_dict = raw_config.get("data_config", raw_config)
    from src.model.checkpoint_metadata import resolve_checkpoint_metadata
    token_data_config = _build_data_config_for_lmdb(
        data_config_dict,
        artifact_stage=resolve_checkpoint_metadata(args.checkpoint_dir).stage,
    )

    lmdb_dir_str = data_config_dict.get("lmdb_dir")
    if lmdb_dir_str:
        lmdb_dir = Path(lmdb_dir_str)
    else:
        lmdb_dir = Path("data/lmdb_splits")
        logger.info(
            f"data_config does not contain 'lmdb_dir'; falling back to default: {lmdb_dir}"
        )

    if not lmdb_dir.exists():
        raise FileNotFoundError(
            f"lmdb_dir does not exist: {lmdb_dir}. "
            f"Please ensure the data preparation step has been run."
        )

    lmdb_graph_dir = _resolve_graphs_dir(lmdb_dir)
    split_dir = _resolve_split_dir(lmdb_graph_dir, data_config_dict)

    # ------------------------------------------------------------------
    # Determine annotations
    # ------------------------------------------------------------------
    ckpt_configs = load_configs_from_checkpoint(args.checkpoint_path)
    training_kwargs = ckpt_configs.get("training_config", {})
    train_annotation = training_kwargs.get("train_annotation")

    if train_annotation is None:
        annotations_to_generate = data_config_dict.get("annotations_to_generate", ["all_classes"])
        train_annotation = annotations_to_generate[0] if annotations_to_generate else "all_classes"
        logger.info(
            f"train_annotation not found in checkpoint config; falling back to "
            f"data_config.annotations_to_generate[0]='{train_annotation}'"
        )

    target_annotation = "all_classes"
    expected_ann_col = annotation_column_name(target_annotation)

    logger.info(f"Encoder trained on: {train_annotation}")
    logger.info(f"Classification target annotation: {target_annotation}")

    # ------------------------------------------------------------------
    # Resolve annotation directories
    # ------------------------------------------------------------------
    annotation_dir = _resolve_targets_dir(
        split_dir,
        expected_ann_col,
        data_config=ckpt_configs["data_config"],
        target_annotation=target_annotation,
        targets_dir_override=args.targets_dir,
    )
    logger.info(f"Using LMDB graphs: {lmdb_graph_dir}")
    logger.info(f"Using split dir: {split_dir}")
    logger.info(f"Using class annotations: {annotation_dir}")

    fingerprint_dir = _resolve_fingerprint_targets_dir(
        split_dir,
        data_config=ckpt_configs["data_config"],
        targets_dir_override=args.fingerprint_targets_dir,
    )
    logger.info(f"Using fingerprint annotations: {fingerprint_dir}")

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    logger.info("Loading model from checkpoint...")
    model, model_type, checkpoint_target_names, bounds, extract_fn, embed_dim = (
        load_model(args.checkpoint_path, args.device, embedding_source="head")
    )
    logger.info(
        f"Loaded {model_type} checkpoint. Embedding source='head', "
        f"embedding_dim={embed_dim}."
    )

    if model_type != "pretrain":
        logger.warning(
            f"Checkpoint type is '{model_type}', but this script is designed for "
            f"pretrained encoder checkpoints. Results may be unexpected."
        )

    # ------------------------------------------------------------------
    # Resolve target classes
    # ------------------------------------------------------------------
    if args.target_classes is not None:
        target_names = args.target_classes
        if expected_ann_col == "mol_annotation_all_classes":
            invalid = [c for c in target_names if c not in FLAT_CLASSES]
            if invalid:
                raise ValueError(
                    f"Invalid target classes not found in FLAT_CLASSES: {invalid}. "
                    f"Available classes: {FLAT_CLASSES}"
                )
        elif expected_ann_col.startswith("mol_annotation_class_"):
            available_class = expected_ann_col.replace("mol_annotation_class_", "")
            invalid = [c for c in target_names if c != available_class]
            if invalid:
                raise ValueError(
                    f"Invalid target classes for annotation '{target_annotation}': {invalid}. "
                    f"Available class: {available_class}"
                )
        else:
            raise ValueError(
                f"Target class evaluation is not supported for annotation type "
                f"'{target_annotation}'. Expected 'all_classes' or 'class_*', but got "
                f"an unexpected annotation column '{expected_ann_col}'."
            )
    else:
        if expected_ann_col == "mol_annotation_all_classes":
            target_names = FLAT_CLASSES
        elif expected_ann_col.startswith("mol_annotation_class_"):
            target_names = [expected_ann_col.replace("mol_annotation_class_", "")]
        else:
            raise ValueError(
                f"Cannot infer target classes for annotation type '{target_annotation}'. "
                f"Got unexpected annotation column '{expected_ann_col}'. "
                f"Expected 'all_classes' or 'class_*'."
            )

    if checkpoint_target_names is not None and checkpoint_target_names != target_names:
        logger.warning(
            f"Checkpoint target_names ({len(checkpoint_target_names)}) differ from "
            f"annotation-derived target_names ({len(target_names)}). "
            f"Using annotation-derived names for evaluation."
        )

    logger.info(f"Target classes ({len(target_names)}): {target_names}")

    # ------------------------------------------------------------------
    # Extract embeddings (predicted fingerprints) and class labels
    # ------------------------------------------------------------------
    logger.info("Extracting predicted fingerprints and labels...")
    embeddings = {}
    ids_per_split = {}
    for split in ("train", "val", "test"):
        logger.info(f"  Processing {split}...")
        X, y, pt, ids = extract_embeddings(
            extract_fn,
            split_dir,
            annotation_dir,
            split,
            target_names,
            args.batch_size,
            args.device,
            annotation_type=target_annotation,
            data_config=token_data_config,
        )
        embeddings[split] = (X, y, pt)
        ids_per_split[split] = ids
        logger.info(
            f"  {split}: pred_fp={X.shape}, y={y.shape}, pt={pt.shape}, ids={ids.shape}"
        )

    # ------------------------------------------------------------------
    # Extract true fingerprints
    # ------------------------------------------------------------------
    logger.info("Extracting true fingerprints...")
    true_fp = {}
    pred_fp = {}
    for split in ("train", "val", "test"):
        X, _, _, _ = embeddings[split]
        pred_fp[split] = X.astype(np.float32)
        true_fp[split] = extract_true_fingerprints(
            fingerprint_dir, split, ids_per_split[split]
        )
        logger.info(
            f"  {split}: true_fp={true_fp[split].shape}, pred_fp={pred_fp[split].shape}"
        )

    # Validate shapes match
    for split in ("train", "val", "test"):
        if true_fp[split].shape != pred_fp[split].shape:
            raise ValueError(
                f"Shape mismatch in {split} split: true_fp shape {true_fp[split].shape} "
                f"does not match pred_fp shape {pred_fp[split].shape}. "
                f"Ensure the fingerprint annotation matches the model output dimension."
            )

    # Save fingerprint data for downstream analysis
    save_fingerprint_data(true_fp, pred_fp, ids_per_split, args.output_dir)

    # ------------------------------------------------------------------
    # Run ablation cases
    # ------------------------------------------------------------------
    case_names = {
        1: "case_1_pred_fp",
        2: "case_2_true_fp",
        3: "case_3_both_fp",
        4: "case_4_true_ablation",
    }

    all_case_metrics: Dict[int, Dict[str, dict]] = {}

    y_train = embeddings["train"][1]
    pt_train = embeddings["train"][2]
    y_val = embeddings["val"][1]
    pt_val = embeddings["val"][2]
    y_test = embeddings["test"][1]
    pt_test = embeddings["test"][2]

    for case_num in sorted(args.cases):
        case_name = case_names[case_num]
        case_output_dir = args.output_dir / case_name
        logger.info(f"\n{'='*60}\nRunning {case_name}\n{'='*60}")

        X_train_case, X_infer_case, y_train_case, pt_train_case = build_case_features(
            case_num, pred_fp, true_fp, y_train, pt_train
        )

        # For case 3, inference on train split should use pred_FP only
        X_train_predict = pred_fp["train"] if case_num == 3 else None

        per_class_metrics = run_case(
            case=case_num,
            case_name=case_name,
            X_train=X_train_case["train"],
            y_train=y_train_case,
            pt_train=pt_train_case,
            X_val=X_infer_case["val"],
            y_val=y_val,
            pt_val=pt_val,
            X_test=X_infer_case["test"],
            y_test=y_test,
            pt_test=pt_test,
            target_names=target_names,
            args=args,
            case_output_dir=case_output_dir,
            ids_per_split=ids_per_split,
            X_train_predict=X_train_predict,
        )
        all_case_metrics[case_num] = per_class_metrics

    # ------------------------------------------------------------------
    # Save combined results
    # ------------------------------------------------------------------
    logger.info("\nSaving combined results...")
    save_combined_results(
        all_case_metrics, target_names, args.eval_splits, args.output_dir
    )

    # ------------------------------------------------------------------
    # Run analysis for cases that infer on pred_FP (1-3)
    # ------------------------------------------------------------------
    if not args.no_run_analysis:
        analysis_script = args.analysis_script
        if analysis_script is None:
            # Default: look for script relative to project root
            project_root = Path(__file__).parent.parent
            analysis_script = project_root / "scripts" / "analyze_fp_ablation.py"

        if not analysis_script.exists():
            logger.warning(
                f"Analysis script not found at {analysis_script}. "
                f"Skipping automatic analysis. Pass --analysis-script to specify location."
            )
        else:
            for case_num in sorted(args.cases):
                if case_num == 4:
                    continue  # Case 4 infers on true_FP, skip encoder-error analysis
                case_name = case_names[case_num]
                case_dir = args.output_dir / case_name
                analysis_output_dir = args.output_dir / "analysis" / case_name
                analysis_output_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    sys.executable,
                    str(analysis_script),
                    "--results-dir", str(case_dir),
                    "--fingerprint-data-dir", str(args.output_dir / "fingerprint_data"),
                    "--output-dir", str(analysis_output_dir),
                    "--case-name", case_name,
                ]
                logger.info(f"Running analysis for {case_name}: {' '.join(cmd)}")
                try:
                    subprocess.run(cmd, check=True)
                    logger.info(f"Analysis completed for {case_name}")
                except subprocess.CalledProcessError as exc:
                    logger.error(f"Analysis failed for {case_name}: {exc}")

    logger.info(f"\nAll done. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
