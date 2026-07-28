#!/usr/bin/env python
"""Run TabPFN/TabICL inference on a chromatogram using pre-fitted classifiers.

This script loads a frozen spectral encoder from a checkpoint, extracts embeddings
from an MSDIAL-format chromatogram, and runs pre-fitted TabPFN/TabICL classifiers
on those embeddings to produce per-class probability scores.
"""

import argparse
import glob
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.common_tabpfn import (
    _filter_kwargs,
    _get_safe_cname,
    _predict_proba_with_fallback,
    embed_tokens,
    fit_tab_classifiers,
    load_classifier,
    load_configs_from_checkpoint,
    load_model,
)
from src.configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from src.data.mol_annotation import FLAT_CLASSES
from src.inference.main import _prepare_chromatogram
from src.model.checkpoint_metadata import resolve_checkpoint_metadata

logger = logging.getLogger(__name__)


def _infer_target_names_from_dir(classifiers_dir: Path, backend: str) -> list[str]:
    """Infer target class names from saved classifier files in the directory.

    Scans for classifier files (single and instance) and their metadata to
    extract the original class names. Falls back to filename parsing if no
    metadata is available.
    """
    ext = "pkl" if backend in ("tabicl", "tabfm") else "tabpfn_fit"
    class_names = set()

    # 1. Try metadata files first (contains exact class_name)
    for meta_path in classifiers_dir.glob("class_*.json"):
        try:
            with open(meta_path) as fh:
                meta = json.load(fh)
            if "class_name" in meta:
                class_names.add(meta["class_name"])
        except (json.JSONDecodeError, OSError):
            continue

    # 2. Fallback: parse filenames
    # Patterns:
    #   class_{safe_name}.{ext}
    #   class_{safe_name}_instance_####.{ext}
    #   class_{safe_name}_instance_####.npy
    single_pattern = re.compile(rf"^class_(.+?)\.{re.escape(ext)}$")
    instance_pattern = re.compile(rf"^class_(.+?)_instance_\d+\.(?:{re.escape(ext)}|npy)$")

    for path in classifiers_dir.iterdir():
        if not path.is_file():
            continue
        m = single_pattern.match(path.name) or instance_pattern.match(path.name)
        if m:
            class_names.add(m.group(1))

    if not class_names:
        raise ValueError(
            f"Could not infer target classes from {classifiers_dir}. "
            f"No classifier files (*.{ext} or *.npy) or metadata (*.json) found. "
            f"Please provide --target-classes explicitly."
        )
    return sorted(class_names)


def _find_single_classifier(classifiers_dir: Path, safe_name: str, backend: str) -> Path | None:
    ext = "pkl" if backend in ("tabicl", "tabfm") else "tabpfn_fit"
    path = classifiers_dir / f"class_{safe_name}.{ext}"
    return path if path.exists() else None


def _find_instance_classifiers(classifiers_dir: Path, safe_name: str, backend: str) -> list[Path]:
    ext = "pkl" if backend in ("tabicl", "tabfm") else "tabpfn_fit"
    return sorted(classifiers_dir.glob(f"class_{safe_name}_instance_*.{ext}"))


def _find_instance_npy_files(classifiers_dir: Path, safe_name: str) -> list[Path]:
    return sorted(classifiers_dir.glob(f"class_{safe_name}_instance_*.npy"))


def _manifest_instance_paths(
    manifest_path: Path,
    manifest_instances: dict[str, list[Path]],
    class_name: str,
    classifiers_dir: Path,
    backend: str,
) -> list[Path]:
    """Return only the current run's instances and reject legacy fallbacks."""
    if class_name not in manifest_instances or not manifest_instances[class_name]:
        raise ValueError(
            f"Independent-binary manifest {manifest_path} has no instance artifacts "
            f"for class {class_name!r}. Refit with output_mode=independent_binary "
            "to create a complete manifest before running chromatogram inference."
        )

    declared = {path.resolve() for path in manifest_instances[class_name]}
    safe_name = _get_safe_cname(class_name)
    discovered = [
        _find_single_classifier(classifiers_dir, safe_name, backend),
        *_find_instance_classifiers(classifiers_dir, safe_name, backend),
        *_find_instance_npy_files(classifiers_dir, safe_name),
    ]
    legacy = [path for path in discovered if path is not None and path.resolve() not in declared]
    if legacy:
        raise ValueError(
            f"Independent-binary manifest {manifest_path} is active for class "
            f"{class_name!r}, but legacy/unversioned classifier artifacts were found: "
            f"{[str(path) for path in legacy]}. Refusing to use them; remove the "
            "stale artifacts or refit with output_mode=independent_binary."
        )
    return manifest_instances[class_name]


def _average_instance_predictions(
    instance_paths: list[Path],
    X: np.ndarray,
    batch_size: int,
    class_name: str,
    backend: str,
    device: str,
) -> np.ndarray:
    probs_list = []
    for i, path in enumerate(instance_paths):
        clf = load_classifier(path, backend, device)
        probs = _predict_proba_with_fallback(
            clf, X, batch_size, class_name, instance_idx=i, split_name="chromatogram"
        )
        probs_list.append(probs)
        del clf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    stacked = np.stack(probs_list, axis=0)
    return stacked.mean(axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Run TabPFN/TabICL inference on a chromatogram using pre-fitted classifiers."
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        required=True,
        help="Directory with best_model.ckpt, configs_used.json, etc.",
    )
    parser.add_argument(
        "--fitted-classifiers-dir",
        type=Path,
        required=True,
        help="Directory containing saved classifiers (e.g., tabpfn_results/fitted_classifiers/)",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Chromatogram file path(s) or glob pattern(s) (MSDIAL format).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="tabpfn_chromatogram_results",
        help="Output base path (without extension).",
    )
    parser.add_argument(
        "--backend",
        choices=["tabpfn", "tabicl", "tabfm"],
        default="tabicl",
        help="Backend used to save the classifiers.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device for the encoder.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for GNN embedding extraction.",
    )
    parser.add_argument(
        "--predict-batch-size",
        type=int,
        default=4096,
        help="Batch size for classifier predict_proba.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Positive threshold (recorded for reference; scores are probabilities).",
    )
    parser.add_argument(
        "--embedding-source",
        choices=["encoder", "head", "last_hidden_layer"],
        default="head",
        help="Source of embeddings to feed to the classifier.",
    )
    parser.add_argument(
        "--target-classes",
        nargs="+",
        default=None,
        help="Space-separated class names to predict. If omitted, classes are taken from the checkpoint (if available) or inferred from the fitted-classifiers-dir.",
    )
    parser.add_argument(
        "--auto-fit",
        action="store_true",
        help="If fitted classifiers are missing, automatically fit them using the training data.",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=None,
        help="Path to the YAML data config (required when --auto-fit is used).",
    )
    parser.add_argument(
        "--max-context-size",
        type=int,
        default=20000,
        help="Max samples in TabPFN/TabICL context per class (used with --auto-fit).",
    )
    parser.add_argument(
        "--balance-ratio",
        type=float,
        default=1.0,
        help="Ratio of negatives to positives in context (used with --auto-fit).",
    )
    parser.add_argument(
        "--negatives-per-instance",
        type=int,
        default=50000,
        help="Max negatives per ensemble instance (used with --auto-fit).",
    )
    parser.add_argument(
        "--neg-ensemble-seed",
        type=int,
        default=42,
        help="Base RNG seed for negative ensemble shuffling (used with --auto-fit).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    if not args.fitted_classifiers_dir.exists():
        raise FileNotFoundError(
            f"--fitted-classifiers-dir does not exist: {args.fitted_classifiers_dir}"
        )

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    manifest_path = args.checkpoint_path / "tabpfn_manifest.json"
    manifest = None
    manifest_instances: dict[str, list[Path]] = {}
    if manifest_path.exists():
        with open(manifest_path) as fh:
            manifest = json.load(fh)
        if manifest.get("mode") != "independent_binary" or manifest.get("schema") != "tabpfn_independent_binary" or manifest.get("completion") != "complete":
            raise ValueError(f"Unsupported or incomplete TabPFN manifest at {manifest_path}: mode={manifest.get('mode')!r}, schema={manifest.get('schema')!r}, completion={manifest.get('completion')!r}.")
        for item in manifest["classes"]:
            paths = [args.checkpoint_path / p for p in item["instances"]]
            if not paths or not all(p.exists() for p in paths):
                raise FileNotFoundError(f"TabPFN manifest references missing instance artifacts for class {item['class_name']!r}: {paths}")
            manifest_instances[item["class_name"]] = paths
        manifest_targets = manifest["target_order"]
    else:
        manifest_targets = None
        if args.backend == "tabpfn":
            raise FileNotFoundError(
                f"Independent-binary TabPFN manifest is required at {manifest_path}; refusing to load legacy/globbed categorical artifacts."
            )

    logger.info("Loading model from checkpoint...")
    model, model_type, target_names, bounds, extract_fn, embed_dim = load_model(
        args.checkpoint_path, args.device, args.embedding_source
    )

    if manifest_targets is not None:
        if args.target_classes is not None and args.target_classes != manifest_targets:
            raise ValueError(f"--target-classes {args.target_classes!r} does not match manifest target_order {manifest_targets!r}.")
        target_names = manifest_targets
    elif args.target_classes is not None:
        target_names = args.target_classes
        logger.info(f"Using target classes from CLI: {target_names}")
    elif target_names is None:
        logger.info(
            "Checkpoint has no target_classes; attempting inference from fitted classifiers directory..."
        )
        try:
            target_names = _infer_target_names_from_dir(
                args.fitted_classifiers_dir, args.backend
            )
            logger.info(f"Inferred target classes from directory: {target_names}")
        except ValueError:
            target_names = FLAT_CLASSES
            logger.info(
                f"Could not infer classes from {args.fitted_classifiers_dir} (directory empty or no files). "
                f"Falling back to all {len(FLAT_CLASSES)} classes (FLAT_CLASSES)."
            )

    if not target_names:
        raise ValueError(
            f"No target classes available. Checkpoint at {args.checkpoint_path} "
            f"has no target_classes, and none were provided via --target-classes "
            f"or found in {args.fitted_classifiers_dir}."
        )

    logger.info(
        f"Loaded {model_type} checkpoint. targets={len(target_names)}, "
        f"embedding_source='{args.embedding_source}', embed_dim={embed_dim}."
    )

    # ------------------------------------------------------------------
    # Auto-fit classifiers if missing
    # ------------------------------------------------------------------
    missing_classes = []
    for class_name in target_names:
        if manifest_targets is not None:
            if class_name not in manifest_instances:
                missing_classes.append(class_name)
            continue
        safe_name = _get_safe_cname(class_name)
        has_single = _find_single_classifier(
            args.fitted_classifiers_dir, safe_name, args.backend
        ) is not None
        has_instance = len(
            _find_instance_classifiers(
                args.fitted_classifiers_dir, safe_name, args.backend
            )
        ) > 0
        has_npy = len(
            _find_instance_npy_files(args.fitted_classifiers_dir, safe_name)
        ) > 0
        if not (has_single or has_instance or has_npy):
            missing_classes.append(class_name)

    if missing_classes:
        if args.auto_fit:
            if args.data_config is None:
                raise ValueError(
                    f"--auto-fit requires --data-config to load training data. "
                    f"Missing classifiers for: {missing_classes}"
                )
            logger.info(
                f"Auto-fitting classifiers for {len(missing_classes)} missing classes: "
                f"{missing_classes}"
            )
            fit_tab_classifiers(
                checkpoint_path=args.checkpoint_path,
                data_config_path=args.data_config,
                fitted_classifiers_dir=args.fitted_classifiers_dir,
                target_classes=target_names,
                backend=args.backend,
                device=args.device,
                batch_size=args.batch_size,
                predict_batch_size=args.predict_batch_size,
                max_context_size=args.max_context_size,
                balance_ratio=args.balance_ratio,
                negatives_per_instance=args.negatives_per_instance,
                neg_ensemble_seed=args.neg_ensemble_seed,
                embedding_source=args.embedding_source,
            )
            logger.info("Auto-fit complete.")
        else:
            logger.warning(
                f"Missing classifiers for {len(missing_classes)} classes: {missing_classes}. "
                f"Use --auto-fit to fit them automatically, or --data-config + --auto-fit."
            )

    # ------------------------------------------------------------------
    # 2. Reconstruct data_cfg (load_model does not return it)
    # ------------------------------------------------------------------
    configs = load_configs_from_checkpoint(args.checkpoint_path)
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]

    is_finetuned = resolve_checkpoint_metadata(
        Path(args.checkpoint_path) / "best_model.ckpt"
    ).stage == "finetune"
    if is_finetuned:
        data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))
    else:
        data_cfg = EncoderPretrainDataConfig(
            **_filter_kwargs(EncoderPretrainDataConfig, data_kwargs)
        )

    # ------------------------------------------------------------------
    # Expand input glob patterns
    # ------------------------------------------------------------------
    input_files = []
    for pattern in args.input:
        matches = glob.glob(pattern, recursive=True)
        if not matches:
            raise FileNotFoundError(
                f"No files matched input pattern: {pattern}"
            )
        input_files.extend(matches)
    input_files = sorted(set(str(Path(p).resolve()) for p in input_files))
    if not input_files:
        raise ValueError("No input files found after expanding glob patterns.")

    output_base = Path(args.output)
    if len(input_files) > 1:
        output_base.mkdir(parents=True, exist_ok=True)

    for chromatogram_path in input_files:
        logger.info(f"Processing chromatogram: {chromatogram_path}")

        if len(input_files) > 1:
            file_output_base = output_base / Path(chromatogram_path).stem
        else:
            file_output_base = output_base

        # ------------------------------------------------------------------
        # 3. Prepare chromatogram
        # ------------------------------------------------------------------
        logger.info("Preparing chromatogram...")
        chromatogram_all, chromatogram_filtered, chromatogram_ready = _prepare_chromatogram(
            chromatogram_path, bounds
        )
        logger.info(
            f"Chromatogram: all={chromatogram_all.height}, "
            f"filtered={chromatogram_filtered.height}, ready={chromatogram_ready.height}"
        )

        # ------------------------------------------------------------------
        # 4. Extract embeddings from tokenized chromatogram rows
        # ------------------------------------------------------------------
        if chromatogram_ready.height > 0:
            logger.info(
                f"Extracting embeddings for {chromatogram_ready.height} tokenized spectra..."
            )
            embeddings, spectrum_ids = embed_tokens(
                extract_fn,
                chromatogram_ready,
                data_cfg,
                model.encoder.mask_logic,
                args.batch_size,
                args.device,
                inference=True,
            )
            logger.info(
                f"Embeddings shape: {embeddings.shape}, spectrum_ids: {spectrum_ids.shape}"
            )
        else:
            logger.warning("No tokenized spectra in the ready chromatogram.")
            embeddings = np.empty((0, embed_dim), dtype=np.float32)
            spectrum_ids = np.empty(0, dtype=np.int64)

        # ------------------------------------------------------------------
        # 6. Predict per class using pre-fitted classifiers
        # ------------------------------------------------------------------
        results_dict: dict[str, np.ndarray] = {"spectrum_id": spectrum_ids}

        for class_name in target_names:
            safe_name = _get_safe_cname(class_name)
            logger.info(f"Predicting class: {class_name} (safe_name={safe_name})")

            if manifest_targets is not None:
                single_path = None
                instance_paths = _manifest_instance_paths(
                    manifest_path,
                    manifest_instances,
                    class_name,
                    args.fitted_classifiers_dir,
                    args.backend,
                )
                npy_paths = []
            else:
                single_path = _find_single_classifier(
                    args.fitted_classifiers_dir, safe_name, args.backend
                )
                instance_paths = _find_instance_classifiers(
                    args.fitted_classifiers_dir, safe_name, args.backend
                )
                npy_paths = _find_instance_npy_files(
                    args.fitted_classifiers_dir, safe_name
                )

            probs = np.zeros(len(spectrum_ids), dtype=np.float32)

            if single_path is not None:
                logger.info(f"  Loading single classifier: {single_path}")
                clf = load_classifier(single_path, args.backend, args.device)
                probs = _predict_proba_with_fallback(
                    clf,
                    embeddings,
                    args.predict_batch_size,
                    class_name,
                    instance_idx=0,
                    split_name="chromatogram",
                )
                del clf
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elif instance_paths:
                logger.info(
                    f"  Averaging {len(instance_paths)} instance classifiers..."
                )
                probs = _average_instance_predictions(
                    instance_paths,
                    embeddings,
                    args.predict_batch_size,
                    class_name,
                    args.backend,
                    args.device,
                )
            elif npy_paths:
                logger.info(
                    f"  Averaging {len(npy_paths)} pre-computed instance predictions..."
                )
                stacked = np.stack([np.load(str(p)) for p in npy_paths], axis=0)
                probs = stacked.mean(axis=0).astype(np.float32)
                if len(probs) != len(spectrum_ids):
                    logger.warning(
                        f"  Pre-computed prediction length mismatch: expected {len(spectrum_ids)}, "
                        f"got {len(probs)}. Filling with zeros."
                    )
                    probs = np.zeros(len(spectrum_ids), dtype=np.float32)
            else:
                logger.warning(
                    f"  No classifier found for class '{class_name}' in "
                    f"{args.fitted_classifiers_dir}. Filling with zeros."
                )

            results_dict[f"score_{safe_name}"] = probs

        results = pl.DataFrame(results_dict)

        # ------------------------------------------------------------------
        # 7. Join with chromatogram_all (full trace) and apply bounds
        # ------------------------------------------------------------------
        logger.info("Joining with chromatogram_all and applying bounds...")
        df = chromatogram_all.join(results, on="spectrum_id", how="left")

        # Fill missing scores with 0.0 for spectra that did not produce graphs
        for class_name in target_names:
            safe_name = _get_safe_cname(class_name)
            score_col = f"score_{safe_name}"
            if score_col in df.columns:
                df = df.with_columns(
                    pl.col(score_col).fill_null(0.0).alias(score_col)
                )

        # Apply bounds: bring pass_bounds_* columns from the filtered chromatogram
        bounds_cols = [f"pass_bounds_{c}" for c in target_names]
        available_bounds_cols = [
            c for c in bounds_cols if c in chromatogram_filtered.columns
        ]
        if available_bounds_cols:
            df = df.join(
                chromatogram_filtered.select(["spectrum_id"] + available_bounds_cols),
                on="spectrum_id",
                how="left",
            )
            for class_name in target_names:
                safe_name = _get_safe_cname(class_name)
                score_col = f"score_{safe_name}"
                bound_col = f"pass_bounds_{class_name}"
                if bound_col in df.columns and score_col in df.columns:
                    df = df.with_columns(
                        pl.when(pl.col(bound_col) == False)
                        .then(pl.lit(-1.0))
                        .otherwise(pl.col(score_col))
                        .alias(score_col)
                    )

        # ------------------------------------------------------------------
        # 8. Save
        # ------------------------------------------------------------------
        file_output_base.parent.mkdir(parents=True, exist_ok=True)
        parquet_path = file_output_base.with_suffix(".parquet")
        xlsx_path = file_output_base.with_suffix(".xlsx")

        logger.info(f"Saving results to {parquet_path} and {xlsx_path}")
        df.write_parquet(parquet_path)
        df.write_excel(xlsx_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
