#!/usr/bin/env python
"""Run TabPFN/TabICL inference on a chromatogram using pre-fitted classifiers.

This script loads a frozen spectral encoder from a checkpoint, extracts embeddings
from an MSDIAL-format chromatogram, and runs pre-fitted TabPFN/TabICL classifiers
on those embeddings to produce per-class probability scores.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.common_tabpfn import (
    _filter_kwargs,
    _get_safe_cname,
    _predict_proba_with_fallback,
    embed_graphs,
    load_classifier,
    load_configs_from_checkpoint,
    load_model,
)
from src.configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from src.data.graph_building.graph_builder import get_graphs
from src.inference.main import _prepare_chromatogram

logger = logging.getLogger(__name__)


def _find_single_classifier(classifiers_dir: Path, safe_name: str, backend: str) -> Path | None:
    ext = "pkl" if backend == "tabicl" else "tabpfn_fit"
    path = classifiers_dir / f"class_{safe_name}.{ext}"
    return path if path.exists() else None


def _find_instance_classifiers(classifiers_dir: Path, safe_name: str, backend: str) -> list[Path]:
    ext = "pkl" if backend == "tabicl" else "tabpfn_fit"
    return sorted(classifiers_dir.glob(f"class_{safe_name}_instance_*.{ext}"))


def _find_instance_npy_files(classifiers_dir: Path, safe_name: str) -> list[Path]:
    return sorted(classifiers_dir.glob(f"class_{safe_name}_instance_*.npy"))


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
        type=str,
        required=True,
        help="Chromatogram file path (MSDIAL format).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="tabpfn_chromatogram_results",
        help="Output base path (without extension).",
    )
    parser.add_argument(
        "--backend",
        choices=["tabpfn", "tabicl"],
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
        choices=["encoder", "head"],
        default="head",
        help="Source of embeddings to feed to the classifier.",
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
    logger.info("Loading model from checkpoint...")
    model, model_type, target_names, bounds, extract_fn, embed_dim = load_model(
        args.checkpoint_path, args.device, args.embedding_source
    )
    if target_names is None:
        raise ValueError(
            f"Checkpoint at {args.checkpoint_path} has no target_classes. "
            f"Cannot determine which classifiers to load."
        )
    logger.info(
        f"Loaded {model_type} checkpoint. targets={len(target_names)}, "
        f"embedding_source='{args.embedding_source}', embed_dim={embed_dim}."
    )

    # ------------------------------------------------------------------
    # 2. Reconstruct data_cfg (load_model does not return it)
    # ------------------------------------------------------------------
    configs = load_configs_from_checkpoint(args.checkpoint_path)
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]

    is_finetuned = "encoder_architecture" in model_kwargs
    if is_finetuned:
        data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))
    else:
        data_cfg = EncoderPretrainDataConfig(
            **_filter_kwargs(EncoderPretrainDataConfig, data_kwargs)
        )

    # ------------------------------------------------------------------
    # 3. Prepare chromatogram
    # ------------------------------------------------------------------
    logger.info("Preparing chromatogram...")
    chromatogram_all, chromatogram_filtered, chromatogram_ready = _prepare_chromatogram(
        args.input, bounds
    )
    logger.info(
        f"Chromatogram: all={chromatogram_all.height}, "
        f"filtered={chromatogram_filtered.height}, ready={chromatogram_ready.height}"
    )

    # ------------------------------------------------------------------
    # 4. Build graphs
    # ------------------------------------------------------------------
    logger.info("Building graphs...")
    graphs = get_graphs(chromatogram_ready, data_cfg, inference=True)
    if not graphs:
        logger.warning("No graphs constructed from the ready chromatogram.")

    # ------------------------------------------------------------------
    # 5. Extract embeddings
    # ------------------------------------------------------------------
    if graphs:
        logger.info("Extracting embeddings...")
        embeddings, spectrum_ids = embed_graphs(
            extract_fn, graphs, args.batch_size, args.device
        )
        logger.info(
            f"Embeddings shape: {embeddings.shape}, spectrum_ids: {spectrum_ids.shape}"
        )
    else:
        embeddings = np.empty((0, embed_dim), dtype=np.float32)
        spectrum_ids = np.empty(0, dtype=np.int64)

    # ------------------------------------------------------------------
    # 6. Predict per class using pre-fitted classifiers
    # ------------------------------------------------------------------
    results_dict: dict[str, np.ndarray] = {"spectrum_id": spectrum_ids}

    for class_name in target_names:
        safe_name = _get_safe_cname(class_name)
        logger.info(f"Predicting class: {class_name} (safe_name={safe_name})")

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
    output_base = Path(args.output)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = output_base.with_suffix(".parquet")
    xlsx_path = output_base.with_suffix(".xlsx")

    logger.info(f"Saving results to {parquet_path} and {xlsx_path}")
    df.write_parquet(parquet_path)
    df.write_excel(xlsx_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
