import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PyGDataLoader

import hrms_utils
from hrms_utils import hrms_core

# Import project-specific modules
from src.configs.definitions import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    GNNArchitectureConfig,
    MLPHeadConfig,
)
from src.data.graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from src.model.stage1_model import SpectralFingerprintRegressor
from src.training.trainer import load_weights
from src.common_tabpfn import load_configs_from_checkpoint, _filter_kwargs

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def load_pretrained_model(checkpoint_dir: Path, device: str):
    ckpt_path = checkpoint_dir / "best_model.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    configs = load_configs_from_checkpoint(checkpoint_dir)
    data_kwargs = configs["data_config"]
    model_kwargs = configs["model_config"]
    training_kwargs = configs.get("training_config", {})

    norm_vec = configs["norm_vec"]
    max_dbe = configs["max_dbe"]
    
    max_formula_vec = torch.tensor(norm_vec, dtype=torch.float32)
    max_dbe_val = float(max_dbe)

    if "architecture" in model_kwargs and isinstance(
        model_kwargs["architecture"], dict
    ):
        model_kwargs["architecture"] = GNNArchitectureConfig(
            **_filter_kwargs(GNNArchitectureConfig, model_kwargs["architecture"])
        )
    if "fingerprint_head" in model_kwargs and isinstance(
        model_kwargs["fingerprint_head"], dict
    ):
        model_kwargs["fingerprint_head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["fingerprint_head"])
        )
    if "projection_head" in model_kwargs and isinstance(
        model_kwargs["projection_head"], dict
    ):
        model_kwargs["projection_head"] = MLPHeadConfig(
            **_filter_kwargs(MLPHeadConfig, model_kwargs["projection_head"])
        )

    data_cfg = EncoderPretrainDataConfig(**_filter_kwargs(EncoderPretrainDataConfig, data_kwargs))
    model_cfg = PretrainEncoderConfig(**_filter_kwargs(PretrainEncoderConfig, model_kwargs))
    training_cfg = PretrainEncoderTrainingConfig(**_filter_kwargs(PretrainEncoderTrainingConfig, training_kwargs))

    model_cfg.architecture.formula_length = data_cfg.formula_length
    model_cfg.architecture.graph_type = data_cfg.graph_type

    fp_params = data_cfg.fingerprint_params
    target_dim = fp_params.fpSize if fp_params else model_cfg.fingerprint_dim

    model = SpectralFingerprintRegressor(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        target_dim=target_dim,
    )
    load_weights(model, str(ckpt_path), mode="strict")
    model.requires_grad_(False)
    model.eval()
    model.to(device)

    return model, data_cfg, training_cfg

def compute_per_sample_error(preds: torch.Tensor, targets: torch.Tensor, loss_type: str) -> np.ndarray:
    """Compute error (loss) per sample based on the training loss type."""
    if loss_type == "mse":
        error = F.mse_loss(preds, targets.float(), reduction='none').mean(dim=1)
    elif loss_type == "cosine":
        # Cosine loss: 1 - cosine_similarity
        if preds.shape[1] > 1: # if we have logits, we might need sigmoid? Wait, embedding vs fingerprint
            # For pretraining fingerprint, it uses CosineLoss which applies sigmoid
            probs = torch.sigmoid(preds)
            cos_sim = F.cosine_similarity(probs, targets.float(), dim=1)
            error = 1.0 - cos_sim
        else:
            error = 1.0 - F.cosine_similarity(preds, targets.float(), dim=1)
    elif loss_type == "bce":
        probs = torch.sigmoid(preds)
        error = F.binary_cross_entropy(probs, targets.float(), reduction='none').mean(dim=1)
    elif loss_type == "tanimoto":
        probs = torch.sigmoid(preds)
        dot_prod = (probs * targets).sum(dim=1)
        a_sq = (probs * probs).sum(dim=1)
        b_sq = (targets * targets).sum(dim=1)
        denom = a_sq + b_sq - dot_prod
        tanimoto = dot_prod / (denom + 1e-6)
        error = 1.0 - tanimoto
    else:
        # Fallback to MSE
        error = F.mse_loss(preds, targets.float(), reduction='none').mean(dim=1)
    
    return error.cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Path to checkpoint dir")
    parser.add_argument("--library-path", type=Path, default=Path("data/processed_data/combined_library.parquet"), help="Path to the original spectral library")
    parser.add_argument("--base-dataset-path", type=Path, help="Path to base_dataset.parquet (used to map spectrum_id to msp_index if needed)")
    parser.add_argument("--targets-dir", type=Path, required=True, help="Path to targets dir (where train.parquet is)")
    parser.add_argument("--graphs-dir", type=Path, required=True, help="Path to graphs dir (where train.lmdb is)")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results"), help="Output directory")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit number of batches per split for fast testing")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"Loading model from {args.checkpoint_dir}")
    model, data_cfg, training_cfg = load_pretrained_model(args.checkpoint_dir, device)
    loss_type = training_cfg.fingerprint_loss_type if training_cfg.train_annotation == "fingerprint" else training_cfg.embedding_loss_type

    logger.info(f"Recomputing spectral_information_score using hrms_utils (distance_metric='l2', ignore_hydrogens=True)")
    
    df_lib = pl.read_parquet(args.library_path)
    required_cols = ["precursor_formula_array", "cleaned_fragment_formulas", "msp_index"]
    for col in required_cols:
        assert col in df_lib.columns, f"Library must contain '{col}' column. Available columns: {df_lib.columns}"

    df_scores = df_lib.select(
        [
            "msp_index",
            pl.struct(
                [
                    pl.col("precursor_formula_array").alias("precursor_formula"),
                    pl.col("cleaned_fragment_formulas").alias("fragment_formulas"),
                ]
            )
            .spectral_info.spectral_info_score(distance_metric="l2", ignore_hydrogens=True)
            .alias("recomputed_info_score"),
        ]
    )

    if args.base_dataset_path:
        base_dataset = pl.read_parquet(args.base_dataset_path, columns=["spectrum_id", "msp_index"])
        df_scores = base_dataset.join(df_scores, on="msp_index", how="inner")
        join_key = "spectrum_id"
    else:
        # If no base_dataset_path, we assume the targets parquet has spectrum_id and we can somehow map it.
        # Actually targets parquet has spectrum_id. Let's see if we can just assume msp_index is in targets or base dataset is needed.
        base_dataset = pl.read_parquet(args.graphs_dir / "base_dataset.parquet", columns=["spectrum_id", "msp_index"])
        df_scores = base_dataset.join(df_scores, on="msp_index", how="inner")
        join_key = "spectrum_id"

    results_all = []

    for split in ["train", "val", "test"]:
        parquet_path = args.targets_dir / f"{split}.parquet"
        lmdb_path = args.graphs_dir / f"{split}.lmdb"

        if not parquet_path.exists() or not lmdb_path.exists():
            logger.warning(f"Split {split} not found. Skipping.")
            continue

        logger.info(f"Processing split: {split}")
        annotation_df = pl.read_parquet(parquet_path)
        
        # We need to know which annotation type to load
        # For pretraining it's usually "fingerprint"
        ann_type = training_cfg.train_annotation
        
        lmdb_ds = LMDBGraphDataset(str(lmdb_path), readonly=True)
        annotated_ds = AnnotatedLMDBGraphDataset(
            lmdb_dataset=lmdb_ds,
            annotation_df=annotation_df,
            annotation_type=ann_type,
        )
        loader = PyGDataLoader(annotated_ds, batch_size=256, shuffle=False, num_workers=4)

        all_ids = []
        all_errors = []
        all_mols = []

        with torch.no_grad():
            for i, batch in enumerate(loader):
                if args.max_batches and i >= args.max_batches:
                    break
                batch = batch.to(device)
                preds, _ = model(batch)
                error = compute_per_sample_error(preds, batch.y, loss_type)
                
                all_ids.extend(batch.spectrum_id.cpu().numpy().tolist())
                all_errors.extend(error.tolist())
                if hasattr(batch, 'mol_label'):
                    all_mols.extend(batch.mol_label.cpu().numpy().tolist())
                else:
                    all_mols.extend([-1] * len(error))

        df_res = pl.DataFrame({
            "spectrum_id": all_ids,
            "prediction_error": all_errors,
            "mol_label": all_mols,
            "split": [split] * len(all_ids)
        })

        # Join with recomputed info scores
        df_res = df_res.join(df_scores, on="spectrum_id", how="left")
        df_res = df_res.drop_nulls(subset=["recomputed_info_score", "prediction_error"])
        
        if len(df_res) == 0:
            logger.warning(f"No valid data for {split} after join.")
            continue

        results_all.append(df_res)

        # 1. Global correlation
        x = df_res["recomputed_info_score"].to_numpy()
        y = df_res["prediction_error"].to_numpy()
        
        if len(x) > 1:
            pearson_r, pearson_p = pearsonr(x, y)
            spearman_r, spearman_p = spearmanr(x, y)
        else:
            pearson_r, pearson_p, spearman_r, spearman_p = np.nan, np.nan, np.nan, np.nan

        logger.info(f"[{split}] Global Pearson r: {pearson_r:.4f} (p={pearson_p:.4e})")
        logger.info(f"[{split}] Global Spearman r: {spearman_r:.4f} (p={spearman_p:.4e})")

        # 2. Normalized per molecule correlation
        # Group by mol_label, remove those with < 2 examples
        # Normalize info score to mean 0 var 1
        df_mol = df_res.filter(pl.col("mol_label") != -1)
        if len(df_mol) > 0:
            df_norm = (
                df_mol.group_by("mol_label")
                .agg([
                    pl.col("recomputed_info_score"),
                    pl.col("prediction_error"),
                    pl.len().alias("count")
                ])
                .filter(pl.col("count") > 1)
                .explode(["recomputed_info_score", "prediction_error"])
                .with_columns([
                    ((pl.col("recomputed_info_score") - pl.col("recomputed_info_score").mean().over("mol_label")) /
                    pl.when(pl.col("recomputed_info_score").std().over("mol_label") == 0.0)
                    .then(1.0)
                    .otherwise(pl.col("recomputed_info_score").std().over("mol_label"))
                    .fill_null(1.0)).alias("norm_info_score")
                ])
                .drop_nulls(subset=["norm_info_score"])
            )

            if len(df_norm) > 1:
                xn = df_norm["norm_info_score"].to_numpy()
                yn = df_norm["prediction_error"].to_numpy()
                
                mol_pearson_r, mol_pearson_p = pearsonr(xn, yn)
                mol_spearman_r, mol_spearman_p = spearmanr(xn, yn)
                
                logger.info(f"[{split}] Per-mol Normalized Pearson r: {mol_pearson_r:.4f} (p={mol_pearson_p:.4e})")
                logger.info(f"[{split}] Per-mol Normalized Spearman r: {mol_spearman_r:.4f} (p={mol_spearman_p:.4e})")
            else:
                logger.info(f"[{split}] Not enough per-mol data for correlation.")

    # Save complete results
    if results_all:
        final_df = pl.concat(results_all)
        out_file = args.out_dir / "info_score_prediction_errors.parquet"
        final_df.write_parquet(out_file)
        logger.info(f"Saved results to {out_file}")
        
        # Save summary text
        with open(args.out_dir / "summary.txt", "w") as f:
            f.write(f"Analyzed {len(final_df)} total spectra.\n")
            f.write(f"Results saved to {out_file}\n")

if __name__ == "__main__":
    main()
