import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
import yaml
from hrms_utils import (
    hrms_core,  # do not remove- registers the spectral information_score function in polars
)
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from src.common_tabpfn import (
    _build_data_config_for_lmdb,
    _filter_kwargs,
    _resolve_split_dir,
    _resolve_targets_dir,
    _resolve_tokens_dir,
    load_configs_from_checkpoint,
)

# Import project-specific modules
from src.configs.definitions import (
    EncoderPretrainDataConfig,
    EncoderArchitectureConfig,
    MLPHeadConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
)
from src.data.mol_annotation import EMBEDDING_DIMS, annotation_column_name
from src.data.token_dataloader import (
    AnnotatedLMDBTokenDataset,
    LMDBTokenDataset,
    TokenBatch,
)
from src.model.stage1_model import SpectralTokenRegressor
from src.training.trainer import load_weights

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
    max_peaks = configs.get("max_peaks")
    mask_logic = configs.get("mask_logic")
    if max_peaks is None:
        raise ValueError(
            f"featurizer_meta.json in {checkpoint_dir} is missing 'max_peaks'. "
            f"This field is required to instantiate token-based models. "
            f"Available keys: {list(configs.keys())}"
        )
    if mask_logic is None:
        raise ValueError(
            f"featurizer_meta.json in {checkpoint_dir} is missing 'mask_logic'. "
            f"This field is required to instantiate token-based models. "
            f"Available keys: {list(configs.keys())}"
        )

    max_formula_vec = torch.tensor(norm_vec, dtype=torch.float32)
    max_dbe_val = float(max_dbe)
    max_peaks_int = int(max_peaks)
    mask_logic_str = str(mask_logic)

    if "architecture" in model_kwargs and isinstance(
        model_kwargs["architecture"], dict
    ):
        model_kwargs["architecture"] = EncoderArchitectureConfig(
            **_filter_kwargs(EncoderArchitectureConfig, model_kwargs["architecture"])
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

    data_cfg = EncoderPretrainDataConfig(
        **_filter_kwargs(EncoderPretrainDataConfig, data_kwargs)
    )
    model_cfg = PretrainEncoderConfig(
        **_filter_kwargs(PretrainEncoderConfig, model_kwargs)
    )
    training_cfg = PretrainEncoderTrainingConfig(
        **_filter_kwargs(PretrainEncoderTrainingConfig, training_kwargs)
    )

    model_cfg.architecture.formula_length = data_cfg.formula_length

    train_ann = training_cfg.train_annotation
    if train_ann and train_ann in EMBEDDING_DIMS:
        target_dim = EMBEDDING_DIMS[train_ann]
    elif train_ann == "fingerprint":
        fp_params = data_cfg.fingerprint_params
        if fp_params is None:
            raise ValueError(
                f"train_annotation='fingerprint' but data_cfg.fingerprint_params is None. "
                f"data_config keys: {list(data_kwargs.keys())}"
            )
        target_dim = fp_params.fpSize
    else:
        target_dim = model_cfg.fingerprint_dim

    model = SpectralTokenRegressor(
        model_cfg,
        norm_vec_formula_elements=max_formula_vec,
        max_dbe_val=max_dbe_val,
        target_dim=target_dim,
        max_peaks=max_peaks_int,
        mask_logic=mask_logic_str,
    )
    load_weights(model, str(ckpt_path), mode="strict")
    model.requires_grad_(False)
    model.eval()

    # Drop projection head if present — we only need fingerprint logits for analysis.
    # This saves a small amount of GPU memory and compute during inference.
    if model.projection_head is not None:
        model.projection_head = None

    model.to(device)

    return model, data_cfg, training_cfg


def compute_per_sample_error(
    preds: torch.Tensor, targets: torch.Tensor, loss_type: str, train_annotation: str
) -> np.ndarray:
    """Compute error (loss) per sample based on the training loss type."""
    # Defensive: ensure targets are float and squeeze any spurious middle dim
    targets = targets.float()
    if targets.dim() == 3 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch in compute_per_sample_error: preds={preds.shape}, targets={targets.shape}. "
            f"loss_type={loss_type}, train_annotation={train_annotation}"
        )

    if loss_type == "mse":
        error = F.mse_loss(preds, targets, reduction="none").mean(dim=1)
    elif loss_type == "cosine":
        # Cosine loss: 1 - cosine_similarity
        if train_annotation == "fingerprint":
            # For pretraining fingerprint, it uses CosineLoss which applies sigmoid
            probs = torch.sigmoid(preds)
            error = 1.0 - F.cosine_similarity(probs, targets, dim=1)
        else:
            # For continuous embeddings, no sigmoid
            error = 1.0 - F.cosine_similarity(preds, targets, dim=1)
    elif loss_type == "mse_cosine":
        # For continuous embeddings, no sigmoid
        mse_error = F.mse_loss(preds, targets, reduction="none").mean(dim=1)
        cosine_error = 1.0 - F.cosine_similarity(preds, targets, dim=1)
        error = mse_error + cosine_error
    elif loss_type == "bce":
        probs = torch.sigmoid(preds)
        error = F.binary_cross_entropy(probs, targets, reduction="none").mean(dim=1)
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
        error = F.mse_loss(preds, targets, reduction="none").mean(dim=1)

    if error.dim() != 1:
        raise ValueError(
            f"Expected per-sample 1-D error tensor, got shape {error.shape}. "
            f"loss_type={loss_type}, preds_shape={preds.shape}, targets_shape={targets.shape}"
        )

    return error.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-dir", type=Path, required=True, help="Path to checkpoint dir"
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        required=True,
        help="Path to the YAML data config used during training",
    )
    parser.add_argument(
        "--library-path",
        type=Path,
        default=Path("data/processed_data/combined_library.parquet"),
        help="Path to the original spectral library",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis_results"),
        help="Output directory",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit number of batches per split for fast testing",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for inference (default: 32). Reduce this if you get CUDA OOM.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--empty-cache-every",
        type=int,
        default=50,
        help="Call torch.cuda.empty_cache() every N batches (default: 50). Set to 0 to disable.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, falling back to CPU.")
        device = "cpu"

    # 1. Resolve directories automatically
    with open(args.data_config, "r") as f:
        raw_config = yaml.safe_load(f)
    data_config_dict = raw_config.get("data_config", raw_config)

    lmdb_dir_str = data_config_dict.get("lmdb_dir")
    lmdb_dir = Path(lmdb_dir_str) if lmdb_dir_str else Path("data/lmdb_splits")
    tokens_dir = _resolve_tokens_dir(lmdb_dir)
    split_dir = _resolve_split_dir(tokens_dir, data_config_dict)

    ckpt_configs = load_configs_from_checkpoint(args.checkpoint_dir)
    training_kwargs = ckpt_configs.get("training_config", {})
    train_annotation = training_kwargs.get("train_annotation")

    if train_annotation is None:
        annotations_to_generate = data_config_dict.get(
            "annotations_to_generate", ["all_classes"]
        )
        train_annotation = (
            annotations_to_generate[0] if annotations_to_generate else "all_classes"
        )

    expected_ann_col = annotation_column_name(train_annotation)

    targets_dir = _resolve_targets_dir(
        split_dir,
        expected_ann_col,
        data_config=ckpt_configs["data_config"],
        target_annotation=train_annotation,
        targets_dir_override=None,
    )

    logger.info(f"Resolved tokens dir: {tokens_dir}")
    logger.info(f"Resolved split dir: {split_dir}")
    logger.info(f"Resolved targets dir: {targets_dir}")

    # 2. Load model
    logger.info(f"Loading model from {args.checkpoint_dir}")
    model, data_cfg, training_cfg = load_pretrained_model(args.checkpoint_dir, device)
    loss_type = (
        training_cfg.fingerprint_loss_type
        if training_cfg.train_annotation == "fingerprint"
        else training_cfg.embedding_loss_type
    )

    logger.info(
        f"Recomputing spectral_information_score using hrms_utils (distance_metric='l2', ignore_hydrogens=True)"
    )

    df_lib = pl.read_parquet(args.library_path)
    required_cols = [
        "precursor_formula_array",
        "cleaned_fragment_formulas",
        "msp_index",
    ]
    for col in required_cols:
        assert col in df_lib.columns, (
            f"Library must contain '{col}' column. Available columns: {df_lib.columns}"
        )

    df_scores = df_lib.select(
        [
            "msp_index",
            pl.struct(
                [
                    pl.col("precursor_formula_array").alias("precursor_formula"),
                    pl.col("cleaned_fragment_formulas").alias("fragment_formulas"),
                ]
            )
            .spectral_info.spectral_info_score(
                distance_metric="l2", ignore_hydrogens=True
            )
            .alias("recomputed_info_score"),
        ]
    )

    # The token LMDB does not embed ``mol_label``; we read it from the
    # base_dataset.parquet next to the tokens dir so we can preserve
    # per-molecule grouping (used for the per-molecule correlation analysis).
    base_dataset = pl.read_parquet(
        tokens_dir / "base_dataset.parquet",
        columns=["spectrum_id", "msp_index", "mol_label"],
    )
    df_scores = base_dataset.join(df_scores, on="msp_index", how="inner")
    sid_to_mol_label: dict[int, int] = {
        int(sid): int(ml)
        for sid, ml in zip(
            df_scores["spectrum_id"].to_numpy(),
            df_scores["mol_label"].to_numpy(),
        )
    }

    # Reconstruct the token data config (EncoderPretrainDataConfig) so we
    # can construct LMDBTokenDataset / AnnotatedLMDBTokenDataset.
    token_data_config = _build_data_config_for_lmdb(ckpt_configs["data_config"])

    results_all = []
    targets_all = []

    for split in ["train", "val", "test"]:
        parquet_path = targets_dir / f"{split}.parquet"
        lmdb_path = split_dir / f"{split}.lmdb"

        if not parquet_path.exists() or not lmdb_path.exists():
            logger.warning(f"Split {split} not found. Skipping.")
            continue

        logger.info(f"Processing split: {split}")
        annotation_df = pl.read_parquet(parquet_path)

        # We need to know which annotation type to load
        # For pretraining it's usually "fingerprint"
        ann_type = training_cfg.train_annotation

        lmdb_ds = LMDBTokenDataset(str(lmdb_path), token_data_config)
        annotated_ds = AnnotatedLMDBTokenDataset(
            lmdb_dataset=lmdb_ds,
            annotation_df=annotation_df,
            annotation_type=ann_type,
        )
        loader = DataLoader(
            annotated_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,  # avoid fork issues and extra memory from workers
            collate_fn=annotated_ds.collate,
        )

        all_ids = []
        all_errors = []
        all_mols = []
        all_targets = []

        with torch.no_grad():
            for i, batch in enumerate(loader):
                if args.max_batches and i >= args.max_batches:
                    break

                try:
                    assert isinstance(batch, TokenBatch)
                    batch = batch.to(device)
                    preds, _ = model(batch)
                    if batch.y is None:
                        raise RuntimeError(
                            f"TokenBatch for split '{split}' is missing 'y' (annotation_type="
                            f"{ann_type}). The LMDB / annotation pair is inconsistent."
                        )
                    error = compute_per_sample_error(
                        preds, batch.y, loss_type, train_annotation
                    )

                    sids = batch.spectrum_id.cpu().numpy().tolist()
                    all_ids.extend(sids)
                    all_errors.extend(error.tolist())
                    # ``mol_label`` is not stored in the token LMDB, so we
                    # look it up from base_dataset via spectrum_id. Fall back
                    # to -1 when the spectrum_id is not in the base dataset.
                    for sid in sids:
                        all_mols.append(sid_to_mol_label.get(int(sid), -1))

                    # Collect targets for UMAP analysis
                    y_targets = batch.y.cpu().numpy()
                    if y_targets.ndim == 3 and y_targets.shape[1] == 1:
                        y_targets = y_targets.squeeze(1)
                    all_targets.extend(y_targets.tolist())

                    # Explicit cleanup to help GPU memory fragmentation
                    del batch, preds, error
                    if (
                        device.startswith("cuda")
                        and args.empty_cache_every > 0
                        and (i + 1) % args.empty_cache_every == 0
                    ):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

                except torch.cuda.OutOfMemoryError as e:
                    logger.error(
                        f"CUDA OOM on batch {i} of split '{split}' with batch_size={args.batch_size}. "
                        f"Try reducing --batch-size (e.g. 1) or running on CPU with --device cpu. "
                        f"Original error: {e}"
                    )
                    raise

        df_res = pl.DataFrame(
            {
                "spectrum_id": all_ids,
                "prediction_error": all_errors,
                "mol_label": all_mols,
                "split": [split] * len(all_ids),
            }
        )

        # Join with recomputed info scores
        df_res = df_res.join(df_scores, on="spectrum_id", how="left")
        df_res = df_res.drop_nulls(subset=["recomputed_info_score", "prediction_error"])

        if len(df_res) == 0:
            logger.warning(f"No valid data for {split} after join.")
            continue

        results_all.append(df_res)

        # Save molecule targets for UMAP plotting
        df_targets = pl.DataFrame(
            {
                "spectrum_id": all_ids,
                "mol_label": all_mols,
                "target": all_targets,
                "split": [split] * len(all_ids),
            }
        )
        df_targets_unique = df_targets.group_by(["mol_label", "split"]).agg(
            pl.col("target").first()
        )
        targets_all.append(df_targets_unique)

        # Clear GPU memory between splits to reduce fragmentation
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            logger.info(f"Cleared CUDA cache after split '{split}'.")

        # 1. Global correlation
        x = df_res["recomputed_info_score"].to_numpy()
        y = df_res["prediction_error"].to_numpy()

        if len(x) > 1:
            pearson_r, pearson_p = pearsonr(x, y)
            spearman_r, spearman_p = spearmanr(x, y)
        else:
            pearson_r, pearson_p, spearman_r, spearman_p = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )

        logger.info(f"[{split}] Global Pearson r: {pearson_r:.4f} (p={pearson_p:.4e})")
        logger.info(
            f"[{split}] Global Spearman r: {spearman_r:.4f} (p={spearman_p:.4e})"
        )

        # 2. Per-molecule correlation
        # For each molecule with > 3 spectra, compute the correlation between
        # info_score and prediction_error within that molecule, then average
        # all those correlations.
        df_mol = df_res.filter(pl.col("mol_label") != -1)
        if len(df_mol) > 0:
            mol_groups = (
                df_mol.group_by("mol_label")
                .agg(
                    [
                        pl.col("recomputed_info_score"),
                        pl.col("prediction_error"),
                        pl.len().alias("count"),
                    ]
                )
                .filter(pl.col("count") > 3)
            )

            pearson_rs = []
            spearman_rs = []
            pearson_ps = []
            spearman_ps = []

            for row in mol_groups.iter_rows(named=True):
                x = np.array(row["recomputed_info_score"])
                y = np.array(row["prediction_error"])
                if len(x) >= 4 and len(x) == len(y):
                    # Skip constant info_score or prediction_error (zero variance)
                    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                        continue
                    pr, pp = pearsonr(x, y)
                    sr, sp = spearmanr(x, y)
                    if not (np.isnan(pr) or np.isnan(sr)):
                        pearson_rs.append(pr)
                        spearman_rs.append(sr)
                        pearson_ps.append(pp)
                        spearman_ps.append(sp)

            if pearson_rs:
                avg_pearson_r = float(np.mean(pearson_rs))
                avg_spearman_r = float(np.mean(spearman_rs))
                avg_pearson_p = float(np.mean(pearson_ps))
                avg_spearman_p = float(np.mean(spearman_ps))
                n_mols = len(pearson_rs)

                logger.info(
                    f"[{split}] Per-mol Pearson r (avg over {n_mols} mols): {avg_pearson_r:.4f} (p={avg_pearson_p:.4e})"
                )
                logger.info(
                    f"[{split}] Per-mol Spearman r (avg over {n_mols} mols): {avg_spearman_r:.4f} (p={avg_spearman_p:.4e})"
                )
            else:
                logger.info(
                    f"[{split}] Not enough per-mol data for correlation (need molecules with >3 spectra and non-constant values)."
                )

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

    if targets_all:
        final_targets_df = pl.concat(targets_all)
        targets_out_file = args.out_dir / "molecule_targets.parquet"
        final_targets_df.write_parquet(targets_out_file)
        logger.info(f"Saved molecule targets to {targets_out_file}")


if __name__ == "__main__":
    main()
