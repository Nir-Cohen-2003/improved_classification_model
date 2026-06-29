"""Retrieve molecules from PubChem using pretrained spectral encoder predictions.

1. Load a pretrained encoder (default: logs/gnn_pretrain/version_17).
2. Predict target embeddings for all spectra in a dataset split, preferring
   precomputed embeddings from ``<checkpoint_dir>/precomputed_embeddings/``.
3. Aggregate predictions across different spectra of the same molecule using multiple strategies.
4. For each molecule, query PubChem for isomers within a ppm mass tolerance.
5. Compute molecular embeddings for PubChem isomers and for the true molecule
   using ``mol_embed_service`` (e.g. Chemelon).
6. Rank all molecular embeddings by MSE distance and cosine similarity to the
   predicted spectrum embedding.
7. Report top-k recall, average rank, average relative rank, and average retrieval set size.

The true molecule is included in the candidate pool by default, but its
embedding is computed fresh via ``mol_embed_service``; the stored annotation
embedding from training is never used as a candidate.  Use ``--exclude-ground-truth``
to rank PubChem isomers only.

Example:
    pixi run python scripts/retrieval_from_pubchem.py \
        --checkpoint-dir logs/gnn_pretrain/version_17 \
        --split test \
        --output retrieval_results.json
"""

import argparse
import json
import logging
import math
import queue
import sys
import tempfile
import threading
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.embedding_cache import (
    get_cache_dir,
    get_embedding_column_name,
    load_embeddings_from_cache,
    writer_worker,
)

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from parallel_rdkit.fingerprint import FingerprintParams, get_fp_list

from src.common_tabpfn import (
    _build_data_config_for_lmdb,
    load_configs_from_checkpoint,
    load_model,
)
from src.configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from src.data.mol_annotation import (
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
)
from src.data.run_dir_manager import select_or_create_run_dir
from src.data.token_dataloader import (
    AnnotatedLMDBTokenDataset,
    LMDBTokenDataset,
    TokenBatch,
)

logger = logging.getLogger(__name__)

# Monoisotopic mass of common adducts (neutral-atom convention).
# For negative adducts the value is negative so that
#   neutral_mass = precursor_mz - adduct_mass
# becomes an addition.
PRECURSOR_TYPE_ADDUCT_MASS = {
    "[M+H]+": 1.007825,
    "[M+Na]+": 22.989769,
    "[M+K]+": 38.963707,
    "[M+Li]+": 7.016004,
    "[M-H]-": -1.007825,
    "[M+Cl]-": 34.968853,
    "[M+Br]-": 78.918338,
}

AGGREGATION_STRATEGIES = ["mean", "median", "density", "robust", "cluster"]


def _filter_kwargs(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    valid_keys = {f.name for f in fields(cls)}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def resolve_data_paths(
    checkpoint_dir: Path,
    base_lmdb_dir: Path,
    split: str,
) -> Tuple[Path, Path, Path, Path, str]:
    """Resolve LMDB, annotation, and base dataset paths from a checkpoint."""
    configs = load_configs_from_checkpoint(checkpoint_dir)
    data_cfg_dict = configs["data_config"]
    training_cfg_dict = configs.get("training_config", {})
    train_annotation = training_cfg_dict.get("train_annotation")
    if train_annotation is None:
        raise ValueError(
            f"train_annotation not found in {checkpoint_dir}/configs_used.json. "
            f"Cannot determine target embedding type."
        )

    spectral_library_path = Path(data_cfg_dict["spectral_library_path"]).resolve()

    # Reconstruct the dataclass used during training
    if "architecture" in configs.get("model_config", {}):
        data_cfg = EncoderPretrainDataConfig(
            **_filter_kwargs(EncoderPretrainDataConfig, data_cfg_dict)
        )
    else:
        data_cfg = FinetuneDataConfig(
            **_filter_kwargs(FinetuneDataConfig, data_cfg_dict)
        )

    # ``mask_logic`` now lives on the model config and is no longer a
    # field of the data config; ``select_or_create_run_dir`` requires it
    # for the token-LMDB cache fingerprint.
    mask_logic = configs.get("model_config", {}).get("mask_logic")
    if mask_logic is None:
        raise ValueError(
            f"mask_logic not found in {checkpoint_dir}/configs_used.json "
            f"under 'model_config'. The new token pipeline requires "
            f"mask_logic to be present on the model config."
        )

    run_dirs = select_or_create_run_dir(
        base_lmdb_dir, data_cfg, spectral_library_path, train_annotation, mask_logic
    )
    graph_dir = run_dirs["graph_dir"]
    split_dir = run_dirs["split_dir"]
    target_dir = run_dirs["lmdb_dir"]

    lmdb_path = split_dir / f"{split}.lmdb"
    annotation_path = target_dir / f"{split}.parquet"
    base_dataset_path = split_dir / f"{split}_base.parquet"

    if not lmdb_path.exists():
        raise FileNotFoundError(
            f"LMDB split not found: {lmdb_path}. "
            f"Expected after data preparation for checkpoint {checkpoint_dir}."
        )
    if not annotation_path.exists():
        raise FileNotFoundError(
            f"Annotation parquet not found: {annotation_path}. "
            f"Expected target annotations for '{train_annotation}'."
        )
    if not base_dataset_path.exists():
        # Fallback to graph_dir base_dataset.parquet (older layout)
        base_dataset_path = graph_dir / "base_dataset.parquet"
        if not base_dataset_path.exists():
            raise FileNotFoundError(
                f"Base dataset parquet not found: {base_dataset_path}."
            )

    return (
        lmdb_path,
        annotation_path,
        base_dataset_path,
        target_dir,
        train_annotation,
    )


def load_precomputed_embeddings(
    checkpoint_dir: Path,
    split: str,
    embed_dim: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load precomputed head embeddings if they exist.

    The training pipeline writes ``{split}_embeddings.parquet`` under
    ``checkpoint_dir/precomputed_embeddings/`` with columns ``spectrum_id``
    and ``head_output``.  This function returns ``(embeddings, spectrum_ids)``
    when that file exists and its shape matches ``embed_dim``; otherwise it
    returns ``None`` so the caller can fall back to live inference.
    """
    precomp_path = checkpoint_dir / "precomputed_embeddings" / f"{split}_embeddings.parquet"
    if not precomp_path.exists():
        return None

    logger.info(f"Found precomputed embeddings at {precomp_path}")
    df = pl.read_parquet(precomp_path)
    required = {"spectrum_id", "head_output"}
    missing = required - set(df.columns)
    if missing:
        logger.warning(
            f"Precomputed embeddings file missing columns {missing}; "
            "falling back to inference."
        )
        return None

    ids = df["spectrum_id"].to_numpy().astype(np.int64)
    emb = np.stack(df["head_output"].to_list()).astype(np.float32)
    if emb.shape[1] != embed_dim:
        logger.warning(
            f"Precomputed embedding dim {emb.shape[1]} does not match expected "
            f"{embed_dim}; falling back to inference."
        )
        return None

    logger.info(f"Loaded {len(emb)} precomputed embeddings (dim={embed_dim}).")
    return emb, ids


def run_inference(
    model: torch.nn.Module,
    extract_fn,
    lmdb_path: Path,
    annotation_path: Path,
    train_annotation: str,
    target_names: Optional[List[str]],
    batch_size: int,
    device: str,
    data_config: Optional[Union[EncoderPretrainDataConfig, FinetuneDataConfig]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model inference on a split and return (pred_embeddings, spectrum_ids)."""
    if data_config is None:
        raise ValueError(
            "run_inference requires a token data_config (FinetuneDataConfig or "
            "EncoderPretrainDataConfig) to open the token LMDB. Pass it via the "
            "data_config kwarg."
        )
    lmdb_ds = LMDBTokenDataset(str(lmdb_path), data_config)
    annotation_df = pl.read_parquet(annotation_path)

    ann_col = annotation_column_name(train_annotation)
    if ann_col not in annotation_df.columns:
        raise ValueError(
            f"Annotation column '{ann_col}' not found in {annotation_path}. "
            f"Available columns: {annotation_df.columns}"
        )

    annotated = AnnotatedLMDBTokenDataset(
        lmdb_dataset=lmdb_ds,
        annotation_df=annotation_df,
        annotation_type=train_annotation,
        target_classes=target_names,
        flat_classes=FLAT_CLASSES,
    )

    if len(annotated) == 0:
        raise ValueError(f"Dataset at {lmdb_path} has 0 samples.")

    loader = DataLoader(
        annotated,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=annotated.collate,
    )

    all_preds, all_ids = [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting spectra"):
            assert isinstance(batch, TokenBatch)
            batch = batch.to(device)
            pred = extract_fn(batch)
            all_preds.append(pred.cpu().numpy())
            all_ids.append(batch.spectrum_id.cpu().numpy())

    pred_arr = np.concatenate(all_preds).astype(np.float32)
    ids_arr = np.concatenate(all_ids).astype(np.int64)
    return pred_arr, ids_arr


def _geometric_median(
    embeddings: np.ndarray, eps: float = 1e-5, max_iter: int = 100
) -> np.ndarray:
    """Compute geometric median via Weiszfeld's algorithm.

    Args:
        embeddings: Array of shape (n, d).
        eps: Small constant to avoid division by zero.
        max_iter: Maximum number of iterations.

    Returns:
        Array of shape (d,) representing the geometric median.
    """
    if embeddings.shape[0] == 0:
        raise ValueError(
            f"Cannot compute geometric median on empty array with shape {embeddings.shape}."
        )
    median = np.median(embeddings, axis=0)
    for _ in range(max_iter):
        distances = np.linalg.norm(embeddings - median, axis=1)
        weights = 1.0 / (distances + eps)
        new_median = np.sum(embeddings * weights[:, np.newaxis], axis=0) / np.sum(
            weights
        )
        if np.linalg.norm(new_median - median) < eps:
            break
        median = new_median
    return median


def _density_weighted_mean(
    embeddings: np.ndarray, gamma: Optional[float] = None
) -> np.ndarray:
    """Compute density-weighted mean of embeddings.

    Args:
        embeddings: Array of shape (n, d).
        gamma: Bandwidth parameter for the Gaussian kernel. If None, computed from
            the median pairwise squared distance.

    Returns:
        Array of shape (d,) representing the density-weighted mean.
    """
    n = embeddings.shape[0]
    if n == 0:
        raise ValueError(
            f"Cannot compute density-weighted mean on empty array with shape {embeddings.shape}."
        )
    if n == 1:
        return embeddings[0].copy()

    # Pairwise squared Euclidean distances
    diff = embeddings[:, np.newaxis, :] - embeddings[np.newaxis, :, :]
    dists_sq = np.sum(diff**2, axis=2)

    # Median pairwise distance (upper triangle only, excluding diagonal)
    triu_idx = np.triu_indices(n, k=1)
    pairwise_dists_sq = dists_sq[triu_idx]

    if len(pairwise_dists_sq) == 0:
        return embeddings.mean(axis=0)

    median_pairwise_dist_sq = float(np.median(pairwise_dists_sq))
    if median_pairwise_dist_sq == 0.0:
        # All identical
        return embeddings.mean(axis=0)

    if gamma is None:
        gamma = 1.0 / (2.0 * median_pairwise_dist_sq)

    # Gaussian kernel
    K = np.exp(-gamma * dists_sq)
    rho = K.sum(axis=1)
    weights = rho / rho.sum()
    return np.sum(embeddings * weights[:, np.newaxis], axis=0)


def _robust_center(
    embeddings: np.ndarray, eps: float = 1e-6, max_iter: int = 5
) -> np.ndarray:
    """Compute robust center via iteratively reweighted mean.

    Args:
        embeddings: Array of shape (n, d).
        eps: Small constant to avoid division by zero.
        max_iter: Maximum number of iterations.

    Returns:
        Array of shape (d,) representing the robust center.
    """
    if embeddings.shape[0] == 0:
        raise ValueError(
            f"Cannot compute robust center on empty array with shape {embeddings.shape}."
        )
    center = embeddings.mean(axis=0)
    for _ in range(max_iter):
        distances = np.linalg.norm(embeddings - center, axis=1)
        weights = 1.0 / (distances + eps)
        center = np.sum(embeddings * weights[:, np.newaxis], axis=0) / np.sum(weights)
    return center


def _cluster_consensus(
    embeddings: np.ndarray, keep_frac: float = 0.6
) -> np.ndarray:
    """Compute cluster consensus by keeping the most central fraction of embeddings.

    Args:
        embeddings: Array of shape (n, d).
        keep_frac: Fraction of embeddings to keep based on centrality.

    Returns:
        Array of shape (d,) representing the mean of the kept embeddings.
    """
    n = embeddings.shape[0]
    if n <= 2:
        return embeddings.mean(axis=0)

    # Pairwise distances
    diff = embeddings[:, np.newaxis, :] - embeddings[np.newaxis, :, :]
    dists = np.linalg.norm(diff, axis=2)

    mean_dists = dists.mean(axis=1)
    n_keep = max(1, min(n, int(np.ceil(n * keep_frac))))
    keep_idx = np.argsort(mean_dists)[:n_keep]
    return embeddings[keep_idx].mean(axis=0)


def build_molecule_df(
    base_df: pl.DataFrame,
    annotation_df: pl.DataFrame,
    pred_embeddings: np.ndarray,
    spectrum_ids: np.ndarray,
    train_annotation: str,
    molecule_id_col: str,
) -> pl.DataFrame:
    """Merge predictions with metadata and aggregate per molecule using multiple strategies."""
    # Build id -> prediction mapping
    id_to_pred = {int(sid): emb for sid, emb in zip(spectrum_ids, pred_embeddings)}

    # Select relevant columns from base dataset
    required_base_cols = ["spectrum_id", molecule_id_col, "exact_mass", "smiles"]
    missing_base = [c for c in required_base_cols if c not in base_df.columns]
    if missing_base:
        raise ValueError(
            f"Base dataset missing required columns: {missing_base}. "
            f"Available: {base_df.columns}"
        )

    # Optional precursor columns used to fall back when ``exact_mass`` is null
    # in the base dataset (the PubChem mass query needs a value per molecule).
    _precursor_mz_col = "precursor_mz"
    _precursor_type_col = "precursor_type"
    optional_base_cols = [_precursor_mz_col, _precursor_type_col]

    ann_col = annotation_column_name(train_annotation)
    if ann_col not in annotation_df.columns:
        raise ValueError(
            f"Annotation column '{ann_col}' not found. Available: {annotation_df.columns}"
        )

    # Merge base + annotation
    merged = base_df.select(required_base_cols + optional_base_cols).join(
        annotation_df.select(["spectrum_id", ann_col]),
        on="spectrum_id",
        how="inner",
    )

    # Attach predictions (only for spectra we successfully predicted)
    pred_list = [id_to_pred.get(int(sid)) for sid in merged["spectrum_id"]]
    pred_mask = [p is not None for p in pred_list]
    if not all(pred_mask):
        n_missing = len(pred_mask) - sum(pred_mask)
        logger.warning(
            f"{n_missing} spectra in base/annotation have no prediction "
            f"(likely filtered during inference). Dropping them."
        )
        merged = merged.filter(pl.Series(pred_mask))
        pred_list = [p for p in pred_list if p is not None]

    merged = merged.with_columns(
        pl.Series("pred_embedding", pred_list),
    )

    # ------------------------------------------------------------------
    # Aggregate per molecule using numpy (Polars cannot .mean() on Object arrays)
    # ------------------------------------------------------------------
    mol_ids_arr = merged[molecule_id_col].to_numpy()
    unique_mol_ids, inverse = np.unique(mol_ids_arr, return_inverse=True)

    pred_embeddings_stacked = np.stack(merged["pred_embedding"].to_list()).astype(
        np.float32
    )
    exact_masses_arr = merged["exact_mass"].to_numpy()
    smiles_arr = merged["smiles"].to_numpy()

    # Fallback: derive neutral monoisotopic mass from precursor info when
    # ``exact_mass`` is null/NaN in the base dataset.  The PubChem mass query
    # needs a value per molecule; without this fallback every query returns
    # zero candidates.  ``neutral_mass = precursor_mz - adduct_mass``
    # inverts the ionization step that produced the observed ion.
    if _precursor_mz_col in merged.columns and _precursor_type_col in merged.columns:
        precursor_mz_arr = merged[_precursor_mz_col].to_numpy()
        precursor_type_arr = merged[_precursor_type_col].to_list()
        # Polars converts null floats to NaN; treat NaN as missing.
        missing_mask = np.isnan(exact_masses_arr)
        n_missing = int(missing_mask.sum())
        n_filled = 0
        n_unknown = 0
        for i in np.where(missing_mask)[0]:
            pt = precursor_type_arr[i]
            pmz = precursor_mz_arr[i]
            if pt is None or pt not in PRECURSOR_TYPE_ADDUCT_MASS:
                n_unknown += 1
                continue
            if pmz is None or (isinstance(pmz, float) and np.isnan(pmz)):
                n_unknown += 1
                continue
            exact_masses_arr[i] = float(pmz) - PRECURSOR_TYPE_ADDUCT_MASS[pt]
            n_filled += 1
        n_remaining = n_missing - n_filled
        if n_missing > 0:
            logger.warning(
                f"exact_mass: {n_missing} missing rows; {n_filled} filled from "
                f"precursor_mz/precursor_type; {n_unknown} had unknown/missing "
                f"precursor info; {n_remaining} still missing and will be dropped."
            )

    n_mols = len(unique_mol_ids)
    embed_dim = pred_embeddings_stacked.shape[1]

    strategy_embeddings: Dict[str, np.ndarray] = {
        strategy: np.zeros((n_mols, embed_dim), dtype=np.float32)
        for strategy in AGGREGATION_STRATEGIES
    }

    for i in range(n_mols):
        mask = inverse == i
        group = pred_embeddings_stacked[mask]
        strategy_embeddings["mean"][i] = group.mean(axis=0)
        strategy_embeddings["median"][i] = np.median(group, axis=0)
        strategy_embeddings["density"][i] = _density_weighted_mean(group)
        strategy_embeddings["robust"][i] = _robust_center(group)
        strategy_embeddings["cluster"][i] = _cluster_consensus(group)

    # Take first occurrence for non-predicted columns
    first_idx = np.zeros(n_mols, dtype=np.int64)
    for i in range(n_mols):
        first_idx[i] = int(np.where(inverse == i)[0][0])

    data: Dict[str, Any] = {
        molecule_id_col: unique_mol_ids,
        "exact_mass": exact_masses_arr[first_idx],
        "smiles": smiles_arr[first_idx],
    }
    for strategy in AGGREGATION_STRATEGIES:
        data[f"embedding_{strategy}"] = list(strategy_embeddings[strategy])

    mol_df = pl.DataFrame(data)

    # Filter out rows with missing essential data
    mol_df = mol_df.filter(
        pl.col("smiles").is_not_null()
        & pl.col("exact_mass").is_not_null()
        & pl.col("exact_mass").is_not_nan()
    )

    return mol_df


def query_pubchem_for_batch(
    pubchem_path: Path,
    exact_masses: np.ndarray,
    ppm_tolerance: float,
) -> Dict[int, pl.DataFrame]:
    """Query PubChem for isomers for a batch of molecules.

    Returns a dict mapping batch_index -> Polars DataFrame of isomers
    with columns [CID, SMILES, monoisotopic_mass, Formula].
    """
    if len(exact_masses) == 0:
        return {}

    batch_min = float(exact_masses.min() * (1 - ppm_tolerance / 1e6))
    batch_max = float(exact_masses.max() * (1 + ppm_tolerance / 1e6))

    # Lazy scan with mass filter; Polars will prune row groups via column statistics
    pubchem_lazy = pl.scan_parquet(str(pubchem_path))
    candidates = pubchem_lazy.filter(
        (pl.col("monoisotopic_mass") >= batch_min)
        & (pl.col("monoisotopic_mass") <= batch_max)
    ).select(["CID", "SMILES", "monoisotopic_mass", "Formula"]).collect()

    # Convert to numpy for fast per-query filtering
    pc_mass = candidates["monoisotopic_mass"].to_numpy()
    pc_smiles = candidates["SMILES"].to_list()
    pc_cid = candidates["CID"].to_list()
    pc_formula = candidates["Formula"].to_list()

    # Use searchsorted for O(log N) per-query lookup (pc_mass is sorted)
    sorted_idx = np.argsort(pc_mass, kind="stable")
    pc_mass_sorted = pc_mass[sorted_idx]

    result: Dict[int, pl.DataFrame] = {}
    for i, q_mass in enumerate(exact_masses):
        tol = q_mass * ppm_tolerance / 1e6
        lo = int(np.searchsorted(pc_mass_sorted, q_mass - tol, side="left"))
        hi = int(np.searchsorted(pc_mass_sorted, q_mass + tol, side="right"))
        idxs = sorted_idx[lo:hi]
        if len(idxs) == 0:
            result[i] = pl.DataFrame(
                {
                    "CID": [],
                    "SMILES": [],
                    "monoisotopic_mass": [],
                    "Formula": [],
                },
                schema={
                    "CID": pl.Int64,
                    "SMILES": pl.Utf8,
                    "monoisotopic_mass": pl.Float64,
                    "Formula": pl.Utf8,
                },
            )
        else:
            result[i] = pl.DataFrame(
                {
                    "CID": [pc_cid[j] for j in idxs],
                    "SMILES": [pc_smiles[j] for j in idxs],
                    "monoisotopic_mass": [pc_mass[j] for j in idxs],
                    "Formula": [pc_formula[j] for j in idxs],
                }
            )

    return result


def sanitize_and_deduplicate_smiles(smiles_list: List[Optional[str]]) -> List[str]:
    """Sanitize SMILES and return only unique, valid ones."""
    from parallel_rdkit.mol import sanitize_smiles_parallel

    # Filter out None/empty entries before sanitization
    safe = [s if s is not None else "" for s in smiles_list]
    sanitized = sanitize_smiles_parallel(safe)
    seen = set()
    out = []
    for s in sanitized:
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def compute_embeddings_for_smiles(
    smiles_list: List[str],
    model_name: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Compute embeddings via mol_embed_service."""
    if not smiles_list:
        expected_dim = EMBEDDING_DIMS.get(model_name, 2048)
        return np.zeros((0, expected_dim), dtype=np.float32)

    try:
        from mol_embed_service import embed_smiles
    except ImportError as exc:
        raise ImportError(
            f"mol_embed_service is required for embedding type '{model_name}'. "
            "Ensure it is installed in the pixi environment."
        ) from exc

    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
        temp_path = tmp.name

    try:
        embed_smiles(
            smiles_list=smiles_list,
            model=model_name,
            output_path=temp_path,
            batch_size=batch_size,
            device=device,
        )
        embeddings = np.load(temp_path).astype(np.float32)
    finally:
        Path(temp_path).unlink(missing_ok=True)

    expected_dim = EMBEDDING_DIMS.get(model_name, 2048)
    if embeddings.shape != (len(smiles_list), expected_dim):
        raise ValueError(
            f"Embedding shape mismatch for model '{model_name}': "
            f"expected ({len(smiles_list)}, {expected_dim}), got {embeddings.shape}."
        )

    return embeddings


def deduplicate_scores(
    scores: np.ndarray,
    ascending: bool = True,
) -> np.ndarray:
    """Deduplicate candidates with exactly tied scores.

    Returns the indices of the deduplicated ranking in 1-best order.  When a
    group of indices shares the same score, only the first index (in stable
    sort order) is kept.
    """
    if ascending:
        order = np.argsort(scores, kind="stable")
    else:
        order = np.argsort(-scores, kind="stable")

    keep_indices: List[int] = []
    current_score = None
    for idx in order:
        s = scores[idx]
        if current_score is None or s != current_score:
            keep_indices.append(idx)
            current_score = s
    return np.array(keep_indices, dtype=np.int64)


def rank_of_index(ordered_indices: np.ndarray, query_idx: int) -> int:
    """Return the 1-based rank of ``query_idx`` inside ``ordered_indices``.

    Returns ``len(ordered_indices) + 1`` if the index is not present.
    """
    positions = np.where(ordered_indices == query_idx)[0]
    if len(positions) == 0:
        return int(len(ordered_indices)) + 1
    return int(positions[0]) + 1


def rank_by_score_group(
    scores: np.ndarray,
    query_score: float,
    ascending: bool = True,
) -> int:
    """Return the 1-based rank of the score group containing ``query_score``.

    After deduplicating exactly tied scores, all items whose score equals
    ``query_score`` share the same rank.  This is needed when the true
    molecule appears both as a PubChem candidate and as the injected
    ground-truth candidate, because both copies have identical molecular
    embeddings and therefore identical scores.
    """
    dedup_order = deduplicate_scores(scores, ascending=ascending)
    dedup_scores = scores[dedup_order]
    if ascending:
        return int(np.sum(dedup_scores < query_score)) + 1
    return int(np.sum(dedup_scores > query_score)) + 1


def process_molecule_batch(
    batch_df: pl.DataFrame,
    pubchem_path: Path,
    train_annotation: str,
    ppm_tolerance: float,
    embedding_batch_size: int,
    device: str,
    cached_embeddings: Dict[str, np.ndarray],
    writer_queue: queue.Queue,
    exclude_ground_truth: bool = False,
) -> List[dict]:
    """Process a batch of molecules: query PubChem, embed, score, rank for all strategies.

    The true molecule is included in the candidate pool by default, but its
    embedding is computed fresh via ``mol_embed_service`` (the same way as
    PubChem candidates).  The stored annotation target embedding from training
    is never used as a candidate, because that is exactly what the spectral
    encoder was trained to predict.  Use ``exclude_ground_truth=True`` to rank
    PubChem isomers only.
    """
    exact_masses = batch_df["exact_mass"].to_numpy()
    smiles_list = batch_df["smiles"].to_list()
    mol_ids = batch_df[batch_df.columns[0]].to_list()  # first col is molecule_id_col

    # Extract strategy embeddings
    strategy_preds: Dict[str, np.ndarray] = {}
    for strategy in AGGREGATION_STRATEGIES:
        col_name = f"embedding_{strategy}"
        if col_name not in batch_df.columns:
            raise ValueError(
                f"Expected column '{col_name}' not found in batch_df. "
                f"Available columns: {batch_df.columns}"
            )
        strategy_preds[strategy] = np.stack(batch_df[col_name].to_list()).astype(
            np.float32
        )

    n_mols = len(mol_ids)

    # 1. Query PubChem for the whole batch
    batch_isomers = query_pubchem_for_batch(pubchem_path, exact_masses, ppm_tolerance)

    # 2. Build per-molecule PubChem SMILES and the combined candidate pool
    #    (PubChem SMILES + ground truth, deduplicated).  Tracking the combined
    #    list per molecule lets us avoid duplicating the true molecule when
    #    it is already present among the PubChem candidates.
    per_mol_smiles: List[List[str]] = []
    combined_per_mol: List[List[str]] = []
    n_pubchem_isomers_list: List[int] = []
    true_in_pubchem_list: List[bool] = []
    all_combined_set: set = set()

    for i in range(n_mols):
        isomer_df = batch_isomers[i]
        raw_smiles = isomer_df["SMILES"].to_list() if len(isomer_df) > 0 else []
        # Sanitize and deduplicate per molecule first (keeps order)
        sanitized = sanitize_and_deduplicate_smiles(raw_smiles)
        per_mol_smiles.append(sanitized)
        n_pubchem_isomers_list.append(len(sanitized))

        q_smiles = smiles_list[i]
        if q_smiles and q_smiles in sanitized:
            # True molecule already in PubChem candidates: keep the existing
            # position; do NOT inject a duplicate copy.
            true_in_pubchem_list.append(True)
            combined = list(sanitized)
        else:
            true_in_pubchem_list.append(False)
            combined = list(sanitized)
            if not exclude_ground_truth and q_smiles:
                # Append the true molecule exactly once when it is missing
                # from the PubChem candidate list.
                combined.append(q_smiles)

        combined_per_mol.append(combined)
        all_combined_set.update(combined)

    # 3. Compute embeddings for all unique SMILES needed by this batch in a
    #    single mol_embed_service call / cache lookup.  This includes PubChem
    #    candidates and any ground-truth molecules not already present in the
    #    candidate pool.  We never use the stored annotation target embedding
    #    from training, because that is exactly what the spectral encoder was
    #    trained to predict.
    unique_smiles = list(all_combined_set)
    smiles_to_emb: Dict[str, np.ndarray] = {}
    if unique_smiles:
        missing_smiles = [s for s in unique_smiles if s not in cached_embeddings]
        if missing_smiles:
            new_embeddings = compute_embeddings_for_smiles(
                missing_smiles, train_annotation, embedding_batch_size, device
            )
            writer_queue.put((missing_smiles, new_embeddings))
            for s, emb in zip(missing_smiles, new_embeddings):
                cached_embeddings[s] = emb
        smiles_to_emb = {s: cached_embeddings[s] for s in unique_smiles}

    # 4. Score each molecule for each strategy
    results = []
    for i in range(n_mols):
        q_smiles = smiles_list[i]
        q_mol_id = mol_ids[i]
        q_mass = exact_masses[i]

        cand_smiles = per_mol_smiles[i]
        n_pubchem_isomers = n_pubchem_isomers_list[i]
        true_in_pubchem = true_in_pubchem_list[i]
        has_candidates = n_pubchem_isomers > 0
        combined_smiles = combined_per_mol[i]

        result: Dict[str, Any] = {
            "mol_id": q_mol_id,
            "exact_mass": float(q_mass),
            "true_smiles": q_smiles,
            "n_pubchem_isomers": n_pubchem_isomers,
            "true_in_pubchem": true_in_pubchem,
            "has_candidates": has_candidates,
        }

        if not has_candidates:
            # No PubChem isomers: not a real retrieval task, even if the true
            # molecule would be added as a singleton.  Record empty ranks /
            # top-1 SMILES so aggregate metrics can exclude this row.
            result["retrieval_set_size"] = 0
            for strategy in AGGREGATION_STRATEGIES:
                result[f"rank_mse_{strategy}"] = None
                result[f"rank_cosine_{strategy}"] = None
                result[f"top1_smiles_mse_{strategy}"] = ""
                result[f"top1_smiles_cosine_{strategy}"] = ""
        else:
            all_embs = np.stack([smiles_to_emb[s] for s in combined_smiles])
            all_smiles_arr = np.array(combined_smiles)

            # True-molecule index in the combined pool (single occurrence,
            # regardless of whether q_smiles came from PubChem or was
            # appended as the injected ground-truth candidate).
            if q_smiles and q_smiles in combined_smiles:
                gt_idx = combined_smiles.index(q_smiles)
            else:
                gt_idx = None

            dedup_size = None
            for strategy in AGGREGATION_STRATEGIES:
                q_pred = strategy_preds[strategy][i]

                # MSE scores (lower is better)
                mse_scores = np.mean((all_embs - q_pred.reshape(1, -1)) ** 2, axis=1)
                mse_order = deduplicate_scores(mse_scores, ascending=True)
                if dedup_size is None:
                    dedup_size = len(mse_order)
                top1_mse = mse_order[0]

                if gt_idx is not None:
                    # Rank the *score group* of the true molecular embedding
                    # so any tied copies collapse to the same rank.
                    rank_mse = rank_by_score_group(
                        mse_scores, mse_scores[gt_idx], ascending=True
                    )
                else:
                    rank_mse = len(mse_order) + 1

                # Cosine scores (higher is better)
                pred_norm = np.linalg.norm(q_pred)
                cand_norms = np.linalg.norm(all_embs, axis=1)
                cos_scores = (all_embs @ q_pred) / (cand_norms * pred_norm + 1e-12)
                cos_order = deduplicate_scores(cos_scores, ascending=False)
                top1_cos = cos_order[0]

                if gt_idx is not None:
                    rank_cos = rank_by_score_group(
                        cos_scores, cos_scores[gt_idx], ascending=False
                    )
                else:
                    rank_cos = len(cos_order) + 1

                result[f"rank_mse_{strategy}"] = rank_mse
                result[f"rank_cosine_{strategy}"] = rank_cos
                result[f"top1_smiles_mse_{strategy}"] = all_smiles_arr[top1_mse]
                result[f"top1_smiles_cosine_{strategy}"] = all_smiles_arr[top1_cos]

            result["retrieval_set_size"] = dedup_size if dedup_size is not None else 0

        results.append(result)

    return results


def print_metrics(
    metrics: dict, k_values: List[int], header: str = "Retrieval Metrics"
) -> None:
    """Print formatted metrics to stdout."""
    print("\n" + "=" * 60)
    print(header)
    print("=" * 60)
    print(
        f"Total molecules             : "
        f"{metrics.get('n_molecules_total', metrics.get('n_molecules', 0))}"
    )
    print(
        f"Evaluable (with candidates) : "
        f"{metrics.get('n_evaluable', 0)}"
    )
    print(
        f"No PubChem isomers          : "
        f"{metrics.get('n_no_pubchem_isomers', 0)}"
    )
    print(f"Molecules evaluated         : {metrics.get('n_molecules', 0)}")
    print(f"Avg retrieval set size      : {metrics['avg_retrieval_set_size']:.2f}")
    print(f"Median retrieval set size   : {metrics['median_retrieval_set_size']:.2f}")
    print(
        f"True molecule in PubChem    : {metrics.get('frac_true_in_pubchem', 0.0):.4f}"
    )
    print()

    for strategy in AGGREGATION_STRATEGIES:
        print(f"Strategy: {strategy}")
        print(f"{'Metric':<30} {'MSE':>12} {'Cosine':>12}")
        print("-" * 60)
        print(
            f"{'Avg rank':<30} "
            f"{metrics[f'mse_{strategy}_avg_rank']:>12.2f} "
            f"{metrics[f'cosine_{strategy}_avg_rank']:>12.2f}"
        )
        print(
            f"{'Median rank':<30} "
            f"{metrics[f'mse_{strategy}_median_rank']:>12.2f} "
            f"{metrics[f'cosine_{strategy}_median_rank']:>12.2f}"
        )
        print(
            f"{'Avg relative rank':<30} "
            f"{metrics[f'mse_{strategy}_avg_relative_rank']:>12.4f} "
            f"{metrics[f'cosine_{strategy}_avg_relative_rank']:>12.4f}"
        )
        print(
            f"{'Median relative rank':<30} "
            f"{metrics[f'mse_{strategy}_median_relative_rank']:>12.4f} "
            f"{metrics[f'cosine_{strategy}_median_relative_rank']:>12.4f}"
        )
        print()
        for k in k_values:
            print(
                f"{'Top-' + str(k) + ' recall':<30} "
                f"{metrics[f'mse_{strategy}_top_{k}_recall']:>12.4f} "
                f"{metrics[f'cosine_{strategy}_top_{k}_recall']:>12.4f}"
            )
        print()

    print("=" * 60)

    # Tanimoto similarity between top-1 retrieved and true molecule (ECFP4, 2048-bit)
    print("\nTanimoto Similarity (ECFP4, 2048-bit) - Top-1 retrieved vs. true")
    print("-" * 60)
    print(f"Mean Tanimoto  : {metrics.get('tanimoto_mean', 0.0):.4f}")
    print(f"Median Tanimoto: {metrics.get('tanimoto_median', 0.0):.4f}")
    print(
        f"Stage time     : {metrics.get('tanimoto_stage_seconds', 0.0):.2f} "
        "seconds"
    )
    print("=" * 60)


def compute_aggregate_metrics(
    results: List[dict],
    k_values: List[int],
    tanimoto_metrics: Optional[Dict[str, float]] = None,
) -> dict:
    """Compute aggregate retrieval metrics across all molecules for all strategies.

    Molecules with zero PubChem candidates (``has_candidates`` is False) are
    excluded from the rank / recall / retrieval-set-size aggregations because
    they do not represent a real retrieval task.  Their counts are still
    reported via ``n_no_pubchem_isomers`` / ``frac_no_pubchem_isomers`` /
    ``n_evaluable``.
    """
    n = len(results)
    metrics: Dict[str, Any] = {
        "n_molecules": n,
        "n_molecules_total": n,
    }

    # Initialize all expected keys so downstream formatting never crashes
    metrics["avg_retrieval_set_size"] = 0.0
    metrics["median_retrieval_set_size"] = 0.0
    for strategy in AGGREGATION_STRATEGIES:
        for metric_name in ("mse", "cosine"):
            metrics[f"{metric_name}_{strategy}_avg_rank"] = 0.0
            metrics[f"{metric_name}_{strategy}_median_rank"] = 0.0
            metrics[f"{metric_name}_{strategy}_avg_relative_rank"] = 0.0
            metrics[f"{metric_name}_{strategy}_median_relative_rank"] = 0.0
            for k in k_values:
                metrics[f"{metric_name}_{strategy}_top_{k}_recall"] = 0.0

    # Always populate molecule-count summaries, even when n == 0
    has_candidates_mask = np.array(
        [bool(r.get("has_candidates", True)) for r in results], dtype=bool
    )
    n_no_pubchem_isomers = int((~has_candidates_mask).sum())
    n_evaluable = int(has_candidates_mask.sum())
    metrics["n_no_pubchem_isomers"] = n_no_pubchem_isomers
    metrics["n_evaluable"] = n_evaluable
    metrics["frac_no_pubchem_isomers"] = (
        float(n_no_pubchem_isomers / n) if n > 0 else 0.0
    )
    metrics["frac_true_in_pubchem"] = (
        float(np.mean([r.get("true_in_pubchem", False) for r in results]))
        if n > 0
        else 0.0
    )

    # Without any evaluable molecules there are no real ranks to aggregate;
    # keep the 0.0 defaults and return (with optional Tanimoto overlay).
    if n == 0 or n_evaluable == 0:
        if tanimoto_metrics:
            metrics.update(tanimoto_metrics)
        return metrics

    eval_results = [r for r, h in zip(results, has_candidates_mask) if h]

    retrieval_sizes = np.array(
        [r["retrieval_set_size"] for r in eval_results], dtype=np.int64
    )

    metrics["avg_retrieval_set_size"] = float(np.mean(retrieval_sizes))
    metrics["median_retrieval_set_size"] = float(np.median(retrieval_sizes))

    for strategy in AGGREGATION_STRATEGIES:
        ranks_mse = np.array(
            [r[f"rank_mse_{strategy}"] for r in eval_results], dtype=np.int64
        )
        ranks_cos = np.array(
            [r[f"rank_cosine_{strategy}"] for r in eval_results], dtype=np.int64
        )

        for metric_name, ranks in [("mse", ranks_mse), ("cosine", ranks_cos)]:
            prefix = f"{metric_name}_{strategy}"
            metrics[f"{prefix}_avg_rank"] = float(np.mean(ranks))
            metrics[f"{prefix}_median_rank"] = float(np.median(ranks))

            # Avoid division by zero for molecules with empty candidate sets.
            with np.errstate(divide="ignore", invalid="ignore"):
                rel_ranks = np.where(
                    retrieval_sizes > 0,
                    ranks / retrieval_sizes.astype(np.float64),
                    np.nan,
                )
            metrics[f"{prefix}_avg_relative_rank"] = float(np.nanmean(rel_ranks))
            metrics[f"{prefix}_median_relative_rank"] = float(np.nanmedian(rel_ranks))

            for k in k_values:
                frac = float(np.mean(ranks <= k))
                metrics[f"{prefix}_top_{k}_recall"] = frac

    if tanimoto_metrics:
        metrics.update(tanimoto_metrics)

    return metrics


def compute_tanimoto_similarities(
    results: List[dict],
    top1_strategy: str = "mean",
    top1_metric: str = "cosine",
) -> Tuple[List[dict], Dict[str, float]]:
    """Compute 2048-bit ECFP4 Tanimoto similarity between top-1 and true molecules.

    Computes a single Tanimoto/Jaccard similarity per molecule by comparing the
    true molecule's fingerprint to the fingerprint of the top-1 retrieved
    candidate. The top-1 candidate is selected from the ranking produced by the
    specified aggregation strategy and retrieval scoring metric. This avoids
    generating fingerprints for every candidate. Logs the total elapsed time for
    the entire stage across all molecules.

    Args:
        results: Per-molecule result dictionaries, each containing ``true_smiles``
            and ``top1_smiles_{metric}_{strategy}`` keys.
        top1_strategy: Aggregation strategy whose top-1 candidate is used.
        top1_metric: Retrieval scoring metric (``mse`` or ``cosine``) whose top-1
            candidate is used.

    Returns:
        Updated results list and a dict of aggregate Tanimoto metrics.
    """
    import time

    if top1_strategy not in AGGREGATION_STRATEGIES:
        raise ValueError(
            f"Invalid top1_strategy '{top1_strategy}'. "
            f"Expected one of {AGGREGATION_STRATEGIES}."
        )
    if top1_metric not in ("mse", "cosine"):
        raise ValueError(
            f"Invalid top1_metric '{top1_metric}'. Expected 'mse' or 'cosine'."
        )

    start_time = time.time()
    tanimoto_metrics: Dict[str, float] = {}

    if not results:
        tanimoto_metrics["tanimoto_stage_seconds"] = 0.0
        return results, tanimoto_metrics

    top1_key = f"top1_smiles_{top1_metric}_{top1_strategy}"

    # Collect only the true SMILES and the single chosen top-1 SMILES per
    # molecule.  Skip empty entries: an empty top-1 SMILES means the molecule
    # had no PubChem candidates and was excluded from retrieval.
    unique_smiles: set = set()
    for r in results:
        if r["true_smiles"]:
            unique_smiles.add(r["true_smiles"])
        top1 = r[top1_key]
        if top1:
            unique_smiles.add(top1)

    unique_smiles_list = list(unique_smiles)

    # ECFP4: Morgan fingerprint with radius 2 and 2048 bits
    params = FingerprintParams(fp_type="morgan", radius=2, fpSize=2048)
    fps, valid_mask = get_fp_list(unique_smiles_list, params)

    smiles_to_fp = {
        smi: fp for smi, fp in zip(unique_smiles_list, fps)
    }
    smiles_to_valid = {
        smi: valid for smi, valid in zip(unique_smiles_list, valid_mask)
    }

    def _tanimoto(smi1: str, smi2: str) -> float:
        fp1 = smiles_to_fp[smi1]
        fp2 = smiles_to_fp[smi2]
        if not (smiles_to_valid[smi1] and smiles_to_valid[smi2]):
            return float("nan")
        intersection = float(np.dot(fp1, fp2))
        union = float(fp1.sum() + fp2.sum() - intersection)
        if union <= 0.0:
            return float("nan")
        return intersection / union

    sims = []
    for r in results:
        top1 = r[top1_key]
        # Molecules without a top-1 candidate (no PubChem isomers) cannot
        # have a meaningful Tanimoto similarity; record NaN so they are
        # excluded from the mean / median aggregates below.
        if not top1 or not r["true_smiles"]:
            r["tanimoto"] = float("nan")
        else:
            r["tanimoto"] = _tanimoto(r["true_smiles"], top1)
        sims.append(r["tanimoto"])

    sims_arr = np.array(sims, dtype=np.float64)
    valid_sims = sims_arr[~np.isnan(sims_arr)]
    if len(valid_sims) > 0:
        tanimoto_metrics["tanimoto_mean"] = float(np.mean(valid_sims))
        tanimoto_metrics["tanimoto_median"] = float(np.median(valid_sims))
    else:
        tanimoto_metrics["tanimoto_mean"] = 0.0
        tanimoto_metrics["tanimoto_median"] = 0.0

    elapsed = time.time() - start_time
    tanimoto_metrics["tanimoto_stage_seconds"] = elapsed
    logger.info(
        f"Tanimoto similarity stage ({top1_strategy}/{top1_metric}) completed in "
        f"{elapsed:.2f} seconds for {len(results)} molecules."
    )

    return results, tanimoto_metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve PubChem isomers using pretrained spectral encoder embeddings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("logs/gnn_pretrain/version_17"),
        help="Path to checkpoint directory containing best_model.ckpt and configs_used.json.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="Dataset split to evaluate on (default: test).",
    )
    parser.add_argument(
        "--pubchem-path",
        type=Path,
        default=Path("data/pubchem_sorted.parquet"),
        help="Path to sorted PubChem parquet (default: data/pubchem_sorted.parquet).",
    )
    parser.add_argument(
        "--base-lmdb-dir",
        type=Path,
        default=Path("data/lmdb_splits"),
        help="Base directory for LMDB splits (default: data/lmdb_splits).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for GNN inference (default: 64).",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=256,
        help="Batch size for mol_embed_service (default: 256).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device for inference (default: cuda).",
    )
    parser.add_argument(
        "--ppm-tolerance",
        type=float,
        default=5.0,
        help="Mass tolerance in ppm for isomer search (default: 5.0).",
    )
    parser.add_argument(
        "--k-values",
        default="1,2,3,5,10,20,50",
        help="Comma-separated top-k values to evaluate (default: 1,2,3,5,10,20,50).",
    )
    parser.add_argument(
        "--molecule-batch-size",
        type=int,
        default=200,
        help="Number of molecules to process per batch (default: 200).",
    )
    parser.add_argument(
        "--molecule-id-col",
        default="base_inchikey",
        help="Column used to identify a molecule for averaging spectra (default: base_inchikey).",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        default=None,
        help="Limit evaluation to the first N molecules (for debugging).",
    )
    parser.add_argument(
        "--tanimoto-top1-strategy",
        choices=AGGREGATION_STRATEGIES,
        default="mean",
        help="Aggregation strategy whose top-1 retrieved candidate is compared "
        "to the true molecule via Tanimoto similarity (default: mean).",
    )
    parser.add_argument(
        "--tanimoto-top1-metric",
        choices=["mse", "cosine"],
        default="cosine",
        help="Scoring metric (mse or cosine) whose top-1 retrieved candidate is "
        "compared to the true molecule via Tanimoto similarity (default: cosine).",
    )
    parser.add_argument(
        "--exclude-ground-truth",
        action="store_true",
        help="Rank PubChem isomers only, excluding the true molecule from the "
        "candidate pool.  By default the true molecule is included with a "
        "freshly computed molecular embedding.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("retrieval_results.json"),
        help="Output JSON path for metrics (default: retrieval_results.json).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    k_values = [int(k.strip()) for k in args.k_values.split(",")]

    if not args.pubchem_path.exists():
        raise FileNotFoundError(f"PubChem parquet not found: {args.pubchem_path}")

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    logger.info(f"Loading model from {args.checkpoint_dir}")
    model, model_type, target_names, bounds, extract_fn, embed_dim = load_model(
        args.checkpoint_dir, args.device, embedding_source="head"
    )
    logger.info(f"Model type: {model_type}, embed_dim: {embed_dim}")

    # ------------------------------------------------------------------
    # 2. Resolve data paths
    # ------------------------------------------------------------------
    (
        lmdb_path,
        annotation_path,
        base_dataset_path,
        target_dir,
        train_annotation,
    ) = resolve_data_paths(
        args.checkpoint_dir, args.base_lmdb_dir, args.split
    )
    logger.info(f"Using split: {args.split}")
    logger.info(f"  LMDB: {lmdb_path}")
    logger.info(f"  Annotations: {annotation_path}")
    logger.info(f"  Base dataset: {base_dataset_path}")
    logger.info(f"  Train annotation (target encoder): {train_annotation}")

    if train_annotation not in EMBEDDING_DIMS and train_annotation != "fingerprint":
        raise ValueError(
            f"train_annotation '{train_annotation}' is not a supported embedding type. "
            f"Supported: {list(EMBEDDING_DIMS.keys()) + ['fingerprint']}."
        )

    # ------------------------------------------------------------------
    # 3. Load base dataset and obtain spectrum embeddings
    # ------------------------------------------------------------------
    base_df = pl.read_parquet(base_dataset_path)
    annotation_df = pl.read_parquet(annotation_path)

    precomputed = load_precomputed_embeddings(
        args.checkpoint_dir, args.split, embed_dim
    )
    if precomputed is not None:
        pred_embeddings, spectrum_ids = precomputed
        logger.info(
            f"Using {len(pred_embeddings)} precomputed embeddings for {args.split}."
        )
    else:
        # Reconstruct the token data config (FinetuneDataConfig /
        # EncoderPretrainDataConfig) from the checkpoint so we can pass it
        # to LMDBTokenDataset / AnnotatedLMDBTokenDataset.
        ckpt_configs_for_dc = load_configs_from_checkpoint(args.checkpoint_dir)
        token_data_config = _build_data_config_for_lmdb(
            ckpt_configs_for_dc["data_config"]
        )
        pred_embeddings, spectrum_ids = run_inference(
            model,
            extract_fn,
            lmdb_path,
            annotation_path,
            train_annotation,
            target_names,
            args.batch_size,
            args.device,
            data_config=token_data_config,
        )
        logger.info(f"Predicted {len(pred_embeddings)} spectra.")

    # ------------------------------------------------------------------
    # 4. Aggregate predictions per molecule
    # ------------------------------------------------------------------
    mol_df = build_molecule_df(
        base_df,
        annotation_df,
        pred_embeddings,
        spectrum_ids,
        train_annotation,
        args.molecule_id_col,
    )
    logger.info(f"Aggregated to {len(mol_df)} unique molecules.")

    if args.max_molecules is not None:
        mol_df = mol_df.head(args.max_molecules)
        logger.info(f"Limited to {args.max_molecules} molecules for debugging.")

    # ------------------------------------------------------------------
    # 5. Set up embedding cache for PubChem isomer embeddings
    # ------------------------------------------------------------------
    cache_col_name = get_embedding_column_name(train_annotation)
    cache_dir = get_cache_dir(args.pubchem_path, train_annotation)
    cached_embeddings = load_embeddings_from_cache(cache_dir, cache_col_name)
    logger.info(f"Loaded {len(cached_embeddings)} cached embeddings from {cache_dir}")

    writer_queue: queue.Queue = queue.Queue()
    writer_thread = threading.Thread(
        target=writer_worker,
        args=(writer_queue, cache_dir, cache_col_name),
        name="EmbeddingCacheWriter",
    )
    writer_thread.start()

    # ------------------------------------------------------------------
    # 6. Process molecules in batches
    # ------------------------------------------------------------------
    all_results: List[dict] = []
    n_mols = len(mol_df)
    n_batches = math.ceil(n_mols / args.molecule_batch_size)

    try:
        for b in range(n_batches):
            start = b * args.molecule_batch_size
            end = min(start + args.molecule_batch_size, n_mols)
            batch_df = mol_df.slice(start, end - start)
            logger.info(
                f"Processing batch {b + 1}/{n_batches} ({len(batch_df)} molecules) ..."
            )

            batch_results = process_molecule_batch(
                batch_df,
                args.pubchem_path,
                train_annotation,
                args.ppm_tolerance,
                args.embedding_batch_size,
                args.device,
                cached_embeddings,
                writer_queue,
                exclude_ground_truth=args.exclude_ground_truth,
            )
            all_results.extend(batch_results)

            # Print rolling metrics after each batch
            rolling_metrics = compute_aggregate_metrics(all_results, k_values)
            print_metrics(
                rolling_metrics,
                k_values,
                header=f"Rolling Metrics (after batch {b + 1}/{n_batches})",
            )
    finally:
        writer_queue.put(None)
        writer_thread.join()
        logger.info(f"Background writer finished. Cache updated in {cache_dir}")

    # Summary: report how many molecules had no PubChem isomers, since those
    # are excluded from the rank / recall / retrieval-set-size aggregates.
    total = len(all_results)
    no_isomers = sum(1 for r in all_results if not r.get("has_candidates", True))
    frac = (no_isomers / total) if total > 0 else 0.0
    logger.info(
        f"Retrieval complete: {total} molecules, {no_isomers} had no "
        f"PubChem isomers ({frac:.2%})"
    )

    # ------------------------------------------------------------------
    # 7. Compute Tanimoto similarity between top-1 retrieved and true molecules
    # ------------------------------------------------------------------
    all_results, tanimoto_metrics = compute_tanimoto_similarities(
        all_results,
        top1_strategy=args.tanimoto_top1_strategy,
        top1_metric=args.tanimoto_top1_metric,
    )

    # ------------------------------------------------------------------
    # 8. Compute and report final metrics
    # ------------------------------------------------------------------
    metrics = compute_aggregate_metrics(
        all_results, k_values, tanimoto_metrics=tanimoto_metrics
    )
    print_metrics(metrics, k_values, header="Final Retrieval Metrics")

    # Save detailed results
    output_data = {
        "args": {
            "checkpoint_dir": str(args.checkpoint_dir),
            "split": args.split,
            "pubchem_path": str(args.pubchem_path),
            "ppm_tolerance": args.ppm_tolerance,
            "k_values": k_values,
            "molecule_id_col": args.molecule_id_col,
            "molecule_batch_size": args.molecule_batch_size,
            "tanimoto_top1_strategy": args.tanimoto_top1_strategy,
            "tanimoto_top1_metric": args.tanimoto_top1_metric,
            "exclude_ground_truth": args.exclude_ground_truth,
        },
        "metrics": metrics,
        "per_molecule": all_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
