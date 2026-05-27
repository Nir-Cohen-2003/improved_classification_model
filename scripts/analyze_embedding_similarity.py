"""Compute molecular embedding similarity distributions from a SMILES parquet file.

Reads a parquet file lazily, computes embeddings in configurable batches,
samples pairs, and reports MSE and cosine similarity distributions for:
1. All molecule pairs
2. Molecule pairs sharing the same molecular formula
"""

import argparse
import queue
import random
import sys
import threading
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from parallel_rdkit.fingerprint import FingerprintParams, get_fp_list
from parallel_rdkit.mol import sanitize_smiles_parallel

from src.embedding_cache import (
    get_cache_dir,
    get_embedding_column_name,
    load_embeddings_from_cache,
    writer_worker,
)

# ---------------------------------------------------------------------------
# Embedding options
# ---------------------------------------------------------------------------
EMBEDDING_TYPES = [
    "fingerprint",
    "chemberta-v1",
    "chemberta-v2",
    "chemberta-v3",
    "cddd",
    "chemformer",
    "molformer",
    "chemeleon",
    "mist-1.8B",
    "mist-28M",
]

EMBEDDING_DIMS = {
    "chemberta-v1": 768,
    "chemberta-v2": 384,
    "chemberta-v3": 384,
    "cddd": 512,
    "chemformer": 384,
    "molformer": 768,
    "chemeleon": 2048,
    "mist-1.8B": 2304,
    "mist-28M": 512,
}

# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def _compute_fingerprint_embeddings(smiles_list: List[str]) -> np.ndarray:
    params = FingerprintParams()
    fps, _valid = get_fp_list(smiles_list, params)
    return fps.astype(np.float32)


def _compute_model_embeddings(
    smiles_list: List[str],
    model_name: str,
    batch_size: int,
    device: str,
) -> np.ndarray:
    try:
        from mol_embed_service import embed_smiles
    except ImportError as exc:
        raise ImportError(
            f"mol_embed_service is required for embedding type '{model_name}'. "
            "Ensure it is installed in the pixi environment."
        ) from exc

    import tempfile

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
        embeddings = np.load(temp_path)
    finally:
        Path(temp_path).unlink(missing_ok=True)

    expected_dim = EMBEDDING_DIMS[model_name]
    if embeddings.shape != (len(smiles_list), expected_dim):
        raise ValueError(
            f"Embedding shape mismatch for model '{model_name}': "
            f"expected ({len(smiles_list)}, {expected_dim}), got {embeddings.shape}. "
            f"SMILES count: {len(smiles_list)}"
        )

    return embeddings


def compute_embeddings(
    smiles_list: List[str],
    embedding_type: str,
    model_batch_size: int,
    device: str,
) -> np.ndarray:
    if embedding_type == "fingerprint":
        return _compute_fingerprint_embeddings(smiles_list)
    return _compute_model_embeddings(
        smiles_list, embedding_type, model_batch_size, device
    )


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------


def _pairwise_cosine_and_mse(
    embeddings: np.ndarray,
    formulas: List[str],
    n_pairs: int,
    same_formula: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample pairs and return (cosine_values, mse_values)."""
    n = len(embeddings)
    if n < 2:
        return np.array([]), np.array([])

    rng = np.random.default_rng(42)
    cos_vals = []
    mse_vals = []

    if same_formula:
        # Group indices by formula
        formula_to_indices: dict[str, List[int]] = {}
        for idx, f in enumerate(formulas):
            formula_to_indices.setdefault(f, []).append(idx)

        valid_groups = [idxs for idxs in formula_to_indices.values() if len(idxs) >= 2]
        if not valid_groups:
            return np.array([]), np.array([])

        for group in valid_groups:
            embs = embeddings[group]
            k = len(embs)

            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            normed = embs / (norms + 1e-12)
            cos_mat = normed @ normed.T
            cos_vals.extend(cos_mat[np.triu_indices(k, k=1)].tolist())

            sq = np.sum(embs**2, axis=1)
            dot = embs @ embs.T
            mse_mat = (sq[:, None] + sq[None, :] - 2 * dot) / embs.shape[1]
            mse_vals.extend(mse_mat[np.triu_indices(k, k=1)].tolist())
    else:
        # Random pairs across entire sample
        seen = set()
        max_possible = n * (n - 1) // 2
        n_pairs = min(n_pairs, max_possible)
        attempts = 0
        while len(seen) < n_pairs and attempts < n_pairs * 20:
            i, j = rng.integers(0, n, size=2)
            if i == j:
                attempts += 1
                continue
            key = (min(int(i), int(j)), max(int(i), int(j)))
            if key not in seen:
                seen.add(key)
                a = embeddings[i]
                b = embeddings[j]
                cos_vals.append(
                    float(
                        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                    )
                )
                mse_vals.append(float(np.mean((a - b) ** 2)))
            attempts += 1

    return np.array(cos_vals), np.array(mse_vals)


# ---------------------------------------------------------------------------
# Reservoir sampling helpers
# ---------------------------------------------------------------------------


def _reservoir_update(
    sample_embeddings: List[np.ndarray],
    sample_formulas: List[str],
    new_embedding: np.ndarray,
    new_formula: str,
    max_size: int,
    processed_count: int,
    rng: random.Random,
) -> None:
    if len(sample_embeddings) < max_size:
        sample_embeddings.append(new_embedding)
        sample_formulas.append(new_formula)
    else:
        j = rng.randint(0, processed_count)
        if j < max_size:
            sample_embeddings[j] = new_embedding
            sample_formulas[j] = new_formula


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _print_stats(name: str, arr: np.ndarray) -> None:
    if len(arr) == 0:
        print(f"\n{name}: (no pairs sampled)")
        return
    print(f"\n{name}:")
    print(f"  count : {len(arr)}")
    print(f"  mean  : {np.mean(arr):.6f}")
    print(f"  std   : {np.std(arr):.6f}")
    print(f"  min   : {np.min(arr):.6f}")
    print(f"  25%   : {np.percentile(arr, 25):.6f}")
    print(f"  50%   : {np.percentile(arr, 50):.6f}")
    print(f"  75%   : {np.percentile(arr, 75):.6f}")
    print(f"  max   : {np.max(arr):.6f}")


def _write_stats(f, name: str, arr: np.ndarray) -> None:
    if len(arr) == 0:
        f.write(f"{name}: (no pairs sampled)\n\n")
        return
    f.write(f"{name}:\n")
    f.write(f"  count : {len(arr)}\n")
    f.write(f"  mean  : {np.mean(arr):.6f}\n")
    f.write(f"  std   : {np.std(arr):.6f}\n")
    f.write(f"  min   : {np.min(arr):.6f}\n")
    f.write(f"  25%   : {np.percentile(arr, 25):.6f}\n")
    f.write(f"  50%   : {np.percentile(arr, 50):.6f}\n")
    f.write(f"  75%   : {np.percentile(arr, 75):.6f}\n")
    f.write(f"  max   : {np.max(arr):.6f}\n\n")


# ---------------------------------------------------------------------------
# Distribution I/O
# ---------------------------------------------------------------------------


def _load_distribution(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Distribution file not found: {path}")
    text = path.read_text()
    if text.strip() == "(no pairs sampled)":
        return np.array([])
    return np.loadtxt(path)


def _save_distribution(arr: np.ndarray, path: Path) -> None:
    if len(arr) == 0:
        path.write_text("(no pairs sampled)\n")
        return
    np.savetxt(path, arr, fmt="%.8f")


def _empirical_cdf(arr: np.ndarray):
    """Return (sorted_values, fraction <= value)."""
    s = np.sort(arr)
    frac = np.arange(1, len(s) + 1) / len(s)
    return s, frac


def _empirical_survival(arr: np.ndarray):
    """Return (sorted_values, fraction >= value)."""
    s = np.sort(arr)
    frac = 1.0 - (np.arange(len(s)) / len(s))
    return s, frac


def _plot_histograms(
    all_cos: np.ndarray,
    same_cos: np.ndarray,
    all_mse: np.ndarray,
    same_mse: np.ndarray,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Histograms
    axes[0, 0].hist(all_cos, bins=100, alpha=0.6, label="All pairs", density=True)
    if len(same_cos) > 0:
        axes[0, 0].hist(
            same_cos, bins=100, alpha=0.6, label="Same formula", density=True
        )
    axes[0, 0].set_xlabel("Cosine Similarity")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_title("Cosine Similarity Distribution")
    axes[0, 0].legend()

    axes[0, 1].hist(all_mse, bins=100, alpha=0.6, label="All pairs", density=True)
    if len(same_mse) > 0:
        axes[0, 1].hist(
            same_mse, bins=100, alpha=0.6, label="Same formula", density=True
        )
    axes[0, 1].set_xlabel("MSE")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("MSE Distribution")
    axes[0, 1].legend()

    # 1-CDF (survival) for cosine: fraction >= x
    if len(all_cos) > 0:
        x, y = _empirical_survival(all_cos)
        axes[1, 0].plot(x, y, label="All pairs")
    if len(same_cos) > 0:
        x, y = _empirical_survival(same_cos)
        axes[1, 0].plot(x, y, label="Same formula")
    axes[1, 0].set_xlabel("Cosine Similarity")
    axes[1, 0].set_ylabel("Fraction >= x")
    axes[1, 0].set_title("Cosine Similarity Survival (1-CDF)")
    axes[1, 0].legend()
    axes[1, 0].set_ylim(0, 1)

    # CDF for MSE: fraction <= x
    if len(all_mse) > 0:
        x, y = _empirical_cdf(all_mse)
        axes[1, 1].plot(x, y, label="All pairs")
    if len(same_mse) > 0:
        x, y = _empirical_cdf(same_mse)
        axes[1, 1].plot(x, y, label="Same formula")
    axes[1, 1].set_xlabel("MSE")
    axes[1, 1].set_ylabel("Fraction <= x")
    axes[1, 1].set_title("MSE CDF")
    axes[1, 1].legend()
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute molecular embedding similarity distributions from a parquet file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Available embedding types:\n  " + "\n  ".join(EMBEDDING_TYPES)),
    )
    parser.add_argument(
        "parquet",
        nargs="?",
        help="Path to parquet file containing SMILES and Formula columns.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help=(
            "Skip computation and generate plots/summary from existing .txt files "
            "derived from the --output stem."
        ),
    )
    parser.add_argument(
        "--embedding",
        choices=EMBEDDING_TYPES,
        default="fingerprint",
        help="Embedding type to compute (default: fingerprint).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500_000,
        help="Number of molecules to process per batch (default: 500000).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        help=(
            "Number of molecules to retain in the reservoir sample for pairwise "
            "comparison (default: 50000)."
        ),
    )
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=500_000,
        help="Number of pairs to sample for similarity computation (default: 500000).",
    )
    parser.add_argument(
        "--embedding-device",
        default="cuda",
        help="Device for mol_embed_service models (default: cuda).",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=64,
        help="Batch size passed to mol_embed_service (default: 32).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)."
    )
    parser.add_argument(
        "--output",
        default="similarity_distributions.txt",
        help="Output file for results (default: similarity_distributions.txt).",
    )
    args = parser.parse_args()

    if not args.parquet and not args.plot_only:
        parser.error("Either provide a parquet file or use --plot-only.")

    out_base = Path(args.output).with_suffix("")
    out_dir = out_base.parent
    out_stem = out_base.name

    if args.plot_only:
        all_cos = _load_distribution(
            out_dir / f"{out_stem}_all_pairs_cosine.txt"
        )
        all_mse = _load_distribution(out_dir / f"{out_stem}_all_pairs_mse.txt")
        same_cos = _load_distribution(
            out_dir / f"{out_stem}_same_formula_cosine.txt"
        )
        same_mse = _load_distribution(
            out_dir / f"{out_stem}_same_formula_mse.txt"
        )

        _print_stats("All pairs - Cosine Similarity", all_cos)
        _print_stats("All pairs - MSE", all_mse)
        _print_stats("Same Formula - Cosine Similarity", same_cos)
        _print_stats("Same Formula - MSE", same_mse)

        _plot_histograms(
            all_cos, same_cos, all_mse, same_mse, out_dir / f"{out_stem}_histograms.png"
        )

        with open(args.output, "w") as f:
            f.write(f"Plot-only mode from stem: {out_stem}\n\n")
            _write_stats(f, "All pairs - Cosine Similarity", all_cos)
            _write_stats(f, "All pairs - MSE", all_mse)
            _write_stats(f, "Same Formula - Cosine Similarity", same_cos)
            _write_stats(f, "Same Formula - MSE", same_mse)

        print(f"\nResults saved to {args.output}")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)

    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    col_name = get_embedding_column_name(args.embedding)
    cache_dir = get_cache_dir(parquet_path, args.embedding)

    # Lazy scan to get total row count without loading data
    lf = pl.scan_parquet(str(parquet_path))
    total = lf.select(pl.len()).collect().item()
    print(f"Total molecules: {total}")

    if total == 0:
        print("No molecules found. Exiting.")
        sys.exit(0)

    # Load cached embeddings
    cached_embeddings = load_embeddings_from_cache(cache_dir, col_name)
    print(f"Loaded {len(cached_embeddings)} cached embeddings from {cache_dir}")

    # Start background cache writer
    writer_queue: queue.Queue = queue.Queue()
    writer_thread = threading.Thread(
        target=writer_worker,
        args=(writer_queue, cache_dir, col_name),
        name="EmbeddingCacheWriter",
    )
    writer_thread.start()

    # Reservoir sample accumulators
    sample_embeddings: List[np.ndarray] = []
    sample_formulas: List[str] = []
    rng = random.Random(args.seed)

    processed = 0
    try:
        for batch_start in range(0, total, args.batch_size):
            batch_end = min(batch_start + args.batch_size, total)
            batch_len = batch_end - batch_start
            print(f"Processing batch {batch_start:,}-{batch_end:,} ...")

            batch_df = (
                lf.slice(batch_start, batch_len)
                .select(["SMILES", "Formula"])
                .filter(pl.col("SMILES").is_not_null() & pl.col("Formula").is_not_null())
                .collect()
            )

            smiles = batch_df["SMILES"].to_list()
            formulas = batch_df["Formula"].to_list()

            # Sanitize SMILES and filter out invalid ones before embedding
            sanitized = sanitize_smiles_parallel(smiles)
            valid_smiles = []
            valid_formulas = []
            for s, f in zip(sanitized, formulas):
                if s:
                    valid_smiles.append(s)
                    valid_formulas.append(f)

            if not valid_smiles:
                print(
                    f"  Batch {batch_start:,}-{batch_end,:}: no valid SMILES after sanitization, skipping."
                )
                continue

            # Split into cached and missing
            missing_smiles: List[str] = []
            missing_formulas: List[str] = []
            missing_indices: List[int] = []
            cached_indices: List[int] = []
            cached_embeddings_batch: List[np.ndarray] = []

            for i, s in enumerate(valid_smiles):
                if s in cached_embeddings:
                    cached_embeddings_batch.append(cached_embeddings[s])
                    cached_indices.append(i)
                else:
                    missing_smiles.append(s)
                    missing_formulas.append(valid_formulas[i])
                    missing_indices.append(i)

            if missing_smiles:
                print(
                    f"  Batch {batch_start:,}-{batch_end,:}: computing embeddings for "
                    f"{len(missing_smiles):,} molecules ({len(cached_embeddings_batch):,} cached) ..."
                )
                new_embeddings = compute_embeddings(
                    missing_smiles,
                    args.embedding,
                    model_batch_size=args.embedding_batch_size,
                    device=args.embedding_device,
                )
                writer_queue.put((missing_smiles, new_embeddings))
                for s, emb in zip(missing_smiles, new_embeddings):
                    cached_embeddings[s] = emb
            else:
                new_embeddings = np.empty((0, 0), dtype=np.float32)
                print(
                    f"  Batch {batch_start:,}-{batch_end,:}: all {len(cached_embeddings_batch):,} embeddings cached."
                )

            # Determine embedding dimension
            if cached_embeddings_batch:
                dim = cached_embeddings_batch[0].shape[0]
            elif new_embeddings.size > 0:
                dim = new_embeddings.shape[1]
            else:
                print(
                    f"  Batch {batch_start:,}-{batch_end,:}: no embeddings available, skipping."
                )
                continue

            # Reconstruct full batch embeddings in original order
            full_embeddings = np.empty((len(valid_smiles), dim), dtype=np.float32)
            for idx, emb in zip(cached_indices, cached_embeddings_batch):
                full_embeddings[idx] = emb
            for idx, emb in zip(missing_indices, new_embeddings):
                full_embeddings[idx] = emb

            for emb, formula in zip(full_embeddings, valid_formulas):
                _reservoir_update(
                    sample_embeddings,
                    sample_formulas,
                    emb,
                    formula,
                    max_size=args.sample_size,
                    processed_count=processed,
                    rng=rng,
                )
                processed += 1
    finally:
        writer_queue.put(None)
        writer_thread.join()
        print(f"Background writer finished. Cache updated in {cache_dir}")

    sample_arr = np.stack(sample_embeddings)
    print(f"Reservoir sample size: {len(sample_arr)}")

    # All-pairs similarities
    print("Sampling all-pairs similarities ...")
    all_cos, all_mse = _pairwise_cosine_and_mse(
        sample_arr, sample_formulas, args.n_pairs, same_formula=False
    )

    # Same-formula similarities
    print("Sampling same-formula similarities ...")
    same_cos, same_mse = _pairwise_cosine_and_mse(
        sample_arr, sample_formulas, args.n_pairs, same_formula=True
    )

    # Report
    _print_stats("All pairs - Cosine Similarity", all_cos)
    _print_stats("All pairs - MSE", all_mse)
    _print_stats("Same Formula - Cosine Similarity", same_cos)
    _print_stats("Same Formula - MSE", same_mse)

    # Save raw distributions
    _save_distribution(all_cos, out_dir / f"{out_stem}_all_pairs_cosine.txt")
    _save_distribution(all_mse, out_dir / f"{out_stem}_all_pairs_mse.txt")
    _save_distribution(same_cos, out_dir / f"{out_stem}_same_formula_cosine.txt")
    _save_distribution(same_mse, out_dir / f"{out_stem}_same_formula_mse.txt")

    _plot_histograms(
        all_cos, same_cos, all_mse, same_mse, out_dir / f"{out_stem}_histograms.png"
    )

    # Save summary
    with open(args.output, "w") as f:
        f.write(f"Embedding type : {args.embedding}\n")
        f.write(f"Total molecules: {total}\n")
        f.write(f"Sample size    : {len(sample_arr)}\n")
        f.write(f"Pairs sampled  : {args.n_pairs}\n\n")
        _write_stats(f, "All pairs - Cosine Similarity", all_cos)
        _write_stats(f, "All pairs - MSE", all_mse)
        _write_stats(f, "Same Formula - Cosine Similarity", same_cos)
        _write_stats(f, "Same Formula - MSE", same_mse)

    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
