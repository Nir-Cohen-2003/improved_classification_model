"""Shared embedding cache utilities.

Provides disk-backed caching for molecular embeddings with a background writer
thread.  Embeddings are stored in a Parquet file keyed by SMILES, with a
column named ``embedding_<type>``.
"""

import queue
import threading
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl


def get_embedding_column_name(embedding_type: str) -> str:
    return f"embedding_{embedding_type}"


def get_cache_dir(source_path: Path, embedding_type: str) -> Path:
    """Return a deterministic cache directory next to *source_path*."""
    return source_path.parent / f"{source_path.stem}_embeddings_{embedding_type}"


def load_embeddings_from_cache(
    cache_dir: Path,
    col_name: str,
    key_col: str = "SMILES",
) -> Dict[str, np.ndarray]:
    """Load embeddings from the consolidated cache and any pending batches.

    Args:
        cache_dir: Directory that holds ``cache.parquet`` and optionally a
            ``pending/`` subdirectory.
        col_name: Name of the column that stores the embedding vectors.
        key_col: Name of the SMILES key column (default: ``SMILES``).

    Returns:
        Mapping from SMILES string to its embedding vector.
    """
    cache_file = cache_dir / "cache.parquet"
    pending_dir = cache_dir / "pending"
    cached: Dict[str, np.ndarray] = {}

    if cache_file.exists():
        df = pl.read_parquet(cache_file)
        if col_name in df.columns:
            for row in df.iter_rows(named=True):
                cached[row[key_col]] = np.array(row[col_name], dtype=np.float32)

    if pending_dir.exists():
        for pf in pending_dir.glob("*.parquet"):
            df = pl.read_parquet(pf)
            if col_name in df.columns:
                for row in df.iter_rows(named=True):
                    cached[row[key_col]] = np.array(row[col_name], dtype=np.float32)

    return cached


def merge_pending_to_cache(
    cache_dir: Path,
    col_name: str,
    pending_files: List[Path],
    key_col: str = "SMILES",
) -> None:
    """Atomically merge pending batch files into the consolidated cache.

    Writes to a temporary file and then replaces the old cache so the cache
    is never in a partially-written state.
    """
    if not pending_files:
        return

    cache_file = cache_dir / "cache.parquet"
    new_dfs = [pl.read_parquet(pf) for pf in pending_files]
    new_df = pl.concat(new_dfs)

    if cache_file.exists():
        existing = pl.read_parquet(cache_file)
        combined = pl.concat([existing, new_df])
    else:
        combined = new_df

    combined = combined.unique(subset=[key_col], keep="last")

    tmp = cache_file.with_suffix(".tmp.parquet")
    combined.write_parquet(tmp)
    tmp.replace(cache_file)

    for pf in pending_files:
        pf.unlink(missing_ok=True)


def writer_worker(
    q: queue.Queue,
    cache_dir: Path,
    col_name: str,
    key_col: str = "SMILES",
) -> None:
    """Background worker that receives (smiles, embeddings) and writes to cache.

    Place ``None`` on the queue to signal shutdown.  The worker will merge all
    pending batches into ``cache.parquet`` before returning.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    pending_dir = cache_dir / "pending"
    pending_dir.mkdir(parents=True, exist_ok=True)
    pending_files: List[Path] = []
    batch_id = 0

    while True:
        item = q.get()
        if item is None:
            break
        smiles, embeddings = item
        df = pl.DataFrame({
            key_col: smiles,
            col_name: embeddings.tolist(),
        })
        path = pending_dir / f"batch_{batch_id:06d}.parquet"
        df.write_parquet(path)
        pending_files.append(path)
        batch_id += 1

    merge_pending_to_cache(cache_dir, col_name, pending_files, key_col)
