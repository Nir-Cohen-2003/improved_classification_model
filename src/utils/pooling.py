"""Numpy-based molecule-level embedding pooling utilities.

Pooling strategies for aggregating per-spectrum embeddings into
per-molecule embeddings, extracted from
``scripts/retrieval_from_pubchem.py``.

Constants:
    POOLING_STRATEGIES: Tuple of valid pooling strategy names.

Functions:
    geometric_median: Weiszfeld's algorithm for geometric median.
    density_weighted_mean: Gaussian-kernel density-weighted mean.
    robust_center: Iteratively reweighted mean.
    cluster_consensus: Mean of most-central fraction.
    pool_embeddings_numpy: Dispatch pooling by strategy.
    reduce_labels_by_mol_numpy: Reduce labels per molecule with
        identity assertion.
"""

from typing import Optional, Tuple

import numpy as np

POOLING_STRATEGIES = ("mean", "median", "density", "robust", "cluster")


def geometric_median(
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


def density_weighted_mean(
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


def robust_center(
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


def cluster_consensus(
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


def pool_embeddings_numpy(
    X: np.ndarray, mol_labels: np.ndarray, strategy: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool rows of X by mol_labels.

    Groups embeddings by molecule label and applies the specified pooling
    strategy to each group.

    Args:
        X: Array of shape (n_spectra, d) with per-spectrum embeddings.
        mol_labels: Array of shape (n_spectra,) with integer molecule IDs.
        strategy: One of POOLING_STRATEGIES.

    Returns:
        Tuple of (X_pooled [M, d], mol_labels_unique [M]),
        where M is the number of unique molecules.
    """
    if strategy not in POOLING_STRATEGIES:
        raise ValueError(
            f"Unknown pooling strategy '{strategy}'. "
            f"Expected one of {POOLING_STRATEGIES}."
        )

    unique_mols, inverse = np.unique(mol_labels, return_inverse=True)
    M = len(unique_mols)
    d = X.shape[1]
    X_pooled = np.empty((M, d), dtype=X.dtype)

    for i in range(M):
        mask = inverse == i
        group = X[mask]
        if group.shape[0] == 0:
            raise ValueError(
                f"Empty group for mol_label {unique_mols[i]} at index {i}. "
                f"mol_labels must map to non-empty groups."
            )
        if group.shape[0] == 1:
            X_pooled[i] = group[0]
        elif strategy == "mean":
            X_pooled[i] = group.mean(axis=0)
        elif strategy == "median":
            X_pooled[i] = geometric_median(group)
        elif strategy == "density":
            X_pooled[i] = density_weighted_mean(group)
        elif strategy == "robust":
            X_pooled[i] = robust_center(group)
        elif strategy == "cluster":
            X_pooled[i] = cluster_consensus(group)
        else:
            raise ValueError(
                f"Unhandled strategy '{strategy}'. "
                f"Expected one of {POOLING_STRATEGIES}."
            )

    return X_pooled, unique_mols


def reduce_labels_by_mol_numpy(
    y: np.ndarray, pt: np.ndarray, mol_labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce labels per molecule by taking the first row per group.

    Asserts that all rows within each molecule are identical.
    If not, raises a ValueError with the offending mol_label and divergent rows.

    Args:
        y: Array of shape (n_spectra, n_classes) with label targets.
        pt: Array of shape (n_spectra, n_classes) with possible targets masks.
        mol_labels: Array of shape (n_spectra,) with integer molecule IDs.

    Returns:
        Tuple of (y_reduced [M, n_classes], pt_reduced [M, n_classes]).
    """
    unique_mols, inverse = np.unique(mol_labels, return_inverse=True)
    M = len(unique_mols)
    C = y.shape[1]
    y_reduced = np.empty((M, C), dtype=y.dtype)
    pt_reduced = np.empty((M, C), dtype=pt.dtype)

    for i in range(M):
        mask = inverse == i
        y_group = y[mask]
        pt_group = pt[mask]
        y_reduced[i] = y_group[0]
        pt_reduced[i] = pt_group[0]

        # Assert all rows in the group are identical per AGENTS.md §III
        if y_group.shape[0] > 1:
            if not np.allclose(y_group, y_group[0:1]):
                _raise_divergent_rows(unique_mols[i], y_group, "y")
            if not np.allclose(pt_group, pt_group[0:1]):
                _raise_divergent_rows(unique_mols[i], pt_group, "possible_targets")

    return y_reduced, pt_reduced


def _raise_divergent_rows(mol_label: int, group: np.ndarray, name: str) -> None:
    """Raise a verbose error for divergent rows within a molecule group."""
    first_row = group[0]
    divergent_mask = ~np.all(np.isclose(group, first_row), axis=1)
    divergent_indices = np.where(divergent_mask)[0]
    raise ValueError(
        f"Divergent {name} rows detected within molecule (mol_label={mol_label}). "
        f"Expected all rows for the same molecule to be identical, but found "
        f"{len(divergent_indices)} divergent row(s) out of {group.shape[0]} total. "
        f"Divergent row indices within group: {divergent_indices.tolist()}. "
        f"First row: {first_row}. "
        f"First divergent row: {group[divergent_indices[0]]}."
    )
