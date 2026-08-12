"""Differentiable PyTorch molecule-level embedding pooling utilities.

Pooling strategies for aggregating per-spectrum embeddings into
per-molecule embeddings, used by the MLP finetuning path.

Functions:
    pool_embeddings_torch: Dispatch pooling by strategy.
    reduce_labels_by_mol_torch: Reduce labels per molecule with
        identity assertion.

Constants:
    POOLING_STRATEGIES: Tuple of valid pooling strategy names.
"""

from typing import Optional, Tuple

import torch

POOLING_STRATEGIES = ("mean", "median", "density", "robust", "cluster")


def molecule_group_plan(mol_label: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return one shared deterministic molecule group plan for a batch."""
    if mol_label.ndim != 1:
        raise ValueError(f"Molecule labels must be rank-1 for grouping, got shape={tuple(mol_label.shape)}.")
    unique_labels, inverse = torch.unique(mol_label, sorted=True, return_inverse=True)
    if unique_labels.numel() == 0:
        raise ValueError(f"Molecule labels are empty; cannot construct a group plan from shape={tuple(mol_label.shape)}.")
    return unique_labels, inverse


def _geometric_median_torch(x_g: torch.Tensor, eps: float = 1e-5, max_iter: int = 100) -> torch.Tensor:
    """Compute geometric median via Weiszfeld's algorithm (torch).

    Weights are computed under ``torch.no_grad()`` for stability
    (straight-through weighting). Gradients flow to the values of ``x_g``
    through the final weighted sum.

    Args:
        x_g: Tensor of shape (n, d).
        eps: Small constant to avoid division by zero.
        max_iter: Maximum number of iterations.

    Returns:
        Tensor of shape (d,) representing the geometric median.
    """
    n = x_g.shape[0]
    median = torch.median(x_g, dim=0).values  # initial estimate
    for _ in range(max_iter):
        distances = torch.norm(x_g - median, dim=1)  # (n,)
        with torch.no_grad():
            weights = 1.0 / (distances + eps)
            weights = weights / weights.sum()
        new_median = (weights.unsqueeze(1) * x_g).sum(0)
        if torch.norm(new_median - median) < eps:
            break
        median = new_median
    return median


def _density_weighted_mean_torch(
    x_g: torch.Tensor, gamma: Optional[float] = None
) -> torch.Tensor:
    """Compute density-weighted mean of embeddings (torch).

    Computes Gaussian-kernel density weights under ``torch.no_grad()``.
    Gradients flow to the values of ``x_g`` through the weighted sum.

    Args:
        x_g: Tensor of shape (n, d).
        gamma: Bandwidth parameter. If None, computed from median pairwise
            squared distance.

    Returns:
        Tensor of shape (d,) representing the density-weighted mean.
    """
    n = x_g.shape[0]
    # Pairwise squared Euclidean distances
    diff = x_g.unsqueeze(1) - x_g.unsqueeze(0)  # (n, n, d)
    dists_sq = (diff**2).sum(dim=2)  # (n, n)

    with torch.no_grad():
        # Upper triangle indices (excluding diagonal)
        triu_idx = torch.triu_indices(n, n, offset=1, device=x_g.device)
        pairwise_dists_sq = dists_sq[triu_idx[0], triu_idx[1]]  # (n*(n-1)/2,)

        if pairwise_dists_sq.numel() == 0:
            return x_g.mean(dim=0)

        median_pairwise_dist_sq = torch.median(pairwise_dists_sq)
        if median_pairwise_dist_sq == 0.0:
            return x_g.mean(dim=0)

        if gamma is None:
            gamma_val = 1.0 / (2.0 * median_pairwise_dist_sq)
        else:
            gamma_val = gamma

        # Gaussian kernel
        K = torch.exp(-gamma_val * dists_sq)  # (n, n)
        rho = K.sum(dim=1)  # (n,)
        weights = rho / rho.sum()  # (n,)

    return (weights.unsqueeze(1) * x_g).sum(dim=0)


def _robust_center_torch(x_g: torch.Tensor, eps: float = 1e-6, max_iter: int = 5) -> torch.Tensor:
    """Compute robust center via iteratively reweighted mean (torch).

    Weights are computed under ``torch.no_grad()``. Gradients flow to the
    values of ``x_g`` through the final weighted sum.

    Args:
        x_g: Tensor of shape (n, d).
        eps: Small constant to avoid division by zero.
        max_iter: Maximum number of iterations.

    Returns:
        Tensor of shape (d,) representing the robust center.
    """
    center = x_g.mean(dim=0)
    for _ in range(max_iter):
        distances = torch.norm(x_g - center, dim=1)
        with torch.no_grad():
            weights = 1.0 / (distances + eps)
            weights = weights / weights.sum()
        center = (weights.unsqueeze(1) * x_g).sum(dim=0)
    return center


def _cluster_consensus_torch(x_g: torch.Tensor, keep_frac: float = 0.6) -> torch.Tensor:
    """Compute cluster consensus mean (torch).

    Selection indices (argsort) are computed under ``torch.no_grad()``.
    Gradients flow to the values of the selected embeddings through
    ``x_g[keep_idx].mean(0)``.

    Args:
        x_g: Tensor of shape (n, d).
        keep_frac: Fraction of most-central embeddings to keep.

    Returns:
        Tensor of shape (d,) representing the mean of kept embeddings.
    """
    n = x_g.shape[0]
    if n <= 2:
        return x_g.mean(dim=0)

    # Pairwise distances
    diff = x_g.unsqueeze(1) - x_g.unsqueeze(0)
    dists = torch.norm(diff, dim=2)  # (n, n)
    mean_dists = dists.mean(dim=1)  # (n,)

    with torch.no_grad():
        n_keep = max(1, min(n, int(torch.ceil(torch.tensor(n * keep_frac, dtype=torch.float)).item())))
        keep_idx = torch.argsort(mean_dists)[:n_keep]

    return x_g[keep_idx].mean(dim=0)


def pool_embeddings_torch(
    x: torch.Tensor, mol_label: torch.Tensor, strategy: str
) -> torch.Tensor:
    """Pool rows of ``x`` by ``mol_label`` (differentiable in ``x``).

    Groups embeddings by molecule label and applies the specified pooling
    strategy to each group. All operations are differentiable in ``x``
    (straight-through weighting for iterative strategies).

    **Ordering constraint:** Uses ``torch.unique(mol_label, sorted=True)``
    for deterministic group ordering. ``reduce_labels_by_mol_torch`` must
    use the same ordering so that pooled embeddings and reduced labels are
    row-aligned.

    Args:
        x: Tensor of shape ``(B, d)`` with per-spectrum embeddings.
        mol_label: Tensor of shape ``(B,)`` with int64 molecule IDs.
        strategy: One of ``POOLING_STRATEGIES``.

    Returns:
        Tensor of shape ``(M, d)`` with pooled embeddings, where ``M`` is
        the number of unique molecules in the batch.

    Raises:
        ValueError: If ``strategy`` is unknown or a group is empty.
    """
    if strategy not in POOLING_STRATEGIES:
        raise ValueError(
            f"Unknown pooling strategy '{strategy}'. "
            f"Expected one of {POOLING_STRATEGIES}."
        )

    unique_labels, inverse = molecule_group_plan(mol_label)
    M = len(unique_labels)
    d = x.shape[1]
    device = x.device
    dtype = x.dtype

    if M == 0:
        raise ValueError(
            f"mol_label tensor is empty (shape {mol_label.shape}). "
            f"Must contain at least one molecule."
        )

    # --- mean: vectorised scatter-mean via one-hot matmul (no Python loop) ---
    # Uses one_hot.T @ x to produce a fully differentiable scatter-sum;
    # in-place index_add_ on a requires_grad=False leaf would block gradients.
    if strategy == "mean":
        one_hot = torch.zeros(x.shape[0], M, dtype=dtype, device=device)
        one_hot.scatter_(1, inverse.unsqueeze(1), 1.0)

        pooled = one_hot.T @ x  # [M, B] @ [B, d] → [M, d], differentiable in x
        counts = one_hot.sum(dim=0)  # [M]

        if (counts == 0).any():
            zero_labels = unique_labels[counts == 0]
            raise ValueError(
                f"Empty group(s) detected for mol_label(s) {zero_labels.tolist()}. "
                f"Every unique mol_label must have at least one corresponding row in x."
            )
        pooled = pooled / counts.unsqueeze(1)
        return pooled

    # --- non-mean strategies: per-group loop (M is small per batch) ---
    pooled = torch.zeros(M, d, dtype=dtype, device=device)

    for i in range(M):
        mask = inverse == i
        x_g = x[mask]  # (n_i, d)
        n_i = x_g.shape[0]

        if n_i == 0:
            raise ValueError(
                f"Empty group for mol_label {unique_labels[i].item()} at index {i}. "
                f"mol_label must map to non-empty groups."
            )

        if n_i == 1:
            pooled[i] = x_g[0]
        elif strategy == "median":
            pooled[i] = _geometric_median_torch(x_g)
        elif strategy == "density":
            pooled[i] = _density_weighted_mean_torch(x_g)
        elif strategy == "robust":
            pooled[i] = _robust_center_torch(x_g)
        elif strategy == "cluster":
            pooled[i] = _cluster_consensus_torch(x_g)
        else:
            raise ValueError(
                f"Unhandled strategy '{strategy}'. "
                f"Expected one of {POOLING_STRATEGIES}."
            )

    return pooled


def reduce_labels_by_mol_torch(
    y: torch.Tensor, pt: Optional[torch.Tensor], mol_label: torch.Tensor
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Reduce labels per molecule by taking the first row per group.

    **Ordering constraint:** Uses ``torch.unique(mol_label, sorted=True)``
    internally (same ordering as ``pool_embeddings_torch``), guaranteeing
    row-aligned outputs.

    Asserts that all rows within each molecule group are identical. If not,
    raises a ``ValueError`` with the offending ``mol_label`` and divergent
    rows (per AGENTS.md §III).

    Args:
        y: Tensor of shape ``(B, C)`` with label targets.
        pt: Tensor of shape ``(B, C)`` with possible-targets masks, or
            ``None``.
        mol_label: Tensor of shape ``(B,)`` with int64 molecule IDs.

    Returns:
        Tuple ``(y_reduced, pt_reduced, mol_labels_unique)``:
        - ``y_reduced``: shape ``(M, C)``.
        - ``pt_reduced``: shape ``(M, C)``, or ``None`` if ``pt`` was ``None``.
        - ``mol_labels_unique``: shape ``(M,)`` — the unique mol_labels in
          sorted order. Needed by ``test_step`` for per-molecule ID storage.
    """
    unique_labels, inverse = molecule_group_plan(mol_label)
    M = len(unique_labels)
    C = y.shape[1]
    device = y.device
    dtype = y.dtype

    y_reduced = torch.zeros(M, C, dtype=dtype, device=device)
    pt_reduced: Optional[torch.Tensor] = None
    if pt is not None:
        pt_reduced = torch.zeros(M, C, dtype=pt.dtype, device=device)

    for i in range(M):
        mask = inverse == i
        y_group = y[mask]
        y_reduced[i] = y_group[0]

        if pt is not None and pt_reduced is not None:
            pt_group = pt[mask]
            pt_reduced[i] = pt_group[0]

        # Assert all rows in the group are identical (AGENTS.md §III)
        if y_group.shape[0] > 1:
            if not torch.allclose(y_group, y_group[0:1].expand_as(y_group)):
                _raise_divergent_rows_torch(unique_labels[i].item(), y_group, "y", device)
            if pt is not None and pt_reduced is not None:
                pt_group = pt[mask]
                if not torch.allclose(pt_group, pt_group[0:1].expand_as(pt_group)):
                    _raise_divergent_rows_torch(
                        unique_labels[i].item(), pt_group, "possible_targets", device
                    )

    return y_reduced, pt_reduced, unique_labels


def _raise_divergent_rows_torch(mol_label: int, group: torch.Tensor, name: str, device: torch.device) -> None:
    """Raise a verbose error for divergent rows within a molecule group."""
    first_row = group[0:1]
    # Per-element closeness check
    close_mask = torch.isclose(group, first_row.expand_as(group))  # (n, C)
    divergent_mask = ~close_mask.all(dim=1)  # (n,)
    divergent_indices = torch.where(divergent_mask)[0]
    raise ValueError(
        f"Divergent {name} rows detected within molecule (mol_label={mol_label}). "
        f"Expected all rows for the same molecule to be identical, but found "
        f"{len(divergent_indices)} divergent row(s) out of {group.shape[0]} total. "
        f"Divergent row indices within group: {divergent_indices.tolist()}. "
        f"First row: {first_row[0].tolist()}. "
        f"First divergent row: {group[divergent_indices[0]].tolist()}."
    )
