"""
Attention-mask builders for the spectral-token encoder.

This module exposes a registry (``MASK_BUILDERS``) of vectorized mask-logic
callables, each taking a batched fragment-formula tensor and a key-padding
mask and returning a (B, L, L) boolean attention mask (or ``None`` for
"no pairwise mask, only the key-padding mask").

The available mask logics are the same as the graph-edge rules used by the
previous ``undirected_tree`` / ``anti_directed_tree`` / ``all_to_all`` graph
types, so that swapping the representation does not change which fragments
may attend to which other fragments.

Public surface
--------------
- ``MaskBuilder``     : type alias for the builder callable
- ``MASK_BUILDERS``   : dict ``{name: builder}`` registry
- ``get_mask_builder``: lookup helper that fails fast with a verbose error
- ``formula_dominance_mask``   : builder for undirected_tree-style masks
- ``anti_directed_tree_mask``  : builder for parent->child directed masks
- ``all_to_all_mask``          : builder for full-attention among valid tokens
- ``none_mask``                : builder returning ``None`` (key-padding only)

All builders are required to be **fully vectorized** (no Python loops) so
they remain traceable under ``torch.compile``.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

# ---------------------------------------------------------------------------
# Type alias for a mask builder callable
# ---------------------------------------------------------------------------

# A mask builder takes a batched (B, L, F) int formula tensor and a (B, L)
# bool key_padding mask, and returns either a (B, L, L) bool attention mask
# (True = allowed to attend) or ``None`` to signal "no pairwise mask".
MaskBuilder = Callable[[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]


# ---------------------------------------------------------------------------
# Builder implementations
# ---------------------------------------------------------------------------


def formula_dominance_mask(
    formula: torch.Tensor,
    key_padding: torch.Tensor,
) -> torch.Tensor:
    """
    Undirected formula-dominance mask (matches the ``undirected_tree`` edge rule).

    Fragment ``i`` may attend to fragment ``j`` iff
    ``formula_i >= formula_j`` element-wise OR
    ``formula_j >= formula_i`` element-wise.

    Fully vectorized over (B, L, L, F).
    """
    diff = formula.unsqueeze(2) - formula.unsqueeze(1)  # (B, L, L, F)
    all_pos = (diff >= 0).all(dim=-1)
    all_neg = (diff <= 0).all(dim=-1)
    pairwise = all_pos | all_neg
    valid = key_padding.unsqueeze(1) & key_padding.unsqueeze(2)
    return pairwise & valid


def anti_directed_tree_mask(
    formula: torch.Tensor,
    key_padding: torch.Tensor,
) -> torch.Tensor:
    """
    Directed parent-to-child formula-dominance mask.

    Fragment ``i`` may attend to fragment ``j`` iff
    ``formula_i >= formula_j`` element-wise.

    Fully vectorized over (B, L, L, F).
    """
    diff = formula.unsqueeze(2) - formula.unsqueeze(1)  # (B, L, L, F)
    all_pos = (diff >= 0).all(dim=-1)
    valid = key_padding.unsqueeze(1) & key_padding.unsqueeze(2)
    return all_pos & valid


def all_to_all_mask(
    formula: torch.Tensor,
    key_padding: torch.Tensor,
) -> torch.Tensor:
    """
    Every valid token attends to every valid token (no pairwise restriction).

    Only the key-padding mask is applied; ``formula`` is accepted for signature
    uniformity but unused.
    """
    return key_padding.unsqueeze(1) & key_padding.unsqueeze(2)


def none_mask(
    formula: torch.Tensor,
    key_padding: torch.Tensor,
) -> None:
    """
    No pairwise mask. Returning ``None`` signals that only the key-padding
    mask should be applied (full self-attention among valid tokens).
    """
    return None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MASK_BUILDERS: dict[str, MaskBuilder] = {
    "formula_dominance": formula_dominance_mask,
    "anti_directed_tree": anti_directed_tree_mask,
    "all_to_all": all_to_all_mask,
    "none": none_mask,
}


def get_mask_builder(name: str) -> MaskBuilder:
    """
    Look up a mask builder by name. Fails fast with a verbose ``ValueError``
    if the name is unknown, listing both the requested name and the set of
    available names.
    """
    if name not in MASK_BUILDERS:
        raise ValueError(
            f"Unknown mask logic: '{name}'. "
            f"Requested name={name!r}; "
            f"available names={sorted(MASK_BUILDERS.keys())}."
        )
    return MASK_BUILDERS[name]
