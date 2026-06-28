"""
Tests for the attention-mask builder registry.

These tests verify that the new token-pipeline mask builders produce masks
consistent with the existing graph edge rules (``undirected_tree`` /
``all_to_all`` / ``none``) implemented in
``src.data.graph_building.edge_generation``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.graph_building.edge_generation import (
    _get_edges_undirected_tree_numba,
)
from src.data.token_building.mask_builders import (
    MASK_BUILDERS,
    all_to_all_mask,
    anti_directed_tree_mask,
    formula_dominance_mask,
    get_mask_builder,
    none_mask,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def edges_to_adjacency(
    num_nodes: int,
    edges_flat: np.ndarray,
    formula_length: int,
) -> np.ndarray:
    """
    Reconstruct a boolean (num_nodes, num_nodes) adjacency matrix from the
    flattened COO edge array produced by ``_get_edges_undirected_tree_numba``.

    The flat edge array stores ``[src, dst, formula_diff...]`` for each
    directed edge, so ``per_edge_len = 2 + formula_length``.
    """
    adj = np.zeros((num_nodes, num_nodes), dtype=bool)
    if edges_flat.size == 0:
        return adj
    per_edge_len = 2 + formula_length
    if edges_flat.size % per_edge_len != 0:
        raise ValueError(
            f"Edge array size {edges_flat.size} is not divisible by "
            f"per_edge_len={per_edge_len} (num_nodes={num_nodes}, "
            f"formula_length={formula_length})."
        )
    edges = edges_flat.reshape(-1, per_edge_len)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    if src.max(initial=-1) >= num_nodes or dst.max(initial=-1) >= num_nodes:
        raise ValueError(
            f"Edge src/dst index out of range for num_nodes={num_nodes}: "
            f"src.max={src.max()}, dst.max={dst.max()}."
        )
    adj[src, dst] = True
    return adj


def _make_random_formulas(
    n_nodes: int,
    formula_length: int,
    rng: np.random.Generator,
    max_value: int = 9,
) -> np.ndarray:
    """Sample ``n_nodes`` random reduced formulas with integer counts in
    ``[0, max_value]``."""
    return rng.integers(low=0, high=max_value + 1, size=(n_nodes, formula_length)).astype(np.int64)


# ---------------------------------------------------------------------------
# Test: formula_dominance_mask vs _get_edges_undirected_tree_numba
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_formula_dominance_matches_undirected_tree_edges(seed: int):
    """
    For many random reduced-formula spectra, the formula-dominance attention
    mask (off-diagonal entries) must equal the undirected-tree edge set
    produced by the existing Numba routine.
    """
    rng = np.random.default_rng(seed)
    formula_length = 7
    n_trials = 30

    for _ in range(n_trials):
        n_nodes = int(rng.integers(low=2, high=16))  # 2..15
        formula = _make_random_formulas(n_nodes, formula_length, rng)

        # Reference: undirected-tree edges from the existing Numba code.
        edges_flat = _get_edges_undirected_tree_numba(formula, formula_length)
        expected = edges_to_adjacency(n_nodes, edges_flat, formula_length)

        # The attention mask includes self-attention (diagonal True) while
        # the edge array does not. Compare only off-diagonal entries.
        np.fill_diagonal(expected, False)

        # Mask under test: formula_dominance_mask on a single sample.
        key_padding = torch.ones(1, n_nodes, dtype=torch.bool)
        formula_t = torch.from_numpy(formula).unsqueeze(0)  # (1, L, F)
        actual = formula_dominance_mask(formula_t, key_padding)[0].numpy()
        np.fill_diagonal(actual, False)

        assert actual.shape == (n_nodes, n_nodes), (
            f"Mask shape {actual.shape} != ({n_nodes}, {n_nodes}) for seed={seed}"
        )
        assert np.array_equal(actual, expected), (
            f"formula_dominance mask does not match undirected_tree edges for "
            f"seed={seed}, n_nodes={n_nodes}.\n"
            f"formulas=\n{formula}\n"
            f"expected (off-diagonal)={expected.astype(int)}\n"
            f"actual   (off-diagonal)={actual.astype(int)}"
        )


# ---------------------------------------------------------------------------
# Test: all_to_all_mask
# ---------------------------------------------------------------------------


def test_all_to_all_returns_key_padding_outer_product():
    """
    ``all_to_all`` must return exactly the outer product of ``key_padding``
    with itself (every valid token attends to every valid token).
    """
    B, L = 3, 5
    formula = torch.zeros(B, L, 7, dtype=torch.int32)
    key_padding = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    mask = all_to_all_mask(formula, key_padding)
    expected = key_padding.unsqueeze(1) & key_padding.unsqueeze(2)
    assert mask.dtype == torch.bool
    assert mask.shape == (B, L, L)
    assert torch.equal(mask, expected)


# ---------------------------------------------------------------------------
# Test: anti_directed_tree_mask self-attends but is asymmetric
# ---------------------------------------------------------------------------


def test_anti_directed_tree_self_attends_and_is_asymmetric():
    """
    The anti-directed-tree mask should always allow self-attention (diagonal
    True) and should be asymmetric in general (i -> j allowed iff
    formula_i >= formula_j element-wise).
    """
    formula = np.array(
        [
            [2, 1, 0, 1, 0, 0, 0],  # >= next
            [1, 1, 0, 0, 0, 0, 0],  # <= prev
        ],
        dtype=np.int64,
    )
    formula_t = torch.from_numpy(formula).unsqueeze(0)
    key_padding = torch.ones(1, 2, dtype=torch.bool)
    mask = anti_directed_tree_mask(formula_t, key_padding)[0].numpy()
    # Self-attention: diagonal True
    assert mask[0, 0] and mask[1, 1]
    # formula_0 >= formula_1 element-wise → True
    assert mask[0, 1]
    # formula_1 >= formula_0 element-wise → False
    assert not mask[1, 0]


# ---------------------------------------------------------------------------
# Test: none_mask returns None
# ---------------------------------------------------------------------------


def test_none_mask_returns_none():
    formula = torch.zeros(2, 4, 7, dtype=torch.int32)
    key_padding = torch.ones(2, 4, dtype=torch.bool)
    assert none_mask(formula, key_padding) is None


# ---------------------------------------------------------------------------
# Test: get_mask_builder
# ---------------------------------------------------------------------------


def test_get_mask_builder_returns_known_builders():
    for name in MASK_BUILDERS:
        builder = get_mask_builder(name)
        assert builder is MASK_BUILDERS[name]


def test_get_mask_builder_raises_for_unknown_name():
    with pytest.raises(ValueError) as excinfo:
        get_mask_builder("not_a_real_mask")
    msg = str(excinfo.value)
    assert "not_a_real_mask" in msg
    # The error must list every available choice.
    for name in MASK_BUILDERS:
        assert name in msg, f"Available name {name!r} missing from error: {msg}"


# ---------------------------------------------------------------------------
# Test: MASK_BUILDERS registry is well-formed
# ---------------------------------------------------------------------------


def test_mask_builders_registry_keys():
    assert set(MASK_BUILDERS.keys()) == {
        "formula_dominance",
        "anti_directed_tree",
        "all_to_all",
        "none",
    }
