"""
Token-based spectrum representation (Phase 2 of the graph → tokens migration).

This package replaces the graph-based representation (PyG ``Data`` + LMDB
pickled graphs) with a variable-length sequence of fragment tokens plus a
CLS / global token, with an optional precomputed pairwise attention mask.

Public surface:
- :func:`iter_tokens`        : streaming per-spectrum token dicts
- :func:`get_tokens`         : list-form wrapper around :func:`iter_tokens`
- :func:`get_tokens_batch`   : DataLoader-style batched variant
                              (single dict of padded numpy arrays)
- :data:`TOKEN_FEATURE_SPEC` : versioned descriptor of the token layout
- :mod:`.mask_builders`      : registry of attention-mask builders
- :mod:`.token_builder`      : implementation of :func:`iter_tokens` /
  :func:`get_tokens` / :func:`get_tokens_batch`
"""

from .mask_builders import (
    MASK_BUILDERS,
    MaskBuilder,
    all_to_all_mask,
    anti_directed_tree_mask,
    formula_dominance_mask,
    get_mask_builder,
    none_mask,
)
from .token_builder import (
    TOKEN_FEATURE_SPEC,
    DataConfigType,
    get_tokens,
    get_tokens_batch,
    iter_tokens,
)

__all__ = [
    # token builder
    "iter_tokens",
    "get_tokens",
    "get_tokens_batch",
    "TOKEN_FEATURE_SPEC",
    "DataConfigType",
    # mask builders
    "MASK_BUILDERS",
    "MaskBuilder",
    "formula_dominance_mask",
    "anti_directed_tree_mask",
    "all_to_all_mask",
    "none_mask",
    "get_mask_builder",
]
