"""Shared representation mixing for embedding-fidelity classifier phases.

The fidelity contract operates in the attested 384-dimensional ChemBERTa-v3
space.  Both the token MLP and tabular classifiers call these helpers so that
there is one endpoint and dtype policy.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
import torch

EMBEDDING_DIM = 384
EXPECTED_HEAD_PROVENANCE = {
    "target_kind": "EMBEDDING",
    "target_name": "chemberta-v3",
    "single_target": True,
    "output_dim": EMBEDDING_DIM,
}


def validate_fidelity_head_provenance(provenance: Any) -> None:
    if not isinstance(provenance, Mapping):
        raise ValueError(
            "Embedding-fidelity requires checkpoint head provenance mapping with "
            f"{EXPECTED_HEAD_PROVENANCE!r}; provenance={provenance!r}."
        )
    mismatches = {
        key: {"expected": expected, "observed": provenance.get(key)}
        for key, expected in EXPECTED_HEAD_PROVENANCE.items()
        if provenance.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            "Embedding-fidelity requires the ChemBERTa-v3 384-D single-target representation head; "
            f"mismatches={mismatches!r}, provenance={provenance!r}."
        )


def validate_fraction(fraction: Any) -> float:
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError(f"ablation_ground_truth_embedding_fraction must be a finite number in [0, 1], got {fraction!r}.")
    value = float(fraction)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"ablation_ground_truth_embedding_fraction must be finite and in [0, 1], got {fraction!r}.")
    return value


def _validate_torch(value: torch.Tensor, name: str) -> None:
    if value.ndim != 2 or value.shape[-1] != EMBEDDING_DIM:
        raise ValueError(f"{name} must have shape [rows, {EMBEDDING_DIM}], got shape={tuple(value.shape)!r}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got dtype={value.dtype!r}.")
    if not torch.isfinite(value).all():
        bad = value[~torch.isfinite(value)][:5].detach().cpu().tolist()
        raise ValueError(f"{name} contains non-finite values: shape={tuple(value.shape)!r}, examples={bad!r}.")


def mix_embeddings(predicted: torch.Tensor, target: torch.Tensor, fraction: Any) -> torch.Tensor:
    """Mix already molecule-pooled predicted and target vectors.

    Endpoint branches intentionally return the original tensor object, rather
    than performing arithmetic that changes dtype or identity.
    """
    value = validate_fraction(fraction)
    _validate_torch(predicted, "predicted embeddings")
    _validate_torch(target, "ground-truth embeddings")
    if predicted.shape != target.shape:
        raise ValueError(f"Predicted/target embedding shapes must match: predicted={tuple(predicted.shape)!r}, target={tuple(target.shape)!r}.")
    if predicted.device != target.device:
        raise ValueError(f"Predicted/target embeddings must share a device: predicted_device={predicted.device!s}, target_device={target.device!s}.")
    if value == 0.0:
        return predicted
    if value == 1.0:
        return target
    return (1.0 - value) * predicted + value * target.to(dtype=predicted.dtype)


def mix_embeddings_numpy(predicted: np.ndarray, target: np.ndarray, fraction: Any) -> np.ndarray:
    value = validate_fraction(fraction)
    predicted = np.asarray(predicted)
    target = np.asarray(target)
    for name, array in (("predicted embeddings", predicted), ("ground-truth embeddings", target)):
        if array.ndim != 2 or array.shape[-1] != EMBEDDING_DIM:
            raise ValueError(f"{name} must have shape [rows, {EMBEDDING_DIM}], got shape={array.shape!r}.")
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"{name} must use a floating dtype, got dtype={array.dtype!r}.")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values: shape={array.shape!r}.")
    if predicted.shape != target.shape:
        raise ValueError(f"Predicted/target embedding shapes must match: predicted={predicted.shape!r}, target={target.shape!r}.")
    if value == 0.0:
        return predicted
    if value == 1.0:
        return target
    return ((1.0 - value) * predicted + value * target.astype(predicted.dtype, copy=False)).astype(predicted.dtype, copy=False)


def pool_and_mix_torch(predicted: torch.Tensor, target: torch.Tensor, molecule_ids: torch.Tensor, fraction: Any) -> torch.Tensor:
    """Mean-pool spectra by molecule, validate target consistency, then mix."""
    _validate_torch(predicted, "predicted embeddings")
    _validate_torch(target, "ground-truth embeddings")
    if predicted.shape != target.shape or predicted.shape[0] != molecule_ids.shape[0]:
        raise ValueError(f"Molecule embedding alignment failed: predicted_shape={tuple(predicted.shape)!r}, target_shape={tuple(target.shape)!r}, molecule_ids_shape={tuple(molecule_ids.shape)!r}.")
    if molecule_ids.device != predicted.device:
        raise ValueError(f"Molecule IDs and embeddings must share a device: molecule_ids_device={molecule_ids.device!s}, embedding_device={predicted.device!s}.")
    if molecule_ids.ndim != 1:
        raise ValueError(f"Molecule IDs must have shape [rows], got shape={tuple(molecule_ids.shape)!r}.")
    unique = torch.unique(molecule_ids, sorted=True)
    pred_rows = []
    target_rows = []
    for molecule_id in unique:
        mask = molecule_ids == molecule_id
        target_group = target[mask]
        if not torch.allclose(target_group, target_group[0].expand_as(target_group), rtol=0.0, atol=0.0):
            raise ValueError(f"Conflicting ChemBERTa targets for molecule_id={int(molecule_id)!r}: shape={tuple(target_group.shape)!r}, values={target_group.detach().cpu().tolist()!r}.")
        pred_rows.append(predicted[mask].mean(dim=0))
        target_rows.append(target_group[0])
    return mix_embeddings(torch.stack(pred_rows), torch.stack(target_rows), fraction)


def pool_and_mix_numpy(predicted: np.ndarray, target: np.ndarray, molecule_ids: np.ndarray, fraction: Any) -> np.ndarray:
    predicted = np.asarray(predicted)
    target = np.asarray(target)
    molecule_ids = np.asarray(molecule_ids)
    if predicted.ndim != 2 or target.ndim != 2 or predicted.shape != target.shape or predicted.shape[0] != len(molecule_ids):
        raise ValueError(f"Molecule embedding alignment failed: predicted_shape={predicted.shape!r}, target_shape={target.shape!r}, molecule_ids_shape={molecule_ids.shape!r}.")
    pred_rows = []
    target_rows = []
    for molecule_id in np.unique(molecule_ids):
        mask = molecule_ids == molecule_id
        target_group = target[mask]
        if not np.array_equal(target_group, target_group[0:1]):
            raise ValueError(f"Conflicting ChemBERTa targets for molecule_id={molecule_id!r}: shape={target_group.shape!r}, values={target_group.tolist()!r}.")
        pred_rows.append(predicted[mask].mean(axis=0))
        target_rows.append(target_group[0])
    return mix_embeddings_numpy(np.stack(pred_rows), np.stack(target_rows), fraction)

# Descriptive aliases for callers and tests.
mix_embedding_vectors = mix_embeddings
mix_embedding_vectors_numpy = mix_embeddings_numpy
