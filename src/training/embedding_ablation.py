"""Shared representation mixing for embedding-fidelity classifier phases."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import torch

from ..data.mol_annotation import EMBEDDING_DIMS


@dataclass(frozen=True)
class FidelityTarget:
    target_name: str
    output_dim: int


def resolve_fidelity_target(target_name: Any, output_dim: Any) -> FidelityTarget:
    expected_dim = EMBEDDING_DIMS.get(target_name) if isinstance(target_name, str) else None
    if expected_dim is None:
        raise ValueError(
            f"Embedding-fidelity requires a registered embedding target; target_name={target_name!r}, "
            f"known_targets={sorted(EMBEDDING_DIMS)!r}."
        )
    if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim <= 0 or output_dim != expected_dim:
        raise ValueError(
            "Embedding-fidelity target dimension disagrees with the registered target: "
            f"target_name={target_name!r}, expected_dim={expected_dim!r}, output_dim={output_dim!r}."
        )
    return FidelityTarget(target_name, output_dim)


def validate_fidelity_head_provenance(provenance: Any) -> FidelityTarget:
    if not isinstance(provenance, Mapping):
        raise ValueError(f"Embedding-fidelity requires checkpoint head provenance mapping; provenance={provenance!r}.")
    target_name = provenance.get("target_name")
    output_dim = provenance.get("output_dim")
    if provenance.get("target_kind") != "EMBEDDING" or provenance.get("single_target") is not True:
        raise ValueError(
            "Embedding-fidelity requires an attested single-target embedding head: "
            f"target_kind={provenance.get('target_kind')!r}, single_target={provenance.get('single_target')!r}."
        )
    return resolve_fidelity_target(target_name, output_dim)


def validate_fraction(fraction: Any) -> float:
    if isinstance(fraction, bool) or not isinstance(fraction, Real):
        raise ValueError(f"ablation_ground_truth_embedding_fraction must be a finite number in [0, 1], got {fraction!r}.")
    value = float(fraction)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"ablation_ground_truth_embedding_fraction must be finite and in [0, 1], got {fraction!r}.")
    return value


def _validate_torch(value: torch.Tensor, name: str, expected_dim: int) -> None:
    if value.ndim != 2 or value.shape[-1] != expected_dim:
        raise ValueError(f"{name} must have shape [rows, {expected_dim}], got shape={tuple(value.shape)!r}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must use a floating dtype, got dtype={value.dtype!r}.")
    if not torch.isfinite(value).all():
        bad = value[~torch.isfinite(value)][:5].detach().cpu().tolist()
        raise ValueError(f"{name} contains non-finite values: shape={tuple(value.shape)!r}, examples={bad!r}.")


def mix_embeddings(predicted: torch.Tensor, target: torch.Tensor, fraction: Any, *, expected_dim: int) -> torch.Tensor:
    value = validate_fraction(fraction)
    _validate_torch(predicted, "predicted embeddings", expected_dim)
    _validate_torch(target, "ground-truth embeddings", expected_dim)
    if predicted.shape != target.shape:
        raise ValueError(f"Predicted/target embedding shapes must match: predicted={tuple(predicted.shape)!r}, target={tuple(target.shape)!r}.")
    if predicted.device != target.device:
        raise ValueError(f"Predicted/target embeddings must share a device: predicted_device={predicted.device!s}, target_device={target.device!s}.")
    if value == 0.0:
        return predicted
    if value == 1.0:
        return target
    return (1.0 - value) * predicted + value * target.to(dtype=predicted.dtype)


def mix_embeddings_numpy(predicted: np.ndarray, target: np.ndarray, fraction: Any, *, expected_dim: int) -> np.ndarray:
    value = validate_fraction(fraction)
    predicted, target = np.asarray(predicted), np.asarray(target)
    for name, array in (("predicted embeddings", predicted), ("ground-truth embeddings", target)):
        if array.ndim != 2 or array.shape[-1] != expected_dim:
            raise ValueError(f"{name} must have shape [rows, {expected_dim}], got shape={array.shape!r}.")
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


def pool_consistent_targets_numpy(target: np.ndarray, molecule_ids: np.ndarray) -> np.ndarray:
    target, molecule_ids = np.asarray(target), np.asarray(molecule_ids)
    if target.ndim != 2 or molecule_ids.ndim != 1 or target.shape[0] != molecule_ids.shape[0]:
        raise ValueError(f"Target/molecule alignment failed: target_shape={target.shape!r}, molecule_ids_shape={molecule_ids.shape!r}.")
    if len(molecule_ids) == 0:
        return target[:0].reshape(0, target.shape[-1])
    rows = []
    for molecule_id in np.unique(molecule_ids):
        group = target[molecule_ids == molecule_id]
        if not np.array_equal(group, np.broadcast_to(group[0], group.shape)):
            raise ValueError(f"Conflicting embedding targets for molecule_id={molecule_id.item() if isinstance(molecule_id, np.generic) else molecule_id!r}: shape={group.shape!r}, values={group.tolist()!r}.")
        rows.append(group[0])
    return np.stack(rows)


def pool_and_mix_torch(predicted: torch.Tensor, target: torch.Tensor, molecule_ids: torch.Tensor, fraction: Any, *, expected_dim: int) -> torch.Tensor:
    _validate_torch(predicted, "predicted embeddings", expected_dim)
    _validate_torch(target, "ground-truth embeddings", expected_dim)
    if predicted.shape != target.shape or predicted.shape[0] != molecule_ids.shape[0]:
        raise ValueError(f"Molecule embedding alignment failed: predicted_shape={tuple(predicted.shape)!r}, target_shape={tuple(target.shape)!r}, molecule_ids_shape={tuple(molecule_ids.shape)!r}.")
    if molecule_ids.device != predicted.device:
        raise ValueError(f"Molecule IDs and embeddings must share a device: molecule_ids_device={molecule_ids.device!s}, embedding_device={predicted.device!s}.")
    if molecule_ids.ndim != 1:
        raise ValueError(f"Molecule IDs must have shape [rows], got shape={tuple(molecule_ids.shape)!r}.")
    unique = torch.unique(molecule_ids, sorted=True)
    pred_rows, target_rows = [], []
    for molecule_id in unique:
        mask = molecule_ids == molecule_id
        group = target[mask]
        if not torch.allclose(group, group[0].expand_as(group), rtol=0.0, atol=0.0):
            raise ValueError(f"Conflicting embedding targets for molecule_id={int(molecule_id)!r}: shape={tuple(group.shape)!r}, values={group.detach().cpu().tolist()!r}.")
        pred_rows.append(predicted[mask].mean(dim=0))
        target_rows.append(group[0])
    if not pred_rows:
        return mix_embeddings(predicted.new_empty((0, expected_dim)), target.new_empty((0, expected_dim)), fraction, expected_dim=expected_dim)
    return mix_embeddings(torch.stack(pred_rows), torch.stack(target_rows), fraction, expected_dim=expected_dim)


def pool_and_mix_numpy(predicted: np.ndarray, target: np.ndarray, molecule_ids: np.ndarray, fraction: Any, *, expected_dim: int) -> np.ndarray:
    predicted, target, molecule_ids = np.asarray(predicted), np.asarray(target), np.asarray(molecule_ids)
    if predicted.ndim != 2 or predicted.shape != target.shape or predicted.shape[0] != len(molecule_ids):
        raise ValueError(f"Molecule embedding alignment failed: predicted_shape={predicted.shape!r}, target_shape={target.shape!r}, molecule_ids_shape={molecule_ids.shape!r}.")
    if predicted.ndim != 2 or predicted.shape[1] != expected_dim:
        raise ValueError(f"Predicted embeddings must have shape [rows, {expected_dim}], got shape={predicted.shape!r}.")
    if len(molecule_ids) == 0:
        return mix_embeddings_numpy(predicted, target, fraction, expected_dim=expected_dim)
    molecule_keys = np.unique(molecule_ids)
    pooled_pred = np.stack([predicted[molecule_ids == key].mean(axis=0) for key in molecule_keys])
    pooled_target = pool_consistent_targets_numpy(target, molecule_ids)
    return mix_embeddings_numpy(pooled_pred, pooled_target, fraction, expected_dim=expected_dim)


mix_embedding_vectors = mix_embeddings
mix_embedding_vectors_numpy = mix_embeddings_numpy
