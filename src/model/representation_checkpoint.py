"""Atomic loading of encoder and attested representation heads."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..configs.definitions import MLPHeadConfig, PretrainEncoderConfig
from ..model.stage1_model import SpectralTokenRegressor
from .checkpoint_metadata import MaterializedCheckpoint


def _head_prefix(materialized: MaterializedCheckpoint) -> str:
    state = materialized.state_dict
    prefixes = {
        prefix for prefix in ("fingerprint_head.", "pretraining_head.")
        if any(key.startswith(prefix) for key in state)
    }
    if any(key.startswith("target_heads.") for key in state):
        raise ValueError(
            "Coupled representation transfer requires exactly one single-target head; "
            f"target_heads keys are present in checkpoint={materialized.checkpoint_path!r}."
        )
    if len(prefixes) != 1:
        raise ValueError(
            "Coupled representation transfer requires exactly one representation-head prefix; "
            f"checkpoint={materialized.checkpoint_path!r}, prefixes={sorted(prefixes)!r}."
        )
    return next(iter(prefixes))


def build_representation_head(
    materialized: MaterializedCheckpoint,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor | float,
    *,
    device: str = "cpu",
) -> nn.Module:
    """Build and strictly load the one head attested by ``materialized``."""
    source = materialized.source
    provenance = source.head_provenance
    if source.stage != "pretrain" and not any(k.startswith("pretraining_head.") for k in materialized.state_dict):
        raise ValueError(
            "Self-contained Stage-3 representation restore requires pretraining_head tensors in its own artifact; "
            f"checkpoint={source.checkpoint_path!r}, metadata={source.metadata_path!r}, source_stage={source.stage!r}."
        )
    if provenance is None:
        raise ValueError(
            "Representation transfer requires explicitly attested single-target head provenance; "
            f"checkpoint={source.checkpoint_path!r}, metadata={source.metadata_path!r}."
        )
    prefix = _head_prefix(materialized)
    head_config_payload = dict(provenance["head_config"])
    if "hidden_layers_sizes" in head_config_payload:
        head_config_payload["hidden_layers_sizes"] = list(head_config_payload["hidden_layers_sizes"])
    head_config = MLPHeadConfig(**head_config_payload)
    config = PretrainEncoderConfig(
        architecture=source.architecture,
        mask_logic=source.mask_logic,
        use_collision_energy=source.use_collision_energy,
        fingerprint_dim=int(provenance["output_dim"]),
        fingerprint_head=head_config,
    )
    regressor = SpectralTokenRegressor(
        config=config,
        norm_vec_formula_elements=norm_vec_formula_elements,
        max_dbe_val=max_dbe_val,
        mask_logic=source.mask_logic,
        target_dim=int(provenance["output_dim"]),
        projection_dim=config.projection_dim,
        use_projection_head=False,
    )
    head_state = {
        key.replace(prefix, "", 1): value
        for key, value in materialized.state_dict.items()
        if key.startswith(prefix)
    }
    try:
        regressor.fingerprint_head.load_state_dict(head_state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            "Representation-head state does not match its saved head config: "
            f"checkpoint={source.checkpoint_path!r}, expected_keys={sorted(regressor.fingerprint_head.state_dict())!r}, "
            f"received_keys={sorted(head_state)!r}, error={exc}"
        ) from exc
    head = regressor.fingerprint_head.to(device)
    head.eval()
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    head.output_dim = int(provenance["output_dim"])
    head.target_kind = provenance["target_kind"]
    head.single_target = provenance["single_target"]
    if "target_name" in provenance:
        head.target_name = provenance["target_name"]
    return head


def load_encoder_and_representation_head(
    model: nn.Module,
    materialized: MaterializedCheckpoint,
) -> None:
    """Atomically load a fresh Stage-1 encoder and representation head."""
    if materialized.source.stage != "pretrain":
        raise ValueError(
            "Fresh coupled representation transfer requires a Stage-1 source; "
            f"checkpoint={materialized.checkpoint_path!r}, source_stage={materialized.source.stage!r}. "
            "Use strict/finetuned_full/resume for a self-contained Stage-3 artifact."
        )
    state = materialized.state_dict
    encoder_state = {key: value for key, value in state.items() if key.startswith("encoder.")}
    if not encoder_state:
        raise ValueError(
            "Coupled representation transfer requires encoder tensors; "
            f"checkpoint={materialized.checkpoint_path!r}, available_prefixes={sorted({k.split('.', 1)[0] for k in state})!r}."
        )
    prefix = _head_prefix(materialized)
    if getattr(model, "pretraining_head", None) is None:
        raise ValueError(
            "Coupled representation transfer requires a constructed target pretraining_head; "
            f"checkpoint={materialized.checkpoint_path!r}."
        )
    head_state = {key.replace(prefix, "pretraining_head.", 1): value for key, value in state.items() if key.startswith(prefix)}
    load_state = {**encoder_state, **head_state}
    missing, unexpected = model.load_state_dict(load_state, strict=False)
    missing = [key for key in missing if key.startswith("encoder.") or key.startswith("pretraining_head.")]
    unexpected = [key for key in unexpected if key.startswith("encoder.") or key.startswith("pretraining_head.")]
    if missing or unexpected:
        raise ValueError(
            "Coupled representation transfer did not strictly match encoder/head tensors: "
            f"checkpoint={materialized.checkpoint_path!r}, missing={missing!r}, unexpected={unexpected!r}."
        )
    model.pretraining_head.eval()
    for parameter in model.pretraining_head.parameters():
        parameter.requires_grad_(False)
