"""Explicit, per-spectrum Stage-1 export contracts.

The training model's ``forward`` may pool spectra by molecule.  Export must
never use that path: caches are keyed by spectrum and are consumed by CV
feature assembly.  This module keeps the model/profile contract independent of
Parquet and Lightning lifecycle code.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

import numpy as np
import torch


@dataclass(frozen=True)
class Stage1ExportProfile:
    schema: str
    mode: str
    encoder_dim: int
    targets: tuple[str, ...]
    output_dims: tuple[tuple[str, int], ...]
    hidden_dims: tuple[tuple[str, int], ...]
    output_columns: tuple[tuple[str, str], ...]
    hidden_columns: tuple[tuple[str, str], ...]
    profile_hash: str
    source_module: str = "src.training.stage1_export"
    vector_dtype: str = "float32"
    spectrum_semantics: str = "one-row-per-spectrum-raw-encoder-and-head"
    config_identity: str = ""

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Stage1ExportProfile":
        required = {"schema", "mode", "encoder_dim", "targets", "output_dims", "hidden_dims", "output_columns", "hidden_columns", "profile_hash", "source_module", "vector_dtype", "spectrum_semantics", "config_identity"}
        missing = sorted(required - set(payload))
        if missing:
            raise ValueError(f"Stage-1 export profile is incomplete: missing={missing}, fields={sorted(payload)}.")
        canonical = {key: payload[key] for key in required if key != "profile_hash"}
        expected = _profile_hash(canonical)
        if payload["profile_hash"] != expected:
            raise ValueError(f"Stage-1 export profile hash mismatch: expected={expected}, actual={payload['profile_hash']!r}.")
        return cls(str(payload["schema"]), str(payload["mode"]), int(payload["encoder_dim"]), tuple(str(x) for x in payload["targets"]), tuple((str(k), int(v)) for k, v in payload["output_dims"].items()), tuple((str(k), int(v)) for k, v in payload["hidden_dims"].items()), tuple((str(k), str(v)) for k, v in payload["output_columns"].items()), tuple((str(k), str(v)) for k, v in payload["hidden_columns"].items()), str(payload["profile_hash"]), str(payload["source_module"]), str(payload["vector_dtype"]), str(payload["spectrum_semantics"]), str(payload["config_identity"]))

    def output_column(self, target: str | None = None) -> str:
        if self.mode == "single":
            if target is not None and target != self.targets[0]:
                raise ValueError(
                    f"Single-target export profile target mismatch: requested={target!r}, "
                    f"available={self.targets!r}."
                )
            return dict(self.output_columns)[self.targets[0]]
        if target is None:
            raise ValueError(
                f"Multi-target export requires an explicit target; available={self.targets!r}."
            )
        try:
            return dict(self.output_columns)[target]
        except KeyError as exc:
            raise ValueError(
                f"Unknown multi-target export target={target!r}; available={self.targets!r}."
            ) from exc

    def hidden_column(self, target: str | None = None) -> str:
        if self.mode == "single":
            if target is not None and target != self.targets[0]:
                raise ValueError(
                    f"Single-target export profile target mismatch: requested={target!r}, "
                    f"available={self.targets!r}."
                )
            return dict(self.hidden_columns)[self.targets[0]]
        if target is None:
            raise ValueError(
                f"Multi-target export requires an explicit target; available={self.targets!r}."
            )
        try:
            return dict(self.hidden_columns)[target]
        except KeyError as exc:
            raise ValueError(
                f"Unknown multi-target export target={target!r}; available={self.targets!r}."
            ) from exc

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "encoder_dim": self.encoder_dim,
            "targets": list(self.targets),
            "output_dims": dict(self.output_dims),
            "hidden_dims": dict(self.hidden_dims),
            "output_columns": dict(self.output_columns),
            "hidden_columns": dict(self.hidden_columns),
            "profile_hash": self.profile_hash,
            "source_module": self.source_module,
            "vector_dtype": self.vector_dtype,
            "spectrum_semantics": self.spectrum_semantics,
            "config_identity": self.config_identity,
        }


def _profile_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_stage1_export_profile(model: Any, training_config: Any) -> Stage1ExportProfile:
    """Build and attest a profile from the constructed model, never width guesses."""
    encoder_dim = int(model.encoder.output_dim)
    is_multi = bool(model.is_multi_target)
    if is_multi:
        heads = model.target_heads
        targets = tuple(sorted(str(name) for name in heads.keys()))
        if not targets:
            raise ValueError("Multi-target Stage-1 model has no target heads to export.")
        output_dims = tuple((name, int(heads[name].output_dim)) for name in targets)
        hidden_dims = tuple((name, int(heads[name].last_hidden_layer_dim)) for name in targets)
        output_columns = tuple((name, f"head_output__{name}") for name in targets)
        hidden_columns = tuple((name, f"last_hidden_layer_embedding__{name}") for name in targets)
        configured = getattr(training_config, "multi_target", None)
        if configured is not None and set(configured) != set(targets):
            raise ValueError(
                f"Stage-1 model/config target mismatch: model_targets={list(targets)!r}, "
                f"configured_targets={list(configured)!r}."
            )
        mode = "multi"
    else:
        target = str(training_config.train_annotation)
        head = model.fingerprint_head
        targets = (target,)
        output_dims = ((target, int(head.output_dim)),)
        hidden_dims = ((target, int(head.last_hidden_layer_dim)),)
        output_columns = ((target, "head_output"),)
        hidden_columns = ((target, "last_hidden_layer_embedding"),)
        mode = "single"
    payload = {
        "schema": "stage1-export-profile-v1",
        "mode": mode,
        "encoder_dim": encoder_dim,
        "targets": list(targets),
        "output_dims": dict(output_dims),
        "hidden_dims": dict(hidden_dims),
        "output_columns": dict(output_columns),
        "hidden_columns": dict(hidden_columns),
        "source_module": "src.training.stage1_export",
        "vector_dtype": "float32",
        "spectrum_semantics": "one-row-per-spectrum-raw-encoder-and-head",
        "config_identity": json.dumps({
            "train_annotation": getattr(training_config, "train_annotation", None),
            "multi_target": getattr(training_config, "multi_target", None),
            "use_ssl": getattr(training_config, "use_ssl", None),
        }, sort_keys=True, separators=(",", ":")),
    }
    return Stage1ExportProfile(
        schema=payload["schema"], mode=mode, encoder_dim=encoder_dim,
        targets=targets, output_dims=output_dims, hidden_dims=hidden_dims,
        output_columns=output_columns, hidden_columns=hidden_columns,
        profile_hash=_profile_hash(payload),
        source_module=payload["source_module"],
        vector_dtype=payload["vector_dtype"],
        spectrum_semantics=payload["spectrum_semantics"],
        config_identity=payload["config_identity"],
    )


def resolve_stage1_embedding_target(training_config: Any, requested_target: str | None) -> dict[str, Any]:
    """Resolve a named embedding head from effective Stage-1 target config."""
    from ..data.mol_annotation import EMBEDDING_DIMS

    if isinstance(training_config, Mapping):
        primary = training_config["train_annotation"]
        configured = training_config["multi_target"] if "multi_target" in training_config else None
    else:
        primary = training_config.train_annotation
        configured = training_config.multi_target
    targets = list(configured) if configured is not None else [primary]
    if len(targets) > 1 and requested_target is None:
        raise ValueError(
            "Stage-1 multi-target embedding export requires an explicit selected target: "
            f"configured_targets={targets!r}."
        )
    target = requested_target if requested_target is not None else primary
    if target not in targets:
        raise ValueError(
            f"Selected Stage-1 embedding target is not exported: selected={target!r}, "
            f"configured_targets={targets!r}."
        )
    if target not in EMBEDDING_DIMS:
        raise ValueError(f"Selected Stage-1 target is not a registered embedding head: target={target!r}.")
    return {"target_name": target, "output_dim": int(EMBEDDING_DIMS[target])}


def resolve_cv_feature_selection(
    profile: Stage1ExportProfile | Mapping[str, Any] | list[Stage1ExportProfile | Mapping[str, Any]],
    source: str,
    requested_target: str | None,
) -> dict[str, Any]:
    if isinstance(profile, list):
        if not profile:
            raise ValueError("CV feature selection requires at least one export profile.")
        resolved = [resolve_cv_feature_selection(item, source, requested_target) for item in profile]
        reference = resolved[0]
        for index, item in enumerate(resolved[1:], 1):
            if (item["source"], item["effective_target"], item["dimension"], item["profile_hash"]) != (reference["source"], reference["effective_target"], reference["dimension"], reference["profile_hash"]):
                raise ValueError(f"CV export profile selection disagreement across folds: reference={reference!r}, fold_index={index}, actual={item!r}.")
        return reference
    if isinstance(profile, Mapping):
        profile = Stage1ExportProfile.from_dict(profile)
    if source not in {"encoder", "head", "last_hidden_layer"}:
        raise ValueError(f"Unsupported CV embedding source={source!r}.")
    if source == "encoder":
        return {"source": source, "requested_target": requested_target,
                "effective_target": None, "dimension": profile.encoder_dim,
                "profile_hash": profile.profile_hash}
    if profile.mode == "single":
        effective = profile.targets[0]
        if requested_target is not None and requested_target != effective:
            raise ValueError(
                f"Single-target CV feature selection requested={requested_target!r}, "
                f"but profile target is {effective!r}."
            )
    else:
        if requested_target is None:
            raise ValueError(
                f"Multi-target CV feature selection requires cv_embedding_target; "
                f"available={profile.targets!r}."
            )
        effective = requested_target
        if effective not in profile.targets:
            raise ValueError(
                f"Unknown cv_embedding_target={effective!r}; available={profile.targets!r}."
            )
    dims = dict(profile.output_dims if source == "head" else profile.hidden_dims)
    return {"source": source, "requested_target": requested_target,
            "effective_target": effective, "dimension": dims[effective],
            "profile_hash": profile.profile_hash}


@torch.no_grad()
def extract_spectrum_embeddings(model: Any, batch: Any, profile: Stage1ExportProfile) -> dict[str, torch.Tensor]:
    """Extract one row per spectrum without pooled ``forward`` or molecule reduction."""
    model.eval()
    encoded = model.encoder(batch)
    if encoded.ndim != 2 or encoded.shape[1] != profile.encoder_dim:
        raise ValueError(
            f"Stage-1 encoder export shape mismatch: expected=(*,{profile.encoder_dim}), "
            f"actual={tuple(encoded.shape)}."
        )
    result: dict[str, torch.Tensor] = {"encoder_embedding": encoded}
    heads = model.target_heads if profile.mode == "multi" else {profile.targets[0]: model.fingerprint_head}
    for target in profile.targets:
        head = heads[target]
        output = head(encoded)
        hidden = head.get_last_hidden_layer(encoded)
        expected_output = dict(profile.output_dims)[target]
        expected_hidden = dict(profile.hidden_dims)[target]
        if output.shape[1] != expected_output or hidden.shape[1] != expected_hidden:
            raise ValueError(
                f"Stage-1 export dimension mismatch for target={target!r}: "
                f"output={tuple(output.shape)}, hidden={tuple(hidden.shape)}, "
                f"expected=({expected_output},{expected_hidden})."
            )
        result[dict(profile.output_columns)[target]] = output
        result[dict(profile.hidden_columns)[target]] = hidden
    return result
