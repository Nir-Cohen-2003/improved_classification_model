"""Checkpoint-owned metadata and state resolution for Stage 3.

Stage 3 models are reconstructed from the encoder checkpoint rather than from
an independently duplicated encoder configuration.  This module is deliberately
shared by training and inference so legacy metadata is interpreted identically.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import yaml

from ..configs.definitions import (
    EncoderArchitectureConfig,
    FinetuneModelConfig,
    MLPHeadConfig,
)
from ..data.mol_annotation import EMBEDDING_DIMS


_REPRESENTATION_TARGET_KINDS = {"FINGERPRINT", "EMBEDDING"}


_ENCODER_FIELDS = {f.name for f in fields(EncoderArchitectureConfig)}
_HEAD_FIELDS = {f.name for f in fields(MLPHeadConfig)}
_ENERGY_VALUES = {"always", "never", "when_available"}
_ARTIFACT_SCHEMA_VERSION = 1
_ARTIFACT_STAGES = {"pretrain", "finetune"}


def normalize_use_collision_energy(value: Any) -> str:
    if isinstance(value, bool):
        return "always" if value else "never"
    if value not in _ENERGY_VALUES:
        raise ValueError(
            "Invalid use_collision_energy in checkpoint metadata: "
            f"expected one of {sorted(_ENERGY_VALUES)} or a legacy boolean, got {value!r}."
        )
    return str(value)


def normalize_architecture(value: Any) -> EncoderArchitectureConfig:
    """Convert a saved architecture mapping/dataclass to the canonical config."""
    if isinstance(value, EncoderArchitectureConfig):
        return copy.deepcopy(value)
    if not isinstance(value, Mapping):
        raise ValueError(
            "Checkpoint encoder architecture metadata must be a mapping; "
            f"got {type(value).__name__}: {value!r}."
        )
    aliases = {
        "hidden_size": "hidden_dim",
        "num_layers": "depth",
        "n_heads": "heads",
        "formula_featurizer": "formula_featurizer_type",
    }
    normalized = {aliases.get(key, key): item for key, item in value.items()}
    unknown = sorted(set(normalized) - _ENCODER_FIELDS)
    if unknown:
        raise ValueError(
            "Checkpoint encoder architecture contains unknown fields, so it cannot "
            f"be normalized safely: {unknown!r}."
        )
    return EncoderArchitectureConfig(**normalized)


def normalize_head_config(value: Any) -> MLPHeadConfig:
    if isinstance(value, MLPHeadConfig):
        config = copy.deepcopy(value)
    else:
        if not isinstance(value, Mapping):
            raise ValueError(
                "Pretrained representation-head metadata must be a mapping; "
                f"got {type(value).__name__}: {value!r}."
            )
        unknown = sorted(set(value) - _HEAD_FIELDS)
        if unknown:
            raise ValueError(
                "Pretrained representation-head metadata contains unknown fields: "
                f"{unknown!r}."
            )
        config = MLPHeadConfig(**dict(value))
    invalid_sizes = [
        size for size in config.hidden_layers_sizes
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0
    ]
    if invalid_sizes:
        raise ValueError(
            "Pretrained representation-head hidden layer sizes must be positive "
            f"integers; got {invalid_sizes!r} in {config.hidden_layers_sizes!r}."
        )
    return config


def normalize_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize Lightning and torch.compile wrappers without dropping tensors."""
    is_lightning = any(key.startswith("model.") for key in state_dict)
    result: dict[str, torch.Tensor] = {}
    for original, tensor in state_dict.items():
        key = original
        if is_lightning:
            if not key.startswith("model."):
                continue
            key = key[len("model."):]
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        key = key.replace("._orig_mod.", ".")
        if key in result:
            raise ValueError(
                "Checkpoint state key normalization produced a duplicate key: "
                f"original_key={original!r}, normalized_key={key!r}."
            )
        result[key] = tensor
    return result


class CheckpointMetadata:
    """Fully resolved metadata needed to construct a checkpoint-backed encoder."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        metadata_path: Path,
        stage: str,
        architecture: EncoderArchitectureConfig,
        mask_logic: str,
        use_collision_energy: str,
        state_dict: dict[str, torch.Tensor],
        head_provenance: Optional[dict[str, Any]] = None,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.metadata_path = metadata_path
        self.stage = stage
        self.architecture = architecture
        self.mask_logic = mask_logic
        self.use_collision_energy = use_collision_energy
        self.state_dict = state_dict
        self.head_provenance = head_provenance

    @property
    def resolved_model(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "encoder_architecture": asdict(self.architecture),
            "mask_logic": self.mask_logic,
            "use_collision_energy": self.use_collision_energy,
        }
        if self.head_provenance is not None:
            result["pretrained_head"] = copy.deepcopy(self.head_provenance)
        return result


def _checkpoint_file(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        matches = sorted(candidate.glob("*.ckpt"))
        if not matches:
            raise FileNotFoundError(
                f"Checkpoint directory {str(candidate)!r} contains no .ckpt file."
            )
        return matches[0]
    if not candidate.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {str(candidate)!r}.")
    return candidate


def _load_metadata(path: Path) -> tuple[Mapping[str, Any], Path]:
    directory = path.parent
    candidates = [directory / "configs_used.json", directory / "config.json", directory / "encoder_config.yaml"]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        raise FileNotFoundError(
            "Checkpoint metadata is required but no metadata file was found. "
            f"checkpoint_path={str(path)!r}, expected one of={[str(p) for p in candidates]!r}."
        )
    metadata_path = existing[0]
    if metadata_path.suffix == ".yaml":
        with metadata_path.open() as handle:
            payload = yaml.safe_load(handle)
    else:
        with metadata_path.open() as handle:
            payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Checkpoint metadata at {str(metadata_path)!r} must be a mapping; "
            f"got {type(payload).__name__}."
        )
    return payload, metadata_path


def _resolve_values(payload: Mapping[str, Any], metadata_path: Path) -> tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]:
    artifact = payload.get("artifact_metadata")
    if artifact is not None:
        if not isinstance(artifact, Mapping):
            raise ValueError(f"artifact_metadata in {str(metadata_path)!r} must be a mapping.")
        schema_version = artifact.get("schema_version")
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise ValueError(
                f"artifact_metadata at {str(metadata_path)!r} has malformed schema_version="
                f"{schema_version!r}; expected integer {_ARTIFACT_SCHEMA_VERSION}."
            )
        if schema_version != _ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"artifact_metadata at {str(metadata_path)!r} has unsupported schema_version="
                f"{schema_version!r}; expected {_ARTIFACT_SCHEMA_VERSION}."
            )
        stage = artifact.get("stage")
        if not isinstance(stage, str) or stage not in _ARTIFACT_STAGES:
            raise ValueError(
                f"artifact_metadata at {str(metadata_path)!r} has malformed stage={stage!r}; "
                f"expected one of {sorted(_ARTIFACT_STAGES)!r}."
            )
        resolved = artifact.get("resolved_model")
        if not isinstance(resolved, Mapping):
            raise ValueError(
                f"artifact_metadata at {str(metadata_path)!r} must explicitly provide "
                f"resolved_model as a mapping; got {type(resolved).__name__}."
            )
        head = artifact.get("pretrained_head")
        if head is None:
            head = resolved.get("pretrained_head")
        return stage, resolved, head

    model = payload.get("model_config", payload)
    if not isinstance(model, Mapping):
        raise ValueError(f"model_config in {str(metadata_path)!r} must be a mapping.")
    # Legacy Stage 1 and Stage 3 have distinct field names.  This is only a
    # metadata-shape distinction; tensor shapes are never used for inference.
    if "architecture" in model and "encoder_architecture" in model:
        raise ValueError(
            f"Ambiguous legacy checkpoint stage metadata at {str(metadata_path)!r}: "
            "both architecture and encoder_architecture are present."
        )
    if "architecture" in model:
        stage = "pretrain"
        resolved = {
            "encoder_architecture": model["architecture"],
            "mask_logic": model.get("mask_logic"),
            "use_collision_energy": model.get("use_collision_energy"),
        }
    elif "encoder_architecture" in model:
        stage = "finetune"
        resolved = {
            "encoder_architecture": model["encoder_architecture"],
            "mask_logic": model.get("mask_logic"),
            "use_collision_energy": model.get("use_collision_energy"),
        }
    else:
        raise ValueError(
            f"Cannot identify checkpoint stage from legacy metadata at {str(metadata_path)!r}; "
            "expected model_config.architecture (Stage 1) or model_config.encoder_architecture (Stage 3)."
        )
    training = payload.get("training_config", {})
    if not isinstance(training, Mapping):
        raise ValueError(f"training_config in {str(metadata_path)!r} must be a mapping.")
    head = None
    annotation = training.get("train_annotation")
    multi_target = training.get("multi_target")
    # Stage 1 uses the legacy fingerprint_head/fingerprint_dim names for both
    # molecular fingerprints and single-target molecular embeddings.  Only the
    # explicit, authoritative target allowlist may attest this physical head;
    # target names, tensor shapes, and arbitrary annotations are not evidence.
    is_representation_target = annotation == "fingerprint" or annotation in EMBEDDING_DIMS
    has_target_heads = bool(training.get("target_heads"))
    if (
        stage == "pretrain"
        and is_representation_target
        and not multi_target
        and not has_target_heads
        and "fingerprint_head" in model
    ):
        target_kind = "FINGERPRINT" if annotation == "fingerprint" else "EMBEDDING"
        head = {
            "target_kind": target_kind,
            "single_target": True,
            "head_config": model["fingerprint_head"],
            "output_dim": model.get("fingerprint_dim"),
            "source_stage": stage,
            "source_path": str(metadata_path),
        }
        if target_kind == "EMBEDDING":
            head["target_name"] = annotation
    return stage, resolved, head


def resolve_checkpoint_metadata(
    checkpoint_path: str | Path,
    requested_model_config: Optional[FinetuneModelConfig] = None,
) -> CheckpointMetadata:
    path = _checkpoint_file(checkpoint_path)
    payload, metadata_path = _load_metadata(path)
    stage, resolved, head = _resolve_values(payload, metadata_path)
    required = ("encoder_architecture", "mask_logic", "use_collision_energy")
    missing = [field for field in required if field not in resolved or resolved[field] is None]
    if missing:
        raise ValueError(
            "Checkpoint metadata is incomplete; all encoder-owned fields are required. "
            f"missing={missing!r}, checkpoint_path={str(path)!r}, metadata_path={str(metadata_path)!r}."
        )
    architecture = normalize_architecture(resolved["encoder_architecture"])
    mask_logic = resolved["mask_logic"]
    if mask_logic not in ("formula_dominance", "none"):
        raise ValueError(f"Invalid checkpoint mask_logic={mask_logic!r} at {str(metadata_path)!r}.")
    energy = normalize_use_collision_energy(resolved["use_collision_energy"])

    if requested_model_config is not None:
        mismatches = []
        for field_name, checkpoint_value, requested_value in (
            ("encoder_architecture", architecture, requested_model_config.encoder_architecture),
            ("mask_logic", mask_logic, requested_model_config.mask_logic),
            ("use_collision_energy", energy, requested_model_config.use_collision_energy),
        ):
            if requested_value is None:
                continue
            if field_name == "encoder_architecture":
                requested_value = normalize_architecture(requested_value)
            elif field_name == "use_collision_energy":
                requested_value = normalize_use_collision_energy(requested_value)
            if (asdict(requested_value) if is_dataclass(requested_value) else requested_value) != (asdict(checkpoint_value) if is_dataclass(checkpoint_value) else checkpoint_value):
                mismatches.append(
                    f"{field_name}: config={requested_value!r}, checkpoint={checkpoint_value!r}"
                )
        if mismatches:
            raise ValueError(
                "Legacy finetune encoder-owned fields do not match checkpoint metadata. "
                f"checkpoint_path={str(path)!r}, checkpoint_metadata_path={str(metadata_path)!r}, "
                f"config_path={getattr(requested_model_config, '_source_path', '<in-memory>')!r};\n"
                + "\n".join(f"  - {item}" for item in mismatches)
            )

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint {str(path)!r} must contain state_dict; "
            f"keys={list(checkpoint) if isinstance(checkpoint, Mapping) else type(checkpoint).__name__}."
        )
    state = normalize_state_dict(checkpoint["state_dict"])
    if head is not None:
        if not isinstance(head, Mapping):
            raise ValueError(
                f"Checkpoint head provenance at {str(metadata_path)!r} must be a mapping; "
                f"got {type(head).__name__}."
            )
        required_head = ("target_kind", "single_target", "head_config", "output_dim")
        missing_head = [field for field in required_head if field not in head]
        if missing_head:
            raise ValueError(
                f"Checkpoint head provenance at {str(metadata_path)!r} is incomplete; "
                f"missing={missing_head!r}, value={dict(head)!r}."
            )
        target_kind = head["target_kind"]
        if target_kind not in _REPRESENTATION_TARGET_KINDS or head["single_target"] is not True:
            raise ValueError(
                "Head-derived embeddings require attested single-target fingerprint "
                "or known embedding provenance; got "
                f"target_kind={target_kind!r}, single_target={head['single_target']!r}, "
                f"metadata_path={str(metadata_path)!r}."
            )
        output_dim = head["output_dim"]
        if isinstance(output_dim, bool) or not isinstance(output_dim, int) or output_dim <= 0:
            raise ValueError(
                "Checkpoint representation-head output_dim must be a positive integer; "
                f"got {output_dim!r}, metadata_path={str(metadata_path)!r}."
            )
        head = dict(head)
        if target_kind == "EMBEDDING":
            target_name = head.get("target_name")
            expected_dim = EMBEDDING_DIMS.get(target_name)
            if expected_dim is None:
                raise ValueError(
                    "Embedding representation-head provenance must name a known "
                    f"embedding target; got target_name={target_name!r}, "
                    f"metadata_path={str(metadata_path)!r}."
                )
            if output_dim != expected_dim:
                raise ValueError(
                    "Embedding representation-head output_dim does not match its "
                    f"attested target: target_name={target_name!r}, expected_dim={expected_dim}, "
                    f"got output_dim={output_dim!r}, metadata_path={str(metadata_path)!r}."
                )
        head["head_config"] = asdict(normalize_head_config(head["head_config"]))
    return CheckpointMetadata(
        checkpoint_path=path,
        metadata_path=metadata_path,
        stage=stage,
        architecture=architecture,
        mask_logic=str(mask_logic),
        use_collision_energy=energy,
        state_dict=state,
        head_provenance=head,
    )


def build_effective_finetune_model_config(
    requested: FinetuneModelConfig,
    resolved: CheckpointMetadata,
    *,
    from_scratch: bool = False,
) -> FinetuneModelConfig:
    """Return a copy with checkpoint-owned fields resolved, never mutate input."""
    effective = copy.deepcopy(requested)
    if from_scratch:
        missing = [
            name for name, value in (
                ("encoder_architecture", effective.encoder_architecture),
                ("mask_logic", effective.mask_logic),
                ("use_collision_energy", effective.use_collision_energy),
            ) if value is None
        ]
        if missing:
            raise ValueError(
                "from_scratch requires explicit encoder-owned fields; "
                f"missing={missing!r}."
            )
        return effective
    effective.encoder_architecture = copy.deepcopy(resolved.architecture)
    effective.mask_logic = resolved.mask_logic
    effective.use_collision_energy = resolved.use_collision_energy
    return effective
