"""Read-only resolution of ordinary Stage-3 classifier artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from ..configs import FinetuneDataConfig, FinetuneModelConfig, FinetuneTrainingConfig
from ..configs.definitions import (
    ClassifierConfig,
    EncoderArchitectureConfig,
    MLPHeadConfig,
    _build_fingerprint_params,
)
from ..configs.validation import validate_config_compatibility
from ..data.mol_annotation import FLAT_CLASSES
from ..model.checkpoint_metadata import (
    build_effective_finetune_model_config,
    resolve_checkpoint_source,
    thaw_checkpoint_value,
)
from .main import _filter_kwargs


@dataclass(frozen=True)
class ClassifierArtifact:
    artifact_dir: Path
    data_config: FinetuneDataConfig
    model_config: FinetuneModelConfig
    training_config: FinetuneTrainingConfig
    target_names: tuple[str, ...]
    num_classes: int
    source: object
    payload: dict
    backend: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_classifier_artifact(artifact_dir: Path) -> ClassifierArtifact:
    """Load a non-MLP artifact's saved configs and verify its upstream source."""
    artifact_dir = Path(artifact_dir).expanduser().resolve()
    config_path = artifact_dir / "configs_used.json"
    with config_path.open() as stream:
        document = json.load(stream)
    metadata = document["artifact_metadata"]
    if metadata["stage"] != "finetune":
        raise ValueError(
            f"Classifier artifact must be finetune stage: artifact={artifact_dir}, "
            f"observed_stage={metadata['stage']!r}."
        )
    recorded = metadata["checkpoint"]
    source = resolve_checkpoint_source(Path(recorded["path"]).expanduser())
    for key, path in (("checkpoint_sha256", source.checkpoint_path), ("metadata_sha256", source.metadata_path)):
        expected = recorded[key]
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"Artifact upstream provenance mismatch: artifact={artifact_dir}, path={path}, "
                f"field={key}, expected={expected!r}, observed={actual!r}."
            )
    payload = thaw_checkpoint_value(document)
    data_kwargs = payload["data_config"]
    if isinstance(data_kwargs.get("fingerprint_params"), dict):
        data_kwargs["fingerprint_params"] = _build_fingerprint_params(data_kwargs["fingerprint_params"])
    data_cfg = FinetuneDataConfig(**_filter_kwargs(FinetuneDataConfig, data_kwargs))
    model_kwargs = payload["model_config"]
    if model_kwargs.get("encoder_architecture") is None:
        model_kwargs.pop("encoder_architecture", None)
    if "num_classes" in model_kwargs:
        model_kwargs.pop("num_classes")
    for key in ("encoder_architecture",):
        value = model_kwargs.get(key)
        if isinstance(value, dict):
            model_kwargs[key] = EncoderArchitectureConfig(**_filter_kwargs(EncoderArchitectureConfig, value))
    for key in ("head", "embedding_head"):
        value = model_kwargs.get(key)
        if isinstance(value, dict):
            model_kwargs[key] = MLPHeadConfig(**_filter_kwargs(MLPHeadConfig, value))
    classifier = model_kwargs.get("classifier")
    if isinstance(classifier, dict):
        if isinstance(classifier.get("mlp_head"), dict):
            classifier["mlp_head"] = MLPHeadConfig(**_filter_kwargs(MLPHeadConfig, classifier["mlp_head"]))
        model_kwargs["classifier"] = ClassifierConfig(**_filter_kwargs(ClassifierConfig, classifier))
    model_cfg = FinetuneModelConfig(**_filter_kwargs(FinetuneModelConfig, model_kwargs))
    model_cfg = build_effective_finetune_model_config(model_cfg, source)
    resolved_snapshot = metadata["resolved_model"]
    expected_architecture = asdict(model_cfg.encoder_architecture) if model_cfg.encoder_architecture is not None else None
    if resolved_snapshot["encoder_architecture"] != expected_architecture or resolved_snapshot["mask_logic"] != model_cfg.mask_logic or resolved_snapshot["use_collision_energy"] != model_cfg.use_collision_energy:
        raise ValueError(
            f"Artifact resolved-model snapshot does not match its attested source: artifact={artifact_dir}, "
            f"snapshot={resolved_snapshot!r}, resolved={{'encoder_architecture': {expected_architecture!r}, 'mask_logic': {model_cfg.mask_logic!r}, 'use_collision_energy': {model_cfg.use_collision_energy!r}}}."
        )
    validate_config_compatibility(data_cfg, model_cfg)
    training_cfg = FinetuneTrainingConfig(**_filter_kwargs(FinetuneTrainingConfig, payload["training_config"]))
    if training_cfg.target_classes is not None:
        targets = list(training_cfg.target_classes)
    elif "all_classes" in data_cfg.annotations_to_generate:
        targets = list(FLAT_CLASSES)
    else:
        raise ValueError(f"Artifact has no persisted target classes: artifact={artifact_dir}.")
    if not targets or len(targets) != len(set(targets)):
        raise ValueError(f"Artifact target names must be unique and nonempty: artifact={artifact_dir}, targets={targets!r}.")
    if model_cfg.encoder_architecture is None:
        raise ValueError(f"Artifact has no resolved encoder architecture: artifact={artifact_dir}.")
    if model_cfg.encoder_architecture.formula_length != data_cfg.formula_length:
        raise ValueError(f"Artifact formula width mismatch: artifact={artifact_dir}, model={model_cfg.encoder_architecture.formula_length}, data={data_cfg.formula_length}.")
    return ClassifierArtifact(artifact_dir, data_cfg, model_cfg, training_cfg, tuple(targets), len(targets), source, payload, model_cfg.classifier.classifier_type)
