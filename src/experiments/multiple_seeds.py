"""Strict, sequential, resumable multi-seed experiment orchestration.

The runner deliberately keeps scheduling and artifact publication boring: the
manifest is the source of truth, every phase attempt has an immutable digest,
and downstream phases receive an exact checkpoint binding from their parent.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from src.utils.managed_subprocess import ProcessGroupCleanupError, run_managed
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

_ALLOWED_ROOT = {"schema_version", "output_root", "seeds", "split", "phases", "normalization", "metadata"}
_ALLOWED_PHASE = {"name", "stage", "data_config", "model_config", "training_config", "reverse_config", "dependencies", "overrides", "artifact_profile", "command"}
_ALLOWED_SPLIT = {"method"}
_ALLOWED_SPLIT_METHODS = {"bitbirch_stratified", "list_exclude_cv", "list_exclusion"}
_ALLOWED_NORMALIZATION = {"threshold", "threshold_scope", "molecule_pooling", "threshold_strategy", "fbeta_beta"}
# Profiles whose prediction schemas are normalized by the independent
# analysis pipeline. ``default`` is retained as the generic canonical schema
# profile for custom predictive phases.
_SUPPORTED_PREDICTIVE_PROFILES = {"default", "mlp", "tabpfn", "xgboost", "reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}
_CONFIG_NAMES = ("data_config", "model_config", "training_config", "reverse_config")
# Fields added after the historical multi-seed artifacts were written.  Their
# dataclass defaults are explicit and therefore safe to reconstruct only when
# the immutable generated snapshot also omits them.
_LEGACY_OMITTED_DEFAULTS = {
    "muon_nesterov": True,
    "muon_ns_steps": 5,
    "muon_adamw_betas": [0.9, 0.999],
    "muon_adamw_eps": 1.0e-8,
}


def _fail(path: str, value: Any, expected: str) -> None:
    raise ValueError(f"Invalid experiment config at {path}: received {value!r}; expected {expected}.")


def _keys(mapping: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        _fail(f"{path}.{unknown[0]}", mapping[unknown[0]], f"a known key; allowed={sorted(allowed)!r}")


def _nonbool_int(value: Any, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(path, value, f"a non-boolean integer >= {minimum}")
    return value


def _nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(path, value, "a non-empty string")
    return value


def _canonical(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical(asdict(value))
    if hasattr(value, "__dict__"):
        return {str(k): _canonical(v) for k, v in sorted(vars(value).items()) if not str(k).startswith("_")}
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(_canonical(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


from src.experiments.execution_state import sha256 as _state_sha256


def sha256(path: Path) -> str:
    # Compatibility alias retained for existing multi-seed manifests.
    return _state_sha256(path)


@dataclass(frozen=True)
class MultipleSeedAttemptFailure:
    """An attempt-local failure retained for aggregate experiment reporting."""

    seed: int
    phase: str
    exception: Exception


class MultipleSeedExperimentError(RuntimeError):
    """Raised after all schedulable attempts finish when one or more failed."""

    def __init__(self, manifest_path: Path, failures: Iterable[MultipleSeedAttemptFailure]):
        self.manifest_path = Path(manifest_path)
        self.failures = tuple(failures)
        if not self.failures:
            raise ValueError("MultipleSeedExperimentError requires at least one attempt failure.")
        details = "; ".join(
            f"{failure.seed}:{failure.phase}: {failure.exception!r}"
            for failure in self.failures
        )
        super().__init__(
            f"Multiple-seed experiment completed scheduling with {len(self.failures)} failed attempt(s): "
            f"{details}. Manifest: {self.manifest_path}"
        )


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    stage: str
    data_config: str
    model_config: str
    training_config: str
    dependencies: tuple[str, ...] = ()
    overrides: Mapping[str, Any] = field(default_factory=dict)
    artifact_profile: str = "default"
    command: tuple[str, ...] = ()
    reverse_config: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], index: int) -> "PhaseSpec":
        path = f"phases[{index}]"
        _keys(value, _ALLOWED_PHASE, path)
        stage = _nonempty_str(value.get("stage"), f"{path}.stage")
        if stage == "reverse_ablation":
            if "reverse_config" not in value:
                _fail(f"{path}.reverse_config", None, "required for reverse_ablation phases")
            conflicting = [key for key in ("data_config", "model_config", "training_config") if key in value]
            if conflicting:
                _fail(f"{path}.{conflicting[0]}", value[conflicting[0]], "omitted; reverse_ablation phases use reverse_config only")
            required_keys = ("name", "stage", "reverse_config")
        else:
            if "reverse_config" in value:
                _fail(f"{path}.reverse_config", value["reverse_config"], "omitted except for reverse_ablation phases")
            required_keys = ("name", "stage", "data_config", "model_config", "training_config")
        for key in required_keys:
            if key not in value:
                _fail(f"{path}.{key}", None, "required")
        name = _nonempty_str(value["name"], f"{path}.name")
        deps = value.get("dependencies", [])
        if not isinstance(deps, list) or any(not isinstance(x, str) for x in deps):
            _fail(f"{path}.dependencies", deps, "a list of phase-name strings")
        overrides = value.get("overrides", {})
        if not isinstance(overrides, Mapping):
            _fail(f"{path}.overrides", overrides, "a mapping keyed by data_config/model_config/training_config")
        unknown_override_configs = sorted(set(overrides) - set(_CONFIG_NAMES))
        if unknown_override_configs:
            name = unknown_override_configs[0]
            _fail(f"{path}.overrides.{name}", overrides[name], f"one of {_CONFIG_NAMES!r}")
        for config_name, config_overrides in overrides.items():
            if not isinstance(config_overrides, Mapping):
                _fail(f"{path}.overrides.{config_name}", config_overrides, "a recursively nested mapping of existing YAML paths")
        command = value.get("command", [])
        if not isinstance(command, list) or any(not isinstance(x, str) for x in command):
            _fail(f"{path}.command", command, "a list of strings")
        if stage == "reverse_ablation" and deps:
            _fail(f"{path}.dependencies", deps, "empty; reverse_ablation phases are dependency-free")
        if stage == "reverse_ablation" and value.get("overrides", {}):
            _fail(f"{path}.overrides", value["overrides"], "omitted; reverse configs are strict and seed-managed")
        data_config = _nonempty_str(value["data_config"], f"{path}.data_config") if "data_config" in value else ""
        model_config = _nonempty_str(value["model_config"], f"{path}.model_config") if "model_config" in value else ""
        training_config = _nonempty_str(value["training_config"], f"{path}.training_config") if "training_config" in value else ""
        reverse_config = _nonempty_str(value["reverse_config"], f"{path}.reverse_config") if "reverse_config" in value else None
        artifact_profile = _nonempty_str(value.get("artifact_profile", "default"), f"{path}.artifact_profile")
        if stage == "reverse_ablation" and artifact_profile not in {"reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}:
            _fail(f"{path}.artifact_profile", artifact_profile, "one of ['reverse_mlp', 'reverse_tabpfn', 'reverse_xgboost'] for reverse_ablation")
        return cls(name, stage, data_config, model_config, training_config,
                   tuple(deps), dict(overrides), artifact_profile, tuple(command), reverse_config)




def _effective_model_payload(phase: Any) -> Mapping[str, Any]:
    source = Path(phase.model_config)
    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"Fidelity phase {phase.name!r} model config must be a mapping: path={source}, value={raw!r}.")
    wrapper = "model_config" if "model_config" in raw else None
    payload = copy.deepcopy(dict(raw[wrapper] if wrapper else raw))
    overrides = phase.overrides.get("model_config", {})
    if not isinstance(overrides, Mapping):
        raise ValueError(f"Fidelity phase {phase.name!r} model_config overrides must be a mapping: overrides={overrides!r}.")

    def assign(mapping: dict[str, Any], values: Mapping[str, Any], path: str) -> None:
        for key, value in values.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Fidelity phase {phase.name!r} has invalid model override key={key!r} at {path}.")
            segments = key.split(".")
            current = mapping
            for segment in segments[:-1]:
                if segment not in current or not isinstance(current[segment], Mapping):
                    raise ValueError(f"Fidelity phase {phase.name!r} model override path={path}.{key!r} does not exist in config payload={payload!r}.")
                current = current[segment]
            leaf = segments[-1]
            if leaf not in current:
                raise ValueError(f"Fidelity phase {phase.name!r} model override path={path}.{key!r} does not exist in config payload={payload!r}.")
            if isinstance(value, Mapping):
                if not isinstance(current[leaf], Mapping):
                    raise ValueError(f"Fidelity phase {phase.name!r} model override path={path}.{key!r} requires a mapping, observed={current[leaf]!r}.")
                nested = copy.deepcopy(dict(current[leaf]))
                assign(nested, value, f"{path}.{key}")
                current[leaf] = nested
            else:
                current[leaf] = copy.deepcopy(value)

    assign(payload, overrides, f"phase {phase.name}.overrides.model_config")
    return payload


@dataclass(frozen=True)
class ExperimentSpec:
    schema_version: int
    output_root: Path
    seeds: tuple[int, ...]
    split: Mapping[str, Any]
    phases: tuple[PhaseSpec, ...]
    normalization: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], source: Path | None = None) -> "ExperimentSpec":
        _keys(raw, _ALLOWED_ROOT, "root")
        for key in ("schema_version", "output_root", "seeds", "split", "phases"):
            if key not in raw:
                _fail(key, None, "required")
        version = _nonbool_int(raw["schema_version"], "schema_version", 1)
        seeds = raw["seeds"]
        if not isinstance(seeds, list) or not seeds:
            _fail("seeds", seeds, "a non-empty list of unique non-negative integers")
        seed_tuple = tuple(_nonbool_int(x, f"seeds[{i}]") for i, x in enumerate(seeds))
        if len(set(seed_tuple)) != len(seed_tuple):
            _fail("seeds", seeds, "unique values")
        split = raw["split"]
        if not isinstance(split, Mapping): _fail("split", split, "a mapping")
        # The experiment seed is the split seed.  Reject the old
        # ``split.seed`` setting rather than silently accepting a second seed
        # that could make runs with the same requested seed use different
        # partitions.
        if "seed" in split:
            _fail("split.seed", split["seed"], "omitted; use each requested experiment seed as splitting_seed")
        _keys(split, _ALLOWED_SPLIT, "split")
        if split.get("method") not in _ALLOWED_SPLIT_METHODS:
            _fail("split.method", split.get("method"), ", ".join(sorted(_ALLOWED_SPLIT_METHODS)))
        phases_raw = raw["phases"]
        if not isinstance(phases_raw, list) or not phases_raw:
            _fail("phases", phases_raw, "a non-empty list")
        phases = tuple(PhaseSpec.from_mapping(x, i) for i, x in enumerate(phases_raw))
        names = [p.name for p in phases]
        if len(set(names)) != len(names): _fail("phases", names, "unique phase names")
        known = set(names)
        for p in phases:
            phase_path = f"phases[{names.index(p.name)}].dependencies"
            unknown = sorted(set(p.dependencies) - known)
            if unknown: _fail(phase_path, unknown, "known phase names")
            if len(p.dependencies) > 1:
                _fail(phase_path, list(p.dependencies), "at most one pretraining dependency; multi-parent graphs are unsupported")
            if p.dependencies:
                if p.stage != "finetune":
                    _fail(phase_path, list(p.dependencies), "dependencies only on finetune phases; pretraining must be a graph root")
                parent = phases[names.index(p.dependencies[0])]
                if parent.dependencies:
                    _fail(phase_path, list(p.dependencies), "a direct dependency on a dependency-free pretraining phase; multi-level graphs are unsupported")
                if parent.stage != "pretrain":
                    _fail(phase_path, list(p.dependencies), "a pretrain phase; dependencies must be single-level encoder pretraining")
        _assert_acyclic(phases)
        normalization = raw.get("normalization", {})
        if not isinstance(normalization, Mapping): _fail("normalization", normalization, "a mapping when present")
        _keys(normalization, _ALLOWED_NORMALIZATION, "normalization")
        # Normalization is optional in historical manifests.  A present
        # explicit policy is still enforced, while the active generated
        # training config remains the source of truth for new runs.
        if normalization:
            if normalization.get("threshold", 0.5) != 0.5: _fail("normalization.threshold", normalization.get("threshold"), "0.5; retained only as a legacy schema marker")
            if normalization.get("molecule_pooling", "mean") != "mean": _fail("normalization.molecule_pooling", normalization.get("molecule_pooling"), "'mean'")
            threshold_scope = normalization.get("threshold_scope", "global")
            if threshold_scope not in {"global", "per_class"}:
                _fail("normalization.threshold_scope", threshold_scope, "'global' or 'per_class'")
            strategy = normalization.get("threshold_strategy", "validation_fbeta")
            if strategy != "validation_fbeta": _fail("normalization.threshold_strategy", strategy, "'validation_fbeta'")
            if "fbeta_beta" in normalization:
                beta = normalization["fbeta_beta"]
                if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(float(beta)) or float(beta) != 1.0:
                    _fail("normalization.fbeta_beta", beta, "exactly 1.0 (validation_macro_f1_v1)")
        # Relative roots follow the process working directory, matching the
        # existing training CLI contract.
        output = Path(str(raw["output_root"]))
        metadata = dict(raw.get("metadata", {}))
        metadata.pop("embedding_fidelity", None)
        return cls(version, output, seed_tuple, dict(split), phases, dict(normalization), metadata)


def _assert_acyclic(phases: Iterable[PhaseSpec]) -> None:
    graph = {p.name: set(p.dependencies) for p in phases}
    visited: set[str] = set(); active: set[str] = set()
    def visit(node: str) -> None:
        if node in active: _fail("phases.dependencies", node, "an acyclic dependency graph")
        if node in visited: return
        active.add(node)
        for parent in graph[node]: visit(parent)
        active.remove(node); visited.add(node)
    for node in graph: visit(node)


def load_experiment(path: str | Path) -> ExperimentSpec:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping): _fail("root", raw, "a mapping")
    return ExperimentSpec.from_mapping(raw, path)


from src.experiments.execution_state import atomic_json as _state_atomic_json


def _atomic_json(path: Path, value: Any) -> None:
    # Compatibility alias retained for existing multi-seed manifests.
    _state_atomic_json(path, value)


class _Journal:
    def __init__(self, root: Path, *, persist: bool = True):
        self.root = root; self.path = root / "journal.jsonl"; self.persist = persist
        if persist:
            root.mkdir(parents=True, exist_ok=True)
    def event(self, **event: Any) -> None:
        event = {"timestamp": time.time(), **event}
        line = json.dumps(event, sort_keys=True)
        print(line, flush=True)
        if self.persist:
            with self.path.open("a") as fh:
                fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())


def _phase_digest(spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None) -> str:
    """Legacy/raw identity retained for marker and snapshot compatibility."""
    files = {}
    config_keys = ("reverse_config",) if phase.stage == "reverse_ablation" else ("data_config", "model_config", "training_config")
    for key in config_keys:
        path = Path(getattr(phase, key))
        files[key] = {"path": str(path), "sha256": sha256(path) if path.is_file() else None}
    return digest({"phase": phase.name, "stage": phase.stage, "seed": seed, "split": spec.split, "files": files, "overrides": phase.overrides, "command": phase.command, "artifact_profile": phase.artifact_profile, "binding": binding})


def _runtime_dataclass_identity(document: Mapping[str, Any], key: str, phase: PhaseSpec) -> Any:
    """Return the same semantic values the training CLI materializes at runtime.

    ``load_yaml_to_dataclass`` is deliberately used here rather than a second
    permissive YAML normalizer.  This keeps defaults, nested coercion, and
    unknown-key behavior aligned with ``src.training.main``.
    """
    from src.configs.definitions import (
        EncoderPretrainDataConfig, FinetuneDataConfig, FinetuneModelConfig,
        FinetuneTrainingConfig, HeadPretrainDataConfig, PretrainHeadConfig,
        PretrainHeadTrainingConfig, PretrainEncoderConfig,
        PretrainEncoderTrainingConfig, ReverseAblationConfig,
        load_yaml_to_dataclass,
    )
    classes = {
        "pretrain": {
            "data_config": EncoderPretrainDataConfig,
            "model_config": PretrainEncoderConfig,
            "training_config": PretrainEncoderTrainingConfig,
        },
        "finetune": {
            "data_config": FinetuneDataConfig,
            "model_config": FinetuneModelConfig,
            "training_config": FinetuneTrainingConfig,
        },
        "head_pretrain": {
            "data_config": HeadPretrainDataConfig,
            "model_config": PretrainHeadConfig,
            "training_config": PretrainHeadTrainingConfig,
        },
    }
    if phase.stage == "reverse_ablation":
        cls = ReverseAblationConfig
    else:
        try:
            cls = classes[phase.stage][key]
        except KeyError as exc:
            raise ValueError(f"Cannot materialize semantic identity for phase={phase.name!r}, stage={phase.stage!r}, config={key!r}.") from exc
    with tempfile.TemporaryDirectory(prefix="semantic-config-") as directory:
        path = Path(directory) / f"{key}.yaml"
        if phase.stage == "reverse_ablation":
            path.write_text(yaml.safe_dump(document, sort_keys=False))
        else:
            path.write_text(yaml.safe_dump(document, sort_keys=False))
        # Reverse-ablation execution uses the same strict loader as
        # ``src.training.main``.  In particular, an unknown field must fail
        # before a completed attempt can be considered for reuse.
        if phase.stage == "reverse_ablation":
            config = load_yaml_to_dataclass(path, cls, strict=True)
        else:
            try:
                config = load_yaml_to_dataclass(path, cls)
            except ValueError:
                # Dry-run fixtures may intentionally omit fields that the
                # training CLI validates later. Preserve their effective
                # materialized mapping for planning, while valid execution
                # configs always use the runtime dataclass/default semantics.
                return _canonical(document)
    if not is_dataclass(config):
        raise TypeError(f"Runtime config loader returned non-dataclass for phase={phase.name!r}, config={key!r}: {type(config)!r}.")
    return _canonical(asdict(config))


def _materialize_configs(spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Build the exact documents used for both snapshots and semantic identity."""
    if phase.stage == "reverse_ablation":
        if binding is not None:
            raise ValueError(f"Reverse-ablation phase {phase.name!r} cannot receive dependency binding {binding!r}.")
        if phase.reverse_config is None:
            raise ValueError(f"Reverse-ablation phase {phase.name!r} is missing reverse_config after schema validation.")
        source = Path(phase.reverse_config)
        raw = yaml.safe_load(source.read_text())
        if not isinstance(raw, Mapping) or not isinstance(raw.get("reverse_ablation_config"), Mapping):
            raise ValueError(f"Reverse config source {source} must contain a reverse_ablation_config mapping, got {raw!r}.")
        payload = copy.deepcopy(dict(raw["reverse_ablation_config"]))
        data_payload = payload.get("data_config"); training_payload = payload.get("training_config"); classifier_payload = payload.get("classifier")
        if not isinstance(data_payload, Mapping) or not isinstance(training_payload, Mapping) or not isinstance(classifier_payload, Mapping):
            raise ValueError(f"Reverse config source {source} must contain data_config, classifier, and training_config mappings; got keys={sorted(payload)!r}.")
        payload["data_config"] = dict(data_payload); payload["data_config"]["splitting_method"] = spec.split["method"]; payload["data_config"]["splitting_seed"] = seed
        payload["training_config"] = dict(training_payload); payload["training_config"]["random_seed"] = seed
        classifier = dict(classifier_payload); classifier_type = classifier.get("classifier_type")
        if classifier_type == "xgboost":
            params = dict(classifier.get("xgboost_params", {})); params["random_state"] = seed; classifier["xgboost_params"] = params
        elif classifier_type == "tabpfn": classifier["ensemble_seed"] = seed
        payload["classifier"] = classifier; payload["output_dir"] = str(spec.output_root)
        generated = {"reverse_config": {"reverse_ablation_config": payload}}
    else:
        generated = {}
        for key, filename in (("data_config", "data.yaml"), ("model_config", "model.yaml"), ("training_config", "training.yaml")):
            source = Path(getattr(phase, key)); raw = yaml.safe_load(source.read_text())
            if not isinstance(raw, Mapping): raise ValueError(f"Generated config source {source} must contain a mapping, got {raw!r}.")
            wrapper = key if key in raw else None; payload = copy.deepcopy(dict(raw[wrapper] if wrapper else raw))
            if key == "data_config":
                payload["splitting_method"] = spec.split["method"]; payload["splitting_seed"] = seed
            if key == "model_config":
                classifier = payload.get("classifier")
                if isinstance(classifier, Mapping):
                    classifier = dict(classifier); classifier_type = classifier.get("classifier_type")
                    if classifier_type == "xgboost":
                        params = dict(classifier.get("xgboost_params", {})); params["random_state"] = seed; classifier["xgboost_params"] = params
                    elif classifier_type == "tabpfn": classifier["ensemble_seed"] = seed
                    payload["classifier"] = classifier
            if key == "model_config" and phase.dependencies:
                parent = next(candidate for candidate in spec.phases if candidate.name == phase.dependencies[0])
                parent_raw = yaml.safe_load(Path(parent.model_config).read_text()); parent_payload = parent_raw["model_config"] if isinstance(parent_raw, Mapping) and "model_config" in parent_raw else parent_raw
                parent_arch = parent_payload.get("architecture") if isinstance(parent_payload, Mapping) else None
                if isinstance(parent_arch, Mapping) and "encoder_architecture" in payload: payload["encoder_architecture"] = dict(parent_arch)
            if key == "training_config":
                payload["random_seed"] = seed
                if binding:
                    if "checkpoint_manifest" in binding:
                        payload["cv_checkpoint_manifest"] = binding["checkpoint_manifest"]
                        payload["cv_checkpoint_manifest_sha256"] = binding["checkpoint_manifest_sha256"]
                        payload.pop("checkpoint_path", None)
                        payload.pop("checkpoint_sha256", None)
                    else:
                        payload["checkpoint_path"] = binding["checkpoint_path"]; payload["checkpoint_sha256"] = binding["checkpoint_sha256"]
                classifier_payload = None; model_document = yaml.safe_load(Path(phase.model_config).read_text()); model_payload = model_document.get("model_config", model_document) if isinstance(model_document, Mapping) else None
                if isinstance(model_payload, Mapping) and isinstance(model_payload.get("classifier"), Mapping): classifier_payload = model_payload["classifier"]
                embedding_source = classifier_payload.get("embedding_source", "encoder") if classifier_payload else "encoder"
                if embedding_source in ("head", "last_hidden_layer"): payload["load_mode"] = "encoder_and_representation_head"
                elif binding or phase.dependencies: payload["load_mode"] = "encoder_only"
            document = {wrapper: payload} if wrapper else payload
            generated[key] = _apply_overrides(document, phase.overrides, config_name=key, phase_name=phase.name, expected_seed=seed) if phase.overrides else document
    for key, document in generated.items():
        _validate_generated_invariants(document, key, spec, phase, seed, binding)
    model_document = generated.get("model_config", {})
    model_payload = model_document.get("model_config", model_document) if isinstance(model_document, Mapping) else {}
    classifier = model_payload.get("classifier", {}) if isinstance(model_payload, Mapping) else {}
    fraction = classifier.get("ablation_ground_truth_embedding_fraction") if isinstance(classifier, Mapping) else None
    if fraction is not None:
        classifier_type = classifier.get("classifier_type")
        data_document = generated.get("data_config", {})
        data_payload = data_document.get("data_config", data_document) if isinstance(data_document, Mapping) else {}
        training_document = generated.get("training_config", {})
        training_payload = training_document.get("training_config", training_document) if isinstance(training_document, Mapping) else {}
        configured_cv_manifest = training_payload.get("cv_checkpoint_manifest")
        is_cv = bool(
            (isinstance(binding, Mapping) and binding.get("checkpoint_manifest"))
            or configured_cv_manifest
            or phase.artifact_profile == "tabpfn_cv"
            or any(
                candidate.name in phase.dependencies and candidate.artifact_profile == "pretraining_cv"
                for candidate in spec.phases
            )
        )
        expected_profile = (
            "tabpfn_cv" if is_cv and classifier_type == "tabpfn"
            else {"mlp": "mlp", "tabpfn": "tabpfn", "xgboost": "xgboost"}.get(classifier_type)
            if isinstance(classifier_type, str) else None
        )
        if expected_profile is None or phase.artifact_profile != expected_profile:
            raise ValueError(
                f"Active fidelity classifier disagrees with effective artifact profile: phase={phase.name!r}, "
                f"classifier_type={classifier_type!r}, is_cv={is_cv}, artifact_profile={phase.artifact_profile!r}."
            )
        if classifier.get("classifier_type") == "mlp":
            if training_payload.get("load_mode") != "encoder_and_representation_head" or training_payload.get("freeze_encoder") is not True:
                raise ValueError(
                    f"Fidelity MLP phase {phase.name!r} requires effective load_mode='encoder_and_representation_head' "
                    f"and freeze_encoder=true; training_config={training_payload!r}."
                )
            if training_payload.get("embedding_loss_fraction", 0.0) != 0.0 or training_payload.get("embedding_loss", "none") != "none":
                raise ValueError(f"Fidelity MLP phase {phase.name!r} cannot enable joint embedding loss; training_config={training_payload!r}.")
        cv_manifest = binding.get("checkpoint_manifest") if isinstance(binding, Mapping) and binding.get("checkpoint_manifest") else configured_cv_manifest
        cv_manifest_sha = binding.get("checkpoint_manifest_sha256") if isinstance(binding, Mapping) and binding.get("checkpoint_manifest") else training_payload.get("cv_checkpoint_manifest_sha256")
        if cv_manifest:
            from ..training.cv_artifacts import validate_cv_checkpoint_set
            from ..training.cv_embedding_cache import validate_cv_embedding_cache
            from ..training.stage1_export import resolve_cv_feature_selection
            checkpoint_set = validate_cv_checkpoint_set(cv_manifest, expected_manifest_sha256=cv_manifest_sha)
            profiles = [validate_cv_embedding_cache(member.cache_manifest_path, expected_checkpoint_sha256=member.checkpoint_sha256, expected_metadata_sha256=member.metadata_sha256)["profile"] for member in checkpoint_set.members if member.cache_manifest_path is not None]
            selection = resolve_cv_feature_selection(profiles, classifier["embedding_source"], classifier.get("cv_embedding_target"))
            from ..training.embedding_ablation import resolve_fidelity_target
            fidelity_target = resolve_fidelity_target(selection["effective_target"], selection["dimension"])
        else:
            checkpoint_path = binding.get("checkpoint_path") if isinstance(binding, Mapping) else training_payload.get("checkpoint_path")
            if checkpoint_path:
                from ..model.checkpoint_metadata import resolve_checkpoint_source
                source = resolve_checkpoint_source(checkpoint_path, expected_checkpoint_sha256=(binding.get("checkpoint_sha256") if isinstance(binding, Mapping) else training_payload.get("checkpoint_sha256")))
                from ..training.embedding_ablation import validate_fidelity_head_provenance
                fidelity_target = validate_fidelity_head_provenance(source.head_provenance)
            elif phase.dependencies:
                parent_phase = next(candidate for candidate in spec.phases if candidate.name == phase.dependencies[0])
                parent_documents = _materialize_configs(spec, parent_phase, seed, None)
                parent_model_document = parent_documents.get("model_config", {})
                parent_model = parent_model_document.get("model_config", parent_model_document) if isinstance(parent_model_document, Mapping) else {}
                parent_training_document = parent_documents.get("training_config", {})
                parent_training = parent_training_document.get("training_config", parent_training_document) if isinstance(parent_training_document, Mapping) else {}
                if not isinstance(parent_training, Mapping):
                    raise ValueError(f"Pending fidelity phase {phase.name!r} cannot resolve parent training config: {parent_training!r}.")
                requested_target = classifier.get("cv_embedding_target")
                from ..training.embedding_ablation import resolve_fidelity_target
                from ..training.stage1_export import resolve_stage1_embedding_target
                selection = resolve_stage1_embedding_target(parent_training, requested_target)
                fidelity_target = resolve_fidelity_target(selection["target_name"], selection["output_dim"])
            else:
                raise ValueError(f"Active fidelity phase {phase.name!r} has no resolvable checkpoint source; binding={binding!r}.")
        if phase.dependencies:
            parent_phase = next(candidate for candidate in spec.phases if candidate.name == phase.dependencies[0])
            parent_documents = _materialize_configs(spec, parent_phase, seed, None)
            parent_model_document = parent_documents.get("model_config", {})
            parent_model = parent_model_document.get("model_config", parent_model_document) if isinstance(parent_model_document, Mapping) else {}
            parent_training_document = parent_documents.get("training_config", {})
            parent_training = parent_training_document.get("training_config", parent_training_document) if isinstance(parent_training_document, Mapping) else {}
            if not isinstance(parent_training, Mapping):
                raise ValueError(f"Fidelity phase {phase.name!r} cannot resolve parent training config: {parent_training!r}.")
            requested_target = classifier.get("cv_embedding_target")
            from ..training.embedding_ablation import resolve_fidelity_target
            from ..training.stage1_export import resolve_stage1_embedding_target
            parent_selection = resolve_stage1_embedding_target(parent_training, requested_target)
            parent_target_contract = resolve_fidelity_target(parent_selection["target_name"], parent_selection["output_dim"])
            if fidelity_target != parent_target_contract:
                raise ValueError(
                    f"Fidelity phase {phase.name!r} bound checkpoint head disagrees with its parent's effective model/training config: "
                    f"bound={fidelity_target!r}, parent={parent_target_contract!r}."
                )
        required_annotations = {training_payload["train_annotation"], fidelity_target.target_name}
        annotations = data_payload.get("annotations_to_generate")
        missing_annotations = required_annotations.difference(annotations if isinstance(annotations, list) else [])
        if missing_annotations:
            raise ValueError(f"Active fidelity phase {phase.name!r} is missing selected annotations: required={sorted(required_annotations)!r}, missing={sorted(missing_annotations)!r}, annotations_to_generate={annotations!r}.")
    return generated


def _dry_run_config_paths(output_root: Path, phase: PhaseSpec, seed: int, phase_digest: str) -> dict[str, Path]:
    """Return stable intended generated-config paths without materializing files.

    Dry-run output must describe where a real run would publish configs, but
    must not expose temporary files that disappear when planning exits.
    """
    target = output_root / "generated_configs" / f"seed_{seed}" / phase.name / phase_digest
    filenames = {
        "data_config": "data.yaml",
        "model_config": "model.yaml",
        "training_config": "training.yaml",
        "reverse_config": "config.yaml",
    }
    return {key: target / filenames[key] for key in phase_config_keys(phase)}


def phase_config_keys(phase: PhaseSpec) -> tuple[str, ...]:
    return ("reverse_config",) if phase.stage == "reverse_ablation" else ("data_config", "model_config", "training_config")


def _without_annotation_generation_identity(value: Any, *, section: str | None = None) -> Any:
    """Remove only explicitly non-identity fields from config sections.

    Annotation generation is a data-preparation request, while the training
    checkpoint digest is duplicated by the dependency binding.  The latter is
    excluded only inside ``training_config``; binding checkpoint identity is
    never normalized away.
    """
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if section == "data_config" and key == "annotations_to_generate":
                continue
            if section == "training_config" and key == "checkpoint_sha256":
                continue
            child_section = key if key in {"data_config", "training_config"} else section
            result[key] = _without_annotation_generation_identity(item, section=child_section)
        return result
    if isinstance(value, (list, tuple)):
        return [_without_annotation_generation_identity(item, section=section) for item in value]
    return value


_IDENTITY_VERSION = 2


def _reuse_identity(identity: Any) -> Any:
    """Normalize current and legacy semantic identities for reuse comparison.

    The wrapper version identifies the semantic-identity schema, rather than
    the artifact's historical producer.  Legacy records can therefore be
    compared after canonicalization without weakening the body digest check.
    """
    if not isinstance(identity, Mapping) or not isinstance(identity.get("body"), Mapping):
        return identity
    body = _without_annotation_generation_identity(identity["body"])
    normalized = dict(identity)
    normalized["version"] = _IDENTITY_VERSION
    normalized["body"] = body
    normalized["sha256"] = digest(body)
    return normalized


def _checked_identity(identity: Any, *, source: str) -> dict[str, Any]:
    """Validate an identity's digest before using its body as reuse evidence."""
    if not isinstance(identity, Mapping) or not isinstance(identity.get("body"), Mapping):
        raise _legacy_evidence_error(
            "identity_integrity_mismatch", source=source, observed=identity,
            expected="mapping with body and sha256",
        )
    normalized = _reuse_identity(identity)
    observed = identity.get("sha256")
    expected = normalized["sha256"]
    if observed != expected:
        raise _legacy_evidence_error(
            "identity_integrity_mismatch", source=source,
            stored_sha256=observed, recomputed_sha256=expected,
        )
    return normalized


def _identity_for_reuse_comparison(identity: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Apply only the model-kind compatibility migration to a checked identity.

    Before ``model_kind`` was added, spectral-token phases omitted the field
    from their stored model config. This migration is deliberately applied
    after ``_checked_identity``: it changes comparison semantics without
    weakening the historical identity digest check. Explicit model kinds,
    including ``formula_cls_mlp``, are never rewritten.
    """
    body = identity["body"]
    configs = body.get("configs")
    model_config = configs.get("model_config") if isinstance(configs, Mapping) else None
    if not isinstance(model_config, Mapping) or "model_kind" in model_config:
        return dict(identity), False

    compatible = copy.deepcopy(dict(identity))
    compatible_body = copy.deepcopy(dict(body))
    compatible_configs = copy.deepcopy(dict(configs))
    compatible_model_config = copy.deepcopy(dict(model_config))
    compatible_model_config["model_kind"] = "spectral_token"
    compatible_configs["model_config"] = compatible_model_config
    compatible_body["configs"] = compatible_configs
    compatible["body"] = compatible_body
    return _reuse_identity(compatible), True


def _current_identity_for_historical_comparison(
    historical: Mapping[str, Any], current: Mapping[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Ignore only the new fidelity contract when it is absent historically."""
    historical_body = historical["body"]
    current_body = current["body"]
    if "fidelity_contract" in historical_body or "fidelity_contract" not in current_body:
        return dict(current), False

    comparable = copy.deepcopy(dict(current))
    comparable_body = copy.deepcopy(dict(current_body))
    comparable_body.pop("fidelity_contract")
    comparable["body"] = comparable_body
    return _reuse_identity(comparable), True


# Model identities are projections, not exclusions. Backend-specific options
# belong only to the backend that consumes them.
_CLASSIFIER_COMMON_IDENTITY_FIELDS = (
    "classifier_type", "output_mode", "embedding_source", "cv_embedding_target", "local_checkpoint",
    "pooling_strategy", "ablation_ground_truth_embedding_fraction", "max_context_size", "negatives_per_instance",
    "ensemble_seed", "predict_batch_size", "use_formula_filter_for_negatives",
)
# Positive CV projections.  Report-only threshold/fraction fields are omitted
# from fit identity instead of being maintained in a broad exclusion list.
_CV_SPLIT_MODEL_IDENTITY_FIELDS = (
    "splitting_method", "splitting_seed", "cv_folds", "native_schema", "exclusion_keys_digest",
    "key_column", "key_contract_version", "allocation_policy", "allocation_version",
)
_CV_DATA_MODEL_IDENTITY_FIELDS = (
    "formula_length", "store_mask", "mask_build_device", "token_feature_spec",
    "fingerprint_params", "filter_ion_mode", "filter_collision_energy",
    # Nested min_heavy_atoms/max_heavy_atoms in per_class_elemental_bounds are model-affecting.
    "per_class_elemental_bounds", "per_class_max_mass", "spectral_library_path",
    "target_class", "annotations_to_generate",
)
_CV_TRAINING_MODEL_IDENTITY_FIELDS = (
    "random_seed", "epochs", "lr", "optimizer", "momentum", "weight_decay", "scheduler",
    "batch_size", "precision", "early_stop_patience", "min_delta", "train_annotation",
    "ssl_method", "ssl_weight", "ssl_start_epoch", "use_ssl", "temperature", "positive_mode",
    "fingerprint_loss_type", "embedding_loss_type", "gradient_clip_val", "target_classes",
    "multi_target", "multi_target_weights", "normalize_losses", "prediction_clip",
    "aug_prob", "aug_noise_std", "asl_gamma_neg", "asl_gamma_pos", "asl_clip", "asl_pos_penalty",
    "cv_checkpoint_manifest", "cv_checkpoint_manifest_sha256",
)
_CV_REPORT_ONLY_FIELDS = {"positive_threshold", "threshold_strategy", "fbeta_beta", "predict_train_split", "checkpoint_dir"}

# Gate E's one-shot runner contract uses independent positive projections.
# These names are runtime dataclass fields, not YAML locator conventions.
_LIST_EXCLUSION_SPLIT_FIELDS = (
    "splitting_method", "native_schema", "key_column", "key_contract_version",
    "membership_policy", "exclusion_keys_digest", "source_bytes_sha256",
    "preparation_contract_identity",
)
_LIST_EXCLUSION_DATA_FIELDS = (
    "formula_length", "store_mask", "mask_build_device", "token_feature_spec",
    "fingerprint_params", "filter_ion_mode", "filter_collision_energy",
    "per_class_elemental_bounds", "per_class_max_mass", "spectral_library_path",
    "target_class", "annotations_to_generate",
)
_LIST_EXCLUSION_PRETRAIN_MODEL_FIELDS = (
    "architecture", "mask_logic", "projection_dim", "projection_head",
    "fingerprint_dim", "fingerprint_head", "pooling_strategy", "use_collision_energy",
)
_LIST_EXCLUSION_FINETUNE_MODEL_FIELDS = (
    "model_kind", "encoder_architecture", "mask_logic", "head", "embedding_head",
    "use_collision_energy",
)
_LIST_EXCLUSION_PRETRAIN_TRAINING_FIELDS = (
    "random_seed", "epochs", "optimizer", "lr", "momentum", "weight_decay", "scheduler",
    "batch_size", "precision", "train_annotation", "target_classes", "multi_target",
    "multi_target_weights", "normalize_losses", "ssl_method", "ssl_weight",
    "ssl_start_epoch", "use_ssl", "temperature", "positive_mode", "fingerprint_loss_type",
    "embedding_loss_type", "gradient_clip_val", "prediction_clip", "aug_prob",
    "aug_noise_std", "asl_gamma_neg", "asl_gamma_pos", "asl_clip", "asl_pos_penalty",
    "load_mode",
)
_LIST_EXCLUSION_FINETUNE_TRAINING_FIELDS = (
    "random_seed", "epochs", "lr", "optimizer", "momentum", "weight_decay", "scheduler",
    "batch_size", "precision", "muon_nesterov", "muon_ns_steps", "muon_adamw_betas",
    "muon_adamw_eps", "train_annotation", "target_classes", "embedding_loss",
    "embedding_loss_fraction", "embedding_target", "false_negative_penalty_factor",
    "use_formula_to_mask_loss", "use_focal_loss", "start_focal_loss", "focal_gamma",
    "use_asl", "asl_gamma_neg", "asl_gamma_pos", "asl_clip", "freeze_encoder", "load_mode",
)
_LIST_EXCLUSION_PUBLICATION_FIELDS = (
    "threshold_strategy", "positive_threshold", "fbeta_beta",
    "tanimoto_threshold",
)
_LIST_EXCLUSION_SCHEMA = "list-exclusion-v1"
_LIST_EXCLUSION_KEY_CONTRACT = "uppercase_base_inchikey_v1"
_LIST_EXCLUSION_MEMBERSHIP_POLICY = "excluded_keys_test_only_v1"
_LIST_EXCLUSION_CHECKPOINT_POLICY = "final_epoch"
_CLASSIFIER_BACKEND_IDENTITY_FIELDS = {
    "mlp": ("mlp_head",),
    "xgboost": ("xgboost_params", "xgboost_num_boost_round", "xgboost_external_memory"),
    "tabpfn": ("tabpfn_params",),
    "tabicl": ("tabicl_params",),
    "tabfm": ("tabfm_params",),
    "random_forest": ("random_forest_params",),
}

def _project_classifier_identity(value: Any, *, include_cv: bool = False) -> Any:
    if not isinstance(value, Mapping):
        return value
    backend = value.get("classifier_type")
    if not isinstance(backend, str):
        raise ValueError(f"Classifier identity projection requires classifier_type, observed={backend!r}.")
    allowed = set(_CLASSIFIER_COMMON_IDENTITY_FIELDS) | set(_CLASSIFIER_BACKEND_IDENTITY_FIELDS.get(backend, ()))
    if include_cv:
        allowed.add("cv_encoder_mix_weight")
        allowed.add("cv_embedding_cache_schema")
    result = {key: _canonical(value[key]) for key in sorted(allowed) if key in value}
    if include_cv:
        result.setdefault("cv_embedding_cache_schema", "list-exclude-cv-embedding-cache-v2")
    return result

def _project_model_identity(value: Any, *, include_cv: bool = False) -> Any:
    if not isinstance(value, Mapping):
        return value
    result = {key: _canonical(item) for key, item in value.items() if key != "classifier"}
    if "classifier" in value:
        result["classifier"] = _project_classifier_identity(value["classifier"], include_cv=include_cv)
    return result

def _hash_file_streaming(path: str | Path) -> str:
    digest_value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest_value.update(chunk)
    return digest_value.hexdigest()


def _list_exclusion_projection(configs: Mapping[str, Any], *, phase: PhaseSpec) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build explicit fit and publication identities for one-shot runs."""
    data = configs.get("data_config")
    if not isinstance(data, Mapping):
        raise ValueError(f"list_exclusion identity requires materialized data_config mapping; phase={phase.name!r}.")
    exclusion_path = data.get("exclusion_list_csv")
    source_path = data.get("spectral_library_path")
    if not exclusion_path or not source_path:
        raise ValueError(
            "list_exclusion identity requires exclusion_list_csv and spectral_library_path; "
            f"phase={phase.name!r}, exclusion_list_csv={exclusion_path!r}, spectral_library_path={source_path!r}."
        )
    from ..data.exclusion_list import load_exclusion_keys
    _keys, audit = load_exclusion_keys(exclusion_path, method="list_exclusion")
    source_sha = _hash_file_streaming(source_path)
    split_contract = {
        "splitting_method": "list_exclusion",
        "native_schema": _LIST_EXCLUSION_SCHEMA,
        "key_column": "base_inchikey",
        "key_contract_version": _LIST_EXCLUSION_KEY_CONTRACT,
        "membership_policy": _LIST_EXCLUSION_MEMBERSHIP_POLICY,
        "exclusion_keys_digest": audit.key_set_digest,
        "source_bytes_sha256": source_sha,
        "preparation_contract_identity": {
            "schema": "canonical-source-preparation-v1",
            "fields": {name: _canonical(data[name]) for name in _LIST_EXCLUSION_DATA_FIELDS if name in data},
        },
    }
    projected_data = {name: _canonical(data[name]) for name in _LIST_EXCLUSION_DATA_FIELDS if name in data}
    projected_data.update(split_contract)

    model = configs.get("model_config", {})
    if not isinstance(model, Mapping):
        model = {}
    model_fields = _LIST_EXCLUSION_PRETRAIN_MODEL_FIELDS if phase.stage == "pretrain" else _LIST_EXCLUSION_FINETUNE_MODEL_FIELDS
    projected_model = {name: _canonical(model[name]) for name in model_fields if name in model}
    classifier = model.get("classifier")
    if isinstance(classifier, Mapping):
        backend = classifier.get("classifier_type")
        if not isinstance(backend, str):
            raise ValueError(f"list_exclusion classifier identity requires classifier_type; phase={phase.name!r}, classifier={classifier!r}.")
        common = {
            "classifier_type", "output_mode", "embedding_source", "cv_embedding_target", "local_checkpoint",
            "pooling_strategy", "max_context_size", "negatives_per_instance", "ensemble_seed",
            "predict_batch_size", "use_formula_filter_for_negatives", "feature_selection",
            "ablation_ground_truth_embedding_fraction",
        }
        backend_field = {
            "xgboost": ("xgboost_params", "xgboost_num_boost_round", "xgboost_external_memory"),
            "random_forest": ("random_forest_params",),
            "tabpfn": ("tabpfn_params",), "tabicl": ("tabicl_params",), "tabfm": ("tabfm_params",),
            "mlp": ("mlp_head",),
        }.get(backend, ())
        projected_model["classifier"] = {
            name: _canonical(classifier[name]) for name in sorted(common | set(backend_field)) if name in classifier
        }

    training = configs.get("training_config", {})
    if not isinstance(training, Mapping):
        training = {}
    if phase.stage == "pretrain":
        training_fields = _LIST_EXCLUSION_PRETRAIN_TRAINING_FIELDS
    elif phase.artifact_profile == "mlp":
        training_fields = _LIST_EXCLUSION_FINETUNE_TRAINING_FIELDS
    else:
        # Frozen estimator labels and output columns depend on these ordered
        # training targets; epoch/loss settings do not affect one-fit backends.
        training_fields = (
            "random_seed", "load_mode", "freeze_encoder", "train_annotation", "target_classes",
        )
    projected_training = {name: _canonical(training[name]) for name in training_fields if name in training}
    source_sha_bound = None
    upstream_path = training.get("checkpoint_path")
    if upstream_path:
        source_sha_bound = training.get("checkpoint_sha256") or _hash_file_streaming(upstream_path)
    if source_sha_bound is not None:
        projected_training["upstream_checkpoint_sha256"] = source_sha_bound

    publication = {name: _canonical(training[name]) for name in _LIST_EXCLUSION_PUBLICATION_FIELDS if name in training}
    if isinstance(classifier, Mapping) and "predict_train_split" in classifier:
        publication["predict_train_split"] = _canonical(classifier["predict_train_split"])
    if phase.stage == "pretrain" and "tanimoto_threshold" in training:
        publication["tanimoto_threshold"] = _canonical(training["tanimoto_threshold"])
    if phase.stage == "finetune" and training.get("threshold_strategy") != "fixed":
        raise ValueError(
            "list_exclusion finetune semantic identity requires threshold_strategy='fixed'; "
            f"phase={phase.name!r}, observed={training.get('threshold_strategy')!r}."
        )
    publication.update({
        "artifact_schema": _LIST_EXCLUSION_SCHEMA,
        "checkpoint_selection_policy": _LIST_EXCLUSION_CHECKPOINT_POLICY,
    })
    return {
        "data_config": projected_data,
        "model_config": projected_model,
        "training_config": projected_training,
    }, publication


def _project_identity_configs(configs: Mapping[str, Any]) -> dict[str, Any]:
    projected = dict(configs)
    data = projected.get("data_config")
    data_map: Mapping[str, Any] = data if isinstance(data, Mapping) else {}
    include_cv = data_map.get("splitting_method") == "list_exclude_cv"
    if data_map.get("splitting_method") == "list_exclusion":
        # This helper is retained for legacy reconstruction; active one-shot
        # identities use _list_exclusion_projection with the phase contract.
        raise ValueError("list_exclusion projection requires phase context; call _semantic_identity.")
    if include_cv:
        # Canonical exclusion content, not its locator/order/duplicates, is the
        # semantic split dependency.  Ordinary fractions and BitBirch knobs are
        # deliberately absent from this CV projection.
        projected["data_config"] = {
            key: _canonical(data_map[key]) for key in _CV_DATA_MODEL_IDENTITY_FIELDS + _CV_SPLIT_MODEL_IDENTITY_FIELDS
            if key in data_map
        }
        exclusion_path = data_map.get("exclusion_list_csv")
        if not exclusion_path:
            raise ValueError("list_exclude_cv identity requires exclusion_list_csv before reuse comparison.")
        from ..data.cv_split_manifest import load_cv_exclusion_keys
        _keys, exclusion_audit = load_cv_exclusion_keys(exclusion_path)
        projected["data_config"]["exclusion_keys_digest"] = exclusion_audit.key_set_digest
        projected["data_config"]["key_column"] = "base_inchikey"
        projected["data_config"]["key_contract_version"] = "uppercase_base_inchikey_v1"
        projected["data_config"]["allocation_policy"] = "molecule_shuffle_v1"
        projected["data_config"]["allocation_version"] = "numpy.PCG64.array_split-v1"
        # This is an implementation identity boundary, not a runtime config
        # field.  Explicitly injecting it prevents historical v1 CV records
        # from being reused merely because their user-facing configs match.
        projected["data_config"]["native_schema"] = "list-exclude-cv-v2"
        training = projected.get("training_config")
        if isinstance(training, Mapping):
            projected["training_config"] = {
                key: _canonical(training[key]) for key in _CV_TRAINING_MODEL_IDENTITY_FIELDS
                if key in training and key not in _CV_REPORT_ONLY_FIELDS
            }
    if "model_config" in projected:
        projected["model_config"] = _project_model_identity(projected["model_config"], include_cv=include_cv)
    return projected

def _semantic_identity(spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None, materialized: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    runtime_configs = {key: _runtime_dataclass_identity(document, key, phase) for key, document in materialized.items()}
    runtime_data = runtime_configs.get("data_config", {})
    if isinstance(runtime_data, Mapping) and runtime_data.get("splitting_method") == "list_exclusion":
        configs, publication_identity = _list_exclusion_projection(runtime_configs, phase=phase)
    else:
        configs = _project_identity_configs(runtime_configs)
        publication_identity = None
    load_mode = configs.get("training_config", {}).get("load_mode") if isinstance(configs.get("training_config"), Mapping) else None
    # ``configs`` are already the final materialized execution documents.
    # Including the raw override spelling here would make equivalent nested
    # and dotted overrides unnecessarily distinct.
    if publication_identity is not None and isinstance(binding, Mapping) and "checkpoint_sha256" in binding:
        # Keep the execution locator in the attempt record/command, but learned
        # identity follows upstream checkpoint bytes rather than a version path
        # or attempt UUID.
        identity_binding = {"checkpoint_sha256": binding["checkpoint_sha256"]}
    else:
        identity_binding = _canonical(binding)
    body = {"version": _IDENTITY_VERSION, "phase": phase.name, "stage": phase.stage, "artifact_profile": phase.artifact_profile, "seed": seed, "split": _canonical(spec.split), "configs": configs, "command": {"custom": list(phase.command), "stage": phase.stage, "load_mode": load_mode, "uses_checkpoint": binding is not None}, "binding": identity_binding}
    if publication_identity is not None:
        body["publication"] = publication_identity
    classifier = configs.get("model_config", {}).get("classifier", {}) if isinstance(configs.get("model_config"), Mapping) else {}
    fraction = classifier.get("ablation_ground_truth_embedding_fraction") if isinstance(classifier, Mapping) else None
    if fraction is not None:
        from ..training.embedding_ablation import resolve_fidelity_target, validate_fidelity_head_provenance
        training = configs.get("training_config", {})
        cv_manifest = binding.get("checkpoint_manifest") if isinstance(binding, Mapping) and binding.get("checkpoint_manifest") else training.get("cv_checkpoint_manifest") if isinstance(training, Mapping) else None
        cv_manifest_sha = binding.get("checkpoint_manifest_sha256") if isinstance(binding, Mapping) and binding.get("checkpoint_manifest") else training.get("cv_checkpoint_manifest_sha256") if isinstance(training, Mapping) else None
        if cv_manifest:
            from ..training.cv_artifacts import validate_cv_checkpoint_set
            from ..training.cv_embedding_cache import validate_cv_embedding_cache
            from ..training.stage1_export import resolve_cv_feature_selection
            checkpoint_set = validate_cv_checkpoint_set(
                cv_manifest,
                expected_manifest_sha256=cv_manifest_sha,
            )
            profiles = [
                validate_cv_embedding_cache(
                    member.cache_manifest_path,
                    expected_checkpoint_sha256=member.checkpoint_sha256,
                    expected_metadata_sha256=member.metadata_sha256,
                )["profile"]
                for member in checkpoint_set.members if member.cache_manifest_path is not None
            ]
            requested = classifier.get("cv_embedding_target")
            selection = resolve_cv_feature_selection(profiles, classifier["embedding_source"], requested)
            target = resolve_fidelity_target(selection["effective_target"], selection["dimension"])
        else:
            checkpoint_path = binding.get("checkpoint_path") if isinstance(binding, Mapping) else training.get("checkpoint_path") if isinstance(training, Mapping) else None
            if not checkpoint_path:
                raise ValueError(f"Active fidelity identity requires a resolved checkpoint source: phase={phase.name!r}, binding={binding!r}, training_config={training!r}.")
            from ..model.checkpoint_metadata import resolve_checkpoint_source
            source = resolve_checkpoint_source(
                checkpoint_path,
                expected_checkpoint_sha256=binding.get("checkpoint_sha256") if isinstance(binding, Mapping) else (training.get("checkpoint_sha256") if isinstance(training, Mapping) else None),
            )
            target = validate_fidelity_head_provenance(source.head_provenance)
        body["fidelity_contract"] = {"target_name": target.target_name, "output_dim": target.output_dim}
    return _reuse_identity({"version": _IDENTITY_VERSION, "sha256": digest(body), "body": body})


def _manifest(root: Path) -> dict[str, Any]:
    path = root / "experiment_manifest.json"
    if not path.exists(): return {"schema_version": 1, "attempts": {}, "audit": [], "surplus": []}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("attempts"), dict): raise ValueError(f"Malformed manifest {path}: expected object with attempts mapping, got {raw!r}.")
    return raw


def _ensure_cv_publication(version: Path, training_config: Mapping[str, Any]) -> bool:
    """Refresh a CV threshold report without refitting or rewriting fit artifacts."""
    probabilities = version / "evaluation" / "probabilities.parquet"
    if not probabilities.is_file():
        return False
    threshold = training_config.get("positive_threshold")
    if threshold is None:
        raise ValueError(f"CV report refresh requires positive_threshold in materialized training config: version={version}.")
    from ..training.cv_reporting import publish_cv_report
    target_names = training_config.get("target_classes") or None
    report_dir = version / "reports" / f"threshold_{float(threshold):g}"
    publish_cv_report(probabilities_path=probabilities, output_dir=report_dir, threshold=float(threshold), target_names=list(target_names) if target_names else None)
    return True


def _validate_cv_prediction_publication(version: Path) -> bool:
    manifest_path = version / "evaluation" / "predictions.manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, Mapping):
            return False
        schema = manifest.get("schema")
        if schema == "list-exclude-cv-predictions-v1":
            probability_ref = manifest["probabilities"]
            if not isinstance(probability_ref, str) or Path(probability_ref).is_absolute():
                return False
            probability_path = (manifest_path.parent / probability_ref).resolve()
            if probability_path.parent != manifest_path.parent.resolve() or not probability_path.is_file():
                return False
            if (
                not isinstance(manifest.get("target_names"), list)
                or manifest.get("aggregation_policy") != "all_encoder_spectrum_mean_v1"
                or manifest.get("labels") is not True
                or manifest.get("feasibility") != "possible_*"
            ):
                return False
            return True
        if schema != "list-exclude-cv-predictions-v2" or manifest.get("complete") is not True:
            return False
        probability_ref = manifest["probabilities"]
        fit_ref = manifest["fit_manifest"]
        if (
            not isinstance(probability_ref, str)
            or not isinstance(fit_ref, str)
            or Path(probability_ref).is_absolute()
            or Path(fit_ref).is_absolute()
        ):
            return False
        probability_path = (manifest_path.parent / probability_ref).resolve()
        fit_path = (manifest_path.parent / fit_ref).resolve()
        if not probability_path.is_file() or not fit_path.is_file():
            return False
        if probability_path.parent != manifest_path.parent.resolve() or fit_path.parent != version.resolve():
            return False
        actual_probability_sha = sha256(probability_path)
        if actual_probability_sha != manifest.get("probabilities_sha256"):
            return False
        fit = json.loads(fit_path.read_text())
        if not isinstance(fit, Mapping):
            return False
        if fit.get("schema") != "list-exclude-cv-tabpfn-fit-v1" or fit.get("model_persistence") != "disabled":
            return False
        fit_identity = fit.get("fit_identity")
        unsigned = dict(fit)
        unsigned.pop("fit_identity", None)
        expected_identity = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
        if fit_identity != expected_identity or manifest.get("fit_identity") != fit_identity:
            return False
        targets = fit.get("target_names")
        return (
            isinstance(targets, list)
            and manifest.get("target_names") == targets
            and manifest.get("aggregation_policy") == "all_encoder_spectrum_mean_v1"
            and manifest.get("labels") is True
            and manifest.get("feasibility") == "possible_*"
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False


def _validate_role_artifact_attestations(
    directory: Path, manifest: Mapping[str, Any], *, expected_roles: tuple[str, ...],
    artifact_suffix: str, id_columns: tuple[str, ...], shared_file: bool = False,
) -> bool:
    """Check role Parquet bytes, schema, ordered IDs, and declared row populations."""
    import polars as pl

    artifacts = manifest.get("role_artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(expected_roles):
        return False
    for role in expected_roles:
        attestation = artifacts.get(role)
        if not isinstance(attestation, Mapping):
            return False
        filename = attestation.get("file")
        expected_filename = "predictions.parquet" if shared_file else f"{role}{artifact_suffix}"
        if filename != expected_filename:
            return False
        path = directory / filename
        if not path.is_file() or sha256(path) != attestation.get("sha256"):
            return False
        try:
            frame = pl.read_parquet(path)
        except (OSError, pl.exceptions.PolarsError):
            return False
        schema = {name: str(dtype) for name, dtype in frame.schema.items()}
        if schema != attestation.get("schema"):
            return False
        role_frame = frame.filter(pl.col("split") == role) if shared_file and "split" in frame.columns else frame
        if role_frame.height != attestation.get("row_count"):
            return False
        id_column = attestation.get("id_column")
        if id_column not in id_columns or id_column not in role_frame.columns:
            return False
        ids = role_frame.get_column(id_column).to_list()
        if len(set(ids)) != len(ids):
            return False
        digest = hashlib.sha256()
        for value in ids:
            digest.update(int(value).to_bytes(8, "little", signed=True))
        ordered_digest = digest.hexdigest()
        if ordered_digest != attestation.get("ordered_id_digest"):
            return False
        population = attestation.get("population")
        if not isinstance(population, Mapping) or population.get("survivor_count") != role_frame.height:
            return False
        if population.get("survivor_ordered_id_digest") != ordered_digest:
            return False
        if role_frame.height == 0 and population.get("status") not in {"attested_empty", "empty_native_role", "empty_after_canonical_filter"}:
            return False
    return True


def _validate_list_exclusion_attempt_artifacts(version: Path, profile: str, record: Mapping[str, Any]) -> bool:
    identity = record.get("semantic_identity")
    body = identity.get("body") if isinstance(identity, Mapping) else None
    configs = body.get("configs") if isinstance(body, Mapping) else None
    data_config = configs.get("data_config") if isinstance(configs, Mapping) else None
    if not isinstance(data_config, Mapping) or data_config.get("splitting_method") != "list_exclusion":
        return True
    if profile in {"pretraining", "mlp"}:
        checkpoint = version / "best_model.ckpt"
        metadata_path = version / "configs_used.json"
        if not checkpoint.is_file() or not metadata_path.is_file():
            return False
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        checkpoint_sha = sha256(checkpoint)
        if (
            metadata.get("checkpoint_selection_policy") != _LIST_EXCLUSION_CHECKPOINT_POLICY
            or metadata.get("final_checkpoint_sha256") != checkpoint_sha
            or record.get("checkpoint_sha256") != checkpoint_sha
            or metadata.get("configured_epochs") != metadata.get("completed_epochs")
            or metadata.get("last_trained_epoch_index") != metadata.get("completed_epochs", 0) - 1
            or metadata.get("split_manifest_schema") != _LIST_EXCLUSION_SCHEMA
            or metadata.get("split_source_bytes_sha256") != data_config.get("source_bytes_sha256")
            or metadata.get("split_exclusion_keys_digest") != data_config.get("exclusion_keys_digest")
            or metadata.get("split_validation") != "absent"
        ):
            return False
    if profile == "pretraining":
        cache = version / "precomputed_embeddings"
        manifest_path = cache / "manifest.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        if manifest.get("required_splits") != ["train", "test"] or (cache / "val_embeddings.parquet").exists():
            return False
        profile_payload = manifest.get("profile")
        if not isinstance(profile_payload, Mapping):
            return False
        required_columns = profile_payload.get("required_columns")
        if (
            not isinstance(required_columns, list) or not required_columns
            or not isinstance(profile_payload.get("output_columns"), Mapping)
            or not isinstance(profile_payload.get("output_dims"), Mapping)
            or not profile_payload.get("output_columns")
            or not profile_payload.get("output_dims")
        ):
            return False
        if not _validate_role_artifact_attestations(
            cache, manifest, expected_roles=("train", "test"),
            artifact_suffix="_embeddings.parquet", id_columns=("spectrum_id",),
        ):
            return False
        try:
            import polars as pl
            output_columns = profile_payload.get("output_columns")
            output_dims = profile_payload.get("output_dims")
            hidden_columns = profile_payload.get("hidden_columns")
            hidden_dims = profile_payload.get("hidden_dims")
            expected_dimensions = {}
            if isinstance(output_columns, Mapping) and isinstance(output_dims, Mapping):
                expected_dimensions.update({output_columns[target]: dimension for target, dimension in output_dims.items() if target in output_columns})
            if isinstance(hidden_columns, Mapping) and isinstance(hidden_dims, Mapping):
                expected_dimensions.update({hidden_columns[target]: dimension for target, dimension in hidden_dims.items() if target in hidden_columns})
            for role in ("train", "test"):
                frame = pl.read_parquet(cache / f"{role}_embeddings.parquet")
                if not set(required_columns).issubset(frame.columns):
                    return False
                for column, dimension in expected_dimensions.items():
                    if column not in frame.columns:
                        return False
                    if frame.height and any(
                        not isinstance(value, (list, tuple)) or len(value) != int(dimension)
                        for value in frame.get_column(column).to_list()
                    ):
                        return False
        except (OSError, pl.exceptions.PolarsError):
            return False
        split_metadata_fields = (
            "split_manifest_schema", "split_manifest_id", "split_assignment_digest",
            "split_source_bytes_sha256", "split_prepared_source_digest",
            "split_exclusion_keys_digest", "split_preparation_digest", "split_validation",
        )
        if (
            manifest.get("checkpoint_sha256") != sha256(version / "best_model.ckpt")
            or manifest.get("metadata_sha256") != sha256(metadata_path)
            or manifest.get("split_source_bytes_sha256") != data_config.get("source_bytes_sha256")
            or manifest.get("split_exclusion_keys_digest") != data_config.get("exclusion_keys_digest")
            or manifest.get("split_manifest_schema") != _LIST_EXCLUSION_SCHEMA
            or manifest.get("split_validation") != "absent"
            or any(manifest.get(field) != metadata.get(field) for field in split_metadata_fields)
        ):
            return False
    elif profile == "mlp":
        prediction_manifest_path = version / "predictions.manifest.json"
        try:
            prediction_manifest = json.loads(prediction_manifest_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        if (
            prediction_manifest.get("checkpoint_sha256") != sha256(version / "best_model.ckpt")
            or prediction_manifest.get("metadata_sha256") != sha256(metadata_path)
            or not _validate_role_artifact_attestations(
                version, prediction_manifest, expected_roles=("train", "test"),
                artifact_suffix="_predictions.parquet", id_columns=("spectrum_id", "mol_label"),
            )
        ):
            return False
        training_metadata = metadata.get("training_config")
        if not isinstance(training_metadata, Mapping) or training_metadata.get("threshold_strategy") != "fixed":
            return False
        if (version / "val_predictions.parquet").exists() or (version / "threshold_calibration.json").exists():
            return False
    else:
        predictions_path = version / "predictions.parquet"
        if not predictions_path.is_file() or (version / "threshold_calibration.json").exists():
            return False
        import polars as pl
        try:
            predictions = pl.read_parquet(predictions_path)
        except (OSError, pl.exceptions.PolarsError):
            return False
        model_config = configs.get("model_config") if isinstance(configs, Mapping) else None
        classifier_config = model_config.get("classifier") if isinstance(model_config, Mapping) else None
        if not isinstance(classifier_config, Mapping) or not isinstance(classifier_config.get("predict_train_split"), bool):
            return False
        expected_roles = ("train", "test") if classifier_config["predict_train_split"] else ("test",)
        try:
            prediction_manifest = json.loads((version / "predictions.manifest.json").read_text())
        except (OSError, json.JSONDecodeError):
            return False
        metadata_path = version / "configs_used.json"
        if not metadata_path.is_file() or prediction_manifest.get("metadata_sha256") != sha256(metadata_path):
            return False
        if prediction_manifest.get("evaluated_splits") != list(expected_roles):
            return False
        if "split" not in predictions.columns or not set(predictions.get_column("split").unique().to_list()).issubset(set(expected_roles)):
            return False
        if not _validate_role_artifact_attestations(
            version, prediction_manifest, expected_roles=expected_roles,
            artifact_suffix=".parquet", id_columns=("spectrum_id", "mol_label"), shared_file=True,
        ):
            return False
    return True


def validate_attempt(record: Mapping[str, Any]) -> bool:
    """Validate provenance and the declared artifact profile before reuse."""
    if record.get("status") != "completed" or not record.get("version_path"):
        return False
    version = Path(str(record["version_path"]))
    marker_path = version / "experiment_attempt.json"
    if not marker_path.is_file(): return False
    try: marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError): return False
    if marker.get("attempt_id") != record.get("attempt_id") or marker.get("phase_digest") != record.get("phase_digest"):
        return False
    if "semantic_identity" in record:
        recorded_identity = _checked_identity(record.get("semantic_identity"), source="manifest.semantic_identity")
        expected_identity = recorded_identity["sha256"]
        if marker.get("semantic_identity") != expected_identity:
            raise ValueError(
                "Attempt semantic identity marker mismatch: "
                f"expected={expected_identity!r}, actual={marker.get('semantic_identity')!r}, "
                f"path={marker_path}."
            )
    elif "semantic_identity" in marker:
        # A legacy manifest may lack the record-level attestation.  It cannot
        # establish a comparison identity, but retaining the marker is safe;
        # the legacy branch below still requires its own explicit attestation.
        pass
    generated = record.get("generated_configs", {})
    for config_name, config_record in generated.items():
        if not isinstance(config_record, Mapping) or not config_record.get("path"):
            return False
        # Older hand-authored manifests recorded only the config path. New
        # runner records always include a hash and are checked immutably.
        if config_record.get("sha256"):
            generated_path = Path(str(config_record["path"]))
            if not generated_path.is_file() or sha256(generated_path) != config_record["sha256"]:
                return False
    profile = record.get("artifact_profile", record.get("phase"))
    binding = record.get("binding")
    if binding and "checkpoint_manifest" not in binding:
        checkpoint = Path(str(binding["checkpoint_path"]))
        if not checkpoint.is_file(): return False
        try:
            actual_checkpoint_sha256 = sha256(checkpoint)
        except OSError: return False
        if actual_checkpoint_sha256 != binding["checkpoint_sha256"]:
            raise ValueError(
                "Bound checkpoint integrity validation failed: "
                f"expected_sha256={binding['checkpoint_sha256']!r}, "
                f"actual_sha256={actual_checkpoint_sha256!r}, path={checkpoint}."
            )
    # New versioned training records attest the bytes of their published
    # checkpoint.  Legacy records omit this field and remain reusable under
    # their historical artifact checks.
    if profile == "pretraining_cv":
        manifest = version / "cv" / "cv_checkpoints.json"
        if not manifest.is_file():
            return False
        from ..training.cv_artifacts import validate_cv_checkpoint_set
        try:
            validate_cv_checkpoint_set(manifest)
        except ValueError:
            # A corrupt/partial owned CV publication is a rejected reuse
            # candidate.  The caller allocates a fresh immutable attempt;
            # configuration and programming errors remain visible elsewhere.
            return False
    if profile == "tabpfn_cv" and not _validate_cv_prediction_publication(version):
        return False
    expected_checkpoint_sha256 = record.get("checkpoint_sha256")
    if expected_checkpoint_sha256 is not None and profile != "pretraining_cv":
        checkpoint = version / "best_model.ckpt"
        if not checkpoint.is_file():
            return False
        try:
            actual_checkpoint_sha256 = sha256(checkpoint)
        except OSError:
            return False
        if actual_checkpoint_sha256 != expected_checkpoint_sha256:
            raise ValueError(
                "Published checkpoint integrity validation failed: "
                f"expected_sha256={expected_checkpoint_sha256!r}, "
                f"actual_sha256={actual_checkpoint_sha256!r}, path={checkpoint}."
            )
    if profile in {"pretraining", "mlp"} and not (version / "best_model.ckpt").is_file(): return False
    if profile in {"tabpfn", "xgboost"} and not any(version.glob("*predictions*")):
        return False
    if not _validate_list_exclusion_attempt_artifacts(version, str(profile), record):
        return False
    if profile in {"reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}:
        if not (version / "reverse_ablation_provenance.json").is_file(): return False
        if not (version / "predictions.parquet").is_file(): return False
        if profile == "reverse_mlp" and not (version / "mlp_classifier.pt").is_file(): return False
    return True


def _valid_attempt(record: Mapping[str, Any]) -> bool:
    return validate_attempt(record)


def _valid_legacy_attestation(record: Mapping[str, Any]) -> bool:
    """Recognize the prior explicit attestation format without weakening raw checks."""
    attestation = record.get("semantic_attestation")
    required = {"version", "phase", "seed", "phase_digest", "generated_configs", "binding", "overrides", "semantic_identity"}
    return (
        isinstance(attestation, Mapping)
        and set(attestation) == required
        and attestation.get("version") == 1
        and attestation.get("phase") == record.get("phase")
        and attestation.get("seed") == record.get("seed")
        and attestation.get("phase_digest") == record.get("phase_digest")
        and attestation.get("generated_configs") == record.get("generated_configs")
        and attestation.get("binding") == record.get("binding")
        and isinstance(attestation.get("semantic_identity"), Mapping)
    )


def _legacy_evidence_error(reason: str, **details: Any) -> ValueError:
    rendered = ", ".join(f"{key}={value!r}" for key, value in details.items())
    return ValueError(f"Legacy reuse rejected: reason={reason}; {rendered}")


def _mapping_subset_matches(expected: Any, observed: Any, path: str = "") -> None:
    """Require every runtime field in ``expected`` in persisted evidence.

    ``configs_used.json`` intentionally contains additional provenance fields.
    Those fields are useful evidence but are not config identity.  Conversely,
    a missing runtime field is ambiguous and must fail closed.
    """
    if isinstance(expected, Mapping):
        if not isinstance(observed, Mapping):
            raise _legacy_evidence_error("resolved_config_mismatch", path=path, expected=expected, observed=observed)
        for key, value in expected.items():
            child = f"{path}.{key}" if path else str(key)
            if path == "training_config" and key == "checkpoint_sha256":
                # This field is duplicated by the validated dependency binding;
                # neither its presence nor value belongs to semantic identity.
                continue
            if key not in observed:
                # The generated training checkpoint digest is duplicated by
                # the binding and deliberately excluded from semantic identity.
                if ((path == "training_config" and key == "checkpoint_sha256")
                        or value is None
                        or (path == "training_config" and key in _LEGACY_OMITTED_DEFAULTS and value == _LEGACY_OMITTED_DEFAULTS[key])):
                    # Older resolved-config writers omitted newly introduced
                    # optional fields whose runtime default is known.  This is
                    # safe only for those defaults; missing non-default fields
                    # remain fail-closed.
                    continue
                raise _legacy_evidence_error("resolved_config_mismatch", path=child, expected=value, observed="<missing>")
            _mapping_subset_matches(value, observed[key], child)
        return
    if isinstance(expected, (list, tuple)):
        if not isinstance(observed, (list, tuple)) or list(expected) != list(observed):
            raise _legacy_evidence_error("resolved_config_mismatch", path=path, expected=expected, observed=observed)
        return
    if expected != observed:
        raise _legacy_evidence_error("resolved_config_mismatch", path=path, expected=expected, observed=observed)


def _legacy_snapshot_configs(record: Mapping[str, Any], phase: PhaseSpec) -> dict[str, dict[str, Any]]:
    generated = record.get("generated_configs")
    expected_keys = {"reverse_config"} if phase.stage == "reverse_ablation" else {"data_config", "model_config", "training_config"}
    if not isinstance(generated, Mapping) or set(generated) != expected_keys:
        raise _legacy_evidence_error("legacy_evidence_missing", expected_generated_config_keys=sorted(expected_keys), observed=generated)
    result: dict[str, dict[str, Any]] = {}
    for key in expected_keys:
        item = generated[key]
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
            raise _legacy_evidence_error("legacy_evidence_missing", config=key, evidence=item)
        path = Path(item["path"])
        if not path.is_file():
            raise _legacy_evidence_error("legacy_evidence_missing", config=key, path=path)
        observed_hash = sha256(path)
        if observed_hash != item["sha256"]:
            raise _legacy_evidence_error("snapshot_hash_mismatch", config=key, path=path, expected=item["sha256"], observed=observed_hash)
        raw = yaml.safe_load(path.read_text())
        if not isinstance(raw, Mapping):
            raise _legacy_evidence_error("legacy_evidence_missing", config=key, path=path, observed=raw)
        result[key] = dict(raw)
    return result


def _load_mode_for_model_document(document: Mapping[str, Any], *, binding: Mapping[str, Any] | None) -> str:
    """Return the load mode used by the normal command materialization path."""
    if binding is None:
        return "from_scratch"
    payload = document.get("model_config", document)
    classifier = payload.get("classifier", {}) if isinstance(payload, Mapping) else {}
    source = classifier.get("embedding_source", "encoder") if isinstance(classifier, Mapping) else "encoder"
    return "encoder_and_representation_head" if source in ("head", "last_hidden_layer") else "encoder_only"


def _legacy_marker_seed(marker: Mapping[str, Any], *, record_seed: Any, current_seed: int, marker_path: Path) -> Any:
    """Resolve and type-check the seed emitted by historical/current writers.

    Historical attempt markers used ``random_seed``; current markers use
    ``seed``. Accept either spelling, but never allow either the manifest seed
    or marker seed to be a boolean/non-integer or to disagree with the
    requested seed.
    """
    for field, value in (("record_seed", record_seed), ("current_seed", current_seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise _legacy_evidence_error(
                "seed_invalid_type", field=field, observed_type=type(value).__name__,
                observed=value, expected="non-boolean integer", path=marker_path,
            )
    has_seed = "seed" in marker
    has_random_seed = "random_seed" in marker
    if not has_seed and not has_random_seed:
        raise _legacy_evidence_error(
            "marker_seed_missing",
            expected_fields=["seed", "random_seed"],
            observed_fields=sorted(marker),
            path=marker_path,
        )
    for field in ("seed", "random_seed"):
        if field in marker and (isinstance(marker[field], bool) or not isinstance(marker[field], int)):
            raise _legacy_evidence_error(
                "marker_seed_invalid_type",
                field=field,
                observed_type=type(marker[field]).__name__,
                observed=marker[field],
                expected="non-boolean integer",
                path=marker_path,
            )
    if has_seed and has_random_seed and marker["seed"] != marker["random_seed"]:
        raise _legacy_evidence_error(
            "marker_seed_conflict",
            expected="seed == random_seed",
            observed={"seed": marker["seed"], "random_seed": marker["random_seed"]},
            path=marker_path,
        )
    resolved = marker["seed"] if has_seed else marker["random_seed"]
    if resolved != record_seed or resolved != current_seed:
        raise _legacy_evidence_error(
            "marker_seed_mismatch",
            expected={"record_seed": record_seed, "current_seed": current_seed},
            observed=resolved,
            path=marker_path,
        )
    return resolved


def _legacy_command_semantics(
    record: Mapping[str, Any],
    phase: PhaseSpec,
    binding: Mapping[str, Any] | None,
    model_document: Mapping[str, Any],
) -> dict[str, Any]:
    command = record.get("command")
    if not isinstance(command, list) or not command:
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="command", observed=command)
    expected_stage = phase.stage
    if "--stage" not in command or command[command.index("--stage") + 1] != expected_stage:
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="stage", expected=expected_stage, observed=command)
    load_mode = "from_scratch"
    if "--load-mode" in command:
        load_mode = command[command.index("--load-mode") + 1]
    expected_load_mode = _load_mode_for_model_document(model_document, binding=binding)
    if load_mode != expected_load_mode:
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="load_mode", expected=expected_load_mode, observed=load_mode)
    has_checkpoint = "--checkpoint-path" in command
    expects_checkpoint_flag = binding is not None and "checkpoint_manifest" not in binding
    if has_checkpoint != expects_checkpoint_flag:
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="checkpoint_flag", expected=expects_checkpoint_flag, observed=has_checkpoint)
    if binding is not None and "checkpoint_manifest" not in binding and command[command.index("--checkpoint-path") + 1] != binding["checkpoint_path"]:
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="checkpoint_path", expected=binding["checkpoint_path"], observed=command)
    # Reverse CLI commands always execute from scratch, but reverse configs do
    # not expose the normal training ``load_mode`` field in the semantic
    # identity. Keep command validation strict while matching the current
    # identity shape.
    identity_load_mode = None if phase.stage == "reverse_ablation" else load_mode
    return {"custom": list(phase.command), "stage": expected_stage, "load_mode": identity_load_mode, "uses_checkpoint": binding is not None}


def _legacy_semantic_identity(record: Mapping[str, Any], spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None) -> dict[str, Any]:
    snapshots = _legacy_snapshot_configs(record, phase)
    version = Path(str(record["version_path"]))
    runtime_configs: dict[str, Any] = {}
    for key, document in snapshots.items():
        # Reverse-ablation attempts publish only one immutable, fully resolved
        # config snapshot. They intentionally do not publish configs_used.json;
        # loading that nonexistent normal-phase artifact would make valid
        # historical reverse attempts impossible to reuse.
        runtime_configs[key] = _runtime_dataclass_identity(document, key, phase)

    if phase.stage != "reverse_ablation":
        configs_path = version / "configs_used.json"
        if not configs_path.is_file():
            raise _legacy_evidence_error("legacy_evidence_missing", path=configs_path, evidence="configs_used.json")
        try:
            resolved = json.loads(configs_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise _legacy_evidence_error("legacy_evidence_missing", path=configs_path, error=str(exc)) from exc
        if not isinstance(resolved, Mapping):
            raise _legacy_evidence_error("legacy_evidence_missing", path=configs_path, observed=resolved)
        for key, runtime in runtime_configs.items():
            _mapping_subset_matches(runtime, resolved.get(key), key)

    marker_path = version / "experiment_attempt.json"
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise _legacy_evidence_error("marker_binding_command_mismatch", path=marker_path, error=str(exc)) from exc
    for field in ("phase", "phase_digest"):
        if marker.get(field) != record.get(field):
            raise _legacy_evidence_error("marker_binding_command_mismatch", field=field, expected=record.get(field), observed=marker.get(field), path=marker_path)
    _legacy_marker_seed(marker, record_seed=record.get("seed"), current_seed=seed, marker_path=marker_path)
    marker_binding = {"attempt_id": marker.get("upstream_checkpoint", None), "checkpoint_sha256": marker.get("upstream_checkpoint_sha256", None)} if binding and "checkpoint_manifest" not in binding else None
    if binding and "checkpoint_manifest" not in binding and (marker.get("upstream_checkpoint") != binding["checkpoint_path"] or marker.get("upstream_checkpoint_sha256") != binding["checkpoint_sha256"]):
        raise _legacy_evidence_error("marker_binding_command_mismatch", field="upstream_checkpoint", expected=binding, observed=marker, path=marker_path)
    command_document = snapshots["reverse_config"] if phase.stage == "reverse_ablation" else snapshots["model_config"]
    command_semantics = _legacy_command_semantics(record, phase, binding, command_document)
    body = {"version": _IDENTITY_VERSION, "phase": phase.name, "stage": phase.stage, "artifact_profile": phase.artifact_profile, "seed": seed, "split": _canonical(spec.split), "configs": _project_identity_configs(runtime_configs), "command": command_semantics, "binding": _canonical(binding)}
    return _reuse_identity({"version": _IDENTITY_VERSION, "sha256": digest(body), "body": body})


def _legacy_proof_path(record: Mapping[str, Any]) -> Path:
    return Path(str(record["version_path"])) / "legacy_reuse_proof.v1.json"


def _legacy_reuse(record: Mapping[str, Any], spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None, current_identity: Mapping[str, Any], *, dry_run: bool) -> tuple[bool, dict[str, Any]]:
    """Derive and revalidate a legacy identity from immutable artifact evidence."""
    # A legacy attestation is only an optional statement about independently
    # verified evidence.  It is never sufficient to establish identity.  If
    # both identity forms exist, the attestation explicitly marks the record
    # as legacy and therefore still requires the full evidence derivation.
    is_legacy = "semantic_attestation" in record or "semantic_identity" not in record
    if not is_legacy:
        # Validate the stored digest before applying the narrow compatibility
        # migration for identities predating the model_kind field.
        recorded = _checked_identity(record["semantic_identity"], source="manifest.semantic_identity")
        current_configs = current_identity["body"].get("configs")
        current_model_config = current_configs.get("model_config") if isinstance(current_configs, Mapping) else None
        # Pretraining identities legitimately predate and do not expose the
        # finetune model_kind field; only compare the compatibility default
        # when the current phase has that field to compare.
        if isinstance(current_model_config, Mapping) and "model_kind" in current_model_config:
            comparable, normalized_model_kind = _identity_for_reuse_comparison(recorded)
        else:
            comparable, normalized_model_kind = recorded, False
        comparable_current, normalized_fidelity_contract = _current_identity_for_historical_comparison(
            comparable, current_identity
        )
        comparison_normalizations = []
        if normalized_model_kind:
            comparison_normalizations.append("missing model_kind treated as spectral_token")
        if normalized_fidelity_contract:
            comparison_normalizations.append("historical fidelity_contract absent; compared pre-contract identity")
        if comparable == comparable_current:
            detail = {"kind": "modern"}
            if comparison_normalizations:
                detail["comparison_normalization"] = "; ".join(comparison_normalizations)
            return True, detail
        detail = {
            "kind": "modern",
            "reason": "semantic_mismatch",
            "expected_sha256": comparable_current.get("sha256"),
            "observed_sha256": comparable.get("sha256"),
        }
        if comparison_normalizations:
            detail["comparison_normalization"] = "; ".join(comparison_normalizations)
        return False, detail

    try:
        historical = _legacy_semantic_identity(record, spec, phase, seed, binding)
        attestation = record.get("semantic_attestation")
        if attestation is not None:
            if not _valid_legacy_attestation(record):
                raise _legacy_evidence_error("attestation_mismatch", observed=attestation)
            attested = _checked_identity(attestation["semantic_identity"], source="legacy.semantic_attestation")
            if attested != historical:
                raise _legacy_evidence_error(
                    "attestation_mismatch", source="legacy.semantic_attestation",
                    attested_sha256=attested["sha256"], derived_sha256=historical["sha256"],
                )

        comparable_current, normalized_fidelity_contract = _current_identity_for_historical_comparison(
            historical, current_identity
        )
        if historical != comparable_current:
            detail = {
                "kind": "legacy",
                "reason": "semantic_mismatch",
                "expected": comparable_current.get("sha256"),
                "observed": historical.get("sha256"),
            }
            if normalized_fidelity_contract:
                detail["comparison_normalization"] = "historical fidelity_contract absent; compared pre-contract identity"
            return False, detail
        proof_path = _legacy_proof_path(record)
        if proof_path.is_file():
            try:
                proof = json.loads(proof_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise _legacy_evidence_error("legacy_evidence_missing", path=proof_path, error=str(exc)) from exc
            if not isinstance(proof, Mapping) or proof.get("version") != 1:
                raise _legacy_evidence_error("proof_mismatch", path=proof_path, observed=proof)
            proof_identity = _checked_identity(proof.get("semantic_identity"), source="legacy_reuse_proof.semantic_identity")
            expected_record_identity = {key: record.get(key) for key in ("attempt_id", "phase", "seed", "phase_digest", "binding", "generated_configs", "version_path")}
            if proof_identity != historical or proof.get("record_identity") != expected_record_identity:
                raise _legacy_evidence_error("proof_mismatch", path=proof_path, observed=proof, expected_identity=historical)
        elif not dry_run:
            proof = {"version": 1, "semantic_identity": historical, "record_identity": {key: record.get(key) for key in ("attempt_id", "phase", "seed", "phase_digest", "binding", "generated_configs", "version_path")}}
            _atomic_json(proof_path, proof)
        detail = {"kind": "legacy", "migration": "validated" if proof_path.is_file() else "derived"}
        if normalized_fidelity_contract:
            detail["comparison_normalization"] = "historical fidelity_contract absent; compared pre-contract identity"
        return True, detail
    except ValueError as exc:
        # Legacy records have no trustworthy semantic identity of their own.
        # Invalid evidence therefore makes them non-reusable; the caller will
        # retain the record as surplus and create a fresh version.  Modern
        # identity failures are intentionally outside this scope and still
        # raise above.
        return False, {"kind": "legacy", "reason": "legacy_evidence_invalid", "error": str(exc)}


def _topological(phases: tuple[PhaseSpec, ...]) -> list[PhaseSpec]:
    result: list[PhaseSpec] = []; remaining = list(phases)
    done: set[str] = set()
    while remaining:
        ready = next((p for p in remaining if set(p.dependencies) <= done), None)
        if ready is None: raise ValueError(f"Could not topologically order phases; remaining={[p.name for p in remaining]!r}.")
        result.append(ready); done.add(ready.name); remaining.remove(ready)
    return result


def _write_generated(spec: ExperimentSpec, phase: PhaseSpec, seed: int, phase_digest: str, binding: Mapping[str, Any] | None, materialized: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Path]:
    materialized = dict(materialized or _materialize_configs(spec, phase, seed, binding))
    target = spec.output_root / "generated_configs" / f"seed_{seed}" / phase.name / phase_digest
    if phase.stage == "reverse_ablation":
        expected = {"reverse_config": target / "config.yaml"}
        if target.exists():
            hashes_path = target / "config_hashes.json"
            if not expected["reverse_config"].is_file() or not hashes_path.is_file():
                raise ValueError(f"Immutable generated reverse config snapshot is incomplete at {target}.")
            hashes = json.loads(hashes_path.read_text()); expected_hashes = {key: sha256(path) for key, path in expected.items()}
            if hashes != expected_hashes:
                raise ValueError(f"Immutable generated reverse config snapshot was modified at {target}; expected hashes={hashes!r}, actual hashes={expected_hashes!r}.")
            return expected
        target.mkdir(parents=True, exist_ok=False)
        generated = target / "config.yaml"; generated.write_text(yaml.safe_dump(materialized["reverse_config"], sort_keys=False))
        _atomic_json(target / "binding.json", {"status": "dependency_free"})
        _atomic_json(target / "config_hashes.json", {"reverse_config": sha256(generated)})
        return expected
    if target.exists():
        expected = {"data_config": target / "data.yaml", "model_config": target / "model.yaml", "training_config": target / "training.yaml"}
        hashes_path = target / "config_hashes.json"
        if not all(path.is_file() for path in expected.values()) or not hashes_path.is_file():
            raise ValueError(f"Immutable generated config snapshot is incomplete at {target}; existing files={sorted(p.name for p in target.iterdir())!r}.")
        hashes = json.loads(hashes_path.read_text()); expected_hashes = {key: sha256(path) for key, path in expected.items()}
        if hashes != expected_hashes:
            raise ValueError(f"Immutable generated config snapshot was modified at {target}; expected hashes={hashes!r}, actual hashes={expected_hashes!r}.")
        return expected
    target.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for key, filename in (("data_config", "data.yaml"), ("model_config", "model.yaml"), ("training_config", "training.yaml")):
        out = target / filename; out.write_text(yaml.safe_dump(materialized[key], sort_keys=False)); outputs[key] = out
    _atomic_json(target / "binding.json", binding or {"status": "pending"})
    _atomic_json(target / "config_hashes.json", {key: sha256(path) for key, path in outputs.items()})
    return outputs

def _apply_overrides(
    document: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    config_name: str,
    phase_name: str,
    expected_seed: int,
) -> dict[str, Any]:
    """Apply only existing YAML paths, recursively, to one generated config.

    Overrides are deliberately not a permissive deep merge: a typo must fail
    before training rather than silently creating an unused configuration key.
    The target key names the YAML file, while nested keys name existing paths
    inside that file's root payload.  A dotted key is accepted as an explicit
    path shorthand (for example ``classifier.mlp_head.dropout``).

    RNG fields are managed by the experiment seed and cannot be overridden.
    This check runs before path application so an attempted seed override is
    reported as such even when the override path is also misspelled.
    """
    result = copy.deepcopy(dict(document))

    def is_rng_field(key: str) -> bool:
        normalized = key.casefold().replace("-", "_")
        return "seed" in normalized or normalized == "random_state" or normalized.startswith("rng")

    def reject_rng_overrides(values: Mapping[str, Any], path: str) -> None:
        for raw_key, value in values.items():
            if not isinstance(raw_key, str) or not raw_key:
                continue
            segments = raw_key.split(".")
            for index, segment in enumerate(segments):
                segment_path = f"{path}.{'.'.join(segments[:index + 1])}"
                if is_rng_field(segment):
                    raise ValueError(
                        f"Phase {phase_name!r} override {segment_path}={value!r} attempts to change managed RNG/seed field; "
                        f"expected experiment seed {expected_seed!r}."
                    )
            if isinstance(value, Mapping):
                reject_rng_overrides(value, f"{path}.{raw_key}")

    reject_rng_overrides(overrides.get(config_name, {}), f"phase {phase_name}.overrides.{config_name}")

    def assign(mapping: dict[str, Any], values: Mapping[str, Any], path: str) -> None:
        for raw_key, value in values.items():
            if not isinstance(raw_key, str) or not raw_key:
                _fail(path, raw_key, "a non-empty YAML mapping key")
            segments = raw_key.split(".")
            current = mapping
            current_path = path
            for segment in segments[:-1]:
                current_path = f"{current_path}.{segment}"
                if segment not in current:
                    _fail(current_path, None, "an existing YAML mapping path")
                if not isinstance(current[segment], Mapping):
                    _fail(current_path, current[segment], "a YAML mapping while traversing an override path")
                current = current[segment]
            leaf = segments[-1]
            leaf_path = f"{current_path}.{leaf}"
            if leaf not in current:
                _fail(leaf_path, value, "an existing YAML path")
            existing = current[leaf]
            if isinstance(value, Mapping):
                if not isinstance(existing, Mapping):
                    _fail(leaf_path, existing, "a YAML mapping for recursive override")
                nested = copy.deepcopy(dict(existing))
                assign(nested, value, leaf_path)
                current[leaf] = nested
            else:
                current[leaf] = copy.deepcopy(value)

    for config_name_key, config_overrides in overrides.items():
        if config_name_key != config_name:
            continue
        if not isinstance(config_overrides, Mapping):
            _fail(f"phase {phase_name}.overrides.{config_name}", config_overrides, "a recursively nested mapping")
        wrapper = config_name if config_name in result and isinstance(result[config_name], Mapping) else None
        # Both ``training_config: {epochs: ...}`` and an explicit wrapper path
        # are supported, but both still require every leaf to already exist.
        target = result[wrapper] if wrapper else result
        if wrapper and config_name in config_overrides:
            explicit = config_overrides[config_name]
            if not isinstance(explicit, Mapping):
                _fail(f"phase {phase_name}.overrides.{config_name}.{config_name}", explicit, "a recursively nested mapping")
            target = result
            assign(target, config_overrides, f"phase {phase_name}.overrides.{config_name}")
        else:
            assign(target, config_overrides, f"phase {phase_name}.overrides.{config_name}")
    return result


def _validate_generated_invariants(data: Mapping[str, Any], key: str, spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None) -> None:
    payload = data[key] if key in data and isinstance(data[key], Mapping) else data
    classifier = payload.get("classifier", {}) if key == "model_config" else {}
    fraction = classifier.get("ablation_ground_truth_embedding_fraction") if isinstance(classifier, Mapping) else None
    if key == "model_config" and fraction is not None:
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)) or not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(f"Phase {phase.name!r} has invalid active embedding-fidelity fraction={fraction!r}; classifier={classifier!r}.")
        if classifier.get("embedding_source") != "head" or classifier.get("pooling_strategy") != "mean":
            raise ValueError(f"Fidelity phase {phase.name!r} requires head/mean classifier input; classifier={classifier!r}.")
        if phase.stage != "finetune":
            raise ValueError(f"Embedding-fidelity is supported only for finetune phases; phase={phase.name!r}, stage={phase.stage!r}.")
    if key == "training_config" and phase.artifact_profile == "mlp":
        model_payload = _effective_model_payload(phase)
        model_classifier = model_payload.get("classifier", {})
        if isinstance(model_classifier, Mapping) and model_classifier.get("ablation_ground_truth_embedding_fraction") is not None:
            if payload.get("load_mode") != "encoder_and_representation_head" or payload.get("freeze_encoder") is not True:
                raise ValueError(f"Fidelity MLP phase {phase.name!r} requires load_mode='encoder_and_representation_head' and freeze_encoder=true; training_config={payload!r}.")
            if payload.get("embedding_loss_fraction", 0.0) != 0.0 or payload.get("embedding_loss", "none") != "none":
                raise ValueError(f"Fidelity MLP phase {phase.name!r} cannot enable joint embedding loss; training_config={payload!r}.")
    if key == "data_config" and payload.get("splitting_method") != spec.split["method"]:
        raise ValueError(f"Phase {phase.name!r} override changed managed data_config.splitting_method to {payload.get('splitting_method')!r}; expected {spec.split['method']!r}.")
    if key == "data_config" and payload.get("splitting_seed") != seed:
        raise ValueError(f"Phase {phase.name!r} override changed managed data_config.splitting_seed to {payload.get('splitting_seed')!r}; expected experiment seed {seed!r}.")
    if key == "training_config" and payload.get("random_seed") != seed:
        raise ValueError(f"Phase {phase.name!r} override changed managed training_config.random_seed to {payload.get('random_seed')!r}; expected seed {seed!r}.")
    if key == "training_config" and binding and "checkpoint_manifest" in binding and payload.get("cv_checkpoint_manifest") != binding["checkpoint_manifest"]:
        raise ValueError(f"Phase {phase.name!r} override changed managed training_config.cv_checkpoint_manifest to {payload.get('cv_checkpoint_manifest')!r}; expected {binding['checkpoint_manifest']!r}.")
    if key == "training_config" and binding and "checkpoint_manifest" not in binding and payload.get("checkpoint_path") != binding["checkpoint_path"]:
        raise ValueError(f"Phase {phase.name!r} override changed managed training_config.checkpoint_path to {payload.get('checkpoint_path')!r}; expected {binding['checkpoint_path']!r}.")


def _command(spec: ExperimentSpec, phase: PhaseSpec, configs: Mapping[str, Path], binding: Mapping[str, Any] | None, *, model_document: Mapping[str, Any] | None = None) -> list[str]:
    checkpoint_path = str(binding["checkpoint_path"]) if binding and "checkpoint_path" in binding else ""
    replacements = {"{data_config}": str(configs.get("data_config", "")), "{model_config}": str(configs.get("model_config", "")), "{training_config}": str(configs.get("training_config", "")), "{reverse_config}": str(configs.get("reverse_config", "")), "{checkpoint_path}": checkpoint_path}
    if phase.command:
        return [
            value.replace("{data_config}", replacements["{data_config}"])
            .replace("{model_config}", replacements["{model_config}"])
            .replace("{training_config}", replacements["{training_config}"])
            .replace("{reverse_config}", replacements["{reverse_config}"])
            .replace("{checkpoint_path}", replacements["{checkpoint_path}"])
            for value in phase.command
        ]
    if phase.stage == "reverse_ablation":
        return [sys.executable, "-m", "src.training.main", "--stage", "reverse_ablation", "--config", str(configs["reverse_config"])]
    command = [sys.executable, "-m", "src.training.main", "--stage", phase.stage, "--data-config", str(configs["data_config"]), "--model-config", str(configs["model_config"]), "--training-config", str(configs["training_config"])]
    if binding and "checkpoint_manifest" not in binding:
        if model_document is None:
            model_document = yaml.safe_load(Path(configs["model_config"]).read_text())
        mode = _load_mode_for_model_document(model_document, binding=binding)
        command += ["--checkpoint-path", str(binding["checkpoint_path"]), "--load-mode", mode]
    return command


def run_experiment(config: str | Path, dry_run: bool = False, seeds: Iterable[int] | None = None, models: Iterable[str] | None = None, phases: Iterable[str] | None = None) -> dict[str, Any]:
    spec = load_experiment(config); root = spec.output_root
    requested_names = tuple(phases) if phases is not None else (tuple(models) if models is not None else ())
    configured_names = {p.name for p in spec.phases}
    unknown_requested = sorted(set(requested_names) - configured_names)
    if unknown_requested:
        raise ValueError(f"Unknown requested phase(s) {unknown_requested!r}; configured={sorted(configured_names)!r}.")
    manifest_path = root / "experiment_manifest.json"
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
    journal = _Journal(root, persist=not dry_run); manifest = _manifest(root)
    # Dry-run never writes generated configs. Its plan points at the stable
    # paths a real run would use under the output root and includes bodies.
    manifest["metadata"] = copy.deepcopy(dict(spec.metadata))
    manifest["normalization"] = copy.deepcopy(dict(spec.normalization))
    manifest["phase_order"] = [phase.name for phase in spec.phases]
    selected_seeds = tuple(seeds) if seeds is not None else spec.seeds
    manifest["seeds"] = list(selected_seeds)
    if not selected_seeds or any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in selected_seeds):
        raise ValueError(f"Requested experiment seeds must be a non-empty sequence of non-negative integers; received {selected_seeds!r}.")
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError(f"Requested experiment seeds must be unique; received {selected_seeds!r}.")
    journal.event(event="experiment_start", status="started", seeds=list(selected_seeds), split_method=spec.split["method"], seed_semantics="each requested seed is used as both splitting_seed and random_seed")
    model_list = tuple(models) if models is not None else None
    phase_list = tuple(phases) if phases is not None else None
    if phase_list is None and model_list is None:
        selected_names = {p.name for p in spec.phases}
    else:
        selected_names = set(phase_list or ()) | set(model_list or ())
    force_requested = set(model_list or ())
    failures: list[MultipleSeedAttemptFailure] = []
    phase_by_name = {p.name: p for p in spec.phases}
    for name in list(selected_names):
        if name not in phase_by_name:
            raise ValueError(f"Unknown requested phase {name!r}; configured={[p.name for p in spec.phases]!r}.")
        selected_names.update(phase_by_name[name].dependencies)
    for phase in _topological(spec.phases):
        if phase.name not in selected_names: continue
        for seed in selected_seeds:
            parent = None
            if phase.dependencies:
                parent_name = phase.dependencies[0]
                parent = manifest["attempts"].get(f"{seed}:{parent_name}")
                if not parent or parent.get("status") != "completed":
                    # Even an incomplete dependency gets a planning-only
                    # materialization; never print mutable template paths.
                    materialized_pending = _materialize_configs(spec, phase, seed, None)
                    pdigest = _phase_digest(spec, phase, seed, None)
                    configs = _dry_run_config_paths(root, phase, seed, pdigest) if dry_run else {"data_config": Path(phase.data_config), "model_config": Path(phase.model_config), "training_config": Path(phase.training_config)}
                    pending_command = _command(spec, phase, configs, None, model_document=materialized_pending.get("model_config"))
                    pending_event = {"event": "phase_pending", "seed": seed, "phase": phase.name, "status": "pending", "reason": f"upstream {parent_name} is incomplete", "generated_configs": {key: str(path) for key, path in configs.items()}, "materialized_configs": materialized_pending}
                    if dry_run:
                        pending_event.update({"command_preview": pending_command, "command_executable": False})
                    else:
                        pending_event["command"] = pending_command
                    journal.event(**pending_event)
                    continue
                parent_profile = parent.get("artifact_profile", parent.get("phase"))
                if parent_profile == "pretraining_cv":
                    checkpoint_manifest = Path(parent["version_path"]) / "cv" / "cv_checkpoints.json"
                    if not checkpoint_manifest.is_file():
                        raise RuntimeError(f"Completed CV pretraining dependency lacks complete checkpoint manifest: path={checkpoint_manifest}.")
                    binding = {"attempt_id": parent["attempt_id"], "checkpoint_manifest": str(checkpoint_manifest), "checkpoint_manifest_sha256": sha256(checkpoint_manifest)}
                else:
                    checkpoint = Path(parent["version_path"]) / "best_model.ckpt"
                    binding = {"attempt_id": parent["attempt_id"], "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}
            else: binding = None
            materialized = _materialize_configs(spec, phase, seed, binding)
            pdigest = _phase_digest(spec, phase, seed, binding)
            semantic_identity = _semantic_identity(spec, phase, seed, binding, materialized)
            key = f"{seed}:{phase.name}"
            old = manifest["attempts"].get(key)
            # A process can die after Lightning writes a complete version_N but
            # before the manifest publication. Adopt only the one directory
            # whose marker identifies this unresolved attempt and whose full
            # provenance/artifact profile validates.
            if old and old.get("status") != "completed" and old.get("attempt_id"):
                orphan_root = root / f"seed_{seed}_{phase.name}"
                matches=[]
                for candidate in sorted(orphan_root.glob("version_*/")):
                    marker_path = candidate / "experiment_attempt.json"
                    if not marker_path.is_file(): continue
                    try: marker = json.loads(marker_path.read_text())
                    except (OSError, json.JSONDecodeError): continue
                    if marker.get("attempt_id") == old["attempt_id"]:
                        candidate_record = dict(old); candidate_record.update({"status":"completed", "version_path":str(candidate)})
                        if validate_attempt(candidate_record): matches.append(candidate_record)
                if len(matches) == 1:
                    old = matches[0]
                    if not dry_run:
                        manifest["attempts"][key] = old; _atomic_json(manifest_path, manifest)
                    journal.event(event="orphan_adopted", seed=seed, phase=phase.name, attempt_id=old["attempt_id"], version_path=old["version_path"], status="completed", persisted=not dry_run)
                elif len(matches) > 1:
                    raise RuntimeError(f"Ambiguous orphan adoption for {key}: matching complete attempts={[x['version_path'] for x in matches]!r}.")
            reusable = False
            reuse_detail: dict[str, Any] = {"kind": "none"}
            if old and phase.name not in force_requested:
                if not _valid_attempt(old):
                    journal.event(event="phase_reuse_rejected", seed=seed, phase=phase.name, status="planned", reason="invalid_attempt", details={"record": key})
                else:
                    reusable, reuse_detail = _legacy_reuse(old, spec, phase, seed, binding, semantic_identity, dry_run=dry_run)
                    if not reusable:
                        journal.event(event="phase_reuse_rejected", seed=seed, phase=phase.name, status="planned", reason=reuse_detail.get("reason", "semantic_mismatch"), details=reuse_detail)
            elif old and phase.name in force_requested:
                journal.event(event="phase_reuse_rejected", seed=seed, phase=phase.name, status="planned", reason="force", details={"phase": phase.name})
            if reusable:
                if phase.name == "tabpfn_cv":
                    training_document = materialized.get("training_config", {})
                    if not isinstance(training_document, Mapping) or not _ensure_cv_publication(Path(old["version_path"]), training_document):
                        journal.event(event="phase_reuse_rejected", seed=seed, phase=phase.name, status="planned", reason="missing_cv_probability_publication")
                        reusable = False
                    else:
                        journal.event(event="phase_skip", seed=seed, phase=phase.name, phase_digest=pdigest, semantic_identity=semantic_identity["sha256"], attempt_id=old["attempt_id"], status="completed", reuse=reuse_detail, report_refreshed=True)
                        continue
                else:
                    journal.event(event="phase_skip", seed=seed, phase=phase.name, phase_digest=pdigest, semantic_identity=semantic_identity["sha256"], attempt_id=old["attempt_id"], status="completed", reuse=reuse_detail)
                    continue
            if dry_run:
                configs = _dry_run_config_paths(root, phase, seed, pdigest)
                planned_command = _command(spec, phase, configs, binding, model_document=materialized.get("model_config"))
                journal.event(event="phase_dry_run", seed=seed, phase=phase.name, phase_digest=pdigest, status="planned", binding=binding, generated_configs={key: str(path) for key, path in configs.items()}, materialized_configs=materialized, command_preview=planned_command, command_executable=False)
                continue
            if old and old.get("status") == "completed":
                manifest.setdefault("surplus", []).append(old)
            attempt_id = uuid.uuid4().hex
            configs = _write_generated(spec, phase, seed, pdigest, binding, materialized)
            version_root = root / f"seed_{seed}_{phase.name}"
            # Lightning owns version_N allocation.  The marker is written by
            # trainer.py once CSVLogger has allocated the immutable directory.
            attempt_scratch = root / ".runtime" / attempt_id
            attempt_scratch.mkdir(parents=True, exist_ok=False)
            env = os.environ.copy(); env.update({"CUSTOM_LOG_DIR": str(root), "CUSTOM_LOG_NAME": f"seed_{seed}_{phase.name}", "EXPERIMENT_ATTEMPT_ID": attempt_id, "EXPERIMENT_PHASE": phase.name, "EXPERIMENT_PHASE_DIGEST": pdigest, "EXPERIMENT_SEMANTIC_IDENTITY": semantic_identity["sha256"], "TOKEN_ANNOTATION_SCRATCH_DIR": str(attempt_scratch.resolve())})
            if binding and "checkpoint_manifest" not in binding:
                env.update({"EXPERIMENT_UPSTREAM_CHECKPOINT": binding["checkpoint_path"], "EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256": binding["checkpoint_sha256"]})
            command = _command(spec, phase, configs, binding)
            record = {"attempt_id": attempt_id, "seed": seed, "phase": phase.name, "phase_digest": pdigest, "semantic_identity": semantic_identity, "artifact_profile": phase.artifact_profile, "status": "running", "binding": binding, "command": command, "generated_configs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in configs.items()}}
            manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
            start = time.time(); journal.event(event="phase_start", **record)
            try:
                try:
                    completed = run_managed(command, env=env)
                except (InterruptedError, KeyboardInterrupt):
                    # run_managed raises only after verifying the owned process group stopped.
                    try:
                        shutil.rmtree(attempt_scratch)
                    except OSError as cleanup_exc:
                        raise ProcessGroupCleanupError(
                            f"Could not remove verified attempt scratch={attempt_scratch}: {cleanup_exc!r}; scratch retained."
                        ) from cleanup_exc
                    raise
                try:
                    shutil.rmtree(attempt_scratch)
                except OSError as cleanup_exc:
                    raise ProcessGroupCleanupError(
                        f"Could not remove attempt scratch={attempt_scratch} after child returncode={completed.returncode}: "
                        f"{cleanup_exc!r}; scratch retained and scheduling aborted."
                    ) from cleanup_exc
                if completed.returncode != 0: raise subprocess.CalledProcessError(completed.returncode, command)
                candidates = sorted(version_root.glob("version_*/"), key=lambda p: int(p.name.split("_")[1]))
                candidates = [p for p in candidates if (p / "experiment_attempt.json").is_file() and json.loads((p / "experiment_attempt.json").read_text()).get("attempt_id") == attempt_id]
                if not candidates: raise RuntimeError(f"Training completed but no version_N directory with attempt marker {attempt_id!r} exists under {version_root}.")
                version = candidates[-1]
                record.update({"status": "completed", "version_path": str(version), "duration": time.time() - start})
                if (version / "best_model.ckpt").is_file(): record["checkpoint_sha256"] = sha256(version / "best_model.ckpt")
                if not validate_attempt(record):
                    raise RuntimeError(f"Artifact validation failed for completed attempt {attempt_id!r} at {version}; profile={phase.artifact_profile!r}.")
                manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
                journal.event(event="phase_end", seed=seed, phase=phase.name, attempt_id=attempt_id, status="completed", version_path=str(version), duration=record["duration"])
            except ProcessGroupCleanupError as exc:
                record.update({"status": "failed", "duration": time.time() - start, "error": repr(exc), "scratch_retained": str(attempt_scratch)})
                manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
                journal.event(event="phase_failure", seed=seed, phase=phase.name, attempt_id=attempt_id, status="failed", error=repr(exc), duration=record["duration"])
                raise
            except (InterruptedError, KeyboardInterrupt) as exc:
                record.update({"status": "interrupted", "duration": time.time() - start, "error": repr(exc)})
                manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
                journal.event(event="phase_interrupted", seed=seed, phase=phase.name, attempt_id=attempt_id, status="interrupted", error=repr(exc), duration=record["duration"])
                raise
            except Exception as exc:
                record.update({"status": "failed", "duration": time.time() - start, "error": repr(exc)})
                manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
                journal.event(event="phase_failure", seed=seed, phase=phase.name, attempt_id=attempt_id, status="failed", error=repr(exc), duration=record["duration"])
                failures.append(MultipleSeedAttemptFailure(seed=seed, phase=phase.name, exception=exc))
    manifest["audit"].append({"event": "reconciled", "timestamp": time.time(), "seeds": list(selected_seeds), "phases": sorted(selected_names)})
    if not dry_run:
        _atomic_json(manifest_path, manifest)
    if failures:
        raise MultipleSeedExperimentError(manifest_path, failures)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the complete resumable multi-seed pipeline. Each requested seed N is used as both splitting_seed and random_seed.")
    parser.add_argument("--config", required=True); parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int); parser.add_argument("--models", nargs="*"); parser.add_argument("--phases", nargs="*", help="Select phases and dependency closure without forcing completed attempts.")
    args = parser.parse_args(argv); run_experiment(args.config, args.dry_run, args.seeds, args.models, args.phases); return 0

if __name__ == "__main__": raise SystemExit(main())
