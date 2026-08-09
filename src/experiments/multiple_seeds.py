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
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

_ALLOWED_ROOT = {"schema_version", "output_root", "seeds", "split", "phases", "normalization", "ensemble", "metadata"}
_ALLOWED_PHASE = {"name", "stage", "data_config", "model_config", "training_config", "reverse_config", "dependencies", "overrides", "artifact_profile", "command"}
_ALLOWED_SPLIT = {"method"}
_ALLOWED_NORMALIZATION = {"threshold", "molecule_pooling", "threshold_strategy", "fbeta_beta"}
_ALLOWED_ENSEMBLE = {"members", "combination", "selection", "metric", "allow_singletons", "tie_breakers"}
_ALLOWED_SELECTION = {"scope", "split", "metric", "direction"}
_ALLOWED_TIE_BREAKERS = {"fewer_members", "configured_subset_order"}
# Profiles whose prediction schemas are normalized by the independent
# analysis pipeline. ``default`` is retained as the generic canonical schema
# profile for custom predictive phases.
_SUPPORTED_PREDICTIVE_PROFILES = {"default", "mlp", "tabpfn", "xgboost", "reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}
_CONFIG_NAMES = ("data_config", "model_config", "training_config", "reverse_config")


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


_FIDELITY_CLASSIFIERS = ("mlp", "tabpfn", "xgboost")
_FIDELITY_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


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


def _validate_embedding_fidelity_metadata(phases: tuple[Any, ...], metadata: Mapping[str, Any]) -> None:
    fidelity = metadata.get("embedding_fidelity")
    if fidelity is None:
        return
    if not isinstance(fidelity, Mapping):
        _fail("metadata.embedding_fidelity", fidelity, "a mapping")
    entries = fidelity.get("phases")
    if not isinstance(entries, list) or len(entries) != 15:
        _fail("metadata.embedding_fidelity.phases", entries, "exactly 15 conditions (3 classifiers x 5 fractions)")
    by_name = {phase.name: phase for phase in phases}
    seen_names: set[str] = set()
    observed: set[tuple[str, float]] = set()
    for index, entry in enumerate(entries):
        path = f"metadata.embedding_fidelity.phases[{index}]"
        if not isinstance(entry, Mapping):
            _fail(path, entry, "a mapping with phase, classifier, and fraction")
        if set(entry) != {"phase", "classifier", "fraction"}:
            _fail(path, entry, "exactly phase, classifier, and fraction keys")
        name = entry["phase"]
        classifier = entry["classifier"]
        fraction = entry["fraction"]
        if not isinstance(name, str) or not name or name in seen_names:
            _fail(f"{path}.phase", name, "a unique configured phase name")
        if classifier not in _FIDELITY_CLASSIFIERS:
            _fail(f"{path}.classifier", classifier, f"one of {_FIDELITY_CLASSIFIERS!r}")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)) or float(fraction) not in _FIDELITY_FRACTIONS:
            _fail(f"{path}.fraction", fraction, f"one of {_FIDELITY_FRACTIONS!r}")
        if name not in by_name:
            _fail(f"{path}.phase", name, f"a configured phase; configured={sorted(by_name)!r}")
        pair = (str(classifier), float(fraction))
        if pair in observed:
            _fail(path, entry, f"a unique classifier/fraction condition; duplicate={pair!r}")
        observed.add(pair)
        seen_names.add(name)
        phase = by_name[name]
        if phase.artifact_profile != classifier:
            _fail(f"{path}.classifier", classifier, f"phase {name!r} artifact_profile={phase.artifact_profile!r}")
        payload = _effective_model_payload(phase)
        classifier_payload = payload.get("classifier")
        if not isinstance(classifier_payload, Mapping):
            _fail(f"{path}.phase", name, f"model config with classifier mapping; payload={payload!r}")
        actual_type = classifier_payload.get("classifier_type")
        if actual_type != classifier:
            _fail(f"{path}.classifier", classifier, f"model config classifier_type={actual_type!r} for phase {name!r}")
        actual_fraction = classifier_payload.get("ablation_ground_truth_embedding_fraction")
        if isinstance(actual_fraction, bool) or not isinstance(actual_fraction, (int, float)) or float(actual_fraction) != float(fraction):
            _fail(f"{path}.fraction", fraction, f"phase {name!r} model config fraction={actual_fraction!r}")
    expected = {(classifier, fraction) for classifier in _FIDELITY_CLASSIFIERS for fraction in _FIDELITY_FRACTIONS}
    if observed != expected:
        _fail("metadata.embedding_fidelity.phases", entries, f"exact condition matrix={sorted(expected)!r}; observed={sorted(observed)!r}")


@dataclass(frozen=True)
class ExperimentSpec:
    schema_version: int
    output_root: Path
    seeds: tuple[int, ...]
    split: Mapping[str, Any]
    phases: tuple[PhaseSpec, ...]
    normalization: Mapping[str, Any]
    ensemble: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], source: Path | None = None) -> "ExperimentSpec":
        _keys(raw, _ALLOWED_ROOT, "root")
        for key in ("schema_version", "output_root", "seeds", "split", "phases", "ensemble"):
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
        if split.get("method") != "bitbirch_stratified":
            _fail("split.method", split.get("method"), "'bitbirch_stratified'")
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
            strategy = normalization.get("threshold_strategy", "validation_fbeta")
            if strategy != "validation_fbeta": _fail("normalization.threshold_strategy", strategy, "'validation_fbeta'")
            if "fbeta_beta" in normalization:
                beta = normalization["fbeta_beta"]
                if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(float(beta)) or float(beta) != 1.0:
                    _fail("normalization.fbeta_beta", beta, "exactly 1.0 (validation_macro_f1_v1)")
        ensemble = raw["ensemble"]
        if not isinstance(ensemble, Mapping): _fail("ensemble", ensemble, "a mapping")
        _keys(ensemble, _ALLOWED_ENSEMBLE, "ensemble")
        if ensemble.get("combination", "unweighted_mean") != "unweighted_mean": _fail("ensemble.combination", ensemble.get("combination"), "'unweighted_mean'")
        selection = ensemble.get("selection", {})
        if not isinstance(selection, Mapping): _fail("ensemble.selection", selection, "a mapping")
        _keys(selection, _ALLOWED_SELECTION, "ensemble.selection")
        if selection.get("scope", "global") != "global": _fail("ensemble.selection.scope", selection.get("scope"), "'global'")
        if selection.get("split", "validation") != "validation": _fail("ensemble.selection.split", selection.get("split"), "'validation'")
        if selection.get("metric", "f1") != "f1": _fail("ensemble.selection.metric", selection.get("metric"), "'f1'")
        members = ensemble.get("members")
        if not isinstance(members, list) or not members or any(not isinstance(x, str) for x in members): _fail("ensemble.members", members, "a non-empty list of phase names")
        if len(set(members)) != len(members): _fail("ensemble.members", members, "unique phase names")
        unknown_members = sorted(set(members) - set(names))
        if unknown_members: _fail("ensemble.members", unknown_members, "configured phase names")
        for member in members:
            phase = phases[names.index(member)]
            if phase.artifact_profile == "pretraining":
                _fail(
                    f"ensemble.members[{members.index(member)}]",
                    member,
                    "a predictive phase; artifact_profile='pretraining' is not predictive",
                )
            if phase.artifact_profile not in _SUPPORTED_PREDICTIVE_PROFILES:
                _fail(
                    f"phases[{names.index(member)}].artifact_profile",
                    phase.artifact_profile,
                    f"a supported predictive profile; allowed={sorted(_SUPPORTED_PREDICTIVE_PROFILES)!r}",
                )
        tie_breakers = ensemble.get("tie_breakers", [])
        if not isinstance(tie_breakers, list) or any(not isinstance(x, str) for x in tie_breakers):
            _fail("ensemble.tie_breakers", tie_breakers, f"a list containing only {_ALLOWED_TIE_BREAKERS!r}")
        unknown_tie_breakers = sorted(set(tie_breakers) - _ALLOWED_TIE_BREAKERS)
        if unknown_tie_breakers:
            _fail("ensemble.tie_breakers", unknown_tie_breakers, f"a list containing only {_ALLOWED_TIE_BREAKERS!r}")
        # Relative roots follow the process working directory, matching the
        # existing training CLI contract.
        output = Path(str(raw["output_root"]))
        metadata = dict(raw.get("metadata", {}))
        _validate_embedding_fidelity_metadata(phases, metadata)
        return cls(version, output, seed_tuple, dict(split), phases, dict(normalization), dict(ensemble), metadata)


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
    def __init__(self, root: Path):
        self.root = root; self.path = root / "journal.jsonl"
        root.mkdir(parents=True, exist_ok=True)
    def event(self, **event: Any) -> None:
        event = {"timestamp": time.time(), **event}
        line = json.dumps(event, sort_keys=True)
        print(line, flush=True)
        with self.path.open("a") as fh:
            fh.write(line + "\n"); fh.flush(); os.fsync(fh.fileno())


def _phase_digest(spec: ExperimentSpec, phase: PhaseSpec, seed: int, binding: Mapping[str, Any] | None) -> str:
    files = {}
    config_keys = ("reverse_config",) if phase.stage == "reverse_ablation" else ("data_config", "model_config", "training_config")
    for key in config_keys:
        path = Path(getattr(phase, key))
        files[key] = {"path": str(path), "sha256": sha256(path) if path.is_file() else None}
    return digest({"phase": phase.name, "stage": phase.stage, "seed": seed, "split": spec.split, "files": files, "overrides": phase.overrides, "command": phase.command, "artifact_profile": phase.artifact_profile, "binding": binding})


def _manifest(root: Path) -> dict[str, Any]:
    path = root / "experiment_manifest.json"
    if not path.exists(): return {"schema_version": 1, "attempts": {}, "audit": [], "surplus": []}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not isinstance(raw.get("attempts"), dict): raise ValueError(f"Malformed manifest {path}: expected object with attempts mapping, got {raw!r}.")
    return raw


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
    binding = record.get("binding")
    if binding:
        checkpoint = Path(str(binding["checkpoint_path"]))
        if not checkpoint.is_file(): return False
        try:
            if sha256(checkpoint) != binding["checkpoint_sha256"]: return False
        except OSError: return False
    profile = record.get("artifact_profile", record.get("phase"))
    if profile in {"pretraining", "mlp"} and not (version / "best_model.ckpt").is_file(): return False
    if profile in {"tabpfn", "xgboost"} and not any(version.glob("*predictions*")):
        return False
    if profile in {"reverse_mlp", "reverse_tabpfn", "reverse_xgboost"}:
        if not (version / "reverse_ablation_provenance.json").is_file(): return False
        if not (version / "predictions.parquet").is_file(): return False
        if profile == "reverse_mlp" and not (version / "mlp_classifier.pt").is_file(): return False
    return True


def _valid_attempt(record: Mapping[str, Any]) -> bool:
    return validate_attempt(record)


def _topological(phases: tuple[PhaseSpec, ...]) -> list[PhaseSpec]:
    result: list[PhaseSpec] = []; remaining = list(phases)
    done: set[str] = set()
    while remaining:
        ready = next((p for p in remaining if set(p.dependencies) <= done), None)
        if ready is None: raise ValueError(f"Could not topologically order phases; remaining={[p.name for p in remaining]!r}.")
        result.append(ready); done.add(ready.name); remaining.remove(ready)
    return result


def _write_generated(spec: ExperimentSpec, phase: PhaseSpec, seed: int, phase_digest: str, binding: Mapping[str, Any] | None) -> dict[str, Path]:
    target = spec.output_root / "generated_configs" / f"seed_{seed}" / phase.name / phase_digest
    if phase.stage == "reverse_ablation":
        if binding is not None:
            raise ValueError(f"Reverse-ablation phase {phase.name!r} cannot receive dependency binding {binding!r}.")
        expected = {"reverse_config": target / "config.yaml"}
        if target.exists():
            hashes_path = target / "config_hashes.json"
            if not expected["reverse_config"].is_file() or not hashes_path.is_file():
                raise ValueError(f"Immutable generated reverse config snapshot is incomplete at {target}.")
            hashes = json.loads(hashes_path.read_text())
            expected_hashes = {key: sha256(path) for key, path in expected.items()}
            if hashes != expected_hashes:
                raise ValueError(f"Immutable generated reverse config snapshot was modified at {target}; expected hashes={hashes!r}, actual hashes={expected_hashes!r}.")
            return expected
        target.mkdir(parents=True, exist_ok=False)
        if phase.reverse_config is None:
            raise ValueError(f"Reverse-ablation phase {phase.name!r} is missing reverse_config after schema validation.")
        source = Path(phase.reverse_config)
        raw = yaml.safe_load(source.read_text())
        if not isinstance(raw, Mapping) or not isinstance(raw.get("reverse_ablation_config"), Mapping):
            raise ValueError(f"Reverse config source {source} must contain a reverse_ablation_config mapping, got {raw!r}.")
        payload = copy.deepcopy(dict(raw["reverse_ablation_config"]))
        data_payload = payload.get("data_config")
        training_payload = payload.get("training_config")
        classifier_payload = payload.get("classifier")
        if not isinstance(data_payload, Mapping) or not isinstance(training_payload, Mapping) or not isinstance(classifier_payload, Mapping):
            raise ValueError(f"Reverse config source {source} must contain data_config, classifier, and training_config mappings; got keys={sorted(payload)!r}.")
        payload["data_config"] = dict(data_payload); payload["data_config"]["splitting_method"] = spec.split["method"]; payload["data_config"]["splitting_seed"] = seed
        payload["training_config"] = dict(training_payload); payload["training_config"]["random_seed"] = seed
        classifier = dict(classifier_payload); classifier_type = classifier.get("classifier_type")
        if classifier_type == "xgboost":
            params = dict(classifier.get("xgboost_params", {})); params["random_state"] = seed; classifier["xgboost_params"] = params
        elif classifier_type == "tabpfn":
            classifier["ensemble_seed"] = seed
        payload["classifier"] = classifier
        payload["output_dir"] = str(spec.output_root)
        generated = target / "config.yaml"; generated.write_text(yaml.safe_dump({"reverse_ablation_config": payload}, sort_keys=False))
        _atomic_json(target / "binding.json", {"status": "dependency_free"})
        _atomic_json(target / "config_hashes.json", {"reverse_config": sha256(generated)})
        return expected
    if target.exists():
        expected = {"data_config": target / "data.yaml", "model_config": target / "model.yaml", "training_config": target / "training.yaml"}
        hashes_path = target / "config_hashes.json"
        if not all(path.is_file() for path in expected.values()) or not hashes_path.is_file():
            raise ValueError(f"Immutable generated config snapshot is incomplete at {target}; existing files={sorted(p.name for p in target.iterdir())!r}.")
        hashes = json.loads(hashes_path.read_text())
        expected_hashes = {key: sha256(path) for key, path in expected.items()}
        if hashes != expected_hashes:
            raise ValueError(f"Immutable generated config snapshot was modified at {target}; expected hashes={hashes!r}, actual hashes={expected_hashes!r}.")
        return expected
    target.mkdir(parents=True, exist_ok=False)
    outputs: dict[str, Path] = {}
    for key, filename in (("data_config", "data.yaml"), ("model_config", "model.yaml"), ("training_config", "training.yaml")):
        source = Path(getattr(phase, key)); data = yaml.safe_load(source.read_text())
        if not isinstance(data, Mapping): raise ValueError(f"Generated config source {source} must contain a mapping, got {data!r}.")
        if key == "data_config":
            wrapper = "data_config" if "data_config" in data else None
            payload = dict(data[wrapper] if wrapper else data)
            payload["splitting_method"] = spec.split["method"]
            # The requested experiment seed controls both partitioning and
            # model/training randomness for this complete pipeline run.
            payload["splitting_seed"] = seed
            data = {wrapper: payload} if wrapper else payload
        if key == "model_config":
            wrapper = "model_config" if "model_config" in data else None
            payload = dict(data[wrapper] if wrapper else data)
            if phase.dependencies:
                parent = next((candidate for candidate in spec.phases if candidate.name == phase.dependencies[0]), None)
                if parent is not None:
                    parent_raw = yaml.safe_load(Path(parent.model_config).read_text())
                    parent_payload = parent_raw["model_config"] if isinstance(parent_raw, Mapping) and "model_config" in parent_raw else parent_raw
                    parent_arch = parent_payload.get("architecture") if isinstance(parent_payload, Mapping) else None
                    if isinstance(parent_arch, Mapping) and "encoder_architecture" in payload:
                        payload["encoder_architecture"] = dict(parent_arch)
            # The experiment seed controls every model-level source of
            # stochasticity, including classifiers in root phases that do not
            # inherit a checkpoint from another phase.
            classifier = payload.get("classifier")
            if isinstance(classifier, Mapping):
                classifier = dict(classifier)
                if classifier.get("classifier_type") == "xgboost":
                    params = dict(classifier.get("xgboost_params", {})); params["random_state"] = seed; classifier["xgboost_params"] = params
                if classifier.get("classifier_type") == "tabpfn":
                    # TabPFN reads this from ClassifierConfig itself (not a
                    # backend-specific params mapping).
                    classifier["ensemble_seed"] = seed
                payload["classifier"] = classifier
            data = {wrapper: payload} if wrapper else payload
        if key == "training_config":
            wrapper = "training_config" if "training_config" in data else None
            payload = dict(data[wrapper] if wrapper else data)
            payload["random_seed"] = seed
            if binding:
                payload["checkpoint_path"] = binding["checkpoint_path"]
                payload["checkpoint_sha256"] = binding["checkpoint_sha256"]
            classifier_payload = None
            model_document = yaml.safe_load(Path(phase.model_config).read_text()) if phase.model_config else None
            if isinstance(model_document, Mapping):
                model_payload = model_document.get("model_config", model_document)
                if isinstance(model_payload, Mapping):
                    candidate = model_payload.get("classifier")
                    if isinstance(candidate, Mapping):
                        classifier_payload = candidate
            embedding_source = classifier_payload.get("embedding_source", "encoder") if classifier_payload else "encoder"
            if embedding_source in ("head", "last_hidden_layer"):
                payload["load_mode"] = "encoder_and_representation_head"
            elif binding or phase.dependencies:
                payload["load_mode"] = "encoder_only"
            data = {wrapper: payload} if wrapper else payload
        if phase.overrides:
            data = _apply_overrides(
                data,
                phase.overrides,
                config_name=key,
                phase_name=phase.name,
                expected_seed=seed,
            )
        _validate_generated_invariants(data, key, spec, phase, seed, binding)
        out = target / filename; out.write_text(yaml.safe_dump(data, sort_keys=False)); outputs[key] = out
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
    fidelity_conditions = {
        str(item["phase"]): item
        for item in (spec.metadata.get("embedding_fidelity", {}).get("phases", []) if isinstance(spec.metadata.get("embedding_fidelity"), Mapping) else [])
        if isinstance(item, Mapping) and "phase" in item
    }
    fidelity_names = set(fidelity_conditions)
    if phase.name in fidelity_names and key == "data_config":
        annotations = payload.get("annotations_to_generate", [])
        if not isinstance(annotations, list) or "all_classes" not in annotations or "chemberta-v3" not in annotations:
            raise ValueError(
                f"Fidelity phase {phase.name!r} requires data annotations ['all_classes', 'chemberta-v3']; "
                f"got annotations_to_generate={annotations!r}."
            )
    if phase.name in fidelity_names and key == "model_config":
        condition = fidelity_conditions[phase.name]
        classifier = payload.get("classifier", {})
        fraction = classifier.get("ablation_ground_truth_embedding_fraction") if isinstance(classifier, Mapping) else None
        expected_fraction = condition["fraction"]
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or float(fraction) != float(expected_fraction):
            raise ValueError(
                f"Fidelity phase {phase.name!r} model fraction mismatch: expected metadata fraction={expected_fraction!r}, "
                f"got classifier.ablation_ground_truth_embedding_fraction={fraction!r}; model payload={payload!r}."
            )
        if classifier.get("classifier_type") != condition["classifier"]:
            raise ValueError(
                f"Fidelity phase {phase.name!r} classifier mismatch: expected metadata classifier={condition['classifier']!r}, "
                f"got classifier_type={classifier.get('classifier_type')!r}; classifier={classifier!r}."
            )
        if classifier.get("embedding_source") != "head" or classifier.get("pooling_strategy") != "mean":
            raise ValueError(f"Fidelity phase {phase.name!r} requires head/mean classifier input; classifier={classifier!r}.")
    if phase.name in fidelity_names and key == "training_config" and phase.artifact_profile == "mlp":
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
    if key == "training_config" and binding and payload.get("checkpoint_path") != binding["checkpoint_path"]:
        raise ValueError(f"Phase {phase.name!r} override changed managed training_config.checkpoint_path to {payload.get('checkpoint_path')!r}; expected {binding['checkpoint_path']!r}.")


def _command(spec: ExperimentSpec, phase: PhaseSpec, configs: Mapping[str, Path], binding: Mapping[str, Any] | None) -> list[str]:
    replacements = {"{data_config}": str(configs.get("data_config", "")), "{model_config}": str(configs.get("model_config", "")), "{training_config}": str(configs.get("training_config", "")), "{reverse_config}": str(configs.get("reverse_config", "")), "{checkpoint_path}": str(binding["checkpoint_path"]) if binding else ""}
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
    if binding:
        model_document = yaml.safe_load(Path(configs["model_config"]).read_text())
        model_payload = model_document.get("model_config", model_document) if isinstance(model_document, Mapping) else {}
        classifier = model_payload.get("classifier", {}) if isinstance(model_payload, Mapping) else {}
        source = classifier.get("embedding_source", "encoder") if isinstance(classifier, Mapping) else "encoder"
        mode = "encoder_and_representation_head" if source in ("head", "last_hidden_layer") else "encoder_only"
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
    root.mkdir(parents=True, exist_ok=True); journal = _Journal(root); manifest = _manifest(root)
    # Persist the exact ensemble order and tie policy beside artifacts so the
    # independent analysis phase never has to rediscover methods lexically.
    manifest["ensemble"] = copy.deepcopy(dict(spec.ensemble))
    manifest["metadata"] = copy.deepcopy(dict(spec.metadata))
    manifest["phase_order"] = [phase.name for phase in spec.phases]
    selected_seeds = tuple(seeds) if seeds is not None else spec.seeds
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
                    # Dry-run still materializes the exact seed-specific configs;
                    # the printed command must never point at a mutable template.
                    pdigest = _phase_digest(spec, phase, seed, None)
                    if dry_run:
                        configs = _write_generated(spec, phase, seed, pdigest, None)
                    else:
                        configs = {"data_config": Path(phase.data_config), "model_config": Path(phase.model_config), "training_config": Path(phase.training_config)}
                    pending_command = _command(spec, phase, configs, None)
                    journal.event(event="phase_pending", seed=seed, phase=phase.name, status="pending", reason=f"upstream {parent_name} is incomplete", command=pending_command)
                    continue
                checkpoint = Path(parent["version_path"]) / "best_model.ckpt"
                binding = {"attempt_id": parent["attempt_id"], "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}
            else: binding = None
            pdigest = _phase_digest(spec, phase, seed, binding)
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
                    old = matches[0]; manifest["attempts"][key] = old; _atomic_json(manifest_path, manifest)
                    journal.event(event="orphan_adopted", seed=seed, phase=phase.name, attempt_id=old["attempt_id"], version_path=old["version_path"], status="completed")
                elif len(matches) > 1:
                    raise RuntimeError(f"Ambiguous orphan adoption for {key}: matching complete attempts={[x['version_path'] for x in matches]!r}.")
            if old and old.get("phase_digest") == pdigest and _valid_attempt(old) and phase.name not in force_requested:
                journal.event(event="phase_skip", seed=seed, phase=phase.name, phase_digest=pdigest, attempt_id=old["attempt_id"], status="completed")
                continue
            if dry_run:
                configs = _write_generated(spec, phase, seed, pdigest, binding)
                planned_command = _command(spec, phase, configs, binding)
                journal.event(event="phase_dry_run", seed=seed, phase=phase.name, phase_digest=pdigest, status="planned", binding=binding, generated_configs={key: str(path) for key, path in configs.items()}, command=planned_command)
                continue
            if old and old.get("status") == "completed":
                manifest.setdefault("surplus", []).append(old)
            attempt_id = uuid.uuid4().hex
            configs = _write_generated(spec, phase, seed, pdigest, binding)
            version_root = root / f"seed_{seed}_{phase.name}"
            # Lightning owns version_N allocation.  The marker is written by
            # trainer.py once CSVLogger has allocated the immutable directory.
            env = os.environ.copy(); env.update({"CUSTOM_LOG_DIR": str(root), "CUSTOM_LOG_NAME": f"seed_{seed}_{phase.name}", "EXPERIMENT_ATTEMPT_ID": attempt_id, "EXPERIMENT_PHASE": phase.name, "EXPERIMENT_PHASE_DIGEST": pdigest})
            if binding:
                env.update({"EXPERIMENT_UPSTREAM_CHECKPOINT": binding["checkpoint_path"], "EXPERIMENT_UPSTREAM_CHECKPOINT_SHA256": binding["checkpoint_sha256"]})
            command = _command(spec, phase, configs, binding)
            record = {"attempt_id": attempt_id, "seed": seed, "phase": phase.name, "phase_digest": pdigest, "artifact_profile": phase.artifact_profile, "status": "running", "binding": binding, "command": command, "generated_configs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in configs.items()}}
            manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
            start = time.time(); journal.event(event="phase_start", **record)
            try:
                completed = subprocess.run(command, env=env, check=False)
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
            except Exception as exc:
                record.update({"status": "failed", "duration": time.time() - start, "error": repr(exc)})
                manifest["attempts"][key] = record; _atomic_json(manifest_path, manifest)
                journal.event(event="phase_failure", seed=seed, phase=phase.name, attempt_id=attempt_id, status="failed", error=repr(exc), duration=record["duration"])
                raise
    manifest["audit"].append({"event": "reconciled", "timestamp": time.time(), "seeds": list(selected_seeds), "phases": sorted(selected_names)})
    _atomic_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the complete resumable multi-seed pipeline. Each requested seed N is used as both splitting_seed and random_seed.")
    parser.add_argument("--config", required=True); parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int); parser.add_argument("--models", nargs="*"); parser.add_argument("--phases", nargs="*", help="Select phases and dependency closure without forcing completed attempts.")
    args = parser.parse_args(argv); run_experiment(args.config, args.dry_run, args.seeds, args.models, args.phases); return 0

if __name__ == "__main__": raise SystemExit(main())
