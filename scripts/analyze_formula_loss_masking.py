#!/usr/bin/env python
"""Compare the current masked and unmasked formula-loss multi-seed runs."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.experiments.multiple_seeds import load_experiment, sha256


def _error(message: str) -> ValueError:
    return ValueError(f"Formula-loss masking analysis failed: {message}")


def _require_mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _error(f"{location} must be a mapping; observed type={type(value).__name__}, value={value!r}.")
    return value


def _finite_number(value: Any, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise _error(f"{location} must be a finite number; observed {value!r}.")
    return float(value)


def _sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        raise _error(f"sample SD requires at least two values; observed {len(values)}.")
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _role_metadata(spec: Any) -> tuple[str, str, int]:
    metadata = _require_mapping(spec.metadata, "metadata")
    details = _require_mapping(metadata.get("formula_loss_masking"), "metadata.formula_loss_masking")
    masked = details.get("masked_phase")
    unmasked = details.get("unmasked_phase")
    requested = details.get("requested_class_count")
    if not isinstance(masked, str) or not masked:
        raise _error(f"metadata.formula_loss_masking.masked_phase must be a non-empty string; observed {masked!r}.")
    if not isinstance(unmasked, str) or not unmasked:
        raise _error(f"metadata.formula_loss_masking.unmasked_phase must be a non-empty string; observed {unmasked!r}.")
    if masked == unmasked:
        raise _error(f"masked and unmasked phases must differ; both were {masked!r}.")
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise _error(f"metadata.formula_loss_masking.requested_class_count must be a positive integer; observed {requested!r}.")
    configured = {phase.name for phase in spec.phases}
    for role, phase in (("masked", masked), ("unmasked", unmasked)):
        if phase not in configured:
            raise _error(f"{role} phase {phase!r} is not configured; configured={sorted(configured)!r}.")
    return masked, unmasked, requested


def _resolved_mask(record: Mapping[str, Any], seed: int, phase: str, expected: bool) -> None:
    generated = _require_mapping(record.get("generated_configs"), f"manifest attempt {seed}:{phase}.generated_configs")
    training_record = _require_mapping(generated.get("training_config"), f"manifest attempt {seed}:{phase}.generated_configs.training_config")
    training_path_value = training_record.get("path")
    if not isinstance(training_path_value, str) or not training_path_value:
        raise _error(f"manifest attempt {seed}:{phase} has no generated training config path; record={training_record!r}.")
    training_path = Path(training_path_value)
    if not training_path.is_file():
        raise _error(f"generated training config for seed={seed}, phase={phase} does not exist: {training_path}.")
    recorded_hash = training_record.get("sha256")
    if not isinstance(recorded_hash, str) or not recorded_hash:
        raise _error(f"generated training config for seed={seed}, phase={phase} has no recorded sha256.")
    actual_hash = sha256(training_path)
    if actual_hash != recorded_hash:
        raise _error(f"generated training config changed for seed={seed}, phase={phase}: manifest sha256={recorded_hash!r}, actual={actual_hash!r}.")
    document = _require_mapping(yaml.safe_load(training_path.read_text()), str(training_path))
    payload = _require_mapping(document.get("training_config"), f"{training_path}.training_config")
    value = payload.get("use_formula_to_mask_loss")
    if type(value) is not bool:
        raise _error(f"resolved {training_path} must declare boolean use_formula_to_mask_loss; observed {value!r}.")
    if value is not expected:
        raise _error(f"resolved training config mismatch for seed={seed}, phase={phase}: expected use_formula_to_mask_loss={expected}, observed {value}.")


def _load_metrics(record: Mapping[str, Any], seed: int, phase: str) -> tuple[dict[str, float], float]:
    version_value = record.get("version_path")
    if record.get("status") != "completed" or not isinstance(version_value, str) or not version_value:
        raise _error(f"manifest attempt {seed}:{phase} is not completed with a version_path; record={record!r}.")
    version = Path(version_value)
    per_class_path = version / "per_class_metrics.json"
    aggregate_path = version / "aggregate_metrics.json"
    if not per_class_path.is_file() or not aggregate_path.is_file():
        raise _error(f"attempt {seed}:{phase} must contain canonical per_class_metrics.json and aggregate_metrics.json; version={version}.")
    per_class_document = _require_mapping(json.loads(per_class_path.read_text()), str(per_class_path))
    aggregate_document = _require_mapping(json.loads(aggregate_path.read_text()), str(aggregate_path))
    aggregate_per_class = _require_mapping(aggregate_document.get("per_class"), f"{aggregate_path}.per_class")
    if set(per_class_document) != set(aggregate_per_class):
        raise _error(f"class sets differ within seed={seed}, phase={phase}: per_class={sorted(per_class_document)!r}, aggregate={sorted(aggregate_per_class)!r}.")
    values: dict[str, float] = {}
    for class_name, class_metrics in per_class_document.items():
        if not isinstance(class_name, str) or not class_name:
            raise _error(f"invalid class name in {per_class_path}: {class_name!r}.")
        test_metrics = _require_mapping(_require_mapping(class_metrics, f"{per_class_path}[{class_name!r}]").get("test"), f"{per_class_path}[{class_name!r}].test")
        aggregate_test = _require_mapping(_require_mapping(aggregate_per_class[class_name], f"{aggregate_path}.per_class[{class_name!r}]").get("test"), f"{aggregate_path}.per_class[{class_name!r}].test")
        value = _finite_number(test_metrics.get("f1"), f"{per_class_path}[{class_name!r}].test.f1")
        aggregate_value = _finite_number(aggregate_test.get("f1"), f"{aggregate_path}.per_class[{class_name!r}].test.f1")
        if not math.isclose(value, aggregate_value, rel_tol=1e-12, abs_tol=1e-12):
            raise _error(f"per-class test F1 differs between canonical files for seed={seed}, phase={phase}, class={class_name!r}: {value} vs {aggregate_value}.")
        values[class_name] = value
    calculated_macro = sum(values.values()) / len(values)
    if "macro" in aggregate_document:
        macro = _require_mapping(aggregate_document["macro"], f"{aggregate_path}.macro")
        macro_test = _require_mapping(macro.get("test"), f"{aggregate_path}.macro.test")
        aggregate_macro = _finite_number(macro_test.get("f1"), f"{aggregate_path}.macro.test.f1")
        if not math.isclose(calculated_macro, aggregate_macro, rel_tol=1e-9, abs_tol=1e-12):
            raise _error(f"aggregate macro test F1 is not the unweighted per-class mean for seed={seed}, phase={phase}: calculated={calculated_macro}, artifact={aggregate_macro}.")
    return values, calculated_macro


def _manifest_attempt(root: Path, manifest: Mapping[str, Any], seed: int, phase: str) -> Mapping[str, Any]:
    attempts = _require_mapping(manifest.get("attempts"), f"{root / 'experiment_manifest.json'}.attempts")
    key = f"{seed}:{phase}"
    return _require_mapping(attempts.get(key), f"manifest attempt {key}")


def _winner(masked_wins: int, unmasked_wins: int) -> str:
    if masked_wins > unmasked_wins:
        return "masked"
    if unmasked_wins > masked_wins:
        return "unmasked"
    return "tie"


def _report(result: Mapping[str, Any]) -> str:
    macro = result["macro_test_f1"]
    delta = result["paired_delta_masked_minus_unmasked"]
    wins = result["wins"]
    lines = [
        "# Formula-based loss masking comparison",
        "",
        f"Observed {result['observed_class_count']} shared classes across {len(result['seeds'])} seeds ({result['comparison_count']} seed-class comparisons); requested class count was {result['requested_class_count']}.",
        "",
        "## Macro test F1",
        "",
        "| Method | Mean | Sample SD |",
        "|---|---:|---:|",
        f"| Masked | {macro['masked']['mean']:.6f} | {macro['masked']['sample_sd']:.6f} |",
        f"| Unmasked | {macro['unmasked']['mean']:.6f} | {macro['unmasked']['sample_sd']:.6f} |",
        "",
        f"Paired delta (masked - unmasked): mean **{delta['mean']:.6f}**, sample SD **{delta['sample_sd']:.6f}**.",
        "",
        "## Seed-class wins",
        "",
        f"Masked wins: **{wins['global']['masked_wins']}**; unmasked wins: **{wins['global']['unmasked_wins']}**; ties: **{wins['global']['ties']}**. Overall winner by wins: **{wins['global']['overall_winner']}**.",
        "",
        "| Class | Masked wins | Unmasked wins | Ties |",
        "|---|---:|---:|---:|",
    ]
    for class_name, counts in wins["per_class"].items():
        lines.append(f"| {class_name} | {counts['masked_wins']} | {counts['unmasked_wins']} | {counts['ties']} |")
    lines.extend([
        "",
        "Classes masked won across all seeds: " + (", ".join(wins["consistent_across_all_seeds"]["masked"]) or "none") + ".",
        "Classes unmasked won across all seeds: " + (", ".join(wins["consistent_across_all_seeds"]["unmasked"]) or "none") + ".",
    ])
    return "\n".join(lines) + "\n"


def analyze(config_path: Path, output_dir: Path) -> dict[str, Any]:
    spec = load_experiment(config_path)
    masked_phase, unmasked_phase, requested_count = _role_metadata(spec)
    root = Path(spec.output_root)
    manifest_path = root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise _error(f"dedicated experiment manifest does not exist: {manifest_path}.")
    manifest = _require_mapping(json.loads(manifest_path.read_text()), str(manifest_path))
    values: dict[str, dict[int, dict[str, float]]] = {"masked": {}, "unmasked": {}}
    macros: dict[str, dict[int, float]] = {"masked": {}, "unmasked": {}}
    for role, phase, expected_mask in (("masked", masked_phase, True), ("unmasked", unmasked_phase, False)):
        for seed in spec.seeds:
            record = _manifest_attempt(root, manifest, seed, phase)
            _resolved_mask(record, seed, phase, expected_mask)
            class_values, macro = _load_metrics(record, seed, phase)
            values[role][seed] = class_values
            macros[role][seed] = macro
    class_sets = [set(seed_values) for role_values in values.values() for seed_values in role_values.values()]
    shared_classes = set.intersection(*class_sets)
    if len(shared_classes) != requested_count:
        raise _error(
            f"shared class count differs from declared requested count: "
            f"observed={len(shared_classes)}, expected={requested_count}."
        )
    if any(class_set != shared_classes for class_set in class_sets):
        observed = [sorted(class_set) for class_set in class_sets]
        raise _error(f"class sets do not match across methods/seeds; observed={observed!r}.")
    if not shared_classes:
        raise _error("no shared classes were found across methods and seeds.")
    classes = sorted(shared_classes)
    masked_seed_values = [macros["masked"][seed] for seed in spec.seeds]
    unmasked_seed_values = [macros["unmasked"][seed] for seed in spec.seeds]
    deltas = {str(seed): macros["masked"][seed] - macros["unmasked"][seed] for seed in spec.seeds}
    delta_values = list(deltas.values())
    per_class: dict[str, dict[str, Any]] = {}
    global_counts = {"masked_wins": 0, "unmasked_wins": 0, "ties": 0}
    for class_name in classes:
        counts = {"masked_wins": 0, "unmasked_wins": 0, "ties": 0}
        per_seed: dict[str, dict[str, Any]] = {}
        for seed in spec.seeds:
            masked_value = values["masked"][seed][class_name]
            unmasked_value = values["unmasked"][seed][class_name]
            if masked_value > unmasked_value:
                outcome = "masked"
                counts["masked_wins"] += 1
                global_counts["masked_wins"] += 1
            elif unmasked_value > masked_value:
                outcome = "unmasked"
                counts["unmasked_wins"] += 1
                global_counts["unmasked_wins"] += 1
            else:
                outcome = "tie"
                counts["ties"] += 1
                global_counts["ties"] += 1
            per_seed[str(seed)] = {"masked_f1": masked_value, "unmasked_f1": unmasked_value, "outcome": outcome}
        per_class[class_name] = {**counts, "per_seed": per_seed}
    consistent = {"masked": [], "unmasked": []}
    for class_name, counts in per_class.items():
        if counts["masked_wins"] == len(spec.seeds):
            consistent["masked"].append(class_name)
        if counts["unmasked_wins"] == len(spec.seeds):
            consistent["unmasked"].append(class_name)
    result: dict[str, Any] = {
        "config": str(config_path),
        "output_root": str(root),
        "roles": {"masked": masked_phase, "unmasked": unmasked_phase},
        "seeds": list(spec.seeds),
        "requested_class_count": requested_count,
        "observed_class_count": len(classes),
        "comparison_count": len(classes) * len(spec.seeds),
        "classes": classes,
        "macro_test_f1": {
            "masked": {"per_seed": {str(seed): macros["masked"][seed] for seed in spec.seeds}, "mean": sum(masked_seed_values) / len(masked_seed_values), "sample_sd": _sample_sd(masked_seed_values)},
            "unmasked": {"per_seed": {str(seed): macros["unmasked"][seed] for seed in spec.seeds}, "mean": sum(unmasked_seed_values) / len(unmasked_seed_values), "sample_sd": _sample_sd(unmasked_seed_values)},
        },
        "paired_delta_masked_minus_unmasked": {"per_seed": deltas, "mean": sum(delta_values) / len(delta_values), "sample_sd": _sample_sd(delta_values)},
        "wins": {
            "global": {**global_counts, "total": sum(global_counts.values()), "overall_winner": _winner(global_counts["masked_wins"], global_counts["unmasked_wins"])},
            "per_class": per_class,
            "consistent_across_all_seeds": consistent,
        },
    }
    _atomic_write(output_dir / "comparison.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    _atomic_write(output_dir / "report.md", _report(result))
    print(f"Formula-loss masking: masked mean macro F1={result['macro_test_f1']['masked']['mean']:.6f}, unmasked mean={result['macro_test_f1']['unmasked']['mean']:.6f}; {len(classes)} classes × {len(spec.seeds)} seeds = {len(classes) * len(spec.seeds)} comparisons; winner={result['wins']['global']['overall_winner']}.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML containing the two phase roles.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Dedicated directory for comparison.json and report.md.")
    args = parser.parse_args()
    analyze(args.config, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
