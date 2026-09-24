"""Integrity manifest for the active molecule split schema."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping

import polars as pl

from .mol_annotation import FLAT_CLASSES

SCHEMA = "primary-class-bitbirch-molecule-allocation-v3"
FALLBACK_CONTRACT = "positive strata only; fallback when any enabled fold relative error is strictly greater than 0.50; equality retains clusters; quota seats bind; negative clusters remain whole"
ORDERING_CONTRACT = (
    "primary-class-v3: clusters >3% of each molecule stratum are processed first "
    "in descending size with stable cluster-ID tiebreak; clusters <=3% are "
    "seed-permuted; whole clusters; global molecule-label overflow normalized by "
    "label totals, then primary-stratum deficit, train/validation/test tie order"
)
MANIFEST_FILENAME = "split_manifest.json"
_CONFIG_FIELDS = (
    "seed", "test_fraction", "validate_fraction", "bitbirch_threshold",
    "bitbirch_fp_kind", "bitbirch_fp_size", "bitbirch_branching_factor",
    "bitbirch_tolerance",
)
_TOP_FIELDS = {
    "schema", "publication_id", "manifest_id", "molecule_key", "splitting_config",
    "flat_classes", "class_order_digest", "annotation_width", "primary_class_rule",
    "fallback_contract", "ordering_contract", "subset_outcomes", "subset_counts", "totals",
    "assignment_digest",
}


def assignment_digest(assignments: Mapping[Any, int]) -> str:
    """Hash a canonical molecule-key -> fold mapping."""
    rows = sorted(((str(key), int(fold)) for key, fold in assignments.items()), key=lambda x: x[0])
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def class_order_digest(classes: list[str]) -> str:
    return hashlib.sha256(json.dumps(classes, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _integrity_id(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def manifest_id(payload: Mapping[str, Any]) -> str:
    """Backward-compatible name for the content integrity digest."""
    return _integrity_id(payload)


def _atomic_json(path: Path, payload: Mapping[str, Any], *, no_overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if no_overwrite:
            # A rename would replace a manifest published by a concurrent
            # writer. Linking the fully-written temporary file makes the
            # visibility atomic while retaining exclusive-create semantics.
            os.link(name, path)
            os.unlink(name)
        else:
            os.replace(name, path)
    except BaseException:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass
        raise


def _fail(path: Path, message: str) -> None:
    raise ValueError(f"Malformed BitBirch split manifest {path}: {message}")


def _require_int(value: Any, label: str, path: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, f"{label} must be an integer, got {value!r}")
    return value


def read_and_validate(split_dir: Path, *, expected_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path = Path(split_dir) / MANIFEST_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"BitBirch split manifest is missing: {path}; old or unmanifested caches are not reusable.")
    try:
        with path.open() as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        _fail(path, f"cannot decode JSON: {exc}")
    if not isinstance(payload, dict):
        _fail(path, f"top-level value must be an object, got {type(payload).__name__}")
    extras = sorted(set(payload) - _TOP_FIELDS)
    missing = sorted(_TOP_FIELDS - set(payload))
    if extras or missing:
        _fail(path, f"exact fields required; missing={missing}, extra={extras}, fields={sorted(payload)}")
    if payload["schema"] != SCHEMA:
        _fail(path, f"schema={payload['schema']!r}, expected={SCHEMA!r}")
    try:
        uuid.UUID(payload["publication_id"])
    except (ValueError, AttributeError, TypeError):
        _fail(path, f"publication_id must be a UUID, got {payload['publication_id']!r}")
    unsigned = dict(payload)
    recorded_id = unsigned.pop("manifest_id")
    if not isinstance(recorded_id, str) or recorded_id != _integrity_id(unsigned):
        _fail(path, f"invalid manifest_id={recorded_id!r}; file may be tampered")
    config = payload["splitting_config"]
    if not isinstance(config, dict):
        _fail(path, f"splitting_config must be an object, got {type(config).__name__}")
    config_extras = sorted(set(config) - set(_CONFIG_FIELDS))
    config_missing = sorted(set(_CONFIG_FIELDS) - set(config))
    if config_extras or config_missing:
        _fail(path, f"splitting_config fields are incomplete; missing={config_missing}, extra={config_extras}, config={config}")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        _fail(path, f"splitting_config.seed must be an integer, got {config['seed']!r}")
    import math
    for field in ("test_fraction", "validate_fraction", "bitbirch_threshold", "bitbirch_tolerance"):
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            _fail(path, f"splitting_config.{field} must be a finite number, got {value!r}")
    if config["test_fraction"] < 0 or config["validate_fraction"] < 0 or config["test_fraction"] + config["validate_fraction"] > 1:
        _fail(path, f"splitting fractions are invalid: test={config['test_fraction']!r}, validate={config['validate_fraction']!r}")
    if not 0 <= config["bitbirch_threshold"] <= 1 or not 0 <= config["bitbirch_tolerance"] <= 1:
        _fail(path, f"BitBirch threshold/tolerance must be in [0, 1], config={config!r}")
    if not isinstance(config["bitbirch_fp_kind"], str) or not config["bitbirch_fp_kind"]:
        _fail(path, f"splitting_config.bitbirch_fp_kind must be a non-empty string, got {config['bitbirch_fp_kind']!r}")
    for field in ("bitbirch_fp_size", "bitbirch_branching_factor"):
        if isinstance(config[field], bool) or not isinstance(config[field], int) or config[field] <= 0:
            _fail(path, f"splitting_config.{field} must be a positive integer, got {config[field]!r}")
    classes = payload["flat_classes"]
    if classes != list(FLAT_CLASSES):
        _fail(path, f"flat_classes order/content differs from active FLAT_CLASSES: recorded={classes!r}, active={list(FLAT_CLASSES)!r}")
    if payload["class_order_digest"] != class_order_digest(list(FLAT_CLASSES)):
        _fail(path, f"class_order_digest={payload['class_order_digest']!r} does not match FLAT_CLASSES")
    if payload["primary_class_rule"] != "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index":
        _fail(path, f"primary_class_rule is unsupported: {payload['primary_class_rule']!r}")
    if payload["fallback_contract"] != FALLBACK_CONTRACT:
        _fail(path, f"fallback_contract does not describe the active contract: {payload['fallback_contract']!r}")
    if payload["ordering_contract"] != ORDERING_CONTRACT:
        _fail(path, f"ordering_contract is unsupported: {payload['ordering_contract']!r}")
    width = _require_int(payload["annotation_width"], "annotation_width", path)
    if width != len(FLAT_CLASSES):
        _fail(path, f"annotation_width={width}, expected len(FLAT_CLASSES)={len(FLAT_CLASSES)}")
    if not isinstance(payload["molecule_key"], str) or not payload["molecule_key"]:
        _fail(path, f"molecule_key must be a non-empty string, got {payload['molecule_key']!r}")
    for field, expected in (expected_config or {}).items():
        if field not in _CONFIG_FIELDS:
            _fail(path, f"unknown expected config field {field!r}")
        if config[field] != expected:
            _fail(path, f"config mismatch for {field}: recorded={config[field]!r}, requested={expected!r}")
    subsets = payload["subset_counts"]
    outcomes = payload["subset_outcomes"]
    if not isinstance(subsets, dict) or not isinstance(outcomes, dict) or set(subsets) != set(outcomes):
        _fail(path, f"subset_counts and subset_outcomes must be objects with identical keys; counts={subsets!r}, outcomes={outcomes!r}")
    for name, counts in subsets.items():
        if not isinstance(name, str) or not isinstance(counts, dict):
            _fail(path, f"invalid subset entry {name!r}: {counts!r}")
        required = {"molecules", "spectra", "fold_molecules", "fold_spectra"}
        if set(counts) != required:
            _fail(path, f"subset {name!r} count fields must be {sorted(required)}, got {sorted(counts)}")
        for field in ("fold_molecules", "fold_spectra"):
            if not isinstance(counts[field], list) or len(counts[field]) != 3 or any(_require_int(v, f"subset {name}.{field}", path) < 0 for v in counts[field]):
                _fail(path, f"subset {name}.{field} must be a three-element non-negative integer list")
        for field in ("molecules", "spectra"):
            if _require_int(counts[field], f"subset {name}.{field}", path) < 0:
                _fail(path, f"subset {name}.{field} must be non-negative")
        if counts["molecules"] != sum(counts["fold_molecules"]) or counts["spectra"] != sum(counts["fold_spectra"]):
            _fail(path, f"subset {name!r} totals do not equal fold counts: {counts!r}")
        outcome = outcomes[name]
        if not isinstance(outcome, dict):
            _fail(path, f"subset_outcomes[{name!r}] must be an object, got {type(outcome).__name__}")
        outcome_fields = {
            "outcome", "molecule_count", "cluster_count", "fold_counts",
            "bitbirch_fold_counts", "fold_relative_errors", "local_seed",
            "large_cluster_count", "small_cluster_count",
            "large_cluster_molecules", "small_cluster_molecules",
        }
        if set(outcome) != outcome_fields:
            _fail(path, f"subset outcome {name!r} has missing/extra fields: expected={sorted(outcome_fields)}, actual={sorted(outcome)}")
        if outcome["outcome"] not in {"bitbirch", "label_aware_fallback_gt_50_percent"}:
            _fail(path, f"subset outcome {name!r} uses unsupported outcome={outcome['outcome']!r}; only BitBirch or the active positive >50% fallback are permitted")
        if name == "negative" and outcome["outcome"] != "bitbirch":
            _fail(path, "negative strata cannot use the positive molecule-quota fallback")
        for field in (
            "molecule_count", "cluster_count", "local_seed", "large_cluster_count",
            "small_cluster_count", "large_cluster_molecules", "small_cluster_molecules",
        ):
            if _require_int(outcome[field], f"subset outcome {name}.{field}", path) < 0:
                _fail(path, f"subset outcome {name}.{field} must be non-negative")
        if outcome["large_cluster_count"] + outcome["small_cluster_count"] != outcome["cluster_count"]:
            _fail(path, f"subset outcome {name!r} large/small cluster counts do not sum to cluster_count")
        if outcome["large_cluster_molecules"] + outcome["small_cluster_molecules"] != outcome["molecule_count"]:
            _fail(path, f"subset outcome {name!r} large/small molecule counts do not sum to molecule_count")
        for field in ("fold_counts", "bitbirch_fold_counts"):
            if not isinstance(outcome[field], list) or len(outcome[field]) != 3 or any(_require_int(v, f"subset outcome {name}.{field}", path) < 0 for v in outcome[field]):
                _fail(path, f"subset outcome {name}.{field} must be a three-element non-negative integer list")
        if not isinstance(outcome["fold_relative_errors"], dict) or any(not isinstance(k, str) or not isinstance(v, (int, float)) or v < 0 for k, v in outcome["fold_relative_errors"].items()):
            _fail(path, f"subset outcome {name}.fold_relative_errors must be a non-negative numeric object")
        if outcome["molecule_count"] != counts["molecules"] or outcome["fold_counts"] != counts["fold_molecules"]:
            _fail(path, f"subset outcome/count mismatch for {name!r}: outcome={outcome!r}, counts={counts!r}")
    totals = payload["totals"]
    if not isinstance(totals, dict) or set(totals) != {"molecules", "spectra", "fold_molecules", "fold_spectra"}:
        _fail(path, f"totals has invalid fields/value: {totals!r}")
    if totals["molecules"] != sum(v["molecules"] for v in subsets.values()) or totals["spectra"] != sum(v["spectra"] for v in subsets.values()):
        _fail(path, f"total counts do not equal subset counts: totals={totals!r}, subsets={subsets!r}")
    key = payload["molecule_key"]
    assignments: dict[str, int] = {}
    actual_fold_rows = [0, 0, 0]
    actual_fold_molecules = [0, 0, 0]
    for fold, name in enumerate(("train", "val", "test")):
        parquet = Path(split_dir) / f"{name}_base.parquet"
        if not parquet.is_file():
            raise FileNotFoundError(f"BitBirch split manifest requires missing parquet {parquet}")
        scan = pl.scan_parquet(str(parquet))
        schema = scan.collect_schema()
        if key not in schema:
            _fail(path, f"parquet {parquet} lacks molecule key {key!r}; columns={list(schema)}")
        # Keep validation molecule-sized: the grouped control table contains
        # one row per molecule rather than every spectrum row.  Streaming
        # execution also avoids materialising a complete fold frame.
        controls = (
            scan.select(pl.col(key))
            .group_by(key)
            .agg(pl.len().alias("_spectrum_count"))
            .collect(engine="streaming")
        )
        if controls[key].null_count():
            _fail(path, f"parquet {parquet} contains null molecule key {key!r}")
        actual_fold_rows[fold] = int(controls["_spectrum_count"].sum())
        actual_fold_molecules[fold] = controls.height
        fold_keys = {str(value) for value in controls[key].to_list()}
        for canonical in fold_keys:
            if canonical in assignments:
                _fail(path, f"split parquets overlap molecule key {canonical!r}; molecule groups must be disjoint")
            assignments[canonical] = fold
    if actual_fold_rows != totals["fold_spectra"] or actual_fold_molecules != totals["fold_molecules"]:
        _fail(path, f"parquet fold counts differ: recorded molecules={totals['fold_molecules']}, actual={actual_fold_molecules}, recorded spectra={totals['fold_spectra']}, actual={actual_fold_rows}")
    if payload["assignment_digest"] != assignment_digest(assignments):
        _fail(path, f"assignment digest mismatch: recorded={payload['assignment_digest']!r}, actual={assignment_digest(assignments)!r}")
    return payload


def publish(payload: Mapping[str, Any], split_dir: Path) -> dict[str, Any]:
    """Atomically publish a complete, already-validated manifest."""
    unsigned = dict(payload)
    unsigned["schema"] = SCHEMA
    unsigned["publication_id"] = str(uuid.uuid4())
    unsigned["manifest_id"] = _integrity_id(unsigned)
    _atomic_json(Path(split_dir) / MANIFEST_FILENAME, unsigned, no_overwrite=True)
    return unsigned
