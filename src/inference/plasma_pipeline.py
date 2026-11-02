"""Config-driven positive plasma annotation followed by classifier inference."""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, cast, overload

import yaml


ROOT = Path(__file__).resolve().parents[2]
_ANNOTATION_KEYS = {
    "mzml_glob", "msdial_path", "msdial_method", "spectral_library_path",
    "metadata_values", "calibration_elements", "overwrite", "load_model_path",
    "save_model_path", "calibrated_error_bound_scale", "precursor_mass_accuracy_ppm",
    "fragment_mass_accuracy_ppm", "normalized_fragment_mass_accuracy_ppm",
    "minimum_element_count_error", "maximum_element_count_error", "min_bounds",
    "max_bounds", "carbon_tolerance", "summary_minimum_explained_intensity",
}
_INFERENCE_KEYS = {"checkpoint_dir", "batch_size", "classes", "energy_type", "energy_value", "energy_by_stem", "min_dbe_overrides", "tabpfn_training_cache"}
_OPTIONAL_ANNOTATION_KEYS = {"formula_bounds_mode", "class_bounds_overrides"}
_REPORT_ANNOTATION_IDENTITY = _ANNOTATION_KEYS | _OPTIONAL_ANNOTATION_KEYS
_REPORT_INFERENCE_IDENTITY = _INFERENCE_KEYS
_ELEMENTS = {"H", "C", "N", "O", "F", "Na", "P", "S", "Cl", "K", "Br", "I"}


def _mapping(value: Any, name: str, keys: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping, observed={type(value).__name__}.")
    unknown = sorted(set(value) - keys)
    missing = sorted(keys - set(value))
    if unknown or missing:
        raise ValueError(f"Invalid {name} keys: unknown={unknown!r}, missing={missing!r}.")
    return value


@overload
def _path(value: str | None, name: str, *, required: Literal[True] = True) -> Path: ...


@overload
def _path(value: str | None, name: str, *, required: Literal[False]) -> Path | None: ...


def _path(value: str | None, name: str, *, required: bool = True) -> Path | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty path string or explicit null, got {value!r}.")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


@overload
def _finite_number(value: Any, name: str, *, nullable: Literal[False] = False) -> float: ...


@overload
def _finite_number(value: Any, name: str, *, nullable: Literal[True]) -> float | None: ...


def _finite_number(value: Any, name: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number{ ' or null' if nullable else ''}, got {value!r}.")
    return float(value)


def _validate_bounds(bounds: Any, name: str) -> dict[str, int] | None:
    if bounds is None:
        return None
    if not isinstance(bounds, dict):
        raise ValueError(f"{name} must be a mapping or null, got {type(bounds).__name__}.")
    for element, count in bounds.items():
        if element not in _ELEMENTS:
            raise ValueError(f"Unsupported element in {name}: element={element!r}, supported={sorted(_ELEMENTS)!r}.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or count > 2**31 - 1:
            raise ValueError(f"Invalid element count in {name}: element={element!r}, count={count!r}, expected integer 0..{2**31 - 1}.")
    return bounds


def load_config(config_path: Path) -> tuple[dict, Path]:
    config_path = config_path.expanduser().resolve()
    with config_path.open() as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or set(raw) != {"run_directory", "annotation", "inference"}:
        observed = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"Config must contain exactly run_directory, annotation, inference; observed={observed!r}.")
    run_directory = _path(raw["run_directory"], "run_directory")
    annotation = raw["annotation"]
    if not isinstance(annotation, dict):
        raise ValueError(f"annotation must be a mapping, got {annotation!r}.")
    unknown_annotation = set(annotation) - _ANNOTATION_KEYS - _OPTIONAL_ANNOTATION_KEYS
    missing_annotation = _ANNOTATION_KEYS - set(annotation)
    if unknown_annotation or missing_annotation:
        raise ValueError(f"Invalid annotation keys: unknown={unknown_annotation!r}, missing={missing_annotation!r}.")
    mode = annotation.get("formula_bounds_mode", "global")
    if mode not in {"global", "trained_classes"}:
        raise ValueError(f"annotation.formula_bounds_mode must be global or trained_classes, got {mode!r}.")
    if "formula_bounds_mode" in annotation and "class_bounds_overrides" not in annotation:
        raise ValueError("annotation.class_bounds_overrides must be explicit when formula_bounds_mode is supplied.")
    overrides = annotation.get("class_bounds_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"annotation.class_bounds_overrides must be a mapping, got {overrides!r}.")
    for name, override in overrides.items():
        _mapping(override, f"annotation.class_bounds_overrides[{name!r}]", {"min_bounds", "max_bounds", "carbon_tolerance"})
        low = _validate_bounds(override["min_bounds"], f"override {name!r} min_bounds")
        high = _validate_bounds(override["max_bounds"], f"override {name!r} max_bounds")
        tolerance = _finite_number(override["carbon_tolerance"], f"override {name!r} carbon_tolerance", nullable=True)
        if tolerance is not None and tolerance < 0:
            raise ValueError(f"Override carbon tolerance must be nonnegative: class={name!r}, value={tolerance!r}.")
        if low is not None and high is not None and any(low[e] > high[e] for e in low.keys() & high.keys()):
            raise ValueError(f"Inverted override bounds: class={name!r}, min={low!r}, max={high!r}.")
    inference = raw["inference"]
    if not isinstance(inference, dict):
        raise ValueError(f"inference must be a mapping, got {inference!r}.")
    unknown = set(inference) - _INFERENCE_KEYS
    missing = {"checkpoint_dir", "batch_size", "classes"} - set(inference)
    if unknown or missing:
        raise ValueError(f"Invalid inference keys: unknown={unknown!r}, missing={missing!r}.")
    if not isinstance(annotation["mzml_glob"], str) or not annotation["mzml_glob"]:
        raise ValueError(f"annotation.mzml_glob must be a nonempty glob, got {annotation['mzml_glob']!r}.")
    for field in ("msdial_path", "msdial_method", "spectral_library_path"):
        _path(annotation[field], f"annotation.{field}")
    for field in ("load_model_path", "save_model_path"):
        _path(annotation[field], f"annotation.{field}", required=False)
    if not isinstance(annotation["metadata_values"], dict):
        raise ValueError("annotation.metadata_values must be a mapping.")
    calibration_elements = annotation["calibration_elements"]
    if not isinstance(calibration_elements, list) or not calibration_elements or any(
        not isinstance(element, str) or element not in {"C", "S", "Cl", "Br"}
        for element in calibration_elements
    ):
        raise ValueError(
            f"annotation.calibration_elements must be a nonempty list containing only C, S, Cl, Br; got {calibration_elements!r}."
        )
    if not isinstance(annotation["overwrite"], bool):
        raise ValueError(f"annotation.overwrite must be boolean, got {annotation['overwrite']!r}.")
    scale = _finite_number(annotation["calibrated_error_bound_scale"], "annotation.calibrated_error_bound_scale")
    if scale <= 0:
        raise ValueError(f"annotation.calibrated_error_bound_scale must be positive, got {scale!r}.")
    precursor_mass_accuracy_ppm = _finite_number(
        annotation["precursor_mass_accuracy_ppm"], "annotation.precursor_mass_accuracy_ppm"
    )
    if precursor_mass_accuracy_ppm <= 0:
        raise ValueError(
            f"annotation.precursor_mass_accuracy_ppm must be positive, got {precursor_mass_accuracy_ppm!r}."
        )
    for field in ("fragment_mass_accuracy_ppm", "normalized_fragment_mass_accuracy_ppm"):
        accuracy = _finite_number(annotation[field], f"annotation.{field}")
        if accuracy <= 0:
            raise ValueError(f"annotation.{field} must be positive, got {accuracy!r}.")
    from hrms_utils.element_count_error import validate_element_count_errors
    validate_element_count_errors(
        annotation["minimum_element_count_error"], annotation["maximum_element_count_error"]
    )
    minimum = _validate_bounds(annotation["min_bounds"], "annotation.min_bounds")
    maximum = _validate_bounds(annotation["max_bounds"], "annotation.max_bounds")
    _finite_number(
        annotation["summary_minimum_explained_intensity"],
        "annotation.summary_minimum_explained_intensity",
    )
    tolerance = annotation["carbon_tolerance"]
    if tolerance is not None and (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError(f"annotation.carbon_tolerance must be a finite nonnegative number or null, got {tolerance!r}.")
    if minimum is not None and maximum is not None:
        for element in set(minimum) & set(maximum):
            if minimum[element] > maximum[element]:
                raise ValueError(f"Inverted annotation bounds for {element}: min={minimum[element]}, max={maximum[element]}.")
    checkpoint = _path(inference["checkpoint_dir"], "inference.checkpoint_dir")
    if isinstance(inference["batch_size"], bool) or not isinstance(inference["batch_size"], int) or inference["batch_size"] <= 0:
        raise ValueError(f"inference.batch_size must be a positive integer, got {inference['batch_size']!r}.")
    if inference["classes"] is not None and (not isinstance(inference["classes"], list) or not inference["classes"] or any(not isinstance(c, str) or not c for c in inference["classes"])):
        raise ValueError("inference.classes must be a nonempty list of class names or null.")
    if not isinstance(inference.get("tabpfn_training_cache", False), bool):
        raise ValueError(f"inference.tabpfn_training_cache must be boolean, got {inference['tabpfn_training_cache']!r}.")
    has_map = "energy_by_stem" in inference
    global_keys = {"energy_type", "energy_value"} & set(inference)
    if (has_map and global_keys) or (not has_map and global_keys != {"energy_type", "energy_value"}):
        raise ValueError(f"Specify exactly one inference energy mode: inference={inference!r}.")
    policies = inference["energy_by_stem"] if has_map else {"global": {k: inference[k] for k in ("energy_type", "energy_value")}}
    if not isinstance(policies, dict):
        raise ValueError(f"inference.energy_by_stem must be a mapping, got {policies!r}.")
    for stem, policy in policies.items():
        if not isinstance(stem, str) or not stem or not isinstance(policy, dict) or set(policy) != {"energy_type", "energy_value"}:
            raise ValueError(f"Invalid inference energy entry: stem={stem!r}, policy={policy!r}.")
        energy_type, energy_value = policy["energy_type"], policy["energy_value"]
        if (energy_type is None) != (energy_value is None) or energy_type not in (None, "ce", "nce"):
            raise ValueError(f"Invalid inference energy entry: stem={stem!r}, policy={policy!r}.")
        if energy_value is not None:
            _finite_number(energy_value, f"inference energy for {stem!r}")
    overrides = inference.get("min_dbe_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError(f"inference.min_dbe_overrides must be a mapping, got {overrides!r}.")
        for name, value in overrides.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid min_dbe override class={name!r}, value={value!r}.")
            _finite_number(value, f"inference.min_dbe_overrides[{name!r}]")
    config = {"run_directory": str(run_directory), "annotation": annotation, "inference": inference}
    glob_path = Path(annotation["mzml_glob"]).expanduser()
    config["_paths"] = {
        key: _path(annotation[key], f"annotation.{key}", required=key not in {"load_model_path", "save_model_path"})
        for key in ("msdial_path", "msdial_method", "spectral_library_path", "load_model_path", "save_model_path")
    }
    config["_paths"]["mzml_glob"] = str(
        (glob_path if glob_path.is_absolute() else ROOT / glob_path).resolve()
    )
    config["_paths"]["checkpoint_dir"] = checkpoint
    config["_paths"]["config_path"] = config_path
    return config, run_directory


def _resolve_energies(inference: dict, paths: list[Path]) -> list[dict]:
    stems = [path.stem for path in paths]
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate published annotation stems: {stems!r}.")
    if "energy_by_stem" in inference:
        policies = inference["energy_by_stem"]
        missing = sorted(set(stems) - set(policies))
        if missing:
            raise ValueError(f"Missing inference energy for published stems: {missing!r}.")
        return [policies[stem] for stem in stems]
    return [{key: inference[key] for key in ("energy_type", "energy_value")} for _ in paths]

def _preflight(config: dict, run_directory: Path, stage: str) -> dict:
    annotation, inference, paths = config["annotation"], config["inference"], config["_paths"]
    mzml_files = []
    if stage != "inference":
        glob_value = annotation["mzml_glob"]
        pattern = paths["mzml_glob"]
        mzml_files = sorted(Path(p).resolve() for p in glob.glob(pattern, recursive=True))
        if not mzml_files:
            raise FileNotFoundError(f"No mzML files match annotation.mzml_glob={glob_value!r}, resolved_pattern={pattern!r}.")
        for path, label in ((paths["msdial_path"], "MS-DIAL executable"), (paths["msdial_method"], "MS-DIAL method"), (paths["spectral_library_path"], "spectral library")):
            if not path.exists():
                raise FileNotFoundError(f"Configured {label} does not exist: {path}.")
        load_model = paths["load_model_path"]
        if load_model is not None and not load_model.exists():
            raise FileNotFoundError(f"Configured annotation model does not exist: {load_model}.")
    backend = checkpoint = resolved = target_names = None
    jobs = []
    if stage != "annotation" or annotation.get("formula_bounds_mode", "global") == "trained_classes":
        if not paths["checkpoint_dir"].is_dir():
            raise FileNotFoundError(f"Classifier artifact directory does not exist: {paths['checkpoint_dir']}.")
        cfg_path = paths["checkpoint_dir"] / "configs_used.json"
        with cfg_path.open() as stream:
            saved = json.load(stream)
        backend = saved["model_config"]["classifier"]["classifier_type"]
        if backend == "mlp":
            from .main import _find_checkpoint_file, _load_bounds, _load_configs
            checkpoint = _find_checkpoint_file(paths["checkpoint_dir"])
            data_cfg, model_cfg, training_cfg, target_names, _, resolved = _load_configs(paths["checkpoint_dir"], checkpoint)
            bounds = _load_bounds(paths["checkpoint_dir"])
        else:
            from .classifier_artifacts import load_classifier_artifact
            artifact = load_classifier_artifact(paths["checkpoint_dir"])
            data_cfg, model_cfg, training_cfg, target_names = artifact.data_config, artifact.model_config, artifact.training_config, artifact.target_names
            from ..model.checkpoint_metadata import CheckpointSource
            source = cast(CheckpointSource, artifact.source)
            checkpoint, resolved = source.checkpoint_path, source
            from .plasma_annotation import _load_bounds
            bounds = _load_bounds(paths["checkpoint_dir"])
        from .plasma_annotation import _effective_inference_bounds, _validate_energy, _validate_requested_classes
        _effective_inference_bounds(bounds, target_names, inference.get("min_dbe_overrides"), paths["checkpoint_dir"])
        selected = _validate_requested_classes(target_names, inference["classes"])
        if inference.get("tabpfn_training_cache", False) and (backend != "tabpfn" or model_cfg.classifier.output_mode != "independent_binary"):
            raise ValueError(f"TabPFN training cache requires independent-binary TabPFN: backend={backend!r}, artifact={paths['checkpoint_dir']}.")
        if annotation.get("formula_bounds_mode", "global") == "trained_classes":
            from .tabpfn_fit_cache import class_key
            overrides = annotation["class_bounds_overrides"]
            unknown = set(overrides) - set(target_names)
            if unknown:
                raise ValueError(f"Unknown class bounds overrides={sorted(unknown)!r}, trained_targets={list(target_names)!r}.")
            selected_set = set(selected)
            for name in target_names:
                if name not in selected_set:
                    continue
                if name in overrides:
                    box = dict(overrides[name]); source = "manual"
                else:
                    low, high = bounds[name]["min_formula"], bounds[name]["max_formula"]
                    if len(low) != 7 or len(high) != 7:
                        raise ValueError(f"Expected seven learned formula bounds for class={name!r}, min={low!r}, max={high!r}.")
                    box = {"min_bounds": dict(zip(("H", "C", "N", "O", "P", "S"), low[:6])),
                           "max_bounds": dict(zip(("H", "C", "N", "O", "P", "S"), high[:6])), "carbon_tolerance": None}
                    box["min_bounds"].update({e: 0 for e in ("F", "Cl", "Br", "I")})
                    box["max_bounds"].update({e: high[6] for e in ("F", "Cl", "Br", "I")})
                    source = "learned"
                jobs.append({"class_name": name, "class_key": class_key(name), "bounds_source": source, **box})
        policies = inference["energy_by_stem"].values() if "energy_by_stem" in inference else [inference]
        for policy in policies:
            _validate_energy(model_cfg,
                nce=policy["energy_value"] if policy["energy_type"] == "nce" else None,
                ce=policy["energy_value"] if policy["energy_type"] == "ce" else None)
    if stage != "inference":
        upstream = importlib.import_module("hrms_utils.positive_msdial_annotation")
        api = getattr(upstream, "run_positive_msdial_annotation", None)
        if api is None:
            raise RuntimeError(f"Installed hrms_utils lacks run_positive_msdial_annotation: version={importlib.metadata.version('hrms_utils')!r}.")
        required = {
            "mzml_glob", "msdial_path", "msdial_method", "spectral_library_path",
            "output_directory", "metadata_values", "calibration_elements", "overwrite",
            "load_model_path", "save_model_path", "calibrated_error_bound_scale",
            "minimum_element_count_error", "maximum_element_count_error", "min_bounds",
            "max_bounds", "carbon_tolerance", "precursor_mass_accuracy_ppm",
            "fragment_mass_accuracy_ppm", "normalized_fragment_mass_accuracy_ppm",
        }
        parameters = inspect.signature(api).parameters
        if not required <= set(parameters):
            raise RuntimeError(f"Installed positive annotation API is incompatible: hrms_utils={importlib.metadata.version('hrms_utils')}, missing_parameters={sorted(required - set(parameters))!r}, signature={inspect.signature(api)}.")
    save_model = paths["save_model_path"]
    if stage != "inference" and save_model is not None:
        destinations = ([save_model.with_name(f'{save_model.stem}-{job["class_key"]}{save_model.suffix}') for job in jobs]
                        if jobs else [save_model])
        # mkdir(parents=True) creates each target and its missing ancestors before upstream.
        mkdir_targets = {run_directory}
        if jobs:
            mkdir_targets.add(run_directory / "annotation")
        for destination in destinations:
            if destination.exists() and not annotation["overwrite"]:
                raise FileExistsError(f"Refusing to overwrite annotation model output: {destination}.")
            parent = destination.parent
            will_create = (any(parent == target or parent in target.parents for target in mkdir_targets)
                           and all(not part.is_symlink() and not part.exists() or part.is_dir()
                                   for part in (parent, *parent.parents)))
            if not parent.is_dir() and not will_create:
                raise FileNotFoundError(f"Model output directory does not exist or is not a directory: {parent}; destination={destination}.")
            if destination.is_dir():
                raise IsADirectoryError(f"Model output must be a file, but is a directory: {destination}.")
    if stage in {"all", "annotation"}:
        if not annotation["overwrite"]:
            for output in (run_directory / "resolved_config.yaml", run_directory / "inference_inputs.yaml", run_directory / "run_manifest.json"):
                if output.exists():
                    raise FileExistsError(f"Refusing to overwrite existing run artifact: {output}.")
        annotation_output = run_directory / "annotation"
        if jobs:
            if annotation_output.exists() and not annotation_output.is_dir():
                raise NotADirectoryError(f"Class annotation container is not a directory: {annotation_output}.")
            for job in jobs:
                destination = annotation_output / job["class_key"]
                if destination.is_symlink():
                    raise ValueError(f"Output directory must not be a symlink: {destination}")
                if destination.exists() and (not annotation["overwrite"] or not destination.is_dir()):
                    raise FileExistsError(f"Refusing to reuse class annotation output: overwrite={annotation['overwrite']}, path={destination}.")
        elif annotation_output.exists() and (not annotation["overwrite"] or not annotation_output.is_dir()):
            raise FileExistsError(
                f"Refusing to reuse annotation output directory: overwrite={annotation['overwrite']}, path={annotation_output}."
            )
    else:
        manifest_path = run_directory / "run_manifest.json"
        input_path = run_directory / "inference_inputs.yaml"
        resolved_path = run_directory / "resolved_config.yaml"
        if not all(path.is_file() for path in (manifest_path, input_path, resolved_path)):
            raise FileNotFoundError(f"Inference stage requires annotation-stage artifacts in {run_directory}: manifest, inference_inputs.yaml, and resolved_config.yaml.")
    prediction_output = run_directory / "predictions"
    if stage in {"all", "inference"}:
        for directory in [prediction_output, *(prediction_output / job["class_key"] for job in jobs)]:
            if directory.exists() and not directory.is_dir():
                raise NotADirectoryError(f"Prediction output path is not a directory: {directory}.")
    if stage in {"all", "inference"} and prediction_output.exists() and not annotation["overwrite"]:
        expected = _prediction_outputs_from_handoff(run_directory / "inference_inputs.yaml") if stage == "inference" else []
        collisions = [path for path in expected if path.exists()]
        if stage == "all" and any(prediction_output.iterdir()):
            raise FileExistsError(f"Refusing to reuse nonempty output directory: {prediction_output}.")
        if collisions:
            raise FileExistsError(f"Refusing to overwrite existing prediction outputs: {collisions!r}.")
    return {"mzml_files": mzml_files, "backend": backend, "checkpoint": checkpoint, "checkpoint_source": str(resolved.metadata_path) if resolved is not None else None, "targets": list(target_names) if target_names is not None else [], "hrms_utils_version": importlib.metadata.version("hrms_utils") if stage != "inference" else None, "class_jobs": jobs}


def _write_yaml(path: Path, value: dict, *, overwrite: bool = False) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode) as stream:
        yaml.safe_dump(value, stream, sort_keys=False)


def _sort_and_filter_summary(
    summary_path: Path, threshold: float
) -> tuple[Path, Path]:
    """Write stable numeric-Peak-ID and inclusive-threshold views of a summary CSV."""
    with summary_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        if fieldnames is None or "Peak ID" not in fieldnames or "explained_intensity" not in fieldnames:
            raise ValueError(
                f"Annotation summary must contain Peak ID and explained_intensity columns: "
                f"path={summary_path}, columns={fieldnames!r}."
            )
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"Annotation summary contains duplicate column names: {summary_path}.")
        rows = list(reader)

    def peak_id(row: dict[str, str | None]) -> Decimal:
        value = row["Peak ID"]
        try:
            number = Decimal(value) if value is not None else Decimal("NaN")
        except InvalidOperation as error:
            raise ValueError(f"Non-numeric Peak ID in {summary_path}: {value!r}.") from error
        if not number.is_finite():
            raise ValueError(f"Peak ID must be finite numeric in {summary_path}: {value!r}.")
        return number

    ordered = sorted(rows, key=peak_id)
    numeric_threshold = Decimal(str(threshold))

    def qualifies(row: dict[str, str | None]) -> bool:
        value = row["explained_intensity"]
        if value is None or not value.strip():
            return False
        try:
            intensity = Decimal(value)
        except InvalidOperation as error:
            raise ValueError(
                f"Non-numeric explained_intensity in {summary_path}: {value!r}."
            ) from error
        return intensity.is_finite() and intensity >= numeric_threshold

    filtered_path = summary_path.parent / "filtered" / f"{summary_path.stem}.csv"
    filtered_path.parent.mkdir(parents=True, exist_ok=True)
    for output, output_rows in ((summary_path, ordered), (filtered_path, [row for row in ordered if qualifies(row)])):
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
    return summary_path, filtered_path


def _prediction_outputs_from_handoff(input_manifest: Path) -> list[Path]:
    if not input_manifest.is_file():
        return []
    with input_manifest.open() as stream:
        handoff = yaml.safe_load(stream)
    if isinstance(handoff, dict) and handoff.get("schema") == "plasma_class_handoffs_v1":
        outputs = []
        for child in handoff["class_runs"]:
            doc = yaml.safe_load(Path(child["handoff"]).read_text())
            outputs.extend(input_manifest.parent / "predictions" / child["class_key"] / f"{Path(entry['path']).stem}_predictions.parquet" for entry in doc["files"])
        return outputs
    if not isinstance(handoff, dict) or not isinstance(handoff.get("files"), list):
        return []
    return [input_manifest.parent / "predictions" / f"{Path(entry['path']).stem}_predictions.parquet" for entry in handoff["files"]]


def _remove_prediction_outputs(outputs: list[Path]) -> None:
    for output in outputs:
        if output.is_file():
            output.unlink()


def _remove_handoff_predictions(run_directory: Path) -> None:
    _remove_prediction_outputs(_prediction_outputs_from_handoff(run_directory / "inference_inputs.yaml"))


def run(config_path: Path, *, check_only: bool = False, stage: str = "all") -> None:
    if stage not in {"all", "annotation", "inference"}:
        raise ValueError(f"Unsupported plasma pipeline stage: {stage!r}.")
    config, run_directory = load_config(config_path)
    details = _preflight(config, run_directory, stage)
    report = {
        "run_directory": str(run_directory),
        "selected_mzml_files": [str(p) for p in details["mzml_files"]],
        "annotation_settings": {
            "min_bounds": config["annotation"]["min_bounds"],
            "max_bounds": config["annotation"]["max_bounds"],
            "carbon_tolerance": config["annotation"]["carbon_tolerance"],
            "precursor_mass_accuracy_ppm": config["annotation"]["precursor_mass_accuracy_ppm"],
            "fragment_mass_accuracy_ppm": config["annotation"]["fragment_mass_accuracy_ppm"],
            "normalized_fragment_mass_accuracy_ppm": config["annotation"]["normalized_fragment_mass_accuracy_ppm"],
            "summary_minimum_explained_intensity": config["annotation"]["summary_minimum_explained_intensity"],
        },
        "classifier_backend": details["backend"],
        "classifier_checkpoint": str(details["checkpoint"]) if details["checkpoint"] is not None else None,
        "classifier_source_metadata": details["checkpoint_source"],
        "hrms_utils_version": details["hrms_utils_version"],
        "overwrite_existing_outputs": config["annotation"]["overwrite"],
        "class_jobs": details["class_jobs"],
        "tabpfn_training_cache": config["inference"].get("tabpfn_training_cache", False),
        "tabpfn_cache_location": str(config["_paths"]["checkpoint_dir"] / "tabpfn_training_cache"),
        "enumeration_limits": "Upstream isotope and physical limits apply; precursor DBE -0.5..40 and fragment DBE -0.5..30.",
    }
    if check_only:
        if stage == "inference":
            (_load_class_manifest(config, run_directory, details) if details["class_jobs"] else _load_inference_manifest(config, run_directory))
        print(json.dumps(report, indent=2))
        return
    if details["class_jobs"]:
        _run_class_jobs(config, run_directory, details, report, stage)
        return
    manifest_path = run_directory / "run_manifest.json"
    input_manifest = run_directory / "inference_inputs.yaml"
    manifest: dict = {}
    if stage == "inference":
        # Validate all handoff provenance before any overwrite can remove predictions.
        manifest = _load_inference_manifest(config, run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)
    if config["annotation"]["overwrite"] and stage in {"all", "annotation"}:
        _remove_handoff_predictions(run_directory)
    if stage != "inference":
        resolved_config = {key: value for key, value in config.items() if key != "_paths"}
        resolved_config["selected_mzml_files"] = report["selected_mzml_files"]
        _write_yaml(run_directory / "resolved_config.yaml", resolved_config, overwrite=config["annotation"]["overwrite"])
        manifest = {**report, "status": "annotation_running"}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        try:
            api = importlib.import_module("hrms_utils.positive_msdial_annotation").run_positive_msdial_annotation
            annotation = config["annotation"]
            annotation_root = Path(api(
                mzml_glob=config["_paths"]["mzml_glob"],
                msdial_path=config["_paths"]["msdial_path"],
                msdial_method=config["_paths"]["msdial_method"],
                spectral_library_path=config["_paths"]["spectral_library_path"],
                output_directory=run_directory / "annotation",
                metadata_values=annotation["metadata_values"],
                calibration_elements=tuple(annotation["calibration_elements"]),
                overwrite=annotation["overwrite"],
                load_model_path=config["_paths"]["load_model_path"],
                save_model_path=config["_paths"]["save_model_path"],
                calibrated_error_bound_scale=annotation["calibrated_error_bound_scale"],
                minimum_element_count_error=annotation["minimum_element_count_error"],
                maximum_element_count_error=annotation["maximum_element_count_error"],
                min_bounds=annotation["min_bounds"], max_bounds=annotation["max_bounds"],
                carbon_tolerance=annotation["carbon_tolerance"],
                precursor_mass_accuracy_ppm=annotation["precursor_mass_accuracy_ppm"],
                fragment_mass_accuracy_ppm=annotation["fragment_mass_accuracy_ppm"],
                normalized_fragment_mass_accuracy_ppm=annotation["normalized_fragment_mass_accuracy_ppm"],
            )).resolve()
            source_manifest = annotation_root / "manifest.json"
            with source_manifest.open() as stream:
                published = json.load(stream)["output_mappings"]
            if not published:
                raise ValueError(f"Annotation manifest contains no output mappings: {source_manifest}.")
            published_paths = [(annotation_root / entry["annotation"]).resolve() for entry in published]
            energies = _resolve_energies(config["inference"], published_paths)
            files, seen, summary_outputs = [], set(), []
            for entry, path, energy in zip(published, published_paths, energies):
                if path in seen:
                    raise ValueError(f"Duplicate annotation output in upstream manifest: {path}.")
                seen.add(path)
                if not path.is_file():
                    raise FileNotFoundError(f"Upstream manifest references missing annotation output: {path}.")
                files.append({"path": str(path), **energy})
                summary_path = (annotation_root / entry["summary"]).resolve()
                expected_summary = (annotation_root / "summaries" / f"{path.stem}.csv").resolve()
                if summary_path != expected_summary or not summary_path.is_file():
                    raise FileNotFoundError(
                        f"Upstream manifest summary does not match annotation stem or is missing: "
                        f"source={entry['source_mdpeak']!r}, summary={summary_path}, expected={expected_summary}."
                    )
                sorted_summary, filtered_summary = _sort_and_filter_summary(
                    summary_path, annotation["summary_minimum_explained_intensity"]
                )
                summary_outputs.append({
                    "source_mdpeak": entry["source_mdpeak"],
                    "summary": str(sorted_summary),
                    "explained_intensity_ge": str(filtered_summary),
                    "minimum_explained_intensity": annotation["summary_minimum_explained_intensity"],
                })
            _write_yaml(input_manifest, {"files": files}, overwrite=config["annotation"]["overwrite"])
            manifest.update({"status": "annotation_complete", "annotation_manifest": str(source_manifest), "inference_input_manifest": str(input_manifest), "annotation_outputs": [entry["path"] for entry in files], "annotation_summary_outputs": summary_outputs})
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        except Exception as error:
            manifest.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            raise
        if stage == "annotation":
            return
    manifest.pop("error", None)
    manifest.pop("inference_outputs", None)
    manifest["status"] = "inference_running"
    manifest["inference"] = {
        "settings": config["inference"], "classifier_backend": details["backend"],
        "classifier_checkpoint": str(details["checkpoint"]) if details["checkpoint"] is not None else None,
        "classifier_source_metadata": details["checkpoint_source"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        if config["annotation"]["overwrite"] and stage == "inference":
            _remove_prediction_outputs(_prediction_outputs_from_handoff(input_manifest))
        from .plasma_annotation import run_annotation_inference
        predictions = run_annotation_inference(
            inputs=[], checkpoint_dir=config["_paths"]["checkpoint_dir"],
            output_dir=run_directory / "predictions", batch_size=config["inference"]["batch_size"],
            classes=config["inference"]["classes"], manifest=input_manifest,
            min_dbe_overrides=config["inference"].get("min_dbe_overrides"),
            tabpfn_training_cache=config["inference"].get("tabpfn_training_cache", False),
        )
        manifest.update({"status": "complete", "inference_outputs": [str(path) for path in predictions]})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    except Exception as error:
        manifest.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise


def _report_identity(config: dict, jobs: list[dict]) -> tuple[str, dict]:
    from .tabpfn_fit_cache import file_digest
    artifact = config['_paths']['checkpoint_dir']
    projection = {
        'annotation': {k: config['annotation'][k] for k in sorted(_REPORT_ANNOTATION_IDENTITY) if k in config['annotation']},
        'inference': {k: config['inference'][k] for k in sorted(_REPORT_INFERENCE_IDENTITY) if k in config['inference']},
        'class_jobs': jobs,
        'artifact': str(artifact),
        'artifact_config_sha256': file_digest(artifact / 'configs_used.json'),
        'bounds_sha256': file_digest(artifact / 'bounds_meta.json'),
        'training_manifest_sha256': file_digest(artifact / 'tabpfn_manifest.json') if (artifact / 'tabpfn_manifest.json').is_file() else None,
    }
    encoded = json.dumps(projection, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest(), projection


def _class_paths(run_directory: Path, job: dict) -> tuple[Path, Path, Path]:
    key = job['class_key']
    root = run_directory / 'annotation' / key
    return root, root / 'inference_inputs.yaml', (run_directory / 'predictions' / key).resolve()


def _load_class_manifest(config: dict, run_directory: Path, details: dict, *, check_current: bool = True) -> dict:
    manifest_path = run_directory / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if check_current:
        digest, projection = _report_identity(config, details['class_jobs'])
    else:
        projection = manifest['report_identity']
        digest = hashlib.sha256(json.dumps(projection, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if projection['class_jobs'] != details['class_jobs'] or projection['annotation'] != config['annotation'] or projection['inference'] != config['inference']:
            raise ValueError(f'Prior run identity disagrees with its resolved configuration: path={manifest_path}.')
    if manifest.get('schema') != 'plasma_trained_classes_v1' or manifest.get('report_identity_sha256') != digest or manifest.get('report_identity') != projection:
        raise ValueError(f'Stale class annotation provenance: path={manifest_path}, expected_identity={digest}, observed_identity={manifest.get("report_identity_sha256")!r}; reannotate before inference.')
    resolved = yaml.safe_load((run_directory / 'resolved_config.yaml').read_text())
    expected_config = {k: v for k, v in config.items() if k != '_paths'}
    if not isinstance(resolved, dict) or any(resolved.get(k) != v for k, v in expected_config.items()):
        raise ValueError(f'Stale resolved configuration: path={run_directory / "resolved_config.yaml"}.')
    jobs = details['class_jobs']
    runs = manifest.get('class_runs')
    if not isinstance(runs, list) or [r.get('class_name') for r in runs] != [j['class_name'] for j in jobs]:
        raise ValueError(f'Incomplete or reordered class runs: path={manifest_path}, expected={jobs!r}, observed={runs!r}.')
    index_path = run_directory / 'inference_inputs.yaml'
    index = yaml.safe_load(index_path.read_text())
    expected_index = []
    for job, child in zip(jobs, runs):
        root, handoff, output = _class_paths(run_directory, job)
        source = root / 'manifest.json'
        expected_index.append({'class_name': job['class_name'], 'class_key': job['class_key'], 'handoff': str(handoff)})
        save_model = _path(config['annotation']['save_model_path'], 'annotation.save_model_path', required=False)
        if save_model is not None:
            save_model = save_model.with_name(f'{save_model.stem}-{job["class_key"]}{save_model.suffix}')
        expected_fields = {**job, 'annotation_manifest': str(source), 'inference_input_manifest': str(handoff), 'output_directory': str(output),
                           'save_model_path': str(save_model) if save_model is not None else None}
        # Older manifests recorded annotation and inference in one status field.
        annotation_complete = child.get('annotation_status') == 'complete' if 'annotation_status' in child else child.get('status') in ('annotation_complete', 'inference_running', 'complete')
        if any(child.get(k) != v for k, v in expected_fields.items()) or not annotation_complete:
            raise ValueError(f'Stale or incomplete class run: expected={expected_fields!r}, observed={child!r}.')
        record = json.loads(source.read_text())
        mappings = record['output_mappings']
        if not mappings:
            raise ValueError(f'Empty upstream output mappings: {source}.')
        paths = [(root / e['annotation']).resolve() for e in mappings]
        if len(paths) != len(set(paths)) or any(not p.is_file() for p in paths):
            raise ValueError(f'Missing or duplicate upstream annotation files: source={source}, paths={paths!r}.')
        energies = _resolve_energies(config['inference'], paths)
        expected_files = [{'path': str(p), **energy} for p, energy in zip(paths, energies)]
        handoff_doc = yaml.safe_load(handoff.read_text())
        if handoff_doc != {'files': expected_files} or child.get('annotation_outputs') != [str(p) for p in paths]:
            raise ValueError(f'Class handoff differs from upstream outputs or configured energies: path={handoff}, expected={expected_files!r}, observed={handoff_doc!r}.')
        expected_predictions = [str(output / f'{p.stem}_predictions.parquet') for p in paths]
        if 'inference_outputs' in child and child['inference_outputs'] != expected_predictions:
            raise ValueError(f'Class prediction paths differ from handoff: expected={expected_predictions!r}, observed={child["inference_outputs"]!r}.')
        if child.get('status') == 'inference_running' and 'inference_outputs' not in child:
            # Recover interrupted runs written before expected destinations were recorded.
            child['inference_outputs'] = expected_predictions
        expected_summaries = []
        for entry, path in zip(mappings, paths):
            summary = (root / entry['summary']).resolve()
            filtered = summary.parent / 'filtered' / summary.name
            if summary != (root / 'summaries' / f'{path.stem}.csv').resolve() or not summary.is_file() or not filtered.is_file():
                raise ValueError(f'Invalid class summary: source={source}, summary={summary}, filtered={filtered}, annotation={path}.')
            expected_summaries.append({'source_mdpeak': entry['source_mdpeak'], 'summary': str(summary),
                'explained_intensity_ge': str(filtered), 'minimum_explained_intensity': config['annotation']['summary_minimum_explained_intensity']})
        if child.get('annotation_summary_outputs') != expected_summaries:
            raise ValueError(f'Class summary provenance differs: class={job["class_name"]!r}, expected={expected_summaries!r}, observed={child.get("annotation_summary_outputs")!r}.')
    if index != {'schema': 'plasma_class_handoffs_v1', 'class_runs': expected_index}:
        raise ValueError(f'Class handoff index differs from recorded class runs: path={index_path}, expected={expected_index!r}, observed={index!r}.')
    return manifest


def _run_class_jobs(config: dict, run_directory: Path, details: dict, report: dict, stage: str) -> None:
    manifest_path = run_directory / 'run_manifest.json'
    index_path = run_directory / 'inference_inputs.yaml'
    annotation = config['annotation']
    jobs = details['class_jobs']
    identity, projection = _report_identity(config, jobs)
    manifest = None
    if stage == 'inference':
        manifest = _load_class_manifest(config, run_directory, details)
    elif annotation['overwrite'] and index_path.exists():
        # Do not delete outputs from a stale or partial manifest.
        old_manifest = json.loads(manifest_path.read_text())
        old_resolved = yaml.safe_load((run_directory / 'resolved_config.yaml').read_text())
        old_config = {k: old_resolved[k] for k in ('run_directory', 'annotation', 'inference')}
        old_config['_paths'] = config['_paths']
        old = _load_class_manifest(old_config, run_directory,
            {'class_jobs': old_manifest['report_identity']['class_jobs']}, check_current=False)
        for child in old['class_runs']:
            _remove_prediction_outputs([Path(p) for p in child.get('inference_outputs', [])])
    run_directory.mkdir(parents=True, exist_ok=True)
    if stage != 'inference':
        (run_directory / 'annotation').mkdir(parents=True, exist_ok=True)
        resolved = {k: v for k, v in config.items() if k != '_paths'}
        resolved['selected_mzml_files'] = report['selected_mzml_files']
        _write_yaml(run_directory / 'resolved_config.yaml', resolved, overwrite=annotation['overwrite'])
        manifest = {**report, 'schema': 'plasma_trained_classes_v1', 'status': 'annotation_running',
                    'report_identity_sha256': identity, 'report_identity': projection, 'class_runs': []}
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        try:
            api = importlib.import_module('hrms_utils.positive_msdial_annotation').run_positive_msdial_annotation
            print('[plasma] Repeating upstream MS-DIAL and calibration independently for each selected class.')
            index = []
            for job in jobs:
                root, handoff, output = _class_paths(run_directory, job)
                save_model = config['_paths']['save_model_path']
                if save_model is not None:
                    save_model = save_model.with_name(f'{save_model.stem}-{job["class_key"]}{save_model.suffix}')
                    if save_model.exists() and not annotation['overwrite']:
                        raise FileExistsError(f'Class calibration output already exists: {save_model}.')
                child = {**job, 'annotation_manifest': str(root / 'manifest.json'),
                         'inference_input_manifest': str(handoff), 'output_directory': str(output),
                         'save_model_path': str(save_model) if save_model is not None else None, 'status': 'annotation_running'}
                manifest['class_runs'].append(child)
                manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                print(f'[plasma] Annotating class={job["class_name"]!r} directory={root}')
                actual_root = Path(api(
                    mzml_glob=config['_paths']['mzml_glob'], msdial_path=config['_paths']['msdial_path'],
                    msdial_method=config['_paths']['msdial_method'], spectral_library_path=config['_paths']['spectral_library_path'],
                    output_directory=root, metadata_values=annotation['metadata_values'], calibration_elements=tuple(annotation['calibration_elements']),
                    overwrite=annotation['overwrite'], load_model_path=config['_paths']['load_model_path'], save_model_path=save_model,
                    calibrated_error_bound_scale=annotation['calibrated_error_bound_scale'],
                    minimum_element_count_error=annotation['minimum_element_count_error'], maximum_element_count_error=annotation['maximum_element_count_error'],
                    min_bounds=job['min_bounds'], max_bounds=job['max_bounds'], carbon_tolerance=job['carbon_tolerance'],
                    precursor_mass_accuracy_ppm=annotation['precursor_mass_accuracy_ppm'], fragment_mass_accuracy_ppm=annotation['fragment_mass_accuracy_ppm'],
                    normalized_fragment_mass_accuracy_ppm=annotation['normalized_fragment_mass_accuracy_ppm'])).resolve()
                if actual_root != root.resolve():
                    raise ValueError(f'Unexpected upstream annotation directory: expected={root}, observed={actual_root}.')
                source = root / 'manifest.json'
                mappings = json.loads(source.read_text())['output_mappings']
                if not mappings:
                    raise ValueError(f'Annotation manifest contains no output mappings: {source}.')
                paths = [(root / e['annotation']).resolve() for e in mappings]
                energies = _resolve_energies(config['inference'], paths)
                if len(paths) != len(set(paths)) or any(not p.is_file() for p in paths):
                    raise ValueError(f'Missing or duplicate class annotation outputs: class={job["class_name"]!r}, paths={paths!r}.')
                summaries = []
                for entry, path in zip(mappings, paths):
                    summary = (root / entry['summary']).resolve()
                    expected = (root / 'summaries' / f'{path.stem}.csv').resolve()
                    if summary != expected or not summary.is_file():
                        raise FileNotFoundError(f'Invalid class summary: source={source}, observed={summary}, expected={expected}.')
                    sorted_summary, filtered = _sort_and_filter_summary(summary, annotation['summary_minimum_explained_intensity'])
                    summaries.append({'source_mdpeak': entry['source_mdpeak'], 'summary': str(sorted_summary),
                                      'explained_intensity_ge': str(filtered), 'minimum_explained_intensity': annotation['summary_minimum_explained_intensity']})
                _write_yaml(handoff, {'files': [{'path': str(p), **e} for p, e in zip(paths, energies)]}, overwrite=annotation['overwrite'])
                child.update({'status': 'annotation_complete', 'annotation_status': 'complete', 'annotation_outputs': [str(p) for p in paths], 'annotation_summary_outputs': summaries})
                manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                index.append({'class_name': job['class_name'], 'class_key': job['class_key'], 'handoff': str(handoff)})
            _write_yaml(index_path, {'schema': 'plasma_class_handoffs_v1', 'class_runs': index}, overwrite=annotation['overwrite'])
            manifest['status'] = 'annotation_complete'
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        except Exception as error:
            manifest.update({'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            raise
        if stage == 'annotation':
            return
    # Validate all children before deleting or writing predictions.
    manifest = _load_class_manifest(config, run_directory, details)
    if annotation['overwrite']:
        for child in manifest['class_runs']:
            _remove_prediction_outputs([Path(p) for p in child.get('inference_outputs', [])])
    manifest['status'] = 'inference_running'
    manifest.pop('error', None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    try:
        from .plasma_annotation import run_annotation_inference
        for child in manifest['class_runs']:
            child['status'] = 'inference_running'
            child['inference_outputs'] = [str(Path(child['output_directory']) / f'{Path(path).stem}_predictions.parquet') for path in child['annotation_outputs']]
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            predictions = run_annotation_inference(inputs=[], checkpoint_dir=config['_paths']['checkpoint_dir'],
                output_dir=Path(child['output_directory']), batch_size=config['inference']['batch_size'],
                classes=[child['class_name']], manifest=Path(child['inference_input_manifest']),
                min_dbe_overrides=config['inference'].get('min_dbe_overrides'),
                tabpfn_training_cache=config['inference'].get('tabpfn_training_cache', False))
            observed = [str(p) for p in predictions]
            if observed != child['inference_outputs']:
                raise ValueError(f'Class inference returned unexpected prediction paths: class={child["class_name"]!r}, expected={child["inference_outputs"]!r}, observed={observed!r}.')
            child['status'] = 'complete'
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        manifest['status'] = 'complete'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    except Exception as error:
        manifest.update({'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        raise


def _load_inference_manifest(config: dict, run_directory: Path) -> dict:
    manifest_path = run_directory / "run_manifest.json"
    input_path = run_directory / "inference_inputs.yaml"
    with manifest_path.open() as stream:
        manifest = json.load(stream)
    if not manifest.get("annotation_manifest") or not manifest.get("inference_input_manifest"):
        raise ValueError(f"Run manifest does not contain annotation provenance and handoff paths: {manifest_path}.")
    annotation_manifest = Path(manifest["annotation_manifest"])
    if not annotation_manifest.is_file():
        raise FileNotFoundError(f"Recorded annotation manifest is missing: {annotation_manifest}.")
    with annotation_manifest.open() as stream:
        annotation_record = json.load(stream)
    if not annotation_record["output_mappings"]:
        raise ValueError(f"Recorded annotation manifest contains no published outputs: {annotation_manifest}.")
    if Path(manifest["inference_input_manifest"]).resolve() != input_path.resolve():
        raise ValueError(
            f"Recorded inference handoff differs from required input manifest: recorded={manifest['inference_input_manifest']!r}, expected={str(input_path.resolve())!r}."
        )
    with input_path.open() as stream:
        inputs = yaml.safe_load(stream)
    if not isinstance(inputs, dict) or not isinstance(inputs.get("files"), list) or not inputs["files"]:
        raise ValueError(f"Invalid or empty annotation inference input manifest: {input_path}.")
    published_paths = [(annotation_manifest.parent / entry["annotation"]).resolve() for entry in annotation_record["output_mappings"]]
    energies = _resolve_energies(config["inference"], published_paths)
    expected = dict(zip(published_paths, energies))
    paths = [Path(entry["path"]).resolve() for entry in inputs["files"]]
    if len(paths) != len(set(paths)) or set(paths) != set(published_paths):
        raise ValueError(f"Handoff paths differ from published annotation outputs or contain duplicates: handoff={paths!r}, published={published_paths!r}.")
    for entry, path in zip(inputs["files"], paths):
        if not path.is_file():
            raise FileNotFoundError(f"Annotation inference input is missing: {path}.")
        if entry["energy_type"] != expected[path]["energy_type"] or entry["energy_value"] != expected[path]["energy_value"]:
            raise ValueError(f"Annotation input energy differs from configured inference settings: entry={entry!r}, configured={expected[path]!r}.")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check-config", action="store_true", help="Validate the selected stage without processing or writing outputs.")
    parser.add_argument("--stage", choices=("annotation", "inference", "all"), default="all", help="Run annotation, inference from a prior annotation run, or both (default).")
    args = parser.parse_args(argv)
    run(args.config, check_only=args.check_config, stage=args.stage)


if __name__ == "__main__":
    main()
