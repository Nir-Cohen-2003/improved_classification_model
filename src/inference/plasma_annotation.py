"""Inference for positive MS-DIAL annotation candidate Parquets.

This module intentionally keeps the source annotation frame separate from the
canonical model-input frame.  A source row is one formula candidate, so its
row index (not ``Peak ID``) is the identity used for token construction.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import yaml

from ..configs import FinetuneDataConfig, FinetuneModelConfig, FinetuneTrainingConfig
from ..data.data_preprocessing import apply_bounds_filter, prepare_chromatogram
from ..model.simple_token_classifier import SimpleTokenClassifier
from .main import (
    _build_model,
    _find_checkpoint_file,
    _load_bounds,
    _load_configs,
    _predict_scores,
)

_MAX_U32 = 2**32 - 1
_REQUIRED_COLUMNS = ("Peak ID", "RT (min)", "precursor_formula_str")
_RAW_COLUMNS = (
    "Precursor_mz_MSDIAL",
    "precursor_formula",
    "cleaned_spectrum_formulas",
    "cleaned_msms_intensity",
)
_GENERATED_COLUMNS = ("annotation_file", "annotation_row_index", "spectrum_id")
_STATUS_COLUMNS = ("inference_eligible", "inference_status")


def _validate_candidate_count(count: int, *, file: Path) -> None:
    if count > _MAX_U32:
        raise ValueError(
            f"Annotation file has too many candidates for UInt32 row identities: "
            f"file={str(file)!r}, observed_count={count}, maximum={_MAX_U32}."
        )


def _sample_error(file: Path, row_index: int, peak_id: object, message: str) -> ValueError:
    return ValueError(
        f"Malformed plasma annotation feature: file={str(file)!r}, "
        f"row_index={row_index}, Peak ID={peak_id!r}; {message}."
    )


def _validate_source_frame(frame: pl.DataFrame, file: Path) -> None:
    missing = [name for name in (*_REQUIRED_COLUMNS, *_RAW_COLUMNS) if name not in frame.columns]
    if missing:
        raise ValueError(
            f"Plasma annotation file is missing required columns: file={str(file)!r}, "
            f"missing={missing!r}, available={frame.columns!r}."
        )
    expected = {
        "Precursor_mz_MSDIAL": pl.Float64,
        "precursor_formula": pl.Array(pl.Int32, 12),
        "cleaned_spectrum_formulas": pl.List(pl.Array(pl.Int32, 12)),
        "cleaned_msms_intensity": pl.List(pl.Float64),
    }
    for name, dtype in expected.items():
        observed = frame.schema[name]
        if observed != dtype:
            raise ValueError(
                f"Plasma annotation feature has an incompatible dtype: file={str(file)!r}, "
                f"column={name!r}, observed={observed!r}, expected={dtype!r}."
            )

    masses = frame["Precursor_mz_MSDIAL"].to_list()
    precursor_formulas = frame["precursor_formula"].to_list()
    fragment_formulas = frame["cleaned_spectrum_formulas"].to_list()
    intensities = frame["cleaned_msms_intensity"].to_list()
    peak_ids = frame["Peak ID"].to_list()
    for row_index, (mass, precursor, fragments, values, peak_id) in enumerate(
        zip(masses, precursor_formulas, fragment_formulas, intensities, peak_ids)
    ):
        if mass is None or not math.isfinite(float(mass)) or float(mass) <= 0:
            raise _sample_error(
                file, row_index, peak_id,
                f"Precursor_mz_MSDIAL={mass!r}; expected a finite positive Float64",
            )
        if precursor is None or len(precursor) != 12 or any(
            value is None or isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in precursor
        ):
            raise _sample_error(
                file, row_index, peak_id,
                f"precursor_formula length/values={precursor!r}; expected 12 non-null Int32 values",
            )
        if fragments is None or values is None or len(fragments) != len(values):
            raise _sample_error(
                file, row_index, peak_id,
                f"cleaned_spectrum_formulas length={len(fragments) if fragments is not None else None!r} "
                f"and cleaned_msms_intensity length={len(values) if values is not None else None!r}; "
                "expected aligned lists",
            )
        for fragment_index, formula in enumerate(fragments):
            if formula is None or len(formula) != 12 or any(
                value is None or isinstance(value, bool) or not isinstance(value, (int, np.integer))
                for value in formula
            ):
                raise _sample_error(
                    file, row_index, peak_id,
                    f"cleaned_spectrum_formulas[{fragment_index}]={formula!r}; "
                    "expected 12 non-null Int32 values",
                )
        for intensity_index, intensity in enumerate(values):
            if intensity is None or not math.isfinite(float(intensity)) or float(intensity) < 0:
                raise _sample_error(
                    file, row_index, peak_id,
                    f"cleaned_msms_intensity[{intensity_index}]={intensity!r}; "
                    "expected finite non-negative Float64",
                )


def _resolve_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    if not inputs:
        raise ValueError("At least one --input path, directory, or glob is required; supplied=[] .")
    resolved: dict[Path, str] = {}
    for supplied in inputs:
        text = str(supplied)
        expanded = str(Path(text).expanduser()) if not glob.has_magic(text) else str(Path(text).expanduser())
        path = Path(expanded)
        if path.exists():
            if path.is_dir():
                matches = list(path.glob("*.parquet"))
                if not matches:
                    raise FileNotFoundError(
                        f"Input directory contains no immediate *.parquet files: supplied={text!r}, directory={str(path)!r}."
                    )
            elif path.is_file():
                if path.suffix != ".parquet":
                    raise ValueError(
                        f"Input file has the wrong type: supplied={text!r}, path={str(path)!r}; expected a .parquet file."
                    )
                matches = [path]
            else:
                raise ValueError(
                    f"Input path is neither a regular file nor directory: supplied={text!r}, path={str(path)!r}."
                )
        else:
            matches = [Path(value) for value in glob.glob(expanded) if Path(value).is_file()]
            if not matches:
                raise FileNotFoundError(
                    f"Input specification matched no files: supplied={text!r}, expanded={expanded!r}; "
                    "expected an existing .parquet file, directory, or glob."
                )
            wrong = [value for value in matches if value.suffix != ".parquet"]
            if wrong:
                raise ValueError(
                    f"Input glob matched non-Parquet files: supplied={text!r}, wrong_files={[str(v) for v in wrong]!r}; "
                    "expected only .parquet files."
                )
        for match in matches:
            if match.suffix != ".parquet":
                raise ValueError(
                    f"Input specification resolved a wrong file type: supplied={text!r}, path={str(match)!r}; "
                    "expected .parquet."
                )
            absolute = match.resolve()
            resolved[absolute] = text
    return sorted(resolved)


def _resolve_manifest(manifest: str | Path) -> list[tuple[Path, float | None, float | None]]:
    manifest_path = Path(manifest).expanduser().resolve()
    with manifest_path.open() as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or set(document) != {"files"} or not isinstance(document["files"], list):
        raise ValueError(
            f"Energy manifest must contain exactly a 'files' list: manifest={str(manifest_path)!r}."
        )
    records: list[tuple[Path, float | None, float | None]] = []
    seen: set[Path] = set()
    for index, entry in enumerate(document["files"]):
        if not isinstance(entry, dict) or set(entry) != {"path", "energy_type", "energy_value"}:
            raise ValueError(
                f"Malformed energy manifest entry: manifest={str(manifest_path)!r}, index={index}, "
                "expected exactly path, energy_type, and energy_value fields."
            )
        path_value = entry["path"]
        if not isinstance(path_value, str) or not path_value:
            raise ValueError(
                f"Manifest path must be a nonempty string: manifest={str(manifest_path)!r}, "
                f"index={index}, path={path_value!r}."
            )
        candidate = Path(path_value).expanduser()
        if not candidate.is_absolute():
            candidate = manifest_path.parent / candidate
        file = candidate.resolve()
        if file in seen:
            raise ValueError(
                f"Duplicate resolved path in energy manifest: manifest={str(manifest_path)!r}, "
                f"index={index}, path={str(file)!r}."
            )
        seen.add(file)
        if not file.is_file() or file.suffix != ".parquet":
            raise ValueError(
                f"Manifest path must resolve to a regular .parquet file: manifest={str(manifest_path)!r}, "
                f"index={index}, path={str(file)!r}."
            )
        energy_type, energy_value = entry["energy_type"], entry["energy_value"]
        if energy_type is None and energy_value is None:
            nce = ce = None
        elif not isinstance(energy_type, str) or energy_type not in {"nce", "ce"}:
            raise ValueError(
                f"Manifest energy_type must be 'nce', 'ce', or null paired with null energy_value: "
                f"manifest={str(manifest_path)!r}, index={index}, energy_type={energy_type!r}."
            )
        else:
            if isinstance(energy_value, bool) or not isinstance(energy_value, (int, float)):
                raise ValueError(
                    f"Manifest energy_value must be a finite number for {energy_type!r}: "
                    f"manifest={str(manifest_path)!r}, index={index}, energy_value={energy_value!r}."
                )
            if not math.isfinite(float(energy_value)):
                raise ValueError(
                    f"Manifest energy_value must be finite: manifest={str(manifest_path)!r}, "
                    f"index={index}, energy_value={energy_value!r}."
                )
            nce, ce = (float(energy_value), None) if energy_type == "nce" else (None, float(energy_value))
        records.append((file, nce, ce))
    if not records:
        raise ValueError(f"Energy manifest files list cannot be empty: manifest={str(manifest_path)!r}.")
    return records


def _validate_energy(
    model_cfg: FinetuneModelConfig,
    *,
    nce: float | None,
    ce: float | None,
) -> str:
    if nce is not None and ce is not None:
        raise ValueError(f"Specify exactly one of nce or ce, got nce={nce!r}, ce={ce!r}.")
    if nce is not None and not math.isfinite(float(nce)):
        raise ValueError(f"Explicit NCE must be finite, got nce={nce!r}.")
    if ce is not None and not math.isfinite(float(ce)):
        raise ValueError(f"Explicit collision energy must be finite, got ce={ce!r}.")
    mode = model_cfg.use_collision_energy
    if mode not in {"always", "never", "when_available"}:
        raise ValueError(
            f"Checkpoint has unsupported/missing use_collision_energy={mode!r}; "
            "expected one of 'always', 'never', or 'when_available'."
        )
    supplied = nce is not None or ce is not None
    if mode == "always" and not supplied:
        raise ValueError("Checkpoint use_collision_energy='always' requires explicit --nce or --ce.")
    if mode == "never" and supplied:
        raise ValueError(
            "Checkpoint use_collision_energy='never' rejects --nce/--ce; supplied energy cannot be ignored."
        )
    return mode


def _canonicalize_source(
    source: pl.DataFrame,
    file: Path,
    model_cfg: FinetuneModelConfig,
    bounds: dict,
    *,
    nce: float | None,
    ce: float | None,
) -> tuple[pl.DataFrame, pl.DataFrame, set[int]]:
    """Return (source-with-identities, bounded-canonical, eligible IDs)."""
    _validate_source_frame(source, file)
    _validate_candidate_count(source.height, file=file)
    conflicts = set(source.columns) & set(_GENERATED_COLUMNS + _STATUS_COLUMNS)
    if conflicts:
        raise ValueError(
            f"Source columns collide with generated identity/status columns: file={str(file)!r}, "
            f"conflicts={sorted(conflicts)!r}."
        )
    source_with_ids = source.with_columns(
        pl.Series("annotation_file", [file.name] * source.height, dtype=pl.String),
        pl.Series("annotation_row_index", list(range(source.height)), dtype=pl.UInt32),
        pl.Series("spectrum_id", list(range(1, source.height + 1)), dtype=pl.UInt32),
    )
    mode = _validate_energy(model_cfg, nce=nce, ce=ce)
    if source.height == 0:
        return source_with_ids, pl.DataFrame({"spectrum_id": pl.Series([], dtype=pl.UInt32)}), set()

    mapped = source_with_ids.select(
        [
            pl.col("Precursor_mz_MSDIAL").alias("precursor_mz"),
            pl.col("precursor_formula").alias("precursor_formula_array"),
            pl.col("cleaned_spectrum_formulas").alias("cleaned_fragment_formulas"),
            pl.col("cleaned_msms_intensity").alias("cleaned_normalized_intensity"),
            pl.col("spectrum_id"),
        ]
    ).with_columns(
        pl.col("cleaned_fragment_formulas").list.len().alias("num_clean_peaks"),
        pl.lit("P").alias("ion_mode"),
    )
    if mode == "never" or (mode == "when_available" and nce is None and ce is None):
        mapped = mapped.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("collision_energy_NCE")
        )
    elif nce is not None:
        mapped = mapped.with_columns(
            pl.lit(float(nce), dtype=pl.Float64).alias("collision_energy_NCE")
        )
    else:
        if ce is None:
            raise ValueError("CE conversion reached an invalid state without an explicit ce value.")
        converted = source["Precursor_mz_MSDIAL"].to_numpy() ** -1 * float(ce) * 500.0
        if not np.isfinite(converted).all():
            bad = np.flatnonzero(~np.isfinite(converted))[:20].tolist()
            raise ValueError(
                f"CE-to-NCE conversion produced non-finite values: file={str(file)!r}, "
                f"ce={ce!r}, bad_row_indices={bad!r}; expected finite precursor masses."
            )
        mapped = mapped.with_columns(
            (pl.lit(float(ce), dtype=pl.Float64) / pl.col("precursor_mz") * 500.0).alias(
                "collision_energy_NCE"
            )
        )

    # This is the sole canonical eligibility/filtering implementation.  In
    # particular, DBE is computed while formulas still have all 12 elements.
    canonical = prepare_chromatogram(mapped)
    eligible_ids = {int(value) for value in canonical["spectrum_id"].to_list()}
    # Canonical preprocessing owns row eligibility. Validate normalized values
    # only after that filtering, so rows rejected for mass or Na/K remain
    # publishable with a filtered status instead of being rejected here.
    for spectrum_id, values in zip(
        canonical["spectrum_id"].to_list(),
        canonical["cleaned_normalized_intensity"].to_list(),
    ):
        invalid = [
            value for value in values
            if value is None or not math.isfinite(float(value))
        ]
        if invalid:
            raise ValueError(
                f"Canonical preprocessing produced non-finite normalized intensities: "
                f"file={str(file)!r}, spectrum_id={spectrum_id!r}, invalid_values={invalid!r}; "
                "expected finite values for eligible candidates."
            )
    canonical = apply_bounds_filter(canonical, bounds)
    # The Python preprocessing preserves Int32 arrays, while the Rust token
    # ABI intentionally accepts Int64 formula arrays.  This is an ABI cast,
    # not a change to the source 12-element annotation values.
    canonical = canonical.with_columns(
        pl.col("precursor_formula_array").cast(pl.Array(pl.Int64, 7)),
        pl.col("cleaned_fragment_formulas").cast(
            pl.List(pl.Array(pl.Int64, 7))
        ),
    )
    return source_with_ids, canonical, eligible_ids


def _validate_requested_classes(
    target_names: Sequence[str], classes: Sequence[str] | None
) -> list[str]:
    available = list(target_names)
    if not available or len(set(available)) != len(available):
        raise ValueError(f"Checkpoint target list must be nonempty and unique: available={available!r}.")
    if classes is None:
        return available
    requested = list(classes)
    duplicates = sorted({name for name in requested if requested.count(name) > 1})
    unknown = [name for name in requested if name not in available]
    if not requested or duplicates or unknown:
        raise ValueError(
            f"Invalid requested classes: requested={requested!r}, duplicates={duplicates!r}, "
            f"unknown={unknown!r}, available={available!r}."
        )
    return requested


def _preflight_outputs(files: Sequence[Path], output_dir: Path) -> list[Path]:
    destinations = [output_dir / f"{file.stem}_predictions.parquet" for file in files]
    input_paths = {file.resolve() for file in files}
    by_name: dict[str, list[Path]] = {}
    for file, destination in zip(files, destinations):
        by_name.setdefault(destination.name, []).append(file)
        if destination.resolve() in input_paths:
            raise ValueError(
                f"Refusing to overwrite an input file: input_files={[str(p) for p in files]!r}, "
                f"destination={str(destination)!r}."
            )
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing prediction output: destination={str(destination)!r}, input={str(file)!r}."
            )
    collisions = {name: paths for name, paths in by_name.items() if len(paths) > 1}
    if collisions:
        raise ValueError(
            f"Input files produce duplicate output names: collisions={ {name: [str(p) for p in paths] for name, paths in collisions.items()}!r}."
        )
    return [destination.resolve() for destination in destinations]


def _publish_file(
    source: pl.DataFrame,
    canonical: pl.DataFrame,
    eligible_ids: set[int],
    file: Path,
    destination: Path,
    selected_classes: Sequence[str],
    model: SimpleTokenClassifier,
    device,
    data_cfg: FinetuneDataConfig,
    training_cfg: FinetuneTrainingConfig,
    target_names: list[str],
    num_classes: int,
    batch_size: int,
    predictor=None,
    predicted_scores: pl.DataFrame | None = None,
) -> Path:
    generated = [
        "annotation_file", "annotation_row_index", "spectrum_id",
        "inference_eligible", "inference_status",
    ]
    selected_generated = [
        *(f"score_{name}" for name in selected_classes),
        *(f"pass_bounds_{name}" for name in selected_classes),
    ]
    original_columns = [name for name in source.columns if name not in _GENERATED_COLUMNS]
    conflicts = set(original_columns) & set(selected_generated)
    if conflicts:
        raise ValueError(
            f"Source columns collide with generated output columns: file={str(file)!r}, conflicts={sorted(conflicts)!r}."
        )
    output = source.with_columns(
        pl.col("spectrum_id").is_in(list(eligible_ids)).alias("inference_eligible"),
        pl.when(pl.col("spectrum_id").is_in(list(eligible_ids)))
        .then(pl.lit("scored"))
        .otherwise(pl.lit("filtered_preprocessing"))
        .alias("inference_status"),
    )

    if eligible_ids:
        predicted = predicted_scores if predicted_scores is not None else (
            predictor.predict(canonical)
            if predictor is not None
            else _predict_scores(
                canonical, model, device, data_cfg, training_cfg, target_names, num_classes, batch_size,
                singleton_candidates=True,
            )
        )
        observed = predicted["spectrum_id"].to_list()
        seen: set[int] = set()
        duplicate_ids: list[int] = []
        for value in observed:
            if value in seen and value not in duplicate_ids:
                duplicate_ids.append(value)
            seen.add(value)
        if duplicate_ids or seen != eligible_ids:
            raise RuntimeError(
                f"Prediction IDs do not exactly cover eligible candidates: file={str(file)!r}, "
                f"expected_count={len(eligible_ids)}, observed_count={len(observed)}, "
                f"duplicate_ids={duplicate_ids[:20]!r}, "
                f"missing={sorted(eligible_ids - seen)[:20]!r}, "
                f"extra={sorted(seen - eligible_ids)[:20]!r}."
            )
        score_projection = predicted.select(
            ["spectrum_id"] + [f"score_{name}" for name in selected_classes]
        )
    else:
        score_projection = pl.DataFrame(
            {"spectrum_id": pl.Series([], dtype=pl.UInt32), **{
                f"score_{name}": pl.Series([], dtype=pl.Float32) for name in selected_classes
            }}
        )

    bounds_columns = [f"pass_bounds_{name}" for name in selected_classes]
    if canonical.height:
        bounds_projection = canonical.select("spectrum_id")
        for name, column in zip(selected_classes, bounds_columns):
            if column in canonical.columns:
                bounds_projection = bounds_projection.with_columns(
                    pl.Series(column, canonical[column].to_list(), dtype=pl.Boolean)
                )
            else:
                bounds_projection = bounds_projection.with_columns(pl.lit(True).alias(column))
    else:
        bounds_projection = pl.DataFrame(
            {"spectrum_id": pl.Series([], dtype=pl.UInt32), **{
                column: pl.Series([], dtype=pl.Boolean) for column in bounds_columns
            }}
        )

    output = output.join(score_projection, on="spectrum_id", how="left")
    output = output.join(bounds_projection, on="spectrum_id", how="left")
    for name in selected_classes:
        score = f"score_{name}"
        bounds = f"pass_bounds_{name}"
        output = output.with_columns(
            pl.when(pl.col(bounds) == True)
            .then(pl.col(score))
            .otherwise(pl.lit(None, dtype=pl.Float32))
            .cast(pl.Float32)
            .alias(score)
        )
    output = output.sort("annotation_row_index")
    ordered = original_columns + generated + [
        f"score_{name}" for name in selected_classes
    ] + bounds_columns
    output.select(ordered).write_parquet(destination)
    print(
        f"[plasma-inference] file={file.name} input_rows={source.height} "
        f"eligible_rows={len(eligible_ids)} filtered_rows={source.height - len(eligible_ids)} "
        f"output={destination}"
    )
    return destination


def _effective_inference_bounds(bounds, target_names, overrides, artifact):
    if overrides is None:
        return bounds
    if not isinstance(overrides, dict):
        raise ValueError(f"min_dbe_overrides must be a mapping, got {overrides!r}.")
    effective = copy.deepcopy(bounds)
    for name, minimum in overrides.items():
        if not isinstance(name, str) or not name or isinstance(minimum, bool) or not isinstance(minimum, (int, float)) or not math.isfinite(minimum):
            raise ValueError(f"Invalid min_dbe override: class={name!r}, minimum={minimum!r}, artifact={artifact}.")
        if name not in target_names or name not in effective:
            raise ValueError(f"Unknown min_dbe override class={name!r}, artifact={artifact}, requested={minimum!r}; expected class in targets and bounds.")
        maximum = effective[name].get("max_dbe")
        if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or minimum > maximum:
            raise ValueError(f"Invalid min_dbe override: class={name!r}, artifact={artifact}, requested={minimum!r}, retained maximum={maximum!r}; expected finite maximum >= minimum.")
        effective[name]["min_dbe"] = minimum
    return effective


def run_annotation_inference(
    inputs: Sequence[str | Path],
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    batch_size: int,
    classes: Sequence[str] | None = None,
    nce: float | None = None,
    ce: float | None = None,
    checkpoint_dirs: Sequence[str | Path] | None = None,
    ensemble: bool = False,
    verify_replay: bool = False,
    replay_atol: float | None = None,
    manifest: str | Path | None = None,
    min_dbe_overrides: dict[str, float] | None = None,
    tabpfn_training_cache: bool = False,
    _resolved_records: Sequence[tuple[Path, float | None, float | None]] | None = None,
) -> list[Path]:
    """Score positive MS-DIAL candidate rows, writing one output per input."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    if nce is not None and not isinstance(nce, (int, float)):
        raise TypeError(f"nce must be numeric or None, got {type(nce).__name__}.")
    if ce is not None and not isinstance(ce, (int, float)):
        raise TypeError(f"ce must be numeric or None, got {type(ce).__name__}.")
    if verify_replay and (replay_atol is None or not math.isfinite(float(replay_atol)) or replay_atol < 0):
        raise ValueError(f"--verify-replay requires a finite nonnegative --replay-atol, got {replay_atol!r}.")
    if not verify_replay and replay_atol is not None:
        raise ValueError(f"--replay-atol is valid only with --verify-replay, got {replay_atol!r}.")
    if _resolved_records is not None:
        records = list(_resolved_records)
    elif manifest is not None:
        if inputs:
            raise ValueError("Specify either input paths or a manifest, not both.")
        if nce is not None or ce is not None:
            raise ValueError("Global --nce/--ce cannot be combined with --manifest; specify energy per manifest file.")
        records = _resolve_manifest(manifest)
    else:
        files = _resolve_inputs(inputs)
        records = [(file, nce, ce) for file in files]
    files = [record[0] for record in records]
    output_path = Path(output_dir).expanduser()
    supplied_members = [Path(checkpoint_dir).expanduser(), *(Path(value).expanduser() for value in (checkpoint_dirs or ()))]
    member_paths = [path.resolve() for path in supplied_members]
    if len(set(member_paths)) != len(member_paths):
        raise ValueError(f"Duplicate classifier artifact paths are not allowed: supplied={[str(path) for path in member_paths]!r}.")
    if len(member_paths) > 1 and not ensemble:
        raise ValueError(f"Multiple classifier artifacts require --ensemble: count={len(member_paths)}, paths={[str(path) for path in member_paths]!r}.")
    if ensemble and len(member_paths) < 2:
        raise ValueError(f"--ensemble requires at least two distinct classifier artifacts, got {[str(path) for path in member_paths]!r}.")
    if ensemble:
        return _run_artifact_ensemble(
            files, member_paths, output_path, batch_size=batch_size, classes=classes,
            nce=nce, ce=ce, records=records, min_dbe_overrides=min_dbe_overrides,
            verify_replay=verify_replay, replay_atol=replay_atol, tabpfn_training_cache=tabpfn_training_cache,
        )
    destinations = _preflight_outputs(files, output_path)
    checkpoint_dir = member_paths[0]
    saved_config_path = checkpoint_dir / "configs_used.json"
    if saved_config_path.exists():
        with saved_config_path.open() as stream:
            saved_config = json.load(stream)
        saved_backend = saved_config["model_config"]["classifier"]["classifier_type"]
    else:
        saved_backend = "mlp"
    if tabpfn_training_cache and saved_backend != "tabpfn":
        raise ValueError(f"TabPFN training cache requires a TabPFN artifact: backend={saved_backend!r}, artifact={checkpoint_dir}.")
    predictor = None
    artifact = None
    if saved_backend == "mlp":
        checkpoint_path = _find_checkpoint_file(checkpoint_dir)
        data_cfg, model_cfg, training_cfg, target_names, num_classes, resolved = _load_configs(checkpoint_dir, checkpoint_path)
        if resolved.stage != "finetune":
            raise ValueError(f"Plasma annotation inference requires a Stage-3/finetune artifact: checkpoint={checkpoint_path!r}, source_stage={resolved.stage!r}.")
        backend = model_cfg.classifier.classifier_type
    else:
        from .classifier_artifacts import load_classifier_artifact
        artifact = load_classifier_artifact(checkpoint_dir)
        backend = artifact.backend
        checkpoint_path = artifact.source.checkpoint_path
        target_names = list(artifact.target_names)
        num_classes = artifact.num_classes
        data_cfg = artifact.data_config
        model_cfg = artifact.model_config
        training_cfg = artifact.training_config
        resolved = artifact.source
    fidelity_fraction = model_cfg.classifier.ablation_ground_truth_embedding_fraction
    if fidelity_fraction is not None and fidelity_fraction > 0:
        fidelity = saved_config.get("artifact_metadata", {}).get("embedding_fidelity") if saved_config_path.exists() else None
        target_name = model_cfg.classifier.cv_embedding_target or (None if fidelity is None else fidelity.get("target"))
        raise ValueError(
            f"Plasma annotation rows do not contain required ground-truth embedding target={target_name!r}; "
            f"ablation_ground_truth_embedding_fraction={fidelity_fraction!r} cannot be evaluated."
        )
    architecture = model_cfg.encoder_architecture
    if architecture is None:
        raise ValueError(
            "Checkpoint is missing encoder architecture metadata; expected formula_length=7."
        )
    if data_cfg.formula_length != 7 or architecture.formula_length != 7:
        raise ValueError(
            "Plasma annotation preprocessing produces exactly seven formula elements, "
            f"but checkpoint formula widths are data={data_cfg.formula_length!r}, "
            f"model={architecture.formula_length!r}; expected=7."
        )
    selected_classes = _validate_requested_classes(target_names, classes)
    for file, file_nce, file_ce in records:
        try:
            _validate_energy(model_cfg, nce=file_nce, ce=file_ce)
        except ValueError as error:
            raise ValueError(f"Invalid energy for file={str(file)!r}, model={str(checkpoint_dir)!r}: {error}") from error
    if training_cfg.target_classes is None and "all_classes" in data_cfg.annotations_to_generate:
        print("[plasma-inference] target order comes from current FLAT_CLASSES; no historical snapshot is persisted.")
    bounds = _effective_inference_bounds(_load_bounds(checkpoint_dir), target_names, min_dbe_overrides, checkpoint_dir)
    prepared = []
    for (file, file_nce, file_ce), destination in zip(records, destinations):
        source = pl.read_parquet(file)
        source_with_ids, canonical, eligible_ids = _canonicalize_source(
            source, file, model_cfg, bounds, nce=file_nce, ce=file_ce
        )
        prepared.append((file, destination, source_with_ids, canonical, eligible_ids))
    if backend != "mlp":
        if verify_replay and backend not in {"tabpfn", "tabicl", "tabfm"}:
            raise ValueError(f"Replay verification applies only to reconstructed foundation artifacts, backend={backend!r}.")
        from .classifier_predictor import CandidateClassifierPredictor
        predictor = CandidateClassifierPredictor(artifact, requested_classes=selected_classes, batch_size=batch_size, replay_atol=replay_atol if verify_replay else None, tabpfn_training_cache=tabpfn_training_cache)
    elif verify_replay:
        raise ValueError("--verify-replay applies only to reconstructed foundation classifier artifacts, not the persisted MLP model.")
    if backend == "mlp":
        model, device = _build_model(checkpoint_dir, checkpoint_path, model_cfg, resolved, num_classes, data_cfg=data_cfg, training_cfg=training_cfg)
    else:
        model, device = predictor.model, predictor.device

    output_path.mkdir(parents=True, exist_ok=True)
    predicted_frames = predictor.predict_many([entry[3] for entry in prepared]) if predictor is not None else [None] * len(prepared)
    written: list[Path] = []
    for (file, destination, source_with_ids, canonical, eligible_ids), predicted in zip(prepared, predicted_frames):
        written.append(
            _publish_file(
                source_with_ids, canonical, eligible_ids, file, destination,
                selected_classes, model, device, data_cfg, training_cfg,
                list(target_names), num_classes, batch_size,
                predicted_scores=predicted,
            )
        )
    return written


def _member_energy_records(
    records: Sequence[tuple[Path, float | None, float | None]],
    energy_mode: str,
) -> list[tuple[Path, float | None, float | None]]:
    return [
        (file, None, None) if energy_mode == "never" else (file, nce, ce)
        for file, nce, ce in records
    ]


def _run_artifact_ensemble(
    files: Sequence[Path],
    member_paths: Sequence[Path],
    output_dir: Path,
    *,
    batch_size: int,
    classes: Sequence[str] | None,
    verify_replay: bool,
    replay_atol: float | None,
    nce: float | None = None,
    ce: float | None = None,
    records: Sequence[tuple[Path, float | None, float | None]] | None = None,
    min_dbe_overrides: dict[str, float] | None = None,
    tabpfn_training_cache: bool = False,
) -> list[Path]:
    from tempfile import TemporaryDirectory
    from .classifier_ensemble import aggregate_probability_frames, intersect_bounds

    if records is None:
        records = [(file, nce, ce) for file in files]
    files = [record[0] for record in records]
    destinations = _preflight_outputs(files, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    member_targets = []
    for member_path in member_paths:
        config_doc = json.loads((member_path / "configs_used.json").read_text())
        if config_doc["model_config"]["classifier"]["classifier_type"] == "mlp":
            checkpoint = _find_checkpoint_file(member_path)
            data_cfg, model_cfg, training_cfg, targets, _, resolved = _load_configs(member_path, checkpoint)
            if resolved.stage != "finetune":
                raise ValueError(f"Ensemble member is not a finetune artifact: member={member_path}, stage={resolved.stage!r}.")
        else:
            from .classifier_artifacts import load_classifier_artifact
            artifact = load_classifier_artifact(member_path)
            data_cfg, model_cfg, training_cfg, targets = artifact.data_config, artifact.model_config, artifact.training_config, list(artifact.target_names)
        if model_cfg.encoder_architecture is None or model_cfg.encoder_architecture.formula_length != 7 or data_cfg.formula_length != 7:
            raise ValueError(f"Ensemble member has incompatible formula width: member={member_path}, data={data_cfg.formula_length}, model={None if model_cfg.encoder_architecture is None else model_cfg.encoder_architecture.formula_length}, expected=7.")
        for source_file, file_nce, file_ce in records:
            try:
                _validate_energy(
                    model_cfg,
                    nce=None if model_cfg.use_collision_energy == "never" else file_nce,
                    ce=None if model_cfg.use_collision_energy == "never" else file_ce,
                )
            except ValueError as error:
                raise ValueError(f"Invalid energy for file={str(source_file)!r}, model={str(member_path)!r}: {error}") from error
        chosen = _validate_requested_classes(targets, classes)
        bounds_meta = _effective_inference_bounds(_load_bounds(member_path), targets, min_dbe_overrides, member_path)
        for source_file, file_nce, file_ce in records:
            source_frame = pl.read_parquet(source_file)
            _canonicalize_source(source_frame, source_file, model_cfg, bounds_meta,
                                 nce=None if model_cfg.use_collision_energy == "never" else file_nce,
                                 ce=None if model_cfg.use_collision_energy == "never" else file_ce)
        member_targets.append(targets)
    if classes is None and any(set(targets) != set(member_targets[0]) for targets in member_targets[1:]):
        raise ValueError(f"Ensemble members have different class-name sets without explicit --classes: artifacts={[str(path) for path in member_paths]!r}, target_sets={member_targets!r}.")
    with TemporaryDirectory(prefix=".plasma-ensemble-", dir=output_dir) as scratch:
        member_frames = []
        for index, member_path in enumerate(member_paths):
            config_doc = json.loads((member_path / "configs_used.json").read_text())
            if config_doc["model_config"]["classifier"]["classifier_type"] == "mlp":
                checkpoint = _find_checkpoint_file(member_path)
                _, member_model, _, _, _, _ = _load_configs(member_path, checkpoint)
            else:
                from .classifier_artifacts import load_classifier_artifact
                member_model = load_classifier_artifact(member_path).model_config
            mode = member_model.use_collision_energy
            member_records = _member_energy_records(records, mode)
            member_output = Path(scratch) / f"member-{index}"
            print(f"[plasma-inference] ensemble_member={member_path} backend={config_doc['model_config']['classifier']['classifier_type']} energy_mode={mode} classes={classes!r}")
            member_backend = config_doc["model_config"]["classifier"]["classifier_type"]
            member_verify = verify_replay and member_backend in {"tabpfn", "tabicl", "tabfm"}
            member_frames.append(run_annotation_inference(
                files, member_path, member_output, batch_size=batch_size,
                classes=classes, _resolved_records=member_records, min_dbe_overrides=min_dbe_overrides,
                verify_replay=member_verify, replay_atol=replay_atol if member_verify else None, tabpfn_training_cache=tabpfn_training_cache,
            ))
        published: list[Path] = []
        for file_index, (source_file, destination) in enumerate(zip(files, destinations)):
            frames = [pl.read_parquet(paths[file_index]) for paths in member_frames]
            # Use preflight-resolved artifact targets, never infer target names from
            # arbitrary source columns that happen to share the score_ prefix.
            selected = list(classes) if classes is not None else list(member_targets[0])
            if classes is None and any(set(targets) != set(member_targets[0]) for targets in member_targets[1:]):
                raise ValueError(f"Ensemble members have different class-name sets without explicit --classes: artifacts={[str(path) for path in member_paths]!r}, targets={member_targets!r}.")
            score_frames = [frame.select("spectrum_id", *(f"score_{name}" for name in selected)) for frame in frames]
            averaged = aggregate_probability_frames(score_frames, selected)
            bounds = intersect_bounds(frames, selected)
            eligible = np.logical_and.reduce([frame["inference_eligible"].to_numpy().astype(bool) for frame in frames])
            source = frames[0].drop([f"score_{name}" for name in selected] + [f"pass_bounds_{name}" for name in selected])
            source = source.with_columns(pl.Series("inference_eligible", eligible, dtype=pl.Boolean))
            source = source.with_columns(
                pl.when(pl.col("inference_eligible")).then(pl.lit("scored")).otherwise(pl.lit("filtered_preprocessing")).alias("inference_status")
            )
            source = source.join(averaged, on="spectrum_id", how="left").join(bounds, on="spectrum_id", how="left")
            for name in selected:
                source = source.with_columns(
                    pl.when(pl.col("inference_eligible") & pl.col(f"pass_bounds_{name}").fill_null(False))
                    .then(pl.col(f"score_{name}"))
                    .otherwise(pl.lit(None, dtype=pl.Float32))
                    .cast(pl.Float32).alias(f"score_{name}")
                )
                source = source.with_columns(
                    pl.when(pl.col("inference_eligible")).then(pl.col(f"pass_bounds_{name}")).otherwise(pl.lit(None, dtype=pl.Boolean)).alias(f"pass_bounds_{name}")
                )
            if "annotation_row_index" in source.columns:
                source = source.sort("annotation_row_index")
            source.write_parquet(destination)
            print(f"[plasma-inference] ensemble_members={len(member_paths)} aggregation=equal_probability_mean bounds=intersection file={source_file.name} output={destination}")
            published.append(destination)
        return published


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a saved classifier backend on positive MS-DIAL annotation Parquets."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", metavar="PATH_OR_GLOB")
    source.add_argument("--manifest", type=Path, metavar="FILE", help="YAML per-file path and collision-energy manifest.")
    parser.add_argument("--checkpoint-dir", required=True, action="append", type=Path)
    parser.add_argument("--ensemble", action="store_true", help="Average probabilities from two or more explicitly listed artifacts.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--classes", nargs="+", default=None, metavar="CLASS")
    energy = parser.add_mutually_exclusive_group()
    energy.add_argument("--nce", type=float)
    energy.add_argument("--ce", type=float)
    parser.add_argument("--verify-replay", action="store_true", help="Compare reconstructed foundation predictions with saved held-out outputs.")
    parser.add_argument("--replay-atol", type=float, help="Explicit absolute tolerance required by --verify-replay (rtol=0).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_annotation_inference(
        args.input or [], args.checkpoint_dir[0], args.output_dir,
        batch_size=args.batch_size, classes=args.classes, nce=args.nce, ce=args.ce,
        manifest=args.manifest,
        checkpoint_dirs=args.checkpoint_dir[1:], ensemble=args.ensemble,
        verify_replay=args.verify_replay, replay_atol=args.replay_atol,
    )


if __name__ == "__main__":
    main()
