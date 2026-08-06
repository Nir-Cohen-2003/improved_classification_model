"""Similarity-stratified reporting for predicted-embedding classifiers.

This module intentionally consumes only published prediction, embedding-cache, and
reverse-ablation target artifacts.  It never runs inference or regenerates data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

from src.analysis.multiple_seeds import _configured_seeds, _rates, _validated_split_provenance
from src.data.mol_annotation import annotation_column_name
from src.experiments.multiple_seeds import validate_attempt


def _atomic_frame(path: Path, frame: pl.DataFrame, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass force=true or --force.")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_parquet(temporary)
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pl.DataFrame, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass force=true or --force.")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_csv(temporary)
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Any, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass force=true or --force.")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        Path(name).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
        os.replace(name, path)
    finally:
        if Path(name).exists():
            Path(name).unlink()


def _vector(value: Any, *, identifier: Any, field: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Embedding field={field!r} for identifier={identifier!r} is not a numeric vector: value={value!r}.") from exc
    if result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"Embedding field={field!r} for identifier={identifier!r} has empty/non-finite values: {value!r}.")
    return result


def cosine_similarity(predicted: Any, true: Any, *, identifier: Any = "<unknown>") -> float:
    """Calculate a strict finite, equal-dimensional, non-zero-norm cosine."""
    left = _vector(predicted, identifier=identifier, field="predicted")
    right = _vector(true, identifier=identifier, field="true")
    if left.shape != right.shape:
        raise ValueError(f"Cosine dimension mismatch for identifier={identifier!r}: predicted_shape={left.shape}, true_shape={right.shape}.")
    left_norm = float(np.linalg.norm(left)); right_norm = float(np.linalg.norm(right))
    if not left_norm or not right_norm or not math.isfinite(left_norm) or not math.isfinite(right_norm):
        raise ValueError(f"Cosine requires non-zero finite norms for identifier={identifier!r}: predicted_norm={left_norm}, true_norm={right_norm}.")
    score = float(np.dot(left, right) / (left_norm * right_norm))
    if not math.isfinite(score):
        raise ValueError(f"Cosine produced a non-finite score for identifier={identifier!r}: predicted={left.tolist()}, true={right.tolist()}.")
    return score


def pool_predicted_embeddings(frame: pl.DataFrame, *, molecule_column: str = "base_inchikey", vector_column: str = "embedding") -> pl.DataFrame:
    """Mean-pool spectrum vectors and reject missing or inconsistent identities."""
    required = {molecule_column, vector_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Predicted embedding frame is missing columns={missing!r}; columns={frame.columns!r}.")
    if frame.is_empty():
        raise ValueError("Predicted embedding frame is empty; refusing to publish bins.")
    if frame[molecule_column].null_count():
        raise ValueError(f"Predicted embeddings contain null molecule IDs: count={frame[molecule_column].null_count()}.")
    rows: list[dict[str, Any]] = []
    for molecule, group in frame.group_by(molecule_column, maintain_order=True):
        identifier = molecule[0]
        vectors = [_vector(v, identifier=identifier, field=vector_column) for v in group[vector_column].to_list()]
        dimensions = {v.size for v in vectors}
        if len(dimensions) != 1:
            raise ValueError(f"Predicted vectors have inconsistent dimensions for molecule={identifier!r}: dimensions={sorted(dimensions)!r}.")
        rows.append({molecule_column: identifier, "predicted_embedding": np.mean(np.vstack(vectors), axis=0).tolist(), "spectrum_count": len(vectors)})
    return pl.DataFrame(rows)


def equal_count_bins(frame: pl.DataFrame, *, bins: int = 4, score_column: str = "cosine_similarity", molecule_column: str = "base_inchikey") -> pl.DataFrame:
    """Assign deterministic, nearly equal-count bins ordered by score then molecule."""
    if not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}.")
    if frame.height < bins:
        raise ValueError(f"Cannot split molecules into bins: molecule_count={frame.height} is less than bins={bins}.")
    for column in (score_column, molecule_column):
        if column not in frame.columns:
            raise ValueError(f"Bin input is missing column={column!r}; columns={frame.columns!r}.")
    if frame[score_column].null_count() or not np.isfinite(frame[score_column].to_numpy()).all():
        raise ValueError(f"Bin scores must be finite and non-null; scores={frame[score_column].to_list()!r}.")
    if frame[molecule_column].null_count() or frame[molecule_column].n_unique() != frame.height:
        raise ValueError(f"Bin molecule IDs must be unique/non-null; rows={frame.height}, unique={frame[molecule_column].n_unique()}.")
    ordered = frame.sort([score_column, molecule_column], descending=[False, False])
    labels = np.floor(np.arange(frame.height, dtype=float) * bins / frame.height).astype(int) + 1
    # Keep the score range as auditable edges.  A bin's lower/upper values are
    # inclusive observations, rather than interpolated quantiles.
    return ordered.with_columns(pl.Series("bin", labels)).with_columns([
        pl.col(score_column).min().over("bin").alias("bin_lower"),
        pl.col(score_column).max().over("bin").alias("bin_upper"),
        pl.len().over("bin").alias("bin_count"),
    ])


def _resolve(path: str | Path, base: Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (base / candidate).resolve()


def _json_mapping(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON provenance at {path}: {exc}.") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected JSON mapping at {path}, got {value!r}.")
    return value


def _file_digest(path: Path) -> str:
    """Fingerprint an input artifact so cached cosine values cannot outlive it."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot fingerprint missing provenance artifact {path}.")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise OSError(f"Cannot fingerprint provenance artifact {path}: {exc}.") from exc
    return digest.hexdigest()


def _attempt(manifest_root: Path, phase: str, seed: int) -> Mapping[str, Any]:
    manifest_path = manifest_root / "experiment_manifest.json"
    manifest = _json_mapping(manifest_path)
    attempts = manifest.get("attempts")
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Manifest {manifest_path} has no mapping attempts.")
    matches = [record for record in attempts.values() if isinstance(record, Mapping) and record.get("phase") == phase and int(record.get("seed", -1)) == seed and record.get("status") == "completed"]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one completed attempt for phase={phase!r}, seed={seed} in {manifest_path}; matches={len(matches)}.")
    record = matches[0]
    version = record.get("version_path")
    if not isinstance(version, str) or not Path(version).is_dir():
        raise ValueError(f"Attempt phase={phase!r}, seed={seed} has invalid version_path={version!r}.")
    if not validate_attempt(record):
        raise ValueError(
            f"Manifest-selected attempt failed complete attempt validation for phase={phase!r}, seed={seed}: "
            f"attempt_id={record.get('attempt_id')!r}, phase_digest={record.get('phase_digest')!r}, version_path={version!r}."
        )
    return record


def _configs(record: Mapping[str, Any]) -> tuple[Path, Mapping[str, Any]]:
    version = Path(str(record["version_path"]))
    path = version / "configs_used.json"
    if not path.is_file():
        raise ValueError(f"Missing captured configs_used.json for attempt {version}; expected {path}.")
    return path, _json_mapping(path)


def _split_dir(root: Path, record: Mapping[str, Any], split: str) -> Path:
    """Resolve a split only after validating its captured split identity."""
    validated = _validated_split_provenance(root, record)
    if validated is None:
        version = Path(str(record.get("version_path", "<missing>")))
        raise ValueError(
            f"Attempt {version} has no validated split provenance for split={split!r}; "
            "refusing to trust resolved_split_dir without split-manifest identity validation."
        )
    directory, _ = validated
    name = "val" if split in ("val", "validation") else split
    annotation = directory / f"{name}_base.parquet"
    if not annotation.is_file():
        raise ValueError(f"Validated split provenance for {directory} lacks annotation={annotation} for split={split!r}.")
    return annotation


def _mapping(annotation: Path, *, key: str) -> pl.DataFrame:
    frame = pl.read_parquet(annotation)
    required = {key, "base_inchikey"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Split annotation {annotation} missing columns={missing!r}; columns={frame.columns!r}.")
    mapping = frame.select([key, "base_inchikey"])
    if mapping[key].null_count() or mapping["base_inchikey"].null_count():
        raise ValueError(f"Split annotation {annotation} has null IDs: key={key!r}.")
    duplicate = mapping.group_by(key).agg(pl.col("base_inchikey").n_unique().alias("molecules")).filter(pl.col("molecules") != 1)
    if not duplicate.is_empty():
        raise ValueError(f"Split annotation {annotation} maps one {key} to multiple molecules: {duplicate.head(3).to_dicts()!r}.")
    return mapping.unique(key)


def _embedding_cache(record: Mapping[str, Any], source: str, column: str | None = None) -> tuple[Path, str, str]:
    path, payload = _configs(record)
    model = payload.get("model_config")
    classifier = model.get("classifier") if isinstance(model, Mapping) else None
    if not isinstance(classifier, Mapping):
        raise ValueError(f"Captured config {path} has no model_config.classifier mapping; cannot validate analysis representation.")
    classifier_source = classifier.get("embedding_source")
    if not isinstance(classifier_source, str) or not classifier_source:
        raise ValueError(f"Captured config {path} has invalid classifier embedding_source={classifier_source!r}.")
    source_columns = {"encoder": "encoder_embedding", "last_hidden_layer": "last_hidden_layer_embedding", "head": "head_output"}
    if source not in source_columns and column is None:
        raise ValueError(f"Analysis embedding_source={source!r} is unsupported without an explicit embedding_column; supported sources={sorted(source_columns)!r}.")
    vector_column = column if column is not None else source_columns[source]
    if not isinstance(vector_column, str) or not vector_column:
        raise ValueError(f"Analysis embedding column must be a non-empty string, got {vector_column!r}.")
    training = payload.get("training_config")
    configured = training.get("precomputed_embeddings_path") if isinstance(training, Mapping) else None
    if configured is not None:
        # Training configs serialize paths relative to the project working
        # directory; unlike provenance paths, they are not relative to the
        # version directory containing configs_used.json.
        directory = _resolve(configured, Path.cwd())
    else:
        checkpoint = training.get("checkpoint_path") if isinstance(training, Mapping) else None
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError(f"Captured config {path} has neither training_config.precomputed_embeddings_path nor checkpoint_path; cannot locate cached vectors.")
        directory = _resolve(checkpoint, Path.cwd()).parent / "precomputed_embeddings"
    if not directory.is_dir():
        raise FileNotFoundError(f"Embedding cache directory {directory} from {path} does not exist.")
    # The analysis representation is deliberately independent from the
    # classifier representation.  For example, an encoder-input MLP can be
    # stratified by the same predicted molecular head used for TabPFN/XGBoost;
    # metadata records both sources so this is never presented as classifier input.
    return directory, vector_column, classifier_source


def _normal_embedding_inputs(
    root: Path,
    record: Mapping[str, Any],
    split: str,
    source: str,
    column: str | None = None,
) -> tuple[Path, Path, str, str]:
    directory, vector_column, classifier_source = _embedding_cache(record, source, column)
    cache = directory / f"{('val' if split == 'validation' else split)}_embeddings.parquet"
    if not cache.is_file():
        raise FileNotFoundError(f"Missing normal predicted embedding cache {cache} for split={split!r}.")
    annotation = _split_dir(root, record, split)
    return cache, annotation, vector_column, classifier_source


def _normal_embeddings(root: Path, record: Mapping[str, Any], split: str, source: str, column: str | None = None) -> tuple[pl.DataFrame, str]:
    cache, annotation, vector_column, classifier_source = _normal_embedding_inputs(root, record, split, source, column)
    frame = pl.read_parquet(cache)
    if "spectrum_id" not in frame.columns or vector_column not in frame.columns:
        raise ValueError(f"Embedding cache {cache} missing spectrum_id/{vector_column}; columns={frame.columns!r}.")
    if frame["spectrum_id"].n_unique() != frame.height:
        raise ValueError(f"Embedding cache {cache} contains duplicate spectrum_id values.")
    mapped = frame.join(_mapping(annotation, key="spectrum_id"), on="spectrum_id", how="left", validate="m:1")
    if mapped["base_inchikey"].null_count():
        raise ValueError(f"Normal embedding cache {cache} has unmapped spectrum IDs: {mapped.filter(pl.col('base_inchikey').is_null()).head(3)['spectrum_id'].to_list()!r}.")
    return pool_predicted_embeddings(mapped.select(["base_inchikey", vector_column]).rename({vector_column: "embedding"})), classifier_source


def _true_embedding_inputs(record: Mapping[str, Any], root: Path, split: str) -> tuple[Path, Path, Path, str, str]:
    reverse_path = Path(str(record["version_path"])) / "reverse_ablation_provenance.json"
    payload = _json_mapping(reverse_path)
    target_key = split if split != "validation" else "val"
    targets = payload.get("target_parquet_splits")
    if not isinstance(targets, Mapping) or not isinstance(targets.get(target_key), Mapping):
        raise ValueError(f"Reverse provenance {reverse_path} lacks declared target_parquet_splits[{target_key!r}].")
    entry = targets[target_key]
    raw_embedding = entry.get("embedding") if isinstance(entry, Mapping) else None
    if not isinstance(raw_embedding, str):
        raise ValueError(f"Reverse provenance {reverse_path} has invalid embedding target path={raw_embedding!r}.")
    # Reverse provenance records target paths as training-time process paths;
    # relative values follow the project working directory, not the version dir.
    target_path = _resolve(raw_embedding, Path.cwd())
    if not target_path.is_file():
        raise FileNotFoundError(f"Declared reverse embedding target parquet does not exist: {target_path}.")
    embedding_annotation = payload.get("embedding_annotation")
    if not isinstance(embedding_annotation, str) or not embedding_annotation:
        raise ValueError(f"Reverse provenance {reverse_path} lacks embedding_annotation.")
    vector_column = annotation_column_name(embedding_annotation)
    annotation = _split_dir(root, record, split)
    return reverse_path, target_path, annotation, vector_column, embedding_annotation


def _true_embeddings(record: Mapping[str, Any], root: Path, split: str) -> pl.DataFrame:
    reverse_path, target_path, annotation, vector_column, _ = _true_embedding_inputs(record, root, split)
    target = pl.read_parquet(target_path)
    required = {"mol_label", vector_column}
    missing = sorted(required - set(target.columns))
    if missing:
        raise ValueError(f"Reverse target {target_path} missing columns={missing!r}; columns={target.columns!r}.")
    mapping = _mapping(annotation, key="mol_label")
    target = target.join(mapping, on="mol_label", how="left", validate="m:1")
    if target["base_inchikey"].null_count():
        raise ValueError(f"Reverse target {target_path} has unmapped mol_label values: {target.filter(pl.col('base_inchikey').is_null()).head(3)['mol_label'].to_list()!r}.")
    rows = []
    for molecule, group in target.group_by("base_inchikey", maintain_order=True):
        identifier = molecule[0]
        vectors = [_vector(value, identifier=identifier, field=vector_column) for value in group[vector_column].to_list()]
        if len({vector.size for vector in vectors}) != 1:
            raise ValueError(f"Reverse target vectors have inconsistent dimensions for molecule={identifier!r}.")
        reference = vectors[0]
        if any(not np.allclose(reference, vector, rtol=0.0, atol=1e-7) for vector in vectors[1:]):
            raise ValueError(f"Reverse target contains inconsistent duplicate true vectors for molecule={identifier!r}: values={[v.tolist() for v in vectors]!r}.")
        rows.append({"base_inchikey": identifier, "true_embedding": reference.tolist(), "target_row_count": len(vectors)})
    return pl.DataFrame(rows)


def _normalization_command(root: Path) -> str:
    """Return the supported normalization command for one artifact root."""
    return f"pixi run python -m src.analysis.multiple_seeds --root {root.resolve()} --phase normalize"


def _prediction_rows(
    root: Path,
    record: Mapping[str, Any],
    split: str,
    *,
    root_role: str = "normal",
) -> pl.DataFrame:
    seed = int(record["seed"]); path = root / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
    command = _normalization_command(root)
    role = f"{root_role} artifact root"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing normalized predictions for phase={record['phase']!r}, seed={seed} in {role}: {path}. "
            f"Run `{command}` after the phase artifacts exist "
            f"(including mlp_on_head when analyzing that model); refusing to recompute analysis inputs."
        )
    frame = pl.read_parquet(path)
    required = {"method", "split", "base_inchikey", "class", "label", "valid", "prediction"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Normalized predictions {path} missing columns={missing!r}; columns={frame.columns!r}.")
    result = frame.filter((pl.col("method") == str(record["phase"])) & (pl.col("split").replace({"val": "validation"}) == split))
    if result.is_empty():
        raise ValueError(
            f"No normalized rows for method={record['phase']!r}, seed={seed}, split={split!r} "
            f"in {role} {path}. The normalized artifact may be stale or the phase may be absent. "
            f"Run `{command}` after the phase artifacts exist (including mlp_on_head when analyzing that model)."
        )
    label = result.get_column("label")
    if label.dtype != pl.Boolean and not label.dtype.is_integer():
        raise ValueError(
            f"Normalized predictions {path} has unsupported label dtype for method={record['phase']!r}, "
            f"seed={seed}, split={split!r}: dtype={label.dtype!r}, expected Boolean or integer 0/1, "
            f"values={label.head(10).to_list()!r}."
        )
    if label.null_count():
        raise ValueError(
            f"Normalized predictions {path} has null labels for method={record['phase']!r}, seed={seed}, "
            f"split={split!r}: null_count={label.null_count()}, values={label.head(10).to_list()!r}."
        )
    canonical_label = label.cast(pl.Int64)
    invalid = result.filter(~pl.col("label").cast(pl.Int64).is_in([0, 1]))
    if not invalid.is_empty():
        raise ValueError(
            f"Normalized predictions {path} has non-binary labels for method={record['phase']!r}, seed={seed}, "
            f"split={split!r}: invalid_values={invalid.get_column('label').unique().to_list()!r}, "
            f"sample_rows={invalid.head(10).to_dicts()!r}."
        )
    # Normalization's validated contract usually already emits Int64 labels,
    # but published analysis rows must not inherit a Boolean upstream dtype.
    return result.with_columns(canonical_label.alias("label"))


def _validate_prediction_pair(normal: pl.DataFrame, reverse: pl.DataFrame, *, model: str, seed: int, split: str) -> None:
    keys = ["base_inchikey", "class"]
    for side, frame in (("normal", normal), ("reverse", reverse)):
        duplicate = frame.group_by(keys).len().filter(pl.col("len") != 1)
        if not duplicate.is_empty():
            raise ValueError(f"{side.title()} predictions have duplicate molecule/class rows for model={model!r}, seed={seed}, split={split!r}; examples={duplicate.head(3).to_dicts()!r}.")
        required = keys + ["label", "valid", "prediction"]
        if any(frame.get_column(column).null_count() for column in required):
            raise ValueError(f"{side.title()} predictions contain null paired fields for model={model!r}, seed={seed}, split={split!r}; columns={required!r}.")
    left = normal.select(keys + ["label", "valid"]).sort(keys)
    right = reverse.select(keys + ["label", "valid"]).sort(keys)
    if left.to_dicts() != right.to_dicts():
        raise ValueError(f"Normal/reverse labels or valid masks differ for model={model!r}, seed={seed}, split={split!r}; normal_rows={left.to_dicts()[:3]!r}, reverse_rows={right.to_dicts()[:3]!r}.")


def metrics_by_bin(rows: pl.DataFrame, *, predictions: str, bins: int) -> pl.DataFrame:
    required = {"bin", "base_inchikey", "label", "valid", predictions}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Metric rows missing columns={missing!r}; columns={rows.columns!r}.")
    result: list[dict[str, Any]] = []
    for bin_number, group in rows.group_by("bin", maintain_order=True):
        rates = _rates(group.rename({predictions: "prediction"}))
        result.append({"bin": int(bin_number[0]), "n_molecules": group["base_inchikey"].n_unique(), "n_rows": group.height, **rates})
    return pl.DataFrame(result).sort("bin")


def _configured_representation(model_name: Any, mapping: Mapping[str, Any]) -> tuple[str, str | None]:
    """Read the analysis vector independently from the classifier input."""
    source_values = [mapping[key] for key in ("analysis_embedding_source", "embedding_source") if key in mapping]
    if not source_values:
        raise ValueError(f"Model {model_name!r} must explicitly define analysis_embedding_source (or legacy embedding_source).")
    if any(not isinstance(value, str) or not value for value in source_values):
        raise ValueError(f"Model {model_name!r} has invalid analysis embedding source values={source_values!r}.")
    if len(set(source_values)) != 1:
        raise ValueError(f"Model {model_name!r} disagrees on analysis embedding source: values={source_values!r}.")
    column_values = [mapping[key] for key in ("analysis_embedding_column", "embedding_column") if key in mapping]
    if any(not isinstance(value, str) or not value for value in column_values):
        raise ValueError(f"Model {model_name!r} has invalid analysis embedding column values={column_values!r}.")
    if len(set(column_values)) > 1:
        raise ValueError(f"Model {model_name!r} disagrees on analysis embedding column: values={column_values!r}.")
    return source_values[0], (column_values[0] if column_values else None)


def _compare_split_identity(normal: Mapping[str, Any], reverse: Mapping[str, Any], *, model: str, seed: int) -> None:
    fields = ("schema", "publication_id", "manifest_id", "molecule_key", "class_order_digest", "annotation_width", "assignment_digest")
    mismatches = {
        field: {"normal": normal.get(field), "reverse": reverse.get(field)}
        for field in fields
        if normal.get(field) != reverse.get(field)
    }
    if mismatches:
        raise ValueError(f"Normal/reverse split identities differ for model={model!r}, seed={seed}: {mismatches!r}.")


def _cache_input_provenance(
    *,
    model: str,
    seed: int,
    split: str,
    normal_root: Path,
    reverse_root: Path,
    normal_record: Mapping[str, Any],
    reverse_record: Mapping[str, Any],
    normal_phase: str,
    reverse_phase: str,
    source: str,
    column: str | None,
    normal_prediction_path: Path,
    reverse_prediction_path: Path,
    normal_manifest_path: Path,
    reverse_manifest_path: Path,
    normal_provenance: tuple[Path, Mapping[str, Any]],
    reverse_provenance: tuple[Path, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the complete identity of the inputs used to calculate cosine bins."""
    normal_cache, normal_annotation, vector_column, classifier_source = _normal_embedding_inputs(
        normal_root, normal_record, split, source, column
    )
    reverse_path, target_path, reverse_annotation, target_vector_column, target_identity = _true_embedding_inputs(
        reverse_record, reverse_root, split
    )
    files = {
        "normal_manifest_path": normal_manifest_path,
        "reverse_manifest_path": reverse_manifest_path,
        "normal_config_path": Path(str(normal_record["version_path"])) / "configs_used.json",
        "normal_prediction_path": normal_prediction_path,
        "reverse_prediction_path": reverse_prediction_path,
        "normal_split_annotation_path": normal_annotation,
        "reverse_split_annotation_path": reverse_annotation,
        "normal_embedding_cache_path": normal_cache,
        "reverse_provenance_path": reverse_path,
        "reverse_target_path": target_path,
    }
    digests = {name: _file_digest(path) for name, path in files.items()}
    return {
        "model": model,
        "seed": seed,
        "split": split,
        "normal_phase": normal_phase,
        "reverse_phase": reverse_phase,
        "normal_attempt_id": str(normal_record["attempt_id"]),
        "normal_phase_digest": str(normal_record["phase_digest"]),
        "reverse_attempt_id": str(reverse_record["attempt_id"]),
        "reverse_phase_digest": str(reverse_record["phase_digest"]),
        "analysis_embedding_source": source,
        "analysis_embedding_column": column or {"encoder": "encoder_embedding", "last_hidden_layer": "last_hidden_layer_embedding", "head": "head_output"}.get(source, source),
        "classifier_embedding_source": classifier_source,
        "reverse_embedding_annotation": target_identity,
        "reverse_target_vector_column": target_vector_column,
        "normal_split_provenance": normal_provenance[1],
        "reverse_split_provenance": reverse_provenance[1],
        **{f"{name}_digest": digest for name, digest in digests.items()},
        **{f"{name}": str(path) for name, path in files.items()},
        "normal_embedding_vector_column": vector_column,
    }


def run(config_path: str | Path, *, bins_override: int | None = None, force: bool = False) -> Path:
    config_file = Path(config_path).resolve(); config = yaml.safe_load(config_file.read_text())
    if not isinstance(config, Mapping):
        raise ValueError(f"Analysis config must be a mapping, got {config!r}.")
    bins = bins_override if bins_override is not None else config.get("bins", 4)
    if not isinstance(bins, int) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}.")
    for required in ("normal_root", "reverse_root"):
        if not isinstance(config.get(required), str) or not config[required]:
            raise ValueError(f"Analysis config requires non-empty string {required!r}.")
    # Repository configs conventionally use project-root-relative artifact
    # paths, while captured provenance paths are resolved independently.
    normal_root = _resolve(config["normal_root"], Path.cwd())
    reverse_root = _resolve(config["reverse_root"], Path.cwd())
    mappings = config.get("models")
    if not isinstance(mappings, Mapping) or not mappings:
        raise ValueError(f"Config requires non-empty models mapping, got {mappings!r}.")
    splits = config.get("splits", ["validation", "test"])
    if not isinstance(splits, list) or not splits or any(x not in ("val", "validation", "test") for x in splits):
        raise ValueError(f"splits must be a non-empty list containing val/validation/test, got {splits!r}.")
    output = _resolve(config.get("output", "analysis/predicted_embedding_bins"), normal_root)
    configured_force = config.get("force", False)
    if not isinstance(configured_force, bool):
        raise ValueError(f"force must be boolean when present, got {configured_force!r}.")
    force = force or configured_force
    all_cosines: list[pl.DataFrame] = []; metric_rows: list[dict[str, Any]] = []; class_metric_rows: list[dict[str, Any]] = []; prediction_row_frames: list[pl.DataFrame] = []; used: list[dict[str, Any]] = []
    # Molecule-level cosine values are sufficient to assign a new number of
    # equal-count bins. Reuse them when configured inputs match, while F1 is
    # always recomputed from persisted per-row predictions below.
    cached_cosines: pl.DataFrame | None = None
    cached_inputs: list[Mapping[str, Any]] = []
    cached_cosine_path = output / "molecule_bins.parquet"
    cached_metadata_path = output / "metadata.json"
    if cached_cosine_path.exists() or cached_metadata_path.exists():
        if not cached_cosine_path.exists() or not cached_metadata_path.exists():
            raise FileNotFoundError(
                f"Existing predicted-embedding artifacts are incomplete: cosine={cached_cosine_path.exists()}, metadata={cached_metadata_path.exists()}."
            )
        cached_metadata = _json_mapping(cached_metadata_path)
        prior_inputs = cached_metadata.get("inputs")
        prior_bins = cached_metadata.get("bins")
        # Older metadata did not attest the underlying files.  Treat it as an
        # unusable cache and recompute rather than silently reusing its cosine
        # values; the producer will publish a new attestation below.
        cached_input_keys = {
            "model", "seed", "split", "normal_phase", "reverse_phase",
            "normal_attempt_id", "normal_phase_digest", "reverse_attempt_id", "reverse_phase_digest",
            "analysis_embedding_source", "analysis_embedding_column", "classifier_embedding_source",
            "reverse_embedding_annotation", "reverse_target_vector_column",
            "normal_split_provenance", "reverse_split_provenance",
            "normal_embedding_cache_path_digest", "reverse_target_path_digest",
            "normal_prediction_path_digest", "reverse_prediction_path_digest",
            "normal_manifest_path_digest", "reverse_manifest_path_digest",
            "normal_config_path_digest",
            "normal_split_annotation_path_digest", "reverse_split_annotation_path_digest",
            "reverse_provenance_path_digest",
        }
        valid_metadata = isinstance(prior_inputs, list) and isinstance(prior_bins, int) and prior_bins >= 1
        valid_metadata = valid_metadata and all(
            isinstance(item, Mapping) and cached_input_keys.issubset(item) for item in (prior_inputs or [])
        )
        if valid_metadata:
            cached_cosines = pl.read_parquet(cached_cosine_path)
            cached_required = {"model", "seed", "split", "base_inchikey", "cosine_similarity", "spectrum_count", "target_row_count"}
            missing_cached = sorted(cached_required - set(cached_cosines.columns))
            if missing_cached:
                cached_cosines = None
            elif isinstance(prior_inputs, list):
                cached_inputs = list(prior_inputs)
    for model_name, mapping in mappings.items():
        if not isinstance(mapping, Mapping) or not isinstance(mapping.get("normal_phase"), str) or not isinstance(mapping.get("reverse_phase"), str):
            raise ValueError(f"Model {model_name!r} must define string normal_phase and reverse_phase mappings.")
        source, column = _configured_representation(model_name, mapping)
        normal_manifest = _json_mapping(normal_root / "experiment_manifest.json"); reverse_manifest = _json_mapping(reverse_root / "experiment_manifest.json")
        # Seeds are an experiment contract, not necessarily duplicated in the
        # manifest.  Published manifests may carry them in experiment.yaml,
        # audit events, or completed attempts.
        nseeds = list(_configured_seeds(normal_manifest, normal_root, {}))
        rseeds = list(_configured_seeds(reverse_manifest, reverse_root, {}))
        if nseeds != rseeds:
            raise ValueError(f"Normal/reverse configured seeds differ for model={model_name!r}: normal={nseeds!r}, reverse={rseeds!r}.")
        for seed in nseeds:
            normal_record = _attempt(normal_root, mapping["normal_phase"], seed); reverse_record = _attempt(reverse_root, mapping["reverse_phase"], seed)
            normal_provenance = _validated_split_provenance(normal_root, normal_record)
            reverse_provenance = _validated_split_provenance(reverse_root, reverse_record)
            if normal_provenance is None or reverse_provenance is None:
                raise ValueError(f"Model {model_name!r}, seed={seed} lacks validated normal/reverse split provenance: normal={normal_provenance is not None}, reverse={reverse_provenance is not None}.")
            _compare_split_identity(normal_provenance[1], reverse_provenance[1], model=str(model_name), seed=seed)
            for split in splits:
                canonical_split = "validation" if split == "val" else split
                normal_predictions = _prediction_rows(normal_root, normal_record, canonical_split, root_role="normal")
                reverse_predictions = _prediction_rows(reverse_root, reverse_record, canonical_split, root_role="reverse")
                _validate_prediction_pair(normal_predictions, reverse_predictions, model=str(model_name), seed=seed, split=canonical_split)
                normal_prediction_path = normal_root / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
                reverse_prediction_path = reverse_root / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
                cache_input = _cache_input_provenance(
                    model=str(model_name), seed=seed, split=canonical_split,
                    normal_root=normal_root, reverse_root=reverse_root,
                    normal_record=normal_record, reverse_record=reverse_record,
                    normal_phase=mapping["normal_phase"], reverse_phase=mapping["reverse_phase"],
                    source=source, column=column,
                    normal_prediction_path=normal_prediction_path,
                    reverse_prediction_path=reverse_prediction_path,
                    normal_manifest_path=normal_root / "experiment_manifest.json",
                    reverse_manifest_path=reverse_root / "experiment_manifest.json",
                    normal_provenance=normal_provenance, reverse_provenance=reverse_provenance,
                )
                cached_group = None
                cache_matches = any(item == cache_input for item in cached_inputs)
                if cached_cosines is not None and cache_matches:
                    cached_group = cached_cosines.filter(
                        (pl.col("model") == str(model_name))
                        & (pl.col("seed") == seed)
                        & (pl.col("split") == canonical_split)
                    )
                    if cached_group.is_empty():
                        cached_group = None
                prediction_molecules = set(normal_predictions["base_inchikey"].unique().to_list())
                classifier_source = cache_input["classifier_embedding_source"]
                if cached_group is not None:
                    predicted_molecules = set(cached_group["base_inchikey"].to_list())
                    if prediction_molecules != predicted_molecules:
                        raise ValueError(f"Normal prediction and cached embedding molecule sets differ for model={model_name!r}, seed={seed}, split={canonical_split!r}: predictions={sorted(prediction_molecules)!r}, embeddings={sorted(predicted_molecules)!r}.")
                    # Reassign individual molecules using their persisted exact
                    # cosine values; metrics are recomputed from predictions.
                    molecules = equal_count_bins(cached_group.select(["base_inchikey", "cosine_similarity", "spectrum_count", "target_row_count"]), bins=bins)
                else:
                    predicted, classifier_source = _normal_embeddings(normal_root, normal_record, canonical_split, source, column)
                    true = _true_embeddings(reverse_record, reverse_root, canonical_split)
                    predicted_molecules = set(predicted["base_inchikey"].to_list())
                    if prediction_molecules != predicted_molecules:
                        raise ValueError(f"Normal prediction and cached embedding molecule sets differ for model={model_name!r}, seed={seed}, split={canonical_split!r}: predictions={sorted(prediction_molecules)!r}, embeddings={sorted(predicted_molecules)!r}.")
                    if predicted["base_inchikey"].n_unique() != true["base_inchikey"].n_unique() or predicted_molecules != set(true["base_inchikey"].to_list()):
                        raise ValueError(f"Normal predicted and reverse true embedding molecule sets differ for model={model_name!r}, seed={seed}, split={canonical_split!r}: predicted={predicted['base_inchikey'].to_list()!r}, true={true['base_inchikey'].to_list()!r}.")
                    molecules = predicted.join(true, on="base_inchikey", how="left", validate="1:1")
                    scores = [cosine_similarity(a, b, identifier=i) for i, a, b in zip(molecules["base_inchikey"], molecules["predicted_embedding"], molecules["true_embedding"])]
                    molecules = equal_count_bins(molecules.with_columns(pl.Series("cosine_similarity", scores)), bins=bins)
                molecules = molecules.with_columns([pl.lit(str(model_name)).alias("model"), pl.lit(seed).alias("seed"), pl.lit(canonical_split).alias("split")]).select(["model", "seed", "split", "base_inchikey", "cosine_similarity", "bin", "bin_lower", "bin_upper", "bin_count", "spectrum_count", "target_row_count"])
                all_cosines.append(molecules)
                normal_join = normal_predictions.join(molecules.select(["base_inchikey", "bin", "bin_lower", "bin_upper", "bin_count"]), on="base_inchikey", how="left", validate="m:1")
                reverse_join = reverse_predictions.join(molecules.select(["base_inchikey", "bin", "bin_lower", "bin_upper", "bin_count"]), on="base_inchikey", how="left", validate="m:1")
                if normal_join["bin"].null_count() or reverse_join["bin"].null_count():
                    raise ValueError(f"Missing cosine bin join for model={model_name!r}, seed={seed}, split={canonical_split!r}.")
                for side, joined in (("normal", normal_join), ("reverse", reverse_join)):
                    prediction_row_frames.append(
                        joined.select(["base_inchikey", "class", "label", "valid", "prediction"]).with_columns([
                            pl.lit(str(model_name)).alias("model"),
                            pl.lit(seed).alias("seed"),
                            pl.lit(canonical_split).alias("split"),
                            pl.lit(side).alias("comparison"),
                        ]).select(["model", "seed", "split", "comparison", "base_inchikey", "class", "label", "valid", "prediction"])
                    )
                    for row in metrics_by_bin(joined, predictions="prediction", bins=bins).to_dicts():
                        metric_rows.append({"model": str(model_name), "seed": seed, "split": canonical_split, "comparison": side, **row})
                    for (bin_number, class_name), group in joined.group_by(["bin", "class"], maintain_order=True):
                        class_metric_rows.append({"model": str(model_name), "seed": seed, "split": canonical_split, "comparison": side, "bin": int(bin_number), "class": class_name, "n_molecules": group["base_inchikey"].n_unique(), "n_rows": group.height, **_rates(group)})
                used.append(cache_input)
    if not all_cosines:
        raise ValueError("No model/split/seed analyses were produced.")
    cosine_frame = pl.concat(all_cosines, how="vertical_relaxed").sort(["model", "seed", "split", "bin", "base_inchikey"])
    metric_frame = pl.DataFrame(metric_rows).sort(["model", "seed", "split", "bin", "comparison"])
    class_metric_frame = pl.DataFrame(class_metric_rows).sort(["model", "seed", "split", "bin", "comparison", "class"])
    prediction_rows_frame = (
        pl.concat(prediction_row_frames, how="vertical_relaxed")
        .with_columns(pl.col("label").cast(pl.Int64))
        .sort(["model", "seed", "split", "comparison", "base_inchikey", "class"])
    )
    artifacts = [output / "molecule_bins.parquet", output / "metrics_by_bin.csv", output / "metrics_by_bin.parquet", output / "per_class_metrics_by_bin.csv", output / "per_class_metrics_by_bin.parquet", output / "prediction_rows.parquet", output / "metadata.json"]
    if not force:
        existing = [str(path) for path in artifacts if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing analysis artifacts={existing!r}; pass force=true or --force.")
    _atomic_frame(output / "molecule_bins.parquet", cosine_frame, force=force)
    _atomic_csv(output / "metrics_by_bin.csv", metric_frame, force=force)
    _atomic_frame(output / "metrics_by_bin.parquet", metric_frame, force=force)
    _atomic_csv(output / "per_class_metrics_by_bin.csv", class_metric_frame, force=force)
    _atomic_frame(output / "per_class_metrics_by_bin.parquet", class_metric_frame, force=force)
    _atomic_frame(output / "prediction_rows.parquet", prediction_rows_frame, force=force)
    _atomic_json(output / "metadata.json", {"bins": bins, "binning": "equal-count; sorted by (cosine_similarity, base_inchikey)", "prediction_rows": {"file": "prediction_rows.parquet", "columns": prediction_rows_frame.columns, "paired_by": ["model", "seed", "split", "base_inchikey", "class"], "comparisons": ["normal", "reverse"]}, "splits": splits, "inputs": used}, force=force)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run(args.config, bins_override=args.bins, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
