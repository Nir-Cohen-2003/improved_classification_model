"""Similarity-stratified reporting for predicted-embedding classifiers.

This module intentionally consumes only published prediction, embedding-cache, and
reverse-ablation target artifacts.  It never runs inference or regenerates data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

from src.analysis.multiple_seeds import _rates, _validated_split_provenance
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


def _normal_embeddings(root: Path, record: Mapping[str, Any], split: str, source: str, column: str | None = None) -> tuple[pl.DataFrame, str]:
    directory, vector_column, classifier_source = _embedding_cache(record, source, column)
    cache = directory / f"{('val' if split == 'validation' else split)}_embeddings.parquet"
    if not cache.is_file():
        raise FileNotFoundError(f"Missing normal predicted embedding cache {cache} for split={split!r}.")
    frame = pl.read_parquet(cache)
    if "spectrum_id" not in frame.columns or vector_column not in frame.columns:
        raise ValueError(f"Embedding cache {cache} missing spectrum_id/{vector_column}; columns={frame.columns!r}.")
    if frame["spectrum_id"].n_unique() != frame.height:
        raise ValueError(f"Embedding cache {cache} contains duplicate spectrum_id values.")
    mapped = frame.join(_mapping(_split_dir(root, record, split), key="spectrum_id"), on="spectrum_id", how="left", validate="m:1")
    if mapped["base_inchikey"].null_count():
        raise ValueError(f"Normal embedding cache {cache} has unmapped spectrum IDs: {mapped.filter(pl.col('base_inchikey').is_null()).head(3)['spectrum_id'].to_list()!r}.")
    return pool_predicted_embeddings(mapped.select(["base_inchikey", vector_column]).rename({vector_column: "embedding"})), classifier_source


def _true_embeddings(record: Mapping[str, Any], root: Path, split: str) -> pl.DataFrame:
    reverse_path = Path(str(record["version_path"])) / "reverse_ablation_provenance.json"
    payload = _json_mapping(reverse_path)
    targets = payload.get("target_parquet_splits")
    if not isinstance(targets, Mapping) or not isinstance(targets.get(split if split != "validation" else "val"), Mapping):
        raise ValueError(f"Reverse provenance {reverse_path} lacks declared target_parquet_splits[{split!r}].")
    entry = targets.get(split if split != "validation" else "val")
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
    target = pl.read_parquet(target_path)
    required = {"mol_label", vector_column}
    missing = sorted(required - set(target.columns))
    if missing:
        raise ValueError(f"Reverse target {target_path} missing columns={missing!r}; columns={target.columns!r}.")
    mapping = _mapping(_split_dir(root, record, split), key="mol_label")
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


def _prediction_rows(root: Path, record: Mapping[str, Any], split: str) -> pl.DataFrame:
    seed = int(record["seed"]); path = root / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing normalized predictions for seed={seed}: {path}; refusing to recompute analysis inputs.")
    frame = pl.read_parquet(path)
    required = {"method", "split", "base_inchikey", "class", "label", "valid", "prediction"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Normalized predictions {path} missing columns={missing!r}; columns={frame.columns!r}.")
    result = frame.filter((pl.col("method") == str(record["phase"])) & (pl.col("split").replace({"val": "validation"}) == split))
    if result.is_empty():
        raise ValueError(f"No normalized rows for method={record['phase']!r}, seed={seed}, split={split!r} in {path}.")
    return result


def _validate_prediction_pair(normal: pl.DataFrame, reverse: pl.DataFrame, *, model: str, seed: int, split: str) -> None:
    keys = ["base_inchikey", "class"]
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
    all_cosines: list[pl.DataFrame] = []; metric_rows: list[dict[str, Any]] = []; class_metric_rows: list[dict[str, Any]] = []; used: list[dict[str, Any]] = []
    for model_name, mapping in mappings.items():
        if not isinstance(mapping, Mapping) or not isinstance(mapping.get("normal_phase"), str) or not isinstance(mapping.get("reverse_phase"), str):
            raise ValueError(f"Model {model_name!r} must define string normal_phase and reverse_phase mappings.")
        source, column = _configured_representation(model_name, mapping)
        normal_manifest = _json_mapping(normal_root / "experiment_manifest.json"); reverse_manifest = _json_mapping(reverse_root / "experiment_manifest.json")
        nseeds = sorted(int(x) for x in normal_manifest.get("seeds", [])); rseeds = sorted(int(x) for x in reverse_manifest.get("seeds", []))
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
                normal_predictions = _prediction_rows(normal_root, normal_record, canonical_split)
                reverse_predictions = _prediction_rows(reverse_root, reverse_record, canonical_split)
                _validate_prediction_pair(normal_predictions, reverse_predictions, model=str(model_name), seed=seed, split=canonical_split)
                predicted, classifier_source = _normal_embeddings(normal_root, normal_record, canonical_split, source, column)
                true = _true_embeddings(reverse_record, reverse_root, canonical_split)
                prediction_molecules = set(normal_predictions["base_inchikey"].unique().to_list())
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
                    for row in metrics_by_bin(joined, predictions="prediction", bins=bins).to_dicts():
                        metric_rows.append({"model": str(model_name), "seed": seed, "split": canonical_split, "comparison": side, **row})
                    for (bin_number, class_name), group in joined.group_by(["bin", "class"], maintain_order=True):
                        class_metric_rows.append({"model": str(model_name), "seed": seed, "split": canonical_split, "comparison": side, "bin": int(bin_number), "class": class_name, "n_molecules": group["base_inchikey"].n_unique(), "n_rows": group.height, **_rates(group)})
                used.append({"model": str(model_name), "seed": seed, "split": canonical_split, "normal_phase": mapping["normal_phase"], "reverse_phase": mapping["reverse_phase"], "analysis_embedding_source": source, "analysis_embedding_column": column or {"encoder": "encoder_embedding", "last_hidden_layer": "last_hidden_layer_embedding", "head": "head_output"}.get(source, source), "classifier_embedding_source": classifier_source})
    if not all_cosines:
        raise ValueError("No model/split/seed analyses were produced.")
    cosine_frame = pl.concat(all_cosines, how="vertical_relaxed").sort(["model", "seed", "split", "bin", "base_inchikey"])
    metric_frame = pl.DataFrame(metric_rows).sort(["model", "seed", "split", "bin", "comparison"])
    class_metric_frame = pl.DataFrame(class_metric_rows).sort(["model", "seed", "split", "bin", "comparison", "class"])
    artifacts = [output / "molecule_bins.parquet", output / "metrics_by_bin.csv", output / "metrics_by_bin.parquet", output / "per_class_metrics_by_bin.csv", output / "per_class_metrics_by_bin.parquet", output / "metadata.json"]
    if not force:
        existing = [str(path) for path in artifacts if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing analysis artifacts={existing!r}; pass force=true or --force.")
    _atomic_frame(output / "molecule_bins.parquet", cosine_frame, force=force)
    _atomic_csv(output / "metrics_by_bin.csv", metric_frame, force=force)
    _atomic_frame(output / "metrics_by_bin.parquet", metric_frame, force=force)
    _atomic_csv(output / "per_class_metrics_by_bin.csv", class_metric_frame, force=force)
    _atomic_frame(output / "per_class_metrics_by_bin.parquet", class_metric_frame, force=force)
    _atomic_json(output / "metadata.json", {"bins": bins, "binning": "equal-count; sorted by (cosine_similarity, base_inchikey)", "splits": splits, "inputs": used}, force=force)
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
