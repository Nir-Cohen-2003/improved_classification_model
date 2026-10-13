"""Class-wise cosine accuracy distributions for cached multi-seed embeddings."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl
import yaml

from src.analysis.predicted_embedding_cosine import cosine_similarity
from src.analysis.predicted_embedding_data import digest
from src.data.mol_annotation import FLAT_CLASSES

_METRICS = ("mean", "median", "min", "max", "p10", "p25", "p50", "p75", "p90")
_LEVEL_ORDER = {"spectrum": 0, "molecule": 1}


def _resolve(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _atomic(path: Path, writer: Any, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing analysis artifact {path}; pass --force.")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_frame(path: Path, frame: pl.DataFrame, *, force: bool) -> None:
    _atomic(path, frame.write_parquet, force=force)


def _write_json(path: Path, value: Any, *, force: bool) -> None:
    _atomic(path, lambda target: target.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n"), force=force)


def _stats(values: list[float], *, seed: int, sample_level: str, class_name: str) -> dict[str, Any]:
    if not values:
        raise ValueError(f"Cannot calculate empty accuracy distribution: seed={seed}, sample_level={sample_level!r}, class={class_name!r}.")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"Accuracy distribution contains non-finite values: seed={seed}, sample_level={sample_level!r}, class={class_name!r}, values={values[:5]!r}.")
    percentiles = np.percentile(array, [10, 25, 50, 75, 90])
    return {
        "sample_level": sample_level,
        "seed": seed,
        "class": class_name,
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "p10": float(percentiles[0]),
        "p25": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p75": float(percentiles[3]),
        "p90": float(percentiles[4]),
    }


def _load_mapping(path: Path, molecule_key: str = "base_inchikey") -> pl.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing captured test split mapping {path}.")
    frame = pl.read_parquet(path)
    required = {"spectrum_id", molecule_key}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Captured test split mapping {path} is missing columns={missing!r}; columns={frame.columns!r}.")
    selected = frame.select(["spectrum_id", molecule_key])
    if selected.null_count().row(0) != (0, 0) or selected["spectrum_id"].n_unique() != selected.height:
        raise ValueError(f"Captured test split mapping {path} has null/duplicate IDs; rows={selected.height}, unique_spectrum_ids={selected['spectrum_id'].n_unique()}.")
    if selected[molecule_key].null_count():
        raise ValueError(f"Captured test split mapping {path} has null molecule keys; molecule_key={molecule_key!r}, null_count={selected[molecule_key].null_count()}.")
    return selected


def _vector_matrix(values: list[Any], *, path: Path, column: str, dimension: int, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} {path} column={column!r} is not a rectangular numeric matrix: sample={values[:2]!r}.") from exc
    if matrix.ndim != 2 or matrix.shape != (len(values), dimension):
        raise ValueError(f"{label} {path} column={column!r} has shape={matrix.shape!r}; expected=({len(values)}, {dimension}).")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} {path} column={column!r} contains non-finite values; sample={values[:2]!r}.")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        bad = np.flatnonzero((~np.isfinite(norms)) | (norms == 0))[:5].tolist()
        raise ValueError(f"{label} {path} column={column!r} contains zero/non-finite vector norms at row_indices={bad!r}.")
    return matrix


def _load_vectors(path: Path, id_column: str, vector_column: str, dimension: int, label: str) -> pl.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} parquet {path}.")
    frame = pl.read_parquet(path)
    missing = sorted({id_column, vector_column} - set(frame.columns))
    if missing:
        raise ValueError(f"{label} {path} is missing columns={missing!r}; columns={frame.columns!r}.")
    if frame[id_column].null_count() or frame[id_column].n_unique() != frame.height:
        raise ValueError(f"{label} {path} has null/duplicate {id_column}; rows={frame.height}, unique={frame[id_column].n_unique()}.")
    _vector_matrix(frame[vector_column].to_list(), path=path, column=vector_column, dimension=dimension, label=label)
    return frame


def _authoritative_positive_memberships(
    split_dir: Path, split_manifest: Mapping[str, Any], seed: int, split: str
) -> dict[str, set[Any]]:
    """Return positive molecule classes from the captured test annotations.

    The normalized prediction artifact is deliberately not consulted here: it
    is a model output and can omit classes or molecules independently of the
    authoritative split labels.
    """
    if split != "test":
        raise ValueError(f"Authoritative class membership requires split='test'; seed={seed}, split={split!r}.")
    classes = split_manifest.get("flat_classes")
    if not isinstance(classes, list) or classes != list(FLAT_CLASSES):
        raise ValueError(
            f"Captured split manifest {split_dir / 'split_manifest.json'} has invalid flat_classes order/content: "
            f"recorded={classes!r}, expected={list(FLAT_CLASSES)!r}."
        )
    molecule_key = split_manifest.get("molecule_key")
    if not isinstance(molecule_key, str) or not molecule_key:
        raise ValueError(
            f"Captured split manifest {split_dir / 'split_manifest.json'} has invalid molecule_key={molecule_key!r}."
        )
    path = split_dir / "test_base.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing authoritative captured test annotations for seed={seed}: {path}.")
    schema = pl.scan_parquet(path).collect_schema()
    required = {molecule_key, "universal_all_classes"}
    missing = sorted(required - set(schema.names()))
    if missing:
        raise ValueError(
            f"Authoritative test annotations {path} are missing columns={missing!r}; "
            f"available={schema.names()!r}, molecule_key={molecule_key!r}."
        )
    annotation_dtype = schema["universal_all_classes"]
    if not isinstance(annotation_dtype, pl.Array) or annotation_dtype.shape != (len(classes),):
        raise ValueError(
            f"Authoritative test annotations {path} have universal_all_classes dtype={annotation_dtype!r}; "
            f"expected fixed Array with shape={(len(classes),)} for class order={classes!r}."
        )
    frame = pl.read_parquet(path).select([molecule_key, "universal_all_classes"])
    if frame[molecule_key].null_count():
        raise ValueError(
            f"Authoritative test annotations {path} have null molecule keys: "
            f"molecule_key={molecule_key!r}, null_count={frame[molecule_key].null_count()}."
        )
    values = np.asarray(frame["universal_all_classes"].to_list(), dtype=np.float64)
    if values.shape != (frame.height, len(classes)):
        raise ValueError(
            f"Authoritative test annotation matrix has shape={values.shape!r}; "
            f"expected={(frame.height, len(classes))!r}, path={path}."
        )
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(
            f"Authoritative test annotations contain invalid class values: path={path}, "
            f"expected finite values in [0, 1], shape={values.shape!r}, sample={frame.head(3).to_dicts()!r}."
        )
    grouped = frame.group_by(molecule_key).agg(
        [pl.col("universal_all_classes").arr.get(index).max().alias(f"_class_{index}") for index in range(len(classes))]
    )
    output: dict[str, set[Any]] = {}
    for index, class_name in enumerate(classes):
        positives = grouped.filter(pl.col(f"_class_{index}") > 0.5).get_column(molecule_key).to_list()
        if positives:
            output[class_name] = set(positives)
    if not output:
        raise ValueError(f"Authoritative test annotations {path} contain no positive classes for seed={seed}.")
    return output


def _completed_records(manifest: Mapping[str, Any], phase: str) -> list[Mapping[str, Any]]:
    attempts = manifest.get("attempts")
    if not isinstance(attempts, Mapping):
        raise ValueError(f"Analysis manifest attempts must be a mapping; value={attempts!r}.")
    records = [record for record in attempts.values() if isinstance(record, Mapping) and record.get("status") == "completed"]
    return [record for record in records if record.get("phase") == phase]


def _cache_versions(
    root: Path, manifest: Mapping[str, Any], phase: str, seeds: list[int]
) -> dict[int, tuple[Path, Path, str]]:
    """Select one cache and its attested source-checkpoint identity per seed."""
    exact = _completed_records(manifest, phase)
    by_seed: dict[int, list[tuple[Path, Path, str]]] = {}

    def add_candidate(seed: int, version: Path, checkpoint: Path, declared_sha: Any, record: Mapping[str, Any]) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Manifest-selected embedding checkpoint is missing: seed={seed}, checkpoint={checkpoint}, record={record!r}."
            )
        actual_sha = digest(checkpoint)
        if declared_sha is not None and declared_sha != actual_sha:
            raise ValueError(
                f"Manifest-selected embedding checkpoint digest mismatch: seed={seed}, checkpoint={checkpoint}, "
                f"declared={declared_sha!r}, actual={actual_sha!r}, record={record!r}."
            )
        by_seed.setdefault(seed, []).append((version, checkpoint, actual_sha))

    for record in exact:
        seed = record.get("seed")
        raw_version = record.get("version_path")
        if type(seed) is not int or not isinstance(raw_version, str) or not raw_version:
            raise ValueError(f"Completed phase record has invalid seed/version_path: phase={phase!r}, record={record!r}.")
        version = Path(raw_version).expanduser().resolve()
        raw_checkpoint = record.get("checkpoint_path")
        checkpoint = (
            Path(raw_checkpoint).expanduser().resolve()
            if isinstance(raw_checkpoint, str) and raw_checkpoint
            else version / "best_model.ckpt"
        )
        add_candidate(seed, version, checkpoint, record.get("checkpoint_sha256"), record)
    if not exact:
        # Generic analysis manifests retain classifier attempts, whose binding
        # is the attested upstream pretraining checkpoint containing this cache.
        attempts = manifest.get("attempts")
        if not isinstance(attempts, Mapping):
            raise ValueError(f"Analysis manifest attempts must be a mapping; value={attempts!r}.")
        for record in attempts.values():
            if not isinstance(record, Mapping) or record.get("status") != "completed":
                continue
            seed = record.get("seed")
            binding = record.get("binding")
            checkpoint_value = binding.get("checkpoint_path") if isinstance(binding, Mapping) else None
            checkpoint_sha = binding.get("checkpoint_sha256") if isinstance(binding, Mapping) else None
            if checkpoint_value is None:
                # Direct-source discovery retains the trainer marker fields
                # rather than rebuilding the runner's binding mapping.
                checkpoint_value = record.get("upstream_checkpoint")
                checkpoint_sha = record.get("upstream_checkpoint_sha256")
            if type(seed) is int:
                if not isinstance(checkpoint_value, str) or not checkpoint_value:
                    continue
                if not isinstance(checkpoint_sha, str) or not checkpoint_sha:
                    raise ValueError(
                        f"Completed attempt lacks checkpoint SHA-256 provenance: seed={seed}, "
                        f"checkpoint={checkpoint_value!r}, record={record!r}."
                    )
                checkpoint = Path(checkpoint_value).expanduser().resolve()
                add_candidate(seed, checkpoint.parent, checkpoint, checkpoint_sha, record)
    selected: dict[int, tuple[Path, Path, str]] = {}
    for seed in seeds:
        candidates = sorted(set(by_seed.get(seed, [])), key=lambda item: tuple(map(str, item)))
        if len(candidates) != 1:
            raise ValueError(
                f"Could not identify exactly one embedding-cache version/checkpoint for seed={seed}, phase={phase!r}; "
                f"candidates={[{'version': str(v), 'checkpoint_path': str(p), 'checkpoint_sha256': s} for v, p, s in candidates]!r}, "
                f"manifest_root={root}."
            )
        selected[seed] = candidates[0]
    return selected


def _validate_config(config: Mapping[str, Any], config_path: Path) -> None:
    required = {"schema_version", "analysis_root", "phase", "split", "embedding_source", "embedding_column", "embedding_dimension", "target_annotation", "target_embedding_column", "output", "force"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Embedding accuracy config {config_path} is missing required keys={missing!r}; no defaults are applied.")
    unknown = sorted(set(config) - required)
    if unknown:
        raise ValueError(f"Embedding accuracy config {config_path} contains unknown keys={unknown!r}; allowed keys={sorted(required)!r}.")
    if config["schema_version"] != 1:
        raise ValueError(f"Unsupported embedding accuracy config schema_version={config['schema_version']!r}; expected 1, path={config_path}.")
    for key in ("analysis_root", "phase", "embedding_source", "embedding_column", "target_annotation", "target_embedding_column", "output"):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"Embedding accuracy config key={key!r} must be a non-empty string; value={config[key]!r}, path={config_path}.")
    if config["split"] != "test":
        raise ValueError(f"Embedding accuracy currently requires split='test'; got split={config['split']!r}, path={config_path}.")
    if config["embedding_source"] != "head" or config["embedding_column"] != "head_output":
        raise ValueError(f"Embedding accuracy requires embedding_source='head' and embedding_column='head_output'; got source={config['embedding_source']!r}, column={config['embedding_column']!r}.")
    dimension = config["embedding_dimension"]
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError(f"Embedding accuracy embedding_dimension must be a positive integer; got {dimension!r}, path={config_path}.")
    if not isinstance(config["force"], bool):
        raise ValueError(f"Embedding accuracy force must be boolean; got {config['force']!r}, path={config_path}.")


def run(config_path: str | Path, *, analysis_root: str | Path | None = None, force: bool = False) -> Path:
    config_file = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(config_file.read_text())
    if not isinstance(raw, Mapping):
        raise ValueError(f"Embedding accuracy config must be a mapping: path={config_file}, value={raw!r}.")
    config = dict(raw)
    _validate_config(config, config_file)
    root = _resolve(analysis_root if analysis_root is not None else config["analysis_root"], Path.cwd())
    manifest_path = root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing analysis manifest required for seed/attempt discovery: {manifest_path}.")
    manifest = json.loads(manifest_path.read_text())
    if not isinstance(manifest, Mapping):
        raise ValueError(f"Analysis manifest must be a mapping: path={manifest_path}, value={manifest!r}.")
    raw_seeds = manifest.get("seeds")
    if not isinstance(raw_seeds, list) or not raw_seeds or any(type(seed) is not int or seed < 0 for seed in raw_seeds) or len(set(raw_seeds)) != len(raw_seeds):
        raise ValueError(f"Analysis manifest seeds must be unique non-negative integers: path={manifest_path}, seeds={raw_seeds!r}.")
    seeds = sorted(raw_seeds)
    output = _resolve(config["output"], root)
    effective_force = force or config["force"]
    output_names = [
        "per_spectrum.parquet", "per_spectrum.json", "per_molecule.parquet", "per_molecule.json",
        "per_spectrum_summary.parquet", "per_spectrum_summary.json", "per_molecule_summary.parquet", "per_molecule_summary.json", "metadata.json",
    ]
    existing = [str(output / name) for name in output_names if (output / name).exists()]
    if existing and not effective_force:
        raise FileExistsError(f"Refusing to overwrite existing embedding accuracy artifacts={existing!r}; pass --force.")
    versions = _cache_versions(root, manifest, config["phase"], seeds)
    spectrum_rows: list[dict[str, Any]] = []
    molecule_rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    dimension = config["embedding_dimension"]
    for seed in seeds:
        version, checkpoint_path, checkpoint_sha256 = versions[seed]
        cache_dir = version / "precomputed_embeddings"
        cache_manifest_path = cache_dir / "manifest.json"
        if not cache_manifest_path.is_file():
            raise FileNotFoundError(f"Missing embedding cache manifest for seed={seed}: {cache_manifest_path}.")
        cache_manifest = json.loads(cache_manifest_path.read_text())
        if not isinstance(cache_manifest, Mapping):
            raise ValueError(f"Embedding cache manifest must be a mapping: path={cache_manifest_path}, value={cache_manifest!r}.")
        # The cache manifest's representation fields describe its primary vector,
        # while this analysis may intentionally consume an auxiliary persisted
        # column such as ``head_output``.  Validate the configured column's
        # vectors directly below instead of comparing it with the primary fields.
        cache_checkpoint_path = cache_manifest.get("checkpoint_path")
        cache_checkpoint_sha256 = cache_manifest.get("checkpoint_sha256")
        expected_checkpoint_path = str(checkpoint_path)
        if cache_checkpoint_path != expected_checkpoint_path or cache_checkpoint_sha256 != checkpoint_sha256:
            raise ValueError(
                f"Embedding cache checkpoint provenance mismatch: seed={seed}, manifest={cache_manifest_path}, "
                f"cache_checkpoint_path={cache_checkpoint_path!r}, expected_checkpoint_path={expected_checkpoint_path!r}, "
                f"cache_checkpoint_sha256={cache_checkpoint_sha256!r}, expected_checkpoint_sha256={checkpoint_sha256!r}."
            )
        split_dir_value = cache_manifest.get("split_dir")
        if not isinstance(split_dir_value, str) or not split_dir_value:
            raise ValueError(f"Embedding cache manifest lacks non-empty split_dir: seed={seed}, path={cache_manifest_path}.")
        split_dir = _resolve(split_dir_value, Path.cwd())
        mapping_path = split_dir / "test_base.parquet"
        target_path = split_dir / config["target_annotation"] / "test.parquet"
        cache_path = cache_dir / "test_embeddings.parquet"
        split_manifest_path = split_dir / "split_manifest.json"
        if not split_manifest_path.is_file():
            raise FileNotFoundError(f"Missing captured split manifest for seed={seed}: {split_manifest_path}.")
        split_manifest = json.loads(split_manifest_path.read_text())
        if not isinstance(split_manifest, Mapping):
            raise ValueError(f"Captured split manifest must be a mapping: seed={seed}, path={split_manifest_path}, value={split_manifest!r}.")
        split_provenance_fields = {
            "split_manifest_schema": "schema",
            "split_publication_id": "publication_id",
            "split_manifest_id": "manifest_id",
            "split_assignment_digest": "assignment_digest",
        }
        for cache_field, split_field in split_provenance_fields.items():
            cache_value = cache_manifest.get(cache_field)
            expected_value = split_manifest.get(split_field)
            if cache_field not in cache_manifest or split_field not in split_manifest or cache_value != expected_value:
                raise ValueError(
                    f"Embedding cache split provenance mismatch: seed={seed}, cache_manifest={cache_manifest_path}, "
                    f"split_manifest={split_manifest_path}, field={cache_field!r}, "
                    f"actual={cache_value!r}, expected={expected_value!r}."
                )
        raw_molecule_key = split_manifest.get("molecule_key")
        if not isinstance(raw_molecule_key, str) or not raw_molecule_key:
            raise ValueError(f"Captured split manifest has invalid molecule_key={raw_molecule_key!r}: seed={seed}, path={split_manifest_path}.")
        molecule_key = raw_molecule_key
        memberships = _authoritative_positive_memberships(split_dir, split_manifest, seed, config["split"])
        mapping = _load_mapping(mapping_path, molecule_key)
        predicted = _load_vectors(cache_path, "spectrum_id", config["embedding_column"], dimension, "Predicted embedding cache")
        target = _load_vectors(target_path, "spectrum_id", config["target_embedding_column"], dimension, "Target embedding annotation")
        ids = set(mapping["spectrum_id"].to_list())
        pred_ids = set(predicted["spectrum_id"].to_list())
        target_ids = set(target["spectrum_id"].to_list())
        if pred_ids != target_ids:
            raise ValueError(
                f"Predicted and target test spectrum ID coverage differs for seed={seed}: "
                f"mapping_rows={len(ids)}, predicted_rows={len(pred_ids)}, target_rows={len(target_ids)}, "
                f"predicted_only_vs_target={sorted(pred_ids-target_ids)[:5]!r}, "
                f"target_only_vs_predicted={sorted(target_ids-pred_ids)[:5]!r}."
            )
        unmapped_ids = pred_ids - ids
        if unmapped_ids:
            raise ValueError(
                f"Predicted and target test spectrum IDs are absent from the canonical mapping for seed={seed}: "
                f"mapping_rows={len(ids)}, predicted_rows={len(pred_ids)}, target_rows={len(target_ids)}, "
                f"unmapped_vector_ids={len(unmapped_ids)}, examples={sorted(unmapped_ids)[:5]!r}."
            )
        excluded_mapping_ids = ids - pred_ids
        # Alias both vectors before joining: a configured target column may
        # intentionally equal the prediction column, and relying on Polars'
        # duplicate-column suffix would make the cosine operands ambiguous.
        predicted_column = "__embedding_accuracy_predicted"
        target_column = "__embedding_accuracy_target"
        predicted_for_join = predicted.select(
            ["spectrum_id", pl.col(config["embedding_column"]).alias(predicted_column)]
        )
        target_for_join = target.select(
            ["spectrum_id", pl.col(config["target_embedding_column"]).alias(target_column)]
        )
        joined = mapping.join(predicted_for_join, on="spectrum_id", how="inner", validate="1:1").join(
            target_for_join, on="spectrum_id", how="inner", validate="1:1"
        )
        spectrum_ids = joined["spectrum_id"].to_list()
        predicted_matrix = _vector_matrix(
            joined[predicted_column].to_list(),
            path=cache_path,
            column=config["embedding_column"],
            dimension=dimension,
            label="Predicted embedding cache",
        )
        target_matrix = _vector_matrix(
            joined[target_column].to_list(),
            path=target_path,
            column=config["target_embedding_column"],
            dimension=dimension,
            label="Target embedding annotation",
        )
        spectrum_norms = np.linalg.norm(predicted_matrix, axis=1)
        target_norms = np.linalg.norm(target_matrix, axis=1)
        spectrum_scores_by_index = np.einsum("ij,ij->i", predicted_matrix, target_matrix) / (spectrum_norms * target_norms)
        if not np.isfinite(spectrum_scores_by_index).all():
            bad = np.flatnonzero(~np.isfinite(spectrum_scores_by_index))[:5].tolist()
            raise ValueError(f"Spectrum cosine produced non-finite values for seed={seed}, row_indices={bad!r}, cache={cache_path}, target={target_path}.")
        indices_by_molecule: dict[Any, list[int]] = {}
        target_by_molecule: dict[Any, np.ndarray] = {}
        for index, (spectrum_id, molecule, target_vector) in enumerate(zip(spectrum_ids, joined[molecule_key].to_list(), target_matrix)):
            previous = target_by_molecule.get(molecule)
            if previous is not None and not np.array_equal(previous, target_vector):
                raise ValueError(f"Target vectors disagree within molecule={molecule!r}, seed={seed}, target={target_path}, spectrum_id={spectrum_id!r}.")
            target_by_molecule[molecule] = target_vector
            indices_by_molecule.setdefault(molecule, []).append(index)
        for class_name, molecules in sorted(memberships.items()):
            spectrum_scores: list[float] = []
            molecule_scores: list[float] = []
            for molecule in sorted(molecules, key=str):
                indices = indices_by_molecule.get(molecule)
                if indices is None:
                    raise ValueError(f"Positive class molecule is absent from captured test mapping: seed={seed}, class={class_name!r}, base_inchikey={molecule!r}, mapping={mapping_path}.")
                spectrum_scores.extend(float(value) for value in spectrum_scores_by_index[indices])
                averaged_prediction = np.mean(predicted_matrix[indices], axis=0)
                molecule_scores.append(cosine_similarity(averaged_prediction, target_by_molecule[molecule], identifier=f"{seed}/test/{molecule}"))
            spectrum_rows.append(_stats(spectrum_scores, seed=seed, sample_level="spectrum", class_name=class_name))
            molecule_rows.append(_stats(molecule_scores, seed=seed, sample_level="molecule", class_name=class_name))
        inputs.append({"seed": seed, "version": str(version), "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": checkpoint_sha256, "cache_manifest": str(cache_manifest_path), "cache_manifest_sha256": digest(cache_manifest_path), "cache": str(cache_path), "cache_sha256": digest(cache_path), "mapping": str(mapping_path), "mapping_sha256": digest(mapping_path), "target": str(target_path), "target_sha256": digest(target_path), "split_manifest": str(split_manifest_path), "split_manifest_sha256": digest(split_manifest_path), "spectrum_count": mapping.height, "evaluated_spectrum_count": len(pred_ids), "excluded_mapping_spectrum_count": len(excluded_mapping_ids), "positive_classes": len(memberships)})
    spectrum_rows.sort(key=lambda row: (_LEVEL_ORDER[row["sample_level"]], row["class"], row["seed"]))
    molecule_rows.sort(key=lambda row: (_LEVEL_ORDER[row["sample_level"]], row["class"], row["seed"]))
    def aggregate(rows: list[dict[str, Any]], level: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        classes = sorted({row["class"] for row in rows})
        for class_name in classes:
            subset = [row for row in rows if row["class"] == class_name]
            item: dict[str, Any] = {"sample_level": level, "class": class_name, "seed_count": len(subset)}
            for metric in _METRICS:
                values = np.asarray([row[metric] for row in subset], dtype=np.float64)
                item[f"{metric}_avg"] = float(np.mean(values))
                item[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            result.append(item)
        return result
    spectrum_summary = aggregate(spectrum_rows, "spectrum")
    molecule_summary = aggregate(molecule_rows, "molecule")
    spectrum_frame = pl.DataFrame(spectrum_rows).sort(["sample_level", "class", "seed"])
    molecule_frame = pl.DataFrame(molecule_rows).sort(["sample_level", "class", "seed"])
    spectrum_summary_frame = pl.DataFrame(spectrum_summary).sort(["sample_level", "class"])
    molecule_summary_frame = pl.DataFrame(molecule_summary).sort(["sample_level", "class"])
    _write_frame(output / "per_spectrum.parquet", spectrum_frame, force=effective_force)
    _write_json(output / "per_spectrum.json", spectrum_rows, force=effective_force)
    _write_frame(output / "per_molecule.parquet", molecule_frame, force=effective_force)
    _write_json(output / "per_molecule.json", molecule_rows, force=effective_force)
    _write_frame(output / "per_spectrum_summary.parquet", spectrum_summary_frame, force=effective_force)
    _write_json(output / "per_spectrum_summary.json", spectrum_summary, force=effective_force)
    _write_frame(output / "per_molecule_summary.parquet", molecule_summary_frame, force=effective_force)
    _write_json(output / "per_molecule_summary.json", molecule_summary, force=effective_force)
    metadata = {"schema_version": 1, "analysis_config": {"path": str(config_file), "sha256": digest(config_file)}, "analysis_root": str(root), "phase": config["phase"], "split": config["split"], "seeds": seeds, "embedding": {"source": config["embedding_source"], "column": config["embedding_column"], "dimension": dimension}, "target": {"annotation": config["target_annotation"], "column": config["target_embedding_column"]}, "definitions": {"spectrum": "Each test spectrum is one sample; cosine(predicted head_output, target annotation embedding) is summarized within each positive class and seed.", "molecule": "Each test molecule is one sample; predicted head_output vectors are averaged within molecule before one cosine against its target annotation embedding is calculated.", "class_membership": "Ground-truth positive classes are derived from the captured test_base.parquet universal_all_classes annotations in the authoritative split manifest class order.", "cross_seed": "Per-seed statistics are averaged across seeds; SD is sample SD with ddof=1."}, "metrics": list(_METRICS), "inputs": inputs, "outputs": output_names}
    _write_json(output / "metadata.json", metadata, force=effective_force)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--analysis-root", help="Override config analysis_root (used by the generic analyzer).")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run(args.config, analysis_root=args.analysis_root, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
