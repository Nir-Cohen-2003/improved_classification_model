"""Standalone test false-positive similarity report for multiple-seed runs."""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from parallel_rdkit import FingerprintParams, cross_similarity

from src.analysis import multiple_seeds as ms
from src.analysis.classwise_fbeta import apply_classwise_fbeta, validate_beta
from src.analysis.multiple_seed_fbeta_report import _validate_data

OUTPUT_SCHEMA = {
    "model": pl.String, "seed": pl.Int64, "split": pl.String, "class": pl.String,
    "base_inchikey": pl.String, "smiles": pl.String, "score": pl.Float64,
    "beta": pl.Float64, "threshold": pl.Float64,
    "mean_tanimoto_distance": pl.Float64, "min_tanimoto_distance": pl.Float64,
    "train_positive_count": pl.Int64, "split_manifest_id": pl.String,
}


def _atomic_parquet(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.write_parquet(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _beta_token(beta: float) -> str:
    return repr(float(beta)).replace(".", "p").replace("+", "plus").replace("-", "minus")


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "std": None, "p10": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values), "mean": float(np.mean(array)), "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else None,
        "p10": float(np.quantile(array, 0.1, method="linear")),
        "p90": float(np.quantile(array, 0.9, method="linear")),
    }


def _across_seed_statistics(summaries: Sequence[Mapping[str, Any]], metric: str) -> dict[str, dict[str, float | None]]:
    statistics: dict[str, dict[str, float | None]] = {}
    for statistic in ("mean", "median", "std", "p10", "p90"):
        values = [summary[metric][statistic] for summary in summaries if summary[metric][statistic] is not None]
        statistics[statistic] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    return statistics


def _source_inventory(root: Path, models: Sequence[str]) -> tuple[dict[str, Mapping[str, Any]], list[str]]:
    collection = ms.collect_sources(root)
    inventory = collection["attempts"]
    available = sorted({str(record["phase"]) for record in inventory.values()})
    if models == ["all"]:
        selected = available
    else:
        selected = list(models)
        if "all" in selected or not selected or len(set(selected)) != len(selected):
            raise ValueError(f"--models requires either the sole selector 'all' or a nonempty unique list; got {selected!r}.")
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise ValueError(f"Unknown model IDs={unknown!r}; available={available!r}; discovery diagnostics={collection['skipped']!r}.")
    selected_records = {}
    errors = []
    for model in selected:
        records = {int(record["seed"]): record for record in inventory.values() if str(record["phase"]) == model}
        if not records:
            errors.append(f"model={model!r} has no validated attempt")
        selected_records[model] = records
    # A skipped direct source is relevant when its directory identifies a selected model.
    for diagnostic in collection["skipped"]:
        phase = diagnostic.get("phase")
        source = Path(str(diagnostic.get("source", ""))).resolve()
        direct_shape = ms._direct_seed_shape(source.name)
        if direct_shape is not None:
            phase = direct_shape[1]
        elif phase is not None and source.parent == root:
            # Child-manifest diagnostics may carry either the raw local phase
            # or collect_sources' already source-qualified identity.
            namespace = f"{source.name}/"
            if not str(phase).startswith(namespace):
                phase = f"{namespace}{phase}"
        diagnostic_seed = diagnostic.get("seed")
        if direct_shape is not None and diagnostic_seed is None:
            diagnostic_seed = direct_shape[0]
        if phase in selected:
            # A skipped/incomplete newer version is harmless when discovery
            # retained a complete attempt for that same seed/model.
            if diagnostic_seed is None or int(diagnostic_seed) not in selected_records.get(str(phase), {}):
                errors.append(f"selected source diagnostic: {diagnostic!r}")
    if errors:
        raise ValueError("Cannot publish selected model inventory: " + "; ".join(errors))
    return selected_records, selected


def _annotations(path: Path, payload: Mapping[str, Any], *, seed: int, model: str) -> tuple[dict[str, dict[str, Any]], list[str]]:
    classes = payload["flat_classes"]
    molecule_key = payload["molecule_key"]
    if not isinstance(classes, list) or not classes or len(set(classes)) != len(classes):
        raise ValueError(f"Invalid flat_classes in captured split {path}, seed={seed}, model={model}: {classes!r}.")
    if not isinstance(molecule_key, str) or not molecule_key:
        raise ValueError(f"Invalid molecule_key in captured split {path}, seed={seed}, model={model}: {molecule_key!r}.")
    membership: dict[str, dict[str, Any]] = {}
    for split in ("train", "test"):
        source = path / f"{split}_base.parquet"
        schema = pl.scan_parquet(source).collect_schema()
        required = {molecule_key, "base_inchikey", "smiles", "universal_all_classes"}
        missing = sorted(required - set(schema.names()))
        if missing:
            raise ValueError(f"Captured {split} annotations {source} missing {missing!r}; columns={schema.names()!r}.")
        annotation_type = schema["universal_all_classes"]
        if not isinstance(annotation_type, pl.Array) or annotation_type.shape != (len(classes),):
            raise ValueError(f"Captured annotations {source} have class array dtype={annotation_type!r}; expected Array({len(classes)}).")
        columns = list(dict.fromkeys([molecule_key, "base_inchikey", "smiles", "universal_all_classes"]))
        frame = pl.read_parquet(source, columns=columns)
        if frame[molecule_key].null_count() or frame["base_inchikey"].null_count():
            raise ValueError(f"Captured annotations {source} contain null molecule identity: key={molecule_key!r}.")
        values = np.asarray(frame["universal_all_classes"].to_list(), dtype=np.float64)
        if values.shape != (frame.height, len(classes)) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"Malformed class annotation matrix in {source}: shape={values.shape!r}, expected={(frame.height, len(classes))!r}.")
        # Each molecule must have a single authoritative identity and SMILES;
        # classes are OR/max pooled across spectra.
        for molecule, rows in frame.group_by(molecule_key, maintain_order=True):
            records = rows.to_dicts()
            bases = {str(row["base_inchikey"]) for row in records}
            smiles = {str(row["smiles"]).strip() for row in records if row["smiles"] is not None and str(row["smiles"]).strip()}
            vector = np.max(np.asarray([row["universal_all_classes"] for row in records], dtype=np.float64), axis=0)
            # Mapping consistency is enforced when a molecule is actually used
            # as a query/reference, not for unrelated annotations.
            membership[f"{split}:{next(iter(bases)) if len(bases) == 1 else str(molecule)}"] = {
                "smiles": next(iter(smiles)) if len(smiles) == 1 else None,
                "smiles_values": sorted(smiles), "base_values": sorted(bases),
                "labels": vector, "molecule": molecule,
            }
    return membership, list(classes)


def _distances(query_ids: list[str], query_smiles: list[str], reference_ids: list[str], reference_smiles: list[str], *, params: FingerprintParams, query_batch_size: int, reference_batch_size: int, context: str) -> list[tuple[float, float]]:
    if not reference_smiles:
        raise ValueError(f"No same-class training-positive reference molecules for false positives: {context}; query IDs={query_ids[:5]!r}.")
    output: list[tuple[float, float]] = []
    for query_start in range(0, len(query_smiles), query_batch_size):
        qsmiles = query_smiles[query_start:query_start + query_batch_size]
        qids = query_ids[query_start:query_start + query_batch_size]
        sums = np.zeros(len(qsmiles), dtype=np.float64)
        maxima = np.full(len(qsmiles), -np.inf, dtype=np.float64)
        for ref_start in range(0, len(reference_smiles), reference_batch_size):
            rsmiles = reference_smiles[ref_start:ref_start + reference_batch_size]
            result = cross_similarity(qsmiles, rsmiles, fp_params=params)
            if not result.left_valid.all() or not result.right_valid.all():
                invalid_queries = [qids[i] for i, valid in enumerate(result.left_valid) if not valid]
                invalid_refs = [reference_ids[ref_start + i] for i, valid in enumerate(result.right_valid) if not valid]
                raise ValueError(f"Invalid required SMILES in {context}: query IDs={invalid_queries[:10]!r}, reference IDs={invalid_refs[:10]!r}.")
            similarities = np.asarray(result.dense, dtype=np.float64)
            if not np.isfinite(similarities).all() or (similarities < 0).any() or (similarities > 1).any():
                raise ValueError(f"Native similarity returned invalid values in {context}: shape={similarities.shape!r}.")
            sums += np.sum(1.0 - similarities, axis=1, dtype=np.float64)
            maxima = np.maximum(maxima, np.max(similarities, axis=1))
        for total, maximum in zip(sums, maxima):
            mean_distance = float(total / len(reference_smiles))
            minimum_distance = float(1.0 - maximum)
            if not (math.isfinite(mean_distance) and math.isfinite(minimum_distance) and 0 <= minimum_distance <= mean_distance <= 1):
                raise ValueError(f"Invalid Tanimoto distances in {context}: mean={mean_distance!r}, minimum={minimum_distance!r}.")
            output.append((mean_distance, minimum_distance))
    return output


def run(root: str | Path, beta: float, models: Sequence[str], output: str | Path, radius: int = 3, query_batch_size: int = 256, reference_batch_size: int = 4096) -> tuple[Path, Path]:
    root = Path(root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    beta = validate_beta(beta)
    if type(radius) is not int or radius < 0:
        raise ValueError(f"Invalid Morgan radius={radius!r}; expected a nonnegative integer supported by parallel_rdkit.")
    if type(query_batch_size) is not int or type(reference_batch_size) is not int or query_batch_size <= 0 or reference_batch_size <= 0:
        raise ValueError(f"Invalid batch sizes: query_batch_size={query_batch_size}, reference_batch_size={reference_batch_size}; expected positive integers.")
    if ms._path_overlap(output, root):
        raise ValueError(f"Output={output} overlaps protected raw root={root}.")
    record_sets, selected = _source_inventory(root, list(models))
    for model in selected:
        for record in record_sets[model].values():
            if ms._path_overlap(output, Path(str(record["version_path"]))):
                raise ValueError(f"Output={output} overlaps selected source version={record['version_path']}.")
    params = FingerprintParams(fp_type="morgan", fpSize=2048, radius=radius)
    output_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    annotation_cache: dict[tuple[str, str], tuple[dict[str, dict[str, Any]], list[str], dict[str, Any]]] = {}
    for model in selected:
        for seed, record in sorted(record_sets[model].items()):
            version = Path(str(record["version_path"])).resolve()
            record_root = Path(str(record.get("source_root", root))).resolve()
            canonical = ms.load_prediction_record(record_root, record, evaluated_splits={"validation", "test"})
            validated = _validate_data(canonical, version / "predictions", seed, root)
            validated = validated.filter(pl.col("method") == model)
            evaluated, calibrations = apply_classwise_fbeta(validated, seed=seed, method=model, betas={"fbeta": beta})
            provenance = ms._validated_split_provenance(record_root, record)
            if provenance is None:
                raise ValueError(f"Missing validated captured split provenance for seed={seed}, model={model}, version={version}.")
            split_dir, split_payload = provenance
            cache_key = (str(split_dir.resolve()), str(split_payload["manifest_id"]))
            if cache_key not in annotation_cache:
                annotations, classes = _annotations(split_dir, split_payload, seed=seed, model=model)
                annotation_cache[cache_key] = (annotations, classes, split_payload)
            annotations, classes, split_payload = annotation_cache[cache_key]
            class_names = evaluated.get_column("class").unique(maintain_order=True).to_list()
            for class_name in class_names:
                if class_name not in classes:
                    raise ValueError(f"Prediction class={class_name!r} absent from captured manifest class names for seed={seed}, model={model}.")
                index = classes.index(class_name)
                test = evaluated.filter((pl.col("split") == "test") & pl.col("valid") & (pl.col("class") == class_name))
                fp = test.filter((pl.col("label") == 0) & pl.col("analysis_prediction_fbeta"))
                ref_records = [value for key, value in annotations.items() if key.startswith("train:") and value["labels"][index] > 0.5]
                # Preserve evaluated zero-FP groups and reference counts without
                # requiring unused reference identities or SMILES to be valid.
                group_key = (model, str(class_name))
                groups[group_key].append({"seed": seed, "fp_rows": []})
                if fp.is_empty():
                    continue
                malformed_refs = [value for value in ref_records if len(value["base_values"]) != 1 or len(value["smiles_values"]) != 1]
                if malformed_refs:
                    raise ValueError(f"Malformed required TRAIN-positive identity/SMILES in seed={seed}, model={model}, class={class_name!r}, molecule IDs={[value['molecule'] for value in malformed_refs[:10]]!r}.")
                reference_ids = [str(value["molecule"]) for value in ref_records]
                reference_smiles = [value["smiles"] for value in ref_records]
                query_ids = fp.get_column("base_inchikey").cast(pl.String).to_list()
                query_records = [annotations.get(f"test:{identity}") for identity in query_ids]
                missing = [identity for identity, item in zip(query_ids, query_records) if item is None]
                if missing:
                    raise ValueError(f"Missing authoritative test SMILES mappings for seed={seed}, model={model}, class={class_name!r}, molecule IDs={missing[:10]!r}.")
                malformed_queries = [identity for identity, item in zip(query_ids, query_records) if len(item["base_values"]) != 1 or len(item["smiles_values"]) != 1]
                if malformed_queries:
                    raise ValueError(f"Contradictory/missing required TEST molecule identity or SMILES in seed={seed}, model={model}, class={class_name!r}, molecule IDs={malformed_queries[:10]!r}.")
                query_smiles = [item["smiles"] for item in query_records]
                distances = _distances(query_ids, query_smiles, reference_ids, reference_smiles, params=params, query_batch_size=query_batch_size, reference_batch_size=reference_batch_size, context=f"seed={seed}, model={model}, class={class_name!r}")
                threshold = next((item["threshold"] for item in calibrations if item["class"] == class_name and item["metric"] == "fbeta"), None)
                for row, annotation, (mean_distance, min_distance) in zip(fp.to_dicts(), query_records, distances):
                    entry = {
                        "model": model, "seed": seed, "split": "test", "class": str(class_name),
                        "base_inchikey": str(row["base_inchikey"]), "smiles": annotation["smiles"],
                        "score": float(row["score"]), "beta": beta, "threshold": threshold,
                        "mean_tanimoto_distance": mean_distance, "min_tanimoto_distance": min_distance,
                        "train_positive_count": len(reference_smiles), "split_manifest_id": str(split_payload["manifest_id"]),
                    }
                    output_rows.append(entry)
                    groups[group_key][-1]["fp_rows"].append(entry)
    frame = pl.DataFrame(output_rows, schema=OUTPUT_SCHEMA) if output_rows else pl.DataFrame(schema=OUTPUT_SCHEMA)
    if not frame.is_empty():
        frame = frame.sort(["model", "seed", "class", "base_inchikey"])
    distribution_rows = []
    for (model, class_name), seed_groups in sorted(groups.items()):
        fp_count = sum(len(item["fp_rows"]) for item in seed_groups)
        seed_summaries = [
            {metric: _summary([entry[metric] for entry in item["fp_rows"]]) for metric in ("mean_tanimoto_distance", "min_tanimoto_distance")}
            for item in seed_groups if item["fp_rows"]
        ]
        result: dict[str, Any] = {"model": model, "class": class_name, "fp_count": fp_count, "seed_count": len(seed_summaries)}
        for metric in ("mean_tanimoto_distance", "min_tanimoto_distance"):
            result[metric] = _across_seed_statistics(seed_summaries, metric)
        distribution_rows.append(result)
    payload = {"rows": distribution_rows}
    token = _beta_token(beta)
    parquet_path = output / f"false_positive_similarity_beta_{token}.parquet"
    json_path = output / f"false_positive_similarity_beta_{token}.json"
    _atomic_parquet(parquet_path, frame)
    _atomic_json(json_path, payload)
    return parquet_path, json_path
