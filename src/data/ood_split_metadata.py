"""Versioned integrity metadata for canonical directed BitBirch OOD splits."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import polars as pl

MOLECULE_KEY = "base_inchikey"
SCHEMA = "directed-ordered-ood-pairs-v3"
NEGATIVE_CONTRACT = "primary-class-v2"
_BITBIRCH_FIELDS = (
    "threshold", "fp_kind", "fp_size", "branching_factor", "tolerance",
)
_TOP_FIELDS = {
    "schema", "splitting_method", "molecule_key", "negative_contract",
    "splitting_seed", "test_fraction", "validate_fraction", "bitbirch",
    "ood_class_pairs", "base_assignment_digest", "pairs",
}
_PAIR_FIELDS = {
    "pair", "a_class", "a_index", "b_class", "b_index",
    "n_ood_test_molecules", "n_ood_test_spectra",
    "n_ood_trainval_molecules", "n_ood_trainval_spectra",
}


def _digest(assignments: Mapping[str, int]) -> str:
    rows = sorted(((str(key), int(fold)) for key, fold in assignments.items()), key=lambda row: row[0])
    return hashlib.sha256(json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _base_assignment(path: Path) -> tuple[str, dict[str, list[int]]]:
    assignments: dict[str, int] = {}
    counts: dict[str, list[int]] = {}
    for fold, name in enumerate(("train", "val", "test")):
        parquet = path / f"{name}_base.parquet"
        if not parquet.is_file():
            raise FileNotFoundError(f"OOD split is missing required base artifact {parquet}")
        try:
            frame = pl.read_parquet(parquet, columns=[MOLECULE_KEY])
        except Exception as exc:
            raise ValueError(f"Cannot read OOD base artifact {parquet}: {exc}") from exc
        if MOLECULE_KEY not in frame.columns:
            raise ValueError(f"OOD base artifact {parquet} lacks fixed molecule key {MOLECULE_KEY!r}; columns={frame.columns}")
        if frame[MOLECULE_KEY].null_count():
            raise ValueError(f"OOD base artifact {parquet} contains null {MOLECULE_KEY!r} values")
        grouped = frame.group_by(MOLECULE_KEY).agg(pl.len().alias("spectra"))
        overlap = set(str(value) for value in grouped[MOLECULE_KEY].to_list()) & set(assignments)
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(f"OOD base artifacts overlap molecule assignments across folds; fold={name}, sample={sample}")
        for key in grouped[MOLECULE_KEY].to_list():
            assignments[str(key)] = fold
        counts[name] = [grouped.height, frame.height]
    return _digest(assignments), counts


def _config_payload(data_config: Any) -> dict[str, Any]:
    def required(name: str) -> Any:
        if isinstance(data_config, Mapping):
            if name not in data_config:
                raise ValueError(f"OOD provenance requires data_config.{name}; keys={sorted(data_config)}")
            return data_config[name]
        return getattr(data_config, name)
    return {
        "splitting_seed": int(required("splitting_seed")),
        "test_fraction": float(required("test_fraction")),
        "validate_fraction": float(required("val_fraction")),
        "bitbirch": {
            "threshold": float(required("bitbirch_threshold")),
            "fp_kind": required("bitbirch_fp_kind"),
            "fp_size": int(required("bitbirch_fp_size")),
            "branching_factor": int(required("bitbirch_branching_factor")),
            "tolerance": float(required("bitbirch_tolerance")),
        },
    }


def build_metadata(
    split_dir: Path,
    data_config: Any,
    ordered_pairs: Sequence[Sequence[str]],
    pair_metadata: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build complete metadata after all base and OOD artifacts are published."""
    path = Path(split_dir)
    digest, _counts = _base_assignment(path)
    payload = _config_payload(data_config)
    return {
        "schema": SCHEMA,
        "splitting_method": "bitbirch_ood",
        "molecule_key": MOLECULE_KEY,
        "negative_contract": NEGATIVE_CONTRACT,
        "splitting_seed": payload["splitting_seed"],
        "test_fraction": payload["test_fraction"],
        "validate_fraction": payload["validate_fraction"],
        "bitbirch": payload["bitbirch"],
        "ood_class_pairs": [list(pair) for pair in ordered_pairs],
        "base_assignment_digest": digest,
        "pairs": [dict(pair) for pair in pair_metadata],
    }


def validate_ood_cache(split_dir: Path, data_config: Any) -> dict[str, Any]:
    """Validate exact OOD provenance and every required integrity artifact."""
    path = Path(split_dir)
    metadata_path = path / "ood_meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Canonical OOD split {path} is missing {metadata_path}; rebuild the cache")
    ood_rows_path = path / "ood_test_base.parquet"
    if not ood_rows_path.is_file():
        raise FileNotFoundError(f"Canonical OOD split {path} is missing required artifact {ood_rows_path}; rebuild the cache")
    try:
        with metadata_path.open() as handle:
            metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot decode OOD metadata {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"OOD metadata {metadata_path} must be an object, got {type(metadata).__name__}")
    missing = sorted(_TOP_FIELDS - set(metadata))
    extra = sorted(set(metadata) - _TOP_FIELDS)
    if missing or extra:
        raise ValueError(f"OOD metadata {metadata_path} has incomplete schema; missing={missing}, extra={extra}")
    if metadata["schema"] != SCHEMA:
        raise ValueError(f"OOD metadata schema={metadata['schema']!r}, expected={SCHEMA!r}; old caches must be rebuilt")
    if metadata["splitting_method"] != "bitbirch_ood" or metadata["molecule_key"] != MOLECULE_KEY or metadata["negative_contract"] != NEGATIVE_CONTRACT:
        raise ValueError(f"OOD metadata has incompatible method/key/negative contract: method={metadata['splitting_method']!r}, key={metadata['molecule_key']!r}, negative_contract={metadata['negative_contract']!r}")
    expected = _config_payload(data_config)
    for field in ("splitting_seed", "test_fraction", "validate_fraction", "bitbirch"):
        if metadata[field] != expected[field]:
            raise ValueError(f"OOD metadata config mismatch for {field}: cached={metadata[field]!r}, active={expected[field]!r}")
    pairs = expected_pairs = ([list(pair) for pair in (data_config["ood_class_pairs"] if isinstance(data_config, Mapping) else data_config.ood_class_pairs)])
    if metadata["ood_class_pairs"] != expected_pairs:
        raise ValueError(f"OOD metadata ordered pairs mismatch: cached={metadata['ood_class_pairs']!r}, active={expected_pairs!r}")
    if not isinstance(metadata["pairs"], list) or len(metadata["pairs"]) != len(expected_pairs):
        raise ValueError(f"OOD metadata pair records must preserve every pair occurrence: records={metadata['pairs']!r}, pairs={expected_pairs!r}")
    digest, _counts = _base_assignment(path)
    if metadata["base_assignment_digest"] != digest:
        raise ValueError(f"OOD base assignment digest mismatch: cached={metadata['base_assignment_digest']!r}, actual={digest!r}; cache may be tampered")
    try:
        rows = pl.read_parquet(ood_rows_path)
        base_frames = [pl.read_parquet(path / f"{name}_base.parquet") for name in ("train", "val")]
        canonical_test = pl.read_parquet(path / "test_base.parquet")
    except Exception as exc:
        raise ValueError(f"Cannot read required OOD artifact {ood_rows_path} or canonical train/val/test base artifacts: {exc}") from exc
    for name, base_frame in zip(("train", "val"), base_frames):
        if "universal_all_classes" not in base_frame.columns:
            raise ValueError(f"OOD base artifact {path / (name + '_base.parquet')} lacks universal_all_classes required for pair provenance validation")
    if MOLECULE_KEY not in canonical_test.columns or "universal_all_classes" not in canonical_test.columns:
        raise ValueError(
            f"Canonical OOD test artifact {path / 'test_base.parquet'} must contain "
            f"{MOLECULE_KEY!r} and 'universal_all_classes'; columns={canonical_test.columns}"
        )
    if canonical_test[MOLECULE_KEY].null_count():
        raise ValueError(
            f"Canonical OOD test artifact {path / 'test_base.parquet'} contains null "
            f"{MOLECULE_KEY!r} values; rows={canonical_test.height}"
        )
    canonical_vectors: dict[str, Counter[tuple[float, ...]]] = defaultdict(Counter)
    canonical_rows = []
    for canonical_row in canonical_test.iter_rows(named=True):
        vector = tuple(float(value) for value in canonical_row["universal_all_classes"])
        key = str(canonical_row[MOLECULE_KEY])
        canonical_vectors[key][vector] += 1
        canonical_rows.append((key, vector))
    if MOLECULE_KEY in rows.columns and rows[MOLECULE_KEY].null_count():
        raise ValueError(f"OOD artifact {ood_rows_path} contains null {MOLECULE_KEY!r} values")
    required_row_columns = {MOLECULE_KEY, "universal_all_classes", "ood_pair_id", "ood_source_class", "ood_target_class", "ood_is_pure"}
    missing_columns = sorted(required_row_columns - set(rows.columns))
    if missing_columns:
        raise ValueError(f"OOD artifact {ood_rows_path} is missing required columns={missing_columns}; columns={rows.columns}")
    for pair_id, (pair, record) in enumerate(zip(expected_pairs, metadata["pairs"])):
        if set(record) != _PAIR_FIELDS:
            raise ValueError(f"OOD pair metadata {pair_id} has fields={sorted(record)}; expected={sorted(_PAIR_FIELDS)}")
        if record["pair"] != pair or record["a_class"] != pair[0] or record["b_class"] != pair[1]:
            raise ValueError(f"OOD pair metadata {pair_id} does not preserve ordered pair occurrence: record={record!r}, expected={pair!r}")
        subset = rows.filter(pl.col("ood_pair_id") == pair_id)
        if subset.height != record["n_ood_test_spectra"]:
            raise ValueError(f"OOD pair {pair_id} spectrum count mismatch: metadata={record['n_ood_test_spectra']}, actual={subset.height}")
        if subset.height and (set(subset["ood_source_class"].unique().to_list()) != {pair[1]} or set(subset["ood_target_class"].unique().to_list()) != {pair[0]}):
            raise ValueError(f"OOD pair {pair_id} row role metadata is inconsistent with pair={pair!r}")
        # Every persisted OOD row must be an exact row-level projection of the
        # canonical test split.  Validate keys and class vectors independently
        # of the base assignment digest so a forged OOD artifact cannot name a
        # different molecule or alter its annotations while keeping metadata
        # self-consistent.
        remaining_canonical_rows = {key: counts.copy() for key, counts in canonical_vectors.items()}
        for row_index, row in enumerate(subset.iter_rows(named=True)):
            key = str(row[MOLECULE_KEY])
            vector = tuple(float(value) for value in row["universal_all_classes"])
            available = remaining_canonical_rows.get(key)
            if available is None:
                raise ValueError(
                    f"OOD pair {pair_id} row {row_index} references molecule {key!r}, "
                    f"which is absent from canonical test_base.parquet {path / 'test_base.parquet'}; "
                    f"canonical_test_keys_sample={sorted(canonical_vectors)[:5]}"
                )
            if available[vector] == 0:
                canonical_vectors_for_key = sorted(available.elements())[:5]
                raise ValueError(
                    f"OOD pair {pair_id} row {row_index} class vector mismatch for molecule {key!r}: "
                    f"cached_vector={list(vector)!r}, canonical_vectors_sample={canonical_vectors_for_key!r}; "
                    f"artifact={ood_rows_path}, canonical_test={path / 'test_base.parquet'}"
                )
            available[vector] -= 1
            if len(vector) <= int(record["b_index"]) or vector[int(record["b_index"])] <= 0.5:
                raise ValueError(
                    f"OOD pair {pair_id} row {row_index} has no positive B-class association: "
                    f"pair={pair!r}, b_index={record['b_index']!r}, molecule={key!r}, vector={list(vector)!r}"
                )
        # Derive the complete expected projection from canonical test rows, not
        # from mutable pair counts.  The splitter emits every test spectrum
        # carrying B, once for each ordered pair occurrence, including repeated
        # pairs; compare the projection as a multiset so row omissions and
        # duplicate rows are both detected.
        expected_rows = []
        expected_vectors_by_molecule: dict[str, list[float]] = {}
        for key, vector in canonical_rows:
            if len(vector) <= int(record["b_index"]) or vector[int(record["b_index"])] <= 0.5:
                continue
            expected_rows.append((key, vector, pair_id, pair[1], pair[0]))
            if key not in expected_vectors_by_molecule:
                expected_vectors_by_molecule[key] = list(vector)
            else:
                expected_vectors_by_molecule[key] = [
                    max(old, value)
                    for old, value in zip(expected_vectors_by_molecule[key], vector)
                ]
        expected_rows = [
            row + (
                expected_vectors_by_molecule[row[0]][int(record["b_index"])] > 0.5
                and expected_vectors_by_molecule[row[0]][int(record["a_index"])] <= 0.5,
            )
            for row in expected_rows
        ]
        actual_rows = [
            (
                str(row[MOLECULE_KEY]),
                tuple(float(value) for value in row["universal_all_classes"]),
                int(row["ood_pair_id"]),
                row["ood_source_class"],
                row["ood_target_class"],
                bool(row["ood_is_pure"]),
            )
            for row in subset.iter_rows(named=True)
        ]
        expected_counter = Counter(expected_rows)
        actual_counter = Counter(actual_rows)
        if actual_counter != expected_counter:
            missing_rows = list((expected_counter - actual_counter).elements())[:5]
            unexpected_rows = list((actual_counter - expected_counter).elements())[:5]
            raise ValueError(
                f"OOD pair {pair_id} projection differs from canonical test_base.parquet: "
                f"expected_rows={len(expected_rows)}, actual_rows={len(actual_rows)}, "
                f"missing_rows={missing_rows!r}, unexpected_rows={unexpected_rows!r}"
            )
        vectors_by_molecule: dict[str, list[float]] = {}
        for row in subset.iter_rows(named=True):
            key = str(row[MOLECULE_KEY])
            vector = [float(value) for value in row["universal_all_classes"]]
            if key not in vectors_by_molecule:
                vectors_by_molecule[key] = vector
            else:
                vectors_by_molecule[key] = [max(old, value) for old, value in zip(vectors_by_molecule[key], vector)]
        for row in subset.iter_rows(named=True):
            vector = vectors_by_molecule[str(row[MOLECULE_KEY])]
            expected_pure = vector[int(record["b_index"])] > 0.5 and vector[int(record["a_index"])] <= 0.5
            if bool(row["ood_is_pure"]) != expected_pure:
                raise ValueError(f"OOD pair {pair_id} purity flag is inconsistent for molecule={row[MOLECULE_KEY]!r}: cached={row['ood_is_pure']!r}, expected={expected_pure!r}")
        molecules = subset[MOLECULE_KEY].n_unique()
        if molecules != record["n_ood_test_molecules"]:
            raise ValueError(f"OOD pair {pair_id} molecule count mismatch: metadata={record['n_ood_test_molecules']}, actual={molecules}")
        trainval = pl.concat(base_frames)
        vector_dtype = trainval.schema["universal_all_classes"]
        vector_expr = (pl.col("universal_all_classes").arr.get(int(record["a_index"]))
                       if str(vector_dtype).startswith("Array")
                       else pl.col("universal_all_classes").list.get(int(record["a_index"])))
        trainval_rows = trainval.filter(vector_expr > 0.5)
        trainval_molecules = trainval_rows[MOLECULE_KEY].n_unique()
        if trainval_rows.height != record["n_ood_trainval_spectra"] or trainval_molecules != record["n_ood_trainval_molecules"]:
            raise ValueError(f"OOD pair {pair_id} train/validation counts mismatch: metadata molecules/spectra=({record['n_ood_trainval_molecules']}, {record['n_ood_trainval_spectra']}), actual=({trainval_molecules}, {trainval_rows.height})")
    valid_ids = set(range(len(expected_pairs)))
    actual_ids = set(int(value) for value in rows["ood_pair_id"].unique().to_list())
    if rows.height == 0:
        if any(record["n_ood_test_spectra"] != 0 for record in metadata["pairs"]):
            raise ValueError("OOD artifact is empty but pair metadata records non-empty test spectra")
    elif actual_ids != valid_ids:
        raise ValueError(f"OOD artifact pair IDs are incomplete/inconsistent: actual={sorted(actual_ids)}, expected={sorted(valid_ids)}")
    return metadata
