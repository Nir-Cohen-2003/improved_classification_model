"""Strict, content-addressed artifacts for ``list_exclude_cv`` splits.

This module intentionally does not share the BitBirch manifest schema.  CV has
one held-out fold per included molecule and a separate excluded evaluation
population, so treating it as a three-way split would make leakage checks
impossible.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from .cv_content_digest import digest_dataframe, digest_parquet

SCHEMA = "list-exclude-cv-v2"
ALLOCATION_POLICY = "molecule_shuffle_v1"
KEY_COLUMN = "base_inchikey"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _digest_rows(rows: list[tuple[str, int]]) -> str:
    return _sha256_bytes(_canonical_json([[str(k), int(v)] for k, v in sorted(rows)]))


def cv_key_set_digest(keys: list[str] | tuple[str, ...] | set[str]) -> str:
    """Digest a molecule-key set with the publication's canonical framing."""
    return _sha256_bytes(_canonical_json(sorted(str(key) for key in keys)))


def _dataframe_digest(frame: pl.DataFrame, *, columns: list[str] | None = None) -> str:
    """Digest rows through bounded canonical encoding (native v2)."""
    selected = columns or frame.columns
    missing = [column for column in selected if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot digest dataframe: missing columns={missing}, columns={frame.columns}")
    return digest_dataframe(frame.select(selected))


def cv_source_digest(source: pl.DataFrame | str | Path) -> str:
    """Digest the canonical prepared source used for CV partitioning."""
    if isinstance(source, (str, Path)):
        return digest_parquet(source)
    return _dataframe_digest(source)


def _validate_cv_folds(cv_folds: int) -> None:
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(
            f"cv_folds={cv_folds!r} (type={type(cv_folds).__name__}) must be a non-boolean integer >= 2."
        )


@dataclass(frozen=True)
class CVExclusionAudit:
    path: str
    raw_row_count: int
    unique_key_count: int
    duplicate_row_count: int
    matched_key_count: int
    unmatched_key_count: int
    raw_file_sha256: str
    key_set_digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "raw_row_count": self.raw_row_count,
            "unique_key_count": self.unique_key_count,
            "duplicate_row_count": self.duplicate_row_count,
            "matched_key_count": self.matched_key_count,
            "unmatched_key_count": self.unmatched_key_count,
            "raw_file_sha256": self.raw_file_sha256,
            "key_set_digest": self.key_set_digest,
        }


@dataclass(frozen=True)
class CVSplitManifest:
    """Published identity and audit data for one CV split."""

    schema: str
    publication_id: str
    manifest_id: str
    molecule_key: str
    splitting_method: str
    seed: int
    cv_folds: int
    allocation_policy: str
    allocation_version: str
    source_digest: str
    exclusion: dict[str, Any]
    assignment_digest: str
    fold_counts: dict[str, dict[str, int]]
    excluded_counts: dict[str, int]
    included_key_count: int
    excluded_key_count: int
    partition_digests: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "publication_id": self.publication_id,
            "manifest_id": self.manifest_id,
            "molecule_key": self.molecule_key,
            "splitting_method": self.splitting_method,
            "seed": self.seed,
            "cv_folds": self.cv_folds,
            "allocation_policy": self.allocation_policy,
            "allocation_version": self.allocation_version,
            "source_digest": self.source_digest,
            "exclusion": self.exclusion,
            "assignment_digest": self.assignment_digest,
            "fold_counts": self.fold_counts,
            "excluded_counts": self.excluded_counts,
            "included_key_count": self.included_key_count,
            "excluded_key_count": self.excluded_key_count,
            "partition_digests": self.partition_digests,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], *, path: Path | None = None) -> "CVSplitManifest":
        location = f" at {path}" if path else ""
        expected = {
            "schema", "publication_id", "manifest_id", "molecule_key", "splitting_method",
            "seed", "cv_folds", "allocation_policy", "allocation_version", "source_digest",
            "exclusion", "assignment_digest", "fold_counts", "excluded_counts",
            "included_key_count", "excluded_key_count", "partition_digests",
        }
        actual = set(payload)
        if actual != expected:
            raise ValueError(
                f"Malformed CV split manifest{location}: exact fields required; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}."
            )
        unsigned = dict(payload)
        recorded = unsigned.pop("manifest_id")
        if not isinstance(recorded, str) or recorded != _sha256_bytes(_canonical_json(unsigned)):
            raise ValueError(f"Malformed CV split manifest{location}: manifest_id does not match content.")
        if payload["schema"] not in {"list-exclude-cv-v1", SCHEMA}:
            raise ValueError(f"Malformed CV split manifest{location}: schema={payload['schema']!r}, expected one of ('list-exclude-cv-v1', {SCHEMA!r}).")
        if not isinstance(payload["seed"], int) or isinstance(payload["seed"], bool):
            raise ValueError(f"Malformed CV split manifest{location}: seed={payload['seed']!r} must be an integer.")
        if not isinstance(payload["source_digest"], str) or not payload["source_digest"]:
            raise ValueError(f"Malformed CV split manifest{location}: source_digest={payload['source_digest']!r} must be a nonempty string.")
        if not isinstance(payload["allocation_version"], str) or not payload["allocation_version"]:
            raise ValueError(f"Malformed CV split manifest{location}: allocation_version={payload['allocation_version']!r} must be a nonempty string.")
        if not isinstance(payload["fold_counts"], dict) or not isinstance(payload["excluded_counts"], dict) or not isinstance(payload["partition_digests"], dict):
            raise ValueError(f"Malformed CV split manifest{location}: fold_counts, excluded_counts, and partition_digests must be objects.")
        expected_fold_keys = {str(fold) for fold in range(payload["cv_folds"])}
        if set(payload["fold_counts"]) != expected_fold_keys:
            raise ValueError(f"Malformed CV split manifest{location}: fold count keys={sorted(payload['fold_counts'])!r}, expected={sorted(expected_fold_keys)!r}.")
        for fold, counts in payload["fold_counts"].items():
            if not isinstance(counts, dict) or set(counts) != {"molecules", "spectra"} or any(not isinstance(counts[key], int) or isinstance(counts[key], bool) or counts[key] < 0 for key in counts):
                raise ValueError(f"Malformed CV split manifest{location}: fold_counts[{fold!r}]={counts!r} must contain nonnegative integer molecules/spectra counts.")
        if set(payload["excluded_counts"]) != {"molecules", "spectra"} or any(not isinstance(payload["excluded_counts"][key], int) or isinstance(payload["excluded_counts"][key], bool) or payload["excluded_counts"][key] < 0 for key in payload["excluded_counts"]):
            raise ValueError(f"Malformed CV split manifest{location}: excluded_counts={payload['excluded_counts']!r} must contain nonnegative integer molecules/spectra counts.")
        if not isinstance(payload["assignment_digest"], str) or not payload["assignment_digest"] or any(not isinstance(value, str) or not value for value in payload["partition_digests"].values()):
            raise ValueError(f"Malformed CV split manifest{location}: assignment and partition digests must be nonempty strings.")
        if payload["molecule_key"] != KEY_COLUMN:
            raise ValueError(f"Malformed CV split manifest{location}: molecule_key={payload['molecule_key']!r}, expected={KEY_COLUMN!r}.")
        _validate_cv_folds(payload["cv_folds"])
        if payload["splitting_method"] != "list_exclude_cv":
            raise ValueError(f"Malformed CV split manifest{location}: splitting_method={payload['splitting_method']!r}.")
        if payload["allocation_policy"] != ALLOCATION_POLICY:
            raise ValueError(f"Malformed CV split manifest{location}: allocation_policy={payload['allocation_policy']!r}.")
        if not isinstance(payload["exclusion"], dict) or payload["exclusion"].get("key_set_digest") is None:
            raise ValueError(f"Malformed CV split manifest{location}: exclusion audit lacks key_set_digest.")
        if len(payload["fold_counts"]) != payload["cv_folds"]:
            raise ValueError(f"Malformed CV split manifest{location}: fold count keys={sorted(payload['fold_counts'])!r}, expected {payload['cv_folds']} folds.")
        return cls(**dict(payload))


def cv_config_identity(*, seed: int, cv_folds: int, exclusion_keys_digest: str, allocation_policy: str = ALLOCATION_POLICY, allocation_version: str = "numpy.PCG64.array_split-v1") -> str:
    """Return the semantic split identity (independent of CSV path/order/duplicates)."""
    _validate_cv_folds(cv_folds)
    payload = {
        "schema": SCHEMA,
        "splitting_method": "list_exclude_cv",
        "seed": int(seed),
        "cv_folds": int(cv_folds),
        "allocation_policy": allocation_policy,
        "allocation_version": allocation_version,
        "exclusion_keys_digest": exclusion_keys_digest,
    }
    return _sha256_bytes(_canonical_json(payload))


def cv_split_semantic_identity(manifest: CVSplitManifest | Mapping[str, Any]) -> str:
    """Return compatibility identity without publication-only audit fields.

    ``publication_id`` is deliberately retained in the manifest for audit and
    traceability, but it must not make an identical regenerated split
    incompatible with its checkpoints.  The identity includes the source and
    allocation contract plus the actual molecule assignment, while excluding
    the publication UUID and CSV path/raw-file audit details.
    """
    payload = manifest.as_dict() if isinstance(manifest, CVSplitManifest) else dict(manifest)
    exclusion = dict(payload["exclusion"])
    semantic = {
        "schema": payload["schema"],
        "molecule_key": payload["molecule_key"],
        "splitting_method": payload["splitting_method"],
        "seed": int(payload["seed"]),
        "cv_folds": int(payload["cv_folds"]),
        "allocation_policy": payload["allocation_policy"],
        "allocation_version": payload["allocation_version"],
        "source_digest": payload["source_digest"],
        "exclusion_keys_digest": exclusion["key_set_digest"],
        "assignment_digest": payload["assignment_digest"],
        "partition_digests": payload["partition_digests"],
    }
    return _sha256_bytes(_canonical_json(semantic))


def _make_manifest(
    *, source_digest: str, seed: int, cv_folds: int, exclusion: CVExclusionAudit,
    assignment_rows: list[tuple[str, int]], fold_counts: dict[str, dict[str, int]],
    excluded_counts: dict[str, int], partition_digests: dict[str, str],
) -> CVSplitManifest:
    unsigned = {
        "schema": SCHEMA,
        "publication_id": str(uuid.uuid4()),
        "molecule_key": KEY_COLUMN,
        "splitting_method": "list_exclude_cv",
        "seed": int(seed),
        "cv_folds": int(cv_folds),
        "allocation_policy": ALLOCATION_POLICY,
        "allocation_version": "numpy.PCG64.array_split-v1",
        "source_digest": source_digest,
        "exclusion": exclusion.as_dict(),
        "assignment_digest": _digest_rows(assignment_rows),
        "fold_counts": fold_counts,
        "excluded_counts": excluded_counts,
        "included_key_count": len(assignment_rows),
        "excluded_key_count": int(exclusion.matched_key_count),
        "partition_digests": partition_digests,
    }
    return CVSplitManifest(**unsigned, manifest_id=_sha256_bytes(_canonical_json(unsigned)))


def write_cv_split_manifest(path: str | Path, manifest: CVSplitManifest, *, no_overwrite: bool = False) -> None:
    """Atomically publish a validated manifest after all partitions exist."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.as_dict()
    # Re-read through the strict parser before publication to catch malformed
    # programmatic manifests at the publication boundary.
    CVSplitManifest.from_dict(payload, path=destination)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if no_overwrite:
            os.link(temporary, destination)
            os.unlink(temporary)
        else:
            os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_cv_split_manifest(path: str | Path) -> CVSplitManifest:
    location = Path(path)
    try:
        payload = json.loads(location.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read CV split manifest {location}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Malformed CV split manifest {location}: top-level JSON must be an object.")
    return CVSplitManifest.from_dict(payload, path=location)


def validate_cv_split_manifest(path: str | Path, *, expected_assignment_digest: str | None = None) -> CVSplitManifest:
    manifest = read_cv_split_manifest(path)
    if expected_assignment_digest is not None and manifest.assignment_digest != expected_assignment_digest:
        raise ValueError(
            f"CV assignment digest mismatch for {path}: expected={expected_assignment_digest}, "
            f"actual={manifest.assignment_digest}."
        )
    return manifest


def load_cv_exclusion_keys(
    exclusion_list_csv: str | Path, *, key_column: str = KEY_COLUMN,
) -> tuple[pl.DataFrame, CVExclusionAudit]:
    """Load exact uppercase keys and return a deduplicated one-column frame plus audit."""
    path = Path(exclusion_list_csv)
    if key_column != KEY_COLUMN:
        raise ValueError(f"list_exclude_cv requires key column {KEY_COLUMN!r}; got {key_column!r}.")
    if not path.is_file():
        raise FileNotFoundError(f"list_exclude_cv exclusion CSV is not a readable file: {path}")
    try:
        raw = pl.read_csv(path, infer_schema_length=0)
    except Exception as exc:
        raise ValueError(f"Unable to read list_exclude_cv exclusion CSV {path}: {exc}") from exc
    if key_column not in raw.columns:
        raise ValueError(
            f"list_exclude_cv CSV {path}: expected column {key_column!r}; actual columns={raw.columns!r}."
        )
    values = raw.get_column(key_column)
    null_rows = [idx for idx, value in enumerate(values) if value is None]
    if null_rows:
        raise ValueError(
            f"list_exclude_cv CSV {path}: {key_column!r} contains null values at rows={null_rows[:10]!r}; "
            f"null_count={len(null_rows)}, expected exact uppercase keys."
        )
    # infer_schema_length=0 yields strings for CSV input, but validate this
    # explicitly because an alternate reader must not silently coerce values.
    bad_types = [type(value).__name__ for value in values if not isinstance(value, str)]
    if bad_types:
        raise ValueError(f"list_exclude_cv CSV {path}: {key_column!r} must contain strings; observed types={sorted(set(bad_types))!r}.")
    bad = [(idx, value) for idx, value in enumerate(values) if value != value.upper() or value != value.strip()]
    if bad:
        raise ValueError(
            f"list_exclude_cv CSV {path}: non-uppercase or surrounding-whitespace keys at rows="
            f"{[idx for idx, _ in bad[:10]]!r}, values={[value for _, value in bad[:10]]!r}; "
            "no normalization is performed."
        )
    unique = sorted(set(values))
    counts = raw.group_by(key_column).len().get_column("len") if unique else pl.Series("len", [], dtype=pl.UInt32)
    duplicate_count = int(sum(int(count) - 1 for count in counts))
    raw_bytes = path.read_bytes()
    key_digest = cv_key_set_digest(unique)
    audit = CVExclusionAudit(
        path=str(path), raw_row_count=raw.height, unique_key_count=len(unique),
        duplicate_row_count=duplicate_count, matched_key_count=0, unmatched_key_count=len(unique),
        raw_file_sha256=_sha256_bytes(raw_bytes), key_set_digest=key_digest,
    )
    return pl.DataFrame({key_column: unique}, schema={key_column: pl.String}), audit


def _with_match_audit(audit: CVExclusionAudit, *, matched: int) -> CVExclusionAudit:
    return CVExclusionAudit(
        path=audit.path, raw_row_count=audit.raw_row_count, unique_key_count=audit.unique_key_count,
        duplicate_row_count=audit.duplicate_row_count, matched_key_count=matched,
        unmatched_key_count=audit.unique_key_count - matched, raw_file_sha256=audit.raw_file_sha256,
        key_set_digest=audit.key_set_digest,
    )


def split_by_list_exclude_cv(
    base_dataset: pl.DataFrame | str | Path,
    exclusion_list_csv: str | Path,
    *, splitting_seed: int,
    cv_folds: int = 5,
    output_dir: str | Path | None = None,
) -> "CVSplitResult":
    """Anti-join exclusions, then assign deterministic molecule-level folds.

    The returned fold frames contain all spectra for their keys.  ``excluded``
    is the sole excluded/test population and never has a fold assignment.
    """
    _validate_cv_folds(cv_folds)
    if isinstance(base_dataset, (str, Path)):
        source = pl.read_parquet(base_dataset)
    elif isinstance(base_dataset, pl.DataFrame):
        source = base_dataset
    else:
        raise TypeError(f"base_dataset must be a Polars DataFrame or parquet path, got {type(base_dataset).__name__}.")
    if KEY_COLUMN not in source.columns:
        raise ValueError(f"list_exclude_cv base dataset must contain {KEY_COLUMN!r}; actual columns={source.columns!r}.")
    if "__source_order" not in source.columns:
        source = source.with_row_index("__source_order")
    if source.get_column(KEY_COLUMN).null_count() > 0:
        raise ValueError(f"list_exclude_cv base dataset contains {source.get_column(KEY_COLUMN).null_count()} null {KEY_COLUMN!r} values; expected one canonical key per row.")
    keys, audit = load_cv_exclusion_keys(exclusion_list_csv)
    source_keys = source.select(KEY_COLUMN).unique()
    matched = keys.join(source_keys, on=KEY_COLUMN, how="semi").height
    audit = _with_match_audit(audit, matched=matched)
    excluded = source.join(keys, on=KEY_COLUMN, how="semi")
    included = source.join(keys, on=KEY_COLUMN, how="anti")
    included_keys = sorted(included.get_column(KEY_COLUMN).unique().to_list())
    if len(included_keys) < cv_folds:
        raise ValueError(
            f"list_exclude_cv cannot create usable folds: included_molecules={len(included_keys)}, "
            f"excluded_molecules={excluded.get_column(KEY_COLUMN).n_unique()}, cv_folds={cv_folds}; "
            "every fold needs a nonempty heldout partition and nonempty complement."
        )
    rng = np.random.Generator(np.random.PCG64(splitting_seed))
    shuffled = np.asarray(included_keys, dtype=object)[rng.permutation(len(included_keys))]
    chunks = np.array_split(shuffled, cv_folds)
    assignment = {str(key): fold for fold, chunk in enumerate(chunks) for key in chunk.tolist()}
    if any(not chunk.size for chunk in chunks):
        raise ValueError(f"list_exclude_cv produced an empty heldout fold: counts={[int(chunk.size) for chunk in chunks]!r}.")
    assignment_frame = pl.DataFrame({KEY_COLUMN: list(assignment), "heldout_fold_id": list(assignment.values())})
    included = included.join(assignment_frame, on=KEY_COLUMN, how="left")
    excluded = excluded.with_columns(pl.lit(None, dtype=pl.Int64).alias("heldout_fold_id"))
    if included.get_column("heldout_fold_id").null_count():
        raise ValueError("list_exclude_cv assignment join left included spectra without a heldout fold.")
    folds: dict[int, pl.DataFrame] = {}
    fold_counts: dict[str, dict[str, int]] = {}
    for fold in range(cv_folds):
        frame = included.filter(pl.col("heldout_fold_id") == fold)
        folds[fold] = frame
        fold_counts[str(fold)] = {"molecules": frame.get_column(KEY_COLUMN).n_unique(), "spectra": frame.height}
    excluded_counts = {"molecules": excluded.get_column(KEY_COLUMN).n_unique(), "spectra": excluded.height}
    order = pl.concat(
        [included.select(["spectrum_id", "__source_order"]), excluded.select(["spectrum_id", "__source_order"])],
        how="vertical_relaxed",
    ).sort("__source_order")
    manifest = _make_manifest(
        source_digest=_dataframe_digest(source), seed=splitting_seed, cv_folds=cv_folds,
        exclusion=audit, assignment_rows=list(assignment.items()), fold_counts=fold_counts,
        excluded_counts=excluded_counts,
        partition_digests={**{f"fold_{fold:03d}": _dataframe_digest(frame) for fold, frame in folds.items()}, "excluded_test": _dataframe_digest(excluded), "spectrum_order": _dataframe_digest(order)},
    )
    result = CVSplitResult(
        included=included, excluded=excluded, folds=folds, assignments=assignment,
        exclusion_keys=keys, exclusion_audit=audit, manifest=manifest,
    )
    if output_dir is not None:
        result.publish(output_dir)
    return result


@dataclass(frozen=True)
class CVNativePublication:
    """Path-only handle for an immutable native CV publication.

    Partition data are intentionally not loaded here.  Consumers that need
    rows must scan the selected parquet path explicitly, so preparing a
    publication cannot retain all folds in the process.
    """

    root: Path
    manifest: CVSplitManifest
    fold_paths: tuple[Path, ...]
    excluded_path: Path
    assignment_path: Path
    exclusion_keys_path: Path
    spectrum_order_path: Path

    @property
    def schema(self) -> str:
        return self.manifest.schema

    def fold_path(self, fold: int) -> Path:
        if isinstance(fold, bool) or not isinstance(fold, int) or not 0 <= fold < len(self.fold_paths):
            raise ValueError(f"CV fold must be an integer in [0,{len(self.fold_paths)}); actual={fold!r}.")
        return self.fold_paths[fold]

    @classmethod
    def _from_root_unvalidated(cls, root: str | Path, manifest: CVSplitManifest) -> "CVNativePublication":
        root_path = Path(root)
        fold_paths = tuple(root_path / "folds" / f"fold_{fold:03d}" / "base.parquet" for fold in range(manifest.cv_folds))
        return cls(
            root_path,
            manifest,
            fold_paths,
            root_path / "excluded_test" / "base.parquet",
            root_path / "molecule_folds.parquet",
            root_path / "exclusion_keys.parquet",
            root_path / "spectrum_order.parquet",
        )

    @classmethod
    def from_root(cls, root: str | Path, manifest: CVSplitManifest | None = None) -> "CVNativePublication":
        """Load only after the comprehensive native-publication validator succeeds."""
        return validate_cv_native_publication(root, manifest=manifest)


def _validate_cv_native_publication(
    root: str | Path,
    *,
    manifest: CVSplitManifest | None = None,
    expected_folds: int | None = None,
    expected_seed: int | None = None,
    expected_source_digest: str | None = None,
    expected_exclusion_keys_digest: str | None = None,
    expected_allocation_policy: str = ALLOCATION_POLICY,
    expected_allocation_version: str = "numpy.PCG64.array_split-v1",
    digest_batch_size: int = 8192,
    scratch_dir: str | Path | None = None,
) -> CVNativePublication:
    """Validate every identity and content contract before reuse.

    This is the sole validator allowed to authorize a native publication.  All
    checks are path-backed; only compact identity tables and aggregate stats
    are collected, while partition content is digested in bounded batches.
    """
    root_path = Path(root)
    current_manifest = manifest or read_cv_split_manifest(root_path / "cv_manifest.json")
    if current_manifest.schema != SCHEMA:
        raise ValueError(
            f"CV native publication at root={root_path} uses incompatible schema={current_manifest.schema!r}; expected={SCHEMA!r}."
        )
    if expected_folds is not None and current_manifest.cv_folds != expected_folds:
        raise ValueError(f"CV cache fold mismatch at {root_path}: expected={expected_folds}, actual={current_manifest.cv_folds}.")
    if expected_seed is not None and current_manifest.seed != expected_seed:
        raise ValueError(f"CV cache splitting seed mismatch at {root_path}: expected={expected_seed}, actual={current_manifest.seed}.")
    if expected_source_digest is not None and current_manifest.source_digest != expected_source_digest:
        raise ValueError(f"CV cache source digest mismatch at {root_path}: expected={expected_source_digest!r}, actual={current_manifest.source_digest!r}.")
    if expected_exclusion_keys_digest is not None and current_manifest.exclusion.get("key_set_digest") != expected_exclusion_keys_digest:
        raise ValueError(f"CV cache exclusion key-set digest mismatch at {root_path}: expected={expected_exclusion_keys_digest!r}, actual={current_manifest.exclusion.get('key_set_digest')!r}.")
    if current_manifest.allocation_policy != expected_allocation_policy or current_manifest.allocation_version != expected_allocation_version:
        raise ValueError(f"CV cache allocation identity mismatch at {root_path}: expected=({expected_allocation_policy!r}, {expected_allocation_version!r}), actual=({current_manifest.allocation_policy!r}, {current_manifest.allocation_version!r}).")
    required_digest_keys = {*(f"fold_{fold:03d}" for fold in range(current_manifest.cv_folds)), "excluded_test", "spectrum_order"}
    actual_digest_keys = set(current_manifest.partition_digests)
    if actual_digest_keys != required_digest_keys:
        raise ValueError(f"CV native publication partition digest keys are invalid at root={root_path}: expected={sorted(required_digest_keys)!r}, actual={sorted(actual_digest_keys)!r}.")
    publication = CVNativePublication._from_root_unvalidated(root_path, current_manifest)
    required = (*publication.fold_paths, publication.excluded_path, publication.assignment_path, publication.exclusion_keys_path, publication.spectrum_order_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"CV native publication is incomplete at root={root_path}: missing={missing!r}.")
    ordinary = [root_path / name for name in ("train_base.parquet", "val_base.parquet", "test_base.parquet") if (root_path / name).exists()]
    if ordinary:
        raise ValueError(f"CV native publication contains ordinary artifacts at root={root_path}: paths={ordinary!r}.")

    assignment_schema = pl.scan_parquet(publication.assignment_path).collect_schema()
    if list(assignment_schema) != [KEY_COLUMN, "heldout_fold_id"]:
        raise ValueError(f"CV assignment table has invalid schema: path={publication.assignment_path}, columns={list(assignment_schema)!r}.")
    assignment = pl.scan_parquet(publication.assignment_path).select([KEY_COLUMN, "heldout_fold_id"])
    assignment_stats = assignment.select([
        pl.col(KEY_COLUMN).null_count().alias("null_keys"),
        pl.col(KEY_COLUMN).n_unique().alias("unique_keys"),
        pl.col("heldout_fold_id").null_count().alias("null_folds"),
        pl.len().alias("rows"),
    ]).collect().row(0, named=True)
    if int(assignment_stats["null_keys"]) or int(assignment_stats["null_folds"]) or int(assignment_stats["unique_keys"]) != int(assignment_stats["rows"]):
        raise ValueError(f"CV assignment table contains null or duplicate values: path={publication.assignment_path}, stats={assignment_stats!r}.")
    invalid_assignment = assignment.filter((pl.col("heldout_fold_id") < 0) | (pl.col("heldout_fold_id") >= current_manifest.cv_folds)).select(pl.len()).collect().item()
    if invalid_assignment:
        raise ValueError(f"CV assignment table contains out-of-range fold IDs: path={publication.assignment_path}, invalid_rows={invalid_assignment}, cv_folds={current_manifest.cv_folds}.")
    assignment_rows = [(str(key), int(fold)) for key, fold in assignment.collect().iter_rows()]
    assignment_digest = _digest_rows(assignment_rows)
    if assignment_digest != current_manifest.assignment_digest:
        raise ValueError(f"CV assignment digest mismatch: path={publication.assignment_path}, expected={current_manifest.assignment_digest!r}, actual={assignment_digest!r}.")

    exclusion_schema = pl.scan_parquet(publication.exclusion_keys_path).collect_schema()
    if list(exclusion_schema) != [KEY_COLUMN]:
        raise ValueError(f"CV exclusion identity table has invalid schema: path={publication.exclusion_keys_path}, columns={list(exclusion_schema)!r}.")
    exclusion = pl.scan_parquet(publication.exclusion_keys_path).select(KEY_COLUMN)
    exclusion_stats = exclusion.select([pl.col(KEY_COLUMN).null_count().alias("nulls"), pl.col(KEY_COLUMN).n_unique().alias("unique"), pl.len().alias("rows")]).collect().row(0, named=True)
    if int(exclusion_stats["nulls"]) or int(exclusion_stats["unique"]) != int(exclusion_stats["rows"]):
        raise ValueError(f"CV exclusion identity table contains null or duplicate keys: path={publication.exclusion_keys_path}, stats={exclusion_stats!r}.")
    exclusion_digest = cv_key_set_digest(exclusion.collect().get_column(KEY_COLUMN).to_list())
    if exclusion_digest != current_manifest.exclusion["key_set_digest"]:
        raise ValueError(f"CV exclusion digest mismatch: path={publication.exclusion_keys_path}, expected={current_manifest.exclusion['key_set_digest']!r}, actual={exclusion_digest!r}.")

    order_schema = pl.scan_parquet(publication.spectrum_order_path).collect_schema()
    if list(order_schema) != ["spectrum_id", "__source_order"]:
        raise ValueError(f"CV native publication has invalid spectrum order schema: path={publication.spectrum_order_path}, columns={list(order_schema)!r}, expected=['spectrum_id', '__source_order'].")
    order = pl.scan_parquet(publication.spectrum_order_path)
    order_stats = order.select([
        pl.col("spectrum_id").null_count().alias("nulls"), pl.col("spectrum_id").n_unique().alias("unique"),
        pl.col("__source_order").null_count().alias("order_nulls"), pl.col("__source_order").n_unique().alias("order_unique"),
        pl.col("__source_order").min().alias("order_min"), pl.col("__source_order").max().alias("order_max"), pl.len().alias("rows"),
    ]).collect().row(0, named=True)
    expected_rows = sum(int(item["spectra"]) for item in current_manifest.fold_counts.values()) + int(current_manifest.excluded_counts["spectra"])
    if int(order_stats["nulls"]) or int(order_stats["unique"]) != int(order_stats["rows"]) or int(order_stats["rows"]) != expected_rows or int(order_stats["order_nulls"]) or int(order_stats["order_unique"]) != int(order_stats["rows"]) or int(order_stats["order_min"]) != 0 or int(order_stats["order_max"]) != int(order_stats["rows"]) - 1:
        raise ValueError(f"CV native publication spectrum order is inconsistent: path={publication.spectrum_order_path}, stats={order_stats!r}, expected_rows={expected_rows} and contiguous source order.")

    partition_ids = pl.concat([pl.scan_parquet(path).select("spectrum_id") for path in (*publication.fold_paths, publication.excluded_path)], how="vertical_relaxed")
    missing_from_partitions = order.select("spectrum_id").join(partition_ids, on="spectrum_id", how="anti").select(pl.len()).collect().item()
    extra_partition_ids = partition_ids.join(order.select("spectrum_id"), on="spectrum_id", how="anti").select(pl.len()).collect().item()
    partition_stats = partition_ids.select([pl.col("spectrum_id").null_count().alias("nulls"), pl.col("spectrum_id").n_unique().alias("unique"), pl.len().alias("rows")]).collect().row(0, named=True)
    if int(partition_stats["nulls"]) or int(partition_stats["rows"]) != int(partition_stats["unique"]) or missing_from_partitions or extra_partition_ids:
        raise ValueError(f"CV native publication spectrum coverage is inconsistent: root={root_path}, missing_from_partitions={missing_from_partitions}, extra_partition_ids={extra_partition_ids}, partition_stats={partition_stats!r}.")

    assignment_keys = assignment.select(KEY_COLUMN)
    exclusion_keys = exclusion.select(KEY_COLUMN)
    assigned_partition_keys = pl.concat([pl.scan_parquet(path).select(KEY_COLUMN).unique() for path in publication.fold_paths], how="vertical_relaxed").unique()
    excluded_partition_keys = pl.scan_parquet(publication.excluded_path).select(KEY_COLUMN).unique()
    missing_assigned = assignment_keys.join(assigned_partition_keys, on=KEY_COLUMN, how="anti").select(pl.len()).collect().item()
    extra_assigned = assigned_partition_keys.join(assignment_keys, on=KEY_COLUMN, how="anti").select(pl.len()).collect().item()
    invalid_excluded = excluded_partition_keys.join(exclusion_keys, on=KEY_COLUMN, how="anti").select(pl.len()).collect().item()
    overlap = assigned_partition_keys.join(excluded_partition_keys, on=KEY_COLUMN, how="inner").select(pl.len()).collect().item()
    if missing_assigned or extra_assigned or invalid_excluded or overlap:
        raise ValueError(f"CV native publication molecule coverage is inconsistent: root={root_path}, missing_assigned={missing_assigned}, extra_assigned={extra_assigned}, excluded_not_in_identity={invalid_excluded}, assigned_excluded_overlap={overlap}.")

    for fold, path in enumerate(publication.fold_paths):
        stats = pl.scan_parquet(path).select([pl.col(KEY_COLUMN).n_unique().alias("molecules"), pl.len().alias("spectra")]).collect().row(0, named=True)
        expected = current_manifest.fold_counts[f"{fold}"] if f"{fold}" in current_manifest.fold_counts else current_manifest.fold_counts[f"fold_{fold:03d}"]
        if {key: int(value) for key, value in stats.items()} != {key: int(value) for key, value in expected.items()}:
            raise ValueError(f"CV fold counts mismatch: fold={fold}, path={path}, expected={expected!r}, actual={dict(stats)!r}.")
        fold_keys = pl.scan_parquet(path).select(KEY_COLUMN).unique()
        wrong = fold_keys.join(assignment.filter(pl.col("heldout_fold_id") == fold).select(KEY_COLUMN), on=KEY_COLUMN, how="anti").select(pl.len()).collect().item()
        missing_fold = assignment.filter(pl.col("heldout_fold_id") == fold).select(KEY_COLUMN).join(fold_keys, on=KEY_COLUMN, how="anti").select(pl.len()).collect().item()
        if wrong or missing_fold:
            raise ValueError(f"CV fold membership failed: fold={fold}, path={path}, wrong_keys={wrong}, missing_keys={missing_fold}.")
        actual = digest_parquet(path, batch_size=digest_batch_size, scratch_dir=scratch_dir)
        expected_digest = current_manifest.partition_digests[f"fold_{fold:03d}"]
        if actual != expected_digest:
            raise ValueError(f"CV cache partition digest mismatch: partition=fold_{fold:03d}, path={path}, expected={expected_digest!r}, actual={actual!r}.")
    excluded_stats = pl.scan_parquet(publication.excluded_path).select([pl.col(KEY_COLUMN).n_unique().alias("molecules"), pl.len().alias("spectra")]).collect().row(0, named=True)
    if {key: int(value) for key, value in excluded_stats.items()} != {key: int(value) for key, value in current_manifest.excluded_counts.items()}:
        raise ValueError(f"CV excluded counts mismatch: path={publication.excluded_path}, expected={current_manifest.excluded_counts!r}, actual={dict(excluded_stats)!r}.")
    actual_excluded_digest = digest_parquet(publication.excluded_path, batch_size=digest_batch_size, scratch_dir=scratch_dir)
    if actual_excluded_digest != current_manifest.partition_digests["excluded_test"]:
        raise ValueError(f"CV cache partition digest mismatch: partition=excluded_test, path={publication.excluded_path}, expected={current_manifest.partition_digests['excluded_test']!r}, actual={actual_excluded_digest!r}.")
    actual_order_digest = digest_parquet(publication.spectrum_order_path, batch_size=digest_batch_size, scratch_dir=scratch_dir)
    if actual_order_digest != current_manifest.partition_digests["spectrum_order"]:
        raise ValueError(f"CV native publication spectrum-order digest mismatch: path={publication.spectrum_order_path}, expected_manifest={current_manifest.partition_digests['spectrum_order']!r}, actual={actual_order_digest!r}.")
    return publication


def _find_invalid_native_artifact(root: Path) -> Path | None:
    """Locate the first unreadable or structurally invalid parquet artifact."""
    candidates: list[tuple[Path, tuple[str, ...], bool]] = [
        (root / "molecule_folds.parquet", (KEY_COLUMN, "heldout_fold_id"), True),
        (root / "exclusion_keys.parquet", (KEY_COLUMN,), True),
        (root / "spectrum_order.parquet", ("spectrum_id", "__source_order"), True),
    ]
    candidates.extend(
        (path, (KEY_COLUMN, "spectrum_id"), False)
        for path in sorted((root / "folds").glob("fold_*/base.parquet"))
    )
    candidates.append((root / "excluded_test" / "base.parquet", (KEY_COLUMN, "spectrum_id"), False))
    for path, expected_columns, exact_schema in candidates:
        if not path.is_file():
            continue
        try:
            schema = pl.scan_parquet(path).collect_schema()
        except (pl.exceptions.PolarsError, OSError, UnicodeDecodeError):
            return path
        columns = tuple(schema)
        if (exact_schema and columns != expected_columns) or (not exact_schema and any(column not in columns for column in expected_columns)):
            return path
    return None


def validate_cv_native_publication(
    root: str | Path,
    *,
    manifest: CVSplitManifest | None = None,
    expected_folds: int | None = None,
    expected_seed: int | None = None,
    expected_source_digest: str | None = None,
    expected_exclusion_keys_digest: str | None = None,
    expected_allocation_policy: str = ALLOCATION_POLICY,
    expected_allocation_version: str = "numpy.PCG64.array_split-v1",
    digest_batch_size: int = 8192,
    scratch_dir: str | Path | None = None,
) -> CVNativePublication:
    """Validate a publication and normalize only expected artifact corruption.

    Polars read/schema/compute failures and filesystem/JSON decoding failures
    indicate a damaged persisted candidate, not a programmer error.  Convert
    those failures to ``ValueError`` so candidate discovery can reject the
    candidate and continue to a sibling or staged rebuild.  Existing
    validation ``ValueError`` instances are deliberately allowed through
    unchanged, preserving their more specific invariant diagnostics.
    """
    root_path = Path(root)
    try:
        return _validate_cv_native_publication(
            root_path,
            manifest=manifest,
            expected_folds=expected_folds,
            expected_seed=expected_seed,
            expected_source_digest=expected_source_digest,
            expected_exclusion_keys_digest=expected_exclusion_keys_digest,
            expected_allocation_policy=expected_allocation_policy,
            expected_allocation_version=expected_allocation_version,
            digest_batch_size=digest_batch_size,
            scratch_dir=scratch_dir,
        )
    except (pl.exceptions.PolarsError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        manifest_artifact = root_path / "cv_manifest.json"
        invalid_artifact = None if isinstance(exc, json.JSONDecodeError) else _find_invalid_native_artifact(root_path)
        required_artifacts = [
            root_path / "cv_manifest.json",
            root_path / "molecule_folds.parquet",
            root_path / "exclusion_keys.parquet",
            root_path / "spectrum_order.parquet",
            *(
                root_path / "folds" / f"fold_{fold:03d}" / "base.parquet"
                for fold in range(expected_folds or (manifest.cv_folds if manifest is not None else 0))
            ),
            root_path / "excluded_test" / "base.parquet",
        ]
        error_text = str(exc)
        artifact = str(invalid_artifact or (manifest_artifact if isinstance(exc, json.JSONDecodeError) else next((path for path in required_artifacts if str(path) in error_text), root_path)))
        operation = "decode cv_manifest.json" if artifact == str(manifest_artifact) else (
            "read/validate parquet artifact" if artifact.endswith(".parquet") else "comprehensive native-publication validation"
        )
        raise ValueError(
            "CV native publication artifact is corrupt: "
            f"root={root_path}, artifact={artifact}, operation={operation!r}, "
            "expected='cv_manifest.json must decode as JSON; identity tables must have their declared exact columns; "
            "partition parquet files must be readable and contain base_inchikey and spectrum_id', "
            f"underlying={type(exc).__name__}: {exc}"
        ) from exc
    except ValueError:
        raise


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _sink_lazy(lazy: pl.LazyFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lazy.sink_parquet(path)
    _fsync_file(path)


def publish_cv_native(
    base_parquet_path: str | Path,
    exclusion_list_csv: str | Path,
    *,
    splitting_seed: int,
    cv_folds: int = 5,
    output_dir: str | Path,
    batch_size: int = 8192,
    owned_empty_paths: Sequence[str | Path] = (),
) -> CVNativePublication:
    """Publish CV partitions from a parquet scan without full-frame joins."""
    _validate_cv_folds(cv_folds)
    source_path = Path(base_parquet_path)
    root = Path(output_dir)
    if not source_path.is_file():
        raise FileNotFoundError(f"CV native publication source does not exist: {source_path}")
    source = pl.scan_parquet(source_path)
    schema = source.collect_schema()
    if KEY_COLUMN not in schema:
        raise ValueError(f"CV native publication source lacks {KEY_COLUMN!r}: path={source_path}, columns={list(schema)}.")
    if "spectrum_id" not in schema:
        raise ValueError(f"CV native publication source lacks required unique spectrum_id: path={source_path}, columns={list(schema)}.")
    key_stats = source.select([pl.col(KEY_COLUMN).null_count().alias("nulls"), pl.col(KEY_COLUMN).n_unique().alias("unique")]).collect()
    if int(key_stats.item(0, "nulls")):
        raise ValueError(f"CV native publication source contains null {KEY_COLUMN!r}: path={source_path}, null_count={key_stats.item(0, 'nulls')}.")
    sid_stats = source.select([pl.col("spectrum_id").null_count().alias("nulls"), pl.col("spectrum_id").n_unique().alias("unique"), pl.len().alias("rows")]).collect().row(0, named=True)
    if int(sid_stats["nulls"]) or int(sid_stats["unique"]) != int(sid_stats["rows"]):
        raise ValueError(f"CV native publication source spectrum_id values are not unique/non-null: path={source_path}, stats={sid_stats!r}.")
    keys, audit = load_cv_exclusion_keys(exclusion_list_csv)
    source_keys = source.select(KEY_COLUMN).unique()
    matched = source_keys.join(keys.lazy(), on=KEY_COLUMN, how="semi").select(pl.len()).collect().item()
    audit = _with_match_audit(audit, matched=int(matched))
    exclusion_key_set = set(keys.get_column(KEY_COLUMN).to_list())
    included_keys = sorted(str(value) for value in source_keys.collect().get_column(KEY_COLUMN).to_list() if value not in exclusion_key_set)
    if len(included_keys) < cv_folds:
        raise ValueError(f"list_exclude_cv cannot create usable folds: included_molecules={len(included_keys)}, excluded_molecules={audit.matched_key_count}, cv_folds={cv_folds}; every fold needs a nonempty heldout partition and nonempty complement.")
    rng = np.random.Generator(np.random.PCG64(splitting_seed))
    shuffled = np.asarray(included_keys, dtype=object)[rng.permutation(len(included_keys))]
    chunks = np.array_split(shuffled, cv_folds)
    if any(not chunk.size for chunk in chunks):
        raise ValueError(f"list_exclude_cv produced an empty heldout fold: counts={[int(chunk.size) for chunk in chunks]!r}.")
    assignment_rows = [(str(key), fold) for fold, chunk in enumerate(chunks) for key in chunk.tolist()]
    assignment = pl.DataFrame({KEY_COLUMN: [key for key, _ in assignment_rows], "heldout_fold_id": [fold for _, fold in assignment_rows]}, schema={KEY_COLUMN: pl.String, "heldout_fold_id": pl.Int64})
    private = Path(tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent if root.parent.exists() else None))
    committed_path: Path | None = None
    try:
        private.mkdir(parents=True, exist_ok=True)
        assignment_path = private / "molecule_folds.parquet"
        exclusion_path = private / "exclusion_keys.parquet"
        order_path = private / "spectrum_order.parquet"
        assignment.write_parquet(assignment_path)
        _fsync_file(assignment_path)
        keys.write_parquet(exclusion_path)
        _fsync_file(exclusion_path)
        _sink_lazy(source.with_row_index("__source_order").select(["spectrum_id", "__source_order"]), order_path)
        order_digest = digest_parquet(order_path, batch_size=batch_size, scratch_dir=private)
        fold_counts: dict[str, dict[str, int]] = {}
        partition_digests: dict[str, str] = {}
        for fold in range(cv_folds):
            path = private / "folds" / f"fold_{fold:03d}" / "base.parquet"
            partition = source.join(assignment.lazy(), on=KEY_COLUMN, how="inner").filter(pl.col("heldout_fold_id") == fold)
            _sink_lazy(partition, path)
            stats = pl.scan_parquet(path).select([pl.col(KEY_COLUMN).n_unique().alias("molecules"), pl.len().alias("spectra")]).collect().row(0, named=True)
            fold_counts[str(fold)] = {key: int(value) for key, value in stats.items()}
            partition_digests[f"fold_{fold:03d}"] = digest_parquet(path, batch_size=batch_size, scratch_dir=private)
        excluded_path = private / "excluded_test" / "base.parquet"
        excluded_lazy = source.join(keys.lazy(), on=KEY_COLUMN, how="semi")
        # Keep every native partition vertically compatible.  The held-out
        # assignment is undefined for excluded spectra, but a nullable column
        # avoids a later full-frame concat/schema failure.
        if "heldout_fold_id" not in schema:
            excluded_lazy = excluded_lazy.with_columns(
                pl.lit(None, dtype=pl.Int64).alias("heldout_fold_id")
            )
        _sink_lazy(excluded_lazy, excluded_path)
        excluded_stats = pl.scan_parquet(excluded_path).select([pl.col(KEY_COLUMN).n_unique().alias("molecules"), pl.len().alias("spectra")]).collect().row(0, named=True)
        excluded_counts = {key: int(value) for key, value in excluded_stats.items()}
        partition_digests["excluded_test"] = digest_parquet(excluded_path, batch_size=batch_size, scratch_dir=private)
        partition_digests["spectrum_order"] = order_digest
        source_digest = digest_parquet(source_path, batch_size=batch_size, scratch_dir=private)
        manifest = _make_manifest(source_digest=source_digest, seed=splitting_seed, cv_folds=cv_folds, exclusion=audit, assignment_rows=assignment_rows, fold_counts=fold_counts, excluded_counts=excluded_counts, partition_digests=partition_digests)
        write_cv_split_manifest(private / "cv_manifest.json", manifest)
        # Validate before the directory becomes discoverable.  This catches
        # sink/manifest corruption while the complete publication is still
        # invocation-owned and disposable.
        private_fd = os.open(private, os.O_RDONLY)
        try:
            os.fsync(private_fd)
        finally:
            os.close(private_fd)
        validate_cv_native_publication(
            private,
            manifest=manifest,
            expected_folds=cv_folds,
            expected_seed=splitting_seed,
            expected_source_digest=source_digest,
            expected_exclusion_keys_digest=audit.key_set_digest,
            digest_batch_size=batch_size,
            scratch_dir=private,
        )
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists() and root.is_dir():
            # The ordinary annotation namespace historically created an empty
            # child below the native root before publication.  Only callers
            # that identify that exact path may remove it; every other child is
            # treated as foreign and is preserved.
            for owned_path in owned_empty_paths:
                owned = Path(owned_path)
                if owned.parent.resolve() != root.resolve():
                    raise ValueError(
                        "Owned CV cleanup path must be a direct child of the publication root: "
                        f"root={root}, owned_path={owned}, parent={owned.parent}."
                    )
                if owned.is_dir() and not any(owned.iterdir()):
                    owned.rmdir()
            existing = list(root.iterdir())
            manifest_path = root / "cv_manifest.json"
            if manifest_path.is_file():
                try:
                    current = validate_cv_native_publication(root)
                except ValueError:
                    # A manifest is pipeline ownership evidence.  Move the
                    # incomplete publication aside atomically rather than
                    # recursively deleting a directory that may contain
                    # foreign files.  The active root can then be published.
                    stale_root = root.parent / f".{root.name}.stale-{uuid.uuid4().hex}"
                    os.replace(root, stale_root)
                else:
                    if cv_split_semantic_identity(current.manifest) == cv_split_semantic_identity(manifest):
                        shutil.rmtree(private)
                        return current
            elif not existing:
                root.rmdir()

        # Reuse a complete matching versioned publication even when the
        # canonical root is occupied by a stale or foreign scaffold.
        for candidate in sorted(root.parent.glob(f"{root.name}-*")):
            if not candidate.is_dir() or not (candidate / "cv_manifest.json").is_file():
                continue
            try:
                candidate_publication = validate_cv_native_publication(candidate)
            except ValueError:
                continue
            if cv_split_semantic_identity(candidate_publication.manifest) == cv_split_semantic_identity(manifest):
                shutil.rmtree(private)
                return candidate_publication

        if root.exists():
            # Never delete or overwrite an occupied path that was not proven to
            # be an invalid native publication.  Publish beside it instead.
            versioned_root = root.parent / f"{root.name}-{manifest.source_digest[:12]}"
            if versioned_root.exists():
                versioned_root = root.parent / f"{root.name}-{manifest.source_digest[:12]}-{uuid.uuid4().hex[:12]}"
            os.replace(private, versioned_root)
            committed_path = versioned_root
            private = None
            return validate_cv_native_publication(
                versioned_root,
                expected_folds=cv_folds,
                expected_seed=splitting_seed,
                expected_source_digest=source_digest,
                expected_exclusion_keys_digest=audit.key_set_digest,
                digest_batch_size=batch_size,
                scratch_dir=versioned_root,
            )

        os.replace(private, root)
        committed_path = root
        private = None
        return validate_cv_native_publication(
            root,
            expected_folds=cv_folds,
            expected_seed=splitting_seed,
            expected_source_digest=source_digest,
            expected_exclusion_keys_digest=audit.key_set_digest,
            digest_batch_size=batch_size,
            scratch_dir=root,
        )
    except BaseException:
        if committed_path is not None and committed_path.exists():
            quarantine = root.parent / f".{committed_path.name}.failed-{uuid.uuid4().hex}"
            os.replace(committed_path, quarantine)
            shutil.rmtree(quarantine)
        if private is not None and private.exists():
            shutil.rmtree(private)
        raise


@dataclass
class CVSplitResult:
    included: pl.DataFrame
    excluded: pl.DataFrame
    folds: dict[int, pl.DataFrame]
    assignments: dict[str, int]
    exclusion_keys: pl.DataFrame
    exclusion_audit: CVExclusionAudit
    manifest: CVSplitManifest

    def publish(self, output_dir: str | Path) -> Path:
        """Write native fold/test artifacts and publish the manifest last."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.exclusion_keys.write_parquet(root / "exclusion_keys.parquet")
        pl.DataFrame({KEY_COLUMN: sorted(self.assignments), "heldout_fold_id": [self.assignments[key] for key in sorted(self.assignments)]}).write_parquet(root / "molecule_folds.parquet")
        if "spectrum_id" not in self.included.columns or "spectrum_id" not in self.excluded.columns:
            raise ValueError(f"CV publication requires spectrum_id in included/excluded frames: included_columns={self.included.columns!r}, excluded_columns={self.excluded.columns!r}.")
        if "__source_order" not in self.included.columns or "__source_order" not in self.excluded.columns:
            raise ValueError(
                "CV publication requires original __source_order provenance on included and excluded frames; "
                f"included_columns={self.included.columns!r}, excluded_columns={self.excluded.columns!r}."
            )
        order = pl.concat(
            [self.included.select(["spectrum_id", "__source_order"]), self.excluded.select(["spectrum_id", "__source_order"])],
            how="vertical_relaxed",
        ).sort("__source_order")
        order.write_parquet(root / "spectrum_order.parquet")
        for fold, frame in self.folds.items():
            destination = root / "folds" / f"fold_{fold:03d}" / "base.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.write_parquet(destination)
        excluded_path = root / "excluded_test" / "base.parquet"
        excluded_path.parent.mkdir(parents=True, exist_ok=True)
        self.excluded.write_parquet(excluded_path)
        manifest_path = root / "cv_manifest.json"
        write_cv_split_manifest(manifest_path, self.manifest)
        return manifest_path
