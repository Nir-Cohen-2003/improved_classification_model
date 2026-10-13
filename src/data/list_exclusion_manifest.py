"""Immutable two-role split artifacts for one-shot list exclusion."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from .cv_content_digest import digest_dataframe, digest_parquet
from .exclusion_list import ExclusionAudit, KEY_COLUMN, load_exclusion_keys

SCHEMA = "list-exclusion-v1"
KEY_CONTRACT = "uppercase_base_inchikey_v1"
MEMBERSHIP_POLICY = "molecule_key_semi_anti_join_v1"
ROLES = ("train", "test")
MANIFEST = "list_exclusion_manifest.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class ListExclusionSplit:
    train: pl.DataFrame
    test: pl.DataFrame
    audit: ExclusionAudit
    manifest: dict[str, Any]


def split_list_exclusion(
    source: pl.DataFrame,
    exclusion_csv: str | Path,
    *,
    source_path: str | Path | None = None,
    source_bytes_sha256: str | None = None,
    preparation_identity: dict[str, Any] | None = None,
) -> ListExclusionSplit:
    if KEY_COLUMN not in source.columns:
        raise ValueError(f"list_exclusion source must contain {KEY_COLUMN!r}; columns={source.columns!r}.")
    nulls = source.get_column(KEY_COLUMN).null_count()
    if nulls:
        raise ValueError(f"list_exclusion source contains null {KEY_COLUMN!r} keys: null_count={nulls}, rows={source.height}.")
    keys, audit = load_exclusion_keys(exclusion_csv, method="list_exclusion")
    source_keys = source.select(KEY_COLUMN).unique()
    matched = keys.join(source_keys, on=KEY_COLUMN, how="semi").height
    from dataclasses import replace
    audit = replace(audit, matched_key_count=matched, unmatched_key_count=audit.unique_key_count - matched)
    train = source.join(keys, on=KEY_COLUMN, how="anti")
    test = source.join(keys, on=KEY_COLUMN, how="semi")
    if train.height == 0 or train.get_column(KEY_COLUMN).n_unique() == 0:
        raise ValueError(f"list_exclusion produced no usable training rows: source_rows={source.height}, exclusion_keys={audit.unique_key_count}, matched_exclusion_keys={matched}, train_rows={train.height}.")
    overlap = train.select(KEY_COLUMN).unique().join(test.select(KEY_COLUMN).unique(), on=KEY_COLUMN, how="inner").height
    covered = pl.concat([train.select(KEY_COLUMN).unique(), test.select(KEY_COLUMN).unique()]).unique().height
    if overlap or covered != source_keys.height or train.height + test.height != source.height:
        raise ValueError(f"list_exclusion partition invariant failed: overlap_keys={overlap}, covered_keys={covered}, source_keys={source_keys.height}, train_rows={train.height}, test_rows={test.height}, source_rows={source.height}.")
    source_digest = digest_dataframe(source)
    train_digest = digest_dataframe(train)
    test_digest = digest_dataframe(test)
    source_bytes_digest = source_bytes_sha256 or (sha256_file(source_path) if source_path is not None else None)
    preparation = preparation_identity or {"schema": "unspecified-preparation-v1"}
    preparation_digest = _json_digest(preparation)
    assignment_digest = _json_digest({
        "train_keys": sorted(train.get_column(KEY_COLUMN).unique().to_list()),
        "test_keys": sorted(test.get_column(KEY_COLUMN).unique().to_list()),
    })
    identity = {"schema": SCHEMA, "key_contract": KEY_CONTRACT, "membership_policy": MEMBERSHIP_POLICY,
                "source_digest": source_digest, "source_bytes_sha256": source_bytes_digest,
                "prepared_source_digest": source_digest,
                "preparation_identity": preparation, "preparation_digest": preparation_digest,
                "exclusion_keys_digest": audit.key_set_digest,
                "assignment_digest": assignment_digest,
                "train_digest": train_digest, "test_digest": test_digest}
    manifest = {**identity, "manifest_id": _json_digest(identity), "validation": "absent",
                "publication_id": uuid.uuid4().hex,
                "roles": {"train": {"molecules": train.get_column(KEY_COLUMN).n_unique(), "spectra": train.height, "content_digest": train_digest},
                          "test": {"molecules": test.get_column(KEY_COLUMN).n_unique(), "spectra": test.height, "content_digest": test_digest}},
                "exclusion_audit": {"path": audit.path, "raw_rows": audit.raw_row_count,
                                    "unique_keys": audit.unique_key_count, "duplicate_rows": audit.duplicate_row_count,
                                    "matched_keys": matched, "unmatched_keys": audit.unmatched_key_count,
                                    "raw_file_sha256": audit.raw_file_sha256}}
    manifest["manifest_sha256"] = _json_digest(manifest)
    return ListExclusionSplit(train, test, audit, manifest)


def publish_list_exclusion_split(split: ListExclusionSplit, root: str | Path, *, source_path: str | Path | None = None) -> Path:
    """Publish a complete directory by staging then atomically renaming it."""
    destination = Path(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        split.train.write_parquet(staging / "train_base.parquet")
        split.test.write_parquet(staging / "test_base.parquet")
        payload = dict(split.manifest)
        if source_path is not None and payload["source_bytes_sha256"] != sha256_file(source_path):
            raise ValueError(
                "list_exclusion source bytes changed between split construction and publication: "
                f"expected={payload['source_bytes_sha256']}, actual={sha256_file(source_path)}."
            )
        payload["manifest_sha256"] = _json_digest({k: v for k, v in payload.items() if k != "manifest_sha256"})
        (staging / MANIFEST).write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        if destination.exists():
            raise FileExistsError(f"Refusing to replace existing list_exclusion publication: {destination}")
        os.replace(staging, destination)
        return destination
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate_list_exclusion_publication(
    root: str | Path,
    *,
    expected_manifest_id: str | None = None,
    source_path: str | Path | None = None,
    source_bytes_sha256: str | None = None,
    prepared_source: pl.DataFrame | None = None,
    exclusion_csv: str | Path | None = None,
    preparation_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    location = Path(root)
    manifest_path = location / MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read list_exclusion manifest {manifest_path}: {exc}") from exc
    expected_files = {"train_base.parquet", "test_base.parquet", MANIFEST}
    actual_files = {item.name for item in location.iterdir() if item.is_file()}
    if actual_files != expected_files:
        raise ValueError(f"list_exclusion publication role files are invalid: path={location}, expected={sorted(expected_files)!r}, actual={sorted(actual_files)!r}.")
    checksum = manifest.get("manifest_sha256")
    if checksum != _json_digest({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise ValueError(f"list_exclusion manifest integrity digest mismatch: path={manifest_path}.")
    if (manifest.get("schema") != SCHEMA or manifest.get("key_contract") != KEY_CONTRACT
            or manifest.get("membership_policy") != MEMBERSHIP_POLICY
            or set(manifest.get("roles", {})) != set(ROLES)
            or manifest.get("validation") != "absent"):
        raise ValueError(f"list_exclusion manifest contract mismatch: schema={manifest.get('schema')!r}, key_contract={manifest.get('key_contract')!r}, membership_policy={manifest.get('membership_policy')!r}, roles={tuple(manifest.get('roles', {}).keys())!r}, validation={manifest.get('validation')!r}.")
    semantic_fields = (
        "schema", "key_contract", "membership_policy", "source_digest", "source_bytes_sha256",
        "prepared_source_digest", "preparation_identity", "preparation_digest",
        "exclusion_keys_digest", "assignment_digest", "train_digest", "test_digest",
    )
    semantic_payload = {field: manifest[field] for field in semantic_fields}
    semantic_id = _json_digest(semantic_payload)
    if manifest.get("manifest_id") != semantic_id:
        raise ValueError(f"list_exclusion semantic manifest identity mismatch: expected={semantic_id}, actual={manifest.get('manifest_id')!r}.")
    if expected_manifest_id is not None and semantic_id != expected_manifest_id:
        raise ValueError(f"list_exclusion semantic identity mismatch: expected={expected_manifest_id}, actual={semantic_id}.")
    current_source_bytes = source_bytes_sha256 or (sha256_file(source_path) if source_path is not None else None)
    if current_source_bytes is not None and manifest.get("source_bytes_sha256") != current_source_bytes:
        raise ValueError(f"list_exclusion source-byte identity mismatch: expected={current_source_bytes}, actual={manifest.get('source_bytes_sha256')!r}.")
    if prepared_source is not None and digest_dataframe(prepared_source) != manifest.get("prepared_source_digest"):
        raise ValueError(f"list_exclusion prepared-source identity mismatch: expected={digest_dataframe(prepared_source)}, actual={manifest.get('prepared_source_digest')!r}.")
    if preparation_identity is not None and _json_digest(preparation_identity) != manifest.get("preparation_digest"):
        raise ValueError(f"list_exclusion preparation identity mismatch: expected={_json_digest(preparation_identity)}, actual={manifest.get('preparation_digest')!r}.")
    for role in ROLES:
        path = location / f"{role}_base.parquet"
        if digest_parquet(path) != manifest["roles"][role]["content_digest"]:
            raise ValueError(f"list_exclusion {role} content digest mismatch: path={path}.")
    train = pl.read_parquet(location / "train_base.parquet")
    test = pl.read_parquet(location / "test_base.parquet")
    overlap = train.select(KEY_COLUMN).unique().join(test.select(KEY_COLUMN).unique(), on=KEY_COLUMN, how="inner").height
    if overlap:
        raise ValueError(f"list_exclusion published roles overlap: path={location}, overlapping_molecules={overlap}.")
    actual_assignment = _json_digest({
        "train_keys": sorted(train.get_column(KEY_COLUMN).unique().to_list()),
        "test_keys": sorted(test.get_column(KEY_COLUMN).unique().to_list()),
    })
    if actual_assignment != manifest.get("assignment_digest"):
        raise ValueError(f"list_exclusion assignment digest mismatch: expected={manifest.get('assignment_digest')!r}, actual={actual_assignment!r}.")
    if train.height != manifest["roles"]["train"]["spectra"] or test.height != manifest["roles"]["test"]["spectra"]:
        raise ValueError(f"list_exclusion role counts mismatch: train={train.height}, test={test.height}.")
    if exclusion_csv is not None:
        keys, audit = load_exclusion_keys(exclusion_csv, method="list_exclusion")
        actual_test = test.select(KEY_COLUMN).unique().sort(KEY_COLUMN)
        expected_test = keys.join((prepared_source if prepared_source is not None else pl.concat([train, test])).select(KEY_COLUMN).unique(), on=KEY_COLUMN, how="semi").sort(KEY_COLUMN)
        if actual_test.to_dict(as_series=False) != expected_test.to_dict(as_series=False) or audit.key_set_digest != manifest.get("exclusion_keys_digest"):
            raise ValueError(f"list_exclusion membership mismatch: expected_key_digest={audit.key_set_digest}, actual_key_digest={manifest.get('exclusion_keys_digest')!r}.")
    if prepared_source is not None:
        expected = split_list_exclusion(prepared_source, exclusion_csv, source_bytes_sha256=current_source_bytes, preparation_identity=preparation_identity) if exclusion_csv is not None else None
        if expected is not None and (digest_dataframe(expected.train) != digest_dataframe(train) or digest_dataframe(expected.test) != digest_dataframe(test)):
            raise ValueError("list_exclusion role membership/content does not match the current prepared source and exclusion key set.")
    return manifest
