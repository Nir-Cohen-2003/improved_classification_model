"""Bounded Stage-1 embedding-cache publication and validation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CACHE_SCHEMA = "list-exclude-cv-embedding-cache-v2"


def ordered_id_digest(ids: list[int] | tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for value in ids:
        digest.update(int(value).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    """Flush a completed cache member before its bytes enter the manifest."""
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_file(path: Path, expected: Mapping[str, Any], *, required_columns: tuple[str, ...], expected_dimensions: Mapping[str, int] | None = None, enforce_dtypes: bool = True) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"CV embedding cache file is missing or symlinked: path={path}, is_symlink={path.is_symlink()}.")
    actual_sha = _sha256(path)
    if actual_sha != expected["sha256"]:
        raise ValueError(
            f"CV embedding cache file hash mismatch: path={path}, "
            f"expected={expected['sha256']}, actual={actual_sha}."
        )
    parquet = pq.ParquetFile(path)
    arrow_schema = parquet.schema_arrow
    names = tuple(arrow_schema.names)
    if enforce_dtypes and arrow_schema.field("spectrum_id").type != pa.int64():
        raise ValueError(f"CV embedding cache spectrum_id dtype mismatch: path={path}, expected=int64, actual={arrow_schema.field('spectrum_id').type}.")
    if enforce_dtypes:
        for column in required_columns[1:]:
            if column in names and arrow_schema.field(column).type != pa.list_(pa.float32()):
                raise ValueError(f"CV embedding cache vector dtype mismatch: path={path}, column={column!r}, expected=list<float32>, actual={arrow_schema.field(column).type}.")
    missing = [name for name in required_columns if name not in names]
    if missing:
        raise ValueError(
            f"CV embedding cache schema is missing columns: path={path}, "
            f"missing={missing}, columns={list(names)}."
        )
    total = 0
    ids: list[int] = []
    dimensions: dict[str, int] = {}
    for batch in parquet.iter_batches(columns=list(required_columns), batch_size=8192):
        table = batch.to_pydict()
        batch_ids = table["spectrum_id"]
        if any(value is None for value in batch_ids):
            raise ValueError(f"CV embedding cache contains null spectrum_id values: path={path}.")
        ids.extend(int(value) for value in batch_ids)
        for column in required_columns[1:]:
            values = table[column]
            for value in values:
                if value is None or any(item is None for item in value):
                    raise ValueError(f"CV embedding cache contains null vector values: path={path}, column={column}.")
                width = len(value)
                previous = dimensions.setdefault(column, width)
                if previous != width:
                    raise ValueError(
                        f"CV embedding cache vector width mismatch: path={path}, column={column}, "
                        f"expected={previous}, actual={width}."
                    )
                if not np.isfinite(np.asarray(value, dtype=np.float32)).all():
                    raise ValueError(f"CV embedding cache contains non-finite values: path={path}, column={column}.")
        total += len(batch_ids)
    if len(set(ids)) != len(ids):
        raise ValueError(f"CV embedding cache contains duplicate spectrum IDs: path={path}, rows={len(ids)}.")
    if expected_dimensions is not None:
        for column, width in dimensions.items():
            if column in expected_dimensions and width != int(expected_dimensions[column]):
                raise ValueError(f"CV embedding cache profile dimension mismatch: path={path}, column={column!r}, expected={expected_dimensions[column]}, actual={width}.")
        if total > 0:
            missing_dimensions = [column for column in expected_dimensions if column not in dimensions]
            if missing_dimensions:
                raise ValueError(f"CV embedding cache profile columns have no observed dimensions: path={path}, missing={missing_dimensions!r}, rows={total}.")
    if total != int(expected["row_count"]):
        raise ValueError(
            f"CV embedding cache row count mismatch: path={path}, expected={expected['row_count']}, actual={total}."
        )
    digest = ordered_id_digest(ids)
    if digest != expected["ordered_id_digest"]:
        raise ValueError(
            f"CV embedding cache ID digest mismatch: path={path}, expected={expected['ordered_id_digest']}, actual={digest}."
        )
    return {"row_count": total, "ordered_id_digest": digest, "dimensions": dimensions}


def validate_cv_embedding_cache(
    manifest_path: str | Path,
    *,
    expected_checkpoint_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_native_identity: Mapping[str, Any] | None = None,
    expected_profile_hash: str | None = None,
    expected_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    raw_path = Path(manifest_path).expanduser()
    if raw_path.is_symlink():
        raise ValueError(f"CV embedding cache manifest must not be symlinked: path={raw_path}, target={os.readlink(raw_path)!r}.")
    path = raw_path.resolve()
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read CV embedding cache manifest: path={path}, error={exc}.") from exc
    if payload.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"Unsupported CV embedding cache schema: path={path}, actual={payload.get('schema')!r}, expected={CACHE_SCHEMA!r}.")
    if expected_checkpoint_sha256 is not None and payload.get("checkpoint_sha256") != expected_checkpoint_sha256:
        raise ValueError(f"CV embedding cache checkpoint binding mismatch: path={path}, expected={expected_checkpoint_sha256}, actual={payload.get('checkpoint_sha256')!r}.")
    if expected_metadata_sha256 is not None and payload.get("metadata_sha256") != expected_metadata_sha256:
        raise ValueError(f"CV embedding cache metadata binding mismatch: path={path}, expected={expected_metadata_sha256}, actual={payload.get('metadata_sha256')!r}.")
    native_identity = payload.get("native_identity")
    if not isinstance(native_identity, Mapping):
        raise ValueError(f"CV embedding cache lacks native identity: path={path}, actual={native_identity!r}.")
    if payload.get("binding_version") == "cv-cache-binding-v2" and native_identity.get("native_schema") != "cv-native-v2":
        raise ValueError(f"CV embedding cache native schema mismatch: path={path}, expected='cv-native-v2', actual={native_identity.get('native_schema')!r}.")
    if expected_native_identity is not None and native_identity != dict(expected_native_identity):
        raise ValueError(f"CV embedding cache native identity mismatch: path={path}, expected={dict(expected_native_identity)!r}, actual={native_identity!r}.")
    if expected_profile_hash is not None:
        actual_profile = payload.get("profile")
        if not isinstance(actual_profile, Mapping) or actual_profile.get("profile_hash") != expected_profile_hash:
            raise ValueError(f"CV embedding cache profile mismatch: path={path}, expected_hash={expected_profile_hash!r}, actual_profile={actual_profile!r}.")
    files = payload.get("files")
    if not isinstance(files, Mapping) or set(files) != {"train", "val", "test"}:
        raise ValueError(f"CV embedding cache manifest must declare train/val/test files: path={path}, files={files!r}.")
    root = path.parent
    profile = payload.get("profile")
    if not isinstance(profile, Mapping):
        raise ValueError(f"CV embedding cache manifest lacks export profile: path={path}.")
    required = ["spectrum_id", "encoder_embedding"]
    required.extend(profile.get("required_columns", []))
    expected_dimensions = {}
    if "encoder_dim" in profile:
        expected_dimensions["encoder_embedding"] = int(profile["encoder_dim"])
    for field, source in (("output_dims", "output_columns"), ("hidden_dims", "hidden_columns")):
        dimensions = profile.get(field, {})
        columns = profile.get(source, {})
        if isinstance(dimensions, Mapping) and isinstance(columns, Mapping):
            expected_dimensions.update({str(columns[target]): int(width) for target, width in dimensions.items() if target in columns})
    if payload.get("binding_version") == "cv-cache-binding-v2" and (not isinstance(payload.get("checkpoint_path"), str) or not payload.get("checkpoint_path") or not isinstance(payload.get("metadata_path"), str) or not payload.get("metadata_path")):
        raise ValueError(f"CV embedding cache manifest lacks checkpoint_path/metadata_path bindings: path={path}, fields={sorted(payload)}.")
    if payload.get("binding_version") == "cv-cache-binding-v2":
        role_attestations = payload.get("role_populations")
        if not isinstance(role_attestations, Mapping) or set(role_attestations) != {"train", "val", "test"}:
            raise ValueError(f"CV embedding cache lacks complete role population attestations: manifest={path}, roles={role_attestations!r}.")
        for role, role_record in role_attestations.items():
            if role not in {"train", "val", "test"} or not isinstance(role_record, Mapping):
                raise ValueError(f"Malformed CV role population attestation: manifest={path}, role={role!r}, record={role_record!r}.")
            required_role_fields = {"role", "original_count", "survivor_count", "source_ordered_id_digest", "survivor_ordered_id_digest", "filtering_contract", "ordering_contract", "status", "reason"}
            if set(role_record) != required_role_fields or role_record.get("role") != role:
                raise ValueError(f"Incomplete CV role population attestation: manifest={path}, role={role!r}, fields={sorted(role_record)}.")
            if role_record["status"] not in {"present", "empty_native_role", "empty_after_canonical_filter"}:
                raise ValueError(f"Unsupported CV role population status: manifest={path}, role={role!r}, status={role_record['status']!r}.")
            if int(role_record["survivor_count"]) < 0 or int(role_record["original_count"]) < int(role_record["survivor_count"]):
                raise ValueError(f"Invalid CV role population counts: manifest={path}, role={role!r}, record={dict(role_record)!r}.")
            if role_record["status"] == "present" and int(role_record["survivor_count"]) == 0:
                raise ValueError(f"Present CV role population has no survivors: manifest={path}, role={role!r}.")
            if role_record["status"] == "empty_native_role" and int(role_record["original_count"]) != 0:
                raise ValueError(f"empty_native_role has source rows: manifest={path}, role={role!r}, record={dict(role_record)!r}.")
            if role_record["status"] == "empty_after_canonical_filter" and (int(role_record["original_count"]) == 0 or int(role_record["survivor_count"]) != 0):
                raise ValueError(f"empty_after_canonical_filter has inconsistent counts: manifest={path}, role={role!r}, record={dict(role_record)!r}.")
            if role_record["status"] != "present" and not role_record.get("reason"):
                raise ValueError(f"Empty CV role population lacks reason: manifest={path}, role={role!r}, record={dict(role_record)!r}.")
        for field, digest_field in (("checkpoint_path", "checkpoint_sha256"), ("metadata_path", "metadata_sha256")):
            bound_path = Path(str(payload[field])).expanduser()
            if bound_path.is_symlink() or not bound_path.is_file():
                raise ValueError(f"CV embedding cache bound {field} is missing or symlinked: manifest={path}, bound_path={bound_path}, is_symlink={bound_path.is_symlink()}.")
            actual_bound_sha = _sha256(bound_path)
            if actual_bound_sha != payload[digest_field]:
                raise ValueError(f"CV embedding cache bound artifact hash mismatch: manifest={path}, field={field}, bound_path={bound_path}, expected={payload[digest_field]!r}, actual={actual_bound_sha!r}.")
        metadata_payload = json.loads(Path(str(payload["metadata_path"])).read_text())
        declared_cache = metadata_payload.get("cache_manifest_path")
        expected_cache_path = Path(expected_manifest_path).expanduser().resolve() if expected_manifest_path is not None else path
        if declared_cache is not None and Path(str(declared_cache)).expanduser().resolve() != expected_cache_path:
            raise ValueError(f"CV embedding cache metadata path binding mismatch: manifest={path}, expected_cache_manifest_path={expected_cache_path}, metadata_path={payload['metadata_path']}, metadata_cache_manifest_path={declared_cache!r}.")
    result = dict(payload)
    result["validated_files"] = {}
    for role, entry in files.items():
        if not isinstance(entry, Mapping) or "path" not in entry:
            raise ValueError(f"Malformed CV embedding cache file entry: role={role!r}, manifest={path}.")
        cache_path = root / str(entry["path"])
        role_record = entry.get("role_population")
        declared_role = payload.get("role_populations", {}).get(role)
        if role_record != declared_role:
            raise ValueError(f"CV embedding cache role attestation mismatch: manifest={path}, role={role!r}, file_record={role_record!r}, manifest_record={declared_role!r}.")
        result["validated_files"][role] = _validate_file(cache_path, entry, required_columns=tuple(required), expected_dimensions=expected_dimensions, enforce_dtypes=payload.get("binding_version") == "cv-cache-binding-v2")
    return result


def publish_cv_embedding_cache(
    staging_dir: str | Path,
    final_dir: str | Path,
    *,
    checkpoint_sha256: str,
    metadata_sha256: str,
    profile: Mapping[str, Any],
    checkpoint_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    native_identity: Mapping[str, Any],
    role_populations: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    """Validate a fully written staging directory and publish it atomically."""
    legacy_fixture = checkpoint_path is None and metadata_path is None and role_populations is None
    if not legacy_fixture and (checkpoint_path is None or metadata_path is None or role_populations is None):
        raise ValueError(
            "CV embedding cache publication requires checkpoint_path, metadata_path, "
            f"and role_populations for v2 binding; checkpoint_path={checkpoint_path!r}, "
            f"metadata_path={metadata_path!r}, role_populations_present={role_populations is not None}."
        )
    stage = Path(staging_dir).expanduser().resolve()
    final = Path(final_dir).expanduser().resolve()
    stage.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    for role in ("train", "val", "test"):
        cache = stage / f"{role}_embeddings.parquet"
        parquet = pq.ParquetFile(cache)
        ids: list[int] = []
        for batch in parquet.iter_batches(columns=["spectrum_id"], batch_size=8192):
            ids.extend(int(value) for value in batch.column(0).to_pylist())
        # The member must be durable before its digest can authorize an
        # atomic publication.  If this fails, no manifest or final directory
        # is published and the caller can safely retry from staging cleanup.
        _fsync_file(cache)
        entries[role] = {
            "path": cache.name,
            "sha256": _sha256(cache),
            "row_count": len(ids),
            "ordered_id_digest": ordered_id_digest(ids),
        }
        if role_populations is not None:
            expected_role = role_populations.get(role)
            if expected_role is None:
                raise ValueError(f"CV cache publication lacks role population attestation: role={role!r}.")
            expected_count = int(expected_role["survivor_count"])
            expected_digest = str(expected_role["survivor_ordered_id_digest"])
            if len(ids) != expected_count or ordered_id_digest(ids) != expected_digest:
                raise ValueError(f"CV cache role coverage mismatch: role={role!r}, expected_count={expected_count}, actual_count={len(ids)}, expected_digest={expected_digest!r}, actual_digest={ordered_id_digest(ids)!r}.")
        entries[role]["role_population"] = dict(role_populations[role]) if role_populations is not None else None
    payload = {
        "schema": CACHE_SCHEMA,
        "binding_version": "legacy-test-binding" if legacy_fixture else "cv-cache-binding-v2",
        "checkpoint_path": str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else "",
        "metadata_path": str(Path(metadata_path).resolve()) if metadata_path is not None else "",
        "checkpoint_sha256": checkpoint_sha256,
        "metadata_sha256": metadata_sha256,
        "native_identity": dict(native_identity),
        "role_populations": {role: dict(value) for role, value in (role_populations or {}).items()},
        "profile": dict(profile),
        "files": entries,
    }
    manifest = stage / "cache_manifest.json"
    temp = manifest.with_name(f".{manifest.name}.tmp")
    with temp.open("w") as handle:
        handle.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    with temp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temp, manifest)
    directory_fd = os.open(stage, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    # The metadata binds the eventual immutable location, not this transient
    # staging directory. Validate the staged files while honoring that final
    # binding, then validate again after the atomic rename.
    validate_cv_embedding_cache(
        manifest,
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_metadata_sha256=metadata_sha256,
        expected_profile_hash=str(profile["profile_hash"]) if profile.get("profile_hash") else None,
        expected_manifest_path=final / "cache_manifest.json",
    )
    if final.is_symlink():
        raise ValueError(f"Refusing to replace symlinked CV embedding cache destination: path={final}, target={os.readlink(final)!r}.")
    if final.exists():
        try:
            validate_cv_embedding_cache(
                final / "cache_manifest.json",
                expected_checkpoint_sha256=checkpoint_sha256,
                expected_metadata_sha256=metadata_sha256,
                expected_profile_hash=str(profile["profile_hash"]) if profile.get("profile_hash") else None,
            )
        except (OSError, ValueError) as exc:
            stale = final.with_name(f".{final.name}.stale-{os.getpid()}-{hashlib.sha256(str(exc).encode()).hexdigest()[:12]}")
            os.replace(final, stale)
            import shutil
            shutil.rmtree(stale)
        else:
            import shutil
            shutil.rmtree(stage)
            return final / "cache_manifest.json"
    os.replace(stage, final)
    parent_fd = os.open(final.parent, os.O_RDONLY)
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)
    final_manifest = final / "cache_manifest.json"
    validate_cv_embedding_cache(
        final_manifest,
        expected_checkpoint_sha256=checkpoint_sha256,
        expected_metadata_sha256=metadata_sha256,
        expected_profile_hash=str(profile["profile_hash"]) if profile.get("profile_hash") else None,
    )
    return final_manifest
