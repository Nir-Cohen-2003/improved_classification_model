"""Fail-closed validation for the complete list-exclude CV checkpoint set."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

CV_CHECKPOINT_SCHEMA = "list-exclude-cv-checkpoints-v2"
CV_NATIVE_SCHEMA = "cv-native-v2"
ORDERED_ID_DIGEST_VERSION = "ordered-spectrum-id-sha256-int64le-v1"


def ordered_id_digest(ids: Any) -> str:
    """Digest an ordered ID sequence without sorting or materializing rows."""
    digest = hashlib.sha256()
    for value in ids:
        try:
            integer = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Spectrum IDs must be integer-compatible for ordered digest: value={value!r}.") from exc
        digest.update(integer.to_bytes(8, "little", signed=True))
    return digest.hexdigest()


@dataclass(frozen=True)
class CVRolePopulation:
    role: str
    original_count: int
    survivor_count: int
    source_ordered_id_digest: str
    survivor_ordered_id_digest: str
    filtering_contract: str = "canonical-survivor-v1"
    ordering_contract: str = "spectrum-order-v1"
    status: str = "present"
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"present", "empty_native_role", "empty_after_canonical_filter"}:
            raise ValueError(f"Unsupported CV role population status={self.status!r}, role={self.role!r}.")
        if self.original_count < 0 or self.survivor_count < 0 or self.survivor_count > self.original_count:
            raise ValueError(
                f"Invalid CV role population counts: role={self.role!r}, "
                f"original_count={self.original_count}, survivor_count={self.survivor_count}."
            )
        if not isinstance(self.role, str) or self.role not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported CV role population role={self.role!r}; expected one of train/val/test.")
        if not isinstance(self.source_ordered_id_digest, str) or not self.source_ordered_id_digest:
            raise ValueError(f"CV role population source digest must be non-empty: role={self.role!r}, value={self.source_ordered_id_digest!r}.")
        if not isinstance(self.survivor_ordered_id_digest, str) or not self.survivor_ordered_id_digest:
            raise ValueError(f"CV role population survivor digest must be non-empty: role={self.role!r}, value={self.survivor_ordered_id_digest!r}.")
        if self.status == "present" and self.survivor_count == 0:
            raise ValueError(f"Present CV role population cannot have zero survivors: role={self.role!r}.")
        if self.status == "empty_native_role" and self.original_count != 0:
            raise ValueError(f"empty_native_role requires original_count=0: role={self.role!r}, original_count={self.original_count}.")
        if self.status == "empty_after_canonical_filter" and (self.original_count <= 0 or self.survivor_count != 0):
            raise ValueError(f"empty_after_canonical_filter requires positive original_count and zero survivors: role={self.role!r}, original_count={self.original_count}, survivor_count={self.survivor_count}.")
        if self.status != "present" and not isinstance(self.reason, str) or self.status != "present" and not self.reason:
            raise ValueError(f"Empty CV role population requires a non-empty reason: role={self.role!r}, status={self.status!r}, reason={self.reason!r}.")
        if self.status == "present" and self.reason is not None:
            raise ValueError(f"Present CV role population cannot carry an empty-role reason: role={self.role!r}, reason={self.reason!r}.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "original_count": self.original_count,
            "survivor_count": self.survivor_count,
            "source_ordered_id_digest": self.source_ordered_id_digest,
            "survivor_ordered_id_digest": self.survivor_ordered_id_digest,
            "filtering_contract": self.filtering_contract,
            "ordering_contract": self.ordering_contract,
            "status": self.status,
            "reason": self.reason,
        }


def sha256_file(path: str | Path) -> str:
    location = Path(path)
    digest = hashlib.sha256()
    try:
        with location.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"Unable to hash CV checkpoint artifact {location}: {exc}") from exc
    return digest.hexdigest()


@dataclass(frozen=True)
class CVFoldContext:
    fold_id: int
    cv_folds: int
    splitting_seed: int
    native_schema: str
    split_manifest_id: str
    assignment_digest: str
    exclusion_keys_digest: str
    source_digest: str
    heldout_key_digest: str
    complement_key_digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "cv_folds": self.cv_folds,
            "splitting_seed": self.splitting_seed,
            "native_schema": self.native_schema,
            "split_manifest_id": self.split_manifest_id,
            "assignment_digest": self.assignment_digest,
            "exclusion_keys_digest": self.exclusion_keys_digest,
            "source_digest": self.source_digest,
            "heldout_key_digest": self.heldout_key_digest,
            "complement_key_digest": self.complement_key_digest,
        }


@dataclass(frozen=True)
class CVCheckpointMember:
    fold_id: int
    checkpoint_path: Path
    metadata_path: Path
    checkpoint_sha256: str
    metadata_sha256: str
    cache_manifest_path: Path | None = None
    cache_manifest_sha256: str | None = None


@dataclass(frozen=True)
class CVCheckpointSet:
    manifest_path: Path
    schema: str
    cv_folds: int
    splitting_seed: int
    source_digest: str
    split_manifest_id: str
    assignment_digest: str
    exclusion_keys_digest: str
    members: tuple[CVCheckpointMember, ...]
    set_sha256: str


def _read_manifest(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read CV checkpoint manifest {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"Malformed CV checkpoint manifest {path}: expected JSON object, got {type(payload).__name__}.")
    required = {"schema", "native_schema", "cv_folds", "splitting_seed", "source_digest", "split_manifest_id", "assignment_digest", "exclusion_keys_digest", "folds"}
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Malformed CV checkpoint manifest {path}: missing={missing}, actual_fields={sorted(payload)}.")
    if payload["schema"] != CV_CHECKPOINT_SCHEMA:
        raise ValueError(f"Malformed CV checkpoint manifest {path}: schema={payload['schema']!r}, expected={CV_CHECKPOINT_SCHEMA!r}.")
    if payload["native_schema"] != CV_NATIVE_SCHEMA:
        raise ValueError(f"Malformed CV checkpoint manifest {path}: native_schema={payload['native_schema']!r}, expected={CV_NATIVE_SCHEMA!r}.")
    folds = payload["folds"]
    if not isinstance(folds, list):
        raise ValueError(f"Malformed CV checkpoint manifest {path}: folds must be a list, got {type(folds).__name__}.")
    return payload


def _validate_member_metadata(path: Path, *, fold_id: int, manifest: Mapping[str, Any]) -> None:
    """Validate fold metadata before any checkpoint tensor materialization."""
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"CV checkpoint metadata is not valid JSON: fold={fold_id}, path={path}, error={exc}.") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"CV checkpoint metadata must be a JSON object: fold={fold_id}, path={path}, actual={type(payload).__name__}.")
    if "fold_id" not in payload:
        raise ValueError(f"CV checkpoint metadata is missing fold_id: fold={fold_id}, path={path}, fields={sorted(payload)}.")
    if payload["fold_id"] != fold_id:
        raise ValueError(f"CV checkpoint metadata fold mismatch: manifest_fold={fold_id}, metadata_fold={payload['fold_id']!r}, path={path}.")
    required_metadata = {"fold_id", "native_schema", "cv_folds", "split_manifest_id", "assignment_digest", "exclusion_keys_digest", "source_digest", "splitting_seed", "heldout_key_digest", "complement_key_digest", "native_identity", "cv_role_populations", "selection_monitor"}
    missing = sorted(required_metadata - set(payload))
    if missing:
        raise ValueError(f"CV checkpoint metadata is incomplete: fold={fold_id}, path={path}, missing={missing!r}.")
    if payload["native_schema"] != manifest["native_schema"]:
        raise ValueError(f"CV checkpoint metadata native_schema mismatch: fold={fold_id}, expected={manifest['native_schema']!r}, actual={payload['native_schema']!r}, path={path}.")
    if not isinstance(payload["native_identity"], Mapping) or payload["native_identity"].get("native_schema") != CV_NATIVE_SCHEMA:
        raise ValueError(f"CV checkpoint metadata native_identity is incomplete: fold={fold_id}, path={path}, value={payload['native_identity']!r}.")
    role_populations = payload["cv_role_populations"]
    if not isinstance(role_populations, Mapping) or set(role_populations) != {"train", "val", "test"}:
        raise ValueError(f"CV checkpoint metadata role populations are incomplete: fold={fold_id}, path={path}, roles={role_populations!r}.")
    if not isinstance(payload["selection_monitor"], Mapping) or not payload["selection_monitor"].get("metric"):
        raise ValueError(f"CV checkpoint metadata selection monitor is incomplete: fold={fold_id}, path={path}, value={payload['selection_monitor']!r}.")
    for field in ("cv_folds", "split_manifest_id", "assignment_digest", "exclusion_keys_digest", "source_digest", "splitting_seed"):
        if payload[field] != manifest[field]:
            raise ValueError(f"CV checkpoint metadata {field} mismatch: fold={fold_id}, expected={manifest[field]!r}, actual={payload[field]!r}, path={path}.")


def validate_cv_checkpoint_set(
    manifest_path: str | Path,
    *, expected_folds: int | None = None,
    expected_split_manifest_id: str | None = None,
    expected_assignment_digest: str | None = None,
    expected_exclusion_keys_digest: str | None = None,
    expected_splitting_seed: int | None = None,
    expected_source_digest: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> CVCheckpointSet:
    """Validate every member and return an ordered immutable checkpoint set.

    This function only hashes and validates metadata files.  It deliberately
    does not materialize a checkpoint or inspect tensors; callers can invoke it
    before constructing a model or datamodule.
    """
    path = Path(manifest_path).expanduser().resolve()
    if expected_manifest_sha256 is not None:
        actual_manifest_sha256 = sha256_file(path)
        if actual_manifest_sha256 != expected_manifest_sha256:
            raise ValueError(f"CV checkpoint manifest SHA mismatch: path={path}, expected={expected_manifest_sha256}, actual={actual_manifest_sha256}.")
    payload = _read_manifest(path)
    cv_folds = payload["cv_folds"]
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(f"CV checkpoint manifest {path}: cv_folds must be a non-boolean integer >=2, got {cv_folds!r}.")
    if expected_folds is not None and cv_folds != expected_folds:
        raise ValueError(f"CV checkpoint set fold-count mismatch: expected={expected_folds}, actual={cv_folds}, manifest={path}.")
    splitting_seed = payload["splitting_seed"]
    if isinstance(splitting_seed, bool) or not isinstance(splitting_seed, int):
        raise ValueError(f"CV checkpoint manifest splitting_seed must be a non-boolean integer; actual={splitting_seed!r}.")
    if expected_splitting_seed is not None and splitting_seed != expected_splitting_seed:
        raise ValueError(f"CV checkpoint set splitting_seed mismatch: expected={expected_splitting_seed!r}, actual={splitting_seed!r}, manifest={path}.")
    if expected_source_digest is not None and payload["source_digest"] != expected_source_digest:
        raise ValueError(f"CV checkpoint set source_digest mismatch: expected={expected_source_digest!r}, actual={payload['source_digest']!r}, manifest={path}.")
    checks = (
        ("split_manifest_id", expected_split_manifest_id),
        ("assignment_digest", expected_assignment_digest),
        ("exclusion_keys_digest", expected_exclusion_keys_digest),
    )
    for field, expected in checks:
        if expected is not None and payload[field] != expected:
            raise ValueError(f"CV checkpoint set {field} mismatch: expected={expected!r}, actual={payload[field]!r}, manifest={path}.")
    folds = payload["folds"]
    actual_ids = [member.get("fold_id") for member in folds if isinstance(member, Mapping)]
    expected_ids = list(range(cv_folds))
    integer_ids = [fold for fold in actual_ids if isinstance(fold, int) and not isinstance(fold, bool)]
    duplicates = sorted({fold for fold in integer_ids if integer_ids.count(fold) > 1})
    missing = sorted(set(expected_ids) - set(integer_ids))
    out_of_range: list[Any] = sorted({fold for fold in integer_ids if fold not in expected_ids})
    out_of_range.extend(repr(fold) for fold in actual_ids if not isinstance(fold, int) or isinstance(fold, bool))
    if len(folds) != cv_folds or missing or duplicates or out_of_range:
        raise ValueError(f"CV checkpoint set {path}: expected folds={expected_ids}, actual={actual_ids}, missing={missing}, duplicates={duplicates}, out_of_range={out_of_range}.")
    members: list[CVCheckpointMember] = []
    for raw in sorted(folds, key=lambda item: item["fold_id"]):
        required = {"fold_id", "checkpoint_path", "metadata_path", "checkpoint_sha256", "metadata_sha256", "heldout_key_digest", "complement_key_digest"}
        if "cache_binding_optional" in payload:
            raise ValueError(f"CV checkpoint manifest uses forbidden cache_binding_optional bypass: path={path}, value={payload['cache_binding_optional']!r}.")
        strict_cache_binding = True
        required |= {"cache_manifest_path", "cache_manifest_sha256"}
        if set(raw) != required:
            raise ValueError(f"CV checkpoint member fold={raw.get('fold_id')!r} has fields={sorted(raw)}, expected={sorted(required)}.")
        checkpoint = Path(raw["checkpoint_path"]).expanduser()
        metadata = Path(raw["metadata_path"]).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        if not metadata.is_absolute():
            metadata = path.parent / metadata
        for label, artifact, expected_sha in (("checkpoint", checkpoint, raw["checkpoint_sha256"]), ("metadata", metadata, raw["metadata_sha256"])):
            if not artifact.is_file():
                raise ValueError(f"CV checkpoint member fold={raw['fold_id']}: {label} artifact is missing: path={artifact}.")
            actual_sha = sha256_file(artifact)
            if actual_sha != expected_sha:
                raise ValueError(f"CV checkpoint member fold={raw['fold_id']}: {label} SHA mismatch path={artifact}, expected={expected_sha}, actual={actual_sha}.")
        _validate_member_metadata(metadata, fold_id=int(raw["fold_id"]), manifest=payload)
        metadata_payload = json.loads(metadata.read_text())
        for field in ("heldout_key_digest", "complement_key_digest"):
            if metadata_payload[field] != raw[field]:
                raise ValueError(f"CV checkpoint member {field} mismatch: fold={raw['fold_id']}, manifest={raw[field]!r}, metadata={metadata_payload[field]!r}.")
        cache_manifest = None
        cache_sha = None
        declared_cache = metadata_payload.get("cache_manifest_path")
        if strict_cache_binding and (not isinstance(declared_cache, str) or not declared_cache):
            raise ValueError(f"CV checkpoint metadata lacks cache_manifest_path binding: fold={raw['fold_id']}, path={metadata}.")
        if strict_cache_binding:
            cache_manifest = Path(raw["cache_manifest_path"]).expanduser()
            if not cache_manifest.is_absolute():
                cache_manifest = path.parent / cache_manifest
            if Path(str(declared_cache)).expanduser().resolve() != cache_manifest.resolve():
                raise ValueError(f"CV checkpoint metadata/cache path mismatch: fold={raw['fold_id']}, metadata_path={metadata}, metadata_cache={declared_cache!r}, manifest_cache={str(cache_manifest)!r}.")
            if not cache_manifest.is_file():
                raise ValueError(f"CV checkpoint member cache manifest is missing: fold={raw['fold_id']}, path={cache_manifest}.")
            actual_cache_sha = sha256_file(cache_manifest)
            if actual_cache_sha != raw["cache_manifest_sha256"]:
                raise ValueError(f"CV checkpoint member cache manifest SHA mismatch: fold={raw['fold_id']}, path={cache_manifest}, expected={raw['cache_manifest_sha256']}, actual={actual_cache_sha}.")
            from .cv_embedding_cache import validate_cv_embedding_cache
            expected_native = metadata_payload.get("native_identity")
            if not isinstance(expected_native, Mapping):
                raise ValueError(f"CV checkpoint metadata lacks native_identity attestation: fold={raw['fold_id']}, path={metadata}.")
            cache_payload = validate_cv_embedding_cache(
                cache_manifest,
                expected_checkpoint_sha256=raw["checkpoint_sha256"],
                expected_metadata_sha256=raw["metadata_sha256"],
                expected_native_identity=expected_native,
            )
            if cache_payload.get("role_populations") != metadata_payload["cv_role_populations"]:
                raise ValueError(f"CV checkpoint/cache role population mismatch: fold={raw['fold_id']}, metadata_roles={metadata_payload['cv_role_populations']!r}, cache_roles={cache_payload.get('role_populations')!r}.")
            cache_sha = raw["cache_manifest_sha256"]
        members.append(CVCheckpointMember(int(raw["fold_id"]), checkpoint.resolve(), metadata.resolve(), raw["checkpoint_sha256"], raw["metadata_sha256"], cache_manifest.resolve() if cache_manifest is not None else None, cache_sha))
    # Set identity includes order and all member content, not merely the parent path.
    set_payload = {"schema": payload["schema"], "native_schema": payload["native_schema"], "cv_folds": cv_folds, "splitting_seed": payload["splitting_seed"], "source_digest": payload["source_digest"], "split_manifest_id": payload["split_manifest_id"], "assignment_digest": payload["assignment_digest"], "exclusion_keys_digest": payload["exclusion_keys_digest"], "members": [{"fold_id": member.fold_id, "checkpoint_sha256": member.checkpoint_sha256, "metadata_sha256": member.metadata_sha256, "cache_manifest_path": str(member.cache_manifest_path) if member.cache_manifest_path is not None else None, "cache_manifest_sha256": member.cache_manifest_sha256} for member in members]}
    set_sha = hashlib.sha256(json.dumps(set_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return CVCheckpointSet(path, payload["schema"], cv_folds, int(payload["splitting_seed"]), str(payload["source_digest"]), payload["split_manifest_id"], payload["assignment_digest"], payload["exclusion_keys_digest"], tuple(members), set_sha)


def resolve_cv_checkpoint_set(manifest_path: str | Path, **kwargs: Any) -> CVCheckpointSet:
    """Resolve exactly the complete set; never choose a first/implicit fold."""
    return validate_cv_checkpoint_set(manifest_path, **kwargs)
