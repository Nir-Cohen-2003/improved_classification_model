"""Canonical exclusion-list key parsing shared by one-shot and CV splits."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

KEY_COLUMN = "base_inchikey"


@dataclass(frozen=True)
class ExclusionAudit:
    path: str
    raw_row_count: int
    unique_key_count: int
    duplicate_row_count: int
    matched_key_count: int
    unmatched_key_count: int
    raw_file_sha256: str
    key_set_digest: str


def key_set_digest(keys: list[str] | tuple[str, ...] | set[str]) -> str:
    """Return the stable digest of a canonical key set."""
    payload = json.dumps(sorted(keys), separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def load_exclusion_keys(path: str | Path, *, method: str) -> tuple[pl.DataFrame, ExclusionAudit]:
    """Read exact uppercase, non-null keys without silently normalizing them."""
    location = Path(path)
    if not location.is_file():
        raise FileNotFoundError(f"{method} exclusion CSV is not a readable file: {location}")
    try:
        raw = pl.read_csv(location, infer_schema_length=0)
    except Exception as exc:
        raise ValueError(f"Unable to read {method} exclusion CSV {location}: {exc}") from exc
    if KEY_COLUMN not in raw.columns:
        raise ValueError(f"{method} CSV {location}: expected column {KEY_COLUMN!r}; actual columns={raw.columns!r}.")
    values = raw.get_column(KEY_COLUMN)
    null_rows = [idx for idx, value in enumerate(values) if value is None]
    if null_rows:
        raise ValueError(f"{method} CSV {location}: {KEY_COLUMN!r} contains null values at rows={null_rows[:10]!r}; expected exact uppercase strings.")
    bad_types = sorted({type(value).__name__ for value in values if not isinstance(value, str)})
    if bad_types:
        raise ValueError(f"{method} CSV {location}: {KEY_COLUMN!r} must contain strings; observed types={bad_types!r}.")
    bad = [(idx, value) for idx, value in enumerate(values) if value != value.upper() or value != value.strip()]
    if bad:
        raise ValueError(f"{method} CSV {location}: non-uppercase or surrounding-whitespace keys at rows={[i for i, _ in bad[:10]]!r}, values={[v for _, v in bad[:10]]!r}; no normalization is performed.")
    unique = sorted(set(values))
    duplicate_count = len(values) - len(unique)
    digest = key_set_digest(unique)
    audit = ExclusionAudit(str(location), len(values), len(unique), duplicate_count, 0, len(unique), hashlib.sha256(location.read_bytes()).hexdigest(), digest)
    return pl.DataFrame({KEY_COLUMN: unique}, schema={KEY_COLUMN: pl.String}), audit
