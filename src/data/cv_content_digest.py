"""Bounded semantic content digests for native CV parquet artifacts.

The v2 digest is deliberately independent of parquet row order and physical
encoding.  Rows are encoded one at a time, reduced to fixed-width SHA256
values, externally sorted, and streamed into the final digest.  This keeps
nested spectral columns out of Python memory all at once.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterable

import polars as pl

SCHEMA = "cv-content-digest-v2"


def _normalise(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "NaN"}
        if math.isinf(value):
            return {"__float__": "-Infinity" if value < 0 else "Infinity"}
        if value == 0.0 and math.copysign(1.0, value) < 0:
            return {"__float__": "-0.0"}
        return value
    if isinstance(value, dict):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    # Polars returns Python scalar values for Array/List fields.  A few
    # extension scalar types expose to_list/to_dict but are not part of the
    # prepared schema; fail explicitly rather than using lossy repr().
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if hasattr(value, "isoformat"):
        return {"__datetime__": value.isoformat()}
    raise TypeError(f"Unsupported value in CV digest: type={type(value).__name__}, value={value!r}")


def _schema_value(dtype: Any) -> Any:
    """Encode Polars dtypes structurally, without relying on repr text."""
    if isinstance(dtype, pl.List):
        return {"kind": "list", "inner": _schema_value(dtype.inner)}
    if isinstance(dtype, pl.Array):
        return {"kind": "array", "inner": _schema_value(dtype.inner), "width": int(dtype.width)}
    if isinstance(dtype, pl.Struct):
        return {
            "kind": "struct",
            "fields": [[field.name, _schema_value(field.dtype)] for field in dtype.fields],
        }
    # Primitive Polars types have distinct concrete class names (Int32,
    # Float64, String, ...).  Decimal and other parameterised types retain
    # their explicit parameters as a final, deterministic fallback.
    if type(dtype).__name__ == "DataTypeClass":
        return {"kind": dtype.base_type().__name__}
    name = type(dtype).__name__
    if name == "Decimal":
        return {"kind": name, "precision": dtype.precision, "scale": dtype.scale}
    return {"kind": name}


def _header(frame_schema: dict[str, Any], row_count: int) -> bytes:
    payload = {"schema": SCHEMA, "columns": [[name, _schema_value(dtype)] for name, dtype in frame_schema.items()], "row_count": int(row_count)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return len(encoded).to_bytes(8, "big") + encoded


def _row_hash(row: Iterable[Any]) -> bytes:
    encoded = json.dumps([_normalise(value) for value in row], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).digest()


def _iter_frame_hashes(frame: pl.DataFrame) -> Iterable[bytes]:
    for row in frame.iter_rows():
        yield _row_hash(row)


def _write_run(hashes: list[bytes], path: Path) -> None:
    hashes.sort()
    with path.open("wb") as handle:
        for value in hashes:
            handle.write(value)


def _merge_runs(left: Path, right: Path, destination: Path) -> None:
    with left.open("rb") as lhs, right.open("rb") as rhs, destination.open("wb") as out:
        a, b = lhs.read(32), rhs.read(32)
        while a or b:
            if not b or (a and a <= b):
                out.write(a)
                a = lhs.read(32)
            else:
                out.write(b)
                b = rhs.read(32)


def _digest_runs(runs: list[Path], header: bytes) -> str:
    while len(runs) > 1:
        merged: list[Path] = []
        for index in range(0, len(runs), 2):
            if index + 1 == len(runs):
                merged.append(runs[index])
                continue
            destination = runs[index].with_name(f"merge-{uuid.uuid4().hex}.bin")
            _merge_runs(runs[index], runs[index + 1], destination)
            runs[index].unlink()
            runs[index + 1].unlink()
            merged.append(destination)
        runs = merged
    digest = hashlib.sha256()
    digest.update(b"CV-CONTENT-DIGEST\0")
    digest.update(header)
    if runs:
        with runs[0].open("rb") as handle:
            while chunk := handle.read(32 * 8192):
                digest.update(chunk)
    return digest.hexdigest()


def digest_dataframe(frame: pl.DataFrame, *, batch_size: int = 8192, scratch_dir: str | Path | None = None) -> str:
    """Digest a frame without constructing a Python list of all rows."""
    if batch_size <= 0:
        raise ValueError(f"CV digest batch_size must be positive; got {batch_size}.")
    root = Path(scratch_dir) if scratch_dir is not None else None
    temporary = Path(tempfile.mkdtemp(prefix="cv-digest-", dir=root))
    runs: list[Path] = []
    try:
        count = 0
        hashes: list[bytes] = []
        run_id = 0
        for row in _iter_frame_hashes(frame):
            hashes.append(row)
            count += 1
            if len(hashes) >= batch_size:
                path = temporary / f"run-{run_id:08d}.bin"
                _write_run(hashes, path)
                runs.append(path)
                hashes = []
                run_id += 1
        if hashes:
            path = temporary / f"run-{run_id:08d}.bin"
            _write_run(hashes, path)
            runs.append(path)
        return _digest_runs(runs, _header(frame.schema, count))
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def digest_parquet(path: str | Path, *, batch_size: int = 8192, scratch_dir: str | Path | None = None) -> str:
    """Digest a parquet file through bounded lazy batches."""
    parquet = Path(path)
    if not parquet.is_file():
        raise FileNotFoundError(f"CV digest parquet path does not exist: {parquet}")
    if batch_size <= 0:
        raise ValueError(f"CV digest batch_size must be positive; got {batch_size}.")
    lazy = pl.scan_parquet(parquet)
    schema = lazy.collect_schema()
    temporary = Path(tempfile.mkdtemp(prefix="cv-digest-", dir=scratch_dir))
    runs: list[Path] = []
    try:
        count = 0
        run_id = 0
        batches = lazy.collect_batches(chunk_size=batch_size)
        for batch in batches:
            hashes = list(_iter_frame_hashes(batch))
            count += batch.height
            if hashes:
                path_run = temporary / f"run-{run_id:08d}.bin"
                _write_run(hashes, path_run)
                runs.append(path_run)
                run_id += 1
        return _digest_runs(runs, _header(dict(schema), count))
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
