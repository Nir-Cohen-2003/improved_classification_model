"""Shared aggregation and publication for multi-seed summary rows."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Collection

import polars as pl


def aggregate_summary(
    frame: pl.DataFrame,
    keys: list[str],
    metrics: tuple[str, ...],
) -> pl.DataFrame:
    """Aggregate metric values across observed seeds using the summary row contract."""
    expressions = [pl.col(metric).mean().alias(f"{metric}_mean") for metric in metrics]
    expressions += [pl.col(metric).std(ddof=1).alias(f"{metric}_std") for metric in metrics]
    expressions += [pl.col(metric).count().alias(f"{metric}_seed_count") for metric in metrics]
    expressions += [pl.len().alias("seed_count")]
    return frame.group_by(keys).agg(expressions)


def publish_summary_json(
    path: Path,
    rows: list[dict[str, object]] | dict[str, object],
    *,
    protected_paths: Collection[Path] = (),
) -> None:
    """Atomically publish strict JSON rows or metadata, refusing protected inputs."""
    resolved = path.resolve()
    protected = {candidate.resolve() for candidate in protected_paths}
    if resolved in protected:
        raise ValueError(f"Refusing to overwrite protected input artifact {resolved}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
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


def publish_summary_parquet(
    path: Path,
    frame: pl.DataFrame,
    *,
    protected_paths: Collection[Path] = (),
) -> None:
    """Atomically publish a Parquet summary, refusing protected inputs."""
    resolved = path.resolve()
    protected = {candidate.resolve() for candidate in protected_paths}
    if resolved in protected:
        raise ValueError(f"Refusing to overwrite protected input artifact {resolved}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        frame.write_parquet(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
