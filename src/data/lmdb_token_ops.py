"""
LMDB flat-binary writer for the token representation (Phase 3 of the
graph → tokens migration).

Emits a flat-binary (no-pickle) record format defined in
``SPECS/rust_token_loader_spec.md``. Each LMDB value is a self-describing
byte string — a small fixed header followed by raw contiguous arrays — that
can be decoded zero-copy via ``np.frombuffer`` in Python or by the
forthcoming Rust loader. No ``pickle`` is used anywhere in this module.

Record format (little-endian)
=============================

Header (26 bytes; the on-disk format is fixed to 26 bytes and any reader must
match it. The spec text in ``SPECS/rust_token_loader_spec.md`` incorrectly
states 24 bytes; the true layout is the one below):

    magic        : bytes[4]  = b"GTTK"
    version      : uint8     = 1
    F            : uint8     (formula_length, must match config)
    L            : uint16    (number of fragment tokens after truncation)
    has_mask     : uint8     (1 if mask bytes follow, else 0)
    ion_mode     : uint8     (0 = P, 1 = N)
    spectrum_id  : int64
    precursor_mz : float32
    energy       : float32   (raw collision_energy_NCE)

Body (contiguous raw arrays, in this order):

    cls_formula      : int32[F]
    fragment_formula : int32[L * F]      (empty when L == 0)
    cont             : float32[L * 3]    (dbe, intensity, mz_placeholder)
    mask             : uint8[L * L]       (only if has_mask == 1 AND L > 0)

The ``__len__`` key holds the record count as a packed int64
(``struct.pack('<q', count)``), **not** pickle.

Public functions
================

- :func:`build_full_tokens`              : stream the full token LMDB (via Rust TokenWriter)
- :func:`split_tokens_to_lmdb`           : project the full LMDB to per-split LMDBs
- :func:`compute_featurizer_meta_tokens` : compute ``featurizer_meta.json`` payload
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import struct
import uuid
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import polars as pl

import token_loader

from .logging_utils import log_call, log_function
from .mol_annotation import EMBEDDING_DIMS, annotation_column_name

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants for the flat-binary record format
# ---------------------------------------------------------------------------

MAGIC: bytes = b"GTTK"
VERSION: int = 2

# Header struct (little-endian, no internal padding):
#   <  4s  B  B  H  B  B  q  f  f
#     magic ver F  L  msk im  sid mz energy
_HEADER_FMT = struct.Struct("<4sBBHBBqff")
HEADER_SIZE: int = _HEADER_FMT.size  # 26

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_len(env: lmdb.Environment) -> int:
    """Read the ``__len__`` key as a little-endian int64. Returns 0 if missing."""
    with env.begin() as txn:
        raw = txn.get(b"__len__")
    if raw is None:
        return 0
    return int(struct.unpack("<q", raw)[0])


def _write_len(env: lmdb.Environment, count: int) -> None:
    """Write the ``__len__`` key as a little-endian int64 (no pickle)."""
    with env.begin(write=True) as txn:
        txn.put(b"__len__", struct.pack("<q", int(count)))


def _decode_spectrum_id_from_record(record: bytes) -> int:
    """Decode ``spectrum_id`` from the first ``HEADER_SIZE`` bytes of a record.

    Used to build the ``sid_to_idx`` mapping without deserializing the body.
    """
    if len(record) < HEADER_SIZE:
        raise ValueError(
            f"Record too short to contain header: len={len(record)}, "
            f"required >= {HEADER_SIZE}. This indicates a corrupt LMDB "
            f"or a write that did not use the token writer."
        )
    magic, version, _F, _L, _has_mask, _ion_mode, sid, _mz, _energy = (
        _HEADER_FMT.unpack(record[:HEADER_SIZE])
    )
    if magic != MAGIC:
        raise ValueError(
            f"Invalid magic in LMDB record: got {magic!r}, expected {MAGIC!r}. "
            f"This LMDB was not written by the token writer (or is corrupt)."
        )
    if version < 1 or version > VERSION:
        raise ValueError(
            f"Unsupported record version: got {version}, expected 1..={VERSION}. "
            f"This LMDB was written by a different/incompatible version."
        )
    return int(sid)


def scan_ordered_spectrum_ids(env: lmdb.Environment) -> list[int]:
    """Return spectrum IDs in the LMDB dataset order, validating every key.

    The numeric keys are the only dataset ordinal authority.  In particular,
    this deliberately does not use cursor order or a sidecar parquet row
    order; both are allowed to differ from the physical dataset order.
    """
    count = _read_len(env)
    if count < 0:
        raise ValueError(f"LMDB __len__ is negative: count={count}.")
    ordered: list[int] = []
    seen: dict[int, int] = {}
    with env.begin() as txn:
        for idx in range(count):
            key = str(idx).encode("ascii")
            raw = txn.get(key)
            if raw is None:
                raise ValueError(
                    f"LMDB dataset has missing numeric key index={idx}; "
                    f"__len__={count}. Keys must be contiguous 0..__len__-1."
                )
            sid = _decode_spectrum_id_from_record(bytes(raw))
            previous = seen.get(sid)
            if previous is not None:
                raise ValueError(
                    f"LMDB dataset has duplicate spectrum_id={sid} at "
                    f"indices {previous} and {idx}; count={count}."
                )
            seen[sid] = idx
            ordered.append(sid)
        extra: list[str] = []
        for key, _value in txn.cursor():
            if key == b"__len__":
                continue
            try:
                key_text = key.decode("ascii")
                key_idx = int(key_text)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(
                    f"LMDB contains non-numeric dataset key={key!r}; "
                    f"expected only __len__ and numeric keys 0..{count - 1}."
                ) from exc
            if key_text != str(key_idx) or key_idx < 0 or key_idx >= count:
                extra.append(key_text)
        if extra:
            raise ValueError(
                f"LMDB contains extra/noncanonical dataset keys={extra[:10]!r} "
                f"(total={len(extra)}); expected numeric keys 0..{count - 1}."
            )
    return ordered


def _build_sid_to_idx(env: lmdb.Environment, num_records: int) -> dict[int, int]:
    """Build a spectrum-ID map from the validated numeric dataset order."""
    ordered = scan_ordered_spectrum_ids(env)
    if len(ordered) != num_records:
        raise ValueError(
            f"Validated LMDB order has {len(ordered)} records but expected "
            f"num_records={num_records}; __len__ or LMDB contents changed."
        )
    return {sid: idx for idx, sid in enumerate(ordered)}


# ---------------------------------------------------------------------------
# Full LMDB build
# ---------------------------------------------------------------------------


@log_function
def _write_full_tokens_batches(
    batches,
    expected_rows: int,
    data_config,
    full_tokens_path: Path,
    mask_logic: str,
    write_batch_size: int,
    dataprep_batch_size: int,
) -> None:
    """Write ordered DataFrame batches to the full token LMDB.

    ``batches`` is deliberately an iterator so callers can feed Polars
    ``collect_batches`` output without materialising the source parquet.
    """
    if expected_rows == 0:
        print("[lmdb_token_ops] full token input is empty, skipping.")
        return
    if write_batch_size <= 0:
        raise ValueError(
            f"full token writer write_batch_size must be positive, got {write_batch_size}."
        )
    if dataprep_batch_size <= 0:
        raise ValueError(
            f"full token writer dataprep_batch_size must be positive, got {dataprep_batch_size}."
        )

    formula_length = int(data_config.formula_length)
    store_mask = bool(data_config.store_mask)
    path_str = str(full_tokens_path)
    if full_tokens_path.exists():
        if full_tokens_path.is_dir():
            shutil.rmtree(path_str)
        else:
            full_tokens_path.unlink()

    writer = token_loader.TokenWriter(
        path_str, formula_length, mask_logic, store_mask, write_batch_size
    )
    total = 0
    try:
        for batch_idx, batch_df in enumerate(batches, start=1):
            if "precursor_formula_array" in batch_df.columns:
                batch_df = batch_df.with_columns(
                    pl.col("precursor_formula_array").cast(
                        pl.Array(pl.Int64, formula_length)
                    )
                )
            if "cleaned_fragment_formulas" in batch_df.columns:
                batch_df = batch_df.with_columns(
                    pl.col("cleaned_fragment_formulas").cast(
                        pl.List(pl.Array(pl.Int64, formula_length))
                    )
                )
            writer.write_chunk(batch_df)
            total += batch_df.height
            print(
                f"[lmdb_token_ops] full token writer: processed batch {batch_idx} "
                f"({batch_df.height} rows, total={total}/{expected_rows})"
            )
    finally:
        recorded = writer.finalize()

    if total != expected_rows or recorded != expected_rows or recorded != total:
        raise ValueError(
            "Full token row-count mismatch after TokenWriter.finalize(): "
            f"expected_rows={expected_rows}, input_rows={total}, "
            f"recorded_rows={recorded}, lmdb_path={path_str!r}."
        )

    print(f"[lmdb_token_ops] full token writer: finished {recorded} rows to {path_str}")


@log_function
def build_full_tokens_from_parquet(
    base_parquet_path: Path,
    data_config,
    full_tokens_path: Path,
    mask_logic: str,
    write_batch_size: int = 1000,
    dataprep_batch_size: int = 500_000,
) -> None:
    """Build full tokens from an ordered, batched parquet scan.

    The row count is collected as a scalar and each source batch is released
    after being handed to the writer; no eager full-spectrum frame is read.
    """
    source = pl.scan_parquet(str(base_parquet_path))
    expected_rows = int(
        source.select(pl.len().alias("expected_rows")).collect().item()
    )
    _write_full_tokens_batches(
        source.collect_batches(
            chunk_size=dataprep_batch_size,
            maintain_order=True,
        ),
        expected_rows,
        data_config,
        full_tokens_path,
        mask_logic,
        write_batch_size,
        dataprep_batch_size,
    )


@log_function
def build_full_tokens(
    df: pl.DataFrame,
    data_config,
    full_tokens_path: Path,
    mask_logic: str,
    write_batch_size: int = 1000,
    dataprep_batch_size: int = 500_000,
) -> None:
    """Stream all per-spectrum tokens to ``full_tokens.lmdb`` via the Rust
    ``token_loader.TokenWriter``.

    The DataFrame is processed in contiguous chunks of
    ``dataprep_batch_size`` rows so that peak memory stays bounded for large
    spectral libraries. Each chunk is forwarded to the Rust writer which
    handles sample building, flat-binary encoding, and LMDB write transactions
    internally (no Python loops over individual spectra).

    ``mask_logic`` is supplied externally (from the model config) and is
    forwarded to the Rust builder for each dataprep chunk.
    """
    num_rows = len(df)
    if num_rows == 0:
        print(
            "[lmdb_token_ops] build_full_tokens: DataFrame is empty, skipping."
        )
        return

    if write_batch_size <= 0:
        raise ValueError(
            f"build_full_tokens: write_batch_size must be a positive integer, "
            f"got {write_batch_size}."
        )

    if dataprep_batch_size <= 0:
        raise ValueError(
            f"build_full_tokens: dataprep_batch_size must be a positive integer, "
            f"got {dataprep_batch_size}."
        )

    formula_length = int(data_config.formula_length)
    store_mask = bool(data_config.store_mask)

    print(
        f"[lmdb_token_ops] build_full_tokens: Building {num_rows} tokens "
        f"formula_length={formula_length} store_mask={store_mask} "
        f"mask_logic={mask_logic!r} write_batch_size={write_batch_size} "
        f"dataprep_batch_size={dataprep_batch_size}"
    )

    path_str = str(full_tokens_path)

    # If a previous partial run left a stale LMDB file behind, remove it so
    # we start from a clean slate. The Rust TokenWriter also removes any
    # existing LMDB, but we do it here for log visibility.
    if full_tokens_path.exists():
        if full_tokens_path.is_dir():
            with log_call("remove_existing_lmdb_dir", path=path_str):
                shutil.rmtree(path_str)
        else:
            with log_call("remove_existing_lmdb_file", path=path_str):
                full_tokens_path.unlink()

    # Instantiate the Rust TokenWriter (handles LMDB creation, record encoding,
    # and incremental write transactions internally).
    writer = token_loader.TokenWriter(
        path_str, formula_length, mask_logic, store_mask, write_batch_size
    )

    total = 0
    num_chunks = (num_rows + dataprep_batch_size - 1) // dataprep_batch_size
    try:
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * dataprep_batch_size
            chunk_end = min(chunk_start + dataprep_batch_size, num_rows)
            chunk_df = df[chunk_start:chunk_end]

            # The Rust TokenWriter expects Int64 formula arrays; source parquets
            # may store them as Int32. Cast here to avoid a runtime type error
            # inside the writer while keeping the rest of the pipeline on Int32.
            if "precursor_formula_array" in chunk_df.columns:
                chunk_df = chunk_df.with_columns(
                    pl.col("precursor_formula_array").cast(
                        pl.Array(pl.Int64, formula_length)
                    )
                )
            if "cleaned_fragment_formulas" in chunk_df.columns:
                chunk_df = chunk_df.with_columns(
                    pl.col("cleaned_fragment_formulas").cast(
                        pl.List(pl.Array(pl.Int64, formula_length))
                    )
                )

            print(
                f"[lmdb_token_ops] build_full_tokens: "
                f"Processing dataprep batch {chunk_idx + 1}/{num_chunks} "
                f"(rows {chunk_start}..{chunk_end})"
            )
            writer.write_chunk(chunk_df)
            total += len(chunk_df)
    finally:
        recorded = writer.finalize()

    assert recorded == total, (
        f"build_full_tokens: TokenWriter.finalize() returned {recorded} "
        f"records, but expected {total} (sum of chunk sizes). "
        f"Full token LMDB at '{path_str}' may be corrupted."
    )

    print(
        f"[lmdb_token_ops] build_full_tokens: Finished building {recorded} "
        f"tokens to {path_str}"
    )


# ---------------------------------------------------------------------------
# Split LMDB
# ---------------------------------------------------------------------------


@log_function
def split_tokens_to_lmdb(
    split_name: str,
    split_df: pl.DataFrame,
    full_tokens_path: Path,
    lmdb_path: Path,
    train_annotation: str,
    lmdb_dir: Path,
    save_meta: bool = True,
    sid_to_idx: dict[int, int] | None = None,
    *,
    require_complete_spectrum_ids: bool = False,
) -> dict[int, int]:
    """Project the full token LMDB to a per-split LMDB in ``split_df`` order.

    For each row in ``split_df`` the corresponding full record is copied
    from the read-only full LMDB into the split LMDB at the next available
    index (``0``, ``1``, ``2``, ...). The ``__len__`` key is set to the
    number of records written (which may be less than ``len(split_df)`` if
    some spectrum_ids are missing from the full LMDB).

    The split LMDB is reused (no rebuild) when its existing entry count
    matches the number of valid sids.

    If any spectrum_ids are dropped (not present in the full LMDB), the
    split parquet is rewritten to exactly match the valid records, and
    ``save_meta=True`` (default) writes ``{split_name}_meta.json`` via
    :func:`compute_split_metadata`.

    Args:
        split_name: e.g. ``"train"``, ``"val"``, ``"test"``.
        split_df: Polars DataFrame for the split; must contain a
            ``spectrum_id`` column.
        full_tokens_path: path to ``full_tokens.lmdb`` (read-only).
        lmdb_path: target split LMDB path.
        train_annotation: passed to ``compute_split_metadata``.
        lmdb_dir: directory where ``{split_name}_meta.json`` and
            (if needed) the rewritten ``{split_name}.parquet`` are written.
        save_meta: whether to write ``{split_name}_meta.json`` (default
            ``True``).
        sid_to_idx: optional pre-built ``{spectrum_id: full_index}`` map
            (avoids re-scanning the full LMDB when called repeatedly for
            the train/val/test split).
        require_complete_spectrum_ids: when true, every requested spectrum ID
            must exist in ``full_tokens_path``. Concrete CV uses this to keep
            annotation and token identities aligned.

    Returns:
        The (possibly newly built) ``sid_to_idx`` mapping.
    """
    num_rows = len(split_df)
    if num_rows == 0:
        print(
            f"[lmdb_token_ops] split_tokens_to_lmdb: split='{split_name}' "
            f"is empty, skipping."
        )
        return sid_to_idx or {}

    print(
        f"[lmdb_token_ops] split_tokens_to_lmdb: Splitting {num_rows} tokens "
        f"for split='{split_name}'"
    )

    # Open full_tokens.lmdb read-only.
    with log_call("lmdb.open(full_tokens,readonly)", path=str(full_tokens_path)):
        full_env = lmdb.open(
            str(full_tokens_path),
            map_size=2**40,
            subdir=False,
            readonly=True,
            lock=False,
        )
    try:
        full_count = _read_len(full_env)

        if sid_to_idx is None:
            print(
                f"[lmdb_token_ops] split_tokens_to_lmdb: Building "
                f"spectrum_id mapping from full_tokens.lmdb "
                f"({full_count} records)..."
            )
            sid_to_idx = _build_sid_to_idx(full_env, full_count)
        elif len(sid_to_idx) != full_count:
            raise ValueError(
                f"Provided sid_to_idx has {len(sid_to_idx)} entries but "
                f"full_tokens.lmdb has {full_count} records. The mapping is "
                f"stale; pass sid_to_idx=None to rebuild."
            )

        # Filter split_df by sids present in the full LMDB, in the original order.
        path_str = str(lmdb_path)
        split_sids = split_df["spectrum_id"].to_list()
        if any(sid is None for sid in split_sids):
            raise ValueError(
                f"Split {split_name!r} contains null spectrum_id values; "
                f"null_count={sum(sid is None for sid in split_sids)}."
            )
        if len(set(int(sid) for sid in split_sids)) != len(split_sids):
            raise ValueError(
                f"Split {split_name!r} contains duplicate spectrum IDs; "
                f"rows={len(split_sids)}, unique={len(set(int(sid) for sid in split_sids))}."
            )
        valid_sids: list[int] = [int(sid) for sid in split_sids if int(sid) in sid_to_idx]
        if require_complete_spectrum_ids and len(valid_sids) != len(split_sids):
            missing = [int(sid) for sid in split_sids if int(sid) not in sid_to_idx]
            raise ValueError(
                f"Strict split projection rejected missing spectrum IDs: "
                f"split={split_name!r}, expected_count={len(split_sids)}, "
                f"found_count={len(valid_sids)}, missing_count={len(missing)}, "
                f"missing_ids_sample={missing[:10]!r}, full_tokens_path={full_tokens_path}, "
                f"destination_path={lmdb_path}."
            )

        # Reuse only when the complete keyed order matches, never by count.
        if lmdb_path.exists():
            with log_call("lmdb.open(existing_split,readonly)", path=path_str):
                existing_env = lmdb.open(
                    path_str,
                    map_size=2**40,
                    subdir=False,
                    readonly=True,
                    lock=False,
                )
            try:
                try:
                    existing_order = scan_ordered_spectrum_ids(existing_env)
                    existing_error = None
                except ValueError as exc:
                    existing_order = None
                    existing_error = str(exc)
            finally:
                existing_env.close()
            if existing_order == valid_sids:
                print(
                    f"[lmdb_token_ops] split_tokens_to_lmdb: LMDB {path_str} "
                    f"already exists with exact keyed spectrum-ID order "
                    f"({len(existing_order)} entries). Skipping rebuild."
                )
                total = len(valid_sids)
            else:
                print(
                    f"[lmdb_token_ops] split_tokens_to_lmdb: LMDB {path_str} "
                    f"does not match requested keyed order; rebuilding. "
                    f"validation_error={existing_error!r}, "
                    f"existing_first_ids={existing_order[:5] if existing_order is not None else None!r}, "
                    f"expected_first_ids={valid_sids[:5]!r}."
                )
                # Build beside the existing artifact and replace only after
                # validating the complete keyed order.
                temporary_path = lmdb_path.with_name(
                    f".{lmdb_path.name}.rebuild-{uuid.uuid4().hex}"
                )
                try:
                    _write_split_records(
                        full_env=full_env,
                        sid_to_idx=sid_to_idx,
                        valid_sids=valid_sids,
                        lmdb_path=temporary_path,
                    )
                    with lmdb.open(
                        str(temporary_path), map_size=2**40, subdir=False,
                        readonly=True, lock=False,
                    ) as rebuilt_env:
                        rebuilt_order = scan_ordered_spectrum_ids(rebuilt_env)
                    if rebuilt_order != valid_sids:
                        raise ValueError(
                            f"Rebuilt split LMDB order mismatch for {split_name!r}: "
                            f"expected first IDs={valid_sids[:5]!r}, "
                            f"actual first IDs={rebuilt_order[:5]!r}, "
                            f"expected_count={len(valid_sids)}, actual_count={len(rebuilt_order)}."
                        )
                    os.replace(temporary_path, lmdb_path)
                finally:
                    if temporary_path.exists():
                        temporary_path.unlink()
                total = len(valid_sids)
        else:
            temporary_path = lmdb_path.with_name(
                f".{lmdb_path.name}.build-{uuid.uuid4().hex}"
            )
            try:
                _write_split_records(
                    full_env=full_env,
                    sid_to_idx=sid_to_idx,
                    valid_sids=valid_sids,
                    lmdb_path=temporary_path,
                )
                # Verify the private file before publication. A failed
                # readback must never leave a corrupt destination visible.
                with lmdb.open(
                    str(temporary_path), map_size=2**40, subdir=False,
                    readonly=True, lock=False,
                ) as verified_env:
                    verified_order = scan_ordered_spectrum_ids(verified_env)
                if verified_order != valid_sids:
                    raise ValueError(
                        f"New split LMDB verification failed for {split_name!r}: "
                        f"expected_count={len(valid_sids)}, actual_count={len(verified_order)}, "
                        f"destination_path={temporary_path}, expected_first_ids={valid_sids[:5]!r}, actual_first_ids={verified_order[:5]!r}."
                    )
                os.replace(temporary_path, lmdb_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
            total = len(valid_sids)
    finally:
        full_env.close()

    print(
        f"[lmdb_token_ops] split_tokens_to_lmdb: Finished split='{split_name}' "
        f"with {total} tokens written to {path_str}"
    )

    # Ordinary callers retain historical repair behavior. Strict CV callers
    # reject gaps above and must never rewrite annotation-owned targets.
    if total < num_rows and not require_complete_spectrum_ids:
        print(
            f"[lmdb_token_ops] split_tokens_to_lmdb: split='{split_name}' "
            f"dropped {num_rows - total} tokens (sids not present in full "
            f"LMDB). Rewriting {split_name}.parquet to match."
        )
        split_df = split_df.filter(pl.col("spectrum_id").is_in(valid_sids))
        split_path = lmdb_dir / f"{split_name}.parquet"
        with log_call(
            "df.write_parquet",
            path=str(split_path),
            shape=(split_df.height, split_df.width),
        ):
            split_df.write_parquet(split_path)

    if save_meta:
        if train_annotation in EMBEDDING_DIMS:
            meta = {
                "total": total,
                "is_multilabel": False,
                "is_embedding": True,
                "embedding_dim": EMBEDDING_DIMS[train_annotation],
            }
        else:
            meta = compute_split_metadata(split_df, train_annotation, total)
        meta_path = lmdb_dir / f"{split_name}_meta.json"
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        print(
            f"[lmdb_token_ops] split_tokens_to_lmdb: Wrote metadata for "
            f"split='{split_name}' to {meta_path}"
        )

    # Release any per-batch numpy buffers from the token generator / body
    # construction. Mirrors the gc.collect() discipline from
    # ``build_full_graphs``.
    gc.collect()

    return sid_to_idx


def _write_split_records(
    full_env: lmdb.Environment,
    sid_to_idx: dict[int, int],
    valid_sids: list[int],
    lmdb_path: Path,
    write_batch_size: int = 1000,
) -> None:
    """Write split records to ``lmdb_path`` in ``valid_sids`` order.

    Reads the full record for each sid from ``full_env`` (read-only) and
    puts it into the split LMDB at index ``0..len(valid_sids)-1``.
    Commits in transactions of ``write_batch_size`` records.
    """
    path_str = str(lmdb_path)
    if lmdb_path.exists():
        if lmdb_path.is_dir():
            shutil.rmtree(path_str)
        else:
            lmdb_path.unlink()

    split_env = lmdb.open(path_str, map_size=2**40, subdir=False, lock=True)
    try:
        # Use a single read transaction on the full LMDB with a cursor-like
        # sequence of point reads; this reuses LMDB's page cache and is
        # safe because the full LMDB is opened read-only.
        with full_env.begin() as read_txn:
            batch: list[tuple[int, bytes]] = []
            for out_idx, sid in enumerate(valid_sids):
                full_idx = sid_to_idx[int(sid)]
                raw = read_txn.get(str(full_idx).encode("ascii"))
                if raw is None:
                    raise ValueError(
                        f"Missing record at full index {full_idx} for "
                        f"spectrum_id={sid}. full_tokens.lmdb may be "
                        f"corrupt or its __len__ is wrong."
                    )
                batch.append((out_idx, bytes(raw)))
                if len(batch) >= write_batch_size:
                    with split_env.begin(write=True) as write_txn:
                        for idx, rec in batch:
                            write_txn.put(str(idx).encode("ascii"), rec)
                        write_txn.put(
                            b"__len__",
                            struct.pack(
                                "<q", int(out_idx + 1)
                            ),  # out_idx is 0-based
                        )
                    batch = []
            if batch:
                with split_env.begin(write=True) as write_txn:
                    for idx, rec in batch:
                        write_txn.put(str(idx).encode("ascii"), rec)
                    write_txn.put(
                        b"__len__",
                        struct.pack("<q", int(len(valid_sids))),
                    )
    finally:
        split_env.close()


# ---------------------------------------------------------------------------
# Featurizer meta
# ---------------------------------------------------------------------------


@log_function
def compute_featurizer_meta_tokens(
    df: pl.DataFrame | str | Path,
    formula_length: int,
    token_feature_spec: dict,
) -> dict[str, Any]:
    """Compute the ``featurizer_meta.json`` payload for the token representation.

    Fields:
        - ``formula_length``                  (int)
        - ``token_feature_dim`` = F + 3       (int)
        - ``cls_feature_dim``   = 5           (int)
        - ``ion_mode_categories``            (list[str]) = ["P", "N"]
        - ``token_feature_spec``             (dict, the versioned layout descriptor)
        - ``norm_vec_formula_elements``      (list[float], max per element over
                                             ``precursor_formula_array``)
        - ``max_dbe_val``                    (float, max over ``spectrum_DBE``)
        - ``max_intensity``                  (float, max over ``cleaned_normalized_intensity``)

    ``precursor_formula_array`` is treated as a ``(N, F)`` int array (it
    already is after ``prepare_spectral_library()`` reduction). The
    resulting ``norm_vec_formula_elements`` is the per-element maximum —
    same convention as the graph-version ``compute_featurizer_meta``.

    Note:
        The on-disk fragment count ``L`` is encoded as ``uint16`` in each
        LMDB record, so any spectrum with more than 65535 fragments will
        fail at encoding time in the Rust writer. There is no ``max_peaks``
        plumbed through the data config anymore — fragment counts are
        determined by the upstream spectral library.
    """
    if formula_length <= 0 or formula_length > 0xFF:
        raise ValueError(
            f"compute_featurizer_meta_tokens: formula_length must be in "
            f"[1, 255] to fit in the on-disk uint8 header field; "
            f"got {formula_length}."
        )

    required_cols = [
        "precursor_formula_array",
        "spectrum_DBE",
        "cleaned_normalized_intensity",
    ]
    if isinstance(df, (str, Path)):
        lazy = pl.scan_parquet(df)
        available = list(lazy.collect_schema())
    else:
        available = df.columns
    missing = [c for c in required_cols if c not in available]
    if missing:
        kind = "parquet" if isinstance(df, (str, Path)) else "dataframe"
        raise ValueError(
            f"compute_featurizer_meta_tokens: {kind} is missing required columns "
            f"{missing}. Present columns: {available}."
        )
    if isinstance(df, (str, Path)):
        batches = pl.scan_parquet(df).select(required_cols).collect_batches(chunk_size=8192)
    else:
        batches = iter((df.select(required_cols),))

    # Reduce each bounded batch directly.  In particular, do not create a
    # Python list or NumPy array containing every fragment in the dataset.
    norm_max = np.full(formula_length, -np.inf, dtype=np.float64)
    max_dbe_val = -np.inf
    max_intensity = 0.0
    dbe_nan = False
    intensity_nan = False
    saw_formula = False
    saw_dbe = False
    for batch in batches:
        for formula, dbes, intensities in batch.iter_rows():
            formula_values = np.asarray(formula, dtype=np.int64).reshape(-1)
            if formula_values.size != formula_length:
                raise ValueError(
                    f"compute_featurizer_meta_tokens: precursor formula width mismatch; "
                    f"expected={formula_length}, actual={formula_values.size}."
                )
            norm_max = np.maximum(norm_max, formula_values)
            saw_formula = True
            if dbes:
                dbe_values = np.asarray(dbes, dtype=np.float32)
                saw_dbe = True
                dbe_nan = dbe_nan or bool(np.isnan(dbe_values).any())
                if not dbe_nan:
                    max_dbe_val = max(max_dbe_val, float(dbe_values.max()))
            if intensities:
                intensity_values = np.asarray(intensities, dtype=np.float32)
                intensity_nan = intensity_nan or bool(np.isnan(intensity_values).any())
                if not intensity_nan:
                    max_intensity = max(max_intensity, float(intensity_values.max()))
    if dbe_nan:
        max_dbe_val = float("nan")
    elif not saw_dbe:
        max_dbe_val = 0.0
    if intensity_nan:
        max_intensity = float("nan")
    norm_vec = [float(value) for value in (norm_max if saw_formula else np.zeros(formula_length))]

    return {
        "formula_length": int(formula_length),
        "token_feature_dim": int(formula_length) + 3,
        "cls_feature_dim": 5,
        "ion_mode_categories": ["P", "N"],
        "token_feature_spec": dict(token_feature_spec),
        "norm_vec_formula_elements": norm_vec,
        "max_dbe_val": max_dbe_val,
        "max_intensity": max_intensity,
    }


# ---------------------------------------------------------------------------
# Split metadata computation used by ``split_tokens_to_lmdb``
# ---------------------------------------------------------------------------
@log_function
def compute_split_metadata(
    split_df: pl.DataFrame, train_annotation: str, total: int
) -> dict:
    """
    Compute metadata dict for a split based on its annotation column.

    Args:
        split_df: DataFrame containing the annotation column.
        train_annotation: The annotation type (e.g. "all_classes", "class", "fingerprint").
        total: The total number of samples. May differ from len(split_df) when
            records have been filtered (e.g. spectrum_ids missing from the
            full LMDB).

    Returns:
        Metadata dict with counts, total, is_multilabel, and pos/neg info.
    """
    is_multilabel = train_annotation == "all_classes"
    ann_col = annotation_column_name(train_annotation)

    if total > 0 and ann_col in split_df.columns:
        if is_multilabel:
            ann_list = split_df[ann_col].to_list()
            counts = np.sum([np.array(a) for a in ann_list], axis=0).astype(
                np.int64
            )
            meta = {
                "counts": counts.tolist(),
                "total": total,
                "is_multilabel": True,
                "num_classes": len(counts),
            }
        else:
            ann_list = split_df[ann_col].to_list()
            counts = {}
            for ann in ann_list:
                ann_arr = np.array(ann)
                if ann_arr.ndim == 1 and len(ann_arr) == 2:
                    class_idx = 0 if ann_arr[0] == 1.0 else 1
                else:
                    class_idx = (
                        int(ann_arr.item())
                        if ann_arr.ndim == 0
                        else int(np.argmax(ann_arr))
                    )
                counts[class_idx] = counts.get(class_idx, 0) + 1

            max_idx = max(counts.keys()) if counts else 0
            num_classes = max_idx + 1
            neg_idx = num_classes - 1
            neg_count = counts.get(neg_idx, 0)
            pos_count = total - neg_count
            meta = {
                "counts": counts,
                "total": total,
                "is_multilabel": False,
                "num_classes": num_classes,
                "neg_idx": neg_idx,
                "neg_count": neg_count,
                "pos_count": pos_count,
            }
    else:
        meta = {
            "counts": {},
            "total": total,
            "is_multilabel": is_multilabel,
        }

    return meta


__all__ = [
    "scan_ordered_spectrum_ids",
    "build_full_tokens",
    "build_full_tokens_from_parquet",
    "split_tokens_to_lmdb",
    "compute_featurizer_meta_tokens",
    "compute_split_metadata",
    "HEADER_SIZE",
    "MAGIC",
    "VERSION",
]
