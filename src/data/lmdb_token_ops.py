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

- :func:`encode_token_sample`            : serialize one token sample to bytes
- :func:`build_full_tokens`              : stream the full token LMDB
- :func:`split_tokens_to_lmdb`           : project the full LMDB to per-split LMDBs
- :func:`compute_featurizer_meta_tokens` : compute ``featurizer_meta.json`` payload
"""

from __future__ import annotations

import gc
import json
import logging
import shutil
import struct
from pathlib import Path
from time import perf_counter
from typing import Any

import lmdb
import numpy as np
import polars as pl

from .logging_utils import log_call, log_function
from .mol_annotation import annotation_column_name
from .token_building.token_builder import iter_tokens

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants for the flat-binary record format
# ---------------------------------------------------------------------------

MAGIC: bytes = b"GTTK"
VERSION: int = 1

# Header struct (little-endian, no internal padding):
#   <  4s  B  B  H  B  B  q  f  f
#     magic ver F  L  msk im  sid mz energy
_HEADER_FMT = struct.Struct("<4sBBHBBqff")
HEADER_SIZE: int = _HEADER_FMT.size  # 26

# Sentinel for "no LMDB value" reads (LMDB returns ``None``).
_NO_RECORD = object()


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _check_cls_cont(cls_cont: np.ndarray, spectrum_id: int) -> int:
    """Validate ``cls_cont`` and derive the int8 ``ion_mode`` index (0=P, 1=N).

    Raises a verbose ``ValueError`` if the one-hot is malformed; this
    catches upstream bugs where ``ion_mode`` is not exactly ``[1,0]`` (P)
    or ``[0,1]`` (N).
    """
    if not isinstance(cls_cont, np.ndarray):
        raise TypeError(
            f"sample['cls_cont'] must be a numpy.ndarray for "
            f"spectrum_id={spectrum_id}; got {type(cls_cont).__name__}."
        )
    if cls_cont.shape != (4,):
        raise ValueError(
            f"sample['cls_cont'] shape mismatch for spectrum_id={spectrum_id}: "
            f"expected (4,) but got {cls_cont.shape}."
        )
    if cls_cont.dtype != np.float32:
        raise ValueError(
            f"sample['cls_cont'] dtype mismatch for spectrum_id={spectrum_id}: "
            f"expected float32 but got {cls_cont.dtype}; shape={cls_cont.shape}."
        )

    p = float(cls_cont[2])
    n = float(cls_cont[3])
    if p == 1.0 and n == 0.0:
        return 0
    if p == 0.0 and n == 1.0:
        return 1
    raise ValueError(
        f"Invalid ion_mode one-hot for spectrum_id={spectrum_id}: "
        f"cls_cont[2:4]={cls_cont[2:4].tolist()}. "
        f"Expected exactly [1,0] (P) or [0,1] (N)."
    )


def encode_token_sample(
    sample: dict,
    formula_length: int,
    store_mask: bool,
) -> bytes:
    """Serialize a single per-spectrum token sample to flat bytes.

    See module docstring for the on-disk layout.

    Args:
        sample: a dict produced by :func:`iter_tokens` (or compatible
            builders). Required keys: ``formula`` (int32 ``[L, F]``),
            ``cont`` (float32 ``[L, 3]``), ``cls_formula`` (int32 ``[F]``),
            ``cls_cont`` (float32 ``[4]``), ``spectrum_id`` (int),
            ``mol_label`` (int | None), ``mask`` (uint8 ``[L, L]`` or None).
        formula_length: ``F`` — the number of element slots in the reduced
            formula. Must match ``cls_formula.shape[0]`` and the second dim
            of ``formula``.
        store_mask: whether mask storage is enabled in the config. The mask
            is actually written only when this is ``True`` AND
            ``sample["mask"]`` is not ``None`` AND ``L > 0``.

    Returns:
        ``bytes`` ready to be put into LMDB.

    Raises:
        ValueError: on shape, dtype, ion-mode, or ``L > 65535`` violations.
        TypeError: if any expected array is not a numpy array.
    """
    sid = sample.get("spectrum_id", -1)

    # --- formula (fragment formulas) ---
    formula = sample["formula"]
    if not isinstance(formula, np.ndarray):
        raise TypeError(
            f"sample['formula'] must be a numpy.ndarray for "
            f"spectrum_id={sid}; got {type(formula).__name__}."
        )
    if formula.dtype != np.int32:
        raise ValueError(
            f"sample['formula'] dtype mismatch for spectrum_id={sid}: "
            f"expected int32 but got {formula.dtype}; shape={formula.shape}."
        )
    if formula.ndim != 2 or formula.shape[1] != formula_length:
        raise ValueError(
            f"sample['formula'] shape mismatch for spectrum_id={sid}: "
            f"expected (L, {formula_length}) but got {formula.shape}."
        )
    L = int(formula.shape[0])
    if L > 0xFFFF:
        raise ValueError(
            f"sample['formula'] has L={L} for spectrum_id={sid}, which "
            f"exceeds the on-disk uint16 fragment-count limit (65535). "
            f"This record cannot be encoded; the spectrum must be filtered "
            f"or split upstream."
        )

    # --- cont (continuous features) ---
    cont = sample["cont"]
    if not isinstance(cont, np.ndarray):
        raise TypeError(
            f"sample['cont'] must be a numpy.ndarray for "
            f"spectrum_id={sid}; got {type(cont).__name__}."
        )
    if cont.dtype != np.float32:
        raise ValueError(
            f"sample['cont'] dtype mismatch for spectrum_id={sid}: "
            f"expected float32 but got {cont.dtype}; shape={cont.shape}."
        )
    if cont.shape != (L, 3):
        raise ValueError(
            f"sample['cont'] shape mismatch for spectrum_id={sid}: "
            f"expected ({L}, 3) but got {cont.shape}. "
            f"cont must always be (L, 3); check token_builder._build_single_sample."
        )

    # --- cls_formula (precursor formula) ---
    cls_formula = sample["cls_formula"]
    if not isinstance(cls_formula, np.ndarray):
        raise TypeError(
            f"sample['cls_formula'] must be a numpy.ndarray for "
            f"spectrum_id={sid}; got {type(cls_formula).__name__}."
        )
    if cls_formula.dtype != np.int32:
        raise ValueError(
            f"sample['cls_formula'] dtype mismatch for spectrum_id={sid}: "
            f"expected int32 but got {cls_formula.dtype}."
        )
    if cls_formula.shape != (formula_length,):
        raise ValueError(
            f"sample['cls_formula'] shape mismatch for spectrum_id={sid}: "
            f"expected ({formula_length},) but got {cls_formula.shape}."
        )

    # --- cls_cont -> ion_mode + precursor_mz + energy ---
    cls_cont = sample["cls_cont"]
    ion_mode = _check_cls_cont(cls_cont, sid)
    precursor_mz = float(cls_cont[0])
    energy = float(cls_cont[1])

    # --- mask (optional) ---
    mask: np.ndarray | None = None
    mask_present = bool(store_mask) and (sample.get("mask") is not None) and L > 0
    if mask_present:
        mask = sample["mask"]
        if not isinstance(mask, np.ndarray):
            raise TypeError(
                f"sample['mask'] must be a numpy.ndarray for "
                f"spectrum_id={sid}; got {type(mask).__name__}."
            )
        if mask.dtype != np.uint8:
            raise ValueError(
                f"sample['mask'] dtype mismatch for spectrum_id={sid}: "
                f"expected uint8 but got {mask.dtype}."
            )
        if mask.shape != (L, L):
            raise ValueError(
                f"sample['mask'] shape mismatch for spectrum_id={sid}: "
                f"expected ({L}, {L}) but got {mask.shape}."
            )
        has_mask = 1
    else:
        has_mask = 0

    # --- pack header ---
    header = _HEADER_FMT.pack(
        MAGIC,
        VERSION,
        int(formula_length),
        int(L),
        has_mask,
        int(ion_mode),
        int(sid),
        float(precursor_mz),
        float(energy),
    )

    # --- assemble body ---
    # cls_formula is always present (length F). fragment_formula and cont are
    # always appended; they are empty when L == 0. mask is appended only if
    # has_mask == 1 AND L > 0 (an L==0 record with has_mask==1 has no mask
    # bytes because (0,0) is the empty array).
    body = cls_formula.tobytes() + formula.tobytes() + cont.tobytes()
    if has_mask == 1 and L > 0 and mask is not None:
        body += mask.tobytes()

    return header + body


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
            f"or a write that did not use encode_token_sample."
        )
    magic, version, _F, _L, _has_mask, _ion_mode, sid, _mz, _energy = (
        _HEADER_FMT.unpack(record[:HEADER_SIZE])
    )
    if magic != MAGIC:
        raise ValueError(
            f"Invalid magic in LMDB record: got {magic!r}, expected {MAGIC!r}. "
            f"This LMDB was not written by encode_token_sample (or is corrupt)."
        )
    if version != VERSION:
        raise ValueError(
            f"Unsupported record version: got {version}, expected {VERSION}. "
            f"This LMDB was written by a different/incompatible version."
        )
    return int(sid)


def _build_sid_to_idx(env: lmdb.Environment, num_records: int) -> dict[int, int]:
    """Scan the full token LMDB and build ``{spectrum_id: index}``.

    Iterates over a single read transaction / cursor so that LMDB's page
    cache is reused efficiently. Raises if the number of unique sids does
    not match ``num_records`` (i.e. duplicate spectrum_ids in the source
    data — surfaced loudly per AGENTS.md §III).
    """
    sid_to_idx: dict[int, int] = {}
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            if key == b"__len__":
                continue
            record = bytes(value)
            sid = _decode_spectrum_id_from_record(record)
            idx = int(key.decode("ascii"))
            if sid in sid_to_idx:
                raise ValueError(
                    f"Duplicate spectrum_id {sid} in full_tokens LMDB "
                    f"(at indices {sid_to_idx[sid]} and {idx}). "
                    f"Full token LMDB must have unique spectrum_ids."
                )
            sid_to_idx[sid] = idx
    if len(sid_to_idx) != num_records:
        raise ValueError(
            f"sid_to_idx mapping has {len(sid_to_idx)} entries but full "
            f"token LMDB has {num_records} records. Possible duplicate "
            f"spectrum_ids or a corrupt __len__ key."
        )
    return sid_to_idx


# ---------------------------------------------------------------------------
# Full LMDB build
# ---------------------------------------------------------------------------


@log_function
def build_full_tokens(
    df: pl.DataFrame,
    data_config,
    full_tokens_path: Path,
    mask_logic: str,
    write_batch_size: int = 1000,
    dataprep_batch_size: int = 500_000,
) -> None:
    """Stream all per-spectrum tokens to ``full_tokens.lmdb``.

    Token samples are produced by :func:`iter_tokens` and serialized via
    :func:`encode_token_sample`. Encoded records are committed to LMDB
    in incremental write transactions of ``write_batch_size`` records
    so peak memory is bounded to roughly one batch of encoded bytes.

    The full DataFrame is processed in contiguous chunks of
    ``dataprep_batch_size`` rows so that per-chunk peak memory stays
    bounded for large spectral libraries (each chunk's records are
    appended to the same LMDB environment, with sequential indices).

    The ``__len__`` key is updated atomically in the same write
    transaction as the records it counts.

    ``mask_logic`` is supplied externally (from the model config) and is
    forwarded to :func:`iter_tokens` for each dataprep chunk.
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
    # we start from a clean __len__ = 0.
    if full_tokens_path.exists():
        if full_tokens_path.is_dir():
            with log_call("remove_existing_lmdb_dir", path=path_str):
                shutil.rmtree(path_str)
        else:
            with log_call("remove_existing_lmdb_file", path=path_str):
                full_tokens_path.unlink()

    env = lmdb.open(path_str, map_size=2**40, subdir=False, lock=True)
    total = 0
    try:
        # Initialize __len__ = 0 so the LMDB is valid even if zero records
        # are written below (caller may pass an empty DataFrame filtered
        # upstream; the early-return above already handles the "df is empty
        # at function entry" case).
        _write_len(env, 0)

        # Accumulate encoded records until the write batch fills up.
        batch_records: list[bytes] = []
        batch_indices: list[int] = []

        def _flush_batch() -> None:
            nonlocal total
            if not batch_records:
                return
            with env.begin(write=True) as txn:
                for idx, rec in zip(batch_indices, batch_records):
                    txn.put(str(idx).encode("ascii"), rec)
                txn.put(
                    b"__len__",
                    struct.pack("<q", int(total + len(batch_records))),
                )
            total += len(batch_records)
            print(
                f"[lmdb_token_ops] build_full_tokens: "
                f"wrote {len(batch_records)} tokens (total={total})"
            )
            batch_records.clear()
            batch_indices.clear()

        # Slice the full DataFrame into contiguous chunks of
        # ``dataprep_batch_size`` rows and process each chunk sequentially.
        # Records from all chunks are appended to the same LMDB with
        # sequential global indices so ``__len__`` semantics are preserved.
        num_chunks = (num_rows + dataprep_batch_size - 1) // dataprep_batch_size
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * dataprep_batch_size
            chunk_end = min(chunk_start + dataprep_batch_size, num_rows)
            chunk_df = df[chunk_start:chunk_end]
            print(
                f"[lmdb_token_ops] build_full_tokens: "
                f"Processing dataprep batch {chunk_idx + 1}/{num_chunks} "
                f"(rows {chunk_start}..{chunk_end})"
            )
            for sample in iter_tokens(
                chunk_df, data_config, mask_logic=mask_logic, inference=False
            ):
                record = encode_token_sample(
                    sample,
                    formula_length=formula_length,
                    store_mask=store_mask,
                )
                batch_records.append(record)
                batch_indices.append(total + len(batch_records) - 1)
                if len(batch_records) >= write_batch_size:
                    _flush_batch()

            # Flush any records accumulated during this dataprep chunk
            # before moving on to the next chunk, so per-chunk progress
            # is reflected in __len__ and the write batches do not
            # straddle chunk boundaries.
            _flush_batch()

    finally:
        env.close()

    print(
        f"[lmdb_token_ops] build_full_tokens: Finished building {total} "
        f"tokens to {path_str}"
    )

    # Validate the LMDB was written correctly
    try:
        with log_call("lmdb.open(full_tokens,readonly)", path=path_str):
            verify_env = lmdb.open(
                path_str,
                map_size=2**40,
                subdir=False,
                readonly=True,
                lock=False,
            )
        try:
            with verify_env.begin() as txn:
                length_bytes = txn.get(b"__len__")
            if not length_bytes:
                raise ValueError(
                    f"full_tokens.lmdb validation failed: __len__ key is missing."
                )
            lmdb_count = int(struct.unpack("<q", length_bytes)[0])
        finally:
            verify_env.close()
    except Exception as e:
        raise ValueError(f"full_tokens.lmdb validation failed: {e}") from e

    if lmdb_count != total:
        raise ValueError(
            f"full_tokens.lmdb validation failed: expected {total} entries, "
            f"but LMDB reports {lmdb_count}."
        )
    print(
        f"[lmdb_token_ops] build_full_tokens: Validated {lmdb_count} "
        f"entries in {path_str}"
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
        valid_sids: list[int] = []
        with full_env.begin() as txn:
            for sid in split_sids:
                if sid in sid_to_idx:
                    valid_sids.append(int(sid))

        # Reuse existing split LMDB if entry count already matches.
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
                existing_count = _read_len(existing_env)
            finally:
                existing_env.close()
            if existing_count == len(valid_sids):
                print(
                    f"[lmdb_token_ops] split_tokens_to_lmdb: LMDB {path_str} "
                    f"already exists with {existing_count} entries (matches "
                    f"expected {len(valid_sids)}). Skipping rebuild."
                )
                total = len(valid_sids)
            else:
                print(
                    f"[lmdb_token_ops] split_tokens_to_lmdb: LMDB {path_str} "
                    f"exists but has {existing_count} entries, expected "
                    f"{len(valid_sids)}. Rebuilding."
                )
                # Force rebuild path below
                if lmdb_path.is_dir():
                    shutil.rmtree(path_str)
                else:
                    lmdb_path.unlink()
                _write_split_records(
                    full_env=full_env,
                    sid_to_idx=sid_to_idx,
                    valid_sids=valid_sids,
                    lmdb_path=lmdb_path,
                )
                total = len(valid_sids)
        else:
            _write_split_records(
                full_env=full_env,
                sid_to_idx=sid_to_idx,
                valid_sids=valid_sids,
                lmdb_path=lmdb_path,
            )
            total = len(valid_sids)
    finally:
        full_env.close()

    print(
        f"[lmdb_token_ops] split_tokens_to_lmdb: Finished split='{split_name}' "
        f"with {total} tokens written to {path_str}"
    )

    # If any sids were dropped, rewrite the split parquet to match valid_sids.
    if total < num_rows:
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
    df: pl.DataFrame,
    formula_length: int,
    mask_logic: str,
    token_feature_spec: dict,
) -> dict[str, Any]:
    """Compute the ``featurizer_meta.json`` payload for the token representation.

    Fields:
        - ``formula_length``                  (int)
        - ``token_feature_dim`` = F + 3       (int)
        - ``cls_feature_dim``   = 4           (int)
        - ``mask_logic``                     (str)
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
        fail at :func:`encode_token_sample`. There is no ``max_peaks``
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
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"compute_featurizer_meta_tokens: dataframe is missing required "
            f"columns {missing}. Present columns: {df.columns}. "
            f"(Did you call prepare_spectral_library() on the input?)"
        )

    # --- norm_vec_formula_elements: max per element of precursor_formula_array ---
    formula_lists = df["precursor_formula_array"].to_list()
    formula_arr = np.asarray(formula_lists, dtype=np.int64)
    if formula_arr.ndim != 2 or formula_arr.shape[1] != formula_length:
        raise ValueError(
            f"compute_featurizer_meta_tokens: precursor_formula_array shape "
            f"mismatch. Expected (N, {formula_length}) but got "
            f"{formula_arr.shape}. The reduction step in "
            f"prepare_spectral_library() must produce formula_length={formula_length} "
            f"elements per row."
        )
    norm_vec = [float(x) for x in formula_arr.max(axis=0)]

    # --- max_dbe_val: global max over spectrum_DBE (list column) ---
    dbe_lists = df["spectrum_DBE"].to_list()
    dbe_arr = np.concatenate(
        [np.asarray(x, dtype=np.float32).ravel() for x in dbe_lists]
    ) if dbe_lists else np.array([], dtype=np.float32)
    max_dbe_val = float(dbe_arr.max()) if dbe_arr.size > 0 else 0.0

    # --- max_intensity: global max over cleaned_normalized_intensity ---
    intensity_lists = df["cleaned_normalized_intensity"].to_list()
    intensity_arr = np.concatenate(
        [np.asarray(x, dtype=np.float32).ravel() for x in intensity_lists]
    ) if intensity_lists else np.array([], dtype=np.float32)
    max_intensity = float(intensity_arr.max()) if intensity_arr.size > 0 else 0.0

    return {
        "formula_length": int(formula_length),
        "token_feature_dim": int(formula_length) + 3,
        "cls_feature_dim": 4,
        "mask_logic": str(mask_logic),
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
    "encode_token_sample",
    "build_full_tokens",
    "split_tokens_to_lmdb",
    "compute_featurizer_meta_tokens",
    "compute_split_metadata",
    "HEADER_SIZE",
    "MAGIC",
    "VERSION",
]
