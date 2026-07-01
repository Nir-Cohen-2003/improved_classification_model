"""
Tests for the Rust attention-mask builder via LMDB round-trip.

Each mask logic is tested by writing a small token LMDB with
``store_mask=True``, reading the raw record bytes, manually decoding the
stored mask, and comparing against a reference numpy implementation of the
rule.

Reference implementations are kept local to this module.
"""

from __future__ import annotations

import struct
from pathlib import Path

import lmdb
import numpy as np
import polars as pl
import pytest

import token_loader

from src.data.token_building.rust_loader import RustTokenReader


def _copy_lmdb(src: Path, dst: Path) -> Path:
    """Copy an LMDB file to a new path (workaround for heed env close issue)."""
    import shutil
    dst = dst.with_suffix(".lmdb")
    shutil.copy2(str(src), str(dst))
    return dst


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORMULA_LENGTH = 7

# GTTK record header (26 bytes):
#   magic[4] + version[1] + F[1] + L[2] + has_mask[1] + ion_mode[1]
#   + spectrum_id[8] + precursor_mz[4] + energy[4]
_HEADER_FMT = struct.Struct("<4sBBHBBqff")
HEADER_SIZE = _HEADER_FMT.size  # 26


# ---------------------------------------------------------------------------
# Reference mask implementations (numpy)
# ---------------------------------------------------------------------------


def _ref_formula_dominance(formula: np.ndarray) -> np.ndarray:
    """Bidirectional element-wise dominance.

    Edge i→j exists iff formula[i] >= formula[j] element-wise OR
    formula[j] >= formula[i] element-wise (undirected tree).
    Self-attention is always True (formula >= formula).
    Returns (L, L) bool array.
    """
    n = formula.shape[0]
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            fi, fj = formula[i], formula[j]
            if np.all(fi >= fj) or np.all(fj >= fi):
                mask[i, j] = True
    return mask


def _ref_anti_directed_tree(formula: np.ndarray) -> np.ndarray:
    """Unidirectional element-wise dominance.

    Edge i→j exists iff formula[i] >= formula[j] element-wise.
    Returns (L, L) bool array.
    """
    n = formula.shape[0]
    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if np.all(formula[i] >= formula[j]):
                mask[i, j] = True
    return mask


def _ref_all_to_all(formula: np.ndarray) -> np.ndarray:
    """Every valid token attends to every valid token."""
    n = formula.shape[0]
    return np.ones((n, n), dtype=bool)


# ---------------------------------------------------------------------------
# Mask decoding from raw LMDB record
# ---------------------------------------------------------------------------


def _decode_mask_from_record(record: bytes) -> np.ndarray | None:
    """Decode the optional storage mask from a raw GTTK record.

    Returns a (L, L) bool ndarray or ``None`` if no mask is stored.
    """
    if len(record) < HEADER_SIZE:
        raise ValueError(f"Record too short: {len(record)} < {HEADER_SIZE}")

    header = _HEADER_FMT.unpack(record[:HEADER_SIZE])
    magic, _version, _f, L, has_mask, _ion_mode, _sid, _mz, _energy = header

    if magic != b"GTTK":
        raise ValueError(f"Invalid magic: {magic!r}")

    l = int(L)
    if has_mask != 1 or l == 0:
        return None

    f = int(_f)
    body = record[HEADER_SIZE:]

    # Body layout: cls_formula(i32[F]) + fragment_formula(i32[L*F]) + cont(f32[L*3]) + mask(u8[L*L])
    cls_end = f * 4
    frag_end = cls_end + l * f * 4
    cont_end = frag_end + l * 3 * 4
    mask_start = cont_end
    mask_end = mask_start + l * l

    if len(body) < mask_end:
        raise ValueError(
            f"Record body too short for mask: len(body)={len(body)}, "
            f"need >= {mask_end}"
        )

    mask_bytes = body[mask_start:mask_end]
    mask_arr = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(l, l)
    return mask_arr.astype(bool)


# ---------------------------------------------------------------------------
# Test-data helper
# ---------------------------------------------------------------------------


def _make_df() -> pl.DataFrame:
    """Small DataFrame with 3 spectra of varying fragment lengths."""
    F = FORMULA_LENGTH
    return pl.DataFrame(
        {
            "precursor_mz": [100.0, 200.0, 50.0],
            "precursor_formula_array": pl.Series(
                [
                    [4, 2, 0, 1, 0, 0, 0],
                    [6, 3, 1, 0, 0, 0, 0],
                    [2, 1, 0, 0, 0, 0, 0],
                ],
                dtype=pl.Array(pl.Int64, F),
            ),
            "cleaned_fragment_formulas": pl.Series(
                [
                    [
                        [4, 2, 0, 1, 0, 0, 0],
                        [2, 1, 0, 1, 0, 0, 0],
                    ],
                    [
                        [6, 3, 1, 0, 0, 0, 0],
                        [4, 2, 0, 0, 0, 0, 0],
                        [2, 1, 0, 0, 0, 0, 0],
                    ],
                    [[2, 1, 0, 0, 0, 0, 0]],
                ],
                dtype=pl.List(pl.Array(pl.Int64, F)),
            ),
            "cleaned_normalized_intensity": [
                [0.5, 1.0],
                [0.7, 0.4, 0.1],
                [0.9],
            ],
            "spectrum_DBE": [
                [1.0, 1.0],
                [2.0, 1.0, 0.5],
                [0.5],
            ],
            "collision_energy_NCE": [30.0, 25.0, 40.0],
            "ion_mode": ["P", "N", "P"],
            "spectrum_id": pl.Series([10, 20, 30], dtype=pl.UInt32),
            "mol_label": pl.Series([0, 1, 2], dtype=pl.UInt32),
        }
    )


def _write_lmdb(tmp_path: Path, mask_logic: str, store_mask: bool) -> Path:
    """Write a small token LMDB with the given parameters and return its path."""
    df = _make_df()
    lmdb_path = tmp_path / f"tokens_{mask_logic}_{store_mask}.lmdb"
    writer = token_loader.TokenWriter(
        str(lmdb_path), FORMULA_LENGTH, mask_logic, store_mask, write_batch_size=2
    )
    writer.write_chunk(df)
    writer.finalize()
    return lmdb_path


def _read_records_sorted(lmdb_path: Path) -> list[bytes]:
    """Read all records from an LMDB, sorted by numeric index."""
    env = lmdb.open(str(lmdb_path), map_size=2**40, subdir=False, readonly=True, lock=False)
    items: list[tuple[int, bytes]] = []
    try:
        with env.begin() as txn:
            cursor = txn.cursor()
            for key, value in cursor:
                if key == b"__len__":
                    continue
                items.append((int(key.decode("ascii")), bytes(value)))
    finally:
        env.close()
    items.sort(key=lambda x: x[0])
    return [rec for _, rec in items]


# ---------------------------------------------------------------------------
# Fixture: pre-built formulas sorted by intensity (same order as Rust builder)
# ---------------------------------------------------------------------------


def _get_sorted_formulas() -> list[np.ndarray]:
    """Return the per-spectrum fragment formulas in the same order as the
    Rust builder produces (descending by intensity)."""
    df = _make_df()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )
    return [s["formula"] for s in samples]


# ---------------------------------------------------------------------------
# Parametrized test: mask round-trip for all mask logics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mask_logic,ref_fn",
    [
        ("formula_dominance", _ref_formula_dominance),
        ("anti_directed_tree", _ref_anti_directed_tree),
        ("all_to_all", _ref_all_to_all),
    ],
)
def test_mask_round_trip(tmp_path: Path, mask_logic: str, ref_fn):
    """Write LMDB with store_mask=True, decode stored masks, compare to
    reference numpy implementation."""
    lmdb_path = _write_lmdb(tmp_path, mask_logic, store_mask=True)
    records = _read_records_sorted(lmdb_path)
    formulas = _get_sorted_formulas()

    assert len(records) == 3, f"Expected 3 records, got {len(records)}"

    for idx, (record, formula) in enumerate(zip(records, formulas)):
        decoded = _decode_mask_from_record(record)
        assert decoded is not None, (
            f"Record {idx} (spectrum {idx}): expected a stored mask, got None"
        )
        expected = ref_fn(formula)
        assert decoded.shape == expected.shape, (
            f"Record {idx}: mask shape {decoded.shape} != expected {expected.shape}"
        )
        assert np.array_equal(decoded, expected), (
            f"Record {idx} ({mask_logic}): decoded mask does not match reference.\n"
            f"Decoded:\n{decoded.astype(int)}\n"
            f"Expected:\n{expected.astype(int)}\n"
            f"Formula:\n{formula}"
        )


# ---------------------------------------------------------------------------
# Test: none mask logic stores no mask
# ---------------------------------------------------------------------------


def test_none_mask_stores_no_mask(tmp_path: Path):
    """When mask_logic='none', no mask bytes should be stored (has_mask=0)."""
    lmdb_path = _write_lmdb(tmp_path, "none", store_mask=True)
    records = _read_records_sorted(lmdb_path)

    for idx, record in enumerate(records):
        decoded = _decode_mask_from_record(record)
        assert decoded is None, (
            f"Record {idx}: expected no mask for 'none' logic, got shape "
            f"{decoded.shape if decoded is not None else 'N/A'}"
        )


# ---------------------------------------------------------------------------
# Test: store_mask=False stores no mask regardless of logic
# ---------------------------------------------------------------------------


def test_store_mask_false_stores_no_mask(tmp_path: Path):
    """When store_mask=False, no mask bytes should be stored even for a
    non-none mask logic."""
    for logic in ("formula_dominance", "anti_directed_tree", "all_to_all", "none"):
        lmdb_path = _write_lmdb(tmp_path, logic, store_mask=False)
        records = _read_records_sorted(lmdb_path)
        for idx, record in enumerate(records):
            decoded = _decode_mask_from_record(record)
            assert decoded is None, (
                f"Record {idx} with logic={logic!r} and store_mask=False: "
                f"expected no mask, got shape "
                f"{decoded.shape if decoded is not None else 'N/A'}"
            )


# ---------------------------------------------------------------------------
# Test: RustTokenReader round-trip (does not decode mask, but verifies the
# non-mask fields survive a write+read round-trip with store_mask=True and
# all mask logics)
# ---------------------------------------------------------------------------


def test_reader_non_mask_fields_round_trip_with_all_logics(tmp_path: Path):
    """Verify that non-mask fields survive write+read for every mask logic."""
    for logic in ("formula_dominance", "anti_directed_tree", "all_to_all", "none"):
        lmdb_path = _write_lmdb(tmp_path, logic, store_mask=True)
        read_path = _copy_lmdb(lmdb_path, tmp_path / f"read_{logic}")
        reader = RustTokenReader(str(read_path), type("Cfg", (), {"formula_length": FORMULA_LENGTH})())
        samples = reader.read_batch([0, 1, 2])
        assert len(samples) == 3
        for s in samples:
            assert "formula" in s
            assert "cont" in s
            assert "cls_formula" in s
            assert "cls_cont" in s
            assert "lengths" in s
            assert "spectrum_id" in s
