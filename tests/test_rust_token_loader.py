"""
Integration tests for the Rust-backed token loader.

These tests verify:
- Round-trip consistency: :func:`token_loader.build_samples_from_dataframe`
  + :class:`token_loader.TokenWriter` + :class:`RustTokenReader`.
- Each mask logic round-trips correctly.
- Error cases: formula-length mismatch, out-of-bounds, wrong magic, empty
  indices, missing columns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import lmdb
import token_loader

from src.data.token_building.rust_loader import RustTokenReader


def _copy_lmdb(src: Path, dst: Path) -> Path:
    """Copy an LMDB file to a new path (workaround for heed env close issue)."""
    import shutil
    dst = dst.with_suffix(".lmdb")
    shutil.copy2(str(src), str(dst))
    return dst


FORMULA_LENGTH = 7


# ---------------------------------------------------------------------------
# Test-data helper
# ---------------------------------------------------------------------------


def _make_df() -> pl.DataFrame:
    """Small spectral library DataFrame with required Polars types.

    4 spectra:
        index 0: L=2, positive mode, mol_label=0
        index 1: L=3, negative mode, mol_label=1
        index 2: L=0, positive mode, mol_label=2
        index 3: L=4, negative mode, mol_label=3
    """
    F = FORMULA_LENGTH
    return pl.DataFrame(
        {
            "precursor_mz": [100.0, 200.0, 300.0, 400.0],
            "precursor_formula_array": pl.Series(
                [
                    [2, 1, 0, 0, 1, 0, 0],
                    [4, 2, 1, 0, 0, 1, 0],
                    [6, 3, 0, 1, 0, 0, 1],
                    [8, 4, 1, 1, 1, 1, 0],
                ],
                dtype=pl.Array(pl.Int64, F),
            ),
            "cleaned_fragment_formulas": pl.Series(
                [
                    [[1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]],
                    [
                        [1, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0],
                        [1, 1, 0, 0, 0, 0, 0],
                    ],
                    [],  # L=0 spectrum
                    [
                        [2, 0, 0, 0, 0, 0, 0],
                        [1, 1, 0, 0, 0, 0, 0],
                        [0, 2, 0, 0, 0, 0, 0],
                        [1, 0, 1, 0, 0, 0, 0],
                    ],
                ],
                dtype=pl.List(pl.Array(pl.Int64, F)),
            ),
            "cleaned_normalized_intensity": [
                [0.5, 0.5],
                [0.2, 0.3, 0.5],
                [],
                [0.1, 0.2, 0.3, 0.4],
            ],
            "spectrum_DBE": [
                [1.0, 2.0],
                [1.5, 2.5, 3.0],
                [],
                [0.5, 1.5, 2.5, 3.5],
            ],
            "collision_energy_NCE": [20.0, 30.0, 40.0, 50.0],
            "ion_mode": ["P", "N", "P", "N"],
            "spectrum_id": pl.Series([10, 20, 30, 40], dtype=pl.UInt32),
            "mol_label": pl.Series([0, 1, 2, 3], dtype=pl.UInt32),
        }
    )


def _make_cfg() -> object:
    """Create a minimal config-like object with a ``formula_length`` attribute."""
    return type("Cfg", (), {"formula_length": FORMULA_LENGTH})()


def _build_lmdb(tmp_path: Path, mask_logic: str, store_mask: bool) -> Path:
    """Write a small token LMDB via the Rust TokenWriter."""
    df = _make_df()
    lmdb_path = tmp_path / f"tokens_{mask_logic}_{store_mask}.lmdb"
    writer = token_loader.TokenWriter(
        str(lmdb_path), FORMULA_LENGTH, mask_logic, store_mask, write_batch_size=2
    )
    writer.write_chunk(df)
    writer.finalize()
    return lmdb_path


# ---------------------------------------------------------------------------
# Round-trip: build_samples_from_dataframe → TokenWriter → RustTokenReader
# ---------------------------------------------------------------------------


def _assert_samples_consistent(
    rust_samples: list[dict],
    df_samples: list[dict],
    indices: list[int],
) -> None:
    """Compare Rust reader samples against build_samples_from_dataframe output
    for the same indices."""
    for slot_pos, df_idx in enumerate(indices):
        rs = rust_samples[slot_pos]
        ds = df_samples[df_idx]

        L = int(ds["lengths"])

        assert rs["spectrum_id"] == ds["spectrum_id"], (
            f"slot {slot_pos} (df_idx={df_idx}): spectrum_id mismatch"
        )
        assert rs["lengths"] == L, (
            f"slot {slot_pos} (df_idx={df_idx}): lengths difference"
        )

        np.testing.assert_array_equal(
            rs["formula"], ds["formula"],
            err_msg=f"slot {slot_pos} (df_idx={df_idx}): formula mismatch",
        )
        np.testing.assert_allclose(
            rs["cont"], ds["cont"], rtol=1e-6,
            err_msg=f"slot {slot_pos} (df_idx={df_idx}): cont mismatch",
        )
        np.testing.assert_array_equal(
            rs["cls_formula"], ds["cls_formula"],
            err_msg=f"slot {slot_pos} (df_idx={df_idx}): cls_formula mismatch",
        )
        np.testing.assert_allclose(
            rs["cls_cont"], ds["cls_cont"], rtol=1e-6,
            err_msg=f"slot {slot_pos} (df_idx={df_idx}): cls_cont mismatch",
        )


@pytest.mark.parametrize("mask_logic", ["formula_dominance", "anti_directed_tree", "all_to_all"])
def test_round_trip_with_mask(tmp_path: Path, mask_logic: str) -> None:
    """Write+read round-trip with store_mask=True for each mask logic."""
    lmdb_path = _build_lmdb(tmp_path, mask_logic, store_mask=True)
    df = _make_df()

    df_samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, mask_logic, store_mask=True, inference=False
    )

    # Copy to a different path before reading (workaround for heed env close
    # issue: the Rust TokenReader cannot reopen the same heed-opened LMDB).
    read_path = _copy_lmdb(lmdb_path, tmp_path / f"read_{mask_logic}")

    reader = RustTokenReader(str(read_path), _make_cfg())
    indices = [0, 2, 1, 3]
    rust_samples = reader.read_batch(indices)

    _assert_samples_consistent(rust_samples, df_samples, indices)

    # L=0 record (index 2) should have length 0 and empty arrays
    l0_sample = rust_samples[1]
    assert l0_sample["lengths"] == 0
    assert l0_sample["formula"].shape == (0, FORMULA_LENGTH)
    assert l0_sample["cont"].shape == (0, 3)
    assert l0_sample["cls_formula"].shape == (FORMULA_LENGTH,)
    assert l0_sample["cls_cont"].shape == (4,)


def test_round_trip_no_mask(tmp_path: Path) -> None:
    """Write+read round-trip with store_mask=False."""
    lmdb_path = _build_lmdb(tmp_path, "none", store_mask=False)
    df = _make_df()

    df_samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "none", store_mask=False, inference=False
    )

    read_path = _copy_lmdb(lmdb_path, tmp_path / "read_none")
    reader = RustTokenReader(str(read_path), _make_cfg())
    indices = [0, 1, 3]
    rust_samples = reader.read_batch(indices)

    _assert_samples_consistent(rust_samples, df_samples, indices)


# ---------------------------------------------------------------------------
# Round-trip: all four mask logics + store_mask=False
# ---------------------------------------------------------------------------


def test_round_trip_all_mask_logics(tmp_path: Path) -> None:
    """Write+read round-trip for all four mask logics and for
    store_mask=False."""
    df = _make_df()

    for mask_logic in ("formula_dominance", "anti_directed_tree", "all_to_all", "none"):
        for store_mask in (True, False):
            lmdb_path = _build_lmdb(tmp_path, mask_logic, store_mask)

            df_samples = token_loader.build_samples_from_dataframe(
                df, FORMULA_LENGTH, mask_logic, store_mask, inference=False
            )

            # Copy to avoid heed env conflict
            read_path = _copy_lmdb(
                lmdb_path, tmp_path / f"read_{mask_logic}_{store_mask}"
            )
            reader = RustTokenReader(str(read_path), _make_cfg())
            indices = [0, 1, 2, 3]
            rust_samples = reader.read_batch(indices)

            _assert_samples_consistent(rust_samples, df_samples, indices)


# ---------------------------------------------------------------------------
# Error-case tests
# ---------------------------------------------------------------------------


def test_formula_length_mismatch_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, "none", store_mask=False)
    read_path = _copy_lmdb(lmdb_path, tmp_path / "mismatch_read")
    bad_cfg = type("Cfg", (), {"formula_length": FORMULA_LENGTH + 1})()
    reader = RustTokenReader(str(read_path), bad_cfg)
    with pytest.raises(ValueError, match="Formula length mismatch"):
        reader.read_batch([0])


def test_out_of_bounds_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, "none", store_mask=False)
    read_path = _copy_lmdb(lmdb_path, tmp_path / "oob_read")
    reader = RustTokenReader(str(read_path), _make_cfg())
    with pytest.raises(IndexError, match="out of range"):
        reader.read_batch([99])


def test_wrong_magic_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, "none", store_mask=False)
    # Corrupt the magic bytes of the first record via Python lmdb (works
    # because Python lmdb opens with different defaults than heed).
    env = lmdb.open(str(lmdb_path), map_size=2**40, subdir=False)
    try:
        with env.begin(write=True) as txn:
            raw = txn.get(b"0")
            assert raw is not None
            txn.put(b"0", b"XXXX" + raw[4:])
    finally:
        env.close()

    # Copy after corruption so the reader opens a fresh file
    read_path = _copy_lmdb(lmdb_path, tmp_path / "magic_read")
    reader = RustTokenReader(str(read_path), _make_cfg())
    with pytest.raises(ValueError, match="Invalid magic"):
        reader.read_batch([0])


def test_empty_indices_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, "none", store_mask=False)
    reader = RustTokenReader(str(lmdb_path), _make_cfg())
    with pytest.raises(ValueError, match="non-empty"):
        reader.read_batch([])


# ---------------------------------------------------------------------------
# Error-case: missing required columns in build_samples_from_dataframe
# ---------------------------------------------------------------------------


def test_missing_required_column_raises() -> None:
    """build_samples_from_dataframe must raise a ValueError when a required
    column is missing from the DataFrame."""
    df = _make_df().drop("spectrum_DBE")

    with pytest.raises((ValueError, TypeError)) as excinfo:
        token_loader.build_samples_from_dataframe(
            df, FORMULA_LENGTH, "formula_dominance", False, False
        )
    msg = str(excinfo.value)
    assert "spectrum_DBE" in msg, (
        f"Error message should mention the missing column, got: {msg}"
    )


def test_missing_multiple_required_columns_raises() -> None:
    """Error message should list all missing columns."""
    df = _make_df().drop(["spectrum_DBE", "cleaned_normalized_intensity"])

    with pytest.raises((ValueError, TypeError)) as excinfo:
        token_loader.build_samples_from_dataframe(
            df, FORMULA_LENGTH, "formula_dominance", False, False
        )
    msg = str(excinfo.value)
    assert "spectrum_DBE" in msg
    assert "cleaned_normalized_intensity" in msg


def test_missing_mol_label_in_non_inference_raises() -> None:
    """When inference=False, missing mol_label should raise."""
    df = _make_df().drop("mol_label")

    with pytest.raises((ValueError, TypeError)) as excinfo:
        token_loader.build_samples_from_dataframe(
            df, FORMULA_LENGTH, "formula_dominance", False, False
        )
    msg = str(excinfo.value)
    assert "mol_label" in msg


def test_missing_mol_label_in_inference_ok() -> None:
    """When inference=True, missing mol_label should be OK."""
    df = _make_df().drop("mol_label")
    # Should not raise
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, True
    )
    assert len(samples) == 4
