"""
Integration tests for the Rust-backed token loader.

These tests write a small token LMDB with the Python writer and verify that the
Rust reader (and its Python fallback) return exactly the same padded arrays as
the reference ``get_tokens_batch`` implementation.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.configs.definitions import EncoderPretrainDataConfig
from src.data.lmdb_token_ops import build_full_tokens
from src.data.token_building.rust_loader import RustTokenReader
from src.data.token_building.token_builder import get_tokens_batch


FORMULA_LENGTH = 7


def _make_df() -> pl.DataFrame:
    """Create a small synthetic spectral library DataFrame."""
    return pl.DataFrame(
        {
            "precursor_mz": [100.0, 200.0, 300.0, 400.0],
            "precursor_formula_array": [
                [2, 1, 0, 0, 1, 0, 0],
                [4, 2, 1, 0, 0, 1, 0],
                [6, 3, 0, 1, 0, 0, 1],
                [8, 4, 1, 1, 1, 1, 0],
            ],
            "cleaned_fragment_formulas": [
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
            "spectrum_id": [10, 20, 30, 40],
            "mol_label": [0, 1, 2, 3],
        }
    )


def _data_config(store_mask: bool, mask_logic: str) -> EncoderPretrainDataConfig:
    return EncoderPretrainDataConfig(
        formula_length=FORMULA_LENGTH,
        max_peaks=4,
        mask_logic=mask_logic,  # type: ignore[arg-type]
        store_mask=store_mask,
    )


def _build_lmdb(tmp_path: Path, store_mask: bool, mask_logic: str) -> Path:
    df = _make_df()
    cfg = _data_config(store_mask, mask_logic)
    lmdb_path = tmp_path / "tokens.lmdb"
    build_full_tokens(df, cfg, lmdb_path, write_batch_size=2)
    return lmdb_path


def _assert_batch_equal(
    rust_batch: dict[str, np.ndarray],
    py_batch: dict[str, np.ndarray],
    has_mask: bool,
) -> None:
    for key in ["formula", "cont", "cls_formula", "cls_cont", "padding_mask", "lengths", "spectrum_id"]:
        assert key in rust_batch, f"Missing key {key} in Rust batch"
        assert key in py_batch, f"Missing key {key} in Python batch"
        if key == "cont" or key == "cls_cont":
            np.testing.assert_allclose(rust_batch[key], py_batch[key], rtol=1e-6)
        else:
            np.testing.assert_array_equal(rust_batch[key], py_batch[key])

    if has_mask:
        assert "mask" in rust_batch
        assert "mask" in py_batch
        np.testing.assert_array_equal(rust_batch["mask"], py_batch["mask"])
    else:
        assert "mask" not in rust_batch


@pytest.mark.parametrize("mask_logic", ["formula_dominance", "anti_directed_tree", "all_to_all"])
def test_round_trip_with_mask(tmp_path: Path, mask_logic: str) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=True, mask_logic=mask_logic)
    df = _make_df()
    cfg = _data_config(store_mask=True, mask_logic=mask_logic)

    reader = RustTokenReader(str(lmdb_path), cfg)
    indices = [0, 2, 1, 3]
    rust_batch = reader.read_batch(indices)
    py_batch = get_tokens_batch(indices, df, cfg, inference=False)

    _assert_batch_equal(rust_batch, py_batch, has_mask=True)

    # L=0 record (index 2) should have length 0 and an empty mask.
    assert rust_batch["lengths"][1] == 0
    assert rust_batch["mask"].shape == (4, 4, 4)


def test_round_trip_no_mask(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=False, mask_logic="none")
    df = _make_df()
    cfg = _data_config(store_mask=False, mask_logic="none")

    reader = RustTokenReader(str(lmdb_path), cfg)
    rust_batch = reader.read_batch([0, 1, 3])
    py_batch = get_tokens_batch([0, 1, 3], df, cfg, inference=False)

    _assert_batch_equal(rust_batch, py_batch, has_mask=False)


def test_python_fallback_matches_rust(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=True, mask_logic="formula_dominance")
    cfg = _data_config(store_mask=True, mask_logic="formula_dominance")

    rust_reader = RustTokenReader(str(lmdb_path), cfg)
    os.environ["TOKEN_LOADER_BACKEND"] = "python"
    try:
        py_reader = RustTokenReader(str(lmdb_path), cfg)
        assert py_reader.backend == "python"

        indices = [0, 1, 3]
        rust_batch = rust_reader.read_batch(indices)
        py_batch = py_reader.read_batch(indices)
        _assert_batch_equal(rust_batch, py_batch, has_mask=True)
    finally:
        del os.environ["TOKEN_LOADER_BACKEND"]


def test_formula_length_mismatch_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=False, mask_logic="none")
    bad_cfg = EncoderPretrainDataConfig(
        formula_length=FORMULA_LENGTH + 1,
        max_peaks=4,
        mask_logic="none",  # type: ignore[arg-type]
        store_mask=False,
    )
    reader = RustTokenReader(str(lmdb_path), bad_cfg)
    with pytest.raises(ValueError, match="Formula length mismatch"):
        reader.read_batch([0])


def test_out_of_bounds_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=False, mask_logic="none")
    cfg = _data_config(store_mask=False, mask_logic="none")
    reader = RustTokenReader(str(lmdb_path), cfg)
    with pytest.raises(IndexError, match="out of range"):
        reader.read_batch([99])


def test_wrong_magic_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=False, mask_logic="none")
    cfg = _data_config(store_mask=False, mask_logic="none")

    # Corrupt the magic bytes of the first record.
    import lmdb

    env = lmdb.open(str(lmdb_path), map_size=2**40, subdir=False)
    try:
        with env.begin(write=True) as txn:
            raw = txn.get(b"0")
            assert raw is not None
            txn.put(b"0", b"XXXX" + raw[4:])
    finally:
        env.close()

    reader = RustTokenReader(str(lmdb_path), cfg)
    with pytest.raises(ValueError, match="Invalid magic"):
        reader.read_batch([0])


def test_empty_indices_raises(tmp_path: Path) -> None:
    lmdb_path = _build_lmdb(tmp_path, store_mask=False, mask_logic="none")
    cfg = _data_config(store_mask=False, mask_logic="none")
    reader = RustTokenReader(str(lmdb_path), cfg)
    with pytest.raises(ValueError, match="non-empty"):
        reader.read_batch([])
