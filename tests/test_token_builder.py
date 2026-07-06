"""
Tests for the Rust-backed token builder.

Exercises :func:`token_loader.build_samples_from_dataframe` directly and
verifies :func:`src.data.token_dataloader.pack_samples` on the returned
per-sample record dicts.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

import token_loader

from src.data.token_dataloader import pack_samples


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FORMULA_LENGTH = 7


# ---------------------------------------------------------------------------
# Test-data helper
# ---------------------------------------------------------------------------


def _make_df(
    n_spectra: int = 3,
    inference: bool = False,
) -> pl.DataFrame:
    """Build a small Polars DataFrame with the required schema.

    Spectra:
        index 0: spectrum_id=10, 2 fragments, positive mode, mol_label=0
        index 1: spectrum_id=20, 3 fragments, negative mode, mol_label=1
        index 2: spectrum_id=30, 1 fragment,  positive mode, mol_label=2
    """
    F = FORMULA_LENGTH
    df = pl.DataFrame(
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
        }
    )
    if not inference:
        df = df.with_columns(
            pl.Series("mol_label", [0, 1, 2], dtype=pl.UInt32)
        )
    return df


# ---------------------------------------------------------------------------
# Test 1: keys & shapes from build_samples_from_dataframe
# ---------------------------------------------------------------------------


def test_build_samples_returns_expected_keys_and_shapes():
    df = _make_df()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )

    F = FORMULA_LENGTH
    # The DataFrame is processed in original order, but fragments are sorted
    # descending by intensity within each spectrum.
    #
    #   spectrum 10: 2 fragments (intensities 0.5, 1.0) → sorted [1.0, 0.5]
    #   spectrum 20: 3 fragments (intensities 0.7, 0.4, 0.1) → sorted [0.7, 0.4, 0.1]
    #   spectrum 30: 1 fragment  (intensity  0.9) → sorted [0.9]
    expected_lengths = [2, 3, 1]
    expected_sids = [10, 20, 30]

    assert len(samples) == 3

    for i, s in enumerate(samples):
        L = expected_lengths[i]

        # Check keys are present
        assert "formula" in s, f"sample {i}: missing 'formula'"
        assert "cont" in s, f"sample {i}: missing 'cont'"
        assert "cls_formula" in s, f"sample {i}: missing 'cls_formula'"
        assert "cls_cont" in s, f"sample {i}: missing 'cls_cont'"
        assert "lengths" in s, f"sample {i}: missing 'lengths'"
        assert "spectrum_id" in s, f"sample {i}: missing 'spectrum_id'"

        # Check shapes
        assert s["formula"].shape == (L, F), (
            f"sample {i}: formula shape expected ({L}, {F}), got {s['formula'].shape}"
        )
        assert s["cont"].shape == (L, 3), (
            f"sample {i}: cont shape expected ({L}, 3), got {s['cont'].shape}"
        )
        assert s["cls_formula"].shape == (F,), (
            f"sample {i}: cls_formula shape expected ({F},), got {s['cls_formula'].shape}"
        )
        assert s["cls_cont"].shape == (5,), (
            f"sample {i}: cls_cont shape expected (5,), got {s['cls_cont'].shape}"
        )

        # Check dtypes
        assert s["formula"].dtype == np.int32, (
            f"sample {i}: formula dtype is {s['formula'].dtype}, expected int32"
        )
        assert s["cont"].dtype == np.float32, (
            f"sample {i}: cont dtype is {s['cont'].dtype}, expected float32"
        )
        assert s["cls_formula"].dtype == np.int32, (
            f"sample {i}: cls_formula dtype is {s['cls_formula'].dtype}, expected int32"
        )
        assert s["cls_cont"].dtype == np.float32, (
            f"sample {i}: cls_cont dtype is {s['cls_cont'].dtype}, expected float32"
        )

        # Check lengths (returned as Python int, not array)
        assert s["lengths"] == L, (
            f"sample {i}: lengths expected {L}, got {s['lengths']}"
        )
        assert isinstance(s["lengths"], int), (
            f"sample {i}: lengths type is {type(s['lengths'])}, expected int"
        )

        # Check spectrum_id
        assert s["spectrum_id"] == expected_sids[i], (
            f"sample {i}: spectrum_id expected {expected_sids[i]}, got {s['spectrum_id']}"
        )

    # mol_label is not returned by build_samples_from_dataframe
    for i, s in enumerate(samples):
        assert "mol_label" not in s, f"sample {i}: mol_label unexpectedly present"

    # mask is not returned either
    for i, s in enumerate(samples):
        assert "mask" not in s, f"sample {i}: mask unexpectedly present"


# ---------------------------------------------------------------------------
# Test 2: descending stability sort by intensity
# ---------------------------------------------------------------------------


def test_descending_intensity_sort():
    """Fragments must be sorted in descending order by intensity."""
    df = _make_df()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )

    # Sample 0 (spectrum_id=10): intensities [1.0, 0.5] after sort
    assert samples[0]["cont"][0, 1] == 1.0, (
        f"Highest intensity should be first, got {samples[0]['cont'][0, 1]}"
    )
    assert samples[0]["cont"][1, 1] == 0.5, (
        f"Lowest intensity should be last, got {samples[0]['cont'][1, 1]}"
    )

    # Sample 1 (spectrum_id=20): intensities [0.7, 0.4, 0.1] after sort
    assert samples[1]["cont"][0, 1] == 0.7
    assert samples[1]["cont"][1, 1] == 0.4
    assert samples[1]["cont"][2, 1] == 0.1
    # The corresponding formulas should be sorted the same way as cont
    # (index 0 had highest intensity, index 2 had lowest)
    # Original formulas at indices: 0=[6,3,1,0,0,0,0], 1=[4,2,0,0,0,0,0], 2=[2,1,0,0,0,0,0]
    # Original intensities: [0.7, 0.4, 0.1]
    # After stable descending sort, order is [0, 1, 2] → formulas match original order
    np.testing.assert_array_equal(
        samples[1]["formula"][0], [6, 3, 1, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        samples[1]["formula"][1], [4, 2, 0, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        samples[1]["formula"][2], [2, 1, 0, 0, 0, 0, 0]
    )


# ---------------------------------------------------------------------------
# Test 3: cls_cont correctly encodes ion_mode, precursor_mz, energy
# ---------------------------------------------------------------------------


def test_cls_cont_encoding():
    df = _make_df()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )

    # Sample 0: P mode, mz=100.0, energy=30.0, has_energy=1.0
    np.testing.assert_allclose(samples[0]["cls_cont"], [100.0, 30.0, 1.0, 0.0, 1.0])
    # Sample 1: N mode, mz=200.0, energy=25.0, has_energy=1.0
    np.testing.assert_allclose(samples[1]["cls_cont"], [200.0, 25.0, 0.0, 1.0, 1.0])
    # Sample 2: P mode, mz=50.0, energy=40.0, has_energy=1.0
    np.testing.assert_allclose(samples[2]["cls_cont"], [50.0, 40.0, 1.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# Test 4: inference=True does not require mol_label
# ---------------------------------------------------------------------------


def test_inference_true_does_not_require_mol_label():
    df = _make_df(inference=True)  # no mol_label column
    # This should not raise
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, True
    )
    assert len(samples) == 3

    # All expected keys still present
    for s in samples:
        assert "formula" in s
        assert "cont" in s
        assert "cls_formula" in s
        assert "cls_cont" in s
        assert "lengths" in s
        assert "spectrum_id" in s

    # inference=False should raise if mol_label is missing
    df_no_label = _make_df(inference=True)  # no mol_label
    with pytest.raises((ValueError, TypeError)) as excinfo:
        token_loader.build_samples_from_dataframe(
            df_no_label, FORMULA_LENGTH, "formula_dominance", False, False
        )
    msg = str(excinfo.value)
    assert "mol_label" in msg, (
        f"Error message should mention mol_label when missing, got: {msg}"
    )


# ---------------------------------------------------------------------------
# Test 5: empty DataFrame behavior
# ---------------------------------------------------------------------------


def test_empty_dataframe_returns_empty_list():
    df = _make_df().clear()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )
    assert samples == [], f"Expected empty list, got {samples}"


# ---------------------------------------------------------------------------
# Test 6: pack_samples on build_samples_from_dataframe output
# ---------------------------------------------------------------------------


def test_pack_samples_on_rust_output():
    df = _make_df()
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )
    batch = pack_samples(samples, with_labels=False)

    assert isinstance(batch.formula, torch.Tensor)
    assert isinstance(batch.cont, torch.Tensor)
    assert isinstance(batch.cls_cont, torch.Tensor)
    assert isinstance(batch.offsets, torch.Tensor)
    assert isinstance(batch.position_ids, torch.Tensor)
    assert isinstance(batch.lengths, torch.Tensor)
    assert isinstance(batch.spectrum_id, torch.Tensor)

    # 3 samples with 2, 3, 1 fragments → total T = (2+1)+(3+1)+(1+1) = 9
    T = 9
    assert batch.formula.shape == (T, FORMULA_LENGTH)
    # cont is fragments only: 2 + 3 + 1 = 6
    assert batch.cont.shape == (6, 3)
    # cls_cont: 3 samples × 5
    assert batch.cls_cont.shape == (3, 5)
    # Offsets: [0, 3, 7, 9]
    assert batch.offsets.tolist() == [0, 3, 7, 9]
    # Position IDs reset per sample
    assert batch.position_ids.tolist() == [0, 1, 2, 0, 1, 2, 3, 0, 1]
    # Lengths
    assert batch.lengths.tolist() == [2, 3, 1]
    # Spectrum IDs
    assert batch.spectrum_id.tolist() == [10, 20, 30]

    # y and possible_targets should be None when with_labels=False
    assert batch.y is None
    assert batch.possible_targets is None


# ---------------------------------------------------------------------------
# Test 7: pack_samples with_labels=True requires y in samples
# ---------------------------------------------------------------------------


def test_pack_samples_with_labels_requires_y():
    samples = token_loader.build_samples_from_dataframe(
        _make_df(), FORMULA_LENGTH, "formula_dominance", False, False
    )
    # Add y to samples
    for i, s in enumerate(samples):
        s["y"] = np.array([float(i)], dtype=np.float32)

    batch = pack_samples(samples, with_labels=True)
    assert batch.y is not None
    assert batch.y.shape == (3, 1)


# ---------------------------------------------------------------------------
# Test 8: pack_samples empty list raises
# ---------------------------------------------------------------------------


def test_pack_samples_empty_raises():
    with pytest.raises(ValueError, match="empty sample list"):
        pack_samples([], with_labels=False)
