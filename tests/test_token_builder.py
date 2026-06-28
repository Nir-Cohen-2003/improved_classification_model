"""
Tests for the token builder batch API.

Covers :func:`src.data.token_building.token_builder.get_tokens_batch` and
verifies consistency with the streaming :func:`get_tokens` API. Uses
:func:`src.data.token_building.token_builder._build_pairwise_mask` (the
numpy per-sample storage mask) to validate the batched ``mask`` output.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
import pytest

from src.configs import EncoderPretrainDataConfig
from src.data.token_building import get_tokens, get_tokens_batch
from src.data.token_building.token_builder import _build_pairwise_mask


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------

FORMULA_LENGTH = 7
MAX_PEAKS = 4


def make_df() -> pl.DataFrame:
    """
    Build a small Polars DataFrame matching the post-``prepare_spectral_library``
    schema with 3 spectra, each with a different number of fragments:

    - spectrum_id=10: 2 fragments, positive ion mode, mol_label=0
    - spectrum_id=20: 3 fragments, negative ion mode, mol_label=1
    - spectrum_id=30: 1 fragment,  positive ion mode, mol_label=2
    """
    return pl.DataFrame(
        {
            "spectrum_id": [10, 20, 30],
            "precursor_mz": [100.0, 200.0, 50.0],
            "precursor_formula_array": [
                np.array([4, 2, 0, 1, 0, 0, 0], dtype=np.int32),
                np.array([6, 3, 1, 0, 0, 0, 0], dtype=np.int32),
                np.array([2, 1, 0, 0, 0, 0, 0], dtype=np.int32),
            ],
            "cleaned_fragment_formulas": [
                [
                    np.array([4, 2, 0, 1, 0, 0, 0], dtype=np.int64),
                    np.array([2, 1, 0, 1, 0, 0, 0], dtype=np.int64),
                ],
                [
                    np.array([6, 3, 1, 0, 0, 0, 0], dtype=np.int64),
                    np.array([4, 2, 0, 0, 0, 0, 0], dtype=np.int64),
                    np.array([2, 1, 0, 0, 0, 0, 0], dtype=np.int64),
                ],
                [np.array([2, 1, 0, 0, 0, 0, 0], dtype=np.int64)],
            ],
            "cleaned_normalized_intensity": [[0.5, 1.0], [0.7, 0.4, 0.1], [0.9]],
            "spectrum_DBE": [[1.0, 1.0], [2.0, 1.0, 0.5], [0.5]],
            "collision_energy_NCE": [30.0, 25.0, 40.0],
            "ion_mode": ["P", "N", "P"],
            "mol_label": [0, 1, 2],
        }
    )


def make_cfg(
    store_mask: bool = False,
    mask_logic: Literal[
        "formula_dominance", "anti_directed_tree", "all_to_all", "none"
    ] = "formula_dominance",
) -> EncoderPretrainDataConfig:
    return EncoderPretrainDataConfig(
        formula_length=FORMULA_LENGTH,
        max_peaks=MAX_PEAKS,
        mask_logic=mask_logic,
        store_mask=store_mask,
    )


# ---------------------------------------------------------------------------
# Test 1: keys & shapes
# ---------------------------------------------------------------------------


def test_batch_returns_expected_keys_and_shapes():
    df = make_df()
    cfg = make_cfg(store_mask=False, mask_logic="formula_dominance")
    indices = [0, 2, 1]  # different order; tests ordering preservation
    batch = get_tokens_batch(indices, df, cfg, inference=False)

    B = 3
    L_max = 3  # spectrum_id=20 has 3 fragments (the max)
    F = FORMULA_LENGTH

    expected_shapes = {
        "formula": (B, L_max, F),
        "cont": (B, L_max, 3),
        "cls_formula": (B, F),
        "cls_cont": (B, 4),
        "padding_mask": (B, L_max),
        "lengths": (B,),
        "spectrum_id": (B,),
        "mol_label": (B,),
    }
    for key, shape in expected_shapes.items():
        assert key in batch, f"Missing key {key!r} in batch dict"
        assert batch[key].shape == shape, (
            f"Wrong shape for {key!r}: expected {shape}, got {batch[key].shape}"
        )

    # Ordering: indices = [0, 2, 1] -> [spectrum_id 10, 30, 20]
    assert batch["spectrum_id"].tolist() == [10, 30, 20]
    assert batch["lengths"].tolist() == [2, 1, 3]
    assert batch["mol_label"].tolist() == [0, 2, 1]

    # No mask when store_mask=False
    assert "mask" not in batch

    # store_mask=False with mask_logic="none" -> no mask
    cfg2 = make_cfg(store_mask=False, mask_logic="none")
    batch_no_mask = get_tokens_batch(indices, df, cfg2, inference=False)
    assert "mask" not in batch_no_mask


# ---------------------------------------------------------------------------
# Test 2: padding is zero and padding_mask is correct
# ---------------------------------------------------------------------------


def test_padding_is_zero_and_padding_mask_is_correct():
    df = make_df()
    cfg = make_cfg()
    batch = get_tokens_batch([0, 2, 1], df, cfg, inference=False)
    L_max = int(batch["lengths"].max())
    lengths = batch["lengths"]

    # Padding rows in formula and cont are zero
    for i in range(len(lengths)):
        L = int(lengths[i])
        padded_formula = batch["formula"][i, L:L_max, :]
        padded_cont = batch["cont"][i, L:L_max, :]
        assert np.all(padded_formula == 0), (
            f"Padded formula rows for sample {i} (L={L}, L_max={L_max}) "
            f"are not zero: {padded_formula}"
        )
        assert np.all(padded_cont == 0), (
            f"Padded cont rows for sample {i} (L={L}, L_max={L_max}) "
            f"are not zero: {padded_cont}"
        )

    # padding_mask: True for valid positions, False for padded
    for i in range(len(lengths)):
        L = int(lengths[i])
        expected_padding = np.zeros(L_max, dtype=bool)
        expected_padding[:L] = True
        assert np.array_equal(batch["padding_mask"][i], expected_padding), (
            f"padding_mask mismatch for sample {i}: "
            f"expected {expected_padding}, got {batch['padding_mask'][i]}"
        )
        # Convention check: True means valid
        assert batch["padding_mask"][i, :L].all()
        assert not batch["padding_mask"][i, L:].any()


# ---------------------------------------------------------------------------
# Test 3: batched mask matches _build_pairwise_mask per sample
# ---------------------------------------------------------------------------


def test_batched_mask_matches_per_sample_pairwise_mask():
    df = make_df()
    cfg = make_cfg(store_mask=True, mask_logic="formula_dominance")
    batch = get_tokens_batch([0, 1, 2], df, cfg, inference=False)
    assert "mask" in batch, "mask must be present when store_mask=True"

    assert batch["mask"].dtype == bool
    B, L_max, _ = batch["mask"].shape

    # Also build the streaming list of samples for the same indices, so we
    # can compare the un-truncated and un-padded data in the same order.
    samples = get_tokens(df, cfg, inference=False)

    for i in range(B):
        L = int(batch["lengths"][i])
        sample_formula = samples[i]["formula"]
        expected = _build_pairwise_mask(
            formula=sample_formula, mask_logic="formula_dominance"
        ).astype(bool)
        actual = batch["mask"][i, :L, :L]
        assert actual.shape == (L, L), (
            f"Per-sample mask shape mismatch for sample {i}: "
            f"expected ({L}, {L}), got {actual.shape}"
        )
        assert np.array_equal(actual, expected), (
            f"Per-sample mask mismatch for sample {i} "
            f"(spectrum_id={int(batch['spectrum_id'][i])}):\n"
            f"expected:\n{expected.astype(int)}\n"
            f"actual:\n{actual.astype(int)}"
        )

    # Padded rows/cols must be False
    for i in range(B):
        L = int(batch["lengths"][i])
        if L < L_max:
            # Rows beyond L
            assert not batch["mask"][i, L:, :].any(), (
                f"Sample {i}: padded rows (L:={L}:) in mask must be all False; "
                f"got non-zero entries in rows {L}:."
            )
            # Cols beyond L
            assert not batch["mask"][i, :, L:].any(), (
                f"Sample {i}: padded cols (:, L:) in mask must be all False; "
                f"got non-zero entries in cols {L}:."
            )


# ---------------------------------------------------------------------------
# Test 4: batched output is consistent with get_tokens for the same indices
# ---------------------------------------------------------------------------


def test_batch_matches_get_tokens_for_same_indices():
    df = make_df()
    cfg = make_cfg(store_mask=True, mask_logic="formula_dominance")
    indices = [2, 0]  # out-of-order, dropped the middle sample
    batch = get_tokens_batch(indices, df, cfg, inference=False)
    samples = get_tokens(df, cfg, inference=False)

    L_max = int(batch["lengths"].max())
    for slot_i, sample_i in enumerate(indices):
        L = int(batch["lengths"][slot_i])
        s = samples[sample_i]

        # Non-padded fragment arrays match
        np.testing.assert_array_equal(
            batch["formula"][slot_i, :L, :], s["formula"]
        )
        np.testing.assert_array_equal(
            batch["cont"][slot_i, :L, :], s["cont"]
        )
        np.testing.assert_array_equal(
            batch["cls_formula"][slot_i, :], s["cls_formula"]
        )
        np.testing.assert_array_equal(
            batch["cls_cont"][slot_i, :], s["cls_cont"]
        )

        # Mask: per-sample slice matches the storage mask
        if "mask" in batch:
            assert s["mask"] is not None, (
                f"Streaming sample {sample_i} should have a mask when "
                f"store_mask=True."
            )
            np.testing.assert_array_equal(
                batch["mask"][slot_i, :L, :L], s["mask"].astype(bool)
            )


# ---------------------------------------------------------------------------
# Test 5: inference=True drops mol_label from required columns and output
# ---------------------------------------------------------------------------


def test_inference_true_does_not_require_or_return_mol_label():
    df = make_df().drop("mol_label")
    cfg = make_cfg()
    batch = get_tokens_batch([0, 1, 2], df, cfg, inference=True)

    # mol_label must not be a key
    assert "mol_label" not in batch, (
        f"mol_label must be omitted from the batch when inference=True; "
        f"keys found: {list(batch.keys())}"
    )

    # Other keys still present
    for key in (
        "formula", "cont", "cls_formula", "cls_cont",
        "padding_mask", "lengths", "spectrum_id",
    ):
        assert key in batch, f"Missing key {key!r} in inference batch."


# ---------------------------------------------------------------------------
# Test 6: empty indices raises a clear ValueError
# ---------------------------------------------------------------------------


def test_empty_indices_raises_value_error():
    df = make_df()
    cfg = make_cfg()
    with pytest.raises(ValueError) as excinfo:
        get_tokens_batch([], df, cfg, inference=False)
    msg = str(excinfo.value)
    assert "non-empty" in msg or "empty" in msg, (
        f"Error message should mention non-empty/empty; got: {msg}"
    )
