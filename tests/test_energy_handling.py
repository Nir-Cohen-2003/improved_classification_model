"""
End-to-end test for collision energy handling in the encoder.
Verifies:
1. Rust builder produces 5-D cls_cont with has_energy flag.
2. Encoder handles all three use_collision_energy modes correctly.
3. Backward-compatible padding: 4-D cls_cont + when_available → pad with 0.
4. Mixed energy data (null/non-null energy values) works correctly.
5. Forward pass on 1000 synthetic spectra with no NaN/Inf.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

import token_loader
from src.configs.definitions import EncoderArchitectureConfig, PretrainEncoderConfig
from src.data.token_dataloader import TokenBatch, pack_samples
from src.model.spectral_token_encoder import SpectralTokenEncoder

FORMULA_LENGTH = 7
N_SPECTRA = 1000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_df(n_spectra: int, seed: int = 42) -> pl.DataFrame:
    """Generate a synthetic Polars DataFrame with n_spectra spectra.

    Mix of:
    - 60% with valid collision energy (>0 → has_energy=1)
    - 20% with collision_energy=0 (null/zero → has_energy=0)
    - 20% with collision_energy=null (None → has_energy=0)

    Fragments vary from 1 to 20 per spectrum.
    """
    rng = np.random.default_rng(seed)
    F = FORMULA_LENGTH

    prec_mz = (rng.uniform(50, 900, size=n_spectra)).tolist()
    ion_modes = rng.choice(["P", "N"], size=n_spectra).tolist()
    sids = list(range(1000, 1000 + n_spectra))

    # Collision energy: mix of valid, zero, and null
    energies: list[float | None] = []
    has_energy_expected: list[float] = []
    for i in range(n_spectra):
        r = rng.random()
        if r < 0.6:
            # Valid energy
            energies.append(float(rng.uniform(10, 60)))
            has_energy_expected.append(1.0)
        elif r < 0.8:
            # Zero energy (treated as no energy by builder)
            energies.append(0.0)
            has_energy_expected.append(0.0)
        else:
            # Null energy
            energies.append(None)
            has_energy_expected.append(0.0)

    # Precursor formulas: random integer counts
    precursor_formulas: list[list[int]] = []
    frag_formulas_all: list[list[list[int]]] = []
    intensities_all: list[list[float]] = []
    dbe_all: list[list[float]] = []
    n_frags: list[int] = []

    for i in range(n_spectra):
        # Random precursor formula (H:0-20, C:0-20, N:0-5, O:0-10, P:0-3, S:0-3, Hal:0-3)
        pf = [
            int(rng.integers(0, 21)),  # H
            int(rng.integers(0, 21)),  # C
            int(rng.integers(0, 6)),   # N
            int(rng.integers(0, 11)),  # O
            int(rng.integers(0, 4)),   # P
            int(rng.integers(0, 4)),   # S
            int(rng.integers(0, 4)),   # Halogen_sum
        ]
        precursor_formulas.append(pf)

        # Random number of fragments
        nf = int(rng.integers(1, 21))
        n_frags.append(nf)

        ff = []
        ints = []
        dbes = []
        for _ in range(nf):
            ff.append([
                int(rng.integers(0, 21)),  # H
                int(rng.integers(0, 21)),  # C
                int(rng.integers(0, 6)),   # N
                int(rng.integers(0, 11)),  # O
                int(rng.integers(0, 4)),   # P
                int(rng.integers(0, 4)),   # S
                int(rng.integers(0, 4)),   # Halogen_sum
            ])
            ints.append(float(rng.uniform(0.01, 1.0)))
            dbes.append(float(rng.uniform(0.0, 10.0)))
        frag_formulas_all.append(ff)
        intensities_all.append(ints)
        dbe_all.append(dbes)

    df = pl.DataFrame(
        {
            "precursor_mz": prec_mz,
            "precursor_formula_array": pl.Series(
                precursor_formulas,
                dtype=pl.Array(pl.Int64, F),
            ),
            "cleaned_fragment_formulas": pl.Series(
                frag_formulas_all,
                dtype=pl.List(pl.Array(pl.Int64, F)),
            ),
            "cleaned_normalized_intensity": pl.Series(
                intensities_all,
                dtype=pl.List(pl.Float64),
            ),
            "spectrum_DBE": pl.Series(
                dbe_all,
                dtype=pl.List(pl.Float64),
            ),
            "collision_energy_NCE": pl.Series(
                energies,
                dtype=pl.Float64,
            ),
            "ion_mode": pl.Series(ion_modes, dtype=pl.Utf8),
            "spectrum_id": pl.Series(sids, dtype=pl.UInt32),
            "mol_label": pl.Series(
                rng.integers(0, 10, size=n_spectra).tolist(),
                dtype=pl.UInt32,
            ),
        }
    )
    return df


def _make_encoder_config(use_collision_energy: str) -> PretrainEncoderConfig:
    """Create a minimal encoder config for testing."""
    return PretrainEncoderConfig(
        mask_logic="formula_dominance",
        use_collision_energy=use_collision_energy,
        architecture=EncoderArchitectureConfig(
            formula_length=FORMULA_LENGTH,
            hidden_dim=64,
            depth=2,
            pooling="cls",
            dropout=0.0,
            heads=4,
            flex_attention_backend="TRITON",
            cls_layer_concat=False,
            cls_concat_include_input=False,
            formula_featurizer_type="learned",
            positional_encoding_type="sinusoidal",
            positional_encoding_dim=64,
        ),
        projection_head={"hidden_layers_sizes": [64], "use_layer_norm": False, "dropout": 0.0},
        fingerprint_head={"hidden_layers_sizes": [64], "use_layer_norm": False, "dropout": 0.0},
    )


def _build_token_batch(df: pl.DataFrame) -> TokenBatch:
    """Build samples via Rust builder and pack into a TokenBatch."""
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )
    return pack_samples(samples, with_labels=False)


# ---------------------------------------------------------------------------
# Test 1: Rust builder produces 5-D cls_cont with correct has_energy
# ---------------------------------------------------------------------------


def test_builder_produces_5d_with_has_energy_flag():
    """Verify the Rust builder produces 5-D cls_cont with correct has_energy."""
    df = _make_synthetic_df(N_SPECTRA)
    samples = token_loader.build_samples_from_dataframe(
        df, FORMULA_LENGTH, "formula_dominance", False, False
    )

    assert len(samples) == N_SPECTRA

    # Reconstruct expected has_energy from the input data
    energies_col = df["collision_energy_NCE"].to_list()

    for i, s in enumerate(samples):
        assert s["cls_cont"].shape == (5,), (
            f"Sample {i}: expected cls_cont shape (5,), got {s['cls_cont'].shape}"
        )
        assert np.isfinite(s["cls_cont"]).all(), (
            f"Sample {i}: cls_cont contains non-finite values: {s['cls_cont']}"
        )

        # Check has_energy flag (index 4)
        raw_energy = energies_col[i]
        expected_has_energy = 1.0 if (raw_energy is not None and raw_energy != 0.0) else 0.0
        actual_has_energy = s["cls_cont"][4]
        assert actual_has_energy == expected_has_energy, (
            f"Sample {i}: has_energy={actual_has_energy}, "
            f"expected={expected_has_energy} (raw_energy={raw_energy})"
        )

    # Count statistics
    n_with_energy = sum(1 for s in samples if s["cls_cont"][4] == 1.0)
    n_without_energy = sum(1 for s in samples if s["cls_cont"][4] == 0.0)
    assert n_with_energy > 0, "Expected some spectra with has_energy=1"
    assert n_without_energy > 0, "Expected some spectra with has_energy=0 (null/zero energy)"
    assert n_with_energy + n_without_energy == N_SPECTRA

    print(f"\n  Energy stats: {n_with_energy} with energy, {n_without_energy} without")


# ---------------------------------------------------------------------------
# Test 2: pack_samples produces correct TokenBatch shapes
# ---------------------------------------------------------------------------


def test_pack_samples_batch_shapes():
    """Verify TokenBatch shapes for all three energy modes."""
    df = _make_synthetic_df(N_SPECTRA)
    batch = _build_token_batch(df)

    total_frags = sum(int(s["formula"].shape[0]) for s in
                      token_loader.build_samples_from_dataframe(
                          df, FORMULA_LENGTH, "formula_dominance", False, False))

    # cls_cont should be [N_SPECTRA, 5]
    assert batch.cls_cont.shape == (N_SPECTRA, 5), (
        f"Expected cls_cont shape ({N_SPECTRA}, 5), got {batch.cls_cont.shape}"
    )
    assert torch.isfinite(batch.cls_cont).all(), "cls_cont contains non-finite values"

    # cont is [total_frags, 3]
    assert batch.cont.shape == (total_frags, 3)
    assert torch.isfinite(batch.cont).all(), "cont contains non-finite values"

    print(f"\n  Batch: {N_SPECTRA} spectra, {total_frags} fragments")


# ---------------------------------------------------------------------------
# Test 3: Encoder forward with all three energy modes
# ---------------------------------------------------------------------------


def _run_encoder_forward(batch: TokenBatch, use_collision_energy: str):
    """Run encoder forward pass and verify no errors and finite output."""
    config = _make_encoder_config(use_collision_energy)
    enc = SpectralTokenEncoder(
        config=config,
        norm_vec_formula_elements=torch.ones(FORMULA_LENGTH),
        max_dbe_val=torch.tensor(10.0),
        mask_logic="formula_dominance",
    )
    enc.eval()

    with torch.no_grad():
        out = enc(batch)

    assert torch.isfinite(out).all(), (
        f"mode={use_collision_energy}: encoder output contains non-finite values"
    )
    assert out.shape == (N_SPECTRA, 64), (
        f"mode={use_collision_energy}: expected output shape ({N_SPECTRA}, 64), "
        f"got {out.shape}"
    )
    return enc, out


@pytest.mark.parametrize("mode", ["always", "never", "when_available"])
def test_encoder_forward_energy_mode(mode: str):
    """Encoder forward pass works for all energy modes."""
    df = _make_synthetic_df(N_SPECTRA)
    batch = _build_token_batch(df)
    _, out = _run_encoder_forward(batch, mode)
    print(f"\n  mode={mode}: output min={out.min().item():.4f}, max={out.max().item():.4f}")


# ---------------------------------------------------------------------------
# Test 4: Backward-compatible 4-D → 5-D padding for when_available
# ---------------------------------------------------------------------------


def test_four_d_cls_cont_padding():
    """When use_collision_energy='when_available' and cls_cont has 4 columns,
    the encoder should pad with has_energy=0 and warn (not crash)."""
    df = _make_synthetic_df(N_SPECTRA)
    batch = _build_token_batch(df)

    # Simulate old-format 4-D cls_cont by dropping the has_energy column
    batch_4d = TokenBatch(
        formula=batch.formula,
        cont=batch.cont,
        cls_cont=batch.cls_cont[:, :4],  # drop index 4 (has_energy)
        offsets=batch.offsets,
        position_ids=batch.position_ids,
        lengths=batch.lengths,
        spectrum_id=batch.spectrum_id,
        y=None,
        possible_targets=None,
    )

    config = _make_encoder_config("when_available")
    enc = SpectralTokenEncoder(
        config=config,
        norm_vec_formula_elements=torch.ones(FORMULA_LENGTH),
        max_dbe_val=torch.tensor(10.0),
        mask_logic="formula_dominance",
    )
    enc.eval()

    with pytest.warns(UserWarning, match="cls_cont has only 4 columns"):
        with torch.no_grad():
            out = enc(batch_4d)

    assert torch.isfinite(out).all(), "4-D padded output contains non-finite values"
    assert out.shape == (N_SPECTRA, 64)
    print(f"\n  4-D padding: output min={out.min().item():.4f}, max={out.max().item():.4f}")


# ---------------------------------------------------------------------------
# Test 5: Energy edge case — all-zero energy values
# ---------------------------------------------------------------------------


def test_all_zero_energy():
    """All spectra have energy=0 (has_energy=0) — must not produce NaN."""
    df = _make_synthetic_df(N_SPECTRA)
    # Override with all-zero energy
    df = df.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("collision_energy_NCE"))
    batch = _build_token_batch(df)

    # Verify has_energy is all zeros
    assert (batch.cls_cont[:, 4] == 0.0).all(), "Expected all has_energy=0"

    # Test all three modes
    for mode in ["always", "never", "when_available"]:
        _, out = _run_encoder_forward(batch, mode)
        print(f"\n  all-zero energy, mode={mode}: output min={out.min().item():.4f}, max={out.max().item():.4f}")


# ---------------------------------------------------------------------------
# Test 6: Non-finite guard in encoder
# ---------------------------------------------------------------------------


def test_encoder_non_finite_detection():
    """Encoder's _check_finite guard catches NaN/Inf in cls_cont."""
    df = _make_synthetic_df(N_SPECTRA)
    batch = _build_token_batch(df)

    config = _make_encoder_config("when_available")
    enc = SpectralTokenEncoder(
        config=config,
        norm_vec_formula_elements=torch.ones(FORMULA_LENGTH),
        max_dbe_val=torch.tensor(10.0),
        mask_logic="formula_dominance",
    )
    enc.eval()

    # Corrupt cls_cont with NaN
    bad_batch = TokenBatch(
        formula=batch.formula,
        cont=batch.cont,
        cls_cont=batch.cls_cont.clone(),
        offsets=batch.offsets,
        position_ids=batch.position_ids,
        lengths=batch.lengths,
        spectrum_id=batch.spectrum_id,
        y=None,
        possible_targets=None,
    )
    bad_batch.cls_cont[0, 0] = float("nan")

    with pytest.raises(RuntimeError, match="Non-finite tensor"):
        with torch.no_grad():
            enc(bad_batch)


# ---------------------------------------------------------------------------
# Main runner (for manual execution)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("=" * 70)
    print("Test 1: Builder produces 5-D cls_cont with has_energy")
    test_builder_produces_5d_with_has_energy_flag()

    print("\n" + "=" * 70)
    print("Test 2: pack_samples batch shapes")
    test_pack_samples_batch_shapes()

    print("\n" + "=" * 70)
    print("Test 3: Encoder forward - all energy modes")
    for m in ["always", "never", "when_available"]:
        test_encoder_forward_energy_mode(m)

    print("\n" + "=" * 70)
    print("Test 4: 4-D cls_cont backward-compatible padding")
    test_four_d_cls_cont_padding()

    print("\n" + "=" * 70)
    print("Test 5: All-zero energy")
    test_all_zero_energy()

    print("\n" + "=" * 70)
    print("Test 6: Non-finite detection")
    test_encoder_non_finite_detection()

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED")
