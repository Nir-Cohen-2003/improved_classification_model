"""Canonical precursor-m/z primitives used by class-mass masking.

Each molecule receives the minimum finite, positive ``precursor_mz`` across
all of its spectra.  The resulting ``canonical_mass`` is broadcast to every
row so splitting, annotations, and target masks use one consistent value.
"""

from __future__ import annotations

import polars as pl


# Changing this policy invalidates universal labels and all derived target caches.
CANONICAL_MASS_POLICY_VERSION = "canonical-precursor-mz-v1"


def _validate_precursor_mz(df: pl.DataFrame, *, context: str) -> None:
    if "precursor_mz" not in df.columns:
        raise ValueError(
            f"{context} requires precursor_mz; available columns={df.columns}."
        )
    dtype = df.schema["precursor_mz"]
    if dtype == pl.Boolean or (dtype != pl.Null and not dtype.is_numeric()):
        raise ValueError(
            f"{context} precursor_mz has invalid dtype={dtype}; expected a finite, "
            f"positive numeric value. available columns={df.columns}."
        )
    valid = (
        pl.col("precursor_mz").is_not_null()
        & pl.col("precursor_mz").cast(pl.Float64).is_finite()
        & (pl.col("precursor_mz") > 0)
    )
    invalid = df.filter(~pl.coalesce([valid, pl.lit(False)]))
    if invalid.height:
        sample_columns = [
            column
            for column in ("mol_label", "spectrum_id", "precursor_mz")
            if column in df.columns
        ]
        raise ValueError(
            f"{context} precursor_mz must be finite and positive; "
            f"invalid_rows={invalid.height}, sample="
            f"{invalid.select(sample_columns).head(5).to_dicts()}."
        )


def canonical_mass_map(df: pl.DataFrame) -> pl.DataFrame:
    """Return one minimum precursor-m/z ``canonical_mass`` per molecule."""
    required = {"mol_label", "precursor_mz"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"Cannot construct canonical masses: missing columns={missing}; "
            f"available columns={df.columns}."
        )
    if df.height == 0:
        return pl.DataFrame(
            {
                "mol_label": pl.Series([], dtype=df.schema["mol_label"]),
                "canonical_mass": pl.Series([], dtype=pl.Float64),
            }
        )
    null_labels = df.filter(pl.col("mol_label").is_null())
    if null_labels.height:
        raise ValueError(
            "Cannot construct canonical masses: mol_label contains null; "
            f"sample={null_labels.select(["mol_label", "precursor_mz"]).head(5).to_dicts()}."
        )
    _validate_precursor_mz(df, context="Cannot construct canonical masses:")
    return (
        df.with_columns(pl.col("precursor_mz").cast(pl.Float64).alias("_precursor_mz"))
        .group_by("mol_label")
        .agg(pl.col("_precursor_mz").min().alias("canonical_mass"))
        .select("mol_label", "canonical_mass")
    )


def add_canonical_mass(df: pl.DataFrame) -> pl.DataFrame:
    """Broadcast minimum precursor m/z to every input row."""
    masses = canonical_mass_map(df)
    result = df.drop("canonical_mass") if "canonical_mass" in df.columns else df
    result = result.join(masses, on="mol_label", how="left")
    if result.height != df.height:
        raise ValueError(
            f"Canonical mass join changed row count from {df.height} to {result.height}; "
            "mol_label must identify a molecule consistently."
        )
    return result


build_canonical_mass_map = canonical_mass_map


def validate_persisted_canonical_mass(
    df: pl.DataFrame, *, context: str = "Persisted canonical_mass"
) -> None:
    """Reject invalid cached canonical values and verify precursor_mz availability."""
    if "canonical_mass" not in df.columns:
        raise ValueError(
            f"{context} is missing canonical_mass; available columns={df.columns}."
        )
    _validate_precursor_mz(df, context=context)
    dtype = df.schema["canonical_mass"]
    if dtype == pl.Boolean or not dtype.is_numeric():
        raise ValueError(
            f"{context} has invalid canonical_mass dtype={dtype}; expected a finite, "
            f"positive numeric value. sample={df.select(['mol_label', 'canonical_mass']).head(5).to_dicts()}."
        )
    valid = (
        pl.col("canonical_mass").is_not_null()
        & pl.col("canonical_mass").cast(pl.Float64).is_finite()
        & (pl.col("canonical_mass") > 0)
    )
    invalid = df.filter(~pl.coalesce([valid, pl.lit(False)]))
    if invalid.height:
        raise ValueError(
            f"{context} contains null, non-finite, or non-positive values; "
            f"invalid_rows={invalid.height}, sample="
            f"{invalid.select(['mol_label', 'canonical_mass']).head(5).to_dicts()}."
        )
    inconsistent = (
        df.group_by("mol_label", maintain_order=True)
        .agg(pl.col("canonical_mass").n_unique().alias("_mass_count"))
        .filter(pl.col("_mass_count") > 1)
    )
    if inconsistent.height:
        raise ValueError(
            f"{context} has multiple canonical_mass values per mol_label; "
            f"sample={inconsistent.head(5).to_dicts()}."
        )


def validate_canonical_mass_column(df: pl.DataFrame) -> None:
    """Assert broadcast canonical mass equals minimum precursor m/z."""
    validate_persisted_canonical_mass(df)
    expected = add_canonical_mass(df).select(["mol_label", "canonical_mass"]).unique(
        "mol_label", maintain_order=True
    )
    actual = df.select(["mol_label", "canonical_mass"]).unique(
        "mol_label", maintain_order=True
    )
    mismatches = actual.join(expected, on="mol_label", suffix="_expected").filter(
        ~pl.col("canonical_mass").eq_missing(pl.col("canonical_mass_expected"))
    )
    if mismatches.height:
        raise ValueError(
            "canonical_mass does not equal the minimum precursor_mz for its molecule; "
            f"sample mismatches={mismatches.head(5).to_dicts()}."
        )
