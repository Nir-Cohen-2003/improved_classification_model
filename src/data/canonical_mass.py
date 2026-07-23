"""Canonical neutral exact-mass primitives used by class-mass masking.

This module deliberately has no dependency on annotation, splitting, or cache
modules.  A molecule's mass is the minimum valid source ``exact_mass`` across
all of its rows; precursor m/z is never used.
"""

from __future__ import annotations

import math
import polars as pl



def _validated_mass(label: object, value: object) -> float:
    if value is None:
        raise ValueError(
            f"mol_label={label!r} has null exact_mass; every source row must provide "
            "a finite, positive neutral exact_mass."
        )
    if isinstance(value, bool):
        raise ValueError(
            f"mol_label={label!r} has non-numeric exact_mass={value!r}; "
            "expected a finite positive number."
        )
    try:
        mass = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"mol_label={label!r} has non-numeric exact_mass={value!r}; "
            "expected a finite positive number."
        ) from exc
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(
            f"mol_label={label!r} has invalid exact_mass={value!r}; "
            "expected a finite positive number."
        )
    return mass


def canonical_mass_map(df: pl.DataFrame) -> pl.DataFrame:
    """Return one ``(mol_label, canonical_mass)`` row per molecule.

    Null masses are rejected rather than silently allowing a SMARTS positive to
    pass through unmasked.  Validation is performed before aggregation so a
    shadowed invalid row cannot evade the policy.
    """
    required = {"mol_label", "exact_mass"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"Cannot construct canonical masses: missing columns={missing}; "
            f"available columns={df.columns}."
        )
    if df.height == 0:
        return pl.DataFrame(
            {"mol_label": pl.Series([], dtype=df.schema["mol_label"]),
             "canonical_mass": pl.Series([], dtype=pl.Float64)}
        )

    rows: list[tuple[object, float]] = []
    for label, value in zip(df["mol_label"].to_list(), df["exact_mass"].to_list()):
        if label is None:
            raise ValueError(
                "Cannot construct canonical masses: mol_label contains null; "
                f"offending row exact_mass={value!r}."
            )
        rows.append((label, _validated_mass(label, value)))

    minima: dict[object, float] = {}
    for label, mass in rows:
        previous = minima.get(label)
        if previous is None or mass < previous:
            minima[label] = mass
    return pl.DataFrame(
        {"mol_label": list(minima.keys()), "canonical_mass": list(minima.values())},
        schema={"mol_label": df.schema["mol_label"], "canonical_mass": pl.Float64},
    )


def add_canonical_mass(df: pl.DataFrame) -> pl.DataFrame:
    """Broadcast the source-derived canonical mass to every input row."""
    masses = canonical_mass_map(df)
    result = df.drop("canonical_mass") if "canonical_mass" in df.columns else df
    result = result.join(masses, on="mol_label", how="left")
    if result.height != df.height:
        raise ValueError(
            f"Canonical mass join changed row count from {df.height} to {result.height}; "
            "mol_label must identify a molecule consistently."
        )
    null_rows = result.filter(pl.col("canonical_mass").is_null())
    if null_rows.height:
        labels = null_rows["mol_label"].unique().to_list()
        raise ValueError(
            f"Canonical mass join produced null masses for mol_labels={labels!r}; "
            "source exact_mass validation was incomplete."
        )
    return result


build_canonical_mass_map = canonical_mass_map


def validate_canonical_mass_column(df: pl.DataFrame) -> None:
    """Assert an existing broadcast column equals source-derived minima."""
    if "canonical_mass" not in df.columns:
        raise ValueError(
            "Expected canonical_mass column before class masking; "
            f"available columns={df.columns}."
        )
    expected = add_canonical_mass(df).select(["mol_label", "canonical_mass"])
    actual = df.select(["mol_label", "canonical_mass"])
    mismatches = actual.join(expected, on="mol_label", suffix="_expected").filter(
        pl.col("canonical_mass") != pl.col("canonical_mass_expected")
    )
    if mismatches.height:
        raise ValueError(
            "canonical_mass does not equal the source-derived minimum exact_mass; "
            f"sample mismatches={mismatches.head(5).to_dicts()}."
        )
