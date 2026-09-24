"""Shared heavy-atom counting for 12-element molecular formulas and SMILES."""

from __future__ import annotations

import polars as pl
from parallel_rdkit.mol import smiles_to_formula

def heavy_atom_counts_from_smiles(smiles_series: pl.Series) -> pl.Series:
    """Count non-H atoms once per distinct SMILES and restore input alignment."""
    values = smiles_series.to_list()
    if not values:
        return pl.Series("canonical_heavy_atoms", [], dtype=pl.Int64)
    if any(value is None for value in values):
        bad = [value for value in values if value is None]
        raise ValueError(f"Cannot count heavy atoms for null SMILES: {bad[:5]!r}.")
    unique = list(dict.fromkeys(values))
    formulas = smiles_to_formula(pl.Series("smiles", unique))
    if len(formulas) != len(unique):
        raise ValueError(f"SMILES formula cardinality mismatch: {len(unique)} inputs, {len(formulas)} formulas.")
    counts: dict[str, int] = {}
    for smiles, formula in zip(unique, formulas.to_list()):
        if formula is None or len(formula) != 12:
            raise ValueError(f"Invalid 12-element formula for SMILES {smiles!r}: {formula!r}.")
        try:
            integer_counts = [int(atom_count) for atom_count in formula]
            if any(float(atom_count) != converted or converted < 0 for atom_count, converted in zip(formula, integer_counts)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid formula counts for SMILES {smiles!r}: {formula!r}; expected nonnegative integers.") from exc
        counts[smiles] = sum(integer_counts) - integer_counts[0]
    return pl.Series("canonical_heavy_atoms", [counts[value] for value in values], dtype=pl.Int64)
