from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import entropy

from .logging_utils import log_function

####################################### Data preprocessing for training purposes ############################


@log_function
def prepare_spectral_library(spectral_library: pl.DataFrame) -> pl.DataFrame:
    """formats the spectral_library data for training purposes, fitting to amphetamines, so for pfas or other classes, this function should be adjusted- mostly the formula reduction function or the combination of halogens"""

    REQUIRED_INPUT_COLUMNS = [
        "precursor_mass",
        "clean_spectrum_formula_array",
        "clean_spectrum_intensity",
        "num_clean_peaks",
        "Collision_energy_NCE",
        "spectrum_id",
        "Ion_mode",
        "base_inchikey",
    ]
    missing = []
    for col in REQUIRED_INPUT_COLUMNS:
        if col not in spectral_library.columns:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("preparing spectral_library data")
    print(f"initially {spectral_library.height=} rows")
    spectral_library = _ensure_formula_array_dtypes(spectral_library)
    spectral_library = filter_metadata(spectral_library)
    spectral_library = filter_spectra(spectral_library)
    print(f"after filtering {spectral_library.height=} rows")
    if spectral_library.height == 0:
        raise ValueError(
            "spectral_library was filtered down to 0 rows. "
            "Check that the input parquet's columns (Ion_mode, Precursor_type, "
            "Instrument_type, Collision_energy_NCE, num_clean_peaks) match the "
            "filter expectations in filter_metadata() and filter_spectra()."
        )
    # we make our own labels!
    if "mol_label" in spectral_library.columns:
        spectral_library = spectral_library.drop("mol_label")
    spectral_library = spectral_library.with_columns(
        pl.col("base_inchikey").rle_id().alias("mol_label")
    )
    print(
        f'generated mol_label from base_inchikey, {spectral_library.unique(subset=["mol_label"]).height=} unique labels'
    )
    # else:
    #     print(f'mol_label already present, {spectral_library.unique(subset=["mol_label"]).height=} unique labels')

    spectral_library = spectral_library.filter(pl.col("mol_label").is_not_null())
    print(f"after removing missing mol_label, {spectral_library.height=} rows")
    spectral_library = compute_DBE(spectral_library)
    spectral_library = reduce_formula_and_combine_halogens(spectral_library)
    spectral_library = normalize_intensity(spectral_library)

    return spectral_library


@log_function
def _ensure_formula_array_dtypes(
    df: pl.LazyFrame | pl.DataFrame,
) -> pl.LazyFrame | pl.DataFrame:
    """
    Cast formula array columns to the numeric dtypes expected by downstream code.

    Source parquet files occasionally load Formula_array as ``array[null, 12]``,
    which breaks array reductions such as ``arr.sum()``. Casting to the expected
    numeric dtype makes preprocessing robust to that upstream schema quirk.
    """
    if "Formula_array" in df.columns:
        df = df.with_columns(
            pl.col("Formula_array").cast(pl.Array(pl.Int32, 12)).alias("Formula_array")
        )
    if "clean_spectrum_formula_array" in df.columns:
        df = df.with_columns(
            pl.col("clean_spectrum_formula_array")
            .cast(pl.List(pl.Array(pl.Int64, 12)))
            .alias("clean_spectrum_formula_array")
        )
    return df


def prepare_chromatogram(chromatogram: pl.DataFrame) -> pl.DataFrame:

    needed_columns = [
        "precursor_mass",  # used to filter by mass and later as graph/mass feature
        "Formula_array",  # molecular formula vector for parent molecule
        "clean_spectrum_formula_array",  # list of fragment formula vectors
        "clean_spectrum_intensity",  # list of fragment intensities (normalized later)
        "num_clean_peaks",  # number of fragments (can be derived but validated here)
        # acquisition / metadata
        "Collision_energy_NCE",  # collision energy used (node feature)
        "spectrum_id",  # unique id used to join/track spectra
    ]
    # now we make sure they are all present
    missing = []
    for col in needed_columns:
        if col not in chromatogram.columns:
            missing.append(col)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    chromatogram = _ensure_formula_array_dtypes(chromatogram)
    chromatogram = filter_spectra(chromatogram)
    chromatogram = compute_DBE(
        chromatogram
    )  # keep this before the formula reduction, as it depends on the element positions
    chromatogram = reduce_formula_and_combine_halogens(chromatogram)
    chromatogram = normalize_intensity(chromatogram)
    return chromatogram


@log_function
def apply_bounds_filter(df: pl.DataFrame, bounds: dict) -> pl.DataFrame:
    """
    Adds boolean columns per class indicating if the spectrum passed the class's bounds.
    Does NOT filter out rows.
    """
    if not bounds:
        return df

    # If global is present, we just treat it as a class named 'global' for the sake of logic
    # though usually we have actual class names

    for class_name, cbounds in bounds.items():
        if not cbounds:
            df = df.with_columns(pl.lit(True).alias(f"pass_bounds_{class_name}"))
            continue

        min_f, max_f = cbounds.get("min_formula"), cbounds.get("max_formula")
        min_d, max_d = cbounds.get("min_dbe"), cbounds.get("max_dbe")
        max_m = cbounds.get("max_mass")

        cond = pl.lit(True)
        if min_f is not None and max_f is not None:
            cond = cond & pl.col("Formula_array").map_batches(
                lambda arr: is_in_bounds(arr, min_f, max_f), return_dtype=pl.Boolean
            )
        if min_d is not None and max_d is not None:
            cond = cond & pl.col("DBE").is_between(min_d, max_d)
        if max_m is not None:
            cond = cond & (pl.col("precursor_mass") <= max_m)

        df = df.with_columns(cond.alias(f"pass_bounds_{class_name}"))

    return df


def is_in_bounds(formula_arrays, min_arr, max_arr):
    is_in_bounds = np.empty(len(formula_arrays), dtype=bool)
    formula_arrays = np.array(formula_arrays)
    for i in range(len(formula_arrays)):
        if np.all(np.greater_equal(formula_arrays[i], min_arr)) and np.all(
            np.greater_equal(max_arr, formula_arrays[i])
        ):
            is_in_bounds[i] = True
        else:
            is_in_bounds[i] = False
    return is_in_bounds


@log_function
def filter_metadata(spectral_library: pl.DataFrame) -> pl.DataFrame:
    """
    Filter metadata based on instrument type, collision energy, and precursor type.
    Filters by appropriate precursor type based on Ion_mode:
    - Ion_mode='P' -> [M+H]+ (protonated)
    - Ion_mode='N' -> [M-H]- (deprotonated)
    """
    # Determine which precursor types to allow based on Ion_mode in the data
    # Data is already filtered by Ion_mode before this function is called
    ion_mode = spectral_library["Ion_mode"].unique().to_list()

    # Build precursor type filter
    if len(ion_mode) == 1:
        if ion_mode[0] == "P":
            # Positive mode: allow protonated adducts
            precursor_filter = pl.col("Precursor_type").is_in(
                ["[M+H]+", "[M+Na]+", "[M+K]+"]
            )
        elif ion_mode[0] == "N":
            # Negative mode: allow deprotonated adducts
            precursor_filter = pl.col("Precursor_type").is_in(
                ["[M-H]-", "[M+Cl]-", "[M+formate]-"]
            )
        else:
            # Unknown mode, be permissive but exclude obvious mismatches
            precursor_filter = pl.col("Precursor_type").is_not_null()
    else:
        # Multiple ion modes present (shouldn't happen after ion mode filtering)
        # Allow all common adducts
        precursor_filter = pl.col("Precursor_type").is_in(
            ["[M+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M+Cl]-"]
        )

    instrument_filter = (
        pl.col("Instrument_type").eq("HCD")
        | pl.col("Instrument_type").str.contains("FT")
    )
    if "is_TOF" in spectral_library.columns:
        instrument_filter = instrument_filter | pl.col("is_TOF")

    condition_counts = {
        "Collision_energy_NCE not null": spectral_library.filter(
            pl.col("Collision_energy_NCE").is_not_null()
        ).height,
        "num_clean_peaks >= 3": spectral_library.filter(
            pl.col("num_clean_peaks").ge(3)
        ).height,
        "instrument_filter": spectral_library.filter(instrument_filter).height,
        "Precursor_type matches ion mode": spectral_library.filter(
            precursor_filter
        ).height,
        "all metadata filters combined": spectral_library.filter(
            pl.col("Collision_energy_NCE").is_not_null(),
            pl.col("num_clean_peaks").ge(3),
            instrument_filter,
            precursor_filter,
        ).height,
    }
    print(f"[filter_metadata] per-condition counts: {condition_counts}")

    spectral_library = spectral_library.filter(
        pl.col("Collision_energy_NCE").is_not_null(),
        pl.col("num_clean_peaks").ge(
            3
        ),  # this ensures that there is the minimal information needed, maybe
        instrument_filter,
        precursor_filter,
    )
    return spectral_library


@log_function
def filter_spectra(spectral_library: pl.DataFrame) -> pl.DataFrame:
    """
    Filter spectra based on mass and element composition.
    Formula_array elements (12 total): H(0), C(1), N(2), O(3), F(4), Na(5), P(6), S(7), Cl(8), K(9), Br(10), I(11)
    Filters out: B(not present), Na(5), Si(not present), K(9), As(not present)
    """
    spectral_library = spectral_library.filter(
        pl.col("precursor_mass").cast(dtype=pl.Float64).le(900.0),
        # Filter out unwanted elements based on new 12-element formula array
        pl.col("Formula_array").arr.get(5).eq(0)  # Na (index 5)
        & pl.col("Formula_array").arr.get(9).eq(0),  # K (index 9)
        # Note: B, Si, As are not in the new element list, so no filtering needed for them
    )
    return spectral_library


@log_function
def reduce_formula_and_combine_halogens(
    spectral_library: pl.LazyFrame | pl.DataFrame,
) -> pl.LazyFrame | pl.DataFrame:
    """
    Combines all halogens into one element and reduces formula arrays.

    Original Formula_array elements (12 total):
        H(0), C(1), N(2), O(3), F(4), Na(5), P(6), S(7), Cl(8), K(9), Br(10), I(11)

    Filter out: Na(5), K(9) - as requested by user
    Combine halogens: F(4) + Cl(8) + Br(10) + I(11) -> Halogen_sum
    Keep: H(0), C(1), N(2), O(3), P(6), S(7), Halogen_sum

    Result: 7-element array [H, C, N, O, P, S, Halogen_sum]
    """
    # Filter out rows containing Na(5) or K(9) as requested
    spectral_library = spectral_library.filter(
        pl.col("Formula_array").arr.get(5).eq(0)  # Na (index 5)
        & pl.col("Formula_array").arr.get(9).eq(0)  # K (index 9)
    )

    # Reduce precursor Formula_array: gather and combine halogens, keep main elements
    # H(0), C(1), N(2), O(3), P(6), S(7) are the non-halogens we want to keep
    spectral_library = spectral_library.with_columns(
        # Combine halogens: F(4), Cl(8), Br(10), I(11)
        # Sum directly over the gathered list instead of materialising a 4-element
        # array; this avoids Polars' ``arr.sum()`` limitation on ``array[null, 4]``.
        pl.col("Formula_array")
        .arr.to_list()
        .list.gather([4, 8, 10, 11])
        .list.sum()
        .alias("Halogen_sum"),
        # Keep non-halogens: H(0), C(1), N(2), O(3), P(6), S(7)
        pl.col("Formula_array")
        .arr.to_list()
        .list.gather([0, 1, 2, 3, 6, 7])
        .alias("non_halogens"),
    )

    # Concatenate to create new 7-element array: [H, C, N, O, P, S, Halogen_sum]
    spectral_library = spectral_library.with_columns(
        pl.col("non_halogens")
        .list.concat(pl.col("Halogen_sum"))
        .list.to_array(width=7)
        .alias("new_formula_array")
    )

    spectral_library = spectral_library.drop(
        "Formula_array", "Halogen_sum", "non_halogens"
    )
    spectral_library = spectral_library.with_columns(
        pl.col("new_formula_array").alias("Formula_array")
    )
    spectral_library = spectral_library.drop("new_formula_array")

    # Process fragment formula arrays (clean_spectrum_formula_array)
    # Each element in clean_spectrum_formula_array is itself a formula array
    spectral_library = spectral_library.with_columns(
        # For each fragment, combine halogens: F(4) + Cl(8) + Br(10) + I(11)
        pl.col("clean_spectrum_formula_array")
        .list.eval(
            pl.element()
            .arr.to_list()
            .list.gather([4, 8, 10, 11])
            .list.sum()
            .cast(pl.List(pl.Int64))
        )
        .alias("Halogen_sum"),
        # Keep non-halogens: H(0), C(1), N(2), O(3), P(6), S(7)
        pl.col("clean_spectrum_formula_array")
        .list.eval(pl.element().arr.to_list().list.gather([0, 1, 2, 3, 6, 7]))
        .alias("non_halogens"),
    )

    # Create the reduced fragment arrays by concatenating
    spectral_library2 = spectral_library.select(
        ["spectrum_id", "non_halogens", "Halogen_sum"]
    )
    spectral_library2 = (
        spectral_library2.explode("non_halogens", "Halogen_sum")
        .with_columns(
            new_clean_spectrum_formula_array=pl.concat_list(
                [pl.col("non_halogens"), pl.col("Halogen_sum")]
            )
        )
        .group_by("spectrum_id")
        .agg(
            pl.col("new_clean_spectrum_formula_array")
            .list.to_array(width=7)
            .alias("new_clean_spectrum_formula_array")
        )
    )

    spectral_library = spectral_library.join(
        spectral_library2, on="spectrum_id", how="inner"
    ).drop("non_halogens", "Halogen_sum", "clean_spectrum_formula_array")
    spectral_library = spectral_library.with_columns(
        pl.col("new_clean_spectrum_formula_array").alias("clean_spectrum_formula_array")
    )
    spectral_library = spectral_library.drop("new_clean_spectrum_formula_array")
    return spectral_library


@log_function
def compute_DBE(spectral_library: pl.DataFrame) -> pl.DataFrame:
    """
    Computes the double bond equivalent for each molecule and each fragment.
    Uses the original 12-element formula array before reduction.

    Original Formula_array elements: H(0), C(1), N(2), O(3), F(4), Na(5), P(6), S(7), Cl(8), K(9), Br(10), I(11)

    DBE formula: C + 1 - H/2 + N/2 + P/2 - X/2
    Where X = F + Cl + Br + I (total halogens)
    """
    spectral_library = spectral_library.with_columns(
        pl.col("clean_spectrum_formula_array")
        .list.eval(
            pl.element().arr.get(1)  # C (index 1)
            + pl.lit(1)
            + pl.element().arr.get(0) * pl.lit(-0.5)  # H (index 0)
            + pl.element().arr.get(2) * pl.lit(0.5)  # N (index 2)
            + pl.element().arr.get(6) * pl.lit(0.5)  # P (index 6)
            + pl.element().arr.get(4) * pl.lit(-0.5)  # F (index 4)
            + pl.element().arr.get(8) * pl.lit(-0.5)  # Cl (index 8)
            + pl.element().arr.get(10) * pl.lit(-0.5)  # Br (index 10)
            + pl.element().arr.get(11) * pl.lit(-0.5)  # I (index 11)
        )
        .alias("spectrum_DBE"),
    )
    spectral_library = spectral_library.with_columns(
        DBE=(
            pl.col("Formula_array").arr.get(1)  # C (index 1)
            + pl.lit(1)
            + pl.col("Formula_array").arr.get(0) * pl.lit(-0.5)  # H (index 0)
            + pl.col("Formula_array").arr.get(2) * pl.lit(0.5)  # N (index 2)
            + pl.col("Formula_array").arr.get(6) * pl.lit(0.5)  # P (index 6)
            + pl.col("Formula_array").arr.get(4) * pl.lit(-0.5)  # F (index 4)
            + pl.col("Formula_array").arr.get(8) * pl.lit(-0.5)  # Cl (index 8)
            + pl.col("Formula_array").arr.get(10) * pl.lit(-0.5)  # Br (index 10)
            + pl.col("Formula_array").arr.get(11) * pl.lit(-0.5)  # I (index 11)
        )
    )
    return spectral_library


@log_function
def normalize_intensity(spectral_library: pl.DataFrame) -> pl.DataFrame:
    """normalizes the intensity of the spectra"""
    spectral_library = spectral_library.with_columns(
        clean_spectrum_intensity=pl.col("clean_spectrum_intensity").truediv(
            pl.col("clean_spectrum_intensity").list.max()
        )
    )
    return spectral_library


def add_spectrum_entropy(spectral_library: pl.DataFrame) -> pl.DataFrame:
    spectral_library = spectral_library.with_columns(
        spectrum_entropy=pl.col("clean_spectrum_intensity")
        .map_elements(function=entropy, return_dtype=pl.Float64)
        .alias("spectrum_entropy")
    )
    return spectral_library
