use polars::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;

pub const MAGIC: &[u8] = b"GTTK";
pub const VERSION: u8 = 2;
pub const HEADER_SIZE: usize = 26;
pub const HEADER_SIZE_V2: usize = 27;

/// Return the on-disk header size for a given record version.
/// v1 records use 26 bytes; v2+ records use 27 bytes.
pub fn header_size_for_version(version: u8) -> usize {
    if version >= 2 {
        HEADER_SIZE_V2
    } else {
        HEADER_SIZE
    }
}

/// Required columns for token construction.
///
/// `mol_label` is required only when `inference` is `false`.
pub const BASE_REQUIRED_COLUMNS: &[&str] = &[
    "precursor_mz",
    "precursor_formula_array",
    "cleaned_fragment_formulas",
    "cleaned_normalized_intensity",
    "spectrum_DBE",
    "collision_energy_NCE",
    "ion_mode",
    "spectrum_id",
];

pub const INFERENCE_ONLY_OPTIONAL: &[&str] = &["mol_label"];

/// Validate that `df` contains all required columns.
///
/// If `inference` is `true`, `mol_label` is allowed to be missing. The error
/// message lists missing columns alongside all present columns for fast
/// debugging.
pub fn validate_required_columns(df: &DataFrame, inference: bool) -> PyResult<()> {
    let present = df.get_column_names();
    let present_set: std::collections::HashSet<&str> = present.iter().map(|s| s.as_str()).collect();

    let mut missing: Vec<&str> = BASE_REQUIRED_COLUMNS
        .iter()
        .copied()
        .filter(|col| !present_set.contains(col))
        .collect();

    if !inference {
        for col in INFERENCE_ONLY_OPTIONAL {
            if !present_set.contains(col) {
                missing.push(col);
            }
        }
    }

    if !missing.is_empty() {
        return Err(PyValueError::new_err(format!(
            "Missing required columns in dataframe: {missing:?}. \
             Present columns: {present:?}. (Did you call prepare_spectral_library() on the input?)"
        )));
    }

    Ok(())
}

/// Validate that a row's fragment lists have consistent lengths.
pub fn validate_fragment_lengths(
    sid: i64,
    formula_len: usize,
    dbe_len: usize,
    intensity_len: usize,
) -> PyResult<()> {
    if dbe_len != formula_len {
        return Err(PyValueError::new_err(format!(
            "Fragment-list length mismatch for spectrum_id={sid}: \
             cleaned_fragment_formulas has L={formula_len} entries but \
             spectrum_DBE has {dbe_len} entries. Expected these per-spectrum lists to have the same length."
        )));
    }
    if intensity_len != formula_len {
        return Err(PyValueError::new_err(format!(
            "Fragment-list length mismatch for spectrum_id={sid}: \
             cleaned_fragment_formulas has L={formula_len} entries but \
             cleaned_normalized_intensity has {intensity_len} entries. Expected these per-spectrum lists to have the same length."
        )));
    }
    Ok(())
}

/// Validate that the precursor formula has the expected length.
pub fn validate_precursor_formula_length(
    sid: i64,
    actual: usize,
    expected: usize,
) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "Precursor formula length mismatch for spectrum_id={sid}: \
             expected {expected} elements but got {actual} from precursor_formula_array. \
             Make sure prepare_spectral_library() reduced the formula to the same formula_length as data_config.formula_length."
        )));
    }
    Ok(())
}
