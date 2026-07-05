use pyo3::exceptions::PyValueError;
use pyo3::PyResult;

/// Supported mask-logic names.
pub const SUPPORTED_MASK_LOGICS: &[&str] = &["formula_dominance", "none"];

/// Build the (L, L) uint8 storage mask for a single spectrum.
///
/// The output is returned as a flat `Vec<u8>` of length `L * L` in row-major
/// order. `None` is returned when `mask_logic` is `"none"`.
pub fn build_pairwise_mask(
    formula: &[i64],
    formula_length: usize,
    mask_logic: &str,
    store_mask: bool,
) -> PyResult<Option<Vec<u8>>> {
    if !store_mask || mask_logic == "none" {
        return Ok(None);
    }

    let l = formula.len() / formula_length;
    if l == 0 {
        return Ok(None);
    }

    if !SUPPORTED_MASK_LOGICS.contains(&mask_logic) {
        return Err(PyValueError::new_err(format!(
            "Unsupported mask_logic for storage mask: '{mask_logic}'. \
             Expected one of: formula_dominance, none."
        )));
    }

    let mut mask = vec![0u8; l * l];

    for i in 0..l {
        let fi = &formula[i * formula_length..(i + 1) * formula_length];
        for j in 0..l {
            let fj = &formula[j * formula_length..(j + 1) * formula_length];
            let all_pos = fi.iter().zip(fj.iter()).all(|(a, b)| a >= b);
            let all_neg = fi.iter().zip(fj.iter()).all(|(a, b)| a <= b);
            let allowed = all_pos || all_neg;
            if allowed {
                mask[i * l + j] = 1;
            }
        }
    }

    Ok(Some(mask))
}
