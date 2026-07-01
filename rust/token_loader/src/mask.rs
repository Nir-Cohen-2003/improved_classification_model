use pyo3::exceptions::PyValueError;
use pyo3::PyResult;

/// Supported mask-logic names.
pub const SUPPORTED_MASK_LOGICS: &[&str] = &[
    "formula_dominance",
    "anti_directed_tree",
    "all_to_all",
    "none",
];

/// Build the (L, L) uint8 storage mask for a single spectrum.
///
/// The output is returned as a flat `Vec<u8>` of length `L * L` in row-major
/// order. `None` is returned when `store_mask` is false or `mask_logic` is
/// `"none"`, matching the Python convention that no mask bytes are stored.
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
             Expected one of: formula_dominance, anti_directed_tree, all_to_all, none."
        )));
    }

    let mut mask = vec![0u8; l * l];

    if mask_logic == "all_to_all" {
        mask.fill(1);
        return Ok(Some(mask));
    }

    for i in 0..l {
        let fi = &formula[i * formula_length..(i + 1) * formula_length];
        for j in 0..l {
            let fj = &formula[j * formula_length..(j + 1) * formula_length];
            let all_pos = fi.iter().zip(fj.iter()).all(|(a, b)| a >= b);
            let allowed = if mask_logic == "formula_dominance" {
                let all_neg = fi.iter().zip(fj.iter()).all(|(a, b)| a <= b);
                all_pos || all_neg
            } else {
                // anti_directed_tree
                all_pos
            };
            if allowed {
                mask[i * l + j] = 1;
            }
        }
    }

    Ok(Some(mask))
}
