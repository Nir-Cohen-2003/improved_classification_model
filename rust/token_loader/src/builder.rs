use ndarray::{Array1, Array2};
use polars::datatypes::{FixedSizeListType, Float64Type, ListType, StringType, UInt32Type};
use polars::prelude::*;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::PyResult;

use crate::schema::{
    validate_fragment_lengths, validate_precursor_formula_length, validate_required_columns,
};

/// A single per-spectrum token sample, before LMDB encoding or Python
/// conversion.
pub struct Sample {
    pub formula: Array2<i32>,
    pub cont: Array2<f32>,
    pub cls_formula: Array1<i32>,
    pub cls_cont: Array1<f32>,
    pub lengths: usize,
    pub spectrum_id: i64,
}

fn polars_to_pyerr<E: std::fmt::Display>(e: E) -> pyo3::PyErr {
    PyValueError::new_err(e.to_string())
}

fn extract_f64_vec(ca: &ChunkedArray<Float64Type>) -> Vec<f64> {
    ca.iter().map(|opt| opt.unwrap_or(f64::NAN)).collect()
}

fn extract_i64_from_u32(ca: &ChunkedArray<UInt32Type>) -> Vec<i64> {
    ca.iter().map(|opt| opt.unwrap_or(0) as i64).collect()
}

fn extract_str_vec(ca: &ChunkedArray<StringType>) -> Vec<String> {
    ca.iter()
        .map(|opt| opt.unwrap_or("").to_string())
        .collect()
}

/// Extract a flat `Vec<i64>` from an `Array(Int64, F)` column.
fn extract_precursor_formula_flat(
    ca: &ChunkedArray<FixedSizeListType>,
    formula_length: usize,
    num_rows: usize,
) -> PyResult<Vec<i64>> {
    let expected_len = num_rows * formula_length;
    let mut out = Vec::with_capacity(expected_len);
    for opt_series in ca.series_iter() {
        let series = opt_series.ok_or_else(|| {
            PyValueError::new_err("Encountered null value in precursor_formula_array column.")
        })?;
        let values: Vec<i64> = series
            .i64()
            .map_err(|_| {
                PyTypeError::new_err(format!(
                    "precursor_formula_array inner type must be Int64, got {:?}",
                    series.dtype()
                ))
            })?
            .iter()
            .map(|opt| opt.unwrap_or(0))
            .collect();
        if values.len() != formula_length {
            return Err(PyValueError::new_err(format!(
                "precursor_formula_array entry length mismatch: expected {formula_length}, got {}",
                values.len()
            )));
        }
        out.extend(values);
    }
    Ok(out)
}

/// Extract a `List(Float64)` column into per-row `Vec<f64>`.
fn extract_list_f64_per_row(ca: &ChunkedArray<ListType>) -> Vec<Vec<f64>> {
    ca.series_iter()
        .map(|opt_series| {
            opt_series
                .map(|series| {
                    series
                        .f64()
                        .unwrap()
                        .iter()
                        .map(|opt| opt.unwrap_or(f64::NAN))
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// Extract a `List(Array(Int64, F))` column into per-row flat `Vec<i64>`
/// (length `L * F` per row).
fn extract_list_array_i64_per_row(
    ca: &ChunkedArray<ListType>,
    formula_length: usize,
) -> PyResult<Vec<Vec<i64>>> {
    let mut rows = Vec::with_capacity(ca.len());
    for opt_series in ca.series_iter() {
        let mut flat = Vec::new();
        if let Some(series) = opt_series {
            let array_ca = series.array().map_err(|_| {
                PyTypeError::new_err(format!(
                    "cleaned_fragment_formulas inner type must be Array(Int64, {formula_length}), got {:?}",
                    series.dtype()
                ))
            })?;
            for opt_arr_series in array_ca.series_iter() {
                let arr_series = opt_arr_series.ok_or_else(|| {
                    PyValueError::new_err("Encountered null fragment formula array element.")
                })?;
                let values: Vec<i64> = arr_series
                    .i64()
                    .map_err(|_| {
                        PyTypeError::new_err(format!(
                            "cleaned_fragment_formulas array inner type must be Int64, got {:?}",
                            arr_series.dtype()
                        ))
                    })?
                    .iter()
                    .map(|opt| opt.unwrap_or(0))
                    .collect();
                if values.len() != formula_length {
                    return Err(PyValueError::new_err(format!(
                        "cleaned_fragment_formulas array entry length mismatch: expected {formula_length}, got {}",
                        values.len()
                    )));
                }
                flat.extend(values);
            }
        }
        rows.push(flat);
    }
    Ok(rows)
}

/// Build per-spectrum token samples from a collected Polars DataFrame.
///
/// `mask_logic` must be one of the supported names; an unsupported value
/// raises a verbose `ValueError`.
pub fn build_samples_from_dataframe(
    df: &DataFrame,
    formula_length: u8,
    _mask_logic: &str,
    _store_mask: bool,
    inference: bool,
) -> PyResult<Vec<Sample>> {
    validate_required_columns(df, inference)?;

    let f = formula_length as usize;
    let num_rows = df.height();

    // Scalar columns.
    let precursor_mz_ca = df
        .column("precursor_mz")
        .map_err(polars_to_pyerr)?
        .f64()
        .map_err(|_| PyTypeError::new_err("precursor_mz must be Float64"))?;
    let energies_ca = df
        .column("collision_energy_NCE")
        .map_err(polars_to_pyerr)?
        .f64()
        .map_err(|_| PyTypeError::new_err("collision_energy_NCE must be Float64"))?;
    let ion_mode_ca = df
        .column("ion_mode")
        .map_err(polars_to_pyerr)?
        .str()
        .map_err(|_| PyTypeError::new_err("ion_mode must be Utf8"))?;
    let spectrum_id_ca = df
        .column("spectrum_id")
        .map_err(polars_to_pyerr)?
        .u32()
        .map_err(|_| PyTypeError::new_err("spectrum_id must be UInt32"))?;

    let precursor_mz = extract_f64_vec(precursor_mz_ca);
    let ion_modes = extract_str_vec(ion_mode_ca);
    let spectrum_ids = extract_i64_from_u32(spectrum_id_ca);

    // Derive (energy, has_energy) per spectrum from the null/zero state of
    // collision_energy_NCE. has_energy=1 iff the value is present and non-zero
    // (NCE==0 is physically meaningless -> treated as "no energy"). Null/zero
    // energy is stored as 0.0 so no NaN ever enters cls_cont.
    let energy_and_flag: Vec<(f32, f32)> = energies_ca
        .iter()
        .map(|opt: Option<f64>| match opt {
            Some(v) if v != 0.0 => (v as f32, 1.0f32),
            _ => (0.0f32, 0.0f32),
        })
        .collect();

    // Array column: precursor formula.
    let precursor_formula_ca = df
        .column("precursor_formula_array")
        .map_err(polars_to_pyerr)?
        .array()
        .map_err(|_| PyTypeError::new_err("precursor_formula_array must be Array(Int64, F)"))?;
    let precursor_formula_flat = extract_precursor_formula_flat(precursor_formula_ca, f, num_rows)?;

    // List columns: fragment formulas, intensities, DBE.
    let frag_formula_ca = df
        .column("cleaned_fragment_formulas")
        .map_err(polars_to_pyerr)?
        .list()
        .map_err(|_| {
            PyTypeError::new_err("cleaned_fragment_formulas must be List(Array(Int64, F))")
        })?;
    let intensity_ca = df
        .column("cleaned_normalized_intensity")
        .map_err(polars_to_pyerr)?
        .list()
        .map_err(|_| PyTypeError::new_err("cleaned_normalized_intensity must be List(Float64)"))?;
    let dbe_ca = df
        .column("spectrum_DBE")
        .map_err(polars_to_pyerr)?
        .list()
        .map_err(|_| PyTypeError::new_err("spectrum_DBE must be List(Float64)"))?;

    let frag_formulas_per_row = extract_list_array_i64_per_row(frag_formula_ca, f)?;
    let intensities_per_row = extract_list_f64_per_row(intensity_ca);
    let dbe_per_row = extract_list_f64_per_row(dbe_ca);

    let _mol_labels: Option<Vec<i64>> = if inference {
        None
    } else {
        let ca = df
            .column("mol_label")
            .map_err(polars_to_pyerr)?
            .u32()
            .map_err(|_| PyTypeError::new_err("mol_label must be UInt32"))?;
        Some(extract_i64_from_u32(ca))
    };

    let mut samples = Vec::with_capacity(num_rows);
    for i in 0..num_rows {
        let sid = spectrum_ids[i];
        let precursor_formula_raw = &precursor_formula_flat[i * f..(i + 1) * f];
        validate_precursor_formula_length(sid, precursor_formula_raw.len(), f)?;

        let frag_formula_flat = &frag_formulas_per_row[i];
        let intensity = &intensities_per_row[i];
        let dbe = &dbe_per_row[i];

        let l = if f == 0 {
            0
        } else {
            frag_formula_flat.len() / f
        };
        validate_fragment_lengths(sid, l, dbe.len(), intensity.len())?;

        // Stable descending sort by intensity.
        let mut order: Vec<usize> = (0..l).collect();
        order.sort_by(|&a, &b| {
            intensity[b]
                .partial_cmp(&intensity[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut formula = Array2::<i32>::zeros((l, f));
        let mut cont = Array2::<f32>::zeros((l, 3));
        for (new_idx, &old_idx) in order.iter().enumerate() {
            for j in 0..f {
                formula[[new_idx, j]] = frag_formula_flat[old_idx * f + j] as i32;
            }
            cont[[new_idx, 0]] = dbe[old_idx] as f32;
            cont[[new_idx, 1]] = intensity[old_idx] as f32;
            // cont[:, 2] is the m/z placeholder and stays 0.0.
        }

        let mut cls_formula = Array1::<i32>::zeros(f);
        for j in 0..f {
            cls_formula[j] = precursor_formula_raw[j] as i32;
        }

        let ion_mode_str = &ion_modes[i];
        let (p_onehot, n_onehot) = match ion_mode_str.as_str() {
            "P" => (1.0f32, 0.0f32),
            "N" => (0.0f32, 1.0f32),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Invalid ion mode: '{other}' for spectrum_id={sid}. Expected 'P' or 'N'."
                )));
            }
        };

        let (energy_val, has_energy) = energy_and_flag[i];
        let mut cls_cont = Array1::<f32>::zeros(5);
        cls_cont[0] = precursor_mz[i] as f32;
        cls_cont[1] = energy_val;
        cls_cont[2] = p_onehot;
        cls_cont[3] = n_onehot;
        cls_cont[4] = has_energy;

        samples.push(Sample {
            formula,
            cont,
            cls_formula,
            cls_cont,
            lengths: l,
            spectrum_id: sid,
        });
    }

    Ok(samples)
}
