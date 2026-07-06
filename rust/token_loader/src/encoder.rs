use byteorder::{LittleEndian, WriteBytesExt};
use ndarray::{Array1, Array2};
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;
use std::io::Write;

use crate::mask::build_pairwise_mask;
use crate::schema::{HEADER_SIZE, MAGIC, VERSION};

/// Encode a single sample into the flat `GTTK` record bytes.
///
/// The layout is byte-compatible with `TokenReader` in `src/lib.rs`:
///
/// Header (27 bytes for v2, little-endian):
///   magic[4]      = b"GTTK"
///   version       = 2 (u8)
///   F             = formula_length (u8)
///   L             = fragment count (u16)
///   has_mask      = 1 or 0 (u8)
///   ion_mode      = 0 (P) or 1 (N) (u8)
///   spectrum_id   = i64
///   precursor_mz  = f32
///   energy        = f32
///   has_energy    = 1 if energy present and non-zero, else 0 (u8)   [offset 26, v2 only]
///
/// Body:
///   cls_formula      : i32[F]
///   fragment_formula : i32[L * F]
///   cont             : f32[L * 3]
///   mask             : u8[L * L]   (only if has_mask == 1 and L > 0)
pub fn encode_sample(
    formula: &Array2<i32>,
    cont: &Array2<f32>,
    cls_formula: &Array1<i32>,
    cls_cont: &Array1<f32>,
    spectrum_id: i64,
    formula_length: u8,
    store_mask: bool,
    mask_logic: &str,
) -> PyResult<Vec<u8>> {
    let f = formula_length as usize;
    let l = formula.shape()[0];
    if l > 0xFFFF {
        return Err(PyValueError::new_err(format!(
            "sample['formula'] has L={l} for spectrum_id={spectrum_id}, which exceeds the on-disk uint16 fragment-count limit (65535)."
        )));
    }

    // Derive ion mode from cls_cont one-hot.
    let p = cls_cont[2];
    let n = cls_cont[3];
    let ion_mode = if (p - 1.0f32).abs() < 1e-6 && (n).abs() < 1e-6 {
        0u8
    } else if (p).abs() < 1e-6 && (n - 1.0f32).abs() < 1e-6 {
        1u8
    } else {
        return Err(PyValueError::new_err(format!(
            "Invalid ion_mode one-hot for spectrum_id={spectrum_id}: cls_cont[2:4]=[{p}, {n}]. Expected exactly [1,0] (P) or [0,1] (N)."
        )));
    };

    let precursor_mz = cls_cont[0];
    let energy = cls_cont[1];
    // cls_cont[2], [3] are the ion_mode one-hot (unchanged).
    let has_energy_byte = if cls_cont[4] >= 0.5 { 1u8 } else { 0u8 };

    // Compute optional mask from the sorted formula.
    let formula_flat: Vec<i64> = formula.iter().map(|&v| v as i64).collect();
    let mask = build_pairwise_mask(&formula_flat, f, mask_logic, store_mask)?;
    let has_mask = if mask.is_some() && l > 0 { 1u8 } else { 0u8 };

    let mut buf = Vec::with_capacity(
        HEADER_SIZE + 1  // v2 header: +1 for has_energy byte
            + f * 4
            + l * f * 4
            + l * 3 * 4
            + if has_mask == 1 { l * l } else { 0 },
    );

    buf.write_all(MAGIC)?;
    buf.write_u8(VERSION)?;
    buf.write_u8(formula_length)?;
    buf.write_u16::<LittleEndian>(l as u16)?;
    buf.write_u8(has_mask)?;
    buf.write_u8(ion_mode)?;
    buf.write_i64::<LittleEndian>(spectrum_id)?;
    buf.write_f32::<LittleEndian>(precursor_mz)?;
    buf.write_f32::<LittleEndian>(energy)?;
    buf.write_u8(has_energy_byte)?;   // NEW: v2 has_energy flag

    for &v in cls_formula.iter() {
        buf.write_i32::<LittleEndian>(v)?;
    }
    for &v in formula.iter() {
        buf.write_i32::<LittleEndian>(v)?;
    }
    for &v in cont.iter() {
        buf.write_f32::<LittleEndian>(v)?;
    }
    if has_mask == 1 {
        if let Some(mask_bytes) = mask {
            buf.extend_from_slice(&mask_bytes);
        }
    }

    Ok(buf)
}
