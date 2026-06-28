use std::io::Cursor;
use std::path::Path;

use byteorder::{LittleEndian, ReadBytesExt};
use ndarray::{s, Array1, Array2, Array3};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use heed::types::Bytes;
use heed::{Database, Env, EnvFlags, EnvOpenOptions};

// -----------------------------------------------------------------------------
// Record format constants
// -----------------------------------------------------------------------------

const MAGIC: &[u8] = b"GTTK";
const VERSION: u8 = 1;
const HEADER_SIZE: usize = 26;

// -----------------------------------------------------------------------------
// Python-facing configuration
// -----------------------------------------------------------------------------

#[pyclass]
#[derive(Clone, Debug)]
pub struct TokenConfig {
    #[pyo3(get)]
    pub max_peaks: u16,
    #[pyo3(get)]
    pub formula_length: u8,
    #[pyo3(get)]
    pub with_mask: bool,
}

#[pymethods]
impl TokenConfig {
    #[new]
    fn new(max_peaks: u16, formula_length: u8, with_mask: bool) -> Self {
        Self {
            max_peaks,
            formula_length,
            with_mask,
        }
    }
}

// -----------------------------------------------------------------------------
// Record header parsing
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct RecordHeader {
    f: u8,
    l: u16,
    has_mask: u8,
    ion_mode: u8,
    spectrum_id: i64,
    precursor_mz: f32,
    energy: f32,
}

fn decode_header(record: &[u8], index: usize, path: &str) -> PyResult<RecordHeader> {
    if record.len() < HEADER_SIZE {
        return Err(PyValueError::new_err(format!(
            "Record at index {index} in '{path}' is too short to contain the header: len={record_len}, required >= {HEADER_SIZE}.",
            record_len = record.len()
        )));
    }

    if &record[0..4] != MAGIC {
        return Err(PyValueError::new_err(format!(
            "Invalid magic bytes in record at index {index} in '{path}': got {magic:?}, expected {MAGIC:?}. This LMDB was not written by the token writer.",
            magic = &record[0..4]
        )));
    }

    let version = record[4];
    if version != VERSION {
        return Err(PyValueError::new_err(format!(
            "Unsupported record version at index {index} in '{path}': got {version}, expected {VERSION}."
        )));
    }

    let mut cursor = Cursor::new(&record[5..]);
    let f = cursor.read_u8()?;
    let l = cursor.read_u16::<LittleEndian>()?;
    let has_mask = cursor.read_u8()?;
    let ion_mode = cursor.read_u8()?;
    let spectrum_id = cursor.read_i64::<LittleEndian>()?;
    let precursor_mz = cursor.read_f32::<LittleEndian>()?;
    let energy = cursor.read_f32::<LittleEndian>()?;

    Ok(RecordHeader {
        f,
        l,
        has_mask,
        ion_mode,
        spectrum_id,
        precursor_mz,
        energy,
    })
}

fn expected_body_size(header: &RecordHeader) -> usize {
    let f = header.f as usize;
    let l = header.l as usize;
    let mut size = f * 4 + l * f * 4 + l * 3 * 4;
    if header.has_mask == 1 && l > 0 {
        size += l * l;
    }
    size
}

// -----------------------------------------------------------------------------
// LMDB helpers
// -----------------------------------------------------------------------------

fn open_env_and_db(path: &str) -> PyResult<(Env, Database<Bytes, Bytes>)> {
    let p = Path::new(path);
    if !p.exists() {
        return Err(PyIOError::new_err(format!(
            "LMDB path does not exist: {path}"
        )));
    }

    let mut builder = EnvOpenOptions::new();
    builder.map_size(1usize << 40);

    unsafe {
        builder.flags(EnvFlags::NO_SUB_DIR | EnvFlags::NO_LOCK | EnvFlags::NO_TLS);
    }

    let env = unsafe { builder.open(p) }.map_err(|e| {
        PyIOError::new_err(format!(
            "Failed to open LMDB environment at '{path}': {e}"
        ))
    })?;

    let rtxn = env.read_txn().map_err(|e| {
        PyIOError::new_err(format!(
            "Failed to begin read transaction on '{path}': {e}"
        ))
    })?;

    let db: Database<Bytes, Bytes> = env
        .open_database(&rtxn, None)
        .map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to open unnamed database in '{path}': {e}"
            ))
        })?
        .ok_or_else(|| {
            PyIOError::new_err(format!(
                "Unnamed database is missing in '{path}'"
            ))
        })?;

    rtxn.commit().map_err(|e| {
        PyIOError::new_err(format!(
            "Failed to commit database-opening transaction on '{path}': {e}"
        ))
    })?;

    Ok((env, db))
}

fn read_len(db: &Database<Bytes, Bytes>, env: &Env, path: &str) -> PyResult<i64> {
    let rtxn = env.read_txn().map_err(|e| {
        PyIOError::new_err(format!(
            "Failed to begin read transaction on '{path}': {e}"
        ))
    })?;
    let raw = db.get(&rtxn, b"__len__").map_err(|e| {
        PyIOError::new_err(format!(
            "Failed to read __len__ key from '{path}': {e}"
        ))
    })?;
    let raw = raw.ok_or_else(|| {
        PyValueError::new_err(format!(
            "LMDB at '{path}' is missing the __len__ key."
        ))
    })?;
    if raw.len() < 8 {
        return Err(PyValueError::new_err(format!(
            "__len__ value in '{path}' is too short: len={}",
            raw.len()
        )));
    }
    let mut cursor = Cursor::new(raw);
    cursor.read_i64::<LittleEndian>().map_err(|e| {
        PyValueError::new_err(format!(
            "Failed to decode __len__ value in '{path}': {e}"
        ))
    })
}

// -----------------------------------------------------------------------------
// Reader
// -----------------------------------------------------------------------------

#[pyclass]
pub struct TokenReader {
    lmdb_path: String,
    config: Py<TokenConfig>,
}

#[pymethods]
impl TokenReader {
    #[new]
    fn new(lmdb_path: &str, config: Py<TokenConfig>) -> Self {
        Self {
            lmdb_path: lmdb_path.to_string(),
            config,
        }
    }

    #[pyo3(signature = (indices))]
    fn read_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let path = self.lmdb_path.clone();

        if indices.is_empty() {
            return Err(PyValueError::new_err(
                "read_batch requires a non-empty list of indices."
            ));
        }

        let cfg = self.config.borrow(py);
        let expected_f = cfg.formula_length;
        let with_mask = cfg.with_mask;
        let max_peaks = cfg.max_peaks;
        drop(cfg);

        let (records, headers, l_max) = py.allow_threads(|| -> PyResult<_> {
            let (env, db) = open_env_and_db(&path)?;
            let db_len = read_len(&db, &env, &path)?;

            let rtxn = env.read_txn().map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to begin read transaction on '{path}': {e}"
                ))
            })?;

            let mut records: Vec<Vec<u8>> = Vec::with_capacity(indices.len());
            let mut headers: Vec<RecordHeader> = Vec::with_capacity(indices.len());
            let mut l_max: u16 = 0;

            for &idx in &indices {
                if idx as i64 >= db_len {
                    return Err(PyIndexError::new_err(format!(
                        "Index {idx} out of range for LMDB at '{path}' (length={db_len})."
                    )));
                }

                let key = idx.to_string();
                let value = db.get(&rtxn, key.as_bytes()).map_err(|e| {
                    PyIOError::new_err(format!(
                        "Failed to read record at index {idx} from '{path}': {e}"
                    ))
                })?;
                let record = value.ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "Missing record at index {idx} in '{path}'."
                    ))
                })?;
                let record = record.to_vec();

                let header = decode_header(&record, idx, &path)?;

                if header.f != expected_f {
                    return Err(PyValueError::new_err(format!(
                        "Formula length mismatch in record at index {idx} (spectrum_id={sid}) in '{path}': config F={expected_f}, record F={header_f}.",
                        sid = header.spectrum_id,
                        header_f = header.f
                    )));
                }

                if header.l > max_peaks {
                    return Err(PyValueError::new_err(format!(
                        "Record at index {idx} (spectrum_id={sid}) in '{path}' has L={record_l} fragment tokens, which exceeds config max_peaks={max_peaks}.",
                        sid = header.spectrum_id,
                        record_l = header.l,
                        max_peaks = max_peaks
                    )));
                }

                let body_start = HEADER_SIZE;
                let expected = expected_body_size(&header);
                if record.len() < body_start + expected {
                    return Err(PyValueError::new_err(format!(
                        "Record at index {idx} (spectrum_id={sid}) in '{path}' is too short for declared layout: len={record_len}, expected >= {expected_total}. (F={f}, L={l}, has_mask={has_mask})",
                        sid = header.spectrum_id,
                        record_len = record.len(),
                        expected_total = body_start + expected,
                        f = header.f,
                        l = header.l,
                        has_mask = header.has_mask
                    )));
                }

                if with_mask && header.has_mask == 0 && header.l > 0 {
                    return Err(PyValueError::new_err(format!(
                        "Mask requested (with_mask=true) but record at index {idx} (spectrum_id={sid}) in '{path}' has has_mask=0 and L={l} > 0. The LMDB was likely written with store_mask=false or mask_logic='none'.",
                        sid = header.spectrum_id,
                        l = header.l
                    )));
                }

                l_max = l_max.max(header.l);
                records.push(record);
                headers.push(header);
            }

            Ok((records, headers, l_max))
        })?;

        let b = records.len();
        let l_max = l_max as usize;
        let f = expected_f as usize;

        let mut formula = Array3::<i32>::zeros((b, l_max, f));
        let mut cont = Array3::<f32>::zeros((b, l_max, 3));
        let mut cls_formula = Array2::<i32>::zeros((b, f));
        let mut cls_cont = Array2::<f32>::zeros((b, 4));
        let mut padding_mask = Array2::<bool>::default((b, l_max));
        let mut lengths = Array1::<i64>::zeros(b);
        let mut spectrum_id = Array1::<i64>::zeros(b);
        let mut mask = if with_mask {
            Some(Array3::<bool>::default((b, l_max, l_max)))
        } else {
            None
        };

        for (i, (record, header)) in records.iter().zip(headers.iter()).enumerate() {
            let l = header.l as usize;
            let body = &record[HEADER_SIZE..];
            let mut cursor = Cursor::new(body);

            for cf in cls_formula.slice_mut(s![i, ..]).iter_mut() {
                *cf = cursor.read_i32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
            }

            if l > 0 {
                for val in formula.slice_mut(s![i, ..l, ..]).iter_mut() {
                    *val = cursor.read_i32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
                }

                for val in cont.slice_mut(s![i, ..l, ..]).iter_mut() {
                    *val = cursor.read_f32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
                }

                for pm in padding_mask.slice_mut(s![i, ..l]).iter_mut() {
                    *pm = true;
                }
            }

            if with_mask && header.has_mask == 1 && l > 0 {
                if let Some(ref mut mask_arr) = mask {
                    for val in mask_arr.slice_mut(s![i, ..l, ..l]).iter_mut() {
                        *val = cursor.read_u8().map_err(|e| decode_err(i, header, &path, e))? != 0;
                    }
                }
            }

            cls_cont[[i, 0]] = header.precursor_mz;
            cls_cont[[i, 1]] = header.energy;
            match header.ion_mode {
                0 => {
                    cls_cont[[i, 2]] = 1.0;
                    cls_cont[[i, 3]] = 0.0;
                }
                1 => {
                    cls_cont[[i, 2]] = 0.0;
                    cls_cont[[i, 3]] = 1.0;
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Invalid ion_mode={other} in record at batch position {i} (spectrum_id={sid}) in '{path}'.",
                        sid = header.spectrum_id
                    )));
                }
            }

            lengths[i] = l as i64;
            spectrum_id[i] = header.spectrum_id;
        }

        let dict = PyDict::new(py);
        dict.set_item("formula", formula.into_pyarray(py))?;
        dict.set_item("cont", cont.into_pyarray(py))?;
        dict.set_item("cls_formula", cls_formula.into_pyarray(py))?;
        dict.set_item("cls_cont", cls_cont.into_pyarray(py))?;
        dict.set_item("padding_mask", padding_mask.into_pyarray(py))?;
        dict.set_item("lengths", lengths.into_pyarray(py))?;
        dict.set_item("spectrum_id", spectrum_id.into_pyarray(py))?;
        if with_mask {
            if let Some(mask_arr) = mask {
                dict.set_item("mask", mask_arr.into_pyarray(py))?;
            }
        }

        Ok(dict)
    }
}

fn decode_err<E: std::fmt::Display>(
    batch_idx: usize,
    header: &RecordHeader,
    path: &str,
    err: E,
) -> PyErr {
    PyValueError::new_err(format!(
        "Failed to decode body of record at batch position {batch_idx} (spectrum_id={sid}) in '{path}': {err}. Record header: F={f}, L={l}, has_mask={has_mask}.",
        sid = header.spectrum_id,
        f = header.f,
        l = header.l,
        has_mask = header.has_mask
    ))
}

// -----------------------------------------------------------------------------
// Module entry point
// -----------------------------------------------------------------------------

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn token_loader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<TokenConfig>()?;
    m.add_class::<TokenReader>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
