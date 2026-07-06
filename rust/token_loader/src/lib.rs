use std::io::Cursor;
use std::path::Path;

use byteorder::{LittleEndian, ReadBytesExt};
use ndarray::{Array1, Array2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIOError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use heed::types::Bytes;
use heed::{Database, Env, EnvFlags, EnvOpenOptions};
use pyo3_polars::PyDataFrame;

mod builder;
mod encoder;
mod mask;
mod schema;
mod writer;

use builder::build_samples_from_dataframe as build_samples;
use writer::TokenWriter as InnerTokenWriter;

// -----------------------------------------------------------------------------
// Record format constants
// -----------------------------------------------------------------------------

const MAGIC: &[u8] = b"GTTK";
const VERSION: u8 = 2;
const HEADER_SIZE: usize = 26;

// -----------------------------------------------------------------------------
// Python-facing configuration
// -----------------------------------------------------------------------------

#[pyclass(from_py_object)]
#[derive(Clone, Debug)]
pub struct TokenConfig {
    #[pyo3(get)]
    pub formula_length: u8,
}

#[pymethods]
impl TokenConfig {
    #[new]
    fn new(formula_length: u8) -> Self {
        Self { formula_length }
    }
}

// -----------------------------------------------------------------------------
// Record header parsing
// -----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct RecordHeader {
    version: u8,        // NEW: needed to know header size
    f: u8,
    l: u16,
    has_mask: u8,
    ion_mode: u8,
    spectrum_id: i64,
    precursor_mz: f32,
    energy: f32,
    has_energy: u8,     // NEW
}

fn decode_header(record: &[u8], index: usize, path: &str) -> PyResult<RecordHeader> {
    // Minimum check: v1 floor header size (26 bytes). v2 headers (27 bytes)
    // also pass this check.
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
    if version < 1 || version > VERSION {
        return Err(PyValueError::new_err(format!(
            "Unsupported record version at index {index} in '{path}': got {version}, expected 1..={VERSION}."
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

    // has_energy: v2 stores it at byte 26; v1 derives it from energy value.
    let has_energy = if version >= 2 {
        record.get(26).copied().unwrap_or(0)
    } else {
        // Legacy v1: null energies filled to 0.0 by Python fill_null,
        // so energy==0.0 ⟺ "no energy" and energy!=0.0 ⟺ "has energy".
        if energy != 0.0 { 1u8 } else { 0u8 }
    };

    Ok(RecordHeader {
        version,
        f,
        l,
        has_mask,
        ion_mode,
        spectrum_id,
        precursor_mz,
        energy,
        has_energy,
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
    ) -> PyResult<Bound<'py, PyList>> {
        let path = self.lmdb_path.clone();

        if indices.is_empty() {
            return Err(PyValueError::new_err(
                "read_batch requires a non-empty list of indices."
            ));
        }

        let cfg = self.config.borrow(py);
        let expected_f = cfg.formula_length;
        drop(cfg);

        let (records, headers) = {
            let (env, db) = open_env_and_db(&path)?;
            let db_len = read_len(&db, &env, &path)?;

            let rtxn = env.read_txn().map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to begin read transaction on '{path}': {e}"
                ))
            })?;

            let mut records: Vec<Vec<u8>> = Vec::with_capacity(indices.len());
            let mut headers: Vec<RecordHeader> = Vec::with_capacity(indices.len());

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

                let hdr_size = schema::header_size_for_version(header.version);
                let expected = expected_body_size(&header);
                if record.len() < hdr_size + expected {
                    return Err(PyValueError::new_err(format!(
                        "Record at index {idx} (spectrum_id={sid}) in '{path}' is too short for declared layout: len={record_len}, expected >= {expected_total}. (F={f}, L={l}, has_mask={has_mask})",
                        sid = header.spectrum_id,
                        record_len = record.len(),
                        expected_total = hdr_size + expected,
                        f = header.f,
                        l = header.l,
                        has_mask = header.has_mask
                    )));
                }

                records.push(record);
                headers.push(header);
            }

            (records, headers)
        };

        let f = expected_f as usize;
        let result_list = PyList::empty(py);

        for (i, (record, header)) in records.iter().zip(headers.iter()).enumerate() {
            let l = header.l as usize;
            let hdr_size = schema::header_size_for_version(header.version);
            let body = &record[hdr_size..];
            let mut cursor = Cursor::new(body);

            let mut cls_formula = Array1::<i32>::zeros(f);
            for cf in cls_formula.iter_mut() {
                *cf = cursor.read_i32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
            }

            let mut formula = Array2::<i32>::zeros((l, f));
            let mut cont = Array2::<f32>::zeros((l, 3));
            if l > 0 {
                for val in formula.iter_mut() {
                    *val = cursor.read_i32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
                }
                for val in cont.iter_mut() {
                    *val = cursor.read_f32::<LittleEndian>().map_err(|e| decode_err(i, header, &path, e))?;
                }
            }

            let mut cls_cont = Array1::<f32>::zeros(5);
            cls_cont[[0]] = header.precursor_mz;
            cls_cont[[1]] = header.energy;
            match header.ion_mode {
                0 => {
                    cls_cont[[2]] = 1.0;
                    cls_cont[[3]] = 0.0;
                }
                1 => {
                    cls_cont[[2]] = 0.0;
                    cls_cont[[3]] = 1.0;
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Invalid ion_mode={other} in record at batch position {i} (spectrum_id={sid}) in '{path}'.",
                        sid = header.spectrum_id
                    )));
                }
            }
            cls_cont[[4]] = header.has_energy as f32;

            let sample = PyDict::new(py);
            sample.set_item("formula", formula.into_pyarray(py))?;
            sample.set_item("cont", cont.into_pyarray(py))?;
            sample.set_item("cls_formula", cls_formula.into_pyarray(py))?;
            sample.set_item("cls_cont", cls_cont.into_pyarray(py))?;
            sample.set_item("lengths", l as i64)?;
            sample.set_item("spectrum_id", header.spectrum_id)?;
            result_list.append(&sample)?;
        }

        Ok(result_list)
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
// Python-facing writer
// -----------------------------------------------------------------------------

#[pyclass]
pub struct TokenWriter {
    inner: Option<InnerTokenWriter>,
}

#[pymethods]
impl TokenWriter {
    #[new]
    #[pyo3(signature = (lmdb_path, formula_length, mask_logic, store_mask, write_batch_size))]
    fn new(
        lmdb_path: &str,
        formula_length: u8,
        mask_logic: &str,
        store_mask: bool,
        write_batch_size: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Some(InnerTokenWriter::new(
                lmdb_path,
                formula_length,
                mask_logic,
                store_mask,
                write_batch_size,
            )?),
        })
    }

    fn write_chunk(&mut self, df: PyDataFrame) -> PyResult<()> {
        let inner = self.inner.as_mut().ok_or_else(|| {
            PyValueError::new_err("TokenWriter has already been finalized.")
        })?;
        inner.write_chunk(&df.0)
    }

    fn finalize(&mut self) -> PyResult<usize> {
        let inner = self.inner.take().ok_or_else(|| {
            PyValueError::new_err("TokenWriter has already been finalized.")
        })?;
        inner.finalize()
    }
}

// -----------------------------------------------------------------------------
// DataFrame -> sample dicts
// -----------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (df, formula_length, mask_logic, store_mask, inference))]
fn build_samples_from_dataframe<'py>(
    py: Python<'py>,
    df: PyDataFrame,
    formula_length: u8,
    mask_logic: &str,
    store_mask: bool,
    inference: bool,
) -> PyResult<Bound<'py, PyList>> {
    let samples = build_samples(&df.0, formula_length, mask_logic, store_mask, inference)?;
    let result_list = PyList::empty(py);
    for sample in samples {
        let dict = PyDict::new(py);
        dict.set_item("formula", sample.formula.into_pyarray(py))?;
        dict.set_item("cont", sample.cont.into_pyarray(py))?;
        dict.set_item("cls_formula", sample.cls_formula.into_pyarray(py))?;
        dict.set_item("cls_cont", sample.cls_cont.into_pyarray(py))?;
        dict.set_item("lengths", sample.lengths as i64)?;
        dict.set_item("spectrum_id", sample.spectrum_id)?;
        result_list.append(&dict)?;
    }
    Ok(result_list)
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
    m.add_class::<TokenWriter>()?;
    m.add_function(wrap_pyfunction!(build_samples_from_dataframe, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
