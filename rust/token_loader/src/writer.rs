use heed::types::Bytes;
use heed::{Database, Env, EnvFlags, EnvOpenOptions};
use polars::prelude::DataFrame;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::PyResult;
use std::fs;
use std::path::Path;

use crate::builder::build_samples_from_dataframe;
use crate::encoder::encode_sample;

/// LMDB-backed token writer.
pub struct TokenWriter {
    lmdb_path: String,
    formula_length: u8,
    mask_logic: String,
    store_mask: bool,
    write_batch_size: usize,
    env: Option<Env>,
    db: Option<Database<Bytes, Bytes>>,
    pending: Vec<(String, Vec<u8>)>,
    next_index: usize,
    finalized: bool,
}

impl TokenWriter {
    pub fn new(
        lmdb_path: &str,
        formula_length: u8,
        mask_logic: &str,
        store_mask: bool,
        write_batch_size: usize,
    ) -> PyResult<Self> {
        if write_batch_size == 0 {
            return Err(PyValueError::new_err(
                "write_batch_size must be a positive integer, got 0.",
            ));
        }

        // Wipe any existing LMDB at the path.
        let p = Path::new(lmdb_path);
        if p.exists() {
            if p.is_dir() {
                fs::remove_dir_all(p).map_err(|e| {
                    PyIOError::new_err(format!(
                        "Failed to remove existing LMDB directory '{lmdb_path}': {e}"
                    ))
                })?;
            } else {
                fs::remove_file(p).map_err(|e| {
                    PyIOError::new_err(format!(
                        "Failed to remove existing LMDB file '{lmdb_path}': {e}"
                    ))
                })?;
            }
        }

        let mut builder = EnvOpenOptions::new();
        builder.map_size(1usize << 40);
        unsafe {
            builder.flags(EnvFlags::NO_SUB_DIR | EnvFlags::NO_LOCK);
        }

        let env = unsafe { builder.open(p) }.map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to open LMDB environment at '{lmdb_path}': {e}"
            ))
        })?;

        let db: Database<Bytes, Bytes> = {
            let mut txn = env.write_txn().map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to begin write transaction to initialize '{lmdb_path}': {e}"
                ))
            })?;
            let db = env.create_database(&mut txn, None).map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to create database in '{lmdb_path}': {e}"
                ))
            })?;
            db.put(&mut txn, &b"__len__"[..], &0i64.to_le_bytes()[..])
                .map_err(|e| {
                    PyIOError::new_err(format!(
                        "Failed to initialize __len__ in '{lmdb_path}': {e}"
                    ))
                })?;
            txn.commit().map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to commit initialization transaction on '{lmdb_path}': {e}"
                ))
            })?;
            db
        };

        Ok(Self {
            lmdb_path: lmdb_path.to_string(),
            formula_length,
            mask_logic: mask_logic.to_string(),
            store_mask,
            write_batch_size,
            env: Some(env),
            db: Some(db),
            pending: Vec::with_capacity(write_batch_size),
            next_index: 0,
            finalized: false,
        })
    }

    pub fn write_chunk(&mut self, df: &DataFrame) -> PyResult<()> {
        if self.finalized {
            return Err(PyValueError::new_err(
                "TokenWriter has already been finalized; cannot write additional chunks.",
            ));
        }

        let samples = build_samples_from_dataframe(
            df,
            self.formula_length,
            &self.mask_logic,
            self.store_mask,
            false,
        )?;

        for sample in samples {
            let record = encode_sample(
                &sample.formula,
                &sample.cont,
                &sample.cls_formula,
                &sample.cls_cont,
                sample.spectrum_id,
                self.formula_length,
                self.store_mask,
                &self.mask_logic,
            )?;
            let key = self.next_index.to_string();
            self.pending.push((key, record));
            self.next_index += 1;

            if self.pending.len() >= self.write_batch_size {
                self.flush()?;
            }
        }

        Ok(())
    }

    fn flush(&mut self) -> PyResult<()> {
        let env = self.env.as_ref().ok_or_else(|| {
            PyIOError::new_err(format!(
                "LMDB environment for '{}' is not open.",
                self.lmdb_path
            ))
        })?;
        let db = self.db.as_ref().ok_or_else(|| {
            PyIOError::new_err(format!(
                "LMDB database for '{}' is not open.",
                self.lmdb_path
            ))
        })?;

        if self.pending.is_empty() {
            return Ok(());
        }

        let mut txn = env.write_txn().map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to begin write transaction on '{}': {e}",
                self.lmdb_path
            ))
        })?;

        for (key, record) in &self.pending {
            db.put(&mut txn, key.as_bytes(), record).map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to write record at index {key} to '{}': {e}",
                    self.lmdb_path
                ))
            })?;
        }

        let new_len = self.next_index as i64;
        db.put(&mut txn, &b"__len__"[..], &new_len.to_le_bytes()[..])
            .map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to update __len__ to {new_len} in '{}': {e}",
                    self.lmdb_path
                ))
            })?;

        txn.commit().map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to commit write transaction on '{}': {e}",
                self.lmdb_path
            ))
        })?;

        self.pending.clear();
        Ok(())
    }

    pub fn finalize(mut self) -> PyResult<usize> {
        if self.finalized {
            return Ok(self.next_index);
        }
        self.flush()?;

        // Verify __len__ matches next_index.
        let env = self.env.as_ref().ok_or_else(|| {
            PyIOError::new_err(format!(
                "LMDB environment for '{}' is not open.",
                self.lmdb_path
            ))
        })?;
        let db = self.db.as_ref().ok_or_else(|| {
            PyIOError::new_err(format!(
                "LMDB database for '{}' is not open.",
                self.lmdb_path
            ))
        })?;

        let txn = env.read_txn().map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to begin read transaction for finalization on '{}': {e}",
                self.lmdb_path
            ))
        })?;

        let raw = db.get(&txn, b"__len__").map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to read __len__ during finalization of '{}': {e}",
                self.lmdb_path
            ))
        })?;
        let raw = raw.ok_or_else(|| {
            PyValueError::new_err(format!(
                "LMDB at '{}' is missing the __len__ key during finalization.",
                self.lmdb_path
            ))
        })?;
        if raw.len() < 8 {
            return Err(PyValueError::new_err(format!(
                "__len__ value in '{}' is too short: len={}",
                self.lmdb_path,
                raw.len()
            )));
        }
        let stored_len = i64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        txn.commit().map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to commit finalization read transaction on '{}': {e}",
                self.lmdb_path
            ))
        })?;

        if stored_len as usize != self.next_index {
            return Err(PyValueError::new_err(format!(
                "LMDB at '{}' finalization mismatch: __len__={stored_len}, but {next} records were written.",
                self.lmdb_path,
                next = self.next_index
            )));
        }

        self.finalized = true;
        Ok(self.next_index)
    }
}
