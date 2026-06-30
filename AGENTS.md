# Agent Guidelines & Project Rules

This document outlines the strict protocols for AI agents and contributors working on this project. This is a Machine Learning project in Mass Spectrometry using GNNs to predict molecular fingerprints/classes from HRMS spectra. The pipeline is complex, multi-step, and config-driven.

## I. Core Philosophy: Fix, Don't Patch
* **Root Cause Analysis:** Never apply a "band-aid" fix. If an error occurs, identify and rectify the fundamental logic flaw or configuration mismatch that caused it.
* **No Suppression:** Do not use broad `try/except` blocks to suppress errors unless strictly necessary for control flow. Never catch an exception just to print "something went wrong" and continue.

## II. Environment Management (Pixi)
* **Strict No-Exec Policy:** **Do NOT** install pip packages, or modify the environment state directly. The user manages the environment exclusively via `pixi`. shell commands not related to package management (e.g., "py_compile" or "pyrefly check") are allowed when running via pixi- 'pixi run <command>'.
* **Pixi Tasks:** If a new script or entry point is created, you must add a corresponding task to `pixi.toml`.
    * *Example:*
        ```toml
        [tasks]
        train_gnn = "python scripts/train_model.py --config configs/primary_run.yaml"
        ```

## III. Debugging & Error Handling
* **Verbose Assertions:** When writing assertions or raising errors, you must include the **specific data** that caused the failure alongside the **expected value**.
    * *Bad:* `raise ValueError("Dimensions do not match")`
    * *Good:* `raise ValueError(f"Dimension mismatch in tensor construction: Expected size {expected_len} based on formula length, but got {actual_len} from the input datafile.")`
* **Data Visibility:** Ensure error messages expose the internal state (shapes, types, keys) relevant to the crash to speed up debugging without requiring print-debugging.

## IV. Configuration & Defaults
* **No Silent Fallbacks:** Avoid default arguments that silently mask missing configuration. If a critical parameter is missing from the config file, the program should crash immediately with a clear message, rather than guessing a default value (e.g., `learning_rate=0.001`).
* **Fail Fast on Missing Data:** Using `getattr` with a default, `.get()` on dictionaries, or similar defensive techniques to handle data that *should* be present is an anti-pattern. If expected data or attributes are missing, do not use silent fallbacks—allow the program to crash explicitly.
* **Explicit Configs:** Rely on the configuration files for hyperparameters and paths. Do not hardcode "magic numbers" in the source code.

## V. Project Context
* **Domain:** Mass Spectrometry (HRMS).
* **Architecture:** Graph Neural Networks (GNN).
* **Goal:** Prediction of molecular properties (fingerprints, classes).
* **Structure:** Multi-step training procedure.

## VI. Import Conventions
* **Polars:** Import as `pl` (`import polars as pl`).
* **PyTorch Lightning:** Import as `ptl` (`import lightning as ptl` or `import pytorch_lightning as ptl`).
* These libraries cannot share the same alias due to naming conflicts.

## VII. Molecular Processing (`parallel_rdkit`)
* **Mandatory Use:** All molecular fingerprinting, SMARTS screening, and SMILES sanitization **MUST** go through `parallel_rdkit`. Do **NOT** write custom `ProcessPoolExecutor` wrappers around RDKit operations.
* **Approved APIs:**
  * Fingerprints: `parallel_rdkit.fingerprint.get_fp_list(smiles_list, params)`
  * SMARTS screening: `parallel_rdkit.screen_smarts.screen_smarts(smarts_list, smiles_file, mode="direct")`
  * SMILES sanitization: `parallel_rdkit.mol.sanitize_smiles_parallel(smiles_list)`
* **Rationale:** `parallel_rdkit` is already internally parallel and handles edge cases (invalid SMILES, alignment, zero-padding). Reintroducing custom process pools leads to deadlocks when combined with Polars `map_batches` (which runs inside its own thread pool) and wastes CPU by spawning nested workers.
* **Past Incident:** A previous regression replaced `parallel_rdkit` with a manual `ProcessPoolExecutor` + RDKit implementation inside `map_batches`, causing a complete pipeline hang at the annotation step. This rule exists to prevent that regression from recurring.
* **Integration with Polars:** Because `parallel_rdkit` is internally parallel, **never** invoke it inside `pl.col(...).map_batches(...)` or similar Polars lazy-evaluated UDFs. Call it directly on a `pl.Series` (or list) outside of `map_batches`, then assign the result back into the DataFrame with `df.with_columns(...)`.

## VIII. Smoke-Testing Data Pipeline Changes
When modifying the data pipeline (especially graph building, LMDB operations, or splitting), verify the change end-to-end on a small test dataset before running the full spectral library:

1. **Create the test dataset.** The test dataset must contain rows with non-null `collision_energy_NCE` (the metadata filter rejects null NCE values). Use the dedicated script:
   ```bash
   pixi run create-test-dataset
   ```
   This writes `test.parquet` (50,000 rows) to the project root by subsetting the spectral library configured in `configs/pretrain_encoder/data.yaml`.

2. **Run the smoke-test pipeline.** This runs data preparation + one training epoch + final test on the small dataset:
   ```bash
   pixi run test-pipeline       # alias for test-pretrain-encoder
   pixi run test-pretrain-encoder
   ```
   The command uses `configs/test/data.yaml` and `configs/test/training.yaml` (single epoch) and writes LMDBs to `data/lmdb_splits_test` so production data is not touched.

   Additional stage-specific smoke-test tasks are available for quick verification:
   ```bash
   pixi run test-pretrain-head          # Stage 2; requires a SMILES source file (override --source-file)
   pixi run test-finetune-from-scratch  # Stage 3 from-scratch
   pixi run test-finetune-from-encoder  # Stage 3 loading an encoder checkpoint
   pixi run test-finetune-from-both     # Stage 3 loading encoder + head checkpoint
   ```
   These use the configs under `configs/test/` (single epoch), the `test.parquet` spectral library, and separate `data/lmdb_splits_test_*` output directories. All logs and checkpoints are written under `logs/test/` (e.g. `logs/test/gnn_pretrain`, `logs/test/head_pretrain`, `logs/test/gnn_finetune`) so the main `logs/` directory is not polluted.

3. **Inspect the output.** A successful run creates the expected LMDB files under `data/lmdb_splits_test/<hash>/multilabel_stratified_0.1_0.1_42/` (`full_graphs.lmdb`, `train.lmdb`, `val.lmdb`, `test.lmdb`) and finishes `trainer.test` on train/val/test without errors.

If you add a new script or entry point for testing, add a corresponding `pixi` task in `pixi.toml`.
