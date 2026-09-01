# Agent Guidelines & Project Rules

This document outlines the strict protocols for AI agents and contributors working on this project. This is a Machine Learning project in Mass Spectrometry using GNNs to predict molecular fingerprints/classes from HRMS spectra. The pipeline is complex, multi-step, and config-driven.

## I. Core Philosophy: Fix, Don't Patch
* **Root Cause Analysis:** Never apply a "band-aid" fix. If an error occurs, identify and rectify the fundamental logic flaw or configuration mismatch that caused it.
* **No Suppression:** Do not use broad `try/except` blocks to suppress errors unless strictly necessary for control flow. Never catch an exception just to print "something went wrong" and continue.
* **Clean After Yourself:** If a change you made cuases soem code to be unreachable or unused, remove the unused code. if it causes some later check to not be neede. For example- a step you added ensured a column is never null, then remove the later null checks.
* **No Overly Defensive Programming:** Don't insert checks againt eveything. Ensure things are correct where they should be checked, e.g. when loading data, check the data for all later taits we need (non nullity, adherence to certain valeus etc) and docuemnt there why we check each conditions, with short comemnts.
* **No Invented Constraints:** Do not add validation that rejects a supported configuration unless that restriction is explicitly required by the feature’s
 semantics or documented contract. Validation must protect a real invariant, not infer one from an implementation detail.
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
* **Multiple-seed identity maintenance:** When adding a configuration parameter, classify it in the explicit per-stage/backend model-identity inclusion list (or the report identity list when it only affects publication). Never rely on an exclusion list; update the lists and focused reuse tests whenever a new parameter can affect training or persisted reports.
* **No Silent Fallbacks:** Avoid default arguments that silently mask missing configuration. If a critical parameter is missing from the config file, the program should crash immediately with a clear message, rather than guessing a default value (e.g., `learning_rate=0.001`).
* **Fail Fast on Missing Data:** Using `getattr` with a default, `.get()` on dictionaries, or similar defensive techniques to handle data that *should* be present is an anti-pattern. If expected data or attributes are missing, do not use silent fallbacks—allow the program to crash explicitly.
* **Explicit Configs:** Rely on the configuration files for hyperparameters and paths. Do not hardcode "magic numbers" in the source code.

## V. Project Context
* **Domain:** Mass Spectrometry (HRMS).
* **Goal:** Prediction of molecular properties (fingerprints, classes).
* **Structure:** Multi-step training procedure.

## VI. Import Conventions
* **Polars:** Import as `pl` (`import polars as pl`).
* **PyTorch Lightning:** Import as `ptl` (`import lightning as ptl` or `import pytorch_lightning as ptl`).
* These libraries cannot share the same alias due to naming conflicts.

## VII. Molecular Processing (`parallel_rdkit`)
For moelcular processing we Have a purpose built library called "parallel_rdkit, docuemntation fo whic hcan be found in "parallel_rdkit_docs".
* Do **NOT** write custom `ProcessPoolExecutor` wrappers around RDKit operations, as it is internally parallel and this causes a complete hang of the pipeline.

## VIII. Testing Scope
* Reporting and analysis scripts that consume persisted artifacts and publish reports do not require tests . Even if a test exist, not not expand or use it.
* Tests are required only for core invariants in the actual training pipeline, including data, split/provenance, model, and training contracts.
