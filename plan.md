# Multi-Phase Training Pipeline Implementation Plan

This document outlines the necessary changes to implement a sequential, multi-phase training pipeline. The goal is to break down the work into distinct tasks that can be handled by different developers, with clearly defined interfaces between components.

The training will proceed in up to four optional phases:

1.  **Fingerprint Prediction**: Pre-training the model to predict molecular fingerprints from all available data.
2.  **Classification (All Data)**: Fine-tuning the model for classification on all available data.
3.  **Classification (Bounded)**: The current training method, focusing on spectra within the formula bounds of the positive class.
4.  **Classification (Fragment Match)**: Fine-tuning on a highly-specific subset of data that matches known fragmentation patterns.

---

## Task 1: Update Configuration (`config.py`)

This is the foundational task that defines the contract for the entire pipeline. The `TrainingConfig` will be extended to control and parameterize each training phase.

**File to Modify**: `config.py`

**Changes**:

*   Create a new `PhaseConfig` dataclass to hold parameters common to each training phase (e.g., `epochs`, `learning_rate`).
*   Update `TrainingConfig` to include boolean flags for enabling each phase and nested `PhaseConfig` objects for their respective settings.
*   Update the `TrainingConfig.from_dict` classmethod to correctly deserialize the new nested structure, following the project's coding guidelines.
*   Add an optional explicit bounds override to `DataConfig` (e.g., `bounds_override`), represented by a small dataclass with `min_formula`, `max_formula`, `min_dbe`, and `max_dbe`. When present, the data module will use these values instead of auto-deduced bounds. Fail fast on malformed overrides.

---

## Task 2: Adapt the Data Module (`lightning_spectral_datamodule.py`)

The data module must be updated to prepare datasets corresponding to each training phase. This will be controlled by a new `data_preparation_mode` parameter.

**File to Modify**: `lightning_spectral_datamodule.py`

**Interface Definition**: The `SpectralLightningDataModule.__init__` signature will be changed.

**Changes**:

*   **Update `__init__`**: Add the `data_preparation_mode` parameter and store it as an instance attribute. This parameter will dictate the filtering logic.
*   **Update `prepare_data`**:
    *   The initial data loading and `prepare_spectral_library` call will remain.
    *   The `add_annotation` call will also remain, as it's controlled by `data_config.mol_annotation`, which the new pipeline orchestrator will set.
    *   Crucially, the data filtering logic needs to be conditional:
        *   If `data_preparation_mode` is `"fingerprint"` or `"classify_all"`, skip all filtering steps (`_calculate_and_save_bounds` and `apply_bounds_filter`).
        *   If `data_preparation_mode` is `"classify_bounded"`, execute the existing logic (calculate bounds and apply filter).
    *   If `data_preparation_mode` is `"classify_fragment_match"`, add a new filtering step that applies the logic from `src.inference.fragmentation_rules.fragments_like_amphetamine`. This will require importing that function. Do not hardcode the class: use a small registry keyed by `data_config.mol_annotation` so adding new classes later is straightforward.
    *   If `bounds_override` is provided in `DataConfig`, use it to replace the auto-deduced bounds when running in `classify_bounded` mode. Validate shapes and types and save them to `bounds_meta.yaml`.
*   **Update `_select_or_create_run_dir`**: The `data_preparation_mode` must be added to the payload hash to ensure that different data preparations result in different LMDB directories.
*   **Update `add_annotation`**: Support `mol_annotation == "fingerprint"` by computing molecular fingerprints from `SMILES` using RDKit (parameters from `fingerprint_params` when provided). The output should be a fixed-length float array per row to serve as the training target.

---

## Task 3: Generalize the Model and Lightning Module

The GNN model and the Lightning wrapper need to handle both fingerprint prediction and classification tasks.

### 3.1 `SimpleGNNClassifier` (`simple_gnn.py`)

**File to Modify**: `simple_gnn.py`

**Interface Definition**: The `SimpleGNNClassifier.__init__` signature will be changed to include a `prediction_head` parameter and the output dimension for the fingerprint head.

**Changes**:

*   **Update `__init__`**:
    *   Add `prediction_head` and `fingerprint_output_dim` parameters.
    *   Store `prediction_head` as an instance attribute.
    *   Add an assertion: if `prediction_head == "fingerprint"`, then `fingerprint_output_dim` must be a positive integer.
*   **Modify the final `self.classifier` layer**: The `out_channels` should be `2` for `"classification"` and `fingerprint_output_dim` for `"fingerprint"`.
*   No change is needed in `forward`, as it just returns the final layer's output (logits or fingerprint vector).

### 3.2 `GNNLitModule` (`trainer.py`)

**File to Modify**: `trainer.py`

**Interface Definition**: The `GNNLitModule.__init__` will accept the `prediction_head` to configure its loss and metrics.

**Changes**:

*   **Update `__init__`**: Add and store the `prediction_head` parameter.
*   **Update `_get_loss`**:
    *   If `prediction_head == "classification"`, use `nn.CrossEntropyLoss` as before.
    *   If `prediction_head == "fingerprint"`, use a suitable loss like `nn.BCEWithLogitsLoss` (for binary fingerprints) or `nn.MSELoss`.
*   **Update Metric Calculations**: The `training_step`, `validation_step`, and their `on_..._epoch_end` counterparts need to be conditional.
    *   If `prediction_head == "classification"`, the existing TP/FP/FN logic can be used.
    *   If `prediction_head == "fingerprint"`, you must implement new logic. This could involve calculating Tanimoto similarity or Mean Squared Error. The epoch-end hooks should log these new metrics (e.g., `train/tanimoto`). The TP/FP/FN buffers should not be updated in this mode.

---

## Task 4: Create the Training Pipeline Orchestrator

This is a new component that will manage the sequential execution of the training phases. The existing `main` and `train_from_configs` functions will be refactored and moved into this new structure.

**New File**: `src/training/pipeline.py`

**Changes**:

*   Create `src/training/pipeline.py`.
*   **Create `run_training_phase` function**: This will be a helper function that encapsulates the logic for a single training run.
    *   **Signature**: `def run_training_phase(model: SimpleGNNClassifier, phase_name: str, data_module: SpectralLightningDataModule, phase_config: PhaseConfig, global_training_config: TrainingConfig, prediction_head: str, logger: CSVLogger) -> None:`
    *   **Logic**:
        *   Instantiates `GNNLitModule` with the correct `prediction_head` and `phase_config`.
        *   Instantiates a `pl.Trainer` with callbacks and the correct number of epochs from `phase_config`.
        *   Calls `trainer.fit()`. The model's weights are carried over because the same `model` object is passed in.
*   **Create `run_training_pipeline` function**: This will be the main orchestrator.
    *   **Signature**: `def run_training_pipeline(data_cfg: DataConfig, model_cfg: ModelConfig, training_cfg: TrainingConfig, ...)`
    *   **Logic**:
        *   Instantiates the `SimpleGNNClassifier` model once.
        *   Creates the main `CSVLogger`.
        *   Proceeds sequentially through the phases using `if training_cfg.run_phase_X:` blocks.
        *   For each enabled phase:
            *   Set `data_cfg.mol_annotation` if needed (`"fingerprint"` for phase 1, `"amphetamine"` for others).
            *   Instantiate `SpectralLightningDataModule` with the correct `data_preparation_mode`.
            *   Call `dm.prepare_data()` and `dm.setup()`.
            *   If the `prediction_head` changes (e.g., from fingerprint to classification), re-initialize the final layer of the model object.
            *   Call the `run_training_phase` helper with the appropriate parameters.
*   **Move `main` from `trainer.py` to `pipeline.py`**: The `main` function will now call `run_training_pipeline`. The `trainer.py` file will be left with only the `GNNLitModule` and related helpers.
*   **Update `pixi.toml`**: Change the `train` task to execute `python -m src.training.pipeline`.

# Multi-Phase Training Pipeline — Status and Next Steps

This plan has been executed; below is a concise record of what landed and what remains.

## What was done
- Data module cleanup and fail-fast
  - Removed duplicate NumPy import in lightning_spectral_datamodule.py.
  - Added explicit assertions before writing split parquet files to fail fast on unexpected splitter outputs.
  - Validated DataConfig.bounds_override: min_formula/max_formula lengths must match DataConfig.formula_length; clear error on mismatch.
  - Persisted null bounds in modes that skip bounds to keep metadata consistent across runs.
- Pipeline typing and robustness
  - data_preparation_mode typed with Literal to restrict supported modes.
  - Safe helper for fingerprint output dimension (supports nBits/n_bits, defaults to 1024).
  - Eliminated analyzer warnings about possibly-unbound attributes for fingerprint size.
- Fragmentation rule correction
  - Fixed nitrogen-neutral-loss condition (should be 0 nitrogen in the loss).
- Quality-of-life and traceability
  - Standardized YAML metadata for bounds and featurizer; kept save points explicit.
  - Preserved model head switching across phases; reinitialized final MLP with correct output dimension per phase.
- Current status
  - Multi-phase pipeline implemented and wired:
    - Phases: fingerprint pretraining, classify_all, classify_bounded (with optional bounds override), classify_fragment_match.
    - Single model instance reused; head reinitialized per phase.
    - CSV logs and per-phase checkpoints live under one logger directory.
  - Bounds override
    - DataConfig.bounds_override available, validated, and persisted to bounds_meta.yaml in classify_bounded mode.
  - Generalization, no hardcoding
    - Class annotation via mol_annotation (supports amphetamine and fingerprint); registry pattern in the datamodule for fragment-match rules.
  - Env notes
    - Analyzer “cannot resolve import” warnings for external deps (torch, lightning, torch-geometric, polars, rdkit, yaml) are expected until the Pixi env is active.
  - Tooling
    - pixi.toml train task points to the new pipeline entry point.

## Remaining work
- Metrics and evaluation
  - Add Tanimoto similarity metric in fingerprint mode (batch-wise and epoch-aggregated) and log as train/val metrics.
- Fragmentation rules and registry
  - Expand fragments registry to additional classes; add small, well-documented rule functions and register in the datamodule.
- Testing
  - Bounds override validation tests (shape/type checks, failure messages).
  - Split metadata correctness and class weight computation tests.
  - Fragment-match rule behavior on synthetic spectra.
- CI/quality gates
  - Run typecheck/lint under the Pixi environment; ensure no remaining “possibly unbound” paths.
  - Add lightweight smoke tests for pipeline setup (prepare_data + setup per mode).
- Docs/examples
  - Optional: Add a minimal bounds_override example to example_data.json.
  - Optional: Document how to add a new class + fragmentation rule to the registry.

## How to proceed (short)
1) Activate env and run training
   - pixi run train
2) Optional: test bounds override
   - Add bounds_override to example_data.json; ensure array lengths match formula_length.
3) Implement and wire Tanimoto metric for fingerprint head; add unit tests.

Status: Done. The pipeline plan has been executed; remaining work is tracked above.