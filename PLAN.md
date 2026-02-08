# Multi-Stage Training Pipeline Plan

This document outlines the roadmap for implementing the multi-stage training pipeline described in `training_pipeline.md`. The goal is to move from a single-task classification model to a two-stage process:
1.  **Stage 1 (Pre-training):** Train an encoder to predict molecular fingerprints and/or learn robust representations via self-supervision (Barlow Twins).
2.  **Stage 2 (Fine-tuning):** Train a classification model using the encoder from Stage 1 OR train from scratch. Stage 2 must work independently (from scratch) without requiring a Stage 1 checkpoint.

**Key Design Principle:** Stage 2 is a standalone training pipeline that can optionally leverage pre-trained encoder weights. When loading from Stage 1, only the encoder weights (up to the latent space) are transferred—the fingerprint/projection heads are discarded. The classification head is always trained from scratch on formula-filtered data.

The plan is designed to be modular. Future agents can implement specific sections or skip features (like jitter or specific losses) based on configuration.

## Phase 1: Model Architecture Refactoring
**Goal:** Decouple the GNN encoder from the specific prediction head.

- [x] **Refactor `SimpleGNNClassifier` in `src/model/simple_gnn.py`:**
    - [x] Create a reusable `SpectralEncoder` class containing the node/edge featurization, GNN layers, and pooling.
    - [x] Update `SimpleGNNClassifier` to instantiate `SpectralEncoder` and add a classification MLP head.
    - [x] **Deliverable:** `SpectralEncoder` class and updated `SimpleGNNClassifier` that works exactly as before but uses the new class.

- [x] **Create Stage 1 Model Architecture:**
    - [x] Define `SpectralFingerprintRegressor` (or generic `Stage1Model`).
    - [x] **Heads:**
        - [x] `fingerprint_head`: MLP projecting latent dim -> fingerprint dim (e.g., 2048).
        - [x] `projection_head`: MLP projecting latent dim -> embedding dim (for Barlow Twins).

## Phase 2: Data Pipeline Enhancements
**Goal:** Support fingerprint targets, mass-based sorting, on-the-fly augmentation, and correct filtering logic.

- [x] **Fingerprint Generation (`src/data/`):**
    - [x] Ensure `mol_annotation="fingerprint"` logic in `SpectralLightningDataModule` works correctly.
    - [x] Verify `config.py` has parameters for fingerprint size/type (Morgan, MACCS, etc.).
    - [x] **Action:** If not present, add logic to `mol_annotation.py` to generate RDKit fingerprints.

- [x] **Data Filtering & Caching:**
    - [x] **Logic:**
        - [x] **Pre-training (Fingerprint):** Use the *full* spectral library (skip filtering).
        - [x] **Fine-tuning (Classification):** Use the *filtered* library (restrict negatives to positive bounds).
    - [x] **Implementation:** Modify `SpectralLightningDataModule.prepare_data()` to conditionally apply `apply_bounds_filter` based on `mol_annotation`.
    - [x] **Caching:** Ensure LMDB cache keys (fingerprints) include all relevant parameters:
        - [x] Source files, splitting method, random seed.
        - [x] `mol_annotation` type (fingerprint vs. class).
        - [x] `fingerprint_params` or `class_name` (e.g., "amphetamine", "cathinone").
    - [x] **Extensibility:** Add a field to `DataConfig` for `class_name` (default="amphetamine") to support future classes. Add corresponding logic in `mol_annotation.py`.

- [x] **Mass Sorting (Curriculum/Batching):**
    - [x] **Logic:** Isomers/similar compounds have similar masses. Sorting by mass keeps them in the same batch, which acts as a "hard positive" signal for contrastive learning.
    - [x] **Implementation:** Add `sort_by_mass` flag to `SpectralLightningDataModule`.
    - [x] When `True`: Disable shuffling in `train_dataloader`. Data is already sorted by mass in `graph_builder.py`, so sequential access = mass sorted access.

- [x] **Augmentation (Jitter):**
    - [x] **Logic:** Small noise to peak intensities makes the model robust.
    - [x] **Implementation:** Create a `SpectralAugmenter` class or function.
    - [x] Apply jitter to `batch.x[:, intensity_idx]` inside the LightningModule `training_step`, not in the dataloader (to keep LMDB static).

## Phase 3: Stage 1 Implementation (Pre-training)
**Goal:** Implement the training loop for fingerprint prediction and self-supervision.

- [x] **Create `Stage1LitModule` in `src/training/stage1_module.py`:**
    - [x] **Inputs:** Spectral graph.
    - [x] **Targets:** Molecular fingerprint (if available).
    - [x] **Loss 1: Fingerprint Reconstruction:**
        - [x] `CosineEmbeddingLoss` or `MSELoss` between predicted and true fingerprint.
        - [x] **Metric:** Tanimoto Similarity (Jaccard equivalent for bit vectors/continuous vectors).
    - [x] **Loss 2: Self-Supervision (Choose one via config):**
        - [x] **Option A: Barlow Twins:**
            - [x] **Objective:** Minimize off-diagonal elements of the cross-correlation matrix of projections from two views.
            - [x] **Views:** $View_1 = Original$, $View_2 = Augment(Original)$.
        - [x] **Option B: Contrastive Learning (NT-Xent):**
            - [x] **Objective:** Minimize distance between positive pairs and maximize distance between negative pairs in latent space.
            - [x] **Positive Pairs:**
                - [x] *Augmentation View:* Pair an original spectrum with its jitted version (noise added to intensities).
                - [x] *Same-Molecule View:* Pair different spectra belonging to the same molecule (shared `mol_label`).
            - [x] **Data Requirement:**
                - [x] For "Same-Molecule" contrastive learning, positive pairs must exist within the same batch.
                - [x] **Sorting:** Update dataloader to sort by **Mass (Major Key)** and **Mol Label (Minor Key)**. This groups isomers (mass) and identical molecules (mol_label) together.
            - [x] **Configuration:** Add parameters for temperature ($tau$) and loss weight.
    - [x] **Configuration:** Add weights for each loss term in `TrainingConfig` (e.g., `ssl_weight`, `fingerprint_weight`). If weight is 0, skip calculation.

## Phase 4: Stage 2 Implementation (Fine-tuning & Transfer)
**Goal:** Classification training that works both from scratch and with pre-trained encoder weights.

**Requirement:** Stage 2 must function as a standalone training pipeline. It should work identically whether starting from random initialization or loading pre-trained encoder weights. The only difference is the initial encoder state—all other training logic, data filtering, and the classification head remain the same.

- [x] **Weight Loading Mechanism:**
    - [x] Update `TrainingConfig` to include `checkpoint_path` (str) and `load_weights_only` (bool) or `load_mode` (enum: "resume", "encoder_only", "from_scratch").
    - [x] **From Scratch (`load_mode="from_scratch"`):** Train the full model (encoder + classification head) from random initialization on formula-filtered data.
    - [x] **From Pre-trained (`load_mode="encoder_only"`):**
        - [x] Load only `encoder` weights from Stage 1 checkpoint (latent space representation only).
        - [x] **Discard:** `fingerprint_head` and `projection_head` from Stage 1—these are task-specific and not used in classification.
        - [x] **Initialize fresh:** Classification head is always initialized from scratch, never loaded from checkpoint.
        - [x] Load compatible encoder weights into `SimpleGNNClassifier.encoder` submodule.

- [x] **Freezing Options:**
    - [x] Add `freeze_encoder` boolean to `TrainingConfig`.
    - [x] If `True`, set `requires_grad=False` on the encoder parameters in Stage 2.

## Phase 5: Configuration & Orchestration
**Goal:** Unify control via config files and enable multi-stage pipelines.

- [x] **Update `src/config.py`:**
    - [x] `TrainingConfig`: Add `stage` ("pretrain", "finetune"), `ssl_method`, `aug_prob`, `aug_noise_std`.
    - [x] `TrainingConfig`: Add `checkpoint_path`, `load_mode`.
    - [x] `DataConfig`: Ensure `fingerprint_bits` is exposed.

- [x] **Low-Level Trainer (`src/training/main.py` / `src/training/trainer.py`):**
    - [x] **Modularity:** Support running a specific stage defined by configs.
    - [x] **Switching:** Instantiate `Stage1LitModule` or `GNNLitModule` based on `stage`.
    - [x] **Checkpoints:** Handle `load_mode` logic (resume vs transfer).

- [x] **High-Level Orchestrator (`src/run_pipeline.py`):**
    - [x] Python script to define and execute a sequence of stages.
    - [x] **Example Flow A (Full Pipeline with Pre-training):**
        1.  Stage 1: Pre-train on fingerprints (Barlow Twins) using full spectral library.
        2.  Pass best checkpoint from Stage 1 to Stage 2.
        3.  Stage 2: Fine-tune for classification using `load_mode="encoder_only"` on formula-filtered data.
    - [x] **Example Flow B (Stage 2 Only - From Scratch):**
        1.  Stage 2: Train classification model with `load_mode="from_scratch"` on formula-filtered data.

## Metrics Definition
- **Stage 1:**
    - `val/tanimoto_sim`: Mean Tanimoto similarity between pred/true fingerprints.
    - `val/cosine_sim`: Cosine similarity.
    - `val/loss`: Combined loss.
- **Stage 2:**
    - `val/f1`, `val/fbeta_{beta}`, `val/auroc` (Existing metrics; fbeta_beta is configurable via TrainingConfig, e.g., 4.0 for F4).

## Execution Order for Agents
1.  **Refactor:** `src/model/simple_gnn.py` (Phase 1).
2.  **Config:** Update `src/config.py` (Phase 5).
3.  **Stage 1 Module:** `src/training/stage1_module.py` including Tanimoto metric and Augmentation logic (Phase 3).
4.  **DataModule Updates:** Mass sorting flag in `src/data/lightning_spectral_datamodule.py` (Phase 2).
5.  **Orchestration:** Update `train_from_configs` in `src/training/trainer.py` to handle the new flow (Phase 5).
