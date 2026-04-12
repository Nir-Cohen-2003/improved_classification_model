import gc
import hashlib
import json
import logging
import os
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Optional

import lightning as pl_lightning
import numpy as np
import polars as pl
import rdkit.Chem as Chem
import torch
from torch_geometric.data import Batch, Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader

from .batch_utils import MoleculeExclusiveSampler
from .data_preprocessing import apply_bounds_filter, prepare_spectral_library
from .dataset_splitting import (
    split_by_given_column_balanced_positives,
    split_by_given_column_multilabel_stratified,
)
from .graph_building.graph_builder import get_graphs
from .graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    FLAT_CLASSES,
    annotation_column_name,
    get_fingerprint_polars,
    is_all_classes_polars,
    is_class_polars,
)

logger = logging.getLogger(__name__)

DEBUG = False
if DEBUG:
    print(
        "[SpectralLightningDataModule] Debug mode is ON, and we will run a shortened version, so DON'T use this in production. Verbose logging enabled."
    )


class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str | Path,
        pubchem_path: str | Path | None,
        data_config,
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        force_rebuild: bool = False,
        barlow_exclusive_batches: bool = False,
        train_annotation: str | None = None,
        target_classes: list[str] | None = None,
    ):
        super().__init__()
        self.spectral_library_path = Path(spectral_library_path)
        self.pubchem_path = Path(pubchem_path) if pubchem_path is not None else None
        self.data_config = data_config
        self.split_column = "base_inchikey"
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        # treat provided lmdb_dir as base runs directory
        self._base_lmdb_dir = Path(lmdb_dir)
        self.force_rebuild = force_rebuild
        self.barlow_exclusive_batches = barlow_exclusive_batches

        # Annotation configuration for graph/target separation
        # Priority: 1) explicit train_annotation, 2) first item from annotations_to_generate
        if train_annotation:
            self.train_annotation = train_annotation
        elif hasattr(data_config, "annotations_to_generate") and data_config.annotations_to_generate:
            self.train_annotation = data_config.annotations_to_generate[0]
        else:
            raise ValueError(
                f"Cannot determine train_annotation: neither train_annotation parameter provided "
                f"nor annotations_to_generate found in data_config. data_config type: {type(data_config).__name__}"
            )
        self.target_classes = target_classes

        # store per-split metadata loaded during setup (so trainers can reuse without rescanning)
        self.split_meta: dict = {}

        # choose or create run directory (uuid'd) based on args fingerprint
        self._select_or_create_run_dir()

        # worker / batch sizing will be computed automatically at runtime based on data size and CPUs
        # (do not rely on fixed settings in constructor)
        self.lmdb_paths = {
            "train": self.lmdb_dir / "train.lmdb",
            "val": self.lmdb_dir / "val.lmdb",
            "test": self.lmdb_dir / "test.lmdb",
        }
        self.datasets = {}
        # expose bounds (loaded / computed)
        self.bounds: dict | None = None

        print(
            f"[SpectralLightningDataModule] __init__ completed — split_column={self.split_column}, "
            f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, force_rebuild={self.force_rebuild}"
        )

    # new helper: fingerprint args and pick/create a run directory
    def _select_or_create_run_dir(self):
        self._base_lmdb_dir.mkdir(parents=True, exist_ok=True)

        # Exclude batch_size from hash as it doesn't affect the stored data
        config_dict = (
            asdict(self.data_config)
            if is_dataclass(self.data_config)
            else self.data_config.copy()
        )
        if "batch_size" in config_dict:
            del config_dict["batch_size"]

        config_dict = self._normalize_data_config_for_cache(config_dict)

        if not hasattr(self.data_config, "splitting_method") or not hasattr(
            self.data_config, "splitting_seed"
        ):
            raise AttributeError(
                "data_config must define splitting_method and splitting_seed for cache hashing. "
                f"data_config={self.data_config}"
            )

        payload = {
            "spectral_library_path": str(self.spectral_library_path.resolve()),
            "data_config": config_dict,
            "test_fraction": self.test_fraction,
            "val_fraction": self.val_fraction,
            "splitting_method": self.data_config.splitting_method,
            "splitting_seed": self.data_config.splitting_seed,
        }
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]

        if not self.force_rebuild:
            # search for an existing run directory that starts with the fingerprint
            for child in self._base_lmdb_dir.iterdir():
                if child.is_dir() and child.name.startswith(fingerprint + "_"):
                    self.lmdb_dir = child
                    print(
                        f"[SpectralLightningDataModule] Reusing existing run directory: {self.lmdb_dir}"
                    )
                    return

        # create a new run directory with a uuid suffix
        new_dir = self._base_lmdb_dir / f"{fingerprint}_{uuid.uuid4().hex[:8]}"
        new_dir.mkdir(parents=True, exist_ok=True)
        self.lmdb_dir = new_dir
        print(
            f"[SpectralLightningDataModule] Created new run directory: {self.lmdb_dir}"
        )

    def _normalize_data_config_for_cache(self, config_dict: dict) -> dict:
        """
        Normalize data config for hashing so fingerprints reflect dataset-defining parameters.
        """
        normalized = dict(config_dict)
        fingerprint_params = normalized.get("fingerprint_params")
        if fingerprint_params is not None:
            if is_dataclass(fingerprint_params):
                normalized["fingerprint_params"] = asdict(fingerprint_params)
            elif hasattr(fingerprint_params, "__dict__"):
                normalized["fingerprint_params"] = dict(fingerprint_params.__dict__)
            else:
                normalized["fingerprint_params"] = str(fingerprint_params)
        return normalized

    def prepare_data(self):
        t0 = perf_counter()
        print("[SpectralLightningDataModule] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        bounds_path = self.lmdb_dir / "bounds_meta.json"
        lmdb_files_exist = all(p.exists() for p in self.lmdb_paths.values())

        if lmdb_files_exist and not self.force_rebuild:
            if bounds_path.exists():
                print(
                    "[SpectralLightningDataModule] prepare_data: LMDB files and bounds exist, skipping graph generation."
                )
                elapsed = perf_counter() - t0
                print(
                    f"[SpectralLightningDataModule] prepare_data: END (skipped) — took {elapsed:.3f}s"
                )
                return
            else:
                print(
                    "[SpectralLightningDataModule] prepare_data: LMDB files exist but bounds_meta.json is missing."
                )
                full_data_path = self.lmdb_dir / "full_dataset.parquet"
                if full_data_path.exists():
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Loading {full_data_path} to calculate bounds."
                    )
                    # We need to make sure we handle the config logic for bounds calculation
                    df = pl.read_parquet(full_data_path)

                    # Re-run bounds calculation logic based on train_annotation
                    if self.train_annotation == "fingerprint":
                        self._calculate_and_save_bounds(df)
                    elif self.train_annotation == "class":
                        # This is the tricky part. If it was 'class' mode, and bounds are missing, maybe we should calc them.
                        # But user specifically asked for fingerprint.
                        # If we are in 'class' mode but missing bounds, we should probably recalc them too.
                        self._calculate_and_save_bounds(df)
                    else:
                        # Create empty bounds
                        with open(bounds_path, "w") as fh:
                            json.dump({}, fh)

                    print(
                        "[SpectralLightningDataModule] prepare_data: Recovered bounds. Skipping full rebuild."
                    )
                    return
                else:
                    print(
                        "[SpectralLightningDataModule] prepare_data: full_dataset.parquet missing, forcing full rebuild to generate bounds."
                    )

        print(
            "[SpectralLightningDataModule] prepare_data: Loading and preparing spectral library..."
        )
        t_prep = perf_counter()
        df = pl.read_parquet(self.spectral_library_path)

        # Renaming spectral library columns to fit the schema

        # Check if we are loading nist_mspec format (by checking for a characteristic column)
        if "molecular_formula_array" in df.columns:
            print(
                "[SpectralLightningDataModule] prepare_data: Detected nist_mspec schema, applying renames and transformations."
            )
            df = df.rename(
                {
                    "precursor_formula_array": "Formula_array",
                    "precursor_mz": "precursor_mass",
                    "cleaned_normalized_intensity": "clean_spectrum_intensity",
                    "cleaned_fragment_formulas": "clean_spectrum_formula_array",
                    "collision_energy_NCE": "Collision_energy_NCE",
                    "ion_mode": "Ion_mode",
                    "instrument_type": "Instrument_type",
                    "precursor_type": "Precursor_type",
                }
            )

            # Create aliases and calculated columns
            df = df.with_columns(
                pl.col("base_inchikey").rle_id().alias("mol_label"),
                pl.col("clean_spectrum_intensity").list.len().alias("num_clean_peaks"),
            )

            # Create spectrum_id if not present
            if "spectrum_id" not in df.columns:
                df = df.with_row_count("spectrum_id")
        else:
            # Validate that we have the expected schema if it's not the "old" one
            # (User stated "the old one was removed", so we assume nist_mspec schema or fully compliant input)
            missing_cols = []
            required_cols = [
                "Formula_array",
                "precursor_mass",
                "clean_spectrum_intensity",
                "clean_spectrum_formula_array",
                "Collision_energy_NCE",
                "Ion_mode",
                "Instrument_type",
                "Precursor_type",
                "base_inchikey",
            ]
            for col in required_cols:
                if col not in df.columns:
                    missing_cols.append(col)

            if missing_cols:
                raise ValueError(
                    f"Input dataframe missing required columns (and didn't match nist_mspec schema to auto-rename): {missing_cols}"
                )

            # Ensure mol_label exists as numeric ID
            if "mol_label" not in df.columns:
                print(
                    "[SpectralLightningDataModule] prepare_data: generating mol_label from base_inchikey using rle_id()"
                )
                df = df.with_columns(
                    pl.col("base_inchikey").rle_id().alias("mol_label")
                )

            if "num_clean_peaks" not in df.columns:
                df = df.with_columns(
                    pl.col("clean_spectrum_intensity")
                    .list.len()
                    .alias("num_clean_peaks")
                )

            if "spectrum_id" not in df.columns:
                df = df.with_row_count("spectrum_id")

        if "NIST_ID" in df.columns:  # NIST
            df = df.rename({"NIST_ID": "spectrum_id", "PrecursorMZ": "precursor_mass"})

        # Filter by Ion_mode
        if "Ion_mode" in df.columns:
            target_mode = self.data_config.ion_mode
            print(
                f"[SpectralLightningDataModule] prepare_data: Filtering for Ion_mode='{target_mode}'"
            )
            initial_count = df.height
            df = df.filter(pl.col("Ion_mode") == target_mode)
            print(
                f"[SpectralLightningDataModule] prepare_data: Filtered from {initial_count} to {df.height} rows based on Ion_mode."
            )
        else:
            print(
                "[SpectralLightningDataModule] WARNING: 'Ion_mode' column not found, skipping ion mode filtering."
            )

        if "FEATURE_ID" in df.columns:  # MSnLib
            raise NotImplementedError(
                "MSnLib support not implemented yet- need to find a spectrum key to use there"
            )

        if DEBUG:
            df = df.head(100000)  # Limit to 1000 rows for debugging
            print(
                f"[SpectralLightningDataModule] prepare_data: Debug mode ON, using only {df.height} rows for testing."
            )
        df = prepare_spectral_library(
            spectral_library=df, pubchem_path=self.pubchem_path
        )
        prep_elapsed = perf_counter() - t_prep
        print(
            f"[SpectralLightningDataModule] prepare_data: Spectral library prepared (rows={len(df)}) — took {prep_elapsed:.3f}s"
        )

        df = self.add_annotation(df)

        # Calculate and save the bounds from the positive class
        # Only needed if we are doing classification fine-tuning
        if self.train_annotation in ("class", "all_classes"):
            bounds = self._calculate_and_save_bounds(df)
            # expose for trainer
            self.bounds = bounds

            # Restrict negative-class examples to the numeric bounds observed in positive-class examples.
            # This keeps negatives only if their precursor formula vectors and DBE lie within the min/max
            # ranges computed from positive-class rows.
            df = self.restrict_negatives_to_positive_bounds(df, bounds)
            # now print the size of the df after
            print(
                f"[SpectralLightningDataModule] prepare_data: Size of full dataset after restricting negative class to the formula bound of the positive class: {df.shape}"
            )
        else:
            print(
                f"[SpectralLightningDataModule] prepare_data: train_annotation='{self.train_annotation}', skipping bounds filtering (using full library)."
            )
            # Set empty bounds just so the attribute exists, UNLESS it's fingerprint, then we calculate them from full dataset
            if self.train_annotation == "fingerprint":
                self.bounds = self._calculate_and_save_bounds(df)
            else:
                self.bounds = {}

        # here save the dataframe as parquet
        df.write_parquet(self.lmdb_dir / "full_dataset.parquet")

        featurizer_meta = self.compute_featurizer_meta(
            df, self.data_config.formula_length
        )
        # save global featurizer metadata
        with open(self.lmdb_dir / "featurizer_meta.json", "w") as fh:
            json.dump(featurizer_meta, fh)
        print(
            f"[SpectralLightningDataModule] prepare_data: Wrote featurizer metadata to {self.lmdb_dir / 'featurizer_meta.json'}"
        )

        print("[SpectralLightningDataModule] prepare_data: Splitting data...")
        if getattr(self.data_config, "existing_split_dir", None):
            existing_dir = Path(self.data_config.existing_split_dir)
            print(
                f"[SpectralLightningDataModule] prepare_data: Using existing splits from {existing_dir}"
            )

            def get_split_from_existing(split_name: str) -> Optional[pl.DataFrame]:
                split_path = existing_dir / f"{split_name}.parquet"
                if not split_path.exists():
                    if split_name == "val":
                        return None
                    raise FileNotFoundError(f"Existing split {split_path} not found.")
                existing_split_df = pl.read_parquet(split_path)
                keys = existing_split_df[self.split_column].unique()
                return df.filter(pl.col(self.split_column).is_in(keys))

            train_df = get_split_from_existing("train")
            val_df = get_split_from_existing("val")
            test_df = get_split_from_existing("test")

        elif self.data_config.splitting_method == "multilabel_stratified":
            temp_df = df
            stratify_col = "mol_annotation"
            dropped_cols = []

            # Use explicit stratify_by_classes from config to determine stratification target
            if getattr(self.data_config, "stratify_by_classes", False):
                if self.train_annotation != "all_classes":
                    print(
                        "[SpectralLightningDataModule] prepare_data: stratify_by_classes=True. Computing temporary class annotations for stratification."
                    )
                    temp_df = temp_df.with_columns(
                        pl.col("smiles")
                        .map_batches(
                            function=lambda x: is_all_classes_polars(x),
                            return_dtype=pl.Array(
                                inner=pl.Float32, shape=(len(FLAT_CLASSES),)
                            ),
                            is_elementwise=True,
                        )
                        .alias("_temp_class_annotation")
                    )
                    stratify_col = "_temp_class_annotation"
                    dropped_cols.append("_temp_class_annotation")
                else:
                    print(
                        "[SpectralLightningDataModule] prepare_data: stratify_by_classes=True. Using 'all_classes' from mol_annotation for stratification."
                    )
            else:
                # If False, we use fingerprints if available (Stage 1) or fall back to whatever mol_annotation is (Stage 2)
                if self.train_annotation == "fingerprint":
                    print(
                        "[SpectralLightningDataModule] prepare_data: stratify_by_classes=False. Stratifying by fingerprints."
                    )
                else:
                    print(
                        f"[SpectralLightningDataModule] prepare_data: stratify_by_classes=False. Stratifying by {self.train_annotation}."
                    )

            train_df, val_df, test_df = split_by_given_column_multilabel_stratified(
                temp_df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column=stratify_col,
                random_seed=self.data_config.splitting_seed,
            )

            if dropped_cols:
                train_df = train_df.drop(dropped_cols)
                if val_df is not None:
                    val_df = val_df.drop(dropped_cols)
                test_df = test_df.drop(dropped_cols)
        else:
            train_df, val_df, test_df = split_by_given_column_balanced_positives(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                random_seed=self.data_config.splitting_seed,
                splitting_method=self.data_config.splitting_method,
            )

        if self.data_config.sort_by_mass and train_df is not None:
            print(
                "[SpectralLightningDataModule] prepare_data: Sorting training data by precursor_mass (Mass Sorting) and mol_label"
            )
            train_df = train_df.sort(["precursor_mass", "mol_label"])

        # here save the dataframes as parquet
        if train_df is not None:
            train_df.write_parquet(self.lmdb_dir / "train.parquet")
        if val_df is not None:
            val_df.write_parquet(self.lmdb_dir / "val.parquet")
        if test_df is not None:
            test_df.write_parquet(self.lmdb_dir / "test.parquet")

        print(
            "[SpectralLightningDataModule] prepare_data: Building graphs and saving to LMDB (batched)..."
        )

        # Helper to submit get_graphs tasks in a controlled window and write results as they complete.
        def process_split_batched(split_name: str, split_df: Optional[pl.DataFrame]):
            if split_df is None:
                print(
                    f"[SpectralLightningDataModule] prepare_data: split='{split_name}' is None, skipping."
                )
                return
            num_rows = len(split_df)
            if num_rows == 0:
                print(
                    f"[SpectralLightningDataModule] prepare_data: split='{split_name}' is empty, skipping."
                )
                return

            # fixed large batch size as requested
            batch_size = min(100_000, num_rows)
            print(
                f"[SpectralLightningDataModule] prepare_data: Building graphs for split='{split_name}' (rows={num_rows}) "
                f"seq_batch_size={batch_size}"
            )

            path_str = str(self.lmdb_paths[split_name])
            first_write = True

            # Graphs no longer contain .y - annotations are injected by AnnotatedLMDBGraphDataset
            # We count from the dataframe directly
            total = 0

            first_write = True
            for start_idx in range(0, len(split_df), batch_size):
                end = min(start_idx + batch_size, len(split_df))
                batch = split_df[start_idx:end]

                # generate graphs for this batch (no .y attribute)
                graphs = get_graphs(batch, self.data_config)

                # Filter out None graphs
                valid_graphs = [g for g in graphs if g is not None]
                total += len(valid_graphs)

                # write this batch to LMDB (append after the first write)
                if valid_graphs:
                    LMDBGraphDataset.from_graphs(
                        valid_graphs, path_str, append=not first_write
                    )
                    print(
                        f"[SpectralLightningDataModule] prepare_data: split='{split_name}' "
                        f"wrote {len(valid_graphs)} graphs (batch_start={start_idx}) to {path_str}"
                    )
                    first_write = False

                # free memory
                del graphs
                del valid_graphs
                del batch
                gc.collect()

            print(
                f"[SpectralLightningDataModule] prepare_data: Finished writing split='{split_name}'"
            )

            # Compute metadata from the dataframe (since graphs don't have .y anymore)
            # Use mol_annotation column from split_df for counting
            is_multilabel = self.train_annotation == "all_classes"

            if total > 0 and "mol_annotation" in split_df.columns:
                if is_multilabel:
                    # Multi-label: sum across all annotations
                    ann_list = split_df["mol_annotation"].to_list()
                    counts = np.sum([np.array(a) for a in ann_list], axis=0).astype(
                        np.int64
                    )
                    num_classes = len(counts)
                    meta = {
                        "counts": counts.tolist(),
                        "total": total,
                        "is_multilabel": True,
                        "num_classes": num_classes,
                    }
                else:
                    # Binary or single-class: count by class index
                    # For class mode, annotation is [1, 0] or [0, 1] for binary
                    ann_list = split_df["mol_annotation"].to_list()
                    counts = {}
                    for ann in ann_list:
                        ann_arr = np.array(ann)
                        if ann_arr.ndim == 1 and len(ann_arr) == 2:
                            # Binary classification format: [is_positive, is_negative]
                            class_idx = 0 if ann_arr[0] == 1.0 else 1
                        else:
                            # Single class index
                            class_idx = (
                                int(ann_arr.item())
                                if ann_arr.ndim == 0
                                else int(np.argmax(ann_arr))
                            )
                        counts[class_idx] = counts.get(class_idx, 0) + 1

                    max_idx = max(counts.keys())
                    num_classes = max_idx + 1
                    neg_idx = num_classes - 1
                    neg_count = counts.get(neg_idx, 0)
                    pos_count = total - neg_count
                    meta = {
                        "counts": counts,
                        "total": total,
                        "is_multilabel": False,
                        "num_classes": num_classes,
                        "neg_idx": neg_idx,
                        "neg_count": neg_count,
                        "pos_count": pos_count,
                    }
            else:
                # No mol_annotation column or empty
                meta = {"counts": {}, "total": total, "is_multilabel": is_multilabel}

            meta_path = self.lmdb_dir / f"{split_name}_meta.json"
            try:
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Wrote metadata for split='{split_name}' to {meta_path}"
                )
            except Exception as exc:
                print(
                    f"[SpectralLightningDataModule] prepare_data: Warning writing metadata for split='{split_name}': {exc}"
                )

        for split, split_df in zip(
            ["train", "val", "test"], [train_df, val_df, test_df]
        ):
            process_split_batched(split, split_df)

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")

    def setup(self, stage=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")
        # load featurizer metadata if present
        meta_path = self.lmdb_dir / "featurizer_meta.json"
        with open(meta_path, "r") as fh:
            self.featurizer_meta = json.load(fh)
        print(
            f"[SpectralLightningDataModule] setup: Loaded featurizer metadata from {meta_path}"
        )

        for split in ["train", "val", "test"]:
            print(
                f"[SpectralLightningDataModule] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}"
            )
            # Load base LMDB dataset (graphs without .y)
            base_dataset = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

            # Load annotation dataframe for this split
            split_parquet_path = self.lmdb_dir / f"{split}.parquet"
            if not split_parquet_path.exists():
                raise FileNotFoundError(
                    f"Split parquet not found: {split_parquet_path}. "
                    "Run prepare_data() first."
                )

            print(
                f"[SpectralLightningDataModule] setup: Loading annotations for split='{split}' "
                f"with train_annotation='{self.train_annotation}'"
            )
            annotation_df = pl.read_parquet(split_parquet_path)

            # Get annotation column name
            ann_col = annotation_column_name(self.train_annotation)

            # Check if annotation column exists, if not we need to compute it
            if ann_col not in annotation_df.columns:
                print(
                    f"[SpectralLightningDataModule] setup: Annotation column '{ann_col}' not found. "
                    f"Computing from smiles..."
                )
                # Compute annotation based on type
                if self.train_annotation == "fingerprint":
                    params = self.data_config.fingerprint_params
                    n_bits = getattr(params, "n_bits", 2048)
                    annotation_df = annotation_df.with_columns(
                        pl.col("smiles")
                        .map_batches(
                            function=lambda x: get_fingerprint_polars(x, params),
                            return_dtype=pl.Array(inner=pl.Int8, shape=(n_bits,)),
                            is_elementwise=True,
                        )
                        .alias(ann_col)
                    )
                elif self.train_annotation == "all_classes":
                    annotation_df = annotation_df.with_columns(
                        pl.col("smiles")
                        .map_batches(
                            function=lambda x: is_all_classes_polars(x),
                            return_dtype=pl.Array(
                                inner=pl.Float32, shape=(len(FLAT_CLASSES),)
                            ),
                            is_elementwise=True,
                        )
                        .alias(ann_col)
                    )
                elif self.train_annotation.startswith("class_"):
                    class_name = self.train_annotation[6:]  # Remove "class_" prefix
                    annotation_df = annotation_df.with_columns(
                        pl.col("smiles")
                        .map_batches(
                            function=lambda x: is_class_polars(x, class_name),
                            return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                            is_elementwise=True,
                        )
                        .alias(ann_col)
                    )
                else:
                    raise ValueError(
                        f"Unknown train_annotation: {self.train_annotation}"
                    )

            # Load possible_targets if available for this split
            possible_targets_df = None
            if self.train_annotation in ("class", "all_classes"):
                # Check if possible_targets column exists in the dataframe
                if "possible_targets" in annotation_df.columns:
                    possible_targets_df = annotation_df.select(
                        ["spectrum_id", "possible_targets"]
                    )
                else:
                    # Compute possible_targets from bounds if available
                    bounds_path = self.lmdb_dir / "bounds_meta.json"
                    if bounds_path.exists():
                        with open(bounds_path, "r") as fh:
                            bounds = json.load(fh)
                        annotation_df = self.restrict_negatives_to_positive_bounds(
                            annotation_df, bounds, filter_rows=False
                        )
                        if "possible_targets" in annotation_df.columns:
                            possible_targets_df = annotation_df.select(
                                ["spectrum_id", "possible_targets"]
                            )

            # Create annotated dataset that injects .y at load time
            dataset = AnnotatedLMDBGraphDataset(
                lmdb_dataset=base_dataset,
                annotation_df=annotation_df.select(["spectrum_id", ann_col]),
                annotation_type=self.train_annotation,
                possible_targets_df=possible_targets_df,
                target_classes=self.target_classes,
                flat_classes=FLAT_CLASSES
                if self.train_annotation == "all_classes"
                else None,
            )

            self.datasets[split] = dataset
            print(
                f"[SpectralLightningDataModule] setup: Created AnnotatedLMDBGraphDataset for split='{split}'"
            )

            # try to load precomputed metadata (written during prepare_data) to avoid scanning LMDB
            meta_path = self.lmdb_dir / f"{split}_meta.json"
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            total = meta.get("total", 0)
            pos = meta.get("pos_count")
            neg = meta.get("neg_count")
            is_multilabel = meta.get("is_multilabel", False)

            if not is_multilabel and (pos is None or neg is None):
                # fallback to compute pos/neg from counts if available
                counts = meta.get("counts", {})
                if isinstance(counts, dict) and counts:
                    try:
                        max_idx = max(int(k) for k in counts.keys())
                        num_classes = max_idx + 1
                        neg_idx = num_classes - 1
                        # counts keys might be strings or ints
                        neg = counts.get(str(neg_idx), counts.get(neg_idx, 0))
                        pos = total - neg
                    except Exception as e:
                        logger.warning(
                            f"Failed to calculate pos/neg counts from metadata: {e}"
                        )

            if is_multilabel:
                pos = "N/A (multilabel)"
                neg = "N/A (multilabel)"

            if total == 0:
                print(
                    f"[SpectralLightningDataModule] setup: split='{split}' - no labeled examples found (metadata)."
                )
            else:
                print(
                    f"[SpectralLightningDataModule] setup: split='{split}' total={total} positives={pos} negatives={neg} (loaded from metadata)"
                )
            # store loaded metadata for external consumers (trainer, etc.)
            self.split_meta[split] = meta

        # load bounds (ensure exposed after resume)
        bounds_path = self.lmdb_dir / "bounds_meta.json"

        with open(bounds_path, "r") as fh:
            self.bounds = json.load(fh)
        print(f"[SpectralLightningDataModule] setup: Loaded bounds from {bounds_path}")

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] setup: END — took {elapsed:.3f}s")

    def train_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] train_dataloader: requested batch_size={batch_size or self.batch_size}"
        )

        effective_batch_size = batch_size or self.batch_size

        # Use molecule-exclusive sampler for Barlow Twins if requested
        if self.barlow_exclusive_batches:
            print(
                "[SpectralLightningDataModule] train_dataloader: Using MoleculeExclusiveSampler for Barlow Twins"
            )
            # Load mol_labels from split parquet for efficient grouping
            train_parquet_path = self.lmdb_dir / "train.parquet"
            if train_parquet_path.exists():
                train_df = pl.read_parquet(train_parquet_path)
                mol_labels = train_df["mol_label"].to_list()
            else:
                mol_labels = None

            sampler = MoleculeExclusiveSampler(
                self.datasets["train"],
                batch_size=effective_batch_size,
                shuffle=True,
                drop_last=False,
                mol_labels=mol_labels,
            )

            if sampler.num_unique_molecules < effective_batch_size:
                print(
                    f"[SpectralLightningDataModule] train_dataloader: Warning: batch_size ({effective_batch_size}) > unique molecules ({sampler.num_unique_molecules}). "
                    f"Effective batch size will be {sampler.num_unique_molecules}."
                )

            dl = PyGDataLoader(
                self.datasets["train"],
                batch_sampler=sampler,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=True,
                pin_memory=True,
                multiprocessing_context="forkserver",
            )
        else:
            shuffle = True
            if self.data_config.sort_by_mass:
                print(
                    "[SpectralLightningDataModule] train_dataloader: Disabling shuffle because sort_by_mass is True"
                )
                shuffle = False

            # enable shuffling for training
            dl = PyGDataLoader(
                self.datasets["train"],
                batch_size=effective_batch_size,
                shuffle=shuffle,
                num_workers=4,
                prefetch_factor=4,
                # collate_fn=Batch.from_data_list,
                persistent_workers=True,
                pin_memory=True,
                multiprocessing_context="forkserver",
            )
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] train_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    def val_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] val_dataloader: requested batch_size={batch_size or self.batch_size}"
        )
        # do NOT shuffle validation dataloader (recommended)
        dl = PyGDataLoader(
            self.datasets["val"],
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=0,
            prefetch_factor=None,
            # collate_fn=Batch.from_data_list,
            persistent_workers=False,
        )
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] val_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    def test_dataloader(self, batch_size=None):
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] test_dataloader: requested batch_size={batch_size or self.batch_size}"
        )
        # do NOT shuffle test dataloader (recommended)
        dl = PyGDataLoader(
            self.datasets["test"],
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            num_workers=0,
            prefetch_factor=None,
            # collate_fn=Batch.from_data_list,
            persistent_workers=False,
        )
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] test_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    def add_annotation(self, df: pl.DataFrame) -> pl.DataFrame:
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] add_annotation: START (method={self.train_annotation})"
        )

        # Determine annotation type
        if self.train_annotation == "class":
            # If mol_annotation is "class" but no class_name is provided, we default to amphetamine
            # though this mode is now deprecated in favor of "all_classes" + training-time slicing.
            class_name = getattr(self.data_config, "class_name", "amphetamine")
            df = df.with_columns(
                pl.col("smiles")
                .map_batches(
                    function=lambda x: is_class_polars(x, class_name),
                    return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                    is_elementwise=True,
                )
                .over(pl.col("smiles"))
                .alias("mol_annotation")
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied class annotation for '{class_name}'"
            )

        elif self.train_annotation == "all_classes":
            df = df.with_columns(
                pl.col("smiles")
                .map_batches(
                    function=lambda x: is_all_classes_polars(x),
                    return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                    is_elementwise=True,
                )
                .alias("mol_annotation")
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied 'all_classes' annotation for {len(FLAT_CLASSES)} classes"
            )
        elif self.train_annotation == "fingerprint":
            params = self.data_config.fingerprint_params
            # Determine output shape
            n_bits = getattr(params, "n_bits", None)
            if n_bits is None:
                raise ValueError(
                    f"fingerprint_params must expose an 'n_bits' attribute when mol_annotation='fingerprint'. "
                    f"Got fingerprint_params: {params}"
                )

            df = df.with_columns(
                pl.col("smiles")
                .map_batches(
                    function=lambda x: get_fingerprint_polars(x, params),
                    return_dtype=pl.Array(inner=pl.Int8, shape=(n_bits,)),
                    is_elementwise=True,
                )
                .alias("mol_annotation")
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied 'fingerprint' annotation (size={n_bits})"
            )

        else:
            # Legacy or unknown
            # If someone passed "amphetamine" directly to mol_annotation (old config style), handle it
            if self.train_annotation == "amphetamine":
                # use class logic with amphetamine
                df = df.with_columns(
                    pl.col("smiles")
                    .map_batches(
                        function=lambda x: is_class_polars(x, "amphetamine"),
                        return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                        is_elementwise=True,
                    )
                    .over(pl.col("smiles"))
                    .alias("mol_annotation")
                )
                print(
                    "[SpectralLightningDataModule] add_annotation: Applied legacy 'amphetamine' annotation"
                )
            else:
                raise ValueError(f"Unknown annotation method: {self.train_annotation}")

        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] add_annotation: END — took {elapsed:.3f}s"
        )
        return df

    def _calculate_and_save_bounds(self, df: pl.DataFrame) -> dict:
        t0 = perf_counter()
        print("[SpectralLightningDataModule] Calculating and saving bounds...")

        bounds = {}
        if self.train_annotation == "fingerprint":
            print(
                "[SpectralLightningDataModule] train_annotation='fingerprint': Using full dataset for bounds calculation."
            )
            pos_class = df
            bounds["global"] = {
                "min_formula": pos_class.select(pl.col("Formula_array"))
                .to_series()
                .to_numpy()
                .min(axis=0)
                .tolist(),
                "max_formula": pos_class.select(pl.col("Formula_array"))
                .to_series()
                .to_numpy()
                .max(axis=0)
                .tolist(),
                "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
            }
        elif self.train_annotation == "class":
            print(
                "[SpectralLightningDataModule] train_annotation='class': Using positive class for bounds calculation."
            )
            pos_class = df.filter(pl.col("mol_annotation").arr.get(0) == 1.0)
            if pos_class.height > 0:
                bounds["global"] = {
                    "min_formula": pos_class.select(pl.col("Formula_array"))
                    .to_series()
                    .to_numpy()
                    .min(axis=0)
                    .tolist(),
                    "max_formula": pos_class.select(pl.col("Formula_array"))
                    .to_series()
                    .to_numpy()
                    .max(axis=0)
                    .tolist(),
                    "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                    "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
                }
            else:
                bounds["global"] = {
                    "min_formula": None,
                    "max_formula": None,
                    "min_dbe": None,
                    "max_dbe": None,
                }
        elif self.train_annotation == "all_classes":
            print(
                "[SpectralLightningDataModule] train_annotation='all_classes': Calculating bounds per top-level class."
            )
            top_levels = set(CLASS_TO_TOPLEVEL.values())
            for top_level in top_levels:
                general_class_name = top_level
                try:
                    idx = FLAT_CLASSES.index(general_class_name)
                except ValueError:
                    continue

                pos_class = df.filter(pl.col("mol_annotation").arr.get(idx) == 1.0)
                if pos_class.height > 0:
                    bounds[top_level] = {
                        "min_formula": pos_class.select(pl.col("Formula_array"))
                        .to_series()
                        .to_numpy()
                        .min(axis=0)
                        .tolist(),
                        "max_formula": pos_class.select(pl.col("Formula_array"))
                        .to_series()
                        .to_numpy()
                        .max(axis=0)
                        .tolist(),
                        "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                        "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
                    }
                else:
                    bounds[top_level] = {
                        "min_formula": None,
                        "max_formula": None,
                        "min_dbe": None,
                        "max_dbe": None,
                    }

        bounds_path = self.lmdb_dir / "bounds_meta.json"

        # Override with manually defined bounds if any
        if getattr(self.data_config, "per_class_elemental_bounds", None):
            for (
                class_name,
                custom_bounds,
            ) in self.data_config.per_class_elemental_bounds.items():
                if class_name in bounds:
                    print(
                        f"[SpectralLightningDataModule] Overriding bounds for '{class_name}' with custom values."
                    )
                    bounds[class_name].update(custom_bounds)
                else:
                    print(
                        f"[SpectralLightningDataModule] Adding custom bounds for '{class_name}'."
                    )
                    bounds[class_name] = custom_bounds

        # Add per-class max_mass to bounds
        per_class_max_mass = getattr(self.data_config, "per_class_max_mass", None)
        if per_class_max_mass:
            for class_name, max_mass in per_class_max_mass.items():
                if class_name in bounds:
                    bounds[class_name]["max_mass"] = max_mass
                    print(
                        f"[SpectralLightningDataModule] Adding max_mass={max_mass} to bounds for '{class_name}'."
                    )
                else:
                    bounds[class_name] = {"max_mass": max_mass}
                    print(
                        f"[SpectralLightningDataModule] Creating bounds entry for '{class_name}' with max_mass={max_mass}."
                    )

        with open(bounds_path, "w") as f:
            json.dump(bounds, f, indent=2)
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] Saved bounds to {bounds_path} — took {elapsed:.3f}s"
        )
        return bounds

    def restrict_negatives_to_positive_bounds(
        self, df: pl.DataFrame, bounds: dict, filter_rows: bool = True
    ) -> pl.DataFrame:
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: START (filter_rows={filter_rows})"
        )

        if self.train_annotation == "fingerprint":
            return df

        if self.train_annotation == "class":
            glob_bounds = bounds.get("global", {})
            min_formula = glob_bounds.get("min_formula")
            max_formula = glob_bounds.get("max_formula")
            min_dbe = glob_bounds.get("min_dbe")
            max_dbe = glob_bounds.get("max_dbe")
            max_mass = glob_bounds.get("max_mass")

            if any(b is None for b in [min_formula, max_formula, min_dbe, max_dbe]):
                df = df.with_columns(
                    pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))).alias(
                        "possible_targets"
                    )
                )
                return df

            is_pos = pl.col("mol_annotation").arr.get(0) == 1.0
            is_in_bounds = pl.col("Formula_array").map_elements(
                lambda arr: np.all(arr >= min_formula) and np.all(arr <= max_formula),
                return_dtype=pl.Boolean,
            ) & pl.col("DBE").is_between(min_dbe, max_dbe)

            if max_mass is not None:
                is_in_bounds = is_in_bounds & (pl.col("precursor_mass") <= max_mass)

            df = df.with_columns(
                pl.when(is_in_bounds)
                .then(pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))))
                .otherwise(pl.lit([0.0, 0.0], dtype=pl.Array(pl.Float32, shape=(2,))))
                .alias("possible_targets")
            )

            if filter_rows:
                filtered_df = df.filter(is_pos | is_in_bounds)
            else:
                filtered_df = df

            elapsed = perf_counter() - t0
            print(
                f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: END (rows reduced from {df.height} to {filtered_df.height}) — took {elapsed:.3f}s"
            )
            return filtered_df

        elif self.train_annotation == "all_classes":

            def get_possible_targets(arr, dbe, mass):
                pt = [0.0] * len(FLAT_CLASSES)
                for i, class_name in enumerate(FLAT_CLASSES):
                    top_level = CLASS_TO_TOPLEVEL.get(class_name)
                    cbounds = bounds.get(top_level, {})
                    if not cbounds or cbounds.get("min_formula") is None:
                        pt[i] = 1.0  # If no bounds, assume possible
                    else:
                        min_f = cbounds["min_formula"]
                        max_f = cbounds["max_formula"]
                        min_d = cbounds["min_dbe"]
                        max_d = cbounds["max_dbe"]
                        max_m = cbounds.get("max_mass")

                        in_formula_bounds = np.all(arr >= min_f) and np.all(
                            arr <= max_f
                        )
                        in_dbe_bounds = min_d <= dbe <= max_d
                        in_mass_bounds = max_m is None or mass <= max_m

                        if in_formula_bounds and in_dbe_bounds and in_mass_bounds:
                            pt[i] = 1.0
                return pt

            df = df.with_columns(
                pl.struct(["Formula_array", "DBE", "precursor_mass"])
                .map_batches(
                    lambda x: pl.Series(
                        [
                            get_possible_targets(
                                row["Formula_array"], row["DBE"], row["precursor_mass"]
                            )
                            for row in x
                        ],
                        dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                    ),
                    return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                    is_elementwise=True,
                )
                .alias("possible_targets")
            )

            if filter_rows:
                filtered_df = df.filter(
                    (pl.col("possible_targets").arr.sum() > 0)
                    | (pl.col("mol_annotation").arr.sum() > 0)
                )

                for i, class_name in enumerate(FLAT_CLASSES):
                    pos_count = filtered_df.filter(
                        pl.col("mol_annotation").arr.get(i) == 1.0
                    ).height
                    in_bounds = filtered_df.filter(
                        pl.col("possible_targets").arr.get(i) == 1.0
                    ).height
                    print(
                        f"  Class {class_name}: {pos_count} positive, {in_bounds} in bounds"
                    )
            else:
                filtered_df = df

            elapsed = perf_counter() - t0
            print(
                f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: END (rows reduced from {df.height} to {filtered_df.height}) — took {elapsed:.3f}s"
            )
            return filtered_df

    # @staticmethod
    # def is_in_bounds(formula_arrays, min_arr, max_arr):
    #     is_in_bounds = np.empty(len(formula_arrays), dtype=bool)
    #     formula_arrays = np.array(formula_arrays)
    #     for i in range(len(formula_arrays)):
    #         if np.all(np.greater_equal(formula_arrays[i],min_arr))  and np.all(np.greater_equal(max_arr,formula_arrays[i])):
    #             is_in_bounds[i] = True
    #         else:
    #             is_in_bounds[i] = False
    #     return is_in_bounds

    @staticmethod
    def compute_featurizer_meta(df: pl.DataFrame, formula_length: int):
        """
        Compute featurizer metadata using only the precursor 'Formula_array' (no fragment explosion).
        Returns dict with formula_length, norm_vec_formula_elements, max_dbe_val, max_intensity.
        """
        # precursor max across Formula_array (no fragment usage)
        prec_max = (
            df.select(pl.col("Formula_array"))
            .to_series()
            .to_numpy()
            .max(axis=0)
            .astype(float)
        )
        if prec_max.shape != (formula_length,):
            print(
                f"[debug] prec_max.shape={prec_max.shape}, formula_length={formula_length}"
            )
            # If shape is (N, something), it means to_numpy() returned object array or something else.
            # Inspect first element
            first_elem = (
                df.select(pl.col("Formula_array")).head(1).to_series().to_list()[0]
            )
            print(
                f"[debug] First element of Formula_array: {first_elem} (len={len(first_elem)})"
            )

        if prec_max.shape != (formula_length,):
            raise ValueError(
                f"Formula length mismatch! Config expects {formula_length}, but data has {prec_max.shape[0]} elements. "
                f"Please update formula_length in your config (src/config.py or json configs) to {prec_max.shape[0]}."
            )
        norm_vec = list(prec_max)
        max_dbe = df.select(pl.col("DBE")).max().item(row=0, column=0)

        # intensities are normalized in pipeline; keep diagnostic default 1.0
        max_intensity = 1.0

        return {
            "formula_length": formula_length,
            "norm_vec_formula_elements": norm_vec,
            "max_dbe_val": float(max_dbe),
            "max_intensity": float(max_intensity),
        }
