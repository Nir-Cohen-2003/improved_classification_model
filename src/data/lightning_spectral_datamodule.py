import gc
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Optional

import lightning as pl_lightning
import numpy as np
import polars as pl
import torch
from torch_geometric.data import Batch, Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader

from ..configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from .batch_utils import MoleculeExclusiveSampler
from .cache_validation import delete_split_files, validate_existing_data
from .data_preprocessing import apply_bounds_filter, prepare_spectral_library
from .dataset_splitting import (
    split_by_given_column_balanced_positives,
    split_by_given_column_multilabel_stratified,
    split_by_mces,
    split_by_mces_stratified,
)
from .graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from .lmdb_graph_ops import (
    build_full_graphs,
    compute_split_metadata,
    split_graphs_to_lmdb,
)
from .logging_utils import log_call, log_function
from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    FLAT_CLASSES,
    annotation_column_name,
    is_all_classes_polars,
)
from .run_dir_manager import select_or_create_run_dir
from .schemas import validate_dataframe
from .target_generation import (
    add_annotation,
    calculate_and_save_bounds,
    restrict_negatives_to_positive_bounds,
)

logger = logging.getLogger(__name__)


class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str | Path,
        pubchem_path: str | Path | None,
        data_config: EncoderPretrainDataConfig | FinetuneDataConfig,
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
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
        self.barlow_exclusive_batches = barlow_exclusive_batches

        # Annotation configuration for graph/target separation
        # Priority: 1) explicit train_annotation, 2) first item from annotations_to_generate
        if train_annotation:
            self.train_annotation = train_annotation
        elif (
            data_config.annotations_to_generate
            and data_config.annotations_to_generate
        ):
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
        with log_call(
            "select_or_create_run_dir",
            base_lmdb_dir=str(self._base_lmdb_dir),
            spectral_library_path=str(self.spectral_library_path),
            train_annotation=self.train_annotation,
        ):
            run_dirs = select_or_create_run_dir(
                self._base_lmdb_dir,
                self.data_config,
                self.spectral_library_path,
                self.train_annotation,
            )
        self.graph_dir = run_dirs["graph_dir"]
        self.split_dir = run_dirs["split_dir"]
        self.lmdb_dir = run_dirs["lmdb_dir"]

        # worker / batch sizing will be computed automatically at runtime based on data size and CPUs
        # (do not rely on fixed settings in constructor)
        self.lmdb_paths = {
            "train": self.split_dir / "train.lmdb",
            "val": self.split_dir / "val.lmdb",
            "test": self.split_dir / "test.lmdb",
        }
        self.full_graphs_path = self.graph_dir / "full_graphs.lmdb"
        self.datasets = {}
        # expose bounds (loaded / computed)
        self.bounds: dict | None = None
        # track whether prepare_data has already completed successfully
        self._prepare_data_done = False

        print(
            f"[SpectralLightningDataModule] __init__ completed — split_column={self.split_column}, "
            f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}"
        )

    @log_function
    def _prepare_data_granular(self, validation: dict, t0: float):
        """
        Perform granular regeneration of only invalid splits.

        Assumes full_graphs.lmdb and base splits are valid.
        Reconstructs missing target parquets from base splits and regenerates
        split LMDBs as needed.
        """
        print(
            "[SpectralLightningDataModule] _prepare_data_granular: Reconstructing from base splits..."
        )

        # Ensure base splits exist (they may have been removed or created by an older run)
        _ = self._prepare_base_graphs_if_needed()

        # Re-validate after base graphs may have been created. The validation
        # dict passed from prepare_data is stale — it was computed BEFORE
        # _prepare_base_graphs_if_needed() ran and may falsely mark splits as
        # invalid even though they were just created.
        with log_call("validate_existing_data", lmdb_dir=str(self.lmdb_dir)):
            validation = validate_existing_data(
                self.lmdb_dir,
                self.lmdb_paths,
                self.full_graphs_path,
                self.data_config,
                self.train_annotation,
            )

        # Load base dataset for column access (formulas, etc.)
        base_dataset_path = self.graph_dir / "base_dataset.parquet"
        if not base_dataset_path.exists():
            raise FileNotFoundError(
                f"Base dataset not found at {base_dataset_path}. "
                f"Cannot perform granular regeneration without base files."
            )
        with log_call("pl.read_parquet", path=str(base_dataset_path)):
            base_df = pl.read_parquet(base_dataset_path)

        # Set bounds from existing file (only for class-based training)
        if self.train_annotation in ("class", "all_classes"):
            bounds_path = self.lmdb_dir / "bounds_meta.json"
            if bounds_path.exists():
                with open(bounds_path, "r") as fh:
                    self.bounds = json.load(fh)

        # Load featurizer_meta
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        if featurizer_meta_path.exists():
            with open(featurizer_meta_path, "r") as fh:
                featurizer_meta = json.load(fh)
        else:
            graph_type = self.data_config.graph_type
            featurizer_meta = self.compute_featurizer_meta(
                base_df, self.data_config.formula_length, graph_type
            )
            with open(featurizer_meta_path, "w") as fh:
                json.dump(featurizer_meta, fh)

        # Determine which splits need regeneration
        splits_to_regenerate = []
        for split in ["train", "val", "test"]:
            parquet_valid = validation["valid"].get(f"{split}_parquet", False)
            lmdb_valid = validation["valid"].get(f"{split}_lmdb", False)
            meta_valid = validation["valid"].get(f"{split}_meta", False)

            # train, val, and test are all required
            if not (parquet_valid and lmdb_valid and meta_valid):
                splits_to_regenerate.append(split)

        if not splits_to_regenerate:
            print(
                "[SpectralLightningDataModule] _prepare_data_granular: No splits need regeneration."
            )
            elapsed = perf_counter() - t0
            print(
                f"[SpectralLightningDataModule] prepare_data: END (granular, nothing to do) — took {elapsed:.3f}s"
            )
            return

        print(
            f"[SpectralLightningDataModule] _prepare_data_granular: Regenerating splits: {splits_to_regenerate}"
        )

        # Delete invalid split files
        for split in splits_to_regenerate:
            lmdb_valid = validation["valid"].get(f"{split}_lmdb", False)
            with log_call("delete_split_files", split=split, delete_lmdb=not lmdb_valid):
                delete_split_files(
                    self.lmdb_dir, self.lmdb_paths, split, delete_lmdb=not lmdb_valid
                )

        # Reconstruct all splits from base splits (source of truth)
        train_df = None
        val_df = None
        test_df = None

        def get_split_from_base(split_name: str):
            base_path = self.split_dir / f"{split_name}_base.parquet"
            if not base_path.exists():
                if split_name == "val":
                    return None
                raise FileNotFoundError(
                    f"Base split {base_path} not found. "
                    f"Cannot reconstruct {split_name} without base splits."
                )
            with log_call("pl.read_parquet", path=str(base_path)):
                base_split_df = pl.read_parquet(base_path)
            keys = base_split_df[self.split_column].unique()
            return base_df.filter(pl.col(self.split_column).is_in(keys))

        if "train" in splits_to_regenerate:
            train_df = get_split_from_base("train")
        else:
            with log_call(
                "pl.read_parquet", path=str(self.lmdb_dir / "train.parquet")
            ):
                train_df = pl.read_parquet(self.lmdb_dir / "train.parquet")
        if "val" in splits_to_regenerate:
            val_df = get_split_from_base("val")
        else:
            val_path = self.lmdb_dir / "val.parquet"
            if val_path.exists():
                with log_call("pl.read_parquet", path=str(val_path)):
                    val_df = pl.read_parquet(val_path)
        if "test" in splits_to_regenerate:
            test_df = get_split_from_base("test")
        else:
            with log_call(
                "pl.read_parquet", path=str(self.lmdb_dir / "test.parquet")
            ):
                test_df = pl.read_parquet(self.lmdb_dir / "test.parquet")

        # Sort training data if configured
        if self.data_config.sort_by_mass and train_df is not None:
            train_df = train_df.sort(["precursor_mass", "mol_label"])

        # Add annotations for regenerated splits
        required_annotations = (
            self.data_config.annotations_to_generate or [self.train_annotation]
        )
        if self.train_annotation not in required_annotations:
            required_annotations.append(self.train_annotation)

        for ann in required_annotations:
            ann_col = annotation_column_name(ann)
            for split_name, split_df in [
                ("train", train_df),
                ("val", val_df),
                ("test", test_df),
            ]:
                if split_df is not None and ann_col not in split_df.columns:
                    print(
                        f"[SpectralLightningDataModule] _prepare_data_granular: Computing '{ann}' for {split_name}..."
                    )
                    if split_name == "train":
                        train_df = add_annotation(split_df, ann, self.data_config)
                    elif split_name == "val":
                        val_df = add_annotation(split_df, ann, self.data_config)
                    elif split_name == "test":
                        test_df = add_annotation(split_df, ann, self.data_config)

        # Apply bounds for class-based training
        if self.train_annotation in ("class", "all_classes"):
            if train_df is not None:
                bounds = calculate_and_save_bounds(
                    train_df,
                    self.train_annotation,
                    self.data_config,
                    self.lmdb_dir / "bounds_meta.json",
                )
                self.bounds = bounds
            else:
                self.bounds = {}
                bounds = {}
            for split_name, split_df in [
                ("train", train_df),
                ("val", val_df),
                ("test", test_df),
            ]:
                if split_df is not None:
                    if split_name == "train":
                        train_df = restrict_negatives_to_positive_bounds(
                            split_df, self.train_annotation, bounds
                        )
                    elif split_name == "val":
                        val_df = restrict_negatives_to_positive_bounds(
                            split_df, self.train_annotation, bounds
                        )
                    elif split_name == "test":
                        test_df = restrict_negatives_to_positive_bounds(
                            split_df, self.train_annotation, bounds
                        )

        # Validate and save regenerated split parquets
        formula_length = self.data_config.formula_length
        print(
            "[SpectralLightningDataModule] _prepare_data_granular: Saving regenerated split parquets..."
        )
        for split, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split in splits_to_regenerate and split_df is not None:
                # Pre-write validation
                errors = validate_dataframe(
                    split_df,
                    self.train_annotation,
                    formula_length,
                    file_path=f"{split} (pre-write)",
                    is_split=True,
                )
                if errors:
                    raise ValueError(
                        f"Validation failed for {split} DataFrame before writing:\n"
                        + "\n".join(f"  - {e}" for e in errors)
                    )

                # Write parquet
                split_path = self.lmdb_dir / f"{split}.parquet"
                with log_call(
                    "df.write_parquet",
                    path=str(split_path),
                    shape=(split_df.height, split_df.width),
                ):
                    split_df.write_parquet(split_path)

                # Post-write validation
                with log_call("pl.read_parquet", path=str(split_path)):
                    split_check = pl.read_parquet(split_path)
                errors = validate_dataframe(
                    split_check,
                    self.train_annotation,
                    formula_length,
                    file_path=str(split_path),
                    is_split=True,
                )
                if errors:
                    raise ValueError(
                        f"Post-write validation failed for {split_path}:\n"
                        + "\n".join(f"  - {e}" for e in errors)
                    )
                print(
                    f"[SpectralLightningDataModule] _prepare_data_granular: Saved and validated {split}.parquet"
                )

        # Split graphs from full_graphs.lmdb for regenerated splits
        print(
            "[SpectralLightningDataModule] _prepare_data_granular: Splitting graphs from full_graphs.lmdb..."
        )
        sid_to_idx = None
        for split, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if (
                split in splits_to_regenerate
                and split_df is not None
                and len(split_df) > 0
            ):
                with log_call(
                    "split_graphs_to_lmdb",
                    split=split,
                    n_rows=len(split_df),
                    lmdb_path=str(self.lmdb_paths[split]),
                ):
                    sid_to_idx = split_graphs_to_lmdb(
                        split,
                        split_df,
                        self.full_graphs_path,
                        self.lmdb_paths[split],
                        self.train_annotation,
                        self.lmdb_dir,
                        save_meta=True,
                        sid_to_idx=sid_to_idx,
                    )

        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] prepare_data: END (granular) — took {elapsed:.3f}s"
        )

    @log_function
    def _prepare_base_graphs_if_needed(self) -> pl.DataFrame:
        base_parquet_path = self.graph_dir / "base_dataset.parquet"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        train_base_path = self.split_dir / "train_base.parquet"
        test_base_path = self.split_dir / "test_base.parquet"

        base_graphs_exist = (
            base_parquet_path.exists()
            and self.full_graphs_path.exists()
            and featurizer_meta_path.exists()
        )
        splits_exist = train_base_path.exists() and test_base_path.exists()

        if base_graphs_exist and splits_exist:
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Base graphs and splits already exist. Loading base dataset..."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                return pl.read_parquet(base_parquet_path)

        t_prep = perf_counter()

        if base_graphs_exist and not splits_exist:
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Base graphs exist but base splits are missing. Computing splits..."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)

            # Compute universal_all_classes if not present
            if "universal_all_classes" not in df.columns:
                print(
                    "[SpectralLightningDataModule] _prepare_base_graphs: Computing universal class annotations for stratification."
                )
                df = df.with_columns(
                    is_all_classes_polars(df["smiles"]).alias("universal_all_classes")
                )
                with log_call(
                    "df.write_parquet",
                    path=str(base_parquet_path),
                    shape=(df.height, df.width),
                ):
                    df.write_parquet(base_parquet_path)
        else:
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Building base graphs and dataset..."
            )

            with log_call(
                "pl.read_parquet", path=str(self.spectral_library_path)
            ):
                df = pl.read_parquet(self.spectral_library_path)

            # Check if we are loading nist_mspec format (by checking for a characteristic column)
            if "molecular_formula_array" in df.columns:
                print(
                    "[SpectralLightningDataModule] _prepare_base_graphs: Detected nist_mspec schema, applying renames and transformations."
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
                df = df.with_columns(
                    pl.col("base_inchikey").rle_id().alias("mol_label"),
                    pl.col("clean_spectrum_intensity")
                    .list.len()
                    .alias("num_clean_peaks"),
                )
                if "spectrum_id" not in df.columns:
                    df = df.with_row_index("spectrum_id")
            else:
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
                        f"Input dataframe missing required columns: {missing_cols}"
                    )

                if "mol_label" not in df.columns:
                    print(
                        "[SpectralLightningDataModule] _prepare_base_graphs: generating mol_label from base_inchikey using rle_id()"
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
                    df = df.with_row_index("spectrum_id")

            if "NIST_ID" in df.columns:  # NIST
                df = df.rename(
                    {"NIST_ID": "spectrum_id", "PrecursorMZ": "precursor_mass"}
                )

            if "Ion_mode" in df.columns:
                target_mode = self.data_config.ion_mode
                print(
                    f"[SpectralLightningDataModule] _prepare_base_graphs: Filtering for Ion_mode='{target_mode}'"
                )
                initial_count = df.height
                df = df.filter(pl.col("Ion_mode") == target_mode)
                print(
                    f"[SpectralLightningDataModule] _prepare_base_graphs: Filtered from {initial_count} to {df.height} rows based on Ion_mode."
                )
            else:
                print(
                    "[SpectralLightningDataModule] WARNING: 'Ion_mode' column not found, skipping ion mode filtering."
                )

            if "FEATURE_ID" in df.columns:  # MSnLib
                raise NotImplementedError(
                    "MSnLib support not implemented yet- need to find a spectrum key to use there"
                )

            df = prepare_spectral_library(spectral_library=df)

            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Computing universal class annotations for stratification."
            )
            df = df.with_columns(
                is_all_classes_polars(df["smiles"]).alias("universal_all_classes")
            )

            # Save base dataset
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Saving base dataset..."
            )
            with log_call(
                "df.write_parquet",
                path=str(base_parquet_path),
                shape=(df.height, df.width),
            ):
                df.write_parquet(base_parquet_path)

            # Compute featurizer meta
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Computing featurizer metadata..."
            )
            graph_type = self.data_config.graph_type
            formula_length = self.data_config.formula_length
            featurizer_meta = self.compute_featurizer_meta(
                df, formula_length, graph_type
            )
            with open(featurizer_meta_path, "w") as fh:
                json.dump(featurizer_meta, fh)

            # Build full graphs
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Building full_graphs.lmdb..."
            )
            with log_call(
                "build_full_graphs",
                n_rows=len(df),
                path=str(self.full_graphs_path),
            ):
                build_full_graphs(df, self.data_config, self.full_graphs_path)

        print(
            "[SpectralLightningDataModule] _prepare_base_graphs: Splitting dataset..."
        )
        if self.data_config.existing_split_dir:
            existing_dir = Path(self.data_config.existing_split_dir)
            print(
                f"[SpectralLightningDataModule] _prepare_base_graphs: Using existing splits from {existing_dir}"
            )

            def get_split_from_existing(split_name: str):
                split_path = existing_dir / f"{split_name}_base.parquet"
                if not split_path.exists():
                    if split_name == "val":
                        return None
                    raise FileNotFoundError(f"Existing split {split_path} not found.")
                with log_call("pl.read_parquet", path=str(split_path)):
                    existing_split_df = pl.read_parquet(split_path)
                keys = existing_split_df[self.split_column].unique()
                return df.filter(pl.col(self.split_column).is_in(keys))

            train_df = get_split_from_existing("train")
            val_df = get_split_from_existing("val")
            test_df = get_split_from_existing("test")
        elif self.data_config.splitting_method == "multilabel_stratified":
            train_df, val_df, test_df = split_by_given_column_multilabel_stratified(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )
        elif self.data_config.splitting_method == "mces":
            train_df, val_df, test_df = split_by_mces(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                initial_distinction_threshold=self.data_config.mces_initial_threshold,
                min_distinction_threshold=self.data_config.mces_min_threshold,
                min_ratio=self.data_config.mces_min_ratio,
            )
        elif self.data_config.splitting_method == "mces_stratified":
            train_df, val_df, test_df = split_by_mces_stratified(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
                initial_distinction_threshold=self.data_config.mces_initial_threshold,
                min_distinction_threshold=self.data_config.mces_min_threshold,
                min_ratio=self.data_config.mces_min_ratio,
            )
        else:
            train_df, val_df, test_df = split_by_given_column_balanced_positives(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )

        if not self.data_config.existing_split_dir:
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Saving base splits..."
            )
            if train_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "train_base.parquet"),
                    shape=(train_df.height, train_df.width),
                ):
                    train_df.write_parquet(self.split_dir / "train_base.parquet")
            if val_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "val_base.parquet"),
                    shape=(val_df.height, val_df.width),
                ):
                    val_df.write_parquet(self.split_dir / "val_base.parquet")
            if test_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "test_base.parquet"),
                    shape=(test_df.height, test_df.width),
                ):
                    test_df.write_parquet(self.split_dir / "test_base.parquet")
        else:
            print(
                "[SpectralLightningDataModule] _prepare_base_graphs: Using existing split, skipping base split save."
            )

        print(
            "[SpectralLightningDataModule] _prepare_base_graphs: Splitting graphs to train/val/test.lmdb from base full_graphs.lmdb..."
        )
        sid_to_idx = None
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split_df is not None and len(split_df) > 0:
                with log_call(
                    "split_graphs_to_lmdb",
                    split=split_name,
                    n_rows=len(split_df),
                    lmdb_path=str(self.lmdb_paths[split_name]),
                ):
                    sid_to_idx = split_graphs_to_lmdb(
                        split_name,
                        split_df,
                        self.full_graphs_path,
                        self.lmdb_paths[split_name],
                        self.train_annotation,
                        self.lmdb_dir,
                        save_meta=False,
                        sid_to_idx=sid_to_idx,
                    )

        prep_elapsed = perf_counter() - t_prep
        print(
            f"[SpectralLightningDataModule] _prepare_base_graphs: Base preparation complete — took {prep_elapsed:.3f}s"
        )
        return df

    @log_function
    def prepare_data(self):
        if self._prepare_data_done:
            print(
                "[SpectralLightningDataModule] prepare_data: Already prepared, skipping."
            )
            return

        t0 = perf_counter()
        print("[SpectralLightningDataModule] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        bounds_path = self.lmdb_dir / "bounds_meta.json"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"

        # Validate existing data
        print(
            "[SpectralLightningDataModule] prepare_data: Validating existing data..."
        )
        with log_call("validate_existing_data", lmdb_dir=str(self.lmdb_dir)):
            validation = validate_existing_data(
                self.lmdb_dir,
                self.lmdb_paths,
                self.full_graphs_path,
                self.data_config,
                self.train_annotation,
            )
        all_valid = all(validation["valid"].values())

        if all_valid:
            needs_bounds = self.train_annotation in ("class", "all_classes")
            metadata_ready = (
                featurizer_meta_path.exists()
                and (not needs_bounds or bounds_path.exists())
            )
            if metadata_ready:
                # Check if all required annotations are present in existing files
                required_annotations = (
                    self.data_config.annotations_to_generate or [self.train_annotation]
                )
                if self.train_annotation not in required_annotations:
                    required_annotations.append(self.train_annotation)

                train_path = self.lmdb_dir / "train.parquet"
                missing_annotations = []
                if train_path.exists():
                    with log_call("pl.read_parquet", path=str(train_path)):
                        existing_train = pl.read_parquet(train_path)
                    for ann in required_annotations:
                        ann_col = annotation_column_name(ann)
                        if ann_col not in existing_train.columns:
                            missing_annotations.append(ann)

                if not missing_annotations:
                    print(
                        "[SpectralLightningDataModule] prepare_data: All data files valid with all required annotations. Skipping generation."
                    )
                    elapsed = perf_counter() - t0
                    print(
                        f"[SpectralLightningDataModule] prepare_data: END (skipped) — took {elapsed:.3f}s"
                    )
                    self._prepare_data_done = True
                    return
                else:
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Data files valid but missing annotations: {missing_annotations}. Will add them."
                    )
                    # Fall through to generation logic which will load existing data and add missing annotations
            else:
                print(
                    f"[SpectralLightningDataModule] prepare_data: Data files valid but metadata files missing. "
                    f"bounds_exists={bounds_path.exists()}, featurizer_meta_exists={featurizer_meta_path.exists()}, "
                    f"needs_bounds={needs_bounds}"
                )
                # Regenerate missing metadata only
                if not featurizer_meta_path.exists():
                    print(
                        "[SpectralLightningDataModule] prepare_data: Regenerating featurizer metadata..."
                    )
                    base_dataset_path = self.graph_dir / "base_dataset.parquet"
                    with log_call("pl.read_parquet", path=str(base_dataset_path)):
                        df = pl.read_parquet(base_dataset_path)
                    graph_type = self.data_config.graph_type
                    featurizer_meta = self.compute_featurizer_meta(
                        df, self.data_config.formula_length, graph_type
                    )
                    with open(featurizer_meta_path, "w") as fh:
                        json.dump(featurizer_meta, fh)
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Wrote featurizer metadata to {featurizer_meta_path}"
                    )
                if needs_bounds and not bounds_path.exists():
                    print(
                        "[SpectralLightningDataModule] prepare_data: Regenerating bounds metadata..."
                    )
                    train_path = self.lmdb_dir / "train.parquet"
                    with log_call("pl.read_parquet", path=str(train_path)):
                        train_df = pl.read_parquet(train_path)
                    bounds = calculate_and_save_bounds(
                        train_df,
                        self.train_annotation,
                        self.data_config,
                        bounds_path,
                    )
                    self.bounds = bounds
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Wrote bounds metadata to {bounds_path}"
                    )
                elapsed = perf_counter() - t0
                print(
                    f"[SpectralLightningDataModule] prepare_data: END (metadata only) — took {elapsed:.3f}s"
                )
                self._prepare_data_done = True
                return

        if validation["invalid_reasons"]:
            print(
                "[SpectralLightningDataModule] prepare_data: Validation issues found:"
            )
            for file_path, errors in validation["invalid_reasons"].items():
                for error in errors:
                    print(f"  - {file_path}: {error}")

        if validation["needs_full_regeneration"]:
            print(
                "[SpectralLightningDataModule] prepare_data: Core data files invalid. Performing full target regeneration."
            )
        elif validation["invalid_reasons"]:
            # SAFETY GUARD: Granular regeneration assumes full_graphs.lmdb is valid.
            # If full_graphs.lmdb itself is invalid (corrupted, unreadable), we
            # MUST do full regeneration instead. Only proceed with granular if
            # full_graphs is valid and only split files are missing/invalid.
            full_graphs_invalid = not validation["valid"].get("full_graphs", True)
            if full_graphs_invalid:
                print(
                    "[SpectralLightningDataModule] prepare_data: full_graphs.lmdb is invalid. "
                    "Granular regeneration requires valid full_graphs.lmdb. "
                    "Performing full target regeneration instead."
                )
                # Force full regeneration by continuing past this block
            else:
                print(
                    "[SpectralLightningDataModule] prepare_data: Some splits invalid/missing. Performing granular regeneration."
                )
                self._prepare_data_granular(validation, t0)
                self._prepare_data_done = True
                return
        else:
            # Should not happen because of all_valid check above
            pass

        # Phase 1: Base Graph Generation & Base Split Loading
        # The base graphs phase now splits the dataset and saves *_base.parquet files
        _ = self._prepare_base_graphs_if_needed()

        # Determine all required annotations (data_config might have annotations_to_generate)
        required_annotations = (
            self.data_config.annotations_to_generate or [self.train_annotation]
        )
        if self.train_annotation not in required_annotations:
            required_annotations.append(self.train_annotation)

        # Load splits: prefer checkpoint, then existing target parquet, then base
        # Checkpoints preserve all base columns + annotations computed so far,
        # allowing crash recovery without recomputing from scratch.
        print("[SpectralLightningDataModule] prepare_data: Loading splits...")
        splits = {}
        for split_name in ["train", "val", "test"]:
            checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
            target_path = self.lmdb_dir / f"{split_name}.parquet"
            base_path = self.split_dir / f"{split_name}_base.parquet"

            if checkpoint_path.exists():
                with log_call("pl.read_parquet", path=str(checkpoint_path)):
                    splits[split_name] = pl.read_parquet(checkpoint_path)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Loaded checkpoint for {split_name} "
                    f"({splits[split_name].height} rows, columns={splits[split_name].columns})"
                )
            elif target_path.exists():
                # Target parquet may be missing smiles (dropped for space), which we need
                # to add new annotations. If smiles is missing, fall back to base.
                with log_call("pl.read_parquet", path=str(target_path)):
                    existing_df = pl.read_parquet(target_path)
                if "smiles" in existing_df.columns:
                    splits[split_name] = existing_df
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Loaded existing target for {split_name} "
                        f"({splits[split_name].height} rows)"
                    )
                else:
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Existing target for {split_name} missing 'smiles', "
                        f"falling back to base."
                    )
                    if base_path.exists():
                        with log_call("pl.read_parquet", path=str(base_path)):
                            splits[split_name] = pl.read_parquet(base_path)
                    else:
                        splits[split_name] = None
            elif base_path.exists():
                with log_call("pl.read_parquet", path=str(base_path)):
                    splits[split_name] = pl.read_parquet(base_path)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Loaded base split for {split_name} "
                    f"({splits[split_name].height} rows)"
                )
            else:
                splits[split_name] = None

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        print(
            f"[SpectralLightningDataModule] prepare_data: Generating annotations: {required_annotations}"
        )
        for ann in required_annotations:
            ann_col = annotation_column_name(ann)
            needs_computation = False
            for split_name, split_df in splits.items():
                if split_df is not None and ann_col not in split_df.columns:
                    needs_computation = True
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Computing '{ann}' for {split_name}..."
                    )
                    splits[split_name] = add_annotation(split_df, ann, self.data_config)
                elif split_df is not None:
                    print(
                        f"[SpectralLightningDataModule] prepare_data: '{ann}' already present in {split_name}, skipping."
                    )

            if needs_computation:
                # Save checkpoint after each annotation so crashes don't lose progress
                for split_name, split_df in splits.items():
                    if split_df is not None:
                        checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
                        with log_call(
                            "df.write_parquet",
                            path=str(checkpoint_path),
                            shape=(split_df.height, split_df.width),
                        ):
                            split_df.write_parquet(checkpoint_path)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Checkpoint saved after '{ann}'."
                )

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # Compute bounds on TRAIN split only (if required)
        if self.train_annotation in ("class", "all_classes"):
            if train_df is not None:
                bounds = calculate_and_save_bounds(
                    train_df,
                    self.train_annotation,
                    self.data_config,
                    bounds_path,
                )
                self.bounds = bounds
            else:
                self.bounds = {}
                bounds = {}

            for split_name, split_df in splits.items():
                if split_df is not None:
                    splits[split_name] = restrict_negatives_to_positive_bounds(
                        split_df, self.train_annotation, bounds
                    )
            print(
                f"[SpectralLightningDataModule] prepare_data: Applied bounds mask to splits."
            )
        else:
            print(
                f"[SpectralLightningDataModule] prepare_data: train_annotation='{self.train_annotation}', skipping bounds filtering."
            )
            self.bounds = {}

        # Update references after mask
        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # Drop large unnecessary columns, keep only spectrum_id, smiles, mol_label, possible_targets, and requested annotations
        # We keep smiles so that future runs can add new annotations incrementally
        # without needing checkpoint files.
        # We keep mol_label because train_dataloader needs it for MoleculeExclusiveSampler.
        cols_to_keep = ["spectrum_id", "smiles", "mol_label"]
        has_pt = any(
            "possible_targets" in split_df.columns
            for split_df in splits.values()
            if split_df is not None
        )
        if has_pt:
            cols_to_keep.append("possible_targets")
        for ann in required_annotations:
            cols_to_keep.append(annotation_column_name(ann))

        for split_name, split_df in splits.items():
            if split_df is not None:
                splits[split_name] = split_df.select(
                    [c for c in cols_to_keep if c in split_df.columns]
                )

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # Write target parquets and compute metadata
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split_df is not None:
                # We skip old pre-write validation here because schemas.py might not expect missing columns
                # We save directly
                split_path = self.lmdb_dir / f"{split_name}.parquet"
                with log_call(
                    "df.write_parquet",
                    path=str(split_path),
                    shape=(split_df.height, split_df.width),
                ):
                    split_df.write_parquet(split_path)
                print(f"[SpectralLightningDataModule] prepare_data: Wrote {split_path}")

                # Compute metadata using the shared helper
                total = len(split_df)
                meta = compute_split_metadata(split_df, self.train_annotation, total)

                meta_path = self.lmdb_dir / f"{split_name}_meta.json"
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Wrote metadata for split='{split_name}' to {meta_path}"
                )

        # Clean up checkpoint files after successful completion to save disk space
        for split_name in ["train", "val", "test"]:
            checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                print(
                    f"[SpectralLightningDataModule] prepare_data: Cleaned up checkpoint {checkpoint_path}"
                )

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")
        self._prepare_data_done = True

    def _close_datasets(self):
        """Close any open LMDB environments to prevent 'already open' errors."""
        for split, dataset in list(self.datasets.items()):
            if dataset.lmdb_dataset is not None and dataset.lmdb_dataset.env is not None:
                env = dataset.lmdb_dataset.env
                env.close()
                dataset.lmdb_dataset.env = None
        self.datasets.clear()

    @log_function
    def setup(self, stage=None):
        # Prevent accumulation of open LMDB envs when setup is called multiple times
        self._close_datasets()

        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")
        # load featurizer metadata if present
        meta_path = self.graph_dir / "featurizer_meta.json"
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
            with log_call(
                "LMDBGraphDataset.open(split_lmdb)", path=str(self.lmdb_paths[split])
            ):
                base_dataset = LMDBGraphDataset(
                    str(self.lmdb_paths[split]), readonly=True
                )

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
            with log_call("pl.read_parquet", path=str(split_parquet_path)):
                annotation_df = pl.read_parquet(split_parquet_path)

            # Get annotation column name
            ann_col = annotation_column_name(self.train_annotation)

            # Check if annotation column exists - it should have been computed in prepare_data()
            if ann_col not in annotation_df.columns:
                available_cols = [
                    c for c in annotation_df.columns if "annotation" in c.lower()
                ]
                raise ValueError(
                    f"Annotation column '{ann_col}' not found in split data. "
                    f"This column should have been computed during prepare_data(). "
                    f"Available annotation-like columns: {available_cols}. "
                    f"Please run prepare_data() first or check your data configuration."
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
                        annotation_df = restrict_negatives_to_positive_bounds(
                            annotation_df, self.train_annotation, bounds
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

        # load bounds only for class-based training
        if self.train_annotation in ("class", "all_classes"):
            bounds_path = self.lmdb_dir / "bounds_meta.json"
            if bounds_path.exists():
                with open(bounds_path, "r") as fh:
                    self.bounds = json.load(fh)
                print(
                    f"[SpectralLightningDataModule] setup: Loaded bounds from {bounds_path}"
                )
            else:
                self.bounds = {}
                print(
                    f"[SpectralLightningDataModule] setup: No bounds file at {bounds_path}, using empty bounds."
                )
        else:
            self.bounds = {}

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] setup: END — took {elapsed:.3f}s")

    def teardown(self, stage=None):
        print(f"[SpectralLightningDataModule] teardown: START (stage={stage})")
        self._close_datasets()
        print(f"[SpectralLightningDataModule] teardown: END")

    def _ensure_datasets_loaded(self):
        """Re-run setup if datasets were cleared (e.g., after teardown)."""
        if not self.datasets:
            print(
                "[SpectralLightningDataModule] Datasets not loaded; calling setup()"
            )
            self.setup()

    @property
    def train_dataset(self):
        return self.datasets.get("train")

    @property
    def val_dataset(self):
        return self.datasets.get("val")

    @property
    def test_dataset(self):
        return self.datasets.get("test")

    @log_function
    def train_dataloader(self, batch_size=None):
        self._ensure_datasets_loaded()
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
                with log_call("pl.read_parquet", path=str(train_parquet_path)):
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

    @log_function
    def val_dataloader(self, batch_size=None):
        self._ensure_datasets_loaded()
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

    @log_function
    def test_dataloader(self, batch_size=None):
        self._ensure_datasets_loaded()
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

    @staticmethod
    def compute_featurizer_meta(
        df: pl.DataFrame, formula_length: int, graph_type: str = "undirected_tree"
    ):
        """
        Compute featurizer metadata using only the precursor 'Formula_array' (no fragment explosion).
        Returns dict with formula_length, norm_vec_formula_elements, max_dbe_val, max_intensity,
        and computed node/edge feature dimensions.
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

        # Compute node and edge feature dimensions
        # These must match the computation in graph_builder.py
        node_feature_dim = (
            formula_length + 5
        )  # formula + dbe + intensity + energy + ion_mode(2)

        if graph_type == "undirected_tree":
            edge_feature_dim = 2 + formula_length
        elif graph_type == "anti_directed_tree":
            edge_feature_dim = 3 + formula_length  # includes direction
        elif graph_type == "all_to_all":
            edge_feature_dim = 2
        else:
            raise ValueError(f"Unknown graph_type: {graph_type}")

        return {
            "formula_length": formula_length,
            "norm_vec_formula_elements": norm_vec,
            "max_dbe_val": float(max_dbe),
            "max_intensity": float(max_intensity),
            "node_feature_dim": node_feature_dim,
            "edge_feature_dim": edge_feature_dim,
            "graph_type": graph_type,
        }
