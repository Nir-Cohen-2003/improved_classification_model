import gc
import hashlib
import json
import os
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal, Optional

import lightning as pl_lightning
import numpy as np
import polars as pl
import rdkit.Chem as Chem
import torch
import yaml
from torch_geometric.data import Batch, Dataset
from torch_geometric.loader import DataLoader as PyGDataLoader

from .batch_utils import MoleculeExclusiveSampler
from .data_preprocessing import apply_bounds_filter, prepare_spectral_library
from .dataset_splitting import split_class_aware
from .graph_building.graph_builder import get_graphs
from .graph_dataloader import AnnotatedLMDBGraphDataset, LMDBGraphDataset
from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_MODELS,
    FLAT_CLASSES,
    annotation_column_name,
    get_embedding_polars,
    get_fingerprint_polars,
    is_all_classes_polars,
    is_class_polars,
)

DEBUG = False
if DEBUG:
    print(
        "[SpectralLightningDataModule] Debug mode is ON, and we will run a shortened version, so DON'T use this in production. Verbose logging enabled."
    )


class SpectralLightningDataModule(pl_lightning.LightningDataModule):
    def __init__(
        self,
        spectral_library_path: str | Path,
        data_config,
        training_config,
        test_fraction: float = 0.1,
        val_fraction: float = 0.1,
        batch_size: int = 32,
        lmdb_dir: str = "data/lmdb_splits",
        force_rebuild: bool = False,
        barlow_exclusive_batches: bool = False,
    ):
        super().__init__()
        self.spectral_library_path = Path(spectral_library_path)
        self.data_config = data_config
        self.training_config = training_config
        self.split_column = "base_inchikey"
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.batch_size = batch_size
        # treat provided lmdb_dir as base runs directory
        self._base_lmdb_dir = Path(lmdb_dir)
        self.force_rebuild = force_rebuild
        self.barlow_exclusive_batches = barlow_exclusive_batches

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

    @classmethod
    def get_metadata(
        cls,
        spectral_library_path: str | Path,
        data_config,
        training_config,
        lmdb_dir: str = "data/lmdb_splits",
        force_rebuild: bool = False,
    ) -> dict:
        """
        Returns the needed metadata without fully initializing the datasets (which takes a while).
        If the data is not prepared yet, it prepares it.
        """
        # Create a temporary instance to resolve paths and optionally prepare data
        dm = cls(
            spectral_library_path=spectral_library_path,
            data_config=data_config,
            training_config=training_config,
            lmdb_dir=lmdb_dir,
            force_rebuild=force_rebuild,
            batch_size=1,  # arbitrary, won't load data
        )

        featurizer_meta_path = dm.lmdb_dir / "featurizer_meta.yaml"
        train_meta_path = dm.lmdb_dir / "train_meta.yaml"
        bounds_path = dm.lmdb_dir / "bounds_meta.yaml"

        # We need these files to exist
        if (
            force_rebuild
            or not featurizer_meta_path.exists()
            or not train_meta_path.exists()
        ):
            print(
                "[SpectralLightningDataModule] get_metadata: Metadata missing or rebuild forced. Calling prepare_data()."
            )
            dm.prepare_data()

        with open(featurizer_meta_path, "r") as fh:
            featurizer_meta = yaml.safe_load(fh)

        train_meta = {}
        if train_meta_path.exists():
            with open(train_meta_path, "r") as fh:
                train_meta = yaml.safe_load(fh)

        bounds = {}
        if bounds_path.exists():
            with open(bounds_path, "r") as fh:
                bounds = yaml.safe_load(fh)

        return {
            "featurizer_meta": featurizer_meta,
            "train_meta": train_meta,
            "bounds": bounds,
            "lmdb_dir": dm.lmdb_dir,
        }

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

    # helper to robustly extract class index from a label-like object
    def _class_idx_from_y(self, y) -> Optional[int]:
        try:
            # torch tensors
            if hasattr(y, "dim") and getattr(y, "dim")() > 0:
                if y.dim() == 1:
                    if y.numel() > 1:
                        return int(torch.argmax(y).item())
                    return int(y.view(-1).long().item())
                else:
                    return int(torch.argmax(y, dim=-1).item())

            # numpy / lists / scalars
            arr = np.array(y)
            if arr.ndim == 0:
                return int(arr)
            if arr.ndim == 1:
                return int(np.argmax(arr))
            return int(np.argmax(arr, axis=-1))
        except Exception:
            try:
                return int(y.item()) if hasattr(y, "item") else int(y)
            except Exception:
                return None

    def prepare_data(self):
        t0 = perf_counter()
        print("[SpectralLightningDataModule] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        # -------------------------------------------------------------
        # STAGE 1: Base Processing
        # -------------------------------------------------------------
        base_processed_path = self.lmdb_dir / "base_processed.parquet"
        if base_processed_path.exists() and not self.force_rebuild:
            print(
                f"[SpectralLightningDataModule] prepare_data: Loading base_processed.parquet"
            )
            df = pl.read_parquet(base_processed_path)
        else:
            print(
                "[SpectralLightningDataModule] prepare_data: Loading and preparing spectral library..."
            )
            t_prep = perf_counter()
            df = pl.read_parquet(self.spectral_library_path)

            # ... schema normalization ...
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
                df = df.with_columns(
                    pl.col("base_inchikey").rle_id().alias("mol_label"),
                    pl.col("clean_spectrum_intensity")
                    .list.len()
                    .alias("num_clean_peaks"),
                )
                if "spectrum_id" not in df.columns:
                    df = df.with_row_count("spectrum_id")
            else:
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
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    raise ValueError(
                        f"Input dataframe missing required columns: {missing_cols}"
                    )

                if "mol_label" not in df.columns:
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

            if "NIST_ID" in df.columns:
                df = df.rename(
                    {"NIST_ID": "spectrum_id", "PrecursorMZ": "precursor_mass"}
                )

            if "Ion_mode" in df.columns:
                target_mode = self.data_config.ion_mode
                print(
                    f"[SpectralLightningDataModule] prepare_data: Filtering for Ion_mode='{target_mode}'"
                )
                initial_count = df.height
                df = df.filter(pl.col("Ion_mode") == target_mode)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Filtered from {initial_count} to {df.height} rows."
                )

            if DEBUG:
                df = df.head(100000)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Debug mode ON, using {df.height} rows."
                )

            df = prepare_spectral_library(spectral_library=df)
            prep_elapsed = perf_counter() - t_prep
            print(
                f"[SpectralLightningDataModule] prepare_data: Spectral library prepared (rows={len(df)}) — took {prep_elapsed:.3f}s"
            )
            df.write_parquet(base_processed_path)

        # -------------------------------------------------------------
        # STAGE 2: Annotations
        # -------------------------------------------------------------
        base_annotated_path = self.lmdb_dir / "base_annotated.parquet"
        if base_annotated_path.exists() and not self.force_rebuild:
            print(
                f"[SpectralLightningDataModule] prepare_data: Loading base_annotated.parquet"
            )
            df = pl.read_parquet(base_annotated_path)
        else:
            df = self.add_all_annotations(df)
            df.write_parquet(base_annotated_path)

        # -------------------------------------------------------------
        # STAGE 3: Bounds Filtering & Featurizer Metadata
        # -------------------------------------------------------------
        full_dataset_path = self.lmdb_dir / "full_dataset.parquet"
        bounds_path = self.lmdb_dir / "bounds_meta.yaml"
        featurizer_meta_path = self.lmdb_dir / "featurizer_meta.yaml"

        if (
            full_dataset_path.exists()
            and bounds_path.exists()
            and featurizer_meta_path.exists()
            and not self.force_rebuild
        ):
            print(
                "[SpectralLightningDataModule] prepare_data: Loading full_dataset.parquet"
            )
            df = pl.read_parquet(full_dataset_path)
            with open(bounds_path, "r") as f:
                self.bounds = yaml.safe_load(f)
        else:
            if (
                self.training_config.train_annotation == "all_classes"
                or self.training_config.train_annotation.startswith("class_")
            ):
                self.bounds = self._calculate_and_save_bounds(df)
                df = apply_bounds_filter(df, self.bounds)
                print(
                    f"[SpectralLightningDataModule] prepare_data: Size after bounds filter: {df.shape}"
                )
            elif self.training_config.train_annotation == "fingerprint":
                self.bounds = self._calculate_and_save_bounds(df)
            else:
                self.bounds = {}
                with open(bounds_path, "w") as fh:
                    yaml.dump({}, fh)

            df.write_parquet(full_dataset_path)

            featurizer_meta = self.compute_featurizer_meta(
                df, self.data_config.formula_length
            )
            with open(featurizer_meta_path, "w") as fh:
                yaml.dump(featurizer_meta, fh)

        # -------------------------------------------------------------
        # STAGE 4: Splitting
        # -------------------------------------------------------------
        train_path = self.lmdb_dir / "train.parquet"
        val_path = self.lmdb_dir / "val.parquet"
        test_path = self.lmdb_dir / "test.parquet"

        splits_exist = train_path.exists() and test_path.exists()
        if self.val_fraction > 0:
            splits_exist = splits_exist and val_path.exists()

        if splits_exist and not self.force_rebuild:
            print(
                "[SpectralLightningDataModule] prepare_data: Splitting already done, loading parquets"
            )
            train_df = pl.read_parquet(train_path)
            val_df = pl.read_parquet(val_path) if self.val_fraction > 0 else None
            test_df = pl.read_parquet(test_path)
        else:
            print(
                "[SpectralLightningDataModule] prepare_data: Splitting data (class-aware)..."
            )
            train_df, val_df, test_df = split_class_aware(
                df,
                column=self.split_column,
                annotation_column=annotation_column_name(
                    self.training_config.train_annotation
                ),
                annotation_type="all_classes"
                if self.training_config.train_annotation == "all_classes"
                else "binary",
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                random_seed=self.data_config.splitting_seed,
            )

            if self.data_config.sort_by_mass:
                print(
                    "[SpectralLightningDataModule] prepare_data: Sorting training data by mass"
                )
                # Add spectrum_id to ensure determinism
                train_df = train_df.sort(["precursor_mass", "mol_label", "spectrum_id"])

            train_df.write_parquet(train_path)
            if val_df is not None:
                val_df.write_parquet(val_path)
            test_df.write_parquet(test_path)

        # -------------------------------------------------------------
        # STAGE 5: LMDB Building
        # -------------------------------------------------------------
        print(
            "[SpectralLightningDataModule] prepare_data: Building annotation-free graphs..."
        )

        for split_name, split_df in zip(
            ["train", "val", "test"], [train_df, val_df, test_df]
        ):
            if split_df is None or len(split_df) == 0:
                continue

            lmdb_path_str = str(self.lmdb_paths[split_name])
            meta_path = self.lmdb_dir / f"{split_name}_meta.yaml"

            # Check length to see if we can skip
            needs_rebuild = True
            if (
                not self.force_rebuild
                and self.lmdb_paths[split_name].exists()
                and meta_path.exists()
            ):
                try:
                    ds = LMDBGraphDataset(lmdb_path_str, readonly=True)
                    if len(ds) == len(split_df):
                        needs_rebuild = False
                        print(
                            f"[SpectralLightningDataModule] prepare_data: {split_name} LMDB complete, skipping."
                        )
                    else:
                        print(
                            f"[SpectralLightningDataModule] prepare_data: {split_name} LMDB incomplete ({len(ds)} != {len(split_df)}). Rebuilding."
                        )
                except Exception as e:
                    print(
                        f"[SpectralLightningDataModule] prepare_data: Error reading {split_name} LMDB ({e}). Rebuilding."
                    )

            if needs_rebuild:
                import shutil

                # Delete existing to be safe
                if self.lmdb_paths[split_name].exists():
                    if self.lmdb_paths[split_name].is_dir():
                        shutil.rmtree(self.lmdb_paths[split_name])
                    else:
                        self.lmdb_paths[split_name].unlink()

                lock_file = Path(lmdb_path_str + "-lock")
                if lock_file.exists():
                    lock_file.unlink()

                # Build fully
                print(
                    f"[SpectralLightningDataModule] prepare_data: Generating {split_name} graphs..."
                )
                self._build_graphs_for_split(split_name, split_df, lmdb_path_str)

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")

    def _build_graphs_for_split(
        self, split_name: str, split_df: pl.DataFrame, lmdb_path_str: str
    ):
        num_rows = len(split_df)
        batch_size = min(100_000, num_rows)
        first_write = True

        start_idx = 0
        while start_idx < num_rows:
            end = min(start_idx + batch_size, num_rows)
            batch = split_df.slice(start_idx, end - start_idx)

            graphs = get_graphs(batch, self.data_config, inference=False)
            LMDBGraphDataset.from_graphs(graphs, lmdb_path_str, append=not first_write)

            first_write = False
            del graphs
            del batch
            import gc

            gc.collect()
            start_idx = end

        # Fast metadata computation directly from polars DataFrame
        ann_col = annotation_column_name(self.training_config.train_annotation)
        counts = {}
        total = num_rows

        # If train_annotation is not embeddings/fingerprints, we can count the distribution
        if (
            self.training_config.train_annotation.startswith("class_")
            or self.training_config.train_annotation == "all_classes"
        ):
            y_lists = split_df[ann_col].to_list()
            for y_val in y_lists:
                class_idx = self._class_idx_from_y(y_val)
                if class_idx is not None:
                    counts[class_idx] = counts.get(class_idx, 0) + 1

        meta = {"counts": counts, "total": total}
        if total > 0 and counts:
            max_idx = max(int(k) for k in counts.keys())
            neg_idx = max_idx
            neg_count = counts.get(neg_idx, counts.get(str(neg_idx), 0))
            meta.update(
                {
                    "num_classes": max_idx + 1,
                    "neg_idx": neg_idx,
                    "neg_count": neg_count,
                    "pos_count": total - neg_count,
                }
            )

        with open(self.lmdb_dir / f"{split_name}_meta.yaml", "w") as fh:
            yaml.dump(meta, fh)

    def setup(self, stage=None):
        t0 = perf_counter()
        print(f"[SpectralLightningDataModule] setup: START (stage={stage})")

        meta_path = self.lmdb_dir / "featurizer_meta.yaml"
        with open(meta_path, "r") as fh:
            self.featurizer_meta = yaml.safe_load(fh)

        for split in ["train", "val", "test"]:
            if not self.lmdb_paths[split].exists():
                if split != "val":  # val might be None
                    print(
                        f"[SpectralLightningDataModule] setup: Warning: {self.lmdb_paths[split]} missing."
                    )
                continue

            lmdb_ds = LMDBGraphDataset(str(self.lmdb_paths[split]), readonly=True)

            # Load parquet for annotations
            parquet_path = self.lmdb_dir / f"{split}.parquet"
            if parquet_path.exists():
                df = pl.read_parquet(parquet_path)
                # We also need possible_targets if applicable
                possible_targets_df = df if "possible_targets" in df.columns else None

                self.datasets[split] = AnnotatedLMDBGraphDataset(
                    lmdb_ds,
                    df,
                    self.training_config.train_annotation,
                    possible_targets_df=possible_targets_df,
                )
            else:
                self.datasets[split] = lmdb_ds

            meta_path = self.lmdb_dir / f"{split}_meta.yaml"
            if meta_path.exists():
                with open(meta_path, "r") as fh:
                    self.split_meta[split] = yaml.safe_load(fh)

        bounds_path = self.lmdb_dir / "bounds_meta.yaml"
        if bounds_path.exists():
            with open(bounds_path, "r") as fh:
                self.bounds = yaml.safe_load(fh)

        if (
            self.training_config.train_annotation == "all_classes"
            or self.training_config.train_annotation.startswith("class_")
        ):
            self._ensure_class_csvs()

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] setup: END — took {elapsed:.3f}s")

    def _ensure_class_csvs(self):
        class_csv_dir = self.lmdb_dir / "class_annotations_csv"
        class_csv_dir.mkdir(exist_ok=True, parents=True)

        annotation_type = self.training_config.train_annotation
        col_name = annotation_column_name(annotation_type)

        classes_to_check = []
        if annotation_type == "all_classes":
            classes_to_check = FLAT_CLASSES
        elif annotation_type.startswith("class_"):
            classes_to_check = [annotation_type.replace("class_", "")]

        missing_classes = [
            c for c in classes_to_check if not (class_csv_dir / f"{c}.csv").exists()
        ]

        if not missing_classes:
            print(
                f"[SpectralLightningDataModule] _ensure_class_csvs: All {len(classes_to_check)} class CSVs already exist in {class_csv_dir}, skipping generation."
            )
            return

        print(
            f"[SpectralLightningDataModule] setup: Generating missing class CSVs for {len(missing_classes)} classes..."
        )

        parquet_path = self.lmdb_dir / "full_dataset.parquet"
        if not parquet_path.exists():
            parquet_path = self.lmdb_dir / "base_annotated.parquet"

        if not parquet_path.exists():
            print(
                "[SpectralLightningDataModule] setup: Could not find parquet file to generate class CSVs."
            )
            return

        df = pl.read_parquet(parquet_path)

        if col_name not in df.columns:
            print(
                f"[SpectralLightningDataModule] setup: Annotation column {col_name} not found in {parquet_path}."
            )
            return

        cols_to_select = ["smiles", col_name]
        if "name" in df.columns:
            cols_to_select.append("name")
        elif "Name" in df.columns:
            cols_to_select.append("Name")

        if "precursor_mass" in df.columns:
            cols_to_select.append("precursor_mass")
        elif "exact_mass" in df.columns:
            cols_to_select.append("exact_mass")

        if "molecular_formula" in df.columns:
            cols_to_select.append("molecular_formula")
        elif "Formula" in df.columns:
            cols_to_select.append("Formula")

        compounds_df = df.select(cols_to_select).unique(subset=["smiles"])

        rename_map = {}
        if "Name" in compounds_df.columns:
            rename_map["Name"] = "name"
        if "precursor_mass" in compounds_df.columns:
            rename_map["precursor_mass"] = "mass"
        elif "exact_mass" in compounds_df.columns:
            rename_map["exact_mass"] = "mass"
        if "molecular_formula" in compounds_df.columns:
            rename_map["molecular_formula"] = "formula"
        elif "Formula" in compounds_df.columns:
            rename_map["Formula"] = "formula"

        if rename_map:
            compounds_df = compounds_df.rename(rename_map)

        for req_col in ["name", "smiles", "mass", "formula"]:
            if req_col not in compounds_df.columns:
                compounds_df = compounds_df.with_columns(pl.lit(None).alias(req_col))

        final_cols = ["name", "smiles", "mass", "formula"]

        generated_count = 0
        empty_count = 0
        if annotation_type == "all_classes":
            for i, c_name in enumerate(FLAT_CLASSES):
                if c_name in missing_classes:
                    class_df = compounds_df.filter(pl.col(col_name).arr.get(i) == 1.0)
                    csv_path = class_csv_dir / f"{c_name}.csv"
                    if class_df.height > 0:
                        class_df.select(final_cols).sort("mass").write_csv(csv_path)
                        generated_count += 1
                    else:
                        # Create empty CSV with headers only
                        empty_df = pl.DataFrame(
                            {"name": [], "smiles": [], "mass": [], "formula": []}
                        )
                        empty_df.write_csv(csv_path)
                        empty_count += 1
        elif annotation_type.startswith("class_"):
            c_name = annotation_type.replace("class_", "")
            if c_name in missing_classes:
                class_df = compounds_df.filter(pl.col(col_name).arr.get(0) == 1.0)
                csv_path = class_csv_dir / f"{c_name}.csv"
                if class_df.height > 0:
                    class_df.select(final_cols).sort("mass").write_csv(csv_path)
                    generated_count += 1
                else:
                    # Create empty CSV with headers only
                    empty_df = pl.DataFrame(
                        {"name": [], "smiles": [], "mass": [], "formula": []}
                    )
                    empty_df.write_csv(csv_path)
                    empty_count += 1

        print(
            f"[SpectralLightningDataModule] _ensure_class_csvs: Generated {generated_count} missing class CSVs with data, {empty_count} empty CSVs with headers in {class_csv_dir}"
        )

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

            mol_labels = None
            parquet_path = self.lmdb_dir / "train.parquet"
            if parquet_path.exists():
                try:
                    train_df = pl.read_parquet(parquet_path, columns=["mol_label"])
                    mol_labels = train_df["mol_label"].to_list()
                except Exception as e:
                    print(
                        f"[SpectralLightningDataModule] train_dataloader: Could not read mol_labels from parquet: {e}"
                    )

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
                num_workers=4,  # use >0 after confirming worker-safety
                prefetch_factor=4,  # prefetch batches to speed up training
                # collate_fn=Batch.from_data_list,
                persistent_workers=True,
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
            num_workers=2,
            prefetch_factor=4,
            # collate_fn=Batch.from_data_list,
            persistent_workers=True,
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
            num_workers=2,
            prefetch_factor=4,
            # collate_fn=Batch.from_data_list,
            persistent_workers=True,
        )
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] test_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    def add_all_annotations(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Computes all annotation columns requested in data_config.annotations_to_generate.
        """
        t0 = perf_counter()
        print(
            f"[SpectralLightningDataModule] add_all_annotations: START (count={len(self.data_config.annotations_to_generate)})"
        )

        annotations_dir = self.lmdb_dir / "annotations"
        annotations_dir.mkdir(exist_ok=True, parents=True)

        for annotation_type in self.data_config.annotations_to_generate:
            col_name = annotation_column_name(annotation_type)
            ann_file = annotations_dir / f"{annotation_type}.parquet"

            if col_name in df.columns:
                print(
                    f"[SpectralLightningDataModule]   - Skip '{annotation_type}' (already present)"
                )
                continue

            if ann_file.exists():
                print(
                    f"[SpectralLightningDataModule]   - Skip '{annotation_type}' (loading from {ann_file})"
                )
                ann_df = pl.read_parquet(ann_file)
                # Ensure we only have spectrum_id and the annotation column to avoid duplicates
                ann_df = ann_df.select(["spectrum_id", col_name])
                df = df.join(ann_df, on="spectrum_id", how="left")
                continue

            print(
                f"[SpectralLightningDataModule]   - Generating '{annotation_type}'..."
            )

            # Extract unique SMILES for much faster annotation computation
            unique_smiles_df = df.select("smiles").unique()

            # --- Branch 1: "class_{name}" ---
            if annotation_type.startswith("class_"):
                class_name = annotation_type.replace("class_", "")
                unique_smiles_df = unique_smiles_df.with_columns(
                    pl.col("smiles")
                    .map_batches(
                        function=lambda x: is_class_polars(x, class_name),
                        return_dtype=pl.Array(inner=pl.Float32, shape=(2,)),
                        is_elementwise=True,
                    )
                    .alias(col_name)
                )

            # --- Branch 2: "all_classes" ---
            elif annotation_type == "all_classes":
                unique_smiles_df = unique_smiles_df.with_columns(
                    pl.col("smiles")
                    .map_batches(
                        function=lambda x: is_all_classes_polars(x),
                        return_dtype=pl.Array(
                            inner=pl.Float32, shape=(len(FLAT_CLASSES),)
                        ),
                        is_elementwise=True,
                    )
                    .alias(col_name)
                )

            # --- Branch 3: "fingerprint" ---
            elif annotation_type == "fingerprint":
                params = self.data_config.fingerprint_params
                n_bits = getattr(params, "n_bits", 2048)
                if getattr(params, "fingerprint_type", "") == "maccs":
                    n_bits = 167
                unique_smiles_df = unique_smiles_df.with_columns(
                    pl.col("smiles")
                    .map_batches(
                        function=lambda x: get_fingerprint_polars(x, params),
                        return_dtype=pl.Array(inner=pl.Int8, shape=(n_bits,)),
                        is_elementwise=True,
                    )
                    .alias(col_name)
                )

            # --- Branch 4: Molecular Embeddings ---
            elif annotation_type in EMBEDDING_MODELS:
                dim = EMBEDDING_MODELS[annotation_type]
                unique_smiles_df = unique_smiles_df.with_columns(
                    pl.col("smiles")
                    .map_batches(
                        function=lambda x: get_embedding_polars(
                            x,
                            annotation_type,
                            self.data_config.embedding_batch_size,
                            self.data_config.embedding_device,
                        ),
                        return_dtype=pl.Array(inner=pl.Float32, shape=(dim,)),
                        is_elementwise=True,
                    )
                    .alias(col_name)
                )
            else:
                print(
                    f"[SpectralLightningDataModule]   - Warning: Unknown annotation_type '{annotation_type}'"
                )
                continue

            # Join results back to main dataframe
            df = df.join(unique_smiles_df, on="smiles", how="left")

            # Save the generated annotation
            print(
                f"[SpectralLightningDataModule]   - Saving '{annotation_type}' to {ann_file}"
            )
            df.select(["spectrum_id", col_name]).write_parquet(ann_file)

            # --- Dump compound info to CSV for classes ---
            if annotation_type == "all_classes" or annotation_type.startswith("class_"):
                class_csv_dir = self.lmdb_dir / "class_annotations_csv"
                class_csv_dir.mkdir(exist_ok=True, parents=True)

                cols_to_select = ["smiles", col_name]
                if "name" in df.columns:
                    cols_to_select.append("name")
                elif "Name" in df.columns:
                    cols_to_select.append("Name")

                if "precursor_mass" in df.columns:
                    cols_to_select.append("precursor_mass")
                elif "exact_mass" in df.columns:
                    cols_to_select.append("exact_mass")

                if "molecular_formula" in df.columns:
                    cols_to_select.append("molecular_formula")
                elif "Formula" in df.columns:
                    cols_to_select.append("Formula")

                compounds_df = df.select(cols_to_select).unique(subset=["smiles"])

                rename_map = {}
                if "Name" in compounds_df.columns:
                    rename_map["Name"] = "name"
                if "precursor_mass" in compounds_df.columns:
                    rename_map["precursor_mass"] = "mass"
                elif "exact_mass" in compounds_df.columns:
                    rename_map["exact_mass"] = "mass"
                if "molecular_formula" in compounds_df.columns:
                    rename_map["molecular_formula"] = "formula"
                elif "Formula" in compounds_df.columns:
                    rename_map["Formula"] = "formula"

                if rename_map:
                    compounds_df = compounds_df.rename(rename_map)

                for req_col in ["name", "smiles", "mass", "formula"]:
                    if req_col not in compounds_df.columns:
                        compounds_df = compounds_df.with_columns(
                            pl.lit(None).alias(req_col)
                        )

                final_cols = ["name", "smiles", "mass", "formula"]

                csv_generated_count = 0
                empty_csv_count = 0
                if annotation_type == "all_classes":
                    for i, c_name in enumerate(FLAT_CLASSES):
                        class_df = compounds_df.filter(
                            pl.col(col_name).arr.get(i) == 1.0
                        )
                        csv_path = class_csv_dir / f"{c_name}.csv"
                        if class_df.height > 0:
                            class_df.select(final_cols).sort("mass").write_csv(csv_path)
                            csv_generated_count += 1
                        else:
                            # Create empty CSV with headers only
                            empty_df = pl.DataFrame(
                                {"name": [], "smiles": [], "mass": [], "formula": []}
                            )
                            empty_df.write_csv(csv_path)
                            empty_csv_count += 1
                elif annotation_type.startswith("class_"):
                    c_name = annotation_type.replace("class_", "")
                    class_df = compounds_df.filter(pl.col(col_name).arr.get(0) == 1.0)
                    csv_path = class_csv_dir / f"{c_name}.csv"
                    if class_df.height > 0:
                        class_df.select(final_cols).sort("mass").write_csv(csv_path)
                        csv_generated_count += 1
                    else:
                        # Create empty CSV with headers only
                        empty_df = pl.DataFrame(
                            {"name": [], "smiles": [], "mass": [], "formula": []}
                        )
                        empty_df.write_csv(csv_path)
                        empty_csv_count += 1
                print(
                    f"[SpectralLightningDataModule] add_all_annotations: Generated {csv_generated_count} class CSVs with data, {empty_csv_count} empty CSVs with headers in {class_csv_dir}"
                )

        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] add_all_annotations: END — took {elapsed:.3f}s"
        )
        return df

    def _calculate_and_save_bounds(self, df: pl.DataFrame) -> dict:
        t0 = perf_counter()
        print("[SpectralLightningDataModule] Calculating and saving bounds...")

        bounds = {}
        ann_col = annotation_column_name(self.training_config.train_annotation)

        # --- fingerprint: global bounds over full dataset ---
        if self.training_config.train_annotation == "fingerprint":
            bounds["global"] = {
                "min_formula": df["Formula_array"].arr.min().to_list()[0],
                "max_formula": df["Formula_array"].arr.max().to_list()[0],
                "min_dbe": df["DBE"].min(),
                "max_dbe": df["DBE"].max(),
            }

        # --- class: bounds from positive class only ---
        elif self.training_config.train_annotation.startswith("class_"):
            pos_class = df.filter(pl.col(ann_col).arr.get(0) == 1.0)
            if pos_class.height > 0:
                bounds["global"] = {
                    "min_formula": pos_class["Formula_array"].arr.min().to_list()[0],
                    "max_formula": pos_class["Formula_array"].arr.max().to_list()[0],
                    "min_dbe": pos_class["DBE"].min(),
                    "max_dbe": pos_class["DBE"].max(),
                }
            else:
                bounds["global"] = None

        # --- all_classes: per top-level class ---
        elif self.training_config.train_annotation == "all_classes":
            top_levels = set(CLASS_TO_TOPLEVEL.values())
            for top_level in top_levels:
                # Find index of this top_level in FLAT_CLASSES
                # Note: This is simplified, assuming top_level itself might be a class
                try:
                    idx = FLAT_CLASSES.index(top_level)
                    pos_class = df.filter(pl.col(ann_col).arr.get(idx) == 1.0)
                    if pos_class.height > 0:
                        bounds[top_level] = {
                            "min_formula": pos_class["Formula_array"]
                            .arr.min()
                            .to_list()[0],
                            "max_formula": pos_class["Formula_array"]
                            .arr.max()
                            .to_list()[0],
                            "min_dbe": pos_class["DBE"].min(),
                            "max_dbe": pos_class["DBE"].max(),
                        }
                except ValueError:
                    continue

        bounds_path = self.lmdb_dir / "bounds_meta.yaml"

        # Override with per_class_elemental_bounds from config if provided
        if self.data_config.per_class_elemental_bounds:
            for (
                cls_name,
                cls_bounds,
            ) in self.data_config.per_class_elemental_bounds.items():
                if cls_name in bounds or cls_name == "global":
                    target = bounds.get(cls_name, {}) or {}
                    target.update(cls_bounds)
                    bounds[cls_name] = target

        # Add per_class_max_mass from config
        if self.data_config.per_class_max_mass:
            for cls_name, max_mass in self.data_config.per_class_max_mass.items():
                if cls_name in bounds or cls_name == "global":
                    target = bounds.get(cls_name, {}) or {}
                    target["max_mass"] = max_mass
                    bounds[cls_name] = target

        with open(bounds_path, "w") as f:
            yaml.dump(bounds, f, indent=2)
        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] Saved bounds to {bounds_path} — took {elapsed:.3f}s"
        )
        return bounds

    def restrict_negatives_to_positive_bounds(self, df, bounds) -> pl.DataFrame:
        """
        Wrapper around apply_bounds_filter that uses train_annotation logic.
        """
        t0 = perf_counter()
        print(
            "[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: START"
        )

        if (
            self.training_config.train_annotation == "fingerprint"
            or self.training_config.train_annotation in EMBEDDING_MODELS
        ):
            return df

        # Current apply_bounds_filter expects 'mol_annotation' but we now have specific columns.
        # Temporarily alias to 'mol_annotation' for the filter
        ann_col = annotation_column_name(self.training_config.train_annotation)
        df_temp = df.with_columns(pl.col(ann_col).alias("mol_annotation"))
        df_filtered = apply_bounds_filter(df_temp, bounds)

        # Remove alias
        df_filtered = df_filtered.drop("mol_annotation")

        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: END — took {elapsed:.3f}s"
        )
        return df_filtered

        if self.training_config.train_annotation == "class":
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

            filtered_df = df.filter(is_pos | is_in_bounds)

            filtered_df = filtered_df.with_columns(
                pl.when(is_in_bounds)
                .then(pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))))
                .otherwise(pl.lit([0.0, 0.0], dtype=pl.Array(pl.Float32, shape=(2,))))
                .alias("possible_targets")
            )
            elapsed = perf_counter() - t0
            print(
                f"[SpectralLightningDataModule] restrict_negatives_to_positive_bounds: END (rows reduced from {df.height} to {filtered_df.height}) — took {elapsed:.3f}s"
            )
            return filtered_df

        elif self.training_config.train_annotation == "all_classes":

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
                        ]
                    ),
                    return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                    is_elementwise=True,
                )
                .alias("possible_targets")
            )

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
        norm_vec = [float(x) for x in prec_max]
        max_dbe = df.select(pl.col("DBE")).max().item(row=0, column=0)

        # intensities are normalized in pipeline; keep diagnostic default 1.0
        max_intensity = 1.0

        return {
            "formula_length": formula_length,
            "norm_vec_formula_elements": norm_vec,
            "max_dbe_val": float(max_dbe),
            "max_intensity": float(max_intensity),
        }
