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
from .schemas import (
    get_full_dataset_schema,
    get_split_schema,
    validate_dataframe,
    validate_schema,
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
        elif (
            hasattr(data_config, "annotations_to_generate")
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
        self._select_or_create_run_dir()

        # worker / batch sizing will be computed automatically at runtime based on data size and CPUs
        # (do not rely on fixed settings in constructor)
        self.lmdb_paths = {
            "train": self.lmdb_dir / "train.lmdb",
            "val": self.lmdb_dir / "val.lmdb",
            "test": self.lmdb_dir / "test.lmdb",
        }
        self.full_graphs_path = self.graph_dir / "full_graphs.lmdb"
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

        # 1. Graph Hash
        graph_payload = {
            "spectral_library_path": str(self.spectral_library_path.resolve()),
            "formula_length": getattr(self.data_config, "formula_length", 12),
            "graph_type": getattr(self.data_config, "graph_type", "undirected_tree"),
            "ion_mode": getattr(self.data_config, "ion_mode", "P"),
            "positional_encoding_type": getattr(self.data_config, "positional_encoding_type", None),
            "positional_encoding_dim": getattr(self.data_config, "positional_encoding_dim", None),
            "num_edge_features": getattr(self.data_config, "num_edge_features", 7),
        }
        graph_fingerprint = hashlib.sha256(
            json.dumps(graph_payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
        
        self.graph_dir = self._base_lmdb_dir / f"graphs_{graph_fingerprint}"
        self.graph_dir.mkdir(parents=True, exist_ok=True)

        # 2. Target Hash
        target_payload = {
            "data_config": config_dict,
            "test_fraction": self.test_fraction,
            "val_fraction": self.val_fraction,
            "train_annotation": self.train_annotation,
            "target_classes": self.target_classes,
        }
        target_fingerprint = hashlib.sha256(
            json.dumps(target_payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]

        if not self.force_rebuild:
            for child in self.graph_dir.iterdir():
                if child.is_dir() and child.name.startswith(f"targets_{target_fingerprint}_"):
                    self.lmdb_dir = child
                    print(
                        f"[SpectralLightningDataModule] Reusing existing target directory: {self.lmdb_dir}"
                    )
                    return

        new_dir = self.graph_dir / f"targets_{target_fingerprint}_{uuid.uuid4().hex[:8]}"
        new_dir.mkdir(parents=True, exist_ok=True)
        self.lmdb_dir = new_dir
        print(
            f"[SpectralLightningDataModule] Created new target directory: {self.lmdb_dir}"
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

    def _validate_existing_data(self) -> dict:
        """
        Validate existing data files for consistency and schema correctness.

        Returns a dictionary with:
            - 'valid': dict mapping file types to boolean (True if valid)
            - 'invalid_reasons': dict mapping file paths to list of error messages
            - 'row_counts': dict mapping split names to row counts
            - 'needs_full_regeneration': bool (True if full_dataset.parquet is invalid)
        """
        validation_result = {
            "valid": {},
            "invalid_reasons": {},
            "row_counts": {},
            "needs_full_regeneration": False,
        }

        formula_length = getattr(self.data_config, "formula_length", 12)

        # Get fingerprint params for schema generation
        fp_params = getattr(self.data_config, "fingerprint_params", None)
        n_bits = getattr(fp_params, "n_bits", 2048) if fp_params else 2048

        schema_kwargs = {
            "formula_length": formula_length,
            "n_classes": len(FLAT_CLASSES),
            "n_bits": n_bits,
        }

        # Validate full_dataset.parquet (source of truth)
        full_dataset_path = self.lmdb_dir / "full_dataset.parquet"
        if full_dataset_path.exists():
            try:
                df = pl.read_parquet(full_dataset_path)
                expected_schema = get_full_dataset_schema(
                    self.train_annotation, **schema_kwargs
                )
                errors = validate_schema(df, expected_schema, str(full_dataset_path))
                if errors:
                    validation_result["valid"]["full_dataset"] = False
                    validation_result["invalid_reasons"][str(full_dataset_path)] = (
                        errors
                    )
                    validation_result["needs_full_regeneration"] = True
                else:
                    validation_result["valid"]["full_dataset"] = True
                    validation_result["row_counts"]["full_dataset"] = len(df)
            except Exception as e:
                validation_result["valid"]["full_dataset"] = False
                validation_result["invalid_reasons"][str(full_dataset_path)] = [
                    f"Failed to read: {e}"
                ]
                validation_result["needs_full_regeneration"] = True
        else:
            validation_result["valid"]["full_dataset"] = False
            validation_result["invalid_reasons"][str(full_dataset_path)] = [
                "File does not exist"
            ]
            validation_result["needs_full_regeneration"] = True

        # Validate split parquets and their corresponding LMDB files
        splits = ["train", "val", "test"]
        for split in splits:
            parquet_path = self.lmdb_dir / f"{split}.parquet"
            lmdb_path = self.lmdb_paths[split]
            meta_path = self.lmdb_dir / f"{split}_meta.json"

            # Skip val if it doesn't exist (allowed)
            if split == "val" and not parquet_path.exists():
                validation_result["valid"][f"{split}_parquet"] = (
                    True  # Mark as valid since it's optional
                )
                validation_result["valid"][f"{split}_lmdb"] = True
                validation_result["valid"][f"{split}_meta"] = True
                validation_result["row_counts"][split] = 0
                continue

            # Validate parquet
            if parquet_path.exists():
                try:
                    df = pl.read_parquet(parquet_path)
                    expected_schema = get_split_schema(
                        self.train_annotation, **schema_kwargs
                    )
                    errors = validate_schema(df, expected_schema, str(parquet_path))
                    if errors:
                        validation_result["valid"][f"{split}_parquet"] = False
                        validation_result["invalid_reasons"][str(parquet_path)] = errors
                    else:
                        validation_result["valid"][f"{split}_parquet"] = True
                        validation_result["row_counts"][split] = len(df)
                except Exception as e:
                    validation_result["valid"][f"{split}_parquet"] = False
                    validation_result["invalid_reasons"][str(parquet_path)] = [
                        f"Failed to read: {e}"
                    ]
            else:
                validation_result["valid"][f"{split}_parquet"] = False
                validation_result["invalid_reasons"][str(parquet_path)] = [
                    "File does not exist"
                ]

            # Validate LMDB file (check if it exists and can be opened)
            if lmdb_path.exists():
                try:
                    # Try to open and count entries
                    temp_dataset = LMDBGraphDataset(str(lmdb_path), readonly=True)
                    lmdb_count = len(temp_dataset)
                    validation_result["valid"][f"{split}_lmdb"] = True
                    validation_result["row_counts"][f"{split}_lmdb"] = lmdb_count
                except Exception as e:
                    validation_result["valid"][f"{split}_lmdb"] = False
                    validation_result["invalid_reasons"][str(lmdb_path)] = [
                        f"Failed to open LMDB: {e}"
                    ]
            else:
                validation_result["valid"][f"{split}_lmdb"] = False
                validation_result["invalid_reasons"][str(lmdb_path)] = [
                    "File does not exist"
                ]

            # Validate meta JSON
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as fh:
                        meta = json.load(fh)
                    validation_result["valid"][f"{split}_meta"] = True
                    validation_result["row_counts"][f"{split}_meta_total"] = meta.get(
                        "total", 0
                    )
                except Exception as e:
                    validation_result["valid"][f"{split}_meta"] = False
                    validation_result["invalid_reasons"][str(meta_path)] = [
                        f"Failed to read meta: {e}"
                    ]
            else:
                validation_result["valid"][f"{split}_meta"] = False
                validation_result["invalid_reasons"][str(meta_path)] = [
                    "File does not exist"
                ]

        # Check row count consistency
        if not validation_result["needs_full_regeneration"]:
            full_count = validation_result["row_counts"].get("full_dataset", 0)
            split_sum = (
                validation_result["row_counts"].get("train", 0)
                + validation_result["row_counts"].get("val", 0)
                + validation_result["row_counts"].get("test", 0)
            )

            if full_count != split_sum:
                # Only flag as error if all splits are valid
                all_splits_valid = all(
                    validation_result["valid"].get(f"{s}_parquet", False)
                    for s in ["train", "test"]  # val is optional
                )
                if all_splits_valid:
                    validation_result["invalid_reasons"]["row_count_consistency"] = [
                        f"Row count mismatch: full_dataset has {full_count} rows, "
                        f"but splits sum to {split_sum} rows"
                    ]
                    # This requires full regeneration
                    validation_result["needs_full_regeneration"] = True

            # Check parquet-LMDB count consistency for each split
            for split in ["train", "test"]:  # val is optional
                parquet_count = validation_result["row_counts"].get(split, 0)
                lmdb_count = validation_result["row_counts"].get(f"{split}_lmdb", 0)
                meta_count = validation_result["row_counts"].get(
                    f"{split}_meta_total", 0
                )

                if validation_result["valid"].get(
                    f"{split}_parquet", False
                ) and validation_result["valid"].get(f"{split}_lmdb", False):
                    if parquet_count != lmdb_count:
                        validation_result["invalid_reasons"][
                            f"{split}_count_mismatch"
                        ] = [
                            f"{split}: parquet has {parquet_count} rows, LMDB has {lmdb_count} entries"
                        ]
                    if meta_count != lmdb_count:
                        validation_result["invalid_reasons"][
                            f"{split}_meta_mismatch"
                        ] = [
                            f"{split}: meta.json has total={meta_count}, LMDB has {lmdb_count} entries"
                        ]

        # Validate full_graphs.lmdb (source of all graphs)
        if self.full_graphs_path.exists():
            try:
                temp_dataset = LMDBGraphDataset(
                    str(self.full_graphs_path), readonly=True
                )
                full_graphs_count = len(temp_dataset)
                validation_result["valid"]["full_graphs"] = True
                validation_result["row_counts"]["full_graphs"] = full_graphs_count

                # full_graphs.lmdb is now the unfiltered library. It should have at least
                # as many entries as full_dataset.parquet (which may be bounds-filtered).
                full_dataset_count = validation_result["row_counts"].get(
                    "full_dataset", 0
                )
                if full_dataset_count > 0 and full_graphs_count < full_dataset_count:
                    validation_result["invalid_reasons"][
                        "full_graphs_count_mismatch"
                    ] = [
                        f"full_graphs.lmdb has {full_graphs_count} entries, "
                        f"but full_dataset.parquet has {full_dataset_count} rows (should be subset)"
                    ]
                    validation_result["valid"]["full_graphs"] = False
            except Exception as e:
                validation_result["valid"]["full_graphs"] = False
                validation_result["invalid_reasons"][str(self.full_graphs_path)] = [
                    f"Failed to open full_graphs LMDB: {e}"
                ]
        else:
            validation_result["valid"]["full_graphs"] = False
            validation_result["invalid_reasons"][str(self.full_graphs_path)] = [
                "File does not exist"
            ]

        return validation_result

    def _delete_split_files(self, split: str):
        """Delete all files for a specific split to allow granular regeneration."""
        files_to_delete = [
            self.lmdb_dir / f"{split}.parquet",
            self.lmdb_paths[split],
            self.lmdb_dir / f"{split}_meta.json",
        ]
        for file_path in files_to_delete:
            if file_path.exists():
                try:
                    if file_path.is_dir():
                        import shutil

                        shutil.rmtree(file_path)
                    else:
                        file_path.unlink()
                    print(f"[SpectralLightningDataModule] Deleted: {file_path}")
                except Exception as e:
                    print(
                        f"[SpectralLightningDataModule] Warning: Failed to delete {file_path}: {e}"
                    )

    def _prepare_data_granular(self, validation: dict, t0: float):
        """
        Perform granular regeneration of only invalid splits.

        Assumes full_dataset.parquet and full_graphs.lmdb are valid.
        Only regenerates split parquets and splits graphs from full_graphs.lmdb.
        """
        print(
            "[SpectralLightningDataModule] _prepare_data_granular: Loading full_dataset.parquet..."
        )
        full_dataset_path = self.lmdb_dir / "full_dataset.parquet"
        df = pl.read_parquet(full_dataset_path)

        # Set bounds from existing file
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
            graph_type = getattr(self.data_config, "graph_type", "undirected_tree")
            featurizer_meta = self.compute_featurizer_meta(
                df, self.data_config.formula_length, graph_type
            )
            with open(featurizer_meta_path, "w") as fh:
                json.dump(featurizer_meta, fh)

        # Determine which splits need regeneration
        splits_to_regenerate = []
        for split in ["train", "val", "test"]:
            parquet_valid = validation["valid"].get(f"{split}_parquet", False)
            lmdb_valid = validation["valid"].get(f"{split}_lmdb", False)
            meta_valid = validation["valid"].get(f"{split}_meta", False)

            # For val, it's optional - only regenerate if it exists and is invalid
            if split == "val":
                val_parquet_path = self.lmdb_dir / "val.parquet"
                if val_parquet_path.exists() and not (
                    parquet_valid and lmdb_valid and meta_valid
                ):
                    splits_to_regenerate.append(split)
            else:
                # train and test are required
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
            self._delete_split_files(split)

        # Reload existing valid splits from parquet
        train_df = None
        val_df = None
        test_df = None

        if "train" not in splits_to_regenerate:
            train_df = pl.read_parquet(self.lmdb_dir / "train.parquet")
        if "val" not in splits_to_regenerate:
            val_path = self.lmdb_dir / "val.parquet"
            if val_path.exists():
                val_df = pl.read_parquet(val_path)
        if "test" not in splits_to_regenerate:
            test_df = pl.read_parquet(self.lmdb_dir / "test.parquet")

        # Regenerate only the missing splits from full_dataset
        print(
            "[SpectralLightningDataModule] _prepare_data_granular: Re-splitting data..."
        )

        if getattr(self.data_config, "existing_split_dir", None):
            # Use existing splits
            existing_dir = Path(self.data_config.existing_split_dir)
            print(
                f"[SpectralLightningDataModule] _prepare_data_granular: Using existing splits from {existing_dir}"
            )

            def get_split_from_existing(split_name: str):
                split_path = existing_dir / f"{split_name}.parquet"
                if not split_path.exists():
                    if split_name == "val":
                        return None
                    raise FileNotFoundError(f"Existing split {split_path} not found.")
                existing_split_df = pl.read_parquet(split_path)
                keys = existing_split_df[self.split_column].unique()
                return df.filter(pl.col(self.split_column).is_in(keys))

            if "train" in splits_to_regenerate:
                train_df = get_split_from_existing("train")
            if "val" in splits_to_regenerate:
                val_df = get_split_from_existing("val")
            if "test" in splits_to_regenerate:
                test_df = get_split_from_existing("test")
        else:
            # Re-split using configured method
            if self.data_config.splitting_method == "multilabel_stratified":
                temp_df = df
                ann_col = annotation_column_name(self.train_annotation)
                stratify_col = ann_col
                dropped_cols = []

                if getattr(self.data_config, "stratify_by_classes", False):
                    if self.train_annotation != "all_classes":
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

                new_train_df, new_val_df, new_test_df = (
                    split_by_given_column_multilabel_stratified(
                        temp_df,
                        column=self.split_column,
                        test_fraction=self.test_fraction,
                        validate_fraction=self.val_fraction,
                        positive_column=stratify_col,
                        random_seed=self.data_config.splitting_seed,
                    )
                )

                if dropped_cols:
                    new_train_df = new_train_df.drop(dropped_cols)
                    if new_val_df is not None:
                        new_val_df = new_val_df.drop(dropped_cols)
                    new_test_df = new_test_df.drop(dropped_cols)

                if "train" in splits_to_regenerate:
                    train_df = new_train_df
                if "val" in splits_to_regenerate:
                    val_df = new_val_df
                if "test" in splits_to_regenerate:
                    test_df = new_test_df

            else:
                new_train_df, new_val_df, new_test_df = (
                    split_by_given_column_balanced_positives(
                        df,
                        column=self.split_column,
                        test_fraction=self.test_fraction,
                        validate_fraction=self.val_fraction,
                        random_seed=self.data_config.splitting_seed,
                        splitting_method=self.data_config.splitting_method,
                    )
                )
                if "train" in splits_to_regenerate:
                    train_df = new_train_df
                if "val" in splits_to_regenerate:
                    val_df = new_val_df
                if "test" in splits_to_regenerate:
                    test_df = new_test_df

        # Sort training data if configured
        if getattr(self.data_config, "sort_by_mass", False) and train_df is not None:
            train_df = train_df.sort(["precursor_mass", "mol_label"])

        # Validate and save regenerated split parquets
        formula_length = getattr(self.data_config, "formula_length", 12)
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
                split_df.write_parquet(split_path)

                # Post-write validation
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
                sid_to_idx = self._split_graphs_to_lmdb(split, split_df, sid_to_idx)

        elapsed = perf_counter() - t0
        print(
            f"[SpectralLightningDataModule] prepare_data: END (granular) — took {elapsed:.3f}s"
        )


    def _prepare_base_graphs_if_needed(self) -> pl.DataFrame:
        base_parquet_path = self.graph_dir / "base_dataset.parquet"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        
        # Check if already built
        if not self.force_rebuild and base_parquet_path.exists() and self.full_graphs_path.exists() and featurizer_meta_path.exists():
            print("[SpectralLightningDataModule] _prepare_base_graphs: Base graphs and dataset already exist. Loading base dataset...")
            return pl.read_parquet(base_parquet_path)
            
        print("[SpectralLightningDataModule] _prepare_base_graphs: Building base graphs and dataset...")
        t_prep = perf_counter()
        
        df = pl.read_parquet(self.spectral_library_path)

        # Check if we are loading nist_mspec format (by checking for a characteristic column)
        if "molecular_formula_array" in df.columns:
            print("[SpectralLightningDataModule] _prepare_base_graphs: Detected nist_mspec schema, applying renames and transformations.")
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
                pl.col("clean_spectrum_intensity").list.len().alias("num_clean_peaks"),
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
                raise ValueError(f"Input dataframe missing required columns: {missing_cols}")

            if "mol_label" not in df.columns:
                print("[SpectralLightningDataModule] _prepare_base_graphs: generating mol_label from base_inchikey using rle_id()")
                df = df.with_columns(pl.col("base_inchikey").rle_id().alias("mol_label"))

            if "num_clean_peaks" not in df.columns:
                df = df.with_columns(pl.col("clean_spectrum_intensity").list.len().alias("num_clean_peaks"))

            if "spectrum_id" not in df.columns:
                df = df.with_row_index("spectrum_id")

        if "NIST_ID" in df.columns:  # NIST
            df = df.rename({"NIST_ID": "spectrum_id", "PrecursorMZ": "precursor_mass"})

        if "Ion_mode" in df.columns:
            target_mode = getattr(self.data_config, "ion_mode", "P")
            print(f"[SpectralLightningDataModule] _prepare_base_graphs: Filtering for Ion_mode='{target_mode}'")
            initial_count = df.height
            df = df.filter(pl.col("Ion_mode") == target_mode)
            print(f"[SpectralLightningDataModule] _prepare_base_graphs: Filtered from {initial_count} to {df.height} rows based on Ion_mode.")
        else:
            print("[SpectralLightningDataModule] WARNING: 'Ion_mode' column not found, skipping ion mode filtering.")

        if "FEATURE_ID" in df.columns:  # MSnLib
            raise NotImplementedError("MSnLib support not implemented yet- need to find a spectrum key to use there")

        if DEBUG:
            df = df.head(100000)
            print(f"[SpectralLightningDataModule] _prepare_base_graphs: Debug mode ON, using only {df.height} rows for testing.")
            
        df = prepare_spectral_library(spectral_library=df, pubchem_path=self.pubchem_path)
        
        # Save base dataset
        print("[SpectralLightningDataModule] _prepare_base_graphs: Saving base dataset...")
        df.write_parquet(base_parquet_path)
        
        # Compute featurizer meta
        print("[SpectralLightningDataModule] _prepare_base_graphs: Computing featurizer metadata...")
        graph_type = getattr(self.data_config, "graph_type", "undirected_tree")
        formula_length = getattr(self.data_config, "formula_length", 12)
        featurizer_meta = self.compute_featurizer_meta(df, formula_length, graph_type)
        with open(featurizer_meta_path, "w") as fh:
            json.dump(featurizer_meta, fh)
            
        # Build full graphs
        print("[SpectralLightningDataModule] _prepare_base_graphs: Building full_graphs.lmdb...")
        self._build_full_graphs(df)
        
        prep_elapsed = perf_counter() - t_prep
        print(f"[SpectralLightningDataModule] _prepare_base_graphs: Base preparation complete — took {prep_elapsed:.3f}s")
        return df

    def prepare_data(self):
        t0 = perf_counter()
        print("[SpectralLightningDataModule] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        bounds_path = self.lmdb_dir / "bounds_meta.json"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"

        # Validate existing data unless force_rebuild is set
        if not self.force_rebuild:
            print("[SpectralLightningDataModule] prepare_data: Validating existing data...")
            validation = self._validate_existing_data()
            all_valid = all(validation["valid"].values())

            if all_valid and validation["valid"].get("full_dataset", False):
                if bounds_path.exists() and featurizer_meta_path.exists():
                    print("[SpectralLightningDataModule] prepare_data: All data files valid. Skipping generation.")
                    elapsed = perf_counter() - t0
                    print(f"[SpectralLightningDataModule] prepare_data: END (skipped) — took {elapsed:.3f}s")
                    return
                else:
                    print(f"[SpectralLightningDataModule] prepare_data: Data files valid but metadata files missing. bounds_exists={bounds_path.exists()}, featurizer_meta_exists={featurizer_meta_path.exists()}")

            if validation["invalid_reasons"]:
                print("[SpectralLightningDataModule] prepare_data: Validation issues found:")
                for file_path, errors in validation["invalid_reasons"].items():
                    for error in errors:
                        print(f"  - {file_path}: {error}")

            if validation["needs_full_regeneration"]:
                print("[SpectralLightningDataModule] prepare_data: Full dataset invalid or missing. Performing full regeneration.")
            else:
                print("[SpectralLightningDataModule] prepare_data: Performing granular regeneration of invalid splits.")
                self._prepare_data_granular(validation, t0)
                return
        else:
            print("[SpectralLightningDataModule] prepare_data: force_rebuild=True, performing full regeneration.")

        # Phase 1: Base Graph Generation
        df = self._prepare_base_graphs_if_needed()

        # Phase 2: Target Processing
        print("[SpectralLightningDataModule] prepare_data: Adding annotations...")
        df = self.add_annotation(df)

        if self.train_annotation in ("class", "all_classes"):
            bounds = self._calculate_and_save_bounds(df)
            self.bounds = bounds
            df = self.restrict_negatives_to_positive_bounds(df, bounds)
            print(f"[SpectralLightningDataModule] prepare_data: Size of full dataset after restricting negative class to bounds: {df.shape}")
        else:
            print(f"[SpectralLightningDataModule] prepare_data: train_annotation='{self.train_annotation}', skipping bounds filtering.")
            if self.train_annotation == "fingerprint":
                self.bounds = self._calculate_and_save_bounds(df)
            else:
                self.bounds = {}

        # Save the target-specific dataframe
        df.write_parquet(self.lmdb_dir / "full_dataset.parquet")

        print("[SpectralLightningDataModule] prepare_data: Splitting data...")
        if getattr(self.data_config, "existing_split_dir", None):
            existing_dir = Path(self.data_config.existing_split_dir)
            print(f"[SpectralLightningDataModule] prepare_data: Using existing splits from {existing_dir}")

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

        elif getattr(self.data_config, "splitting_method", "random") == "multilabel_stratified":
            temp_df = df
            ann_col = annotation_column_name(self.train_annotation)
            stratify_col = ann_col
            dropped_cols = []

            if getattr(self.data_config, "stratify_by_classes", False):
                if self.train_annotation != "all_classes":
                    print("[SpectralLightningDataModule] prepare_data: stratify_by_classes=True. Computing temporary class annotations for stratification.")
                    temp_df = temp_df.with_columns(
                        pl.col("smiles")
                        .map_batches(
                            function=lambda x: is_all_classes_polars(x),
                            return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                            is_elementwise=True,
                        )
                        .alias("_temp_class_annotation")
                    )
                    stratify_col = "_temp_class_annotation"
                    dropped_cols.append("_temp_class_annotation")
                else:
                    print(f"[SpectralLightningDataModule] prepare_data: stratify_by_classes=True. Using 'all_classes' from column '{ann_col}'.")
            else:
                print(f"[SpectralLightningDataModule] prepare_data: stratify_by_classes=False. Stratifying by {self.train_annotation}.")

            train_df, val_df, test_df = split_by_given_column_multilabel_stratified(
                temp_df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column=stratify_col,
                random_seed=getattr(self.data_config, "splitting_seed", 42),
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
                random_seed=getattr(self.data_config, "splitting_seed", 42),
                splitting_method=getattr(self.data_config, "splitting_method", "random"),
            )

        if getattr(self.data_config, "sort_by_mass", False) and train_df is not None:
            print("[SpectralLightningDataModule] prepare_data: Sorting training data by precursor_mass (Mass Sorting) and mol_label")
            train_df = train_df.sort(["precursor_mass", "mol_label"])

        formula_length = getattr(self.data_config, "formula_length", 12)
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            if split_df is not None:
                errors = validate_dataframe(
                    split_df,
                    self.train_annotation,
                    formula_length,
                    file_path=f"{split_name} (pre-write)",
                    is_split=True,
                )
                if errors:
                    raise ValueError(f"Validation failed for {split_name} DataFrame before writing:\n" + "\n".join(f"  - {e}" for e in errors))

        if train_df is not None:
            train_path = self.lmdb_dir / "train.parquet"
            train_df.write_parquet(train_path)
            train_check = pl.read_parquet(train_path)
            errors = validate_dataframe(train_check, self.train_annotation, formula_length, file_path=str(train_path), is_split=True)
            if errors:
                raise ValueError(f"Post-write validation failed for {train_path}:\n" + "\n".join(f"  - {e}" for e in errors))
            print(f"[SpectralLightningDataModule] prepare_data: Wrote and validated {train_path}")

        if val_df is not None:
            val_path = self.lmdb_dir / "val.parquet"
            val_df.write_parquet(val_path)
            val_check = pl.read_parquet(val_path)
            errors = validate_dataframe(val_check, self.train_annotation, formula_length, file_path=str(val_path), is_split=True)
            if errors:
                raise ValueError(f"Post-write validation failed for {val_path}:\n" + "\n".join(f"  - {e}" for e in errors))
            print(f"[SpectralLightningDataModule] prepare_data: Wrote and validated {val_path}")

        if test_df is not None:
            test_path = self.lmdb_dir / "test.parquet"
            test_df.write_parquet(test_path)
            test_check = pl.read_parquet(test_path)
            errors = validate_dataframe(test_check, self.train_annotation, formula_length, file_path=str(test_path), is_split=True)
            if errors:
                raise ValueError(f"Post-write validation failed for {test_path}:\n" + "\n".join(f"  - {e}" for e in errors))
            print(f"[SpectralLightningDataModule] prepare_data: Wrote and validated {test_path}")

        print("[SpectralLightningDataModule] prepare_data: Splitting graphs to train/val/test.lmdb from base full_graphs.lmdb...")
        sid_to_idx = None
        for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            if split_df is not None and len(split_df) > 0:
                sid_to_idx = self._split_graphs_to_lmdb(split_name, split_df, sid_to_idx)

        elapsed = perf_counter() - t0
        print(f"[SpectralLightningDataModule] prepare_data: END — took {elapsed:.3f}s")
    def _build_full_graphs(self, df: pl.DataFrame):
        """Build all graphs from full_dataset and save to full_graphs.lmdb."""
        num_rows = len(df)
        if num_rows == 0:
            print(
                "[SpectralLightningDataModule] _build_full_graphs: DataFrame is empty, skipping."
            )
            return

        batch_size = min(100_000, num_rows)
        print(
            f"[SpectralLightningDataModule] _build_full_graphs: Building {num_rows} graphs "
            f"seq_batch_size={batch_size}"
        )

        path_str = str(self.full_graphs_path)
        first_write = True
        total = 0

        for start_idx in range(0, num_rows, batch_size):
            end = min(start_idx + batch_size, num_rows)
            batch = df[start_idx:end]

            # Generate graphs for this batch
            graphs = get_graphs(batch, self.data_config)

            # Filter out None graphs
            valid_graphs = [g for g in graphs if g is not None]
            total += len(valid_graphs)

            # Write this batch to LMDB
            if valid_graphs:
                LMDBGraphDataset.from_graphs(
                    valid_graphs, path_str, append=not first_write
                )
                print(
                    f"[SpectralLightningDataModule] _build_full_graphs: "
                    f"wrote {len(valid_graphs)} graphs (batch_start={start_idx})"
                )
                first_write = False

            # Free memory
            del graphs
            del valid_graphs
            del batch
            gc.collect()

        print(
            f"[SpectralLightningDataModule] _build_full_graphs: Finished building {total} graphs "
            f"to {path_str}"
        )

        # Validate the LMDB was written correctly
        try:
            temp_dataset = LMDBGraphDataset(path_str, readonly=True)
            lmdb_count = len(temp_dataset)
            if lmdb_count != total:
                raise ValueError(
                    f"full_graphs.lmdb validation failed: expected {total} entries, "
                    f"but LMDB has {lmdb_count}"
                )
            print(
                f"[SpectralLightningDataModule] _build_full_graphs: Validated {lmdb_count} entries in LMDB"
            )
        except Exception as e:
            raise ValueError(f"full_graphs.lmdb validation failed: {e}")

    def _split_graphs_to_lmdb(self, split_name: str, split_df: pl.DataFrame, sid_to_idx: dict = None):
        """Split graphs from full_graphs.lmdb to a split-specific LMDB in the exact order of split_df."""
        num_rows = len(split_df)
        if num_rows == 0:
            print(
                f"[SpectralLightningDataModule] _split_graphs_to_lmdb: split='{split_name}' is empty, skipping."
            )
            return sid_to_idx

        print(
            f"[SpectralLightningDataModule] _split_graphs_to_lmdb: Splitting {num_rows} graphs "
            f"for split='{split_name}'"
        )

        # Open full_graphs.lmdb
        full_graphs_dataset = LMDBGraphDataset(
            str(self.full_graphs_path), readonly=True
        )

        if sid_to_idx is None:
            print(
                f"[SpectralLightningDataModule] _split_graphs_to_lmdb: Building spectrum_id mapping from full_graphs.lmdb..."
            )
            sid_to_idx = {}
            for i in range(len(full_graphs_dataset)):
                graph = full_graphs_dataset[i]
                if hasattr(graph, "spectrum_id"):
                    sid_to_idx[int(graph.spectrum_id.item())] = i

        # Filter graphs by spectrum_id and write to split LMDB in split_df order
        path_str = str(self.lmdb_paths[split_name])
        split_graphs = []
        total = 0
        
        valid_sids = []

        for sid in split_df["spectrum_id"].to_list():
            if sid in sid_to_idx:
                graph = full_graphs_dataset[sid_to_idx[sid]]
                split_graphs.append(graph)
                valid_sids.append(sid)

                # Write in batches to avoid memory issues
                if len(split_graphs) >= 10000:
                    LMDBGraphDataset.from_graphs(
                        split_graphs, path_str, append=total > 0
                    )
                    total += len(split_graphs)
                    print(
                        f"[SpectralLightningDataModule] _split_graphs_to_lmdb: split='{split_name}' "
                        f"wrote {len(split_graphs)} graphs (total={total})"
                    )
                    split_graphs = []

        # Write remaining graphs
        if split_graphs:
            LMDBGraphDataset.from_graphs(split_graphs, path_str, append=total > 0)
            total += len(split_graphs)

        print(
            f"[SpectralLightningDataModule] _split_graphs_to_lmdb: Finished split='{split_name}' "
            f"with {total} graphs"
        )
        
        # If any graphs were dropped (because they were None in _build_full_graphs), 
        # rewrite the parquet file to exactly match the valid graphs
        if total < num_rows:
            print(
                f"[SpectralLightningDataModule] _split_graphs_to_lmdb: split='{split_name}' dropped "
                f"{num_rows - total} graphs (likely invalid/None). Rewriting {split_name}.parquet to match."
            )
            split_df = split_df.filter(pl.col("spectrum_id").is_in(valid_sids))
            split_path = self.lmdb_dir / f"{split_name}.parquet"
            split_df.write_parquet(split_path)

        # Compute and save metadata
        is_multilabel = self.train_annotation == "all_classes"
        ann_col = annotation_column_name(self.train_annotation)

        if total > 0 and ann_col in split_df.columns:
            if is_multilabel:
                ann_list = split_df[ann_col].to_list()
                counts = np.sum([np.array(a) for a in ann_list], axis=0).astype(
                    np.int64
                )
                meta = {
                    "counts": counts.tolist(),
                    "total": total,
                    "is_multilabel": True,
                    "num_classes": len(counts),
                }
            else:
                ann_list = split_df[ann_col].to_list()
                counts = {}
                for ann in ann_list:
                    ann_arr = np.array(ann)
                    if ann_arr.ndim == 1 and len(ann_arr) == 2:
                        class_idx = 0 if ann_arr[0] == 1.0 else 1
                    else:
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
            meta = {"counts": {}, "total": total, "is_multilabel": is_multilabel}

        meta_path = self.lmdb_dir / f"{split_name}_meta.json"
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)
        print(
            f"[SpectralLightningDataModule] _split_graphs_to_lmdb: Wrote metadata for split='{split_name}' to {meta_path}"
        )
        return sid_to_idx

    def setup(self, stage=None):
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

        # Get the typed column name for this annotation type
        ann_col = annotation_column_name(self.train_annotation)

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
                .alias(ann_col)
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied class annotation for '{class_name}' to column '{ann_col}'"
            )

        elif self.train_annotation == "all_classes":
            df = df.with_columns(
                pl.col("smiles")
                .map_batches(
                    function=lambda x: is_all_classes_polars(x),
                    return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                    is_elementwise=True,
                )
                .alias(ann_col)
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied 'all_classes' annotation for {len(FLAT_CLASSES)} classes to column '{ann_col}'"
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
                .alias(ann_col)
            )
            print(
                f"[SpectralLightningDataModule] add_annotation: Applied 'fingerprint' annotation (size={n_bits}) to column '{ann_col}'"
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
                    .alias(ann_col)
                )
                print(
                    f"[SpectralLightningDataModule] add_annotation: Applied legacy 'amphetamine' annotation to column '{ann_col}'"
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
            ann_col = annotation_column_name(self.train_annotation)
            pos_class = df.filter(pl.col(ann_col).arr.get(0) == 1.0)
            
            # Apply max_mass filter on positives before calculating elemental bounds
            per_class_max_mass = getattr(self.data_config, "per_class_max_mass", {}) or {}
            per_class_elemental_bounds = getattr(self.data_config, "per_class_elemental_bounds", {}) or {}
            target_class = getattr(self.data_config, "target_class", None)
            
            # Try to get max_mass for the specific class if available, else 'global'
            max_mass = per_class_max_mass.get("global")
            if max_mass is None and target_class:
                max_mass = per_class_max_mass.get(target_class)
                
            if max_mass is None and "global" in per_class_elemental_bounds:
                max_mass = per_class_elemental_bounds["global"].get("max_mass")
            if max_mass is None and target_class and target_class in per_class_elemental_bounds:
                max_mass = per_class_elemental_bounds[target_class].get("max_mass")
                
            if max_mass is not None:
                pos_class = pos_class.filter(pl.col("precursor_mass") <= max_mass)
                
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
                "[SpectralLightningDataModule] train_annotation='all_classes': Calculating bounds per specific class."
            )
            ann_col = annotation_column_name(self.train_annotation)
            per_class_max_mass = getattr(self.data_config, "per_class_max_mass", {}) or {}
            per_class_elemental_bounds = getattr(self.data_config, "per_class_elemental_bounds", {}) or {}

            for idx, class_name in enumerate(FLAT_CLASSES):
                pos_class = df.filter(pl.col(ann_col).arr.get(idx) == 1.0)
                
                # Apply max_mass filter on positives before calculating elemental bounds
                max_mass = per_class_max_mass.get(class_name)
                if max_mass is None and class_name in per_class_elemental_bounds:
                    max_mass = per_class_elemental_bounds[class_name].get("max_mass")
                    
                # fallback to top_level for max_mass
                top_level = CLASS_TO_TOPLEVEL.get(class_name)
                if max_mass is None and top_level:
                    max_mass = per_class_max_mass.get(top_level)
                    if max_mass is None and top_level in per_class_elemental_bounds:
                        max_mass = per_class_elemental_bounds[top_level].get("max_mass")
                    
                if max_mass is not None:
                    pos_class = pos_class.filter(pl.col("precursor_mass") <= max_mass)

                if pos_class.height > 0:
                    bounds[class_name] = {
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
                    bounds[class_name] = {
                        "min_formula": None,
                        "max_formula": None,
                        "min_dbe": None,
                        "max_dbe": None,
                    }

        bounds_path = self.lmdb_dir / "bounds_meta.json"

        # Override with manually defined bounds if any
        if getattr(self.data_config, "per_class_elemental_bounds", None):
            for class_name, custom_bounds in self.data_config.per_class_elemental_bounds.items():
                # If we are training a single class, its specific custom bounds should apply to 'global'
                if self.train_annotation == "class" and hasattr(self.data_config, "target_class"):
                    if class_name == self.data_config.target_class:
                        if "global" in bounds:
                            bounds["global"].update(custom_bounds)
                            print(f"[SpectralLightningDataModule] Overriding 'global' bounds with custom values for target_class '{class_name}'.")
                        else:
                            bounds["global"] = custom_bounds.copy()
                            
                # Also save the original class name so the user can inspect it
                if class_name in bounds:
                    print(
                        f"[SpectralLightningDataModule] Overriding bounds for '{class_name}' with custom values."
                    )
                    bounds[class_name].update(custom_bounds)
                else:
                    print(
                        f"[SpectralLightningDataModule] Adding custom bounds for '{class_name}'."
                    )
                    bounds[class_name] = custom_bounds.copy()

        # Add per-class max_mass to bounds
        # per_class_max_mass has already been applied for filtering, but we need to ensure it's saved in the output.
        per_class_max_mass = getattr(self.data_config, "per_class_max_mass", None)
        if per_class_max_mass:
            for class_name, max_mass in per_class_max_mass.items():
                if class_name in bounds:
                    # we do NOT want to overwrite if they are already in bounds[class_name] and we want them kept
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

            if not glob_bounds:
                df = df.with_columns(
                    pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))).alias(
                        "possible_targets"
                    )
                )
                return df

            ann_col = annotation_column_name(self.train_annotation)
            is_pos = pl.col(ann_col).arr.get(0) == 1.0
            
            is_in_bounds = pl.lit(True)
            if min_formula is not None and max_formula is not None:
                is_in_bounds = is_in_bounds & pl.col("Formula_array").map_elements(
                    lambda arr: np.all(arr >= min_formula) and np.all(arr <= max_formula),
                    return_dtype=pl.Boolean,
                )
            if min_dbe is not None and max_dbe is not None:
                is_in_bounds = is_in_bounds & pl.col("DBE").is_between(min_dbe, max_dbe)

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
                    cbounds = bounds.get(class_name, {})
                    if not cbounds:
                        # Fallback to top_level just in case
                        top_level = CLASS_TO_TOPLEVEL.get(class_name)
                        cbounds = bounds.get(top_level, {})

                    if not cbounds:
                        pt[i] = 1.0  # If no bounds, assume possible
                    else:
                        min_f = cbounds.get("min_formula")
                        max_f = cbounds.get("max_formula")
                        min_d = cbounds.get("min_dbe")
                        max_d = cbounds.get("max_dbe")
                        max_m = cbounds.get("max_mass")

                        in_formula_bounds = True
                        if min_f is not None and max_f is not None:
                            in_formula_bounds = np.all(arr >= min_f) and np.all(
                                arr <= max_f
                            )
                            
                        in_dbe_bounds = True
                        if min_d is not None and max_d is not None:
                            in_dbe_bounds = min_d <= dbe <= max_d
                            
                        in_mass_bounds = True
                        if max_m is not None:
                            in_mass_bounds = mass <= max_m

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

            ann_col = annotation_column_name(self.train_annotation)
            if filter_rows:
                filtered_df = df.filter(
                    (pl.col("possible_targets").arr.sum() > 0)
                    | (pl.col(ann_col).arr.sum() > 0)
                )

                for i, class_name in enumerate(FLAT_CLASSES):
                    pos_count = filtered_df.filter(
                        pl.col(ann_col).arr.get(i) == 1.0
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
        
        # Handle unknown annotation types
        raise ValueError(
            f"Unknown train_annotation type: {self.train_annotation}. "
            f"Expected one of: 'fingerprint', 'class', 'all_classes'. "
            f"This function only supports filtering for class-based annotations."
        )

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
