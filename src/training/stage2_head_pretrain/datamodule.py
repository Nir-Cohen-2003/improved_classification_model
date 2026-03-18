"""
DataModule for Stage 2: Head Pretrain

This datamodule handles molecular embedding data generated from SMILES files.
It loads SMILES from CSV/parquet, generates embeddings (fingerprints, ChemBERTa, etc.),
caches them to parquet files, and provides train/val/test dataloaders.

Unlike SpectralLightningDataModule which processes spectral graphs,
this module works with uniform-length embedding vectors, enabling training
on millions of molecules (not just those with mass spectra).
"""

import hashlib
import json
import os
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import List, Optional, Tuple

import lightning as ptl
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from ...configs.definitions import HeadPretrainDataConfig, PretrainHeadTrainingConfig
from ...data.mol_annotation import (
    EMBEDDING_MODELS,
    FLAT_CLASSES,
    annotation_column_name,
    get_embedding_polars,
    get_fingerprint_polars,
    is_all_classes_polars,
    is_class_polars,
)

DEBUG = False


class EmbeddingDataModule(ptl.LightningDataModule):
    """
    Datamodule for molecular embedding-based classification.

    Takes a SMILES file (CSV or parquet), generates embeddings/fingerprints,
    caches them, and provides train/val/test splits for classifier head training.

    The caching strategy uses a hash-based directory structure similar to
    SpectralLightningDataModule to avoid redundant computation.

    Args:
        data_config: Data configuration (source_file, embeddings_to_generate, etc.)
        training_config: Training configuration (head_pretrain_feature_type, etc.)
        cache_dir: Base directory for caching embeddings (default: data/embedding_cache)
        force_rebuild: Force regeneration of all embeddings
        num_workers: Number of dataloader workers
        seed: Random seed for train/val/test split
    """

    def __init__(
        self,
        data_config: HeadPretrainDataConfig,
        training_config: PretrainHeadTrainingConfig,
        cache_dir: Optional[str] = None,
        force_rebuild: bool = False,
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.data_config = data_config
        self.training_config = training_config
        self._base_cache_dir = Path(cache_dir or data_config.embedding_cache_dir)
        self.force_rebuild = force_rebuild
        self.num_workers = num_workers
        self.seed = seed

        # Will be set during prepare_data/setup
        self._embeddings: Optional[torch.Tensor] = None
        self._labels: Optional[torch.Tensor] = None
        self._molecule_ids: Optional[List[str]] = None
        self.train_dataset: Optional[TensorDataset] = None
        self.val_dataset: Optional[TensorDataset] = None
        self.test_dataset: Optional[TensorDataset] = None
        self.embedding_dim: int = -1
        self.num_classes: int = 2
        self.num_molecules: int = 0

        # Resolve and create cache directory
        self._select_or_create_cache_dir()

        print(
            f"[EmbeddingDataModule] __init__ completed — "
            f"cache_dir={self.cache_dir}, "
            f"source_file={data_config.source_file}, "
            f"feature_type={training_config.head_pretrain_feature_type}"
        )

    def _select_or_create_cache_dir(self):
        """Create or reuse a cache directory based on config hash."""
        self._base_cache_dir.mkdir(parents=True, exist_ok=True)

        # Build config hash - exclude runtime params that don't affect data
        config_dict = {}
        if is_dataclass(self.data_config):
            config_dict = asdict(self.data_config)
        else:
            config_dict = dict(self.data_config)

        # Remove runtime params
        for key in ["batch_size", "embedding_batch_size", "embedding_device"]:
            config_dict.pop(key, None)

        # Hash relevant config fields
        payload = {
            "source_file": str(Path(self.data_config.source_file).resolve())
            if self.data_config.source_file
            else None,
            "smiles_column": self.data_config.smiles_column,
            "label_column": self.data_config.label_column,
            "label_type": self.training_config.train_annotation,
            "annotations_to_generate": sorted(self.data_config.annotations_to_generate),
            "fingerprint_params": str(config_dict.get("fingerprint_params")),
            "splitting_seed": self.data_config.splitting_seed,
            "train_ratio": self.data_config.train_ratio,
            "val_ratio": self.data_config.val_ratio,
        }

        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]

        if not self.force_rebuild:
            # Search for existing cache directory
            for child in self._base_cache_dir.iterdir():
                if child.is_dir() and child.name.startswith(fingerprint + "_"):
                    self.cache_dir = child
                    print(
                        f"[EmbeddingDataModule] Reusing existing cache directory: {self.cache_dir}"
                    )
                    return

        # Create new cache directory
        new_dir = self._base_cache_dir / f"{fingerprint}_{uuid.uuid4().hex[:8]}"
        new_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = new_dir
        print(f"[EmbeddingDataModule] Created new cache directory: {self.cache_dir}")

    def _get_source_file(self) -> Path:
        """Get the source file path."""
        if not self.data_config.source_file:
            raise ValueError(
                "data_config.source_file is required for Stage 2 (head_pretrain). "
                "Provide a path to a CSV or parquet file containing SMILES."
            )
        source_file = Path(self.data_config.source_file)
        if not source_file.exists():
            raise FileNotFoundError(
                f"Source file not found: {source_file}. "
                f"Please provide a valid CSV or parquet file with SMILES."
            )
        return source_file

    def _load_source_file(self) -> pl.DataFrame:
        """Load the source file (CSV or parquet)."""
        source_file = self._get_source_file()
        print(f"[EmbeddingDataModule] Loading source file: {source_file}")

        if source_file.suffix.lower() == ".csv":
            df = pl.read_csv(source_file)
        elif source_file.suffix.lower() in [".parquet", ".pq"]:
            df = pl.read_parquet(source_file)
        else:
            raise ValueError(
                f"Unsupported file format: {source_file.suffix}. "
                f"Supported formats: .csv, .parquet, .pq"
            )

        smiles_col = self.data_config.smiles_column
        if smiles_col not in df.columns:
            raise ValueError(
                f"SMILES column '{smiles_col}' not found in source file. "
                f"Available columns: {df.columns}"
            )

        # Ensure row ID for tracking
        if "row_id" not in df.columns:
            df = df.with_row_index("row_id")

        print(f"[EmbeddingDataModule] Loaded {len(df)} molecules from source file")
        return df

    def _generate_embeddings(
        self,
        df: pl.DataFrame,
        embedding_types: List[str],
    ) -> pl.DataFrame:
        """
        Generate embeddings for unique SMILES and join back to dataframe.

        Args:
            df: DataFrame with smiles column
            embedding_types: List of embedding types to generate
                (e.g., ["fingerprint", "chemberta-v3", "class_amphetamine"])

        Returns:
            DataFrame with embedding columns added
        """
        t0 = perf_counter()
        print(f"[EmbeddingDataModule] Generating embeddings: {embedding_types}")

        embeddings_dir = self.cache_dir / "embeddings"
        embeddings_dir.mkdir(exist_ok=True, parents=True)

        # Get unique SMILES for efficient computation
        smiles_col = self.data_config.smiles_column
        unique_smiles = df.select([smiles_col, "row_id"]).unique(subset=[smiles_col])

        for emb_type in embedding_types:
            col_name = annotation_column_name(emb_type)
            cache_file = embeddings_dir / f"{emb_type}.parquet"

            # Check cache
            if cache_file.exists() and not self.force_rebuild:
                print(
                    f"[EmbeddingDataModule]   - Loading cached '{emb_type}' from {cache_file}"
                )
                cached_df = pl.read_parquet(cache_file)
                if col_name in cached_df.columns and len(cached_df) == len(
                    unique_smiles
                ):
                    df = df.join(
                        cached_df.select([smiles_col, col_name]),
                        on=smiles_col,
                        how="left",
                    )
                    continue

            print(f"[EmbeddingDataModule]   - Generating '{emb_type}'...")

            # Generate embedding for unique SMILES
            if emb_type == "fingerprint":
                params = self.data_config.fingerprint_params
                n_bits = getattr(params, "n_bits", 2048) if params else 2048
                if (
                    getattr(params, "fingerprint_type", getattr(params, "fp_type", ""))
                    == "maccs"
                ):
                    n_bits = 167

                result_series = get_fingerprint_polars(
                    unique_smiles[smiles_col],
                    params,
                    batch_size=1000,
                )
                unique_smiles = unique_smiles.with_columns(
                    result_series.alias(col_name)
                )

            elif emb_type in EMBEDDING_MODELS:
                dim = EMBEDDING_MODELS[emb_type]
                result_series = get_embedding_polars(
                    unique_smiles[smiles_col],
                    emb_type,
                    batch_size=self.data_config.embedding_batch_size,
                    device=self.data_config.embedding_device,
                )
                unique_smiles = unique_smiles.with_columns(
                    result_series.alias(col_name)
                )

            elif emb_type == "all_classes":
                n_classes = len(FLAT_CLASSES)
                result_series = is_all_classes_polars(
                    unique_smiles[smiles_col],
                    batch_size=1000,
                )
                unique_smiles = unique_smiles.with_columns(
                    result_series.alias(col_name)
                )

            elif emb_type.startswith("class_"):
                class_name = emb_type.replace("class_", "")
                result_series = is_class_polars(
                    unique_smiles[smiles_col],
                    class_name,
                    batch_size=1000,
                )
                unique_smiles = unique_smiles.with_columns(
                    result_series.alias(col_name)
                )

            else:
                print(
                    f"[EmbeddingDataModule]   - Warning: Unknown embedding type '{emb_type}', skipping"
                )
                continue

            # Save to cache
            unique_smiles.select([smiles_col, col_name]).write_parquet(cache_file)
            print(f"[EmbeddingDataModule]   - Cached '{emb_type}' to {cache_file}")

            # Join to main dataframe
            df = df.join(
                unique_smiles.select([smiles_col, col_name]), on=smiles_col, how="left"
            )

        elapsed = perf_counter() - t0
        print(f"[EmbeddingDataModule] Embedding generation took {elapsed:.2f}s")
        return df

    def _get_labels(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, str]:
        """
        Get labels for training.

        Supports:
        - Class annotations from SMARTS (e.g., train_annotation="class_amphetamine")
        - Multi-label from SMARTS (train_annotation="all_classes")
        - Existing label column in source file (label_column in data_config)

        Returns:
            (df with label column, label_column_name)
        """
        train_ann = self.training_config.train_annotation
        label_col = "label"  # Standard output column name

        # Case 1: Existing label column in source file
        if self.data_config.label_column:
            src_label_col = self.data_config.label_column
            if src_label_col in df.columns:
                df = df.with_columns(pl.col(src_label_col).alias(label_col))
                return df, label_col
            else:
                raise ValueError(
                    f"Label column '{src_label_col}' not found in source file. "
                    f"Available columns: {df.columns}"
                )

        # Case 2: Class annotation from SMARTS patterns
        if train_ann == "all_classes":
            col_name = annotation_column_name("all_classes")
            if col_name not in df.columns:
                raise ValueError(
                    f"all_classes annotation not found. "
                    f"Add 'all_classes' to data_config.annotations_to_generate. "
                    f"Available columns: {df.columns}"
                )
            df = df.with_columns(pl.col(col_name).alias(label_col))
            return df, label_col

        elif train_ann.startswith("class_"):
            col_name = annotation_column_name(train_ann)
            if col_name not in df.columns:
                raise ValueError(
                    f"Annotation '{train_ann}' not found. "
                    f"Add '{train_ann}' to data_config.annotations_to_generate. "
                    f"Available columns: {df.columns}"
                )
            df = df.with_columns(pl.col(col_name).alias(label_col))
            return df, label_col

        # Case 3: Embedding pretraining (fingerprint, chemberta, etc.)
        # For embedding pretraining, we need labels from somewhere
        # This is unusual - typically Stage 2 trains on class predictions
        else:
            raise ValueError(
                f"Unsupported train_annotation for Stage 2: '{train_ann}'. "
                f"Stage 2 is for classifier head training. "
                f"Use 'all_classes' or 'class_{{name}}' for class labels, "
                f"or set data_config.label_column for existing labels."
            )

    def prepare_data(self):
        """
        Load source file, generate embeddings, and prepare for training.
        """
        t0 = perf_counter()
        print("[EmbeddingDataModule] prepare_data: START")

        # Check for cached final data
        final_data_path = self.cache_dir / "final_data.parquet"

        if final_data_path.exists() and not self.force_rebuild:
            print(f"[EmbeddingDataModule] Loading cached data from {final_data_path}")
            df = pl.read_parquet(final_data_path)
        else:
            # Load source file
            df = self._load_source_file()

            # Generate embeddings
            emb_types = list(self.data_config.annotations_to_generate)
            # Ensure the target feature type is in the list
            feature_type = self.training_config.head_pretrain_feature_type
            if feature_type not in emb_types and feature_type != "all_classes":
                if feature_type.startswith("class_"):
                    if feature_type not in emb_types:
                        emb_types.append(feature_type)
                else:
                    emb_types.append(feature_type)

            # Also ensure label type is generated
            train_ann = self.training_config.train_annotation
            if train_ann not in emb_types:
                emb_types.append(train_ann)

            df = self._generate_embeddings(df, emb_types)

            # Save intermediary result
            df.write_parquet(final_data_path)
            print(f"[EmbeddingDataModule] Saved processed data to {final_data_path}")

        # Get labels
        df, label_col = self._get_labels(df)

        # Get embeddings for training
        feature_col = annotation_column_name(
            self.training_config.head_pretrain_feature_type
        )

        if feature_col not in df.columns:
            raise ValueError(
                f"Feature column '{feature_col}' not found for '{self.training_config.head_pretrain_feature_type}'. "
                f"Add this embedding type to data_config.annotations_to_generate. "
                f"Available columns: {df.columns}"
            )

        # Extract tensors
        embeddings_list = df[feature_col].to_list()
        labels_list = df[label_col].to_list()
        smiles_list = (
            df[self.data_config.smiles_column].to_list()
            if self.data_config.smiles_column in df.columns
            else None
        )

        # Convert to tensors
        self._embeddings = torch.tensor(embeddings_list, dtype=torch.float32)
        self._labels = torch.tensor(labels_list, dtype=torch.float32)
        self._molecule_ids = smiles_list

        # Store metadata
        self.embedding_dim = self._embeddings.shape[1]
        self.num_molecules = len(self._embeddings)

        if self._labels.dim() > 1:
            self.num_classes = self._labels.shape[1]
        else:
            self.num_classes = 2  # Binary classification

        # Save metadata
        meta = {
            "num_molecules": self.num_molecules,
            "embedding_dim": self.embedding_dim,
            "num_classes": self.num_classes,
            "feature_type": self.training_config.head_pretrain_feature_type,
            "label_type": self.training_config.train_annotation,
            "embedding_types": list(self.data_config.annotations_to_generate),
        }

        from dataclasses import asdict

        meta["data_config"] = (
            asdict(self.data_config)
            if is_dataclass(self.data_config)
            else dict(self.data_config)
        )
        meta["training_config"] = {
            "train_annotation": self.training_config.train_annotation,
            "head_pretrain_feature_type": self.training_config.head_pretrain_feature_type,
        }

        meta_path = self.cache_dir / "metadata.yaml"
        import yaml

        with open(meta_path, "w") as fh:
            yaml.dump(meta, fh, sort_keys=False)

        elapsed = perf_counter() - t0
        print(f"[EmbeddingDataModule] prepare_data: END — took {elapsed:.2f}s")
        print(
            f"[EmbeddingDataModule] Loaded {self.num_molecules} molecules, "
            f"embedding_dim={self.embedding_dim}, num_classes={self.num_classes}"
        )

    def setup(self, stage=None):
        """Create train/val/test TensorDatasets."""
        if self._embeddings is None:
            raise RuntimeError(
                "prepare_data() must be called before setup(). "
                f"embeddings is None, labels is None"
            )

        n = len(self._embeddings)
        n_train = int(self.data_config.train_ratio * n)
        n_val = int(self.data_config.val_ratio * n)

        # Deterministic split with seed
        generator = torch.Generator().manual_seed(self.seed)
        indices = torch.randperm(n, generator=generator)

        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]

        self.train_dataset = TensorDataset(
            self._embeddings[train_idx], self._labels[train_idx]
        )
        self.val_dataset = TensorDataset(
            self._embeddings[val_idx], self._labels[val_idx]
        )
        self.test_dataset = TensorDataset(
            self._embeddings[test_idx], self._labels[test_idx]
        )

        print(
            f"[EmbeddingDataModule] Split: train={len(train_idx)}, "
            f"val={len(val_idx)}, test={len(test_idx)}"
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.training_config.head_pretrain_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.training_config.head_pretrain_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.training_config.head_pretrain_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    @classmethod
    def get_metadata(
        cls,
        data_config: HeadPretrainDataConfig,
        training_config: PretrainHeadTrainingConfig,
        cache_dir: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> dict:
        """
        Get metadata without fully loading data.

        Returns metadata about the embedding dataset including
        embedding dimension and number of classes.
        """
        dm = cls(
            data_config=data_config,
            training_config=training_config,
            cache_dir=cache_dir,
            force_rebuild=force_rebuild,
        )

        # Check if metadata file exists
        meta_path = dm.cache_dir / "metadata.yaml"

        if meta_path.exists() and not force_rebuild:
            import yaml

            with open(meta_path, "r") as fh:
                meta = yaml.safe_load(fh)
            return {
                "embedding_dim": meta.get("embedding_dim"),
                "num_classes": meta.get("num_classes"),
                "num_molecules": meta.get("num_molecules"),
                "cache_dir": str(dm.cache_dir),
            }

        # Otherwise, prepare data to get metadata
        dm.prepare_data()

        return {
            "embedding_dim": dm.embedding_dim,
            "num_classes": dm.num_classes,
            "num_molecules": dm.num_molecules,
            "cache_dir": str(dm.cache_dir),
        }
