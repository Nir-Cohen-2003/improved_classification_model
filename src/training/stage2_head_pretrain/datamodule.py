"""
DataModule for Stage 2: Head Pretrain

This datamodule handles molecular embedding data loaded from parquet files.
Unlike SpectralLightningDataModule which processes spectral graphs,
this module works with uniform-length embedding vectors, enabling training
on millions of molecules (not just those with mass spectra).
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
import lightning as pl
from torch.utils.data import DataLoader, TensorDataset

from ...config import DataConfig, TrainingConfig


class EmbeddingDataModule(pl.LightningDataModule):
    """
    Datamodule for molecular embedding-based classification.
    
    Unlike SpectralLightningDataModule which handles graph data,
    this module works with uniform-length embedding vectors loaded
    directly from parquet files. This enables training on millions
    of molecules (not just those with mass spectra).
    
    Data Format:
        Parquet file with columns:
        - molecule_id: str (SMILES or InChIKey for identification)
        - label: Union[int, List[int]] (single or multi-label targets)
        - emb_0, emb_1, ..., emb_n: float (embedding dimensions)
        OR
        - embedding: List[float] (single list column)
    
    Args:
        data_config: Data configuration (minimal for Stage 2)
        training_config: Training configuration with head_pretrain_* parameters
        embedding_file: Path to embedding parquet file
        batch_size: Batch size for training (can be much larger than spectral data)
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        num_workers: Number of dataloader workers
        seed: Random seed for train/val/test split
    """
    
    def __init__(
        self,
        data_config: DataConfig,
        training_config: TrainingConfig,
        embedding_file: Optional[str] = None,
        batch_size: int = 1024,
        train_split: float = 0.8,
        val_split: float = 0.1,
        num_workers: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.data_config = data_config
        self.training_config = training_config
        self.embedding_file = embedding_file or training_config.head_pretrain_embedding_file
        self.batch_size = batch_size
        self.train_split = train_split
        self.val_split = val_split
        self.num_workers = num_workers
        self.seed = seed
        
        # These will be set in prepare_data/setup
        self._embeddings: Optional[torch.Tensor] = None
        self._labels: Optional[torch.Tensor] = None
        self._molecule_ids: Optional[list] = None
        self.train_dataset: Optional[TensorDataset] = None
        self.val_dataset: Optional[TensorDataset] = None
        self.test_dataset: Optional[TensorDataset] = None
        self.embedding_dim: int = -1
        self.num_classes: int = 2
        self.num_molecules: int = 0
    
    def prepare_data(self):
        """
        Load embeddings and labels from parquet file.
        No graph generation or heavy preprocessing needed.
        """
        try:
            import polars as pl
        except ImportError:
            raise ImportError(
                "polars is required for EmbeddingDataModule. "
                "Install with: pip install polars"
            )
        
        if not self.embedding_file:
            raise ValueError(
                "embedding_file must be provided either as argument or in training_config.head_pretrain_embedding_file"
            )
        
        # Load embedding parquet
        df = pl.read_parquet(self.embedding_file)
        
        # Extract embedding vectors
        # Support both: individual columns (emb_0, emb_1, ...) or single list column
        if "embedding" in df.columns:
            # Single list column
            embeddings = torch.tensor(df["embedding"].to_list(), dtype=torch.float32)
        else:
            # Individual columns - detect embedding columns
            emb_cols = [c for c in df.columns if c.startswith("emb_")]
            if not emb_cols:
                raise ValueError(
                    f"No embedding columns found in {self.embedding_file}. "
                    f"Expected either 'embedding' list column or 'emb_*' columns. "
                    f"Available columns: {df.columns}"
                )
            embeddings = torch.tensor(
                df.select(emb_cols).to_numpy(), 
                dtype=torch.float32
            )
        
        # Extract labels
        label_col = self.training_config.train_annotation
        if label_col not in df.columns:
            raise ValueError(
                f"Label column '{label_col}' not found in embedding file. "
                f"Available columns: {df.columns}"
            )
        
        labels = torch.tensor(df[label_col].to_list(), dtype=torch.float32)
        
        # Store for setup
        self._embeddings = embeddings
        self._labels = labels
        self._molecule_ids = df["molecule_id"].to_list() if "molecule_id" in df.columns else None
        
        print(f"[EmbeddingDataModule] Loaded {len(embeddings)} molecules")
        print(f"[EmbeddingDataModule] Embedding dimension: {embeddings.shape[1]}")
        print(f"[EmbeddingDataModule] Label shape: {labels.shape}")
    
    def setup(self, stage=None):
        """Create train/val/test TensorDatasets."""
        if self._embeddings is None:
            raise RuntimeError(
                "prepare_data() must be called before setup(). "
                f"embeddings is None, labels is None"
            )
        
        n = len(self._embeddings)
        n_train = int(self.train_split * n)
        n_val = int(self.val_split * n)
        
        # Deterministic split with seed
        generator = torch.Generator().manual_seed(self.seed)
        indices = torch.randperm(n, generator=generator)
        
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train+n_val]
        test_idx = indices[n_train+n_val:]
        
        self.train_dataset = TensorDataset(
            self._embeddings[train_idx], 
            self._labels[train_idx]
        )
        self.val_dataset = TensorDataset(
            self._embeddings[val_idx], 
            self._labels[val_idx]
        )
        self.test_dataset = TensorDataset(
            self._embeddings[test_idx], 
            self._labels[test_idx]
        )
        
        # Store metadata
        self.embedding_dim = self._embeddings.shape[1]
        self.num_classes = self._labels.shape[1] if self._labels.dim() > 1 else 2
        self.num_molecules = n
        
        print(f"[EmbeddingDataModule] Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
