"""
Data loading for Stage 2: Head Pretraining.

This module provides dataset and caching utilities for training MLP heads
on molecular embeddings (fingerprint, ChemBERTa, CDDD).
"""
import hashlib
import json
import logging
import warnings
from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from parallel_rdkit.fingerprint import FingerprintParams, get_fp_list

logger = logging.getLogger(__name__)

# Try to import mol_embed_service for ChemBERTa/CDDD embeddings
try:
    from mol_embed_service import embed_smiles
    MOL_EMBED_SERVICE_AVAILABLE = True
except ImportError:
    MOL_EMBED_SERVICE_AVAILABLE = False
    embed_smiles = None


class EmbeddingCache:
    """
    Manages caching of molecular embeddings to disk.
    
    Embeddings are cached as .npy files with deterministic paths based on
    the SMILES list and embedding parameters to enable reuse across runs.
    """
    
    @staticmethod
    def get_cache_path(
        smiles_list: List[str],
        embedding_type: str,
        cache_dir: Union[str, Path],
        fingerprint_params: Optional[FingerprintParams] = None,
    ) -> Path:
        """
        Generate a deterministic cache path based on parameters.
        
        Args:
            smiles_list: List of SMILES strings to generate embeddings for
            embedding_type: Type of embedding ("fingerprint", "chemberta-v1", etc.)
            cache_dir: Directory to store cached embeddings
            fingerprint_params: Parameters for fingerprint generation (if using fingerprints)
            
        Returns:
            Path to the cache file (.npy)
        """
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Create deterministic hash from SMILES list and parameters
        smiles_str = "|".join(sorted(smiles_list))
        smiles_hash = hashlib.md5(smiles_str.encode()).hexdigest()[:16]
        
        # Build parameter string for cache key
        param_parts = [embedding_type, smiles_hash]
        
        if embedding_type == "fingerprint" and fingerprint_params is not None:
            # Include fingerprint parameters in hash
            fp_dict = {
                "n_bits": getattr(fingerprint_params, "n_bits", getattr(fingerprint_params, "fpSize", 2048)),
                "fp_type": getattr(fingerprint_params, "fingerprint_type", getattr(fingerprint_params, "fp_type", "morgan")),
            }
            param_parts.append(json.dumps(fp_dict, sort_keys=True))
        
        # Create final hash
        cache_key = hashlib.md5("|".join(param_parts).encode()).hexdigest()[:16]
        
        # Build filename
        filename = f"{embedding_type}_{cache_key}.npy"
        
        return cache_dir / filename
    
    @staticmethod
    def load_embeddings(cache_path: Union[str, Path]) -> np.ndarray:
        """
        Load embeddings from a cached .npy file.
        
        Args:
            cache_path: Path to the .npy cache file
            
        Returns:
            Numpy array of embeddings with shape (num_samples, embedding_dim)
            
        Raises:
            FileNotFoundError: If cache file doesn't exist
            ValueError: If cache file is corrupted
        """
        cache_path = Path(cache_path)
        
        if not cache_path.exists():
            raise FileNotFoundError(f"Cache file not found: {cache_path}")
        
        try:
            embeddings = np.load(cache_path)
        except Exception as e:
            raise ValueError(
                f"Failed to load embeddings from cache file {cache_path}. "
                f"The cache file may be corrupted. Error: {e}"
            )
        
        return embeddings
    
    @staticmethod
    def save_embeddings(embeddings: np.ndarray, cache_path: Union[str, Path]) -> None:
        """
        Save embeddings to a .npy cache file.
        
        Args:
            embeddings: Numpy array of embeddings to save
            cache_path: Path to save the cache file
        """
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(cache_path, embeddings)
    
    @staticmethod
    def clear_cache(cache_dir: Union[str, Path], embedding_type: Optional[str] = None) -> int:
        """
        Clear cached embeddings from the cache directory.
        
        Args:
            cache_dir: Directory containing cached embeddings
            embedding_type: If specified, only clear caches of this type
            
        Returns:
            Number of cache files removed
        """
        cache_dir = Path(cache_dir)
        
        if not cache_dir.exists():
            return 0
        
        removed_count = 0
        pattern = f"{embedding_type}_*.npy" if embedding_type else "*.npy"
        
        for cache_file in cache_dir.glob(pattern):
            try:
                cache_file.unlink()
                removed_count += 1
            except Exception as e:
                logger.warning(f"Failed to delete cache file {cache_file}: {e}")
        
        return removed_count


class HeadPretrainDataset(Dataset):
    """
    Dataset for Stage 2 head pretraining on molecular embeddings.
    
    Loads SMILES and labels from a source file, generates or loads pre-computed
    embeddings (fingerprint, ChemBERTa, CDDD, Chemformer, MolFormer), and provides 
    (embedding, label) pairs.
    
    Example:
        >>> dataset = HeadPretrainDataset(
        ...     smiles=["CCO", "CC(=O)O"],
        ...     labels=torch.tensor([[1, 0], [0, 1]]),
        ...     embedding_type="fingerprint",
        ...     embedding_cache_dir="data/embeddings_cache"
        ... )
        >>> embedding, label = dataset[0]
    """
    
    # All supported embedding types from mol_embed_service
    MOL_EMBED_MODELS = [
        "chemberta-v1", "chemberta-v2", "chemberta-v3",
        "cddd", "chemformer", "molformer"
    ]
    
    def __init__(
        self,
        smiles: List[str],
        labels: torch.Tensor,
        embedding_type: Literal[
            "fingerprint",
            "chemberta-v1", "chemberta-v2", "chemberta-v3",
            "cddd", "chemformer", "molformer"
        ],
        embedding_cache_dir: Optional[str] = None,
        fingerprint_params: Optional[FingerprintParams] = None,
        device: str = "cuda",
        batch_size: int = 256,
    ):
        """
        Initialize the HeadPretrainDataset.
        
        Args:
            smiles: List of SMILES strings
            labels: Tensor of labels, shape (N, num_classes) for multi-label or (N,) for binary
            embedding_type: Type of embedding to use ("fingerprint", "chemberta-v1/v2/v3", 
                           "cddd", "chemformer", "molformer")
            embedding_cache_dir: Directory to cache/load embeddings. If None, embeddings
                                are generated on-the-fly without caching.
            fingerprint_params: Parameters for fingerprint generation (if using fingerprints)
            device: Device for embedding generation ("cuda" or "cpu")
            batch_size: Batch size for embedding generation
            
        Raises:
            ValueError: If inputs are invalid
            ImportError: If mol_embed_service embeddings requested but not available
        """
        super().__init__()
        
        if len(smiles) == 0:
            raise ValueError("smiles list cannot be empty")
        
        if labels.shape[0] != len(smiles):
            raise ValueError(
                f"Number of labels ({labels.shape[0]}) must match number of SMILES ({len(smiles)}). "
                f"Labels shape: {tuple(labels.shape)}, SMILES count: {len(smiles)}"
            )
        
        # Validate embedding type
        valid_types = ["fingerprint"] + self.MOL_EMBED_MODELS
        if embedding_type not in valid_types:
            raise ValueError(
                f"embedding_type must be one of {valid_types}, got '{embedding_type}'"
            )
        
        # Check mol_embed_service availability for non-fingerprint embeddings
        if embedding_type in self.MOL_EMBED_MODELS and not MOL_EMBED_SERVICE_AVAILABLE:
            raise ImportError(
                f"mol_embed_service is required for {embedding_type} embeddings. "
                "Please ensure it's installed: pixi add mol_embed_service"
            )
        
        self.smiles = smiles
        self.labels = labels
        self.embedding_type = embedding_type
        self.embedding_cache_dir = embedding_cache_dir
        self.fingerprint_params = fingerprint_params or FingerprintParams()
        self.device = device
        self.batch_size = batch_size
        
        # Load or generate embeddings
        self.embeddings = self._load_or_generate_embeddings()
        
        # Validate shapes match
        if self.embeddings.shape[0] != len(self.smiles):
            raise RuntimeError(
                f"Embedding count ({self.embeddings.shape[0]}) doesn't match SMILES count ({len(self.smiles)}). "
                f"This is a bug in the embedding generation code."
            )
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.smiles)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample by index.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (embedding_tensor, label_tensor)
        """
        embedding = torch.from_numpy(self.embeddings[idx]).float()
        label = self.labels[idx]
        return embedding, label
    
    def _load_or_generate_embeddings(self) -> np.ndarray:
        """
        Load embeddings from cache or generate them.
        
        Returns:
            Numpy array of embeddings with shape (num_samples, embedding_dim)
        """
        # Try to load from cache
        if self.embedding_cache_dir is not None:
            cache_path = EmbeddingCache.get_cache_path(
                smiles_list=self.smiles,
                embedding_type=self.embedding_type,
                cache_dir=self.embedding_cache_dir,
                fingerprint_params=self.fingerprint_params if self.embedding_type == "fingerprint" else None,
            )
            
            try:
                embeddings = EmbeddingCache.load_embeddings(cache_path)
                print(f"[HeadPretrainDataset] Loaded {len(embeddings)} embeddings from cache: {cache_path}")
                return embeddings
            except FileNotFoundError:
                print(f"[HeadPretrainDataset] Cache not found, generating embeddings...")
        
        # Generate embeddings
        embeddings = self._generate_embeddings()
        
        # Cache if directory provided
        if self.embedding_cache_dir is not None:
            cache_path = EmbeddingCache.get_cache_path(
                smiles_list=self.smiles,
                embedding_type=self.embedding_type,
                cache_dir=self.embedding_cache_dir,
                fingerprint_params=self.fingerprint_params if self.embedding_type == "fingerprint" else None,
            )
            EmbeddingCache.save_embeddings(embeddings, cache_path)
            print(f"[HeadPretrainDataset] Saved embeddings to cache: {cache_path}")
        
        return embeddings
    
    def _generate_embeddings(self) -> np.ndarray:
        """
        Generate embeddings for all SMILES in the dataset.
        
        Returns:
            Numpy array of embeddings with shape (num_samples, embedding_dim)
        """
        print(f"[HeadPretrainDataset] Generating {self.embedding_type} embeddings for {len(self.smiles)} molecules...")
        
        if self.embedding_type == "fingerprint":
            return self._generate_fingerprint_embeddings()
        elif self.embedding_type in self.MOL_EMBED_MODELS:
            return self._generate_mol_embed_service_embeddings(self.embedding_type)
        else:
            raise ValueError(f"Unknown embedding type: {self.embedding_type}")
    
    def _generate_fingerprint_embeddings(self) -> np.ndarray:
        """
        Generate fingerprint embeddings using parallel_rdkit.
        
        Returns:
            Numpy array of fingerprint embeddings
        """
        embeddings = []
        
        # Process in batches
        for i in tqdm(range(0, len(self.smiles), self.batch_size), desc="Generating fingerprints"):
            batch_smiles = self.smiles[i:i + self.batch_size]
            
            try:
                fps, valid_mask = get_fp_list(
                    batch_smiles,
                    params=self.fingerprint_params,
                )
                embeddings.extend(fps)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to generate fingerprints for batch {i // self.batch_size}. "
                    f"Error: {e}"
                )
        
        return np.array(embeddings, dtype=np.float32)
    
    def _generate_mol_embed_service_embeddings(self, model_name: str) -> np.ndarray:
        """
        Generate embeddings using mol_embed_service.
        
        Supports: chemberta-v1, chemberta-v2, chemberta-v3, cddd, chemformer, molformer
        
        Args:
            model_name: Name of the model to use
            
        Returns:
            Numpy array of embeddings
        """
        if not MOL_EMBED_SERVICE_AVAILABLE:
            raise RuntimeError(
                f"mol_embed_service not available for {model_name} embeddings. "
                "Please install it: pixi add mol_embed_service"
            )
        
        # Create temporary cache path for mol_embed_service
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tmp:
            temp_path = tmp.name
        
        try:
            embed_smiles(
                smiles_list=self.smiles,
                model=model_name,
                output_path=temp_path,
                batch_size=self.batch_size,
                device=self.device,
            )
            embeddings = np.load(temp_path)
        finally:
            # Clean up temp file
            Path(temp_path).unlink(missing_ok=True)
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of the embeddings."""
        return self.embeddings.shape[1]


def load_smiles_and_labels_from_file(
    source_file: Union[str, Path],
    smiles_column: str = "smiles",
    label_column: Union[str, List[str]] = "label",
) -> Tuple[List[str], torch.Tensor, List[str]]:
    """
    Load SMILES and labels from a CSV or Parquet file.
    
    Args:
        source_file: Path to the data file (CSV or Parquet)
        smiles_column: Name of the column containing SMILES strings
        label_column: Name of the label column(s). Can be a single column name for binary
                     classification or a list of column names for multi-label classification.
                     
    Returns:
        Tuple of (smiles_list, labels_tensor, class_names)
        - smiles_list: List of SMILES strings
        - labels_tensor: Tensor of labels, shape (N, num_classes) for multi-label or (N,) for binary
        - class_names: List of class names (column names for multi-label, or ["positive", "negative"] for binary)
    """
    source_file = Path(source_file)
    
    if not source_file.exists():
        raise FileNotFoundError(f"Source file not found: {source_file}")
    
    # Load data based on file extension
    if source_file.suffix.lower() == ".parquet":
        df = pl.read_parquet(source_file)
    elif source_file.suffix.lower() in [".csv", ".txt"]:
        df = pl.read_csv(source_file)
    else:
        raise ValueError(f"Unsupported file format: {source_file.suffix}. Use .csv, .txt, or .parquet")
    
    # Check required columns exist
    if smiles_column not in df.columns:
        raise ValueError(
            f"SMILES column '{smiles_column}' not found in file. "
            f"Available columns: {list(df.columns)}"
        )
    
    # Get SMILES
    smiles = df[smiles_column].to_list()
    
    # Get labels
    if isinstance(label_column, str):
        # Single label column (binary classification)
        if label_column not in df.columns:
            raise ValueError(
                f"Label column '{label_column}' not found in file. "
                f"Available columns: {list(df.columns)}"
            )
        labels = df[label_column].to_numpy()
        labels_tensor = torch.from_numpy(labels).long()
        class_names = ["positive", "negative"]
    else:
        # Multi-label classification
        missing_cols = [col for col in label_column if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Label columns {missing_cols} not found in file. "
                f"Available columns: {list(df.columns)}"
            )
        
        labels_list = [df[col].to_numpy() for col in label_column]
        labels = np.column_stack(labels_list)
        labels_tensor = torch.from_numpy(labels).float()
        class_names = label_column
    
    return smiles, labels_tensor, class_names
