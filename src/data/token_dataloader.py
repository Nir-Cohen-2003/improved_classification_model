"""
Token LMDB datasets and collate helpers for the graph-to-tokens pipeline.

This module mirrors the public surface of ``src/data/graph_dataloader.py`` but
operates on the flat-binary token LMDB records produced by
``src/data/lmdb_token_ops.py``. The heavy lifting of reading and padding a
batch is performed by the Rust-backed ``RustTokenReader``; the Python side only
handles annotation injection and DataLoader wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from .mol_annotation import FLAT_CLASSES, annotation_column_name
from .token_building.rust_loader import RustTokenReader


@dataclass
class TokenBatch:
    """Batched token sample produced by :meth:`AnnotatedLMDBTokenDataset.collate`.

    All tensor fields are torch tensors. ``padding_mask`` uses ``True`` to mean
    "valid fragment token" (consistent with the Rust reader and mask builders).
    """

    formula: torch.Tensor          # [B, max_peaks, F]
    cont: torch.Tensor             # [B, max_peaks, 3]
    cls_formula: torch.Tensor      # [B, F]
    cls_cont: torch.Tensor         # [B, 4]
    padding_mask: torch.Tensor     # [B, max_peaks]  True = valid fragment
    lengths: torch.Tensor          # [B]
    spectrum_id: torch.Tensor      # [B]
    y: Optional[torch.Tensor] = None
    possible_targets: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "TokenBatch":
        """Move all tensor fields to ``device``."""
        kwargs: dict[str, Any] = {}
        for field_name in (
            "formula",
            "cont",
            "cls_formula",
            "cls_cont",
            "padding_mask",
            "lengths",
            "spectrum_id",
            "y",
            "possible_targets",
        ):
            value = getattr(self, field_name)
            if value is not None:
                kwargs[field_name] = value.to(device)
            else:
                kwargs[field_name] = value
        return TokenBatch(**kwargs)

    def __len__(self) -> int:
        return int(self.formula.shape[0])


def _read_len(lmdb_path: str) -> int:
    """Read the __len__ key from a token LMDB as a little-endian int64."""
    import lmdb
    import struct

    env = lmdb.open(
        lmdb_path,
        map_size=2**40,
        subdir=False,
        readonly=True,
        lock=False,
    )
    try:
        with env.begin() as txn:
            raw = txn.get(b"__len__")
        if raw is None:
            raise ValueError(f"LMDB at '{lmdb_path}' is missing the __len__ key.")
        return int(struct.unpack("<q", raw)[0])
    finally:
        env.close()


def _to_float_array(value: Any) -> np.ndarray:
    """Normalize a scalar/list/tuple/np.ndarray annotation to a float32 array."""
    if isinstance(value, (list, tuple)):
        return np.array(value, dtype=np.float32)
    if isinstance(value, np.ndarray):
        return value.astype(np.float32)
    return np.array([value], dtype=np.float32)


class LMDBTokenDataset(Dataset):
    """
    Index-only dataset over a flat-binary token LMDB.

    ``__getitem__`` simply returns the integer index; the actual batch read and
    padding happens in ``collate`` via ``RustTokenReader``. This keeps per-sample
    Python overhead negligible and lets the Rust reader amortize LMDB reads over
    an entire batch.
    """

    def __init__(self, lmdb_path: str | Any, data_config: Any):
        self.lmdb_path = str(lmdb_path)
        self.reader = RustTokenReader(self.lmdb_path, data_config)
        self.length = _read_len(self.lmdb_path)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def _read_batch_raw(self, indices: list[int]) -> dict[str, np.ndarray]:
        """Read and pad a batch of token records as raw numpy arrays."""
        if not indices:
            raise ValueError("collate received an empty list of indices.")
        return self.reader.read_batch(indices)

    def collate(self, indices: list[int]) -> TokenBatch:
        """Read and pad a batch of token records."""
        batch = self._read_batch_raw(indices)
        return _numpy_dict_to_token_batch(batch, with_labels=False)


class AnnotatedLMDBTokenDataset(Dataset):
    """
    Wraps ``LMDBTokenDataset`` and injects annotations at collate time.

    The same token LMDB can therefore be reused for different target types
    (fingerprints, classes, embeddings) by pairing it with a different
    annotation sidecar.
    """

    def __init__(
        self,
        lmdb_dataset: LMDBTokenDataset,
        annotation_df: pl.DataFrame,
        annotation_type: str,
        possible_targets_df: pl.DataFrame | None = None,
        target_classes: list[str] | None = None,
        flat_classes: list[str] | None = None,
    ):
        self.lmdb_dataset = lmdb_dataset
        self.annotation_type = annotation_type
        self.target_classes = target_classes
        self.flat_classes = flat_classes

        ann_col = annotation_column_name(annotation_type)
        if ann_col not in annotation_df.columns:
            raise ValueError(
                f"Annotation column '{ann_col}' not found in annotation_df. "
                f"Available columns: {annotation_df.columns}"
            )

        # Precompute target-class indices exactly like AnnotatedLMDBGraphDataset.
        # When target_classes/flat_classes are provided, the position of each
        # requested class in flat_classes defines the column index we keep.
        self._target_indices: list[int] | None = None
        if self.target_classes is not None and self.flat_classes is not None:
            self._target_indices = [
                self.flat_classes.index(c)
                for c in self.target_classes
                if c in self.flat_classes
            ]

        self._lookup: dict[int, np.ndarray] = {}
        for row in annotation_df.iter_rows(named=True):
            sid = int(row["spectrum_id"])
            self._lookup[sid] = _to_float_array(row[ann_col])

        self._possible_targets_lookup: dict[int, np.ndarray] | None = None
        if possible_targets_df is not None and "possible_targets" in possible_targets_df.columns:
            self._possible_targets_lookup = {}
            for row in possible_targets_df.iter_rows(named=True):
                sid = int(row["spectrum_id"])
                self._possible_targets_lookup[sid] = _to_float_array(row["possible_targets"])

    def __len__(self) -> int:
        return len(self.lmdb_dataset)

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def collate(self, indices: list[int]) -> TokenBatch:
        """Read a feature batch and merge annotations."""
        batch = self.lmdb_dataset._read_batch_raw(indices)
        sids = batch["spectrum_id"]

        y_list: list[np.ndarray] = []
        for sid in sids:
            sid_int = int(sid)
            if sid_int not in self._lookup:
                raise KeyError(
                    f"Spectrum ID {sid_int} not found in annotation lookup "
                    f"for annotation_type={self.annotation_type!r}."
                )
            y = self._lookup[sid_int]
            # Mirror AnnotatedLMDBGraphDataset: only filter if the index list
            # is non-empty, otherwise keep the full annotation vector.
            if self._target_indices is not None and self._target_indices:
                y = y[self._target_indices]
            y_list.append(y)

        batch["y"] = np.stack(y_list, axis=0)

        if self._possible_targets_lookup is not None:
            pt_list: list[np.ndarray] = []
            for sid in sids:
                sid_int = int(sid)
                if sid_int not in self._possible_targets_lookup:
                    raise KeyError(
                        f"Spectrum ID {sid_int} not found in possible_targets lookup."
                    )
                pt = self._possible_targets_lookup[sid_int]
                if self._target_indices is not None and self._target_indices:
                    pt = pt[self._target_indices]
                pt_list.append(pt)
            batch["possible_targets"] = np.stack(pt_list, axis=0)

        return _numpy_dict_to_token_batch(batch, with_labels=True)


def _numpy_dict_to_token_batch(batch: dict[str, np.ndarray], with_labels: bool) -> TokenBatch:
    """Convert a numpy dict from the Rust reader into a :class:`TokenBatch`."""
    y: torch.Tensor | None = None
    possible_targets: torch.Tensor | None = None
    if with_labels:
        if "y" in batch:
            y = torch.from_numpy(batch["y"])
        if "possible_targets" in batch:
            possible_targets = torch.from_numpy(batch["possible_targets"])

    return TokenBatch(
        formula=torch.from_numpy(batch["formula"]),
        cont=torch.from_numpy(batch["cont"]),
        cls_formula=torch.from_numpy(batch["cls_formula"]),
        cls_cont=torch.from_numpy(batch["cls_cont"]),
        padding_mask=torch.from_numpy(batch["padding_mask"]),
        lengths=torch.from_numpy(batch["lengths"]),
        spectrum_id=torch.from_numpy(batch["spectrum_id"]),
        y=y,
        possible_targets=possible_targets,
    )
