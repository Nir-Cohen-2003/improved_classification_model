"""
Token LMDB datasets and collate helpers for the graph-to-tokens pipeline.

This module mirrors the public surface of ``src/data/graph_dataloader.py`` but
operates on the flat-binary token LMDB records produced by
``src/data/lmdb_token_ops.py``. The Rust-backed ``RustTokenReader`` returns
variable-length per-sample records; the Python side packs them into a single
contiguous tensor and the attention boundaries required by Flex Attention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from .mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from .token_building.rust_loader import RustTokenReader, _read_len


@dataclass
class TokenBatch:
    """Packed token batch for variable-length spectra.

    All tensor fields are torch tensors. ``formula`` concatenates every
    sample's raw formulas (CLS + fragments) into one 1-D sequence of length
    ``T``. ``cont`` holds only fragment continuous features of length
    ``T - B``. ``cls_cont`` holds the per-sample CLS continuous features.
    ``offsets`` marks the start of each sample in the packed sequence.
    ``position_ids`` resets to 0 at each sample's CLS token.
    """

    formula: torch.Tensor          # [T, F]        raw formulas: CLS + fragments
    cont: torch.Tensor             # [T - B, 3]    fragment continuous features
    cls_cont: torch.Tensor         # [B, 4]        CLS continuous features
    offsets: torch.Tensor          # [B+1]
    position_ids: torch.Tensor     # [T]
    lengths: torch.Tensor          # [B]  fragment counts (no CLS)
    spectrum_id: torch.Tensor      # [B]
    y: Optional[torch.Tensor] = None
    possible_targets: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "TokenBatch":
        """Move all tensor fields to ``device``."""
        kwargs: dict[str, Any] = {}
        for field_name in (
            "formula",
            "cont",
            "cls_cont",
            "offsets",
            "position_ids",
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
        return int(self.offsets.shape[0]) - 1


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

    ``__getitem__`` returns the integer index; the actual batch read happens
    in ``collate`` via ``RustTokenReader``. The Rust reader returns ragged
    per-sample records; ``collate`` packs them for Flex Attention.
    """

    def __init__(self, lmdb_path: str | Any, data_config: Any):
        self.lmdb_path = str(lmdb_path)
        self.reader = RustTokenReader(self.lmdb_path, data_config)
        self.length = _read_len(self.lmdb_path)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def _read_batch_raw(self, indices: list[int]) -> list[dict[str, Any]]:
        """Read a batch of token records as raw per-sample numpy dicts."""
        if not indices:
            raise ValueError("collate received an empty list of indices.")
        return self.reader.read_batch(indices)

    def collate(self, indices: list[int]) -> TokenBatch:
        """Read and pack a batch of token records."""
        samples = self._read_batch_raw(indices)
        return _pack_samples(samples, with_labels=False)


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
        """Read a feature batch, merge annotations, and pack."""
        samples = self.lmdb_dataset._read_batch_raw(indices)

        for sample in samples:
            sid_int = int(sample["spectrum_id"])
            if sid_int not in self._lookup:
                raise KeyError(
                    f"Spectrum ID {sid_int} not found in annotation lookup "
                    f"for annotation_type={self.annotation_type!r}."
                )
            y = self._lookup[sid_int]
            if self._target_indices is not None and self._target_indices:
                y = y[self._target_indices]
            sample["y"] = y

            if self._possible_targets_lookup is not None:
                if sid_int not in self._possible_targets_lookup:
                    raise KeyError(
                        f"Spectrum ID {sid_int} not found in possible_targets lookup."
                    )
                pt = self._possible_targets_lookup[sid_int]
                if self._target_indices is not None and self._target_indices:
                    pt = pt[self._target_indices]
                sample["possible_targets"] = pt

        batch = _pack_samples(samples, with_labels=True)

        # --- Data validation ---
        if batch.y is not None:
            # Assert all target values are finite
            if not torch.isfinite(batch.y).all():
                nan_cnt = int(torch.isnan(batch.y).sum().item())
                inf_cnt = int(torch.isinf(batch.y).sum().item())
                offending_rows = torch.any(~torch.isfinite(batch.y), dim=1).nonzero(as_tuple=True)[0]
                sid_list = batch.spectrum_id[offending_rows].tolist() if offending_rows.numel() > 0 else []
                raise RuntimeError(
                    f"Non-finite target values detected in collated batch. "
                    f"shape={list(batch.y.shape)}, "
                    f"NaN count={nan_cnt}, Inf count={inf_cnt}, "
                    f"offending spectrum_ids={sid_list}"
                )

            # For embedding targets (chemeleon, chemberta, etc.), check for near-zero-norm rows.
            # The annotation type is stored in self.annotation_type.
            # If it matches an embedding type, the targets are continuous vectors that should not
            # be all-zero (which would cause 0/0 in cosine similarity).
            if self.annotation_type in EMBEDDING_DIMS:
                row_norms = batch.y.norm(dim=1)
                eps = 1e-12
                zero_rows = (row_norms < eps).nonzero(as_tuple=True)[0]
                if zero_rows.numel() > 0:
                    bad_indices = zero_rows.tolist()
                    bad_norms = row_norms[zero_rows].tolist()
                    bad_sids = batch.spectrum_id[zero_rows].tolist()
                    raise RuntimeError(
                        f"Near-zero-norm target rows detected in collated batch "
                        f"for embedding annotation_type={self.annotation_type!r}. "
                        f"Offending row indices={bad_indices}, "
                        f"their L2 norms={bad_norms}, "
                        f"offending spectrum_ids={bad_sids}, "
                        f"threshold={eps}. "
                        f"Zero-norm embedding targets will produce NaN in cosine-based losses."
                    )

        return batch


def _pack_samples(samples: list[dict[str, Any]], with_labels: bool) -> TokenBatch:
    """Pack a list of per-sample numpy dicts into a :class:`TokenBatch`."""
    if not samples:
        raise ValueError("_pack_samples received an empty sample list.")

    formulas: list[np.ndarray] = []
    conts: list[np.ndarray] = []
    cls_conts: list[np.ndarray] = []
    lengths_list: list[int] = []
    spectrum_ids: list[int] = []
    ys: list[np.ndarray] = []
    possible_targets_list: list[np.ndarray] = []

    for sample in samples:
        formula = sample["formula"]           # (L, F)
        cont = sample["cont"]                 # (L, 3)
        cls_formula = sample["cls_formula"]   # (F,)
        cls_cont = sample["cls_cont"]         # (4,)
        l = int(formula.shape[0])

        # Prepend CLS formula to the fragment sequence; cont stays fragment-only.
        full_formula = np.concatenate([cls_formula[np.newaxis, :], formula], axis=0)

        formulas.append(full_formula)
        conts.append(cont)
        cls_conts.append(cls_cont)
        lengths_list.append(l)
        spectrum_ids.append(int(sample["spectrum_id"]))

        if with_labels:
            ys.append(sample["y"])
            if "possible_targets" in sample:
                possible_targets_list.append(sample["possible_targets"])

    all_formula = np.concatenate(formulas, axis=0)
    all_cont = np.concatenate(conts, axis=0)
    all_cls_cont = np.stack(cls_conts, axis=0)
    offsets_arr = np.zeros(len(samples) + 1, dtype=np.int64)
    offsets_arr[1:] = np.cumsum([f.shape[0] for f in formulas], dtype=np.int64)
    position_ids = np.concatenate(
        [np.arange(f.shape[0], dtype=np.int64) for f in formulas]
    )

    y: torch.Tensor | None = None
    possible_targets: torch.Tensor | None = None
    if with_labels:
        y = torch.from_numpy(np.stack(ys, axis=0))
        if possible_targets_list:
            possible_targets = torch.from_numpy(np.stack(possible_targets_list, axis=0))

    return TokenBatch(
        formula=torch.from_numpy(all_formula),
        cont=torch.from_numpy(all_cont),
        cls_cont=torch.from_numpy(all_cls_cont),
        offsets=torch.from_numpy(offsets_arr),
        position_ids=torch.from_numpy(position_ids),
        lengths=torch.from_numpy(np.array(lengths_list, dtype=np.int64)),
        spectrum_id=torch.from_numpy(np.array(spectrum_ids, dtype=np.int64)),
        y=y,
        possible_targets=possible_targets,
    )


def pack_padded_numpy_batch(batch: dict[str, np.ndarray]) -> TokenBatch:
    """Convert a padded numpy batch dict into the packed :class:`TokenBatch`.

    This is a compatibility shim for callers that still produce padded arrays
    (e.g. ``get_tokens_batch``). It trims each sample to its real length and
    builds the packed representation the Flex Attention encoder expects.
    """
    formula = batch["formula"]              # [B, L, F]
    cont = batch["cont"]                    # [B, L, 3]
    cls_formula = batch["cls_formula"]      # [B, F]
    cls_cont = batch["cls_cont"]            # [B, 4]
    spectrum_id = batch["spectrum_id"]      # [B]

    lengths = batch.get("lengths")
    if lengths is None:
        padding_mask = batch["padding_mask"]  # [B, L]
        lengths = padding_mask.sum(axis=1).astype(np.int64)
    else:
        lengths = lengths.astype(np.int64)

    B = formula.shape[0]
    formulas: list[np.ndarray] = []
    conts: list[np.ndarray] = []
    cls_conts: list[np.ndarray] = []

    for i in range(B):
        Li = int(lengths[i])
        formulas.append(
            np.concatenate([cls_formula[i : i + 1], formula[i, :Li]], axis=0)
        )
        conts.append(cont[i, :Li])
        cls_conts.append(cls_cont[i])

    all_formula = np.concatenate(formulas, axis=0)
    all_cont = np.concatenate(conts, axis=0)
    all_cls_cont = np.stack(cls_conts, axis=0)
    offsets_arr = np.zeros(B + 1, dtype=np.int64)
    offsets_arr[1:] = np.cumsum([f.shape[0] for f in formulas], dtype=np.int64)
    position_ids = np.concatenate(
        [np.arange(f.shape[0], dtype=np.int64) for f in formulas]
    )

    y: torch.Tensor | None = None
    if "y" in batch:
        y = torch.from_numpy(batch["y"])
    if "mol_label" in batch:
        y = torch.from_numpy(batch["mol_label"])

    possible_targets: torch.Tensor | None = None
    if "possible_targets" in batch:
        possible_targets = torch.from_numpy(batch["possible_targets"])

    return TokenBatch(
        formula=torch.from_numpy(all_formula),
        cont=torch.from_numpy(all_cont),
        cls_cont=torch.from_numpy(all_cls_cont),
        offsets=torch.from_numpy(offsets_arr),
        position_ids=torch.from_numpy(position_ids),
        lengths=torch.from_numpy(lengths),
        spectrum_id=torch.from_numpy(spectrum_id.astype(np.int64)),
        y=y,
        possible_targets=possible_targets,
    )
