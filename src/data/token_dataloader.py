"""
Token LMDB datasets and collate helpers for the graph-to-tokens pipeline.

This module mirrors the public surface of ``src/data/graph_dataloader.py`` but
operates on the flat-binary token LMDB records produced by
``src/data/lmdb_token_ops.py``. The Rust-backed ``RustTokenReader`` returns
variable-length per-sample records (or the Rust ``build_samples_from_dataframe``
output); ``pack_samples`` packs them into a single contiguous tensor and the
attention boundaries required by Flex Attention.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

from .mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from .annotation_store import AnnotationStore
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
    cls_cont: torch.Tensor         # [B, 5]        CLS continuous features
    offsets: torch.Tensor          # [B+1]
    position_ids: torch.Tensor     # [T]
    lengths: torch.Tensor          # [B]  fragment counts (no CLS)
    spectrum_id: torch.Tensor      # [B]
    mol_label: Optional[torch.Tensor] = None   # [B] int64, molecule id per spectrum
    y: Optional[torch.Tensor] = None
    multi_y: Optional[Dict[str, torch.Tensor]] = None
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
            "mol_label",
            "y",
            "possible_targets",
        ):
            value = getattr(self, field_name)
            if value is not None:
                kwargs[field_name] = value.to(device)
            else:
                kwargs[field_name] = value
        # multi_y is a dict of tensors; move each tensor individually.
        if self.multi_y is not None:
            kwargs["multi_y"] = {
                k: v.to(device) for k, v in self.multi_y.items()
            }
        else:
            kwargs["multi_y"] = None
        return TokenBatch(**kwargs)

    def __len__(self) -> int:
        return int(self.offsets.shape[0]) - 1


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
        return pack_samples(samples, with_labels=False)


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
        annotation_df: pl.DataFrame | pl.LazyFrame,
        annotation_type: str,
        possible_targets_df: pl.DataFrame | pl.LazyFrame | None = None,
        target_classes: list[str] | None = None,
        flat_classes: list[str] | None = None,
        annotation_types: Optional[List[str]] = None,
        require_mol_label: bool = False,
        ingestion_batch_size: int = 65536,
    ):
        self.lmdb_dataset = lmdb_dataset
        annotation_lf = annotation_df.lazy() if isinstance(annotation_df, pl.DataFrame) else annotation_df
        annotation_schema = annotation_lf.collect_schema()
        annotation_columns = annotation_schema.names()
        self.annotation_type = annotation_type
        self.target_classes = target_classes
        self.flat_classes = flat_classes
        self.annotation_types = annotation_types
        if annotation_types:
            targets = {target: annotation_column_name(target) for target in annotation_types}
            missing = [column for column in targets.values() if column not in annotation_columns]
            if missing:
                raise ValueError(f"Missing multi-target annotation columns={missing!r}; available={annotation_columns!r}.")
            self._primary_target = annotation_type if annotation_type in targets else annotation_types[0]
            self._target_columns = targets
            self._annotation_column = targets[self._primary_target]
        else:
            if not annotation_type:
                raise ValueError("At least one of annotation_type or annotation_types must be provided.")
            self._annotation_column = annotation_column_name(annotation_type)
            if self._annotation_column not in annotation_columns:
                raise ValueError(f"Annotation column {self._annotation_column!r} not found; available={annotation_columns!r}.")
            self._target_columns = {}
            self._primary_target = annotation_type
        self._target_indices = None
        if target_classes is not None and flat_classes is not None:
            self._target_indices = [flat_classes.index(name) for name in target_classes if name in flat_classes]
        if require_mol_label and "mol_label" not in annotation_columns:
            raise ValueError(f"annotation_df must contain Int64 mol_label for pooling; available={annotation_columns!r}.")
        if possible_targets_df is not None:
            mask_lf = possible_targets_df.lazy() if isinstance(possible_targets_df, pl.DataFrame) else possible_targets_df
            mask_names = mask_lf.collect_schema().names()
            if "possible_targets" in mask_names:
                possible_targets_df = mask_lf.unique(subset="spectrum_id", keep="last", maintain_order=True)
                self._mask_available = True
            else:
                self._mask_available = False
        elif "possible_targets" in annotation_columns:
            self._mask_available = True
        else:
            self._mask_available = False
        numeric = list(self._target_columns.values()) if self._target_columns else [self._annotation_column]
        selected = list(dict.fromkeys(["spectrum_id", *numeric, *( ["mol_label"] if "mol_label" in annotation_columns else []), *( ["possible_targets"] if "possible_targets" in annotation_columns else [])]))
        self.annotation_store = AnnotationStore.from_lazy(
            annotation_lf.select(selected),
            numeric,
            possible_targets_lf=(possible_targets_df.lazy() if isinstance(possible_targets_df, pl.DataFrame) else possible_targets_df),
            scratch_dir=os.environ.get("TOKEN_ANNOTATION_SCRATCH_DIR"),
            batch_size=ingestion_batch_size,
            compare_duplicate_columns=list(self._target_columns.values()),
        )
        self._has_mol_label = require_mol_label
        self._has_possible_targets = self._mask_available

    def __len__(self) -> int:
        return len(self.lmdb_dataset)

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def collate(self, indices: list[int]) -> TokenBatch:
        """Gather a batch from read-only backing arrays and build writable tensors."""
        samples = self.lmdb_dataset._read_batch_raw(indices)
        ids = np.fromiter((int(sample["spectrum_id"]) for sample in samples), dtype=np.int64, count=len(samples))
        if self._has_mol_label:
            labels = self.annotation_store.lookup_labels(ids)
            for sample, label in zip(samples, labels, strict=True):
                sample["mol_label"] = int(label)
        masks = self.annotation_store.lookup(ids, self.annotation_store.metadata["mask_column"]) if self._has_possible_targets else None

        if self.annotation_types:
            target_arrays = {target: self.annotation_store.lookup(ids, column) for target, column in self._target_columns.items()}
            # Batch arrays are writable copies; mapped annotation payload stays read-only.
            batch = pack_samples(samples, with_labels=False)
            multi_y = {target: torch.from_numpy(values) for target, values in target_arrays.items()}
            primary_y = multi_y[self._primary_target]
            possible_targets = torch.from_numpy(masks) if masks is not None else None
            if self._target_indices:
                primary_y = primary_y[:, self._target_indices]
                if possible_targets is not None:
                    possible_targets = possible_targets[:, self._target_indices]

            # Validate every multitarget tensor before returning. This catches
            # corrupt annotations before cosine/MSE receives them.
            for target, values in multi_y.items():
                if not torch.isfinite(values).all():
                    raise RuntimeError(
                        f"Non-finite values for multi-target '{target}' in batch: "
                        f"shape={list(values.shape)}, spectrum_ids={batch.spectrum_id.tolist()}"
                    )
                if target in EMBEDDING_DIMS:
                    norms = values.norm(dim=1)
                    zero_rows = (norms < 1e-12).nonzero(as_tuple=True)[0]
                    if zero_rows.numel() > 0:
                        raise RuntimeError(
                            f"Near-zero embedding targets for '{target}' at rows "
                            f"{zero_rows.tolist()}, spectrum_ids="
                            f"{batch.spectrum_id[zero_rows].tolist()}."
                        )

            batch.multi_y = multi_y
            # Finetune joint mode keeps its class target in the legacy y field;
            # Stage 1 embedding-only multi-target runs retain their historical y=None.
            batch.y = (
                primary_y
                if self._primary_target in ("class", "all_classes")
                else None
            )
            batch.possible_targets = possible_targets
            return batch

        # --- Single-target mode ---
        y = self.annotation_store.lookup(ids, self._annotation_column)
        if self._target_indices:
            y = y[:, self._target_indices]
        for row, sample in enumerate(samples):
            sample["y"] = y[row]
            if masks is not None:
                mask = masks[row]
                if self._target_indices:
                    mask = mask[self._target_indices]
                sample["possible_targets"] = mask
        batch = pack_samples(samples, with_labels=True)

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


def pack_samples(samples: list[dict[str, Any]], with_labels: bool) -> TokenBatch:
    """Pack a list of per-sample numpy dicts into a :class:`TokenBatch`."""
    if not samples:
        raise ValueError("pack_samples received an empty sample list.")

    formulas: list[np.ndarray] = []
    conts: list[np.ndarray] = []
    cls_conts: list[np.ndarray] = []
    lengths_list: list[int] = []
    spectrum_ids: list[int] = []
    mol_labels: list[int] = []
    ys: list[np.ndarray] = []
    possible_targets_list: list[np.ndarray] = []

    for sample in samples:
        formula = sample["formula"]           # (L, F)
        cont = sample["cont"]                 # (L, 3)
        cls_formula = sample["cls_formula"]   # (F,)
        cls_cont = sample["cls_cont"]         # (5,)
        l = int(formula.shape[0])

        # Prepend CLS formula to the fragment sequence; cont stays fragment-only.
        full_formula = np.concatenate([cls_formula[np.newaxis, :], formula], axis=0)

        formulas.append(full_formula)
        conts.append(cont)
        cls_conts.append(cls_cont)
        lengths_list.append(l)
        spectrum_ids.append(int(sample["spectrum_id"]))
        if "mol_label" in sample:
            mol_labels.append(int(sample["mol_label"]))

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
    mol_label_t: torch.Tensor | None = None
    if with_labels:
        y = torch.from_numpy(np.stack(ys, axis=0))
        if possible_targets_list:
            possible_targets = torch.from_numpy(np.stack(possible_targets_list, axis=0))
    if mol_labels:
        mol_label_t = torch.tensor(mol_labels, dtype=torch.int64)

    return TokenBatch(
        formula=torch.from_numpy(all_formula),
        cont=torch.from_numpy(all_cont),
        cls_cont=torch.from_numpy(all_cls_cont),
        offsets=torch.from_numpy(offsets_arr),
        position_ids=torch.from_numpy(position_ids),
        lengths=torch.from_numpy(np.array(lengths_list, dtype=np.int64)),
        spectrum_id=torch.from_numpy(np.array(spectrum_ids, dtype=np.int64)),
        mol_label=mol_label_t,
        y=y,
        possible_targets=possible_targets,
    )



