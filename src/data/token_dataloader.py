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
from typing import Any, Dict, List, Optional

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
        annotation_df: pl.DataFrame,
        annotation_type: str,
        possible_targets_df: pl.DataFrame | None = None,
        target_classes: list[str] | None = None,
        flat_classes: list[str] | None = None,
        annotation_types: Optional[List[str]] = None,
        require_mol_label: bool = False,
    ):
        self.lmdb_dataset = lmdb_dataset
        self.annotation_type = annotation_type
        self.target_classes = target_classes
        self.flat_classes = flat_classes
        self.annotation_types = annotation_types

        if annotation_types is not None and len(annotation_types) > 0:
            # --- Multi-target mode ---
            # annotation_types takes precedence; annotation_type is ignored.
            self._lookups: Dict[str, Dict[int, np.ndarray]] = {}
            for target in annotation_types:
                col = annotation_column_name(target)
                if col not in annotation_df.columns:
                    raise ValueError(
                        f"Annotation column '{col}' (for target '{target}') not found "
                        f"in annotation_df. Available columns: {annotation_df.columns}"
                    )
                lookup: Dict[int, np.ndarray] = {}
                for row in annotation_df.iter_rows(named=True):
                    sid = int(row["spectrum_id"])
                    value = _to_float_array(row[col])
                    previous = lookup.get(sid)
                    if previous is not None and not np.array_equal(previous, value):
                        raise ValueError(
                            f"Conflicting duplicate annotation for target={target!r}, spectrum_id={sid}: "
                            f"previous_shape={previous.shape}, previous_value={previous.tolist()}, "
                            f"new_shape={value.shape}, new_value={value.tolist()}."
                        )
                    lookup[sid] = value
                self._lookups[target] = lookup

            # Preserve the primary class target in batch.y for finetuning while
            # retaining every requested target in batch.multi_y. Stage 1 may use
            # a composite cache name, so select its first explicitly requested
            # target when annotation_type is not a key.
            self._primary_target = (
                self.annotation_type
                if self.annotation_type in self._lookups
                else self.annotation_types[0]
            )
            self._lookup = self._lookups[self._primary_target]
            self._target_indices = None
            if self.target_classes is not None and self.flat_classes is not None:
                self._target_indices = [
                    self.flat_classes.index(c)
                    for c in self.target_classes
                    if c in self.flat_classes
                ]
            self._possible_targets_lookup = None
            if possible_targets_df is not None and "possible_targets" in possible_targets_df.columns:
                self._possible_targets_lookup = {
                    int(row["spectrum_id"]): _to_float_array(row["possible_targets"])
                    for row in possible_targets_df.iter_rows(named=True)
                }
        else:
            # --- Single-target mode (existing behavior) ---
            if not annotation_type:
                raise ValueError(
                    "At least one of annotation_type or annotation_types must be provided."
                )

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

        # --- mol_label lookup (for molecule-level pooling) ---
        if require_mol_label:
            if "mol_label" not in annotation_df.columns:
                raise ValueError(
                    f"annotation_df missing 'mol_label' column required for pooling. "
                    f"Available columns: {annotation_df.columns}. "
                    f"mol_label is assigned in _prepare_base_tokens "
                    f"(_make_mol_label_from_base_inchikey) and kept in split parquets "
                    f"(token_datamodule.py:565). Ensure 'mol_label' is included in "
                    f"annotation_selection when require_mol_label=True."
                )
            self._mol_label_lookup: dict[int, int] | None = {
                int(row["spectrum_id"]): int(row["mol_label"])
                for row in annotation_df.iter_rows(named=True)
            }
        else:
            self._mol_label_lookup = None

    def __len__(self) -> int:
        return len(self.lmdb_dataset)

    def __getitem__(self, idx: int) -> int:
        return int(idx)

    def collate(self, indices: list[int]) -> TokenBatch:
        """Read a feature batch, merge annotations, and pack."""
        samples = self.lmdb_dataset._read_batch_raw(indices)

        if self.annotation_types is not None and len(self.annotation_types) > 0:
            # --- Multi-target mode ---
            # Extract per-sample target arrays without putting them on samples
            # (so pack_samples does NOT see them as a single y).
            per_sample_targets: List[Dict[str, np.ndarray]] = []
            for sample in samples:
                sid_int = int(sample["spectrum_id"])
                # Inject mol_label when lookup is available.
                if self._mol_label_lookup is not None:
                    if sid_int not in self._mol_label_lookup:
                        raise KeyError(
                            f"Spectrum ID {sid_int} not found in mol_label lookup."
                        )
                    sample["mol_label"] = self._mol_label_lookup[sid_int]
                target_dict: Dict[str, np.ndarray] = {}
                for target in self.annotation_types:
                    if sid_int not in self._lookups[target]:
                        raise KeyError(
                            f"Spectrum ID {sid_int} not found in annotation lookup "
                            f"for target={target!r}."
                        )
                    target_dict[target] = self._lookups[target][sid_int]
                per_sample_targets.append(target_dict)

            # Pack features only (no labels).
            batch = pack_samples(samples, with_labels=False)

            # Build multi_y: one stacked tensor per target.
            multi_y: Dict[str, torch.Tensor] = {}
            for target in self.annotation_types:
                tensors = [
                    torch.from_numpy(pts[target]).float()
                    for pts in per_sample_targets
                ]
                multi_y[target] = torch.stack(tensors)

            primary_y = multi_y[self._primary_target]
            possible_targets = None
            if self._possible_targets_lookup is not None:
                missing = [
                    int(sample["spectrum_id"])
                    for sample in samples
                    if int(sample["spectrum_id"]) not in self._possible_targets_lookup
                ]
                if missing:
                    raise KeyError(
                        f"Spectrum IDs missing from possible_targets lookup: {missing}"
                    )
                possible_targets = torch.stack([
                    torch.from_numpy(self._possible_targets_lookup[int(sample["spectrum_id"])]).float()
                    for sample in samples
                ])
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

        # --- Single-target mode (existing behavior) ---
        for sample in samples:
            sid_int = int(sample["spectrum_id"])
            # Inject mol_label when lookup is available.
            if self._mol_label_lookup is not None:
                if sid_int not in self._mol_label_lookup:
                    raise KeyError(
                        f"Spectrum ID {sid_int} not found in mol_label lookup."
                    )
                sample["mol_label"] = self._mol_label_lookup[sid_int]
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



