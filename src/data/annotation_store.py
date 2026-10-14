"""Typed file-backed annotations shared by forkserver DataLoader workers."""
from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


class AnnotationStore:
    """Own immutable, typed annotation arrays; pickles contain metadata only."""

    @staticmethod
    def _list_layout(source: pl.LazyFrame, column: str, batch_size: int) -> tuple[set[int], int]:
        """Probe List widths without materializing the complete row-length vector."""
        widths: set[int] = set()
        total = 0
        for batch in source.select(pl.col(column).list.len().fill_null(1).alias("_length")).collect_batches(
            chunk_size=batch_size, maintain_order=True
        ):
            values = batch.get_column("_length").to_numpy().astype(np.int64, copy=False)
            widths.update(int(value) for value in np.unique(values))
            total += int(values.sum())
        return widths, total

    @staticmethod
    def _same_backing_value(arrays: dict[str, np.ndarray], layouts: dict[str, dict[str, Any]], column: str, left: int, right: int) -> bool:
        spec = layouts[column]
        if not spec["ragged"]:
            return bool(np.array_equal(arrays[column][left], arrays[column][right], equal_nan=True))
        offsets = arrays[f"{column}__offsets"]
        left_start, left_end = int(offsets[left]), int(offsets[left + 1])
        right_start, right_end = int(offsets[right]), int(offsets[right + 1])
        return left_end - left_start == right_end - right_start and bool(
            np.array_equal(arrays[column][left_start:left_end], arrays[column][right_start:right_end], equal_nan=True)
        )

    def __init__(self, root: Path, metadata: dict[str, Any]):
        self.root = str(root.resolve())
        self.metadata = metadata
        self._arrays: dict[str, np.ndarray] = {}
        self._pid: int | None = None
        self._owner = True

    @classmethod
    def from_frames(
        cls, annotation_df: pl.DataFrame, numeric_columns: list[str], *,
        possible_targets_df: pl.DataFrame | None = None,
        scratch_dir: str | Path | None = None, batch_size: int = 65536,
    ) -> "AnnotationStore":
        parent = Path(scratch_dir).resolve() if scratch_dir else None
        if parent is not None:
            parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="token-annotations-", dir=parent))
        try:
            frame = annotation_df
            if possible_targets_df is not None and "possible_targets" in possible_targets_df.columns:
                external_masks = possible_targets_df.select(
                    "spectrum_id", pl.col("possible_targets").alias("_external_possible_targets")
                )
                missing_masks = frame.select("spectrum_id").join(
                    external_masks.select("spectrum_id"), on="spectrum_id", how="anti"
                )
                if missing_masks.height:
                    missing_ids = missing_masks.get_column("spectrum_id").head(10).to_list()
                    raise ValueError(
                        "External possible-target mask is missing annotation spectrum IDs: "
                        f"missing_count={missing_masks.height}, missing_ids={missing_ids!r}."
                    )
                frame = frame.join(external_masks, on="spectrum_id", how="left")
                mask_column = "_external_possible_targets"
            elif "possible_targets" in frame.columns:
                mask_column = "possible_targets"
            else:
                mask_column = None
            for identity_column in ("spectrum_id", "mol_label"):
                if identity_column in frame.columns:
                    null_rows = frame.select(
                        pl.int_range(pl.len()).filter(pl.col(identity_column).is_null()).alias("row")
                    ).get_column("row")
                    if len(null_rows):
                        row_indices = null_rows.head(10).to_list()
                        offending = frame.get_column(identity_column).gather(null_rows.head(10)).to_list()
                        raise ValueError(
                            f"Annotation identity column {identity_column!r} contains null values: "
                            f"row_indices={row_indices!r}, values={offending!r}; expected non-null Int64 identities."
                        )
            ids = frame.get_column("spectrum_id").cast(pl.Int64)
            metadata: dict[str, Any] = {"columns": {}, "row_count": frame.height}
            arrays: dict[str, np.ndarray] = {}
            n = frame.height
            source_ids = ids.to_numpy()
            sorted_rows = np.argsort(source_ids, kind="stable")
            arrays["spectrum_id"] = np.lib.format.open_memmap(root / "spectrum_id.npy", mode="w+", dtype=np.int64, shape=(n,))
            arrays["spectrum_id"][:] = source_ids[sorted_rows]
            arrays["source_row"] = np.lib.format.open_memmap(root / "source_row.npy", mode="w+", dtype=np.int64, shape=(n,))
            arrays["source_row"][:] = sorted_rows
            if "mol_label" in frame.columns:
                arrays["mol_label"] = np.lib.format.open_memmap(root / "mol_label.npy", mode="w+", dtype=np.int64, shape=(n,))
                arrays["mol_label"][:] = frame.get_column("mol_label").cast(pl.Int64).to_numpy()
            names = list(dict.fromkeys(numeric_columns + ([mask_column] if mask_column else [])))
            for name in names:
                if name is None or name not in frame.columns:
                    continue
                dtype = frame.schema[name].base_type()
                lengths = frame.get_column(name).list.len() if dtype == pl.List else None
                if lengths is not None:
                    normalized_lengths = lengths.fill_null(1).cast(pl.Int64).to_numpy()
                    distinct = np.unique(normalized_lengths)
                    ragged = len(distinct) > 1 or (len(distinct) == 1 and distinct[0] == 0)
                else:
                    normalized_lengths = None
                    distinct = np.array([frame.schema[name].size]) if dtype == pl.Array else np.array([1])
                    ragged = False
                if ragged:
                    offsets_path = root / f"{uuid.uuid4().hex}.offsets.npy"
                    offsets = np.lib.format.open_memmap(offsets_path, mode="w+", dtype=np.int64, shape=(n + 1,))
                    offsets[0] = 0
                    offsets[1:] = np.cumsum(normalized_lengths, dtype=np.int64)
                    flat_path = root / f"{uuid.uuid4().hex}.npy"
                    arrays[name] = np.lib.format.open_memmap(flat_path, mode="w+", dtype=np.float32, shape=(int(offsets[-1]),))
                    arrays[f"{name}__offsets"] = offsets
                    metadata["columns"][name] = {"path": flat_path.name, "offset_path": offsets_path.name, "ragged": True}
                    for start in range(0, n, batch_size):
                        end = min(start + batch_size, n)
                        chunk = frame.slice(start, end - start).with_row_index("_row").with_columns(
                            pl.col(name).list.len().fill_null(1).alias("_length")
                        ).explode(name).filter(pl.col("_length") > 0)
                        values = chunk.get_column(name).cast(pl.Float32).fill_null(float("nan")).to_numpy()
                        begin = int(offsets[start])
                        arrays[name][begin:begin + len(values)] = values
                else:
                    width = int(distinct[0]) if len(distinct) else 1
                    width = max(width, 1)
                    arrays[name] = np.lib.format.open_memmap(root / f"{uuid.uuid4().hex}.npy", mode="w+", dtype=np.float32, shape=(n, width))
                    metadata["columns"][name] = {"path": Path(arrays[name].filename).name, "width": width, "ragged": False}
                    for start in range(0, n, batch_size):
                        chunk = frame.slice(start, min(batch_size, n - start)).get_column(name)
                        if dtype == pl.List:
                            chunk = chunk.list.to_array(width).to_numpy()
                            chunk = np.asarray(chunk, dtype=np.float32)
                        elif dtype == pl.Array:
                            chunk = chunk.to_numpy().astype(np.float32, copy=False)
                        else:
                            chunk = chunk.to_numpy().astype(np.float32, copy=False).reshape(-1, 1)
                        arrays[name][start:start + len(chunk)] = chunk
            if mask_column is not None:
                metadata["mask_column"] = mask_column
            metadata["has_mol_label"] = "mol_label" in arrays
            for value in arrays.values():
                if isinstance(value, np.memmap):
                    value.flush()
            arrays.clear()
            return cls(root, metadata)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise

    @classmethod
    def from_lazy(
        cls, annotation_lf: pl.LazyFrame, numeric_columns: list[str], *,
        possible_targets_lf: pl.LazyFrame | None = None,
        scratch_dir: str | Path | None = None, batch_size: int = 65536,
        compare_duplicate_columns: list[str] | None = None,
    ) -> "AnnotationStore":
        """Project and convert annotation columns in bounded Polars batches."""
        parent = Path(scratch_dir).resolve() if scratch_dir else None
        if parent is not None:
            parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="token-annotations-", dir=parent))
        staging = root / "projected.parquet"
        try:
            frame = annotation_lf
            mask_column = None
            if possible_targets_lf is not None:
                external = possible_targets_lf.select(
                    "spectrum_id", pl.col("possible_targets").alias("_external_possible_targets")
                )
                missing = frame.select("spectrum_id").join(external.select("spectrum_id"), on="spectrum_id", how="anti").limit(10).collect()
                if missing.height:
                    raise ValueError(
                        "External possible-target mask is missing annotation spectrum IDs: "
                        f"missing_ids={missing.get_column('spectrum_id').to_list()!r}."
                    )
                frame = frame.join(external, on="spectrum_id", how="left")
                mask_column = "_external_possible_targets"
            elif "possible_targets" in frame.collect_schema().names():
                mask_column = "possible_targets"
            names = list(dict.fromkeys([*numeric_columns, *([mask_column] if mask_column else [])]))
            needed = list(dict.fromkeys(["spectrum_id", *( ["mol_label"] if "mol_label" in frame.collect_schema().names() else []), *names]))
            frame.select(needed).sink_parquet(staging)
            source = pl.scan_parquet(staging)
            schema = source.collect_schema()
            n = int(source.select(pl.len()).collect().item())
            if batch_size <= 0:
                raise ValueError(f"Annotation ingestion batch size must be positive; actual={batch_size}.")
            for identity in ("spectrum_id", "mol_label"):
                if identity in schema:
                    bad = source.filter(pl.col(identity).is_null()).select(
                        pl.col(identity).alias("offending_identity")
                    ).limit(10).collect()
                    if bad.height:
                        raise ValueError(
                            f"Annotation identity column {identity!r} contains null values; "
                            f"offending_rows={bad.to_dicts()!r}, expected non-null Int64 identities."
                        )
            metadata: dict[str, Any] = {"columns": {}, "row_count": n}
            arrays: dict[str, np.ndarray] = {}
            ids_map = np.lib.format.open_memmap(root / "spectrum_id.npy", mode="w+", dtype=np.int64, shape=(n,))
            source_map = np.lib.format.open_memmap(root / "source_row.npy", mode="w+", dtype=np.int64, shape=(n,))
            labels_map = None
            if "mol_label" in schema:
                labels_map = np.lib.format.open_memmap(root / "mol_label.npy", mode="w+", dtype=np.int64, shape=(n,))
            layouts: dict[str, dict[str, Any]] = {}
            for name in names:
                dtype = schema[name]
                if dtype.base_type() == pl.List:
                    lengths, total = cls._list_layout(source, name, batch_size)
                    distinct = np.asarray(sorted(lengths), dtype=np.int64)
                    ragged = len(distinct) > 1 or (len(distinct) == 1 and distinct[0] == 0)
                    width = int(distinct[0]) if len(distinct) == 1 else 0
                elif dtype.base_type() == pl.Array:
                    ragged, width, total = False, int(dtype.size), n * int(dtype.size)
                else:
                    ragged, width, total = False, 1, n
                if ragged:
                    offsets_path = root / f"{uuid.uuid4().hex}.offsets.npy"
                    flat_path = root / f"{uuid.uuid4().hex}.npy"
                    offsets = np.lib.format.open_memmap(offsets_path, mode="w+", dtype=np.int64, shape=(n + 1,))
                    offsets[0] = 0
                    flat = np.lib.format.open_memmap(flat_path, mode="w+", dtype=np.float32, shape=(total,))
                    arrays[name], arrays[f"{name}__offsets"] = flat, offsets
                    layouts[name] = {"path": flat_path.name, "offset_path": offsets_path.name, "ragged": True}
                else:
                    path = root / f"{uuid.uuid4().hex}.npy"
                    arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, max(width, 1)))
                    layouts[name] = {"path": path.name, "width": max(width, 1), "ragged": False}
            cursor = 0
            for chunk in source.collect_batches(chunk_size=batch_size, maintain_order=True):
                count = chunk.height
                ids_map[cursor:cursor + count] = chunk.get_column("spectrum_id").cast(pl.Int64).to_numpy()
                if labels_map is not None:
                    labels_map[cursor:cursor + count] = chunk.get_column("mol_label").cast(pl.Int64).to_numpy()
                for name in names:
                    dtype = schema[name]
                    if layouts[name]["ragged"]:
                        lengths = chunk.get_column(name).list.len().fill_null(1).cast(pl.Int64).to_numpy()
                        offsets = arrays[f"{name}__offsets"]
                        offsets[cursor + 1:cursor + count + 1] = np.cumsum(lengths, dtype=np.int64) + offsets[cursor]
                        selected = chunk.filter(pl.col(name).list.len().fill_null(1) > 0).get_column(name).explode().cast(pl.Float32).fill_null(float("nan")).to_numpy()
                        begin = int(offsets[cursor])
                        arrays[name][begin:begin + len(selected)] = selected
                    else:
                        values = chunk.get_column(name)
                        if dtype.base_type() == pl.List:
                            values = values.list.to_array(layouts[name]["width"])
                            converted = values.to_numpy().astype(np.float32, copy=False)
                        elif dtype.base_type() == pl.Array:
                            converted = values.to_numpy().astype(np.float32, copy=False)
                        else:
                            converted = values.to_numpy().astype(np.float32, copy=False).reshape(-1, 1)
                        arrays[name][cursor:cursor + count] = converted
                cursor += count
            if cursor != n:
                raise RuntimeError(f"Annotation batch ingestion row mismatch: expected={n}, written={cursor}.")
            sorted_rows = np.argsort(ids_map, kind="stable")
            sorted_ids = np.asarray(ids_map[sorted_rows], dtype=np.int64)
            starts = np.r_[0, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1]
            ends = np.r_[starts[1:], len(sorted_ids)]
            selected_rows = np.asarray([sorted_rows[end - 1] for end in ends], dtype=np.int64)
            strict_columns = compare_duplicate_columns or []
            for group_start, group_end in zip(starts, ends, strict=True):
                if group_end - group_start < 2:
                    continue
                group_rows = sorted_rows[group_start:group_end]
                spectrum_id = int(sorted_ids[group_start])
                for column in strict_columns:
                    baseline = int(group_rows[0])
                    conflict = next((int(row) for row in group_rows[1:] if not cls._same_backing_value(arrays, layouts, column, baseline, int(row))), None)
                    if conflict is not None:
                        raise ValueError(
                            f"Conflicting duplicate annotation for column={column!r}, spectrum_id={spectrum_id}: "
                            f"source_rows={group_rows.tolist()!r}; normalized Float32 values differ in mmap backing."
                        )
            unique_count = len(starts)
            indexed_ids = np.lib.format.open_memmap(root / "spectrum_id.unique.npy", mode="w+", dtype=np.int64, shape=(unique_count,))
            indexed_rows = np.lib.format.open_memmap(root / "source_row.unique.npy", mode="w+", dtype=np.int64, shape=(unique_count,))
            indexed_ids[:] = sorted_ids[starts]
            indexed_rows[:] = selected_rows
            ids_map, source_map = indexed_ids, indexed_rows
            metadata["index_paths"] = {"spectrum_id": indexed_ids.filename and Path(indexed_ids.filename).name, "source_row": Path(indexed_rows.filename).name}
            metadata["columns"] = layouts
            metadata["row_count"] = unique_count
            metadata["mask_column"] = mask_column
            metadata["has_mol_label"] = labels_map is not None
            for value in [ids_map, source_map, labels_map, *arrays.values()]:
                if isinstance(value, np.memmap):
                    value.flush()
            arrays.clear()
            return cls(root, metadata)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        finally:
            staging.unlink(missing_ok=True)

    def _open(self) -> dict[str, np.ndarray]:
        if self._pid != os.getpid():
            self._arrays = {
                "spectrum_id": np.load(Path(self.root) / self.metadata.get("index_paths", {}).get("spectrum_id", "spectrum_id.npy"), mmap_mode="r", allow_pickle=False),
                "source_row": np.load(Path(self.root) / self.metadata.get("index_paths", {}).get("source_row", "source_row.npy"), mmap_mode="r", allow_pickle=False),
            }
            if self.metadata["has_mol_label"]:
                self._arrays["mol_label"] = np.load(Path(self.root) / "mol_label.npy", mmap_mode="r", allow_pickle=False)
            for name, spec in self.metadata["columns"].items():
                self._arrays[name] = np.load(Path(self.root) / spec["path"], mmap_mode="r", allow_pickle=False)
                if spec["ragged"]:
                    self._arrays[f"{name}__offsets"] = np.load(Path(self.root) / spec["offset_path"], mmap_mode="r", allow_pickle=False)
            self._pid = os.getpid()
        return self._arrays

    @property
    def spectrum_ids(self) -> np.ndarray:
        """Return canonical indexed spectrum IDs as an owned Int64 array."""
        return np.array(self._open()["spectrum_id"], dtype=np.int64, copy=True)

    def lookup(self, ids: np.ndarray, column: str) -> np.ndarray:
        arrays = self._open()
        keys = arrays["spectrum_id"]
        requested = np.asarray(ids, dtype=np.int64)
        offsets = np.searchsorted(keys, requested)
        valid = offsets < len(keys)
        valid[valid] &= keys[offsets[valid]] == requested[valid]
        if not valid.all():
            raise KeyError(f"Spectrum IDs missing from annotation store column={column!r}: {requested[~valid][:10].tolist()!r}.")
        rows = arrays["source_row"][offsets]
        spec = self.metadata["columns"][column]
        if not spec["ragged"]:
            return np.array(arrays[column][rows], copy=True)
        row_offsets = arrays[f"{column}__offsets"]
        widths = row_offsets[rows + 1] - row_offsets[rows]
        if len(np.unique(widths)) > 1:
            raise ValueError(f"Ragged annotation batch has inconsistent widths: column={column!r}, spectrum_ids={requested.tolist()!r}, widths={widths.tolist()!r}.")
        width = int(widths[0]) if len(widths) else 0
        result = np.empty((len(rows), width), dtype=np.float32)
        for index, source_row in enumerate(rows):
            start, end = int(row_offsets[source_row]), int(row_offsets[source_row + 1])
            result[index] = arrays[column][start:end]
        return result

    def lookup_labels(self, ids: np.ndarray) -> np.ndarray:
        arrays = self._open()
        keys = arrays["spectrum_id"]
        requested = np.asarray(ids, dtype=np.int64)
        offsets = np.searchsorted(keys, requested)
        valid = offsets < len(keys)
        valid[valid] &= keys[offsets[valid]] == requested[valid]
        if not valid.all():
            raise KeyError(f"Spectrum IDs missing from molecule-label annotations: {requested[~valid][:10].tolist()!r}.")
        rows = arrays["source_row"][offsets]
        return np.array(arrays["mol_label"][rows], dtype=np.int64, copy=True)

    def close(self, *, dispose: bool = False) -> None:
        self._arrays.clear()
        self._pid = None
        if dispose and self._owner:
            shutil.rmtree(self.root)
            self._owner = False

    def __getstate__(self) -> dict[str, Any]:
        return {"root": self.root, "metadata": self.metadata, "_arrays": {}, "_pid": None, "_owner": False}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.root, self.metadata = state["root"], state["metadata"]
        self._arrays, self._pid, self._owner = {}, None, False
