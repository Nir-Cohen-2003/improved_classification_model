"""Keyed, disk-backed storage for raw spectrum embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl


class ParquetEmbeddingWriter:
    """Write raw embedding batches to typed Parquet chunks, then consolidate."""

    def __init__(self, output_path: Path, embedding_column: str, dimension: int, chunk_dir: Path | None = None):
        self.output_path = Path(output_path)
        self.embedding_column = embedding_column
        self.dimension = int(dimension)
        self.chunk_dir = Path(chunk_dir) if chunk_dir is not None else self.output_path.with_name(self.output_path.name + ".chunks")
        self.chunk_dir.mkdir(parents=True, exist_ok=True)
        self._chunk_paths: list[Path] = []
        self._closed = False
        self._rows = 0

    def write(self, spectrum_ids: np.ndarray, embeddings: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError(f"Cannot write a closed embedding writer: {self.output_path}.")
        ids = np.asarray(spectrum_ids, dtype=np.int64)
        values = np.asarray(embeddings, dtype=np.float32)
        if ids.ndim != 1 or values.ndim != 2 or len(ids) != len(values) or values.shape[1] != self.dimension:
            raise ValueError(f"Embedding batch mismatch: ids_shape={ids.shape}, embeddings_shape={values.shape}, expected_dimension={self.dimension}.")
        if not np.isfinite(values).all():
            raise ValueError(f"Embedding batch contains non-finite values: rows={len(ids)}, dimension={self.dimension}.")
        unique_ids, counts = np.unique(ids, return_counts=True)
        if np.any(counts > 1):
            raise ValueError(f"Embedding batch has duplicate spectrum IDs: examples={unique_ids[counts > 1][:5].tolist()}.")
        index = len(self._chunk_paths)
        chunk_path = self.chunk_dir / f"chunk-{index:08d}.parquet"
        vector_series = pl.Series(self.embedding_column, values).arr.to_list()
        pl.DataFrame({"spectrum_id": ids, self.embedding_column: vector_series}).write_parquet(chunk_path)
        del vector_series
        self._chunk_paths.append(chunk_path)
        self._rows += len(ids)

    @property
    def row_count(self) -> int:
        return self._rows

    def finish(self, expected_ids: np.ndarray | None = None) -> Path:
        if self._closed:
            raise RuntimeError(f"Embedding writer already closed: {self.output_path}.")
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.output_path.with_name(self.output_path.name + ".publishing")
        temporary_path.unlink(missing_ok=True)
        try:
            if self._chunk_paths:
                scan = pl.scan_parquet([str(path) for path in self._chunk_paths])
                scan.sink_parquet(temporary_path, engine="streaming")
            else:
                pl.DataFrame({"spectrum_id": pl.Series([], dtype=pl.Int64), self.embedding_column: pl.Series([], dtype=pl.List(pl.Float32))}).write_parquet(temporary_path)
            persisted = pl.scan_parquet(temporary_path)
            summary = persisted.select(pl.len().alias("rows"), pl.col("spectrum_id").n_unique().alias("unique_ids")).collect()
            rows, unique = int(summary["rows"][0]), int(summary["unique_ids"][0])
            if rows != self._rows or unique != rows:
                raise ValueError(f"Consolidated embedding store key/count mismatch: path={self.output_path}, expected_rows={self._rows}, observed_rows={rows}, unique_ids={unique}.")
            if expected_ids is not None:
                expected = np.asarray(expected_ids, dtype=np.int64)
                keys = persisted.select(pl.col("spectrum_id")).collect()["spectrum_id"].to_numpy()
                missing = np.setdiff1d(expected, keys)[:5].tolist()
                extra = np.setdiff1d(keys, expected)[:5].tolist()
                if len(keys) != len(expected) or missing or extra:
                    raise ValueError(f"Consolidated embedding store coverage mismatch: path={self.output_path}, expected={len(expected)}, observed={len(keys)}, missing_ids={missing}, extra_ids={extra}.")
            temporary_path.replace(self.output_path)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
        for path in self._chunk_paths:
            path.unlink()
        self.chunk_dir.rmdir()
        self._closed = True
        return self.output_path

    def abort(self) -> None:
        for path in self._chunk_paths:
            path.unlink(missing_ok=True)
        if self.chunk_dir.exists():
            self.chunk_dir.rmdir()
        self._closed = True


@dataclass
class ParquetEmbeddingSource:
    """Load only selected rows from a raw per-spectrum embedding store."""

    path: Path
    embedding_column: str
    feature_dim: int
    classifier_ids: np.ndarray
    spectrum_ids: np.ndarray
    molecule_ids: np.ndarray | None
    pooling_strategy: str | None
    target_path: Path | None = None
    target_column: str | None = None
    target_dim: int | None = None
    fidelity_fraction: float | None = None

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.classifier_ids = np.asarray(self.classifier_ids, dtype=np.int64)
        self.spectrum_ids = np.asarray(self.spectrum_ids, dtype=np.int64)
        self.molecule_ids = None if self.molecule_ids is None else np.asarray(self.molecule_ids, dtype=np.int64)
        if self.spectrum_ids.ndim != 1 or len(np.unique(self.spectrum_ids)) != len(self.spectrum_ids):
            raise ValueError(f"Embedding source spectrum IDs must be unique 1-D keys: path={self.path}, shape={self.spectrum_ids.shape}.")
        if self.pooling_strategy is None:
            if not np.array_equal(self.classifier_ids, self.spectrum_ids):
                raise ValueError("Unpooled embedding source classifier IDs must equal canonical spectrum IDs.")
        elif self.pooling_strategy == "mean":
            if self.molecule_ids is None or self.molecule_ids.shape != self.spectrum_ids.shape:
                raise ValueError(f"Mean embedding source requires aligned molecule IDs: spectrum_shape={self.spectrum_ids.shape}, molecule_shape={None if self.molecule_ids is None else self.molecule_ids.shape}.")
            expected = np.unique(self.molecule_ids)
            if not np.array_equal(self.classifier_ids, expected):
                raise ValueError(f"Mean source classifier IDs must be sorted unique molecule IDs: expected_head={expected[:5].tolist()}, observed_head={self.classifier_ids[:5].tolist()}.")
        else:
            from .utils.pooling import POOLING_STRATEGIES

            if self.pooling_strategy not in POOLING_STRATEGIES:
                raise ValueError(f"Deferred feature source has unsupported pooling strategy={self.pooling_strategy!r}, supported={POOLING_STRATEGIES!r}.")
            if self.molecule_ids is None or self.molecule_ids.shape != self.spectrum_ids.shape:
                raise ValueError(f"Pooled embedding source requires aligned molecule IDs: spectrum_shape={self.spectrum_ids.shape}, molecule_shape={None if self.molecule_ids is None else self.molecule_ids.shape}.")
            expected = np.unique(self.molecule_ids)
            if not np.array_equal(self.classifier_ids, expected):
                raise ValueError(f"Pooled source classifier IDs must be sorted unique molecule IDs: expected_head={expected[:5].tolist()}, observed_head={self.classifier_ids[:5].tolist()}.")
        scan = pl.scan_parquet(self.path)
        schema = scan.collect_schema()
        if "spectrum_id" not in schema or self.embedding_column not in schema:
            raise ValueError(f"Embedding store columns missing: path={self.path}, expected=spectrum_id/{self.embedding_column}, observed={schema.names()}.")
        if not isinstance(schema[self.embedding_column], pl.List):
            raise ValueError(f"Embedding store vector column must use List values: path={self.path}, column={self.embedding_column!r}, observed_dtype={schema[self.embedding_column]}.")
        checks = scan.select(
            pl.len().alias("rows"),
            pl.col("spectrum_id").n_unique().alias("unique_ids"),
            pl.col(self.embedding_column).is_null().sum().alias("null_vectors"),
            (pl.col(self.embedding_column).list.len() != self.feature_dim).sum().alias("wrong_dimensions"),
            pl.col(self.embedding_column).list.eval(pl.element().is_not_null() & pl.element().cast(pl.Float32).is_finite()).list.all().all().alias("finite"),
        ).collect(engine="streaming")
        rows = int(checks["rows"][0])
        finite_after_normalization = bool(checks["finite"][0])
        if not finite_after_normalization:
            invalid_ids = (scan.filter(~pl.col(self.embedding_column).list.eval(
                pl.element().is_not_null() & pl.element().cast(pl.Float32).is_finite()
            ).list.all()).select("spectrum_id").limit(5).collect(engine="streaming")["spectrum_id"].to_list())
        else:
            invalid_ids = []
        if rows != len(self.spectrum_ids) or int(checks["unique_ids"][0]) != rows or int(checks["null_vectors"][0]) or int(checks["wrong_dimensions"][0]) or not finite_after_normalization:
            raise ValueError(f"Invalid embedding store schema/data: path={self.path}, expected_rows={len(self.spectrum_ids)}, observed_rows={rows}, unique_ids={int(checks['unique_ids'][0])}, null_vectors={int(checks['null_vectors'][0])}, wrong_dimensions={int(checks['wrong_dimensions'][0])}, float32_normalized_finite={finite_after_normalization}, offending_spectrum_ids={invalid_ids}, expected_dimension={self.feature_dim}.")
        observed_ids = scan.select("spectrum_id").collect(engine="streaming")["spectrum_id"].to_numpy().astype(np.int64, copy=False)
        missing = np.setdiff1d(self.spectrum_ids, observed_ids)[:5].tolist()
        extra = np.setdiff1d(observed_ids, self.spectrum_ids)[:5].tolist()
        if missing or extra:
            raise ValueError(f"Embedding source key coverage mismatch: path={self.path}, missing_spectrum_ids={missing}, extra_spectrum_ids={extra}.")
        if self.fidelity_fraction is not None:
            self._validate_fidelity_targets()

    def _validate_fidelity_targets(self) -> None:
        if self.target_path is None or self.target_column is None or self.target_dim is None or self.molecule_ids is None:
            raise ValueError("Fidelity source requires target path, column, dimension, and molecule association.")
        target_scan = pl.scan_parquet(self.target_path)
        target_schema = target_scan.collect_schema()
        target_dtype = target_schema[self.target_column] if self.target_column in target_schema else None
        if "spectrum_id" not in target_schema or target_dtype is None or not isinstance(target_dtype, (pl.List, pl.Array)):
            raise ValueError(f"Fidelity target schema mismatch: path={self.target_path}, expected=spectrum_id and List/Array column {self.target_column!r}, observed_schema={target_schema}.")
        target_vector = pl.col(self.target_column).cast(pl.List(pl.Float32))
        target_checks = target_scan.select(
            pl.len().alias("rows"),
            pl.col("spectrum_id").n_unique().alias("unique_ids"),
            target_vector.is_null().sum().alias("null_vectors"),
            (target_vector.list.len() != self.target_dim).sum().alias("wrong_dimensions"),
            target_vector.list.eval(pl.element().is_not_null() & pl.element().is_finite()).list.all().all().alias("finite"),
        ).collect(engine="streaming")
        target_rows_count = int(target_checks["rows"][0])
        target_keys = target_scan.select("spectrum_id").collect(engine="streaming")["spectrum_id"].to_numpy().astype(np.int64, copy=False)
        missing_targets = np.setdiff1d(self.spectrum_ids, target_keys)[:5].tolist()
        extra_targets = np.setdiff1d(target_keys, self.spectrum_ids)[:5].tolist()
        if (target_rows_count != len(self.spectrum_ids) or int(target_checks["unique_ids"][0]) != target_rows_count
                or int(target_checks["null_vectors"][0]) or int(target_checks["wrong_dimensions"][0])
                or not bool(target_checks["finite"][0]) or missing_targets or extra_targets):
            raise ValueError(f"Invalid fidelity target table: path={self.target_path}, expected_rows={len(self.spectrum_ids)}, observed_rows={target_rows_count}, unique_ids={int(target_checks['unique_ids'][0])}, null_vectors={int(target_checks['null_vectors'][0])}, wrong_dimensions={int(target_checks['wrong_dimensions'][0])}, all_finite={bool(target_checks['finite'][0])}, missing_spectrum_ids={missing_targets}, extra_spectrum_ids={extra_targets}, expected_dimension={self.target_dim}.")
        association = pl.DataFrame({"spectrum_id": self.spectrum_ids, "__molecule_id": self.molecule_ids}).lazy()
        joined = target_scan.select("spectrum_id", target_vector.alias(self.target_column)).join(association, on="spectrum_id", how="inner")
        # Bound the wide grouped state: a 2,048-column min/max aggregation at once
        # can dwarf the selected output even though only a few molecule IDs return.
        for start in range(0, self.target_dim, 256):
            dimensions = range(start, min(start + 256, self.target_dim))
            dimension_names = [f"__t{i}" for i in dimensions]
            target_rows = joined.with_columns([
                pl.col(self.target_column).list.get(i).cast(pl.Float32).alias(f"__t{i}")
                for i in dimensions
            ])
            stats = target_rows.group_by("__molecule_id").agg([
                expression.alias(alias)
                for i in dimensions
                for expression, alias in (
                    (pl.col(f"__t{i}").min(), f"__min{i}"),
                    (pl.col(f"__t{i}").max(), f"__max{i}"),
                )
            ])
            differing = [pl.col(f"__min{i}") != pl.col(f"__max{i}") for i in dimensions]
            invalid = stats.filter(pl.any_horizontal(differing)).select("__molecule_id").limit(5).collect(engine="streaming")
            if invalid.height:
                raise ValueError(f"Fidelity targets must be exactly consistent per molecule after float32 normalization: path={self.target_path}, offending_molecule_ids={invalid['__molecule_id'].to_list()}, dimensions={dimension_names}, expected_dimension={self.target_dim}.")

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.classifier_ids), self.feature_dim

    @property
    def row_count(self) -> int:
        return len(self.classifier_ids)

    def load_rows(self, requested_ids: Iterable[int]) -> np.ndarray:
        requested = np.asarray(list(requested_ids), dtype=np.int64)
        if requested.ndim != 1 or len(np.unique(requested)) != len(requested):
            raise ValueError(f"Requested feature IDs must be unique 1-D keys: shape={requested.shape}, unique={len(np.unique(requested))}.")
        if len(requested) == 0:
            return np.empty((0, self.feature_dim), dtype=np.float32)
        available = set(int(value) for value in self.classifier_ids)
        unknown = [int(value) for value in requested if int(value) not in available]
        if unknown:
            raise ValueError(f"Requested feature IDs absent from source metadata: path={self.path}, ids={unknown[:5]}.")
        if self.pooling_strategy == "mean":
            assert self.molecule_ids is not None
            spectrum_mask = np.isin(self.molecule_ids, requested)
            selected_spectra = self.spectrum_ids[spectrum_mask]
            selected_molecules = self.molecule_ids[spectrum_mask]
            association = pl.DataFrame({"spectrum_id": selected_spectra, "__molecule_id": selected_molecules}).lazy()
            query = (pl.scan_parquet(self.path)
                     .filter(pl.col("spectrum_id").is_in(selected_spectra.tolist()))
                     .select("spectrum_id", pl.col(self.embedding_column).list.to_array(self.feature_dim).alias("__vector"))
                     .join(association, on="spectrum_id", how="inner"))
            frame = query.group_by("__molecule_id").agg([
                pl.col("__vector").arr.get(i).cast(pl.Float32).mean().alias(f"__f{i}")
                for i in range(self.feature_dim)
            ]).collect(engine="streaming")
            keys = frame["__molecule_id"].to_numpy().astype(np.int64, copy=False)
            if len(keys) != len(requested):
                raise ValueError(f"Selected mean source coverage mismatch: path={self.path}, requested={len(requested)}, observed={len(keys)}.")
            values = frame.select([f"__f{i}" for i in range(self.feature_dim)]).to_numpy().astype(np.float32, copy=False)
            collected_positions = {int(key): index for index, key in enumerate(keys.tolist())}
            result_by_id = values[np.asarray(
                [collected_positions[int(key)] for key in requested], dtype=np.int64
            )]
            keys = requested
            del frame, query, values
        elif self.pooling_strategy is not None:
            from .utils.pooling import pool_embeddings_numpy

            assert self.molecule_ids is not None
            spectrum_mask = np.isin(self.molecule_ids, requested)
            selected_spectra = self.spectrum_ids[spectrum_mask]
            selected_molecules = self.molecule_ids[spectrum_mask]
            frame = (pl.scan_parquet(self.path)
                     .filter(pl.col("spectrum_id").is_in(selected_spectra.tolist()))
                     .select("spectrum_id", *[
                         pl.col(self.embedding_column).list.get(i).cast(pl.Float32).alias(f"__f{i}")
                         for i in range(self.feature_dim)
                     ]).collect(engine="streaming"))
            keys = frame["spectrum_id"].to_numpy().astype(np.int64, copy=False)
            raw = frame.select([f"__f{i}" for i in range(self.feature_dim)]).to_numpy().astype(np.float32, copy=False)
            order = {int(key): index for index, key in enumerate(keys.tolist())}
            aligned = raw[np.asarray([order[int(key)] for key in selected_spectra], dtype=np.int64)]
            result_by_id, pooled_ids = pool_embeddings_numpy(aligned, selected_molecules, self.pooling_strategy)
            if not np.array_equal(pooled_ids, requested):
                positions = {int(key): index for index, key in enumerate(pooled_ids.tolist())}
                result_by_id = result_by_id[np.asarray([positions[int(key)] for key in requested], dtype=np.int64)]
                pooled_ids = requested
            keys = pooled_ids
            del raw, aligned, frame
        else:
            query = pl.scan_parquet(self.path).filter(pl.col("spectrum_id").is_in(requested.tolist())).select("spectrum_id", self.embedding_column)
            frame = query.select([pl.col("spectrum_id"), *[
                pl.col(self.embedding_column).list.get(i).cast(pl.Float32).alias(f"__f{i}")
                for i in range(self.feature_dim)
            ]]).collect(engine="streaming")
            keys = frame["spectrum_id"].to_numpy().astype(np.int64, copy=False)
            result_by_id = frame.select([f"__f{i}" for i in range(self.feature_dim)]).to_numpy().astype(np.float32, copy=False)
            if result_by_id.shape != (len(keys), self.feature_dim):
                raise ValueError(f"Raw embedding vector shape mismatch: path={self.path}, observed={result_by_id.shape}, expected={(len(keys), self.feature_dim)}.")
        if len(keys) != len(requested) or len(np.unique(keys)) != len(keys):
            raise ValueError(f"Selected source coverage mismatch: path={self.path}, requested={len(requested)}, observed={len(keys)}, unique={len(np.unique(keys))}, requested_head={requested[:5].tolist()}, observed_head={keys[:5].tolist()}.")
        if self.pooling_strategy == "mean":
            result = result_by_id
        else:
            order = {int(key): index for index, key in enumerate(keys.tolist())}
            result = result_by_id[np.asarray([order[int(key)] for key in requested], dtype=np.int64)]
        del result_by_id
        if self.fidelity_fraction is not None:
            if self.target_path is None or self.target_column is None or self.target_dim is None:
                raise ValueError("Fidelity source requires target path, column, and dimension.")
            target = self._load_pooled_targets(requested)
            from src.training.embedding_ablation import mix_embeddings_numpy
            result = mix_embeddings_numpy(result, target, self.fidelity_fraction, expected_dim=self.target_dim)
            del target
        return result

    def _load_pooled_targets(self, requested: np.ndarray) -> np.ndarray:
        assert self.molecule_ids is not None and self.target_path is not None and self.target_column is not None and self.target_dim is not None
        spectrum_mask = np.isin(self.molecule_ids, requested)
        association = pl.DataFrame({"spectrum_id": self.spectrum_ids[spectrum_mask], "__molecule_id": self.molecule_ids[spectrum_mask]}).lazy()
        query = (pl.scan_parquet(self.target_path)
                 .filter(pl.col("spectrum_id").is_in(self.spectrum_ids[spectrum_mask].tolist()))
                 .select("spectrum_id", pl.col(self.target_column).cast(pl.List(pl.Float32)).alias(self.target_column)).join(association, on="spectrum_id", how="inner"))
        frame = query.group_by("__molecule_id").agg(
            pl.col(self.target_column).first().alias("__target")
        ).collect(engine="streaming")
        keys = frame["__molecule_id"].to_numpy().astype(np.int64, copy=False)
        if len(keys) != len(requested):
            raise ValueError(f"Selected fidelity target coverage mismatch: path={self.target_path}, requested={len(requested)}, observed={len(keys)}.")
        vector = frame.select(pl.col("__target").list.to_array(self.target_dim))
        values = vector.to_series().to_numpy().astype(np.float32, copy=False)
        collected_positions = {int(key): index for index, key in enumerate(keys.tolist())}
        result = values[np.asarray(
            [collected_positions[int(key)] for key in requested], dtype=np.int64
        )]
        del frame, vector, values, keys
        return result
