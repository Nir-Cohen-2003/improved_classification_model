"""Leakage-safe feature assembly for list-exclude CV.

The functions in this module operate on already extracted, source-bound
per-spectrum vectors.  They deliberately join by spectrum identity and apply
molecule pooling only after encoder aggregation; positional concatenation and
per-encoder pooling are both rejected by construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl

OOF_MIX_POLICY = "oof_weighted_mean_v1"
INFERENCE_MEAN_POLICY = "all_encoder_spectrum_mean_v1"


@dataclass(frozen=True)
class CVTrainingFeatures:
    """Canonical included feature population consumed by train-only fitting."""
    X: np.ndarray
    y: np.ndarray
    possible_targets: np.ndarray
    spectrum_ids: np.ndarray | None = None
    molecule_ids: np.ndarray | None = None
    target_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class CVEvaluationFeatures:
    """Canonical labelled or label-free evaluation feature population."""
    X: np.ndarray
    possible_targets: np.ndarray
    spectrum_ids: np.ndarray | None = None
    molecule_ids: np.ndarray | None = None
    y: np.ndarray | None = None
    target_names: tuple[str, ...] = ()


def _as_frame(value: Any, *, fold: int, spectrum_key: str, feature_column: str) -> pl.DataFrame:
    if isinstance(value, pl.DataFrame):
        frame = value
    elif isinstance(value, Mapping):
        rows = [{spectrum_key: key, feature_column: vector} for key, vector in value.items()]
        frame = pl.DataFrame(rows)
    else:
        raise TypeError(f"encoder output for fold={fold} must be a Polars DataFrame or mapping, got {type(value).__name__}.")
    if spectrum_key not in frame.columns or feature_column not in frame.columns:
        raise ValueError(
            f"encoder output fold={fold} must contain {spectrum_key!r} and {feature_column!r}; "
            f"actual columns={frame.columns!r}."
        )
    if frame.get_column(spectrum_key).null_count():
        raise ValueError(f"encoder output fold={fold} contains null spectrum IDs.")
    if frame.get_column(spectrum_key).n_unique() != frame.height:
        raise ValueError(f"encoder output fold={fold} contains duplicate spectrum IDs: rows={frame.height}, unique={frame.get_column(spectrum_key).n_unique()}.")
    vectors = []
    dimension = None
    for spectrum_id, vector in zip(frame[spectrum_key].to_list(), frame[feature_column].to_list()):
        array = np.asarray(vector, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"encoder output fold={fold}, spectrum_id={spectrum_id!r} has dimension {array.shape}; expected one-dimensional feature vector.")
        if dimension is None:
            dimension = int(array.size)
        elif array.size != dimension:
            raise ValueError(f"encoder output fold={fold}, spectrum_id={spectrum_id!r} has dimension={array.size}, expected={dimension}.")
        if not np.isfinite(array).all():
            raise ValueError(f"encoder output fold={fold}, spectrum_id={spectrum_id!r} contains non-finite values.")
        vectors.append(array.tolist())
    if dimension is None:
        # Empty excluded/inference populations are valid and are reported as
        # unavailable by the report layer.  Keep a schemaful frame so all
        # encoder coverage checks still run.
        return frame.select([spectrum_key, feature_column])
    return frame.select([spectrum_key]).with_columns(pl.Series(feature_column, vectors))


def _normalise_outputs(
    encoder_outputs: Mapping[int, Any], *, spectrum_key: str, feature_column: str,
) -> dict[int, pl.DataFrame]:
    if not encoder_outputs:
        raise ValueError("CV feature assembly requires at least one encoder output.")
    actual = sorted(int(fold) for fold in encoder_outputs)
    expected = list(range(len(actual)))
    if actual != expected:
        raise ValueError(f"Encoder fold IDs must be contiguous [0..k-1]; actual={actual!r}.")
    frames = {fold: _as_frame(encoder_outputs[fold], fold=fold, spectrum_key=spectrum_key, feature_column=feature_column) for fold in actual}
    ids = set(frames[0][spectrum_key].to_list())
    if frames[0].height == 0:
        if any(frame.height != 0 for frame in frames.values()):
            raise ValueError("Encoder outputs disagree on empty/nonempty spectrum coverage.")
        return frames
    dimension = len(frames[0][feature_column][0])
    for fold, frame in frames.items():
        current_ids = set(frame[spectrum_key].to_list())
        if current_ids != ids:
            missing = sorted(ids - current_ids)[:10]
            extra = sorted(current_ids - ids)[:10]
            raise ValueError(f"Encoder fold={fold} spectrum coverage differs from fold=0: missing={missing!r}, extra={extra!r}.")
        actual_dimension = len(frame[feature_column][0])
        if actual_dimension != dimension:
            raise ValueError(f"Encoder fold={fold} feature dimension={actual_dimension}, expected={dimension} from fold=0.")
    return frames


def _assignment_frame(assignments: Any, *, spectrum_key: str, fold_key: str) -> pl.DataFrame:
    if isinstance(assignments, pl.DataFrame):
        frame = assignments
    elif isinstance(assignments, Mapping):
        frame = pl.DataFrame({spectrum_key: list(assignments), fold_key: list(assignments.values())})
    else:
        raise TypeError(f"fold assignments must be a Polars DataFrame or mapping, got {type(assignments).__name__}.")
    if spectrum_key not in frame.columns or fold_key not in frame.columns:
        raise ValueError(f"fold assignments must contain {spectrum_key!r} and {fold_key!r}; actual={frame.columns!r}.")
    if frame[fold_key].null_count() or frame[spectrum_key].null_count():
        raise ValueError("fold assignments cannot contain null spectrum IDs or fold IDs.")
    if frame[spectrum_key].n_unique() != frame.height:
        raise ValueError("fold assignments contain duplicate spectrum IDs; each spectrum must have exactly one held-out fold.")
    return frame.select([spectrum_key, fold_key])


def _vector_map(frame: pl.DataFrame, *, spectrum_key: str, feature_column: str) -> dict[Any, np.ndarray]:
    return {key: np.asarray(value, dtype=np.float64) for key, value in zip(frame[spectrum_key].to_list(), frame[feature_column].to_list())}


def _pool(frame: pl.DataFrame, *, pooling: str | Callable[[np.ndarray], np.ndarray] | None, spectrum_key: str, molecule_key: str, feature_column: str) -> pl.DataFrame:
    if pooling is None:
        return frame
    if molecule_key not in frame.columns:
        raise ValueError(f"molecule pooling requires {molecule_key!r}; actual columns={frame.columns!r}.")
    groups: dict[Any, list[np.ndarray]] = {}
    for molecule, vector in zip(frame[molecule_key].to_list(), frame[feature_column].to_list()):
        groups.setdefault(molecule, []).append(np.asarray(vector, dtype=np.float64))
    rows = []
    for molecule, vectors in groups.items():
        matrix = np.stack(vectors)
        if callable(pooling):
            pooled = np.asarray(pooling(matrix), dtype=np.float64)
        elif pooling in {"mean", "median", "density", "robust", "cluster"}:
            # Reuse the canonical model pooling implementation so CV does not
            # silently narrow the supported classifier configuration.
            import torch
            from ..model.pooling import pool_embeddings_torch
            pooled = pool_embeddings_torch(
                torch.as_tensor(matrix, dtype=torch.float64),
                torch.zeros(matrix.shape[0], dtype=torch.int64),
                pooling,
            ).detach().cpu().numpy()[0]
        else:
            raise ValueError(f"CV feature pooling strategy {pooling!r} is not supported by the canonical pooling implementation; expected one of mean, median, density, robust, cluster.")
        if pooled.ndim != 1 or not np.isfinite(pooled).all():
            raise ValueError(f"Pooling for molecule={molecule!r} returned invalid feature shape/values: shape={pooled.shape}.")
        rows.append({molecule_key: molecule, feature_column: pooled.tolist()})
    if not rows:
        return pl.DataFrame({molecule_key: pl.Series([], dtype=frame[molecule_key].dtype), feature_column: pl.Series([], dtype=pl.List(pl.Float64))})
    return pl.DataFrame(rows)


def _with_metadata(frame: pl.DataFrame, assignments: pl.DataFrame, *, spectrum_key: str, fold_key: str, molecule_key: str | None, source: pl.DataFrame | None) -> pl.DataFrame:
    output = frame.join(assignments, on=spectrum_key, how="left", validate="1:1")
    if output[fold_key].null_count():
        missing = output.filter(pl.col(fold_key).is_null())[spectrum_key].to_list()[:10]
        raise ValueError(f"Feature output has spectra without fold assignments: missing={missing!r}.")
    if molecule_key and source is not None and molecule_key in source.columns:
        metadata = source.select([spectrum_key, molecule_key]).unique(subset=[spectrum_key])
        output = output.join(metadata, on=spectrum_key, how="left", validate="1:1")
    return output


def assemble_cv_training_features(
    encoder_outputs: Mapping[int, Any], assignments: Any, mix_weight: float = 0.0, *,
    spectrum_key: str = "spectrum_id", fold_key: str = "heldout_fold_id", feature_column: str = "feature",
    molecule_key: str | None = None, metadata: pl.DataFrame | None = None, pooling: str | Callable[[np.ndarray], np.ndarray] | None = None,
) -> pl.DataFrame:
    """Create included training features with the exact OOF/mix formula."""
    if isinstance(mix_weight, bool) or not isinstance(mix_weight, (int, float)) or not np.isfinite(mix_weight) or not 0 <= mix_weight <= 1:
        raise ValueError(f"mix_weight must be a finite non-boolean number in [0, 1]; got {mix_weight!r}.")
    frames = _normalise_outputs(encoder_outputs, spectrum_key=spectrum_key, feature_column=feature_column)
    assignment_frame = _assignment_frame(assignments, spectrum_key=spectrum_key, fold_key=fold_key)
    reference = frames[0].join(assignment_frame, on=spectrum_key, how="inner", validate="1:1")
    if reference.height != frames[0].height:
        raise ValueError(f"Training assignment coverage differs from encoder output: assigned={reference.height}, encoder_rows={frames[0].height}.")
    vectors = {fold: _vector_map(frame, spectrum_key=spectrum_key, feature_column=feature_column) for fold, frame in frames.items()}
    rows = []
    denominator = 1.0 + (len(frames) - 1) * float(mix_weight)
    for spectrum_id, heldout in zip(reference[spectrum_key].to_list(), reference[fold_key].to_list()):
        if isinstance(heldout, bool) or not isinstance(heldout, (int, np.integer)) or int(heldout) not in vectors:
            raise ValueError(f"Spectrum {spectrum_id!r} has invalid heldout fold={heldout!r}; available={sorted(vectors)}.")
        heldout = int(heldout)
        vector = (vectors[heldout][spectrum_id] + float(mix_weight) * sum((vectors[fold][spectrum_id] for fold in vectors if fold != heldout), start=np.zeros_like(vectors[heldout][spectrum_id]))) / denominator
        rows.append({spectrum_key: spectrum_id, feature_column: vector.tolist()})
    metadata_for_pool = metadata
    if metadata_for_pool is None and isinstance(assignments, pl.DataFrame) and molecule_key and molecule_key in assignments.columns:
        metadata_for_pool = assignments.select([spectrum_key, molecule_key])
    result = _with_metadata(pl.DataFrame(rows), assignment_frame, spectrum_key=spectrum_key, fold_key=fold_key, molecule_key=molecule_key, source=metadata_for_pool)
    return _pool(result, pooling=pooling, spectrum_key=spectrum_key, molecule_key=molecule_key or "mol_label", feature_column=feature_column)


def assemble_cv_inference_features(
    encoder_outputs: Mapping[int, Any], *, spectrum_key: str = "spectrum_id", feature_column: str = "feature",
    molecule_key: str | None = None, metadata: pl.DataFrame | None = None, pooling: str | Callable[[np.ndarray], np.ndarray] | None = None,
    ablation_target_column: str | None = None, ablation_fraction: float | None = None,
    ablation_expected_dim: int | None = None,
) -> pl.DataFrame:
    """Average all encoder outputs per spectrum, then optionally pool molecules."""
    frames = _normalise_outputs(encoder_outputs, spectrum_key=spectrum_key, feature_column=feature_column)
    maps = [_vector_map(frame, spectrum_key=spectrum_key, feature_column=feature_column) for frame in frames.values()]
    ids = list(frames[0][spectrum_key])
    rows = [{spectrum_key: spectrum_id, feature_column: np.mean(np.stack([mapping[spectrum_id] for mapping in maps]), axis=0).tolist()} for spectrum_id in ids]
    if not rows:
        result = pl.DataFrame({spectrum_key: pl.Series([], dtype=frames[0][spectrum_key].dtype), feature_column: pl.Series([], dtype=pl.List(pl.Float64))})
    else:
        result = pl.DataFrame(rows)
    if molecule_key and metadata is not None:
        if spectrum_key not in metadata.columns or molecule_key not in metadata.columns:
            raise ValueError(f"Inference metadata must contain {spectrum_key!r} and {molecule_key!r}; actual={metadata.columns!r}.")
        result = result.join(metadata.select([spectrum_key, molecule_key]).unique(subset=[spectrum_key]), on=spectrum_key, how="left", validate="1:1")
        if result.get_column(molecule_key).null_count():
            raise ValueError(f"Inference metadata is missing molecule IDs for spectra={[value for value in result.filter(pl.col(molecule_key).is_null())[spectrum_key].to_list()[:10]]!r}.")
    pooled = _pool(result, pooling=pooling, spectrum_key=spectrum_key, molecule_key=molecule_key or "mol_label", feature_column=feature_column)
    if ablation_target_column is None:
        return pooled
    if metadata is None or ablation_target_column not in metadata.columns:
        raise ValueError(f"CV embedding ablation requires metadata column={ablation_target_column!r}; actual={metadata.columns if metadata is not None else None!r}.")
    if ablation_fraction is None or isinstance(ablation_fraction, bool) or not isinstance(ablation_fraction, (int, float)) or not np.isfinite(float(ablation_fraction)) or not 0 <= float(ablation_fraction) <= 1:
        raise ValueError(f"CV embedding ablation fraction must be finite in [0,1]; actual={ablation_fraction!r}.")
    target = metadata.select([spectrum_key] + ([molecule_key] if molecule_key and molecule_key in metadata.columns else []) + [ablation_target_column]).rename({ablation_target_column: "__ablation_target"}).unique(subset=[spectrum_key])
    if target["__ablation_target"].null_count():
        raise ValueError(f"CV embedding ablation target contains null values for column={ablation_target_column!r}.")
    if molecule_key and pooling is not None:
        target_vectors = target["__ablation_target"].to_list()
        target_ids = np.asarray(target[molecule_key].to_list())
        from .embedding_ablation import pool_consistent_targets_numpy
        target_matrix = np.asarray(target_vectors, dtype=np.float64)
        if not target_vectors:
            if ablation_expected_dim is None:
                raise ValueError("Empty CV embedding-fidelity role requires the selected target's expected dimension.")
            target_matrix = np.empty((0, ablation_expected_dim), dtype=np.float64)
        pooled_targets = pool_consistent_targets_numpy(target_matrix, target_ids)
        pooled_molecule_ids = np.unique(target_ids)
        target = pl.DataFrame({
            molecule_key: pl.Series(molecule_key, pooled_molecule_ids.tolist(), dtype=target[molecule_key].dtype),
            "__ablation_target": pl.Series("__ablation_target", pooled_targets.tolist(), dtype=pl.List(pl.Float64)),
        })
        pooled = pooled.join(target.select([molecule_key, "__ablation_target"]), on=molecule_key, how="left", validate="1:1")
    else:
        pooled = pooled.join(target.select([spectrum_key, "__ablation_target"]), on=spectrum_key, how="left", validate="1:1")
    if pooled["__ablation_target"].null_count():
        raise ValueError(f"CV embedding ablation target is missing for output IDs={pooled.filter(pl.col('__ablation_target').is_null()).select(molecule_key or spectrum_key).to_series().to_list()[:10]!r}.")
    if ablation_expected_dim is None:
        raise ValueError("CV embedding ablation requires the selected target's validated expected dimension.")
    from .embedding_ablation import mix_embeddings_numpy
    predicted = np.asarray(pooled[feature_column].to_list(), dtype=np.float64).reshape(-1, ablation_expected_dim)
    truth = np.asarray(pooled["__ablation_target"].to_list(), dtype=np.float64).reshape(-1, ablation_expected_dim)
    mixed = mix_embeddings_numpy(predicted, truth, ablation_fraction, expected_dim=ablation_expected_dim)
    return pooled.drop("__ablation_target").with_columns(
        pl.Series(feature_column, mixed.tolist(), dtype=pl.List(pl.Float64))
    )


def assemble_cv_test_features(encoder_outputs: Mapping[int, Any], *, labels: pl.DataFrame | None = None, **kwargs: Any) -> pl.DataFrame:
    """Labelled excluded-test wrapper over the shared all-encoder path.

    Labels are attached after feature construction and therefore cannot affect
    encoder aggregation or fit-time feature eligibility.
    """
    result = assemble_cv_inference_features(encoder_outputs, **kwargs)
    if labels is None:
        return result
    key = kwargs.get("spectrum_key", "spectrum_id")
    if key not in result.columns and kwargs.get("molecule_key") in result.columns:
        key = kwargs["molecule_key"]
    if key not in labels.columns:
        raise ValueError(f"CV test labels must contain {key!r}; actual columns={labels.columns!r}.")
    if labels[key].n_unique() != labels.height:
        raise ValueError(f"CV test labels contain duplicate {key!r} values: rows={labels.height}, unique={labels[key].n_unique()}.")
    if result.height and not set(result[key].to_list()).issubset(set(labels[key].to_list())):
        missing = sorted(set(result[key].to_list()) - set(labels[key].to_list()))[:10]
        raise ValueError(f"CV test labels are missing feature IDs={missing!r}.")
    return result.join(labels, on=key, how="left", validate="1:1")


# Explicit alias used by callers that want a named operation for raw partition
# extraction while keeping aggregation policy in this module.
def extract_cv_partition_features(
    encoder_outputs: Mapping[int, Any], partition: Any = None,
    extractor: Callable[[Any, Any], Any] | None = None, **kwargs: Any,
) -> pl.DataFrame:
    """Extract all encoder outputs for one prepared population and aggregate.

    ``extractor`` is injected by the model-specific checkpoint loader.  The
    function accepts already extracted frames as a fast/cache-backed path.
    """
    outputs = encoder_outputs
    if extractor is not None:
        if partition is None:
            raise ValueError("extract_cv_partition_features requires partition when extractor is supplied.")
        outputs = {fold: extractor(encoder, partition) for fold, encoder in sorted(encoder_outputs.items())}
    return assemble_cv_inference_features(outputs, **kwargs)
