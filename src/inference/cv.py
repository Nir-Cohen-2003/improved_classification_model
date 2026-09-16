"""Serializer-backed inference for list-exclude CV TabPFN models.

The public API accepts a canonical prepared spectrum population and executes
all verified Lightning encoders through the supplied model-specific runner.
Encoder outputs are averaged per spectrum, then molecule pooling is performed,
and only then is the fitted classifier called.  Unbound precomputed vectors are
not accepted by a serializer-loaded predictor.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import polars as pl

from ..training.cv_artifacts import CVCheckpointSet, resolve_cv_checkpoint_set
from ..training.cv_features import INFERENCE_MEAN_POLICY, assemble_cv_inference_features
from ..training.cv_training import CVTabPFNBundle, predict_cv_tabpfn_probabilities


def load_cv_predictor(model_manifest_path: str | Path, *, device: str = "cpu", encoder_runner: Callable[..., Any] | None = None, source_digest: str | None = None) -> CVTabPFNBundle:
    """Load a verified fitted bundle and its complete encoder checkpoint set."""
    bundle = CVTabPFNBundle.load(model_manifest_path, device=device)
    provenance = dict(bundle.provenance or {})
    manifest = provenance.get("checkpoint_manifest")
    if not manifest:
        raise ValueError(f"CV model manifest is missing checkpoint-set provenance: model={model_manifest_path}, provenance_keys={sorted(provenance)}.")
    required_provenance = {"cv_folds", "split_manifest_id", "assignment_digest", "exclusion_keys_digest", "splitting_seed", "source_digest"}
    missing_provenance = sorted(required_provenance - set(provenance))
    if missing_provenance:
        raise ValueError(f"CV model manifest has incomplete checkpoint provenance: missing={missing_provenance!r}, provenance_keys={sorted(provenance)!r}.")
    checkpoint_set = resolve_cv_checkpoint_set(
        manifest,
        expected_folds=int(provenance["cv_folds"]),
        expected_split_manifest_id=str(provenance["split_manifest_id"]),
        expected_assignment_digest=str(provenance["assignment_digest"]),
        expected_exclusion_keys_digest=str(provenance["exclusion_keys_digest"]),
        expected_splitting_seed=int(provenance["splitting_seed"]),
        expected_source_digest=str(provenance["source_digest"]),
    )
    expected_set_sha = provenance.get("checkpoint_set_sha256")
    if expected_set_sha is not None and checkpoint_set.set_sha256 != expected_set_sha:
        raise ValueError(f"CV model checkpoint-set identity mismatch: expected={expected_set_sha!r}, actual={checkpoint_set.set_sha256!r}, manifest={manifest}.")
    signed_source_digest = str(provenance["source_digest"])
    if source_digest is not None and source_digest != signed_source_digest:
        raise ValueError(f"CV inference source digest mismatch: signed={signed_source_digest!r}, supplied={source_digest!r}.")
    # Keep the verified ordered members on the public predictor.  Inference
    # must execute these members itself; callers cannot substitute a fold.
    bundle.checkpoint_set = checkpoint_set
    bundle.encoder_runner = encoder_runner
    bundle.inference_source_digest = signed_source_digest
    return bundle


def _feature_input(features: pl.DataFrame, target_count: int) -> dict[str, np.ndarray]:
    if "feature" not in features.columns:
        raise ValueError(f"CV inference feature frame must contain 'feature'; actual columns={features.columns!r}.")
    matrix = np.asarray(features["feature"].to_list(), dtype=np.float32)
    if matrix.size == 0:
        matrix = np.empty((0, 0), dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"CV inference features have invalid shape/values: shape={matrix.shape}.")
    return {"X": matrix, "y": np.zeros((matrix.shape[0], target_count), dtype=np.float32), "possible_targets": np.ones((matrix.shape[0], target_count), dtype=np.float32)}


def _run_owned_encoders(bundle: CVTabPFNBundle, prepared_spectra: Any) -> Mapping[int, Any]:
    checkpoint_set = getattr(bundle, "checkpoint_set", None)
    runner = getattr(bundle, "encoder_runner", None)
    if checkpoint_set is None or runner is None:
        raise ValueError("CV public inference requires a loaded checkpoint set and encoder_runner; arbitrary precomputed vectors are not an inference input.")
    configured_source = bundle.fit_config.embedding_source
    outputs: dict[int, Any] = {}
    for member in checkpoint_set.members:
        # The runner owns Lightning construction, while this coordinator owns
        # the complete ordered set and signed representation contract.
        outputs[member.fold_id] = runner(
            member.checkpoint_path,
            prepared_spectra,
            fold_id=member.fold_id,
            embedding_source=configured_source,
            ablation_fraction=bundle.fit_config.ablation_fraction,
            pooling_strategy=bundle.fit_config.pooling_strategy,
            source_digest=getattr(bundle, "inference_source_digest", None),
        )
    expected = list(range(checkpoint_set.cv_folds))
    actual = sorted(outputs)
    if actual != expected:
        raise ValueError(f"Owned CV encoder execution returned incomplete fold IDs: expected={expected!r}, actual={actual!r}.")
    return outputs


def _assemble(bundle: CVTabPFNBundle, encoder_outputs: Mapping[int, Any], *, metadata: pl.DataFrame | None, pooling: Any) -> pl.DataFrame:
    # Check the complete declared set before extraction.  A mapping containing
    # a contiguous subset must not silently redefine k.
    declared = bundle.provenance or {}
    expected_k = int(declared.get("cv_folds", len(encoder_outputs)))
    actual_ids = sorted(int(fold) for fold in encoder_outputs)
    expected_ids = list(range(expected_k))
    if expected_k < 2 or actual_ids != expected_ids:
        raise ValueError(f"CV inference requires exactly the declared ordered encoder IDs: expected={expected_ids!r}, actual={actual_ids!r}.")
    ablation_fraction = bundle.fit_config.ablation_fraction
    ablation_column = None
    if ablation_fraction is not None:
        from ..data.mol_annotation import annotation_column_name
        ablation_column = annotation_column_name("chemberta-v3")
    return assemble_cv_inference_features(encoder_outputs, molecule_key="mol_label" if metadata is not None and "mol_label" in metadata.columns else None, metadata=metadata, pooling=pooling, ablation_target_column=ablation_column, ablation_fraction=ablation_fraction)


_FIT_POOLING = object()


def predict_cv_probabilities(
    predictor: CVTabPFNBundle,
    encoder_outputs: Mapping[int, Any] | Any,
    *, metadata: pl.DataFrame | None = None,
    pooling: Any = _FIT_POOLING,
) -> pl.DataFrame:
    """Return continuous class scores using all encoders and no threshold."""
    if not isinstance(predictor, CVTabPFNBundle):
        raise TypeError(f"predictor must be a loaded CVTabPFNBundle, got {type(predictor).__name__}.")
    configured_pooling = predictor.fit_config.pooling_strategy
    if pooling is _FIT_POOLING:
        pooling = configured_pooling
    elif pooling != configured_pooling:
        raise ValueError(f"CV inference pooling override is forbidden: signed_fit_pooling={configured_pooling!r}, requested={pooling!r}.")
    if not isinstance(encoder_outputs, Mapping):
        encoder_outputs = _run_owned_encoders(predictor, encoder_outputs)
    elif getattr(predictor, "checkpoint_set", None) is not None:
        raise ValueError("Loaded CV predictors do not accept unbound encoder-output caches; pass canonical prepared spectra so every verified Lightning checkpoint executes.")
    features = _assemble(predictor, encoder_outputs, metadata=metadata, pooling=pooling)
    values = _feature_input(features, len(predictor.target_names))
    scores = predict_cv_tabpfn_probabilities(predictor, values)
    identifiers = [column for column in ("spectrum_id", "mol_label") if column in features.columns]
    result = features.select(identifiers) if identifiers else pl.DataFrame({"row_id": np.arange(len(scores), dtype=np.int64)})
    for idx, name in enumerate(predictor.target_names):
        result = result.with_columns(pl.Series(f"score_{name}", scores[:, idx], dtype=pl.Float32))
    result = result.with_columns(pl.lit(INFERENCE_MEAN_POLICY).alias("aggregation_policy"))
    return result


def predict_cv_labels(
    predictor: CVTabPFNBundle,
    encoder_outputs: Mapping[int, Any] | Any,
    *,
    positive_threshold: float,
    metadata: pl.DataFrame | None = None,
    pooling: Any = _FIT_POOLING,
) -> pl.DataFrame:
    """Threshold continuous CV scores per call without changing model files."""
    if isinstance(positive_threshold, bool) or not isinstance(positive_threshold, (int, float)) or not np.isfinite(float(positive_threshold)) or not 0.0 <= float(positive_threshold) <= 1.0:
        raise ValueError(f"positive_threshold must be a finite non-boolean number in [0,1]; actual={positive_threshold!r}.")
    scores = predict_cv_probabilities(predictor, encoder_outputs, metadata=metadata, pooling=pooling)
    for name in predictor.target_names:
        scores = scores.with_columns((pl.col(f"score_{name}") >= float(positive_threshold)).cast(pl.Int8).alias(f"prediction_{name}"))
    return scores.with_columns(pl.lit(float(positive_threshold)).alias("positive_threshold"))


def predict_cv_prepared_probabilities(
    predictor: CVTabPFNBundle,
    prepared_spectra: Any,
    *,
    metadata: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Infer from canonical prepared spectra using every owned CV encoder."""
    return predict_cv_probabilities(predictor, prepared_spectra, metadata=metadata)


__all__ = ["load_cv_predictor", "predict_cv_probabilities", "predict_cv_labels", "predict_cv_prepared_probabilities"]
