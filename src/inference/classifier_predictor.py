"""Candidate scoring providers for saved classifier artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import token_loader
import torch

from ..data.token_dataloader import pack_samples
from ..model.classifier_backends import RandomForestClassifierBackend, XGBoostClassifierBackend
from .classifier_artifacts import ClassifierArtifact
from .main import _build_model


_TREE_BACKENDS = {
    "xgboost": XGBoostClassifierBackend,
    "random_forest": RandomForestClassifierBackend,
}


class CandidateClassifierPredictor:
    """Score one artifact's candidates using its own frozen representation."""

    def __init__(self, artifact: ClassifierArtifact, *, requested_classes: list[str], batch_size: int, replay_atol: float | None = None, tabpfn_training_cache: bool = False):
        if tabpfn_training_cache and artifact.backend != "tabpfn":
            raise ValueError(f"TabPFN training cache requires a TabPFN artifact: backend={artifact.backend!r}, artifact={artifact.artifact_dir}.")
        self.artifact = artifact
        self.requested_classes = list(requested_classes)
        self.batch_size = batch_size
        self.models = {}
        self.foundation = None
        self.model, self.device = _build_model(
            artifact.artifact_dir,
            artifact.source.checkpoint_path,
            artifact.model_config,
            artifact.source,
            artifact.num_classes,
            data_cfg=artifact.data_config,
            training_cfg=artifact.training_config,
        )
        if artifact.backend not in (*_TREE_BACKENDS, "tabpfn", "tabicl", "tabfm"):
            raise ValueError(f"Unsupported classifier backend in artifact={artifact.artifact_dir}: {artifact.backend!r}.")
        if artifact.backend in _TREE_BACKENDS:
            meta_path = artifact.artifact_dir / "classifier_meta.json"
            with meta_path.open() as stream:
                metadata = json.load(stream)
            if metadata["backend"] != artifact.backend:
                raise ValueError(f"Classifier backend metadata mismatch: artifact={artifact.artifact_dir}, config={artifact.backend!r}, metadata={metadata['backend']!r}.")
            if list(metadata["target_names"]) != list(artifact.target_names):
                raise ValueError(f"Classifier target order mismatch: artifact={artifact.artifact_dir}, config={artifact.target_names!r}, metadata={metadata['target_names']!r}.")
            if metadata["embedding_source"] != artifact.model_config.classifier.embedding_source:
                raise ValueError(f"Classifier representation metadata mismatch: artifact={artifact.artifact_dir}, config={artifact.model_config.classifier.embedding_source!r}, metadata={metadata['embedding_source']!r}.")
            self.input_dim = int(metadata["classifier_input_dim"])
            model_cls = _TREE_BACKENDS[artifact.backend]
            for target in self.requested_classes:
                if target not in metadata["fitted_paths"]:
                    raise FileNotFoundError(f"No fitted estimator recorded for requested class: artifact={artifact.artifact_dir}, class={target!r}, fitted_classes={list(metadata['fitted_paths'])!r}.")
                model_path = Path(metadata["fitted_paths"][target]).expanduser()
                if not model_path.is_absolute():
                    candidate = artifact.artifact_dir / model_path
                    model_path = candidate if candidate.exists() else Path.cwd() / model_path
                if not model_path.is_file():
                    raise FileNotFoundError(f"Recorded classifier estimator does not exist: artifact={artifact.artifact_dir}, class={target!r}, path={model_path}.")
                self.models[target] = model_cls.load(model_path)
        else:
            from .foundation_replay import ReplayedFoundation

            self.foundation = ReplayedFoundation(artifact, self.requested_classes, replay_atol=replay_atol, tabpfn_training_cache=tabpfn_training_cache)
            self.input_dim = self.foundation.input_dim
        if self.input_dim != self.model.classifier_input_dim:
            raise ValueError(f"Classifier artifact representation dimension mismatch: artifact={artifact.artifact_dir}, metadata={self.input_dim}, model={self.model.classifier_input_dim}.")

    def _embed(self, canonical: pl.DataFrame, feature_path: Path | None = None) -> tuple[pl.DataFrame, np.ndarray]:
        ids: list[int] = []
        rows: list[np.ndarray] = []
        matrix = (np.memmap(feature_path, mode="w+", dtype=np.float32, shape=(canonical.height, self.input_dim))
                  if feature_path is not None and canonical.height else None)
        self.model.eval()
        with torch.no_grad():
            for start in range(0, canonical.height, self.batch_size):
                batch_frame = canonical.slice(start, self.batch_size)
                samples = token_loader.build_samples_from_dataframe(
                    batch_frame, self.artifact.data_config.formula_length,
                    self.model.encoder.mask_logic, store_mask=False, inference=True,
                )
                batch = pack_samples(samples, with_labels=False).to(self.device)
                values = self.model.get_embedding(batch).detach().float().cpu().numpy()
                if values.ndim != 2 or values.shape != (batch_frame.height, self.input_dim):
                    raise ValueError(f"Classifier representation shape mismatch: artifact={self.artifact.artifact_dir}, expected={(batch_frame.height, self.input_dim)!r}, observed={values.shape!r}.")
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite classifier representation: artifact={self.artifact.artifact_dir}, spectrum_ids={batch_frame['spectrum_id'].to_list()[:20]!r}.")
                ids.extend(int(value) for value in batch.spectrum_id.detach().cpu().tolist())
                if matrix is None:
                    rows.append(values)
                else:
                    matrix[start:start + len(values)] = values
        if matrix is None:
            matrix = np.concatenate(rows) if rows else np.empty((0, self.input_dim), dtype=np.float32)
        else:
            matrix.flush()
        return pl.DataFrame({"spectrum_id": pl.Series(ids, dtype=pl.UInt32)}), matrix

    def predict(self, canonical: pl.DataFrame) -> pl.DataFrame:
        return self.predict_many([canonical])[0]

    def predict_many(self, canonicals: list[pl.DataFrame]) -> list[pl.DataFrame]:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="plasma-candidate-features-") as scratch:
            embedded = [self._embed(canonical, Path(scratch) / f"candidate-{index}.f32")
                        for index, canonical in enumerate(canonicals)]
            matrices = [matrix for _, matrix in embedded]
            if self.foundation is not None:
                scores_by_file = self.foundation.predict_many(matrices)
            else:
                scores_by_file = []
                for matrix in matrices:
                    scores_by_file.append({
                        name: backend.predict_proba(matrix) if len(matrix) else np.empty(0, dtype=np.float32)
                        for name, backend in self.models.items()
                    })
            results = []
            for (ids, matrix), scores_by_name in zip(embedded, scores_by_file):
                result = ids
                for name, values in scores_by_name.items():
                    scores = np.asarray(values).reshape(-1)
                    if scores.shape != (matrix.shape[0],) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                        raise ValueError(f"Invalid classifier probabilities: artifact={self.artifact.artifact_dir}, class={name!r}, expected_rows={matrix.shape[0]}, observed_shape={scores.shape!r}, range={(float(np.nanmin(scores)), float(np.nanmax(scores))) if scores.size else None!r}.")
                    result = result.with_columns(pl.Series(f"score_{name}", scores.astype(np.float32), dtype=pl.Float32))
                if not scores_by_name:
                    for name in self.requested_classes:
                        result = result.with_columns(pl.Series(f"score_{name}", [], dtype=pl.Float32))
                results.append(result)
            return results
