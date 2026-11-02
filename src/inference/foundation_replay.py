"""Reconstruct in-context classifiers from saved training evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..common_tabpfn import (
    _build_independent_binary_context_indices,
    _build_tabpfn_constructor_kwargs,
    _positive_probability,
    build_generic_ensemble_context_indices,
)
from ..data.run_dir_manager import resolve_split_dir_from_saved_configs
from ..data.association import SplitSpectrumAssociation
from ..data.mol_annotation import annotation_column_name
from ..embedding_store import ParquetEmbeddingSource
from ..utils.pooling import reduce_labels_by_mol_numpy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _target_dir(split_dir: Path, expected_classes: list[str], expected_directory: str, expected_annotation: str) -> Path:
    candidate = split_dir / expected_directory
    classes_path = candidate / "classes.json"
    if not candidate.is_dir() or not classes_path.is_file():
        raise FileNotFoundError(f"Saved training annotation child is missing: split_dir={split_dir}, expected_directory={expected_directory!r}, expected_path={candidate}.")
    payload = json.loads(classes_path.read_text())
    persisted_classes = payload["classes"]
    if payload["train_annotation"] != expected_annotation or not isinstance(persisted_classes, list) or not all(name in persisted_classes for name in expected_classes):
        raise ValueError(f"Saved annotation child identity mismatch: path={candidate}, expected_directory={expected_directory!r}, expected_annotation={expected_annotation!r}, persisted_annotation={payload['train_annotation']!r}, expected_classes={expected_classes!r}, persisted_classes={persisted_classes!r}.")
    missing_roles = [f"{candidate / f'{role}.parquet'} and {candidate / f'{role}.lmdb'}" for role in ("train", "test") if not (candidate / f"{role}.parquet").is_file() or not (candidate / f"{role}.lmdb").is_file()]
    if missing_roles:
        raise FileNotFoundError(f"Saved annotation child is missing role artifacts: path={candidate}, missing={missing_roles!r}.")
    return candidate


def _metadata_class_name(name: str) -> str:
    # Metadata filenames preserve commas; instance directories use the writer's regex rule.
    return name.replace("/", "_").replace(" ", "_").replace(":", "_")


def _instance_class_name(name: str) -> str:
    import re
    return re.sub(r"[^\w\-]", "_", name)


def _composite_target_name(targets: list[str]) -> str:
    return "multi_" + hashlib.sha256("|".join(sorted(targets)).encode()).hexdigest()[:12]


def _preflight_feature_metadata(manifest: dict, role_paths: dict[str, Path], source_name: str,
                                feature_target: str | None, artifact_dir: Path) -> tuple[str, int]:
    profile = manifest.get("profile")
    if feature_target is None and source_name != "encoder" and profile is not None:
        available_targets = list(profile["output_columns"] if source_name == "head" else profile["hidden_columns"])
        if len(available_targets) != 1:
            raise ValueError(f"Saved classifier does not identify a unique representation target: artifact={artifact_dir}, embedding_source={source_name!r}, available_targets={available_targets!r}. Set classifier.cv_embedding_target for a multi-target feature cache.")
        feature_target = available_targets[0]
    if source_name == "encoder":
        feature_column = "encoder_embedding"
        feature_dim = int(profile["encoder_dim"] if profile is not None else manifest["output_dim"])
    elif source_name == "head":
        feature_column = profile["output_columns"][feature_target] if profile is not None else "head_output"
        feature_dim = int(profile["output_dims"][feature_target] if profile is not None else manifest["output_dim"])
    elif source_name == "last_hidden_layer":
        feature_column = profile["hidden_columns"][feature_target] if profile is not None else "last_hidden_layer_embedding"
        feature_dim = int(profile["hidden_dims"][feature_target] if profile is not None else manifest["output_dim"])
    else:
        raise ValueError(f"Unsupported saved embedding source={source_name!r} for artifact={artifact_dir}.")
    for role, role_path in role_paths.items():
        role_schema = pl.scan_parquet(role_path).collect_schema()
        missing_columns = [column for column in ("spectrum_id", feature_column) if column not in role_schema]
        if missing_columns:
            raise ValueError(f"Foundation feature cache role is missing selected columns: role={role!r}, path={role_path}, embedding_source={source_name!r}, feature_column={feature_column!r}, missing={missing_columns!r}.")
        feature_dtype = role_schema[feature_column]
        if not isinstance(feature_dtype, pl.List):
            raise ValueError(f"Foundation feature cache column is not a vector: role={role!r}, path={role_path}, column={feature_column!r}, dtype={feature_dtype!r}, expected_dimension={feature_dim}.")
    return feature_column, feature_dim


def _safe_class_name(name: str) -> str:
    return _metadata_class_name(name)


def _generic_contexts(y: np.ndarray, possible: np.ndarray, class_idx: int, config) -> list[dict]:
    return build_generic_ensemble_context_indices(
        y, possible, class_idx, config.max_context_size,
        config.negatives_per_instance, config.ensemble_seed,
    )


def _resolve_local_checkpoint(artifact, configured_path: str | None) -> str | None:
    if configured_path is None:
        return None
    local_path = Path(configured_path).expanduser()
    if not local_path.is_absolute():
        local_path = Path.cwd() / local_path
    expected_directory = artifact.backend == "tabfm"
    exists = local_path.is_dir() if expected_directory else local_path.is_file()
    if not exists:
        expected_kind = "directory" if expected_directory else "file"
        raise FileNotFoundError(f"Configured local foundation model is missing or has the wrong type: artifact={artifact.artifact_dir}, backend={artifact.backend!r}, expected={expected_kind}, path={local_path}.")
    return str(local_path.resolve())


def _foundation_estimator_factory(backend: str, config, checkpoint: str | None, device: str):
    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier

        kwargs = _build_tabpfn_constructor_kwargs(device, checkpoint, config.tabpfn_params)
        return lambda: TabPFNClassifier(**kwargs)
    if backend == "tabicl":
        from tabicl import TabICLClassifier

        return lambda: TabICLClassifier(kv_cache=True, device=device, model_path=checkpoint)
    if backend == "tabfm":
        from tabfm import TabFMClassifier
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend
        from ..common_tabpfn import _TabFMWrapper

        model = tabfm_backend.load(checkpoint_path=checkpoint)
        if hasattr(model, "to"):
            model = model.to(device)
        return lambda: _TabFMWrapper(TabFMClassifier(model=model, **(config.tabfm_params or {})))
    raise ValueError(f"Unsupported foundation classifier backend={backend!r}.")


class ReplayedFoundation:
    """Fit foundation contexts from attested train features and annotations once."""

    def __init__(self, artifact, requested_classes: list[str], *, device: str = "auto", replay_atol: float | None = None, tabpfn_training_cache: bool = False):
        self.artifact = artifact
        self.tabpfn_training_cache = tabpfn_training_cache
        if tabpfn_training_cache and (artifact.backend != "tabpfn" or artifact.model_config.classifier.output_mode != "independent_binary"):
            raise ValueError(f"TabPFN training cache requires independent-binary TabPFN: artifact={artifact.artifact_dir}, backend={artifact.backend!r}, output_mode={artifact.model_config.classifier.output_mode!r}.")
        if artifact.backend in {"tabpfn", "tabicl", "tabfm"}:
            print(
                f"[plasma-inference] WARNING: reconstructing {artifact.backend} contexts from saved training evidence; "
                "historical foundation weight/runtime identity is not attested, so numerical parity is unverified."
            )
        self.requested_classes = requested_classes
        self.contexts = {}
        self.device = device
        self.replay_atol = replay_atol
        local_checkpoint = artifact.model_config.classifier.local_checkpoint
        self.local_checkpoint = _resolve_local_checkpoint(artifact, local_checkpoint)
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.estimator_factory = _foundation_estimator_factory(
            artifact.backend, artifact.model_config.classifier, self.local_checkpoint, device
        )
        if tabpfn_training_cache:
            from tabpfn import TabPFNClassifier
            from .tabpfn_fit_cache import checkpoint_identity, file_digest, runtime_identity
            kwargs = _build_tabpfn_constructor_kwargs(device, self.local_checkpoint, artifact.model_config.classifier.tabpfn_params)
            original_fit_mode = kwargs.get("fit_mode", "fit_preprocessors")
            kwargs["fit_mode"] = "fit_with_cache"
            self._cache_device = kwargs["device"]
            self.estimator_factory = lambda: TabPFNClassifier(**kwargs)
            probe = self.estimator_factory()
            self._cache_identity = {
                "schema": "tabpfn-training-kv-v1", "artifact": str(artifact.artifact_dir.resolve()),
                "configs_sha256": file_digest(artifact.artifact_dir / "configs_used.json"),
                "training_manifest_sha256": file_digest(artifact.artifact_dir / "tabpfn_manifest.json"),
                "constructor": probe.get_params(deep=False), "checkpoint": checkpoint_identity(probe, kwargs),
                "runtime": runtime_identity(),
            }
            del probe
            print(f"[plasma-inference] TabPFN persistent training cache enabled: artifact={artifact.artifact_dir}, saved_fit_mode={original_fit_mode!r}, effective_fit_mode='fit_with_cache', device={self._cache_device!r}.")
        self._initialize(device)
        self._verification = self._prepare_test_replay() if replay_atol is not None else None

    def _initialize(self, device):
        artifact = self.artifact
        config_doc = json.loads((artifact.artifact_dir / "configs_used.json").read_text())
        configured_cache = artifact.training_config.precomputed_embeddings_path
        if configured_cache is None:
            cache_dir = artifact.source.checkpoint_path.parent / "precomputed_embeddings"
        else:
            cache_dir = Path(configured_cache).expanduser()
            if not cache_dir.is_absolute():
                cache_dir = Path.cwd() / cache_dir
            cache_dir = cache_dir.resolve()
        manifest_path = cache_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["checkpoint_sha256"] != config_doc["artifact_metadata"]["checkpoint"]["checkpoint_sha256"]:
            raise ValueError(f"Embedding cache source checkpoint does not match classifier artifact: cache={manifest['checkpoint_sha256']!r}, artifact={config_doc['artifact_metadata']['checkpoint']['checkpoint_sha256']!r}.")
        if manifest["metadata_sha256"] != config_doc["artifact_metadata"]["checkpoint"]["metadata_sha256"]:
            raise ValueError(f"Embedding cache source metadata does not match classifier artifact: cache={manifest['metadata_sha256']!r}, artifact={config_doc['artifact_metadata']['checkpoint']['metadata_sha256']!r}.")
        split_dir = resolve_split_dir_from_saved_configs(
            config_doc["data_config"], config_doc["training_config"], path_root=Path.cwd(),
            selected_split_dir=Path(config_doc["resolved_split_dir"]),
        )
        split_manifest_path = split_dir / "list_exclusion_manifest.json"
        if split_manifest_path.is_file():
            split_manifest = json.loads(split_manifest_path.read_text())
            if manifest.get("split_manifest_id") != split_manifest["manifest_id"]:
                raise ValueError(f"Embedding cache split identity mismatch: cache={manifest.get('split_manifest_id')!r}, split={split_manifest['manifest_id']!r}.")
        elif manifest.get("split_manifest_id") is not None:
            raise ValueError(f"Feature cache claims list-exclusion identity but selected ordinary split lacks its manifest: cache={cache_dir}, split={split_dir}, cache_split_id={manifest['split_manifest_id']!r}.")
        source_name = artifact.model_config.classifier.embedding_source
        profile = manifest.get("profile")
        if profile is None and "embedding_source" in manifest and manifest["embedding_source"] != source_name:
            raise ValueError(f"Embedding cache representation mismatch: cache={manifest['embedding_source']!r}, classifier={source_name!r}.")
        if manifest.get("split_dir") is not None and Path(manifest["split_dir"]).resolve() != split_dir.resolve():
            raise ValueError(f"Embedding cache split directory mismatch: cache={manifest['split_dir']!r}, selected={str(split_dir.resolve())!r}.")
        role_paths = {}
        role_artifacts = manifest.get("role_artifacts")
        for role in ("train", "test"):
            if role_artifacts is None:
                role_path = cache_dir / f"{role}_embeddings.parquet"
                if not role_path.is_file():
                    raise FileNotFoundError(f"Configured classifier feature cache lacks role={role!r}: path={role_path}.")
            else:
                role_data = role_artifacts[role]
                role_path = cache_dir / role_data["file"]
                observed = _sha256(role_path)
                if observed != role_data["sha256"]:
                    raise ValueError(f"Embedding cache digest mismatch: role={role!r}, path={role_path}, expected={role_data['sha256']!r}, observed={observed!r}.")
            role_paths[role] = role_path
        annotations_to_generate = list(artifact.data_config.annotations_to_generate)
        training = artifact.training_config
        primary_annotation = training.train_annotation
        if primary_annotation not in annotations_to_generate:
            raise ValueError(f"Saved primary annotation is absent from configured annotation targets: annotation={primary_annotation!r}, available={annotations_to_generate!r}, artifact={artifact.artifact_dir}.")
        fidelity = config_doc["artifact_metadata"].get("embedding_fidelity")
        if fidelity is not None:
            multi_target = [training.train_annotation, fidelity["target"]]
        elif training.embedding_loss_fraction > 0:
            multi_target = [training.train_annotation, training.embedding_target]
        else:
            multi_target = getattr(training, "multi_target", None)
        if multi_target:
            annotation_name = _composite_target_name(list(multi_target))
        else:
            annotation_name = training.train_annotation
        class_path = _target_dir(split_dir, list(artifact.target_names), annotation_name, primary_annotation)
        classes = json.loads((class_path / "classes.json").read_text())["classes"]
        annotation_path = class_path / "train.parquet"
        annotation_schema = pl.scan_parquet(annotation_path).collect_schema()
        label_column = f"mol_annotation_{primary_annotation}"
        required_annotation_columns = ["spectrum_id", "mol_label", label_column]
        if "possible_targets" in annotation_schema:
            required_annotation_columns.append("possible_targets")
        elif primary_annotation == "all_classes":
            raise ValueError(f"Saved all_classes annotations require possible_targets masks: annotation={annotation_path}.")
        annotation = pl.read_parquet(annotation_path, columns=required_annotation_columns)
        association = SplitSpectrumAssociation.from_lmdb(
            "train", class_path / "train.lmdb", annotation.select("spectrum_id", "mol_label")
        )
        canonical = (
            pl.DataFrame({"spectrum_id": association.spectrum_id, "__ordinal": np.arange(len(association.spectrum_id), dtype=np.int64)})
            .join(annotation, on="spectrum_id", how="left", maintain_order="left")
            .sort("__ordinal")
        )
        ids = canonical["spectrum_id"].to_numpy().astype(np.int64, copy=False)
        mol = canonical["mol_label"].to_numpy().astype(np.int64, copy=False)
        y = np.vstack(canonical[label_column].to_list()).astype(np.float32)
        possible = (np.vstack(canonical["possible_targets"].to_list()).astype(np.float32)
                    if "possible_targets" in canonical.columns else np.ones_like(y, dtype=np.float32))
        if y.shape[1] != len(classes) or possible.shape != y.shape:
            raise ValueError(f"Foundation replay annotation dimensions mismatch: path={annotation_path}, labels={y.shape}, possible={possible.shape}, classes={len(classes)}.")
        config = artifact.model_config.classifier
        if config.pooling_strategy is None:
            classifier_ids = ids
        else:
            y, possible = reduce_labels_by_mol_numpy(y, possible, mol)
            classifier_ids = np.unique(mol)
        source_name = artifact.model_config.classifier.embedding_source
        feature_target = artifact.model_config.classifier.cv_embedding_target
        feature_column, feature_dim = _preflight_feature_metadata(
            manifest, role_paths, source_name, feature_target, artifact.artifact_dir
        )
        self.input_dim = feature_dim
        fidelity_fraction = None if fidelity is None or float(fidelity["fraction"]) == 0.0 else float(fidelity["fraction"])
        fidelity_target = None if fidelity_fraction is None else fidelity["target"]
        fidelity_dim = None if fidelity_fraction is None else int(fidelity["target_dimension"])
        source = ParquetEmbeddingSource(
            role_paths["train"], feature_column,
            feature_dim,
            classifier_ids, ids, mol, artifact.model_config.classifier.pooling_strategy,
            target_path=annotation_path if fidelity_fraction is not None else None,
            target_column=annotation_column_name(fidelity_target) if fidelity_fraction is not None else None,
            target_dim=fidelity_dim,
            fidelity_fraction=fidelity_fraction,
        )
        target_names = list(artifact.target_names)
        selected_indices = [target_names.index(name) for name in self.requested_classes]
        class_names = [classes.index(name) for name in self.requested_classes]
        # The cache rows are keyed by spectrum; reduced labels follow sorted molecule IDs.
        if y.shape[0] != len(classifier_ids):
            raise ValueError(f"Foundation replay molecule alignment mismatch: labels={y.shape}, classifier_ids={len(classifier_ids)}.")
        y = y[:, class_names]
        possible = possible[:, class_names]
        for local_index, (name, original_index) in enumerate(zip(self.requested_classes, selected_indices)):
            if artifact.backend == "tabpfn" and config.output_mode == "independent_binary":
                contexts = _build_independent_binary_context_indices(
                    y, possible, local_index, config.max_context_size,
                    config.negatives_per_instance, config.ensemble_seed + original_index,
                    config.use_formula_filter_for_negatives,
                )
                manifest_path = artifact.artifact_dir / "tabpfn_manifest.json"
                expected = json.loads(manifest_path.read_text())
                if not expected.get("complete") or expected.get("completion") != "complete" or expected.get("schema") != "tabpfn_independent_binary":
                    raise ValueError(f"TabPFN replay requires a complete independent-binary manifest: artifact={artifact.artifact_dir}, manifest={expected!r}.")
                expected_id = "spectrum_id" if config.pooling_strategy is None else "mol_label"
                if expected.get("target_order") != target_names or expected.get("id_col_name") != expected_id:
                    raise ValueError(f"TabPFN replay target/ID identity differs from saved manifest: artifact={artifact.artifact_dir}, targets={target_names!r}, manifest_targets={expected.get('target_order')!r}, id_col={expected.get('id_col_name')!r}, expected_id_col={expected_id!r}.")
                entries = [entry for entry in expected["classes"] if entry["class_name"] == name]
                observed_sizes = [{"positive": context["n_positive"], "negative": context["n_negative"]} for context in contexts]
                if len(entries) != 1 or entries[0]["n_instances"] != len(contexts) or entries[0]["context_sizes"] != observed_sizes:
                    raise ValueError(f"Replayed TabPFN context membership counts differ from historical manifest: class={name!r}, manifest={entries!r}, replayed_sizes={observed_sizes!r}.")
            else:
                contexts = _generic_contexts(y, possible, local_index, config)
                meta_path = artifact.artifact_dir / "fitted_classifiers" / f"class_{_metadata_class_name(name)}_ensemble_meta.json"
                if not meta_path.is_file():
                    raise FileNotFoundError(f"Foundation artifact lacks historical class membership metadata: backend={artifact.backend!r}, class={name!r}, path={meta_path}.")
                class_meta = json.loads(meta_path.read_text())
                expected_meta = {
                    "backend": artifact.backend, "class_name": name, "class_idx": original_index,
                    "max_context_size": config.max_context_size,
                    "negatives_per_instance": config.negatives_per_instance,
                    "seed": config.ensemble_seed,
                    "predict_batch_size": config.predict_batch_size,
                }
                if any(class_meta[key] != value for key, value in expected_meta.items()):
                    raise ValueError(f"Foundation class context recipe mismatch: path={meta_path}, expected={expected_meta!r}, observed={class_meta!r}.")
                safe_name = _instance_class_name(name)
                member_dir = artifact.artifact_dir / "ensemble_instances" / safe_name
                member_files = sorted(member_dir.glob("instance_*_test.npy"))
                member_indices = [int(path.stem.split("_")[1]) for path in member_files]
                if not member_indices:
                    raise FileNotFoundError(f"Foundation class has no successful historical test members: backend={artifact.backend!r}, class={name!r}, directory={member_dir}.")
                if any(index >= len(contexts) for index in member_indices) or len(set(member_indices)) != len(member_indices):
                    raise ValueError(f"Historical successful member indices do not match deterministic context recipe: class={name!r}, indices={member_indices!r}, context_count={len(contexts)}.")
                for member_path in member_files:
                    stored = np.load(member_path, allow_pickle=False)
                    if stored.ndim != 1 or not np.isfinite(stored).all() or np.any((stored < 0) | (stored > 1)):
                        raise ValueError(f"Historical successful-member evidence is malformed: path={member_path}, shape={stored.shape}, finite={bool(np.isfinite(stored).all())}, range={None if stored.size == 0 else (float(stored.min()), float(stored.max()))}.")
                contexts = [contexts[index] for index in member_indices]
            self.contexts[name] = contexts
        self._feature_source = source
        self._classifier_ids = classifier_ids
        self._cache_dir = cache_dir
        self._manifest = manifest
        self._class_path = class_path
        self._classes = classes
        self._annotation_name = annotation_name
        self._primary_annotation = primary_annotation
        self._feature_column = feature_column
        self._feature_dim = feature_dim

    def _prepare_test_replay(self):
        atol = self.replay_atol
        if not np.isfinite(atol) or atol < 0:
            raise ValueError(f"Replay tolerance must be finite and nonnegative, got {atol!r}.")
        role = self._manifest.get("role_artifacts")
        annotation_path = self._class_path / "test.parquet"
        annotation_schema = pl.scan_parquet(annotation_path).collect_schema()
        label_column = f"mol_annotation_{self._primary_annotation}"
        required_annotation_columns = ["spectrum_id", "mol_label", label_column]
        if "possible_targets" in annotation_schema:
            required_annotation_columns.append("possible_targets")
        elif self._primary_annotation == "all_classes":
            raise ValueError(f"Saved all_classes annotations require possible_targets masks: annotation={annotation_path}.")
        annotation = pl.read_parquet(annotation_path, columns=required_annotation_columns)
        association = SplitSpectrumAssociation.from_lmdb("test", self._class_path / "test.lmdb", annotation.select("spectrum_id", "mol_label"))
        canonical = (
            pl.DataFrame({"spectrum_id": association.spectrum_id, "__ordinal": np.arange(len(association.spectrum_id), dtype=np.int64)})
            .join(annotation, on="spectrum_id", how="left", maintain_order="left").sort("__ordinal")
        )
        molecule_ids = canonical["mol_label"].to_numpy().astype(np.int64, copy=False)
        labels = np.vstack(canonical[label_column].to_list()).astype(np.float32)
        possible = (np.vstack(canonical["possible_targets"].to_list()).astype(np.float32)
                    if "possible_targets" in canonical.columns else np.ones_like(labels, dtype=np.float32))
        if self.artifact.model_config.classifier.pooling_strategy is None:
            classifier_ids = np.asarray(association.spectrum_id, dtype=np.int64)
        else:
            labels, possible = reduce_labels_by_mol_numpy(labels, possible, molecule_ids)
            classifier_ids = np.unique(molecule_ids)
        fidelity = json.loads((self.artifact.artifact_dir / "configs_used.json").read_text())["artifact_metadata"].get("embedding_fidelity")
        fidelity_fraction = None if fidelity is None or float(fidelity["fraction"]) == 0.0 else float(fidelity["fraction"])
        fidelity_target = None if fidelity_fraction is None else fidelity["target"]
        test_source = ParquetEmbeddingSource(
            self._cache_dir / role["test"]["file"] if role is not None else self._cache_dir / "test_embeddings.parquet", self._feature_column, self._feature_dim,
            classifier_ids, np.asarray(association.spectrum_id, dtype=np.int64), molecule_ids,
            self.artifact.model_config.classifier.pooling_strategy,
            target_path=annotation_path if fidelity_fraction is not None else None,
            target_column=annotation_column_name(fidelity_target) if fidelity_fraction is not None else None,
            target_dim=None if fidelity is None else int(fidelity["target_dimension"]),
            fidelity_fraction=fidelity_fraction,
        )
        reference_path = self.artifact.artifact_dir / "predictions.parquet"
        reference = pl.read_parquet(reference_path).filter(pl.col("split") == "test")
        reference_id = "spectrum_id" if self.artifact.model_config.classifier.pooling_strategy is None else "mol_label"
        if reference[reference_id].n_unique() != reference.height:
            raise ValueError(f"Replay reference has duplicate persisted keys: path={reference_path}, id_column={reference_id!r}, rows={reference.height}, unique={reference[reference_id].n_unique()}.")
        if reference.height == 0:
            raise ValueError(f"Replay reference has no held-out rows: path={reference_path}.")
        return test_source.load_rows(classifier_ids), reference, classifier_ids, possible, reference_id

    def _compare_test_scores(self, name: str, values: np.ndarray, verification) -> None:
        _, reference, classifier_ids, _, reference_id = verification
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(classifier_ids),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError(f"Reconstructed held-out probabilities are malformed: class={name!r}, expected_shape={(len(classifier_ids),)}, observed_shape={values.shape}, finite={bool(np.isfinite(values).all())}, range={None if not values.size else (float(np.nanmin(values)), float(np.nanmax(values)))}.")
        prob_column, valid_column = f"prob_{name}", f"valid_{name}"
        if prob_column not in reference.columns or valid_column not in reference.columns:
            raise ValueError(f"Replay reference lacks named columns: class={name!r}, required={[prob_column, valid_column]!r}.")
        ids = reference[reference_id].to_numpy().astype(np.int64, copy=False)
        if len(ids) != len(classifier_ids) or set(ids.tolist()) != set(classifier_ids.tolist()):
            missing = sorted(set(classifier_ids.tolist()) - set(ids.tolist()))[:10]
            extra = sorted(set(ids.tolist()) - set(classifier_ids.tolist()))[:10]
            raise ValueError(f"Replay reference held-out key coverage mismatch: class={name!r}, id_column={reference_id!r}, reference_rows={len(ids)}, expected_rows={len(classifier_ids)}, missing_keys={missing}, extra_keys={extra}.")
        valid = reference[valid_column].to_numpy().astype(bool)
        probabilities = reference[prob_column].to_numpy().astype(np.float64)
        expected_valid = verification[3][:, self._classes.index(name)].astype(bool)
        expected_by_id = {int(key): bool(value) for key, value in zip(classifier_ids, expected_valid)}
        observed_valid_by_id = {int(key): bool(value) for key, value in zip(ids, valid)}
        changed_masks = [key for key in expected_by_id if expected_by_id[key] != observed_valid_by_id[key]]
        if changed_masks:
            raise ValueError(f"Replay reference validity-mask coverage mismatch: class={name!r}, differing_mol_labels={changed_masks[:10]!r}.")
        if not np.isfinite(probabilities[valid]).all():
            raise ValueError(f"Replay reference contains non-finite valid probabilities: class={name!r}, mol_labels={ids[valid][~np.isfinite(probabilities[valid])][:10].tolist()}.")
        positions = {int(value): index for index, value in enumerate(ids.tolist())}
        reconstructed_positions = {int(value): index for index, value in enumerate(classifier_ids.tolist())}
        for persisted_id in ids[valid]:
            position = reconstructed_positions[int(persisted_id)]
            expected = float(probabilities[positions[int(persisted_id)]])
            actual = float(values[position])
            if not np.isfinite(actual) or actual < 0 or actual > 1:
                raise ValueError(f"Reconstructed replay probability is invalid: class={name!r}, id_column={reference_id!r}, id={int(persisted_id)}, actual={actual}.")
            if not np.isfinite(expected) or abs(actual - expected) > self.replay_atol:
                raise ValueError(f"Foundation replay verification failed: class={name!r}, id_column={reference_id!r}, id={int(persisted_id)}, expected={expected}, actual={actual}, atol={self.replay_atol}.")

    def predict_many(self, feature_sets: list[np.ndarray]) -> list[dict[str, np.ndarray]]:
        outputs = [{name: np.empty(len(features), dtype=np.float32) for name in self.contexts} for features in feature_sets]
        verification = self._verification
        for name, contexts in self.contexts.items():
            member_sums = [np.zeros(len(features), dtype=np.float64) for features in feature_sets]
            test_sum = None if verification is None else np.zeros(len(verification[0]), dtype=np.float64)
            member_count = 0
            native_batch_size = self.artifact.model_config.classifier.predict_batch_size
            for member_index, context in enumerate(contexts):
                train_features = self._feature_source.load_rows(self._classifier_ids[context["indices"]])
                if train_features.ndim != 2 or not np.isfinite(train_features).all():
                    raise ValueError(f"Invalid replay feature rows: class={name!r}, shape={train_features.shape}.")
                if self.tabpfn_training_cache:
                    from .tabpfn_fit_cache import array_identity, load_or_fit
                    payload = {**self._cache_identity, "class": name, "member": member_index,
                               "training_ids": array_identity(self._classifier_ids[context["indices"]]),
                               "training_labels": array_identity(context["y"]),
                               "training_features": array_identity(train_features),
                               "feature_column": self._feature_column, "feature_dim": self._feature_dim}
                    model = load_or_fit(artifact_dir=self.artifact.artifact_dir, class_name=name,
                        member=member_index, payload=payload, factory=self.estimator_factory,
                        device=self._cache_device, train_features=train_features, train_labels=context["y"])
                else:
                    model = self.estimator_factory()
                    model.fit(train_features, context["y"])
                for index, candidates in enumerate(feature_sets):
                    for start in range(0, len(candidates), native_batch_size):
                        raw = np.asarray(model.predict_proba(candidates[start:start + native_batch_size]))
                        chunk = _positive_probability(model, raw)
                        expected_size = min(native_batch_size, len(candidates) - start)
                        if chunk.shape != (expected_size,) or not np.isfinite(chunk).all() or np.any((chunk < 0) | (chunk > 1)):
                            raise ValueError(f"Invalid foundation member probabilities: backend={self.artifact.backend!r}, class={name!r}, expected_rows={expected_size}, observed_shape={chunk.shape}, values={chunk[:10].tolist()!r}.")
                        member_sums[index][start:start + expected_size] += chunk
                if verification is not None:
                    for start in range(0, len(verification[0]), native_batch_size):
                        raw = np.asarray(model.predict_proba(verification[0][start:start + native_batch_size]))
                        chunk = _positive_probability(model, raw)
                        if not np.isfinite(chunk).all() or np.any((chunk < 0) | (chunk > 1)):
                            raise ValueError(f"Invalid held-out foundation probabilities: class={name!r}, values={chunk[:10].tolist()!r}.")
                        test_sum[start:start + len(chunk)] += chunk
                member_count += 1
                del model, train_features
            for index, candidates in enumerate(feature_sets):
                if len(candidates):
                    outputs[index][name] = (member_sums[index] / member_count).astype(np.float32)
            if verification is not None:
                if member_count == 0:
                    raise ValueError(f"Replay verification produced no held-out context predictions: class={name!r}.")
                self._compare_test_scores(name, test_sum / member_count, verification)
        return outputs
