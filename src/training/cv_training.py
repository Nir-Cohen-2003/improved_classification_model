"""Training-only orchestration for ``list_exclude_cv``.

This module keeps the CV classifier contract separate from the legacy
three-way trainer: fitting receives included features only and never receives a
threshold or validation/test arrays.  The small coordinator callbacks make the
fold orchestration usable by the production trainer and by inexpensive core
fixtures without duplicating Lightning's training loop here.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl

from .cv_artifacts import CVCheckpointSet, CV_NATIVE_SCHEMA, sha256_file, validate_cv_checkpoint_set
from .cv_embedding_cache import validate_cv_embedding_cache
from .stage1_export import resolve_cv_feature_selection
from .cv_features import OOF_MIX_POLICY, assemble_cv_inference_features, assemble_cv_test_features, assemble_cv_training_features
from ..configs.validation import validate_stage1_target_contract
from ..data.cv_split_manifest import CVNativePublication, CVSplitResult, cv_split_semantic_identity, split_by_list_exclude_cv


@dataclass(frozen=True)
class CVFitConfig:
    """Threshold-free, serializable TabPFN fitting configuration."""

    output_mode: str = "categorical"
    target_names: tuple[str, ...] = ()
    max_context_size: int = 20000
    negatives_per_instance: int = 10000
    ensemble_seed: int = 42
    predict_batch_size: int = 4096
    local_checkpoint: str | None = None
    tabpfn_params: Mapping[str, Any] | None = None
    use_formula_filter_for_negatives: bool = True
    train_annotation: str = "all_classes"
    target_classes: tuple[str, ...] = ()
    training_feature_manifest_sha256: str | None = None
    embedding_source: str = "encoder"
    pooling_strategy: str | None = None
    ablation_fraction: float | None = None
    aggregation_policy: str = OOF_MIX_POLICY
    cv_encoder_mix_weight: float = 0.0
    stage1_feature_selection: Mapping[str, Any] | None = None

    @classmethod
    def from_config(cls, model_config: Any, training_config: Any, target_names: Sequence[str]) -> "CVFitConfig":
        classifier = model_config.classifier
        mode = classifier.output_mode
        if classifier.classifier_type != "tabpfn":
            raise ValueError(
                "list_exclude_cv supports only TabPFN fitting; "
                f"actual classifier_type={classifier.classifier_type!r}."
            )
        return cls(
            output_mode=mode,
            target_names=tuple(target_names),
            max_context_size=int(classifier.max_context_size),
            negatives_per_instance=int(classifier.negatives_per_instance),
            ensemble_seed=int(classifier.ensemble_seed),
            predict_batch_size=int(classifier.predict_batch_size),
            local_checkpoint=classifier.local_checkpoint,
            tabpfn_params=dict(classifier.tabpfn_params or {}),
            use_formula_filter_for_negatives=bool(classifier.use_formula_filter_for_negatives),
            train_annotation=str(training_config.train_annotation),
            target_classes=tuple(training_config.target_classes or ()),
            embedding_source=str(classifier.embedding_source),
            pooling_strategy=classifier.pooling_strategy,
            ablation_fraction=classifier.ablation_ground_truth_embedding_fraction,
            cv_encoder_mix_weight=float(classifier.cv_encoder_mix_weight),
            stage1_feature_selection={
                "source": str(classifier.embedding_source),
                "requested_target": getattr(classifier, "cv_embedding_target", None),
            },
        )

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["target_names"] = list(self.target_names)
        result["target_classes"] = list(self.target_classes)
        result["tabpfn_params"] = dict(self.tabpfn_params or {})
        return result


@dataclass
class CVTabPFNBundle:
    """Reloadable fitted class models and their immutable fit contract."""

    output_mode: str
    target_names: tuple[str, ...]
    models: dict[str, list[Any]]
    fit_config: CVFitConfig
    model_dir: Path | None = None
    provenance: Mapping[str, Any] | None = None
    # Populated by serializer-backed public inference after strict validation.
    checkpoint_set: CVCheckpointSet | None = None
    encoder_runner: Callable[..., Any] | None = None
    inference_source_digest: str | None = None

    def save(self, output_dir: str | Path) -> Path:
        from ..common_tabpfn import save_classifier

        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        members: dict[str, list[str]] = {}
        member_hashes: dict[str, list[str]] = {}
        for class_name in self.target_names:
            class_members = self.models.get(class_name)
            if not class_members:
                raise ValueError(f"Cannot publish CV TabPFN bundle: class={class_name!r} has no fitted members.")
            safe = _safe_name(class_name)
            paths: list[str] = []
            for idx, model in enumerate(class_members):
                path = root / f"class_{safe}_instance_{idx:04d}.tabpfn_fit"
                save_classifier(model, path, "tabpfn")
                paths.append(path.name)
            members[class_name] = paths
            member_hashes[class_name] = [sha256_file(root / path) for path in paths]
        payload = {
            "schema": "list-exclude-cv-tabpfn-model-v1",
            "output_mode": self.output_mode,
            "target_names": list(self.target_names),
            "fit_config": self.fit_config.as_dict(),
            "members": members,
            "member_sha256": member_hashes,
            "provenance": dict(self.provenance or {}),
        }
        payload["fit_identity"] = _digest(payload)
        _atomic_json(root / "cv_model_manifest.json", payload)
        inference = {
            "schema": "list-exclude-cv-inference-v1",
            "fit_identity": payload["fit_identity"],
            "target_names": list(self.target_names),
            "aggregation_policy": "all_encoder_spectrum_mean_v1",
            "output_mode": self.output_mode,
            "embedding_source": self.fit_config.embedding_source,
            "pooling_strategy": self.fit_config.pooling_strategy,
            "ablation_fraction": self.fit_config.ablation_fraction,
            "provenance": dict(self.provenance or {}),
        }
        inference["inference_identity"] = _digest(inference)
        _atomic_json(root / "cv_inference_manifest.json", inference)
        self.model_dir = root
        return root / "cv_model_manifest.json"

    @classmethod
    def load(cls, manifest_path: str | Path, *, device: str = "cpu") -> "CVTabPFNBundle":
        from ..common_tabpfn import load_classifier

        path = Path(manifest_path)
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read CV TabPFN model manifest {path}: {exc}") from exc
        required = {"schema", "output_mode", "target_names", "fit_config", "members", "member_sha256", "provenance", "fit_identity"}
        if set(payload) != required or payload["schema"] != "list-exclude-cv-tabpfn-model-v1":
            raise ValueError(f"Malformed CV TabPFN model manifest {path}: fields={sorted(payload)}, expected schema fields={sorted(required)}.")
        unsigned = dict(payload)
        identity = unsigned.pop("fit_identity")
        if identity != _digest(unsigned):
            raise ValueError(f"CV TabPFN model manifest fit_identity mismatch: path={path}, expected={_digest(unsigned)}, actual={identity}.")
        fit = _fit_config_from_dict(payload["fit_config"])
        provenance = payload["provenance"]
        if provenance.get("checkpoint_set_sha256") is not None:
            if not fit.stage1_feature_selection:
                raise ValueError(f"CV model manifest is missing bound stage1_feature_selection: path={path}.")
            bound_manifest = provenance.get("checkpoint_manifest")
            if not isinstance(bound_manifest, str) or not Path(bound_manifest).is_file():
                raise ValueError(f"CV model manifest checkpoint binding is missing: path={path}, checkpoint_manifest={bound_manifest!r}.")
            bound_set = validate_cv_checkpoint_set(bound_manifest)
            if bound_set.set_sha256 != provenance.get("checkpoint_set_sha256"):
                raise ValueError(f"CV model manifest checkpoint-set identity mismatch: path={path}, expected={provenance.get('checkpoint_set_sha256')!r}, actual={bound_set.set_sha256!r}.")
        inference_path = path.parent / "cv_inference_manifest.json"
        if not inference_path.is_file():
            raise ValueError(f"CV inference manifest is missing beside fitted model: path={inference_path}.")
        try:
            inference = json.loads(inference_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read CV inference manifest {inference_path}: {exc}") from exc
        expected_inference = dict(inference)
        actual_inference_identity = expected_inference.pop("inference_identity", None)
        if inference.get("aggregation_policy") != "all_encoder_spectrum_mean_v1" or inference.get("target_names") != list(payload["target_names"]) or inference.get("embedding_source") != fit.embedding_source or inference.get("pooling_strategy") != fit.pooling_strategy or inference.get("ablation_fraction") != fit.ablation_fraction or actual_inference_identity != _digest(expected_inference) or inference.get("fit_identity") != identity:
            raise ValueError(f"Malformed CV inference manifest {inference_path}: expected fit_identity={identity!r}, aggregation_policy='all_encoder_spectrum_mean_v1', actual={inference!r}.")
        models: dict[str, list[Any]] = {}
        if set(payload["members"]) != set(payload["target_names"]) or set(payload["member_sha256"]) != set(payload["target_names"]):
            raise ValueError(f"CV TabPFN model manifest class/member set mismatch: target_names={payload['target_names']!r}, member_classes={sorted(payload['members'])!r}, hash_classes={sorted(payload['member_sha256'])!r}.")
        for class_name in payload["target_names"]:
            entries = payload["members"].get(class_name)
            hashes = payload["member_sha256"].get(class_name)
            if not isinstance(entries, list) or not entries or not isinstance(hashes, list) or len(hashes) != len(entries):
                raise ValueError(f"CV TabPFN model manifest class={class_name!r} has invalid members/hashes: members={entries!r}, hashes={hashes!r}.")
            loaded = []
            for entry in entries:
                member = path.parent / entry
                if not member.is_file():
                    raise ValueError(f"CV TabPFN model member is missing: class={class_name!r}, path={member}.")
                expected_member_sha = payload["member_sha256"].get(class_name, [])[len(loaded)] if isinstance(payload["member_sha256"].get(class_name), list) and len(payload["member_sha256"].get(class_name, [])) > len(loaded) else None
                actual_member_sha = sha256_file(member)
                if expected_member_sha is None or actual_member_sha != expected_member_sha:
                    raise ValueError(f"CV TabPFN model member SHA mismatch: class={class_name!r}, path={member}, expected={expected_member_sha!r}, actual={actual_member_sha!r}.")
                loaded.append(load_classifier(member, backend="tabpfn", device=device))
            models[class_name] = loaded
        return cls(str(payload["output_mode"]), tuple(payload["target_names"]), models, fit, path.parent, payload["provenance"])


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{next(tempfile._get_candidate_names())}.tmp")
    with temporary.open("w") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _key_digest(frame: pl.DataFrame) -> str:
    keys = sorted(str(value) for value in frame.get_column("base_inchikey").unique().to_list())
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def _key_digest_path(path: str | Path) -> str:
    """Digest only the narrow molecule-key projection of a parquet path."""
    frame = pl.scan_parquet(path).select("base_inchikey").unique().collect()
    return _key_digest(frame)


def _cv_complement_key_digest(publication: CVNativePublication, heldout_fold: int) -> str:
    assignment = pl.read_parquet(publication.assignment_path, columns=["base_inchikey", "heldout_fold_id"])
    keys = assignment.filter(pl.col("heldout_fold_id") != heldout_fold).select("base_inchikey")
    return _key_digest(keys)


def _fit_config_from_dict(value: Mapping[str, Any]) -> CVFitConfig:
    allowed = {field for field in CVFitConfig.__dataclass_fields__}
    extra = sorted(set(value) - allowed)
    if extra:
        raise ValueError(f"CV fit manifest has unsupported fit fields={extra!r}; threshold/report fields are forbidden.")
    return CVFitConfig(
        output_mode=str(value["output_mode"]), target_names=tuple(value["target_names"]),
        max_context_size=int(value["max_context_size"]), negatives_per_instance=int(value["negatives_per_instance"]),
        ensemble_seed=int(value["ensemble_seed"]), predict_batch_size=int(value["predict_batch_size"]),
        local_checkpoint=value["local_checkpoint"], tabpfn_params=value["tabpfn_params"],
        use_formula_filter_for_negatives=bool(value["use_formula_filter_for_negatives"]),
        train_annotation=str(value["train_annotation"]), target_classes=tuple(value["target_classes"]),
        training_feature_manifest_sha256=value.get("training_feature_manifest_sha256"),
        embedding_source=str(value.get("embedding_source", "encoder")),
        pooling_strategy=value.get("pooling_strategy"),
        ablation_fraction=value.get("ablation_fraction"),
        aggregation_policy=str(value.get("aggregation_policy", OOF_MIX_POLICY)),
        cv_encoder_mix_weight=float(value.get("cv_encoder_mix_weight", 0.0)),
        stage1_feature_selection=value.get("stage1_feature_selection"),
    )


def _arrays(features: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(features, Mapping):
        required = {"X", "y", "possible_targets"}
        missing = sorted(required - set(features))
        if missing:
            raise ValueError(f"CV classifier features missing={missing!r}; required={sorted(required)!r}.")
        X, y, possible = features["X"], features["y"], features["possible_targets"]
    else:
        X, y, possible = features.X, features.y, features.possible_targets
    X = np.asarray(X)
    possible = np.asarray(possible)
    if y is None:
        y = np.zeros(possible.shape, dtype=np.float32)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim not in (1, 2) or possible.shape != y.shape or X.shape[0] != y.shape[0]:
        raise ValueError(f"CV classifier feature alignment invalid: X={X.shape}, y={y.shape}, possible_targets={possible.shape}.")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(possible).all():
        raise ValueError(f"CV classifier features contain non-finite values: X={X.shape}, y={y.shape}, possible_targets={possible.shape}.")
    return X.astype(np.float32), y.astype(np.float32), possible.astype(np.float32)


def _context(X: np.ndarray, y: np.ndarray, possible: np.ndarray, class_idx: int, fit: CVFitConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from ..common_tabpfn import build_balanced_context

    y_c = y if y.ndim == 1 else y[:, class_idx]
    pt_c = possible if possible.ndim == 1 else possible[:, class_idx]
    eligible = pt_c > 0.5
    if not eligible.any():
        raise ValueError(f"CV TabPFN class index={class_idx} has no eligible included training rows.")
    # The existing context builder is deterministic and preserves the backend's
    # positive/negative semantics.  A balance ratio of 1.0 is the legacy mode.
    return build_balanced_context(X[eligible], y_c[eligible], np.ones(int(eligible.sum()), dtype=np.float32), 0, fit.max_context_size, 1.0, seed)[:2]


def fit_cv_tabpfn(training_features: Any, fit_config: CVFitConfig, *, output_dir: str | Path | None = None, device: str = "cpu") -> CVTabPFNBundle:
    """Fit TabPFN on included rows only; no validation/test/threshold access."""
    if not isinstance(fit_config, CVFitConfig):
        raise TypeError(f"fit_config must be CVFitConfig, got {type(fit_config).__name__}.")
    if fit_config.output_mode not in {"categorical", "independent_binary"}:
        raise ValueError(f"CV TabPFN output_mode must be 'categorical' or 'independent_binary'; actual={fit_config.output_mode!r}.")
    X, y, possible = _arrays(training_features)
    if len(fit_config.target_names) != (y.shape[1] if y.ndim == 2 else 1):
        raise ValueError(f"CV target order does not match labels: target_names={fit_config.target_names!r}, y_shape={y.shape}.")
    from tabpfn import TabPFNClassifier

    models: dict[str, list[Any]] = {}
    if fit_config.output_mode == "independent_binary":
        from ..common_tabpfn import fit_independent_binary_tabpfn_training_only
        y_matrix = y if y.ndim == 2 else y[:, None]
        p_matrix = possible if possible.ndim == 2 else possible[:, None]
        models = fit_independent_binary_tabpfn_training_only(
            X, y_matrix, p_matrix, list(fit_config.target_names),
            max_context_size=fit_config.max_context_size,
            negatives_per_instance=fit_config.negatives_per_instance,
            seed=fit_config.ensemble_seed,
            device=device,
            checkpoint_path=fit_config.local_checkpoint,
            tabpfn_kwargs=dict(fit_config.tabpfn_params or {}),
            use_formula_filter_for_negatives=fit_config.use_formula_filter_for_negatives,
        )
    for class_idx, class_name in enumerate(fit_config.target_names):
        if fit_config.output_mode == "independent_binary":
            continue
        else:
            x_ctx, y_ctx = _context(X, y, possible, class_idx, fit_config, fit_config.ensemble_seed + class_idx)
            contexts = [{"X": x_ctx, "y": y_ctx}]
        if not contexts:
            raise ValueError(f"CV TabPFN class={class_name!r} produced no training contexts.")
        class_models: list[Any] = []
        for context in contexts:
            kwargs = {"device": device, "ignore_pretraining_limits": True, **dict(fit_config.tabpfn_params or {})}
            if fit_config.local_checkpoint is not None:
                kwargs["model_path"] = fit_config.local_checkpoint
            model = TabPFNClassifier(**kwargs)
            model.fit(np.asarray(context["X"]), np.asarray(context["y"]).astype(np.int64))
            class_models.append(model)
        models[class_name] = class_models
    bundle = CVTabPFNBundle(fit_config.output_mode, fit_config.target_names, models, fit_config)
    if output_dir is not None:
        bundle.save(output_dir)
    return bundle


def predict_cv_tabpfn_probabilities(bundle: CVTabPFNBundle, evaluation_features: Any) -> np.ndarray:
    """Predict continuous probabilities without refitting or calibration."""
    if not isinstance(bundle, CVTabPFNBundle):
        raise TypeError(f"bundle must be CVTabPFNBundle, got {type(bundle).__name__}.")
    X, _y, possible = _arrays(evaluation_features)
    outputs: list[np.ndarray] = []
    for class_idx, class_name in enumerate(bundle.target_names):
        members = bundle.models.get(class_name)
        if not members:
            raise ValueError(f"CV TabPFN bundle lacks fitted members for class={class_name!r}.")
        eligible = (possible if possible.ndim == 1 else possible[:, class_idx]) > 0.5
        scores = np.zeros(X.shape[0], dtype=np.float32)
        for model in members:
            if eligible.any():
                raw = np.asarray(model.predict_proba(X[eligible]))
                positive = raw[:, 1] if raw.ndim == 2 and raw.shape[1] > 1 else raw.reshape(-1)
                if len(positive) != int(eligible.sum()):
                    raise ValueError(f"CV TabPFN prediction row count mismatch class={class_name!r}: expected={int(eligible.sum())}, actual={len(positive)}.")
                scores[eligible] += positive.astype(np.float32)
        scores /= float(len(members))
        outputs.append(scores)
    return np.stack(outputs, axis=1)


def train_cv_pretraining(*, split: CVSplitResult | None = None, base_dataset: Any = None, exclusion_list_csv: str | Path | None = None, splitting_seed: int = 0, cv_folds: int = 5, output_dir: str | Path, fold_trainer: Callable[[int, pl.DataFrame, pl.DataFrame, Path], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Coordinate independent fold fits and publish a complete checkpoint set.

    ``fold_trainer`` owns the existing Lightning model construction.  It is
    called once per fold with only that fold's complement and heldout frame;
    requiring the callback keeps this coordinator independent of model-specific
    tensor construction while ensuring all fold provenance is explicit.
    """
    if split is None:
        if base_dataset is None or exclusion_list_csv is None:
            raise ValueError("train_cv_pretraining requires split or both base_dataset and exclusion_list_csv.")
        split = split_by_list_exclude_cv(base_dataset, exclusion_list_csv, splitting_seed=splitting_seed, cv_folds=cv_folds)
    if fold_trainer is None:
        raise ValueError("train_cv_pretraining requires fold_trainer for model-specific encoder optimization; no implicit shared/global fit is permitted.")
    root = Path(output_dir)
    cv_root = root / "cv"
    cv_root.mkdir(parents=True, exist_ok=True)
    published = cv_root / "cv_checkpoints.json"
    if published.exists() and not published.is_file():
        raise ValueError(f"Existing CV checkpoint publication is not a file: path={published}.")
    members = []
    for fold in range(split.manifest.cv_folds):
        # Every fold receives the configured deterministic seed independently;
        # no trained fold is used to initialize another one.
        import lightning as ptl
        ptl.seed_everything(int(splitting_seed) + fold, workers=True)
        complement_keys = set(split.assignments) - {key for key, value in split.assignments.items() if value == fold}
        complement = split.included.filter(pl.col("base_inchikey").is_in(list(complement_keys)))
        fold_dir = cv_root / f"fold_{fold:03d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        result = dict(fold_trainer(fold, complement, split.folds[fold], fold_dir))
        checkpoint = Path(result["checkpoint_path"])
        metadata = Path(result["metadata_path"])
        if not checkpoint.is_file() or not metadata.is_file():
            raise ValueError(f"CV fold={fold} trainer did not publish checkpoint/metadata: checkpoint={checkpoint}, metadata={metadata}.")
        metadata_payload = json.loads(metadata.read_text())
        if result.get("test_only") is True:
            # Explicit fixture path only: this publication is intentionally
            # non-adoptable and never receives the v2 checkpoint schema.
            members.append({"fold_id": fold, "checkpoint_path": os.path.relpath(checkpoint, cv_root), "metadata_path": os.path.relpath(metadata, cv_root)})
            continue
        heldout = split.folds[fold]
        expected_context = {
            "fold_id": fold, "native_schema": CV_NATIVE_SCHEMA,
            "cv_folds": split.manifest.cv_folds,
            "split_manifest_id": cv_split_semantic_identity(split.manifest),
            "assignment_digest": split.manifest.assignment_digest,
            "exclusion_keys_digest": split.manifest.exclusion["key_set_digest"],
            "source_digest": split.manifest.source_digest,
            "splitting_seed": split.manifest.seed,
            "heldout_key_digest": _key_digest(heldout),
            "complement_key_digest": _key_digest(complement),
        }
        for field, expected in expected_context.items():
            if metadata_payload.get(field) != expected:
                raise ValueError(f"fold_trainer must finalize CV metadata before return: fold={fold}, field={field!r}, expected={expected!r}, actual={metadata_payload.get(field)!r}, path={metadata}.")
        cache_manifest = result.get("cache_manifest_path")
        if cache_manifest is None:
            raise ValueError(f"fold_trainer must return a complete v2 cache manifest: fold={fold}, result_keys={sorted(result)}.")
        cache_manifest = Path(cache_manifest)
        if not cache_manifest.is_file():
            raise ValueError(f"fold_trainer returned missing cache manifest: fold={fold}, path={cache_manifest}.")
        members.append({"fold_id": fold, "checkpoint_path": os.path.relpath(checkpoint, cv_root), "metadata_path": os.path.relpath(metadata, cv_root), "checkpoint_sha256": sha256_file(checkpoint), "metadata_sha256": sha256_file(metadata), "cache_manifest_path": os.path.relpath(cache_manifest, cv_root), "cache_manifest_sha256": sha256_file(cache_manifest), "heldout_key_digest": metadata_payload["heldout_key_digest"], "complement_key_digest": metadata_payload["complement_key_digest"]})
    test_only = any("cache_manifest_path" not in member for member in members)
    manifest = {"schema": "list-exclude-cv-checkpoints-test-only" if test_only else "list-exclude-cv-checkpoints-v2", "native_schema": CV_NATIVE_SCHEMA, "cv_folds": split.manifest.cv_folds, "split_manifest_id": cv_split_semantic_identity(split.manifest), "assignment_digest": split.manifest.assignment_digest, "exclusion_keys_digest": split.manifest.exclusion["key_set_digest"], "source_digest": split.manifest.source_digest, "splitting_seed": split.manifest.seed, "folds": members}
    _atomic_json(cv_root / "cv_checkpoints.json", manifest)
    if not test_only:
        validate_cv_checkpoint_set(cv_root / "cv_checkpoints.json", expected_folds=split.manifest.cv_folds, expected_split_manifest_id=cv_split_semantic_identity(split.manifest))
    return {"split": split, "checkpoint_manifest": cv_root / "cv_checkpoints.json", "folds": members}


def train_cv_pretraining_from_configs(*, data_config: Any, model_config: Any, training_config: Any, spectral_library: Any = None, pubchem: Any = None, lmdb_dir: str | None = None, generate_data_only: bool = False) -> tuple[Any, Any, Any]:
    """Public config entry point for CV pretraining.

    The canonical split is published by the existing token engine.  Each fold
    then enters the existing Lightning ``train_from_configs`` path with an
    isolated fold-native work namespace; no ordinary global fit is used.
    """
    if data_config.splitting_method != "list_exclude_cv":
        raise ValueError(f"train_cv_pretraining_from_configs requires splitting_method='list_exclude_cv'; actual={data_config.splitting_method!r}.")
    validate_stage1_target_contract(data_config, training_config)
    from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
    if spectral_library is None:
        if data_config.spectral_library_path is None:
            raise ValueError("CV pretraining requires spectral_library or data_config.spectral_library_path; neither was provided.")
        source = data_config.spectral_library_path
    else:
        # Preserve the legacy runtime override for non-task callers.
        source = spectral_library
    root = lmdb_dir or data_config.lmdb_dir or "data/lmdb_splits"
    # Publish the native split once, then run the existing Lightning trainer
    # independently against an isolated disposable fold view.  The trainer's
    # model/checkpoint/callback logic remains authoritative; only its data
    # namespace and output logger are fold-specific.
    from .trainer import train_from_configs
    import copy
    import os
    from pathlib import Path
    runner_root = os.environ.get("CUSTOM_LOG_DIR")
    runner_name = os.environ.get("CUSTOM_LOG_NAME")
    runner_attempt = os.environ.get("EXPERIMENT_ATTEMPT_ID") is not None
    runner_output_root = Path(runner_root) / runner_name if runner_root and runner_name else Path(runner_root or "logs")
    output_root = runner_output_root if runner_attempt else Path(training_config.checkpoint_dir or runner_output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    parent_version = None
    if runner_attempt:
        versions = [
            int(path.name.split("_", 1)[1])
            for path in output_root.glob("version_*")
            if path.is_dir() and path.name.split("_", 1)[-1].isdigit()
        ]
        parent_version = output_root / f"version_{max(versions, default=-1) + 1}"
        parent_version.mkdir(parents=True, exist_ok=False)
        checkpoint_root = parent_version / "cv"
    else:
        checkpoint_root = output_root / "cv"
    split = None
    # First prepare the canonical native publication (without creating any
    # ordinary role files); each fold below then uses an isolated work view.
    from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
    publication_dm = SpectralLightningDataModule(source, pubchem, data_config, model_config.mask_logic, test_fraction=data_config.test_fraction, val_fraction=data_config.val_fraction, batch_size=training_config.batch_size, lmdb_dir=root, train_annotation=training_config.train_annotation, target_classes=training_config.target_classes, multi_target=training_config.multi_target)
    try:
        publication_dm.prepare_data()
        split = getattr(publication_dm.engine, "cv_native_publication", None)
        legacy_split = False
        if not isinstance(split, CVNativePublication):
            # Keep the tiny callback/fake-datamodule API usable for legacy unit
            # callers. Production TokenDataEngine supplies the descriptor.
            split = getattr(publication_dm.engine, "cv_split_result", None)
            legacy_split = split is not None
        if split is None:
            raise ValueError("CV pretraining failed to publish canonical path-backed native split before fold training.")
        native_root = split.root if isinstance(split, CVNativePublication) else None
    finally:
        if hasattr(publication_dm, "teardown"):
            publication_dm.teardown()
        del publication_dm
    fold_results: list[Any] = []
    for fold in range(data_config.cv_folds):
        fold_cfg = copy.deepcopy(training_config)
        previous_dir, previous_name = os.environ.get("CUSTOM_LOG_DIR"), os.environ.get("CUSTOM_LOG_NAME")
        if runner_attempt:
            os.environ["CUSTOM_LOG_DIR"] = str(checkpoint_root)
            os.environ["CUSTOM_LOG_NAME"] = f"fold_{fold:03d}"
        else:
            os.environ["CUSTOM_LOG_DIR"] = str(output_root / "cv" / f"fold_{fold:03d}")
            os.environ["CUSTOM_LOG_NAME"] = "encoder"
        trainer = lit = dm = None
        try:
            trainer, lit, dm = train_from_configs(
                data_config, model_config, fold_cfg, stage="pretrain",
                spectral_library=source, pubchem=pubchem, lmdb_dir=root,
                generate_data_only=generate_data_only, _cv_heldout_fold=fold,
                _cv_native_root=native_root,
                _cv_native_publication=split if isinstance(split, CVNativePublication) else None,
            )
            if generate_data_only:
                fold_results.append({"fold_id": fold, "native_root": str(native_root)})
                continue
            if trainer is None or getattr(trainer, "logger", None) is None:
                raise ValueError(f"CV fold={fold} returned no Lightning trainer/logger; cannot publish checkpoint provenance.")
            fold_dir = Path(trainer.logger.log_dir)
            checkpoint = fold_dir / "best_model.ckpt"
            metadata = fold_dir / "configs_used.json"
            if not checkpoint.is_file() or not metadata.is_file():
                raise ValueError(f"CV fold={fold} did not produce required artifacts: checkpoint={checkpoint}, metadata={metadata}.")
            payload = json.loads(metadata.read_text())
            heldout_path = split.fold_path(fold)
            expected_context = {
                "fold_id": fold,
                "cv_schema": split.manifest.schema,
                "native_schema": CV_NATIVE_SCHEMA,
                "cv_folds": split.manifest.cv_folds,
                "split_manifest_id": cv_split_semantic_identity(split.manifest),
                "assignment_digest": split.manifest.assignment_digest,
                "exclusion_keys_digest": split.manifest.exclusion["key_set_digest"],
                "source_digest": split.manifest.source_digest,
                "splitting_seed": split.manifest.seed,
                "heldout_key_digest": _key_digest_path(heldout_path),
                "complement_key_digest": _cv_complement_key_digest(split, fold),
            }
            for field, expected in expected_context.items():
                if payload.get(field) != expected:
                    raise ValueError(f"CV fold metadata was not finalized before publication: fold={fold}, field={field!r}, expected={expected!r}, actual={payload.get(field)!r}, path={metadata}.")
            cache_manifest = fold_dir / "precomputed_embeddings" / "cache_manifest.json"
            if not cache_manifest.is_file():
                raise ValueError(f"CV fold={fold} is missing completed embedding cache manifest: path={cache_manifest}.")
            fold_results.append({"fold_id": fold, "checkpoint_path": checkpoint, "metadata_path": metadata, "checkpoint_sha256": sha256_file(checkpoint), "metadata_sha256": sha256_file(metadata), "cache_manifest_path": cache_manifest, "cache_manifest_sha256": sha256_file(cache_manifest), "heldout_key_digest": payload["heldout_key_digest"], "complement_key_digest": payload["complement_key_digest"]})
        finally:
            # Fold role/LMDB directories are disposable and must not survive
            # fit or post-fit artifact-validation failures.  Restore the
            # coordinator environment even if teardown itself reports an error.
            try:
                if dm is not None and hasattr(dm, "teardown"):
                    dm.teardown()
            finally:
                if previous_dir is None:
                    os.environ.pop("CUSTOM_LOG_DIR", None)
                else:
                    os.environ["CUSTOM_LOG_DIR"] = previous_dir
                if previous_name is None:
                    os.environ.pop("CUSTOM_LOG_NAME", None)
                else:
                    os.environ["CUSTOM_LOG_NAME"] = previous_name
                del trainer, lit, dm
    if generate_data_only:
        return None, None, {"native_root": str(native_root) if native_root is not None else None, "folds": fold_results}
    # The checkpoint-set manifest is JSON, while fold results intentionally use
    # Path objects internally for validation.  Normalize every artifact path at
    # this publication boundary so a failed run cannot leave a non-serializable
    # partial checkpoint set.
    manifest_folds = []
    for member in fold_results:
        published = dict(member)
        for field in ("checkpoint_path", "metadata_path", "cache_manifest_path"):
            if field in published:
                published[field] = os.path.relpath(Path(published[field]), checkpoint_root)
        manifest_folds.append(published)
    manifest = {"schema": "list-exclude-cv-checkpoints-v2", "native_schema": CV_NATIVE_SCHEMA, "cv_folds": split.manifest.cv_folds, "split_manifest_id": cv_split_semantic_identity(split.manifest), "assignment_digest": split.manifest.assignment_digest, "exclusion_keys_digest": split.manifest.exclusion["key_set_digest"], "source_digest": split.manifest.source_digest, "splitting_seed": split.manifest.seed, "folds": manifest_folds}
    checkpoint_manifest = checkpoint_root / "cv_checkpoints.json"
    _atomic_json(checkpoint_manifest, manifest)
    validate_cv_checkpoint_set(checkpoint_manifest, expected_folds=split.manifest.cv_folds, expected_split_manifest_id=cv_split_semantic_identity(split.manifest))
    result = {"split": split, "checkpoint_manifest": checkpoint_manifest, "folds": fold_results}
    # Runner-managed attempts already published every fold under this immutable
    # parent version.  The marker is written beside that exact CV publication;
    # no second tree is copied, so absolute checkpoint/cache bindings remain
    # inside the adopted version.
    if runner_attempt:
        assert parent_version is not None
        marker = {
            "attempt_id": os.environ["EXPERIMENT_ATTEMPT_ID"],
            "phase": os.environ.get("EXPERIMENT_PHASE"),
            "phase_digest": os.environ.get("EXPERIMENT_PHASE_DIGEST"),
            "semantic_identity": os.environ.get("EXPERIMENT_SEMANTIC_IDENTITY"),
            "seed": int(training_config.random_seed),
        }
        _atomic_json(parent_version / "experiment_attempt.json", marker)
    return None, None, result


def load_cv_encoder_feature_caches(
    checkpoint_set: CVCheckpointSet,
    *,
    embedding_source: str = "encoder",
    embedding_target: str | None = None,
) -> tuple[dict[int, pl.DataFrame], dict[int, pl.DataFrame]]:
    """Load native per-fold raw caches for included and excluded spectra.

    Stage-1 publishes train/val/test source caches beside each fold checkpoint;
    train and val are concatenated into the included population while test is
    retained separately.  No pooling or positional concatenation occurs here.
    """
    if embedding_source not in {"encoder", "head", "last_hidden_layer"}:
        raise ValueError(
            f"Unsupported CV embedding_source={embedding_source!r}; "
            "expected one of 'encoder', 'head', 'last_hidden_layer'."
        )
    profiles: list[Mapping[str, Any]] = []
    cache_manifests: dict[int, Path] = {}
    for member in checkpoint_set.members:
        cache_manifest = member.cache_manifest_path or (member.checkpoint_path.parent / "precomputed_embeddings" / "cache_manifest.json")
        if not cache_manifest.is_file():
            raise ValueError(f"CV fold={member.fold_id} has no bound cache manifest: path={cache_manifest}.")
        cache_manifests[member.fold_id] = cache_manifest
        cache_payload = validate_cv_embedding_cache(cache_manifest, expected_checkpoint_sha256=member.checkpoint_sha256, expected_metadata_sha256=member.metadata_sha256)
        profile = cache_payload.get("profile")
        if not isinstance(profile, Mapping):
            raise ValueError(f"CV fold={member.fold_id} cache lacks validated profile: manifest={cache_manifest}.")
        profiles.append(profile)
    selection = resolve_cv_feature_selection(profiles, embedding_source, embedding_target)
    column = "encoder_embedding" if embedding_source == "encoder" else (
        "head_output" if embedding_source == "head" else "last_hidden_layer_embedding"
    )
    if selection["effective_target"] is not None:
        profile_obj = profiles[0]
        mapping = profile_obj["output_columns"] if embedding_source == "head" else profile_obj["hidden_columns"]
        column = mapping[selection["effective_target"]]
    included: dict[int, pl.DataFrame] = {}
    excluded: dict[int, pl.DataFrame] = {}
    for member in checkpoint_set.members:
        cache_root = cache_manifests[member.fold_id].parent
        paths = {name: cache_root / f"{name}_embeddings.parquet" for name in ("train", "val", "test")}
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise ValueError(f"CV encoder fold={member.fold_id} has incomplete feature cache: missing={missing!r}.")
        frames = {name: pl.scan_parquet(path).select(["spectrum_id", column]).collect() for name, path in paths.items()}
        for name, frame in frames.items():
            if "spectrum_id" not in frame.columns or column not in frame.columns:
                raise ValueError(f"CV encoder fold={member.fold_id} cache={name!r} lacks spectrum_id/{column}: columns={frame.columns!r}.")
            if frame["spectrum_id"].null_count() or frame["spectrum_id"].n_unique() != frame.height:
                raise ValueError(
                    f"CV encoder fold={member.fold_id} cache={name!r} has null/duplicate spectrum IDs: "
                    f"rows={frame.height}, unique={frame['spectrum_id'].n_unique()}, "
                    f"nulls={frame['spectrum_id'].null_count()}."
                )
        included[member.fold_id] = pl.concat([frames["train"], frames["val"]], how="vertical_relaxed")
        excluded[member.fold_id] = frames["test"]
    if not excluded:
        raise ValueError("CV checkpoint set produced no excluded feature cache.")
    reference_frame = next(iter(excluded.values()))
    reference_ids = set(reference_frame["spectrum_id"].to_list())
    reference_digest = hashlib.sha256(json.dumps(reference_frame["spectrum_id"].to_list(), separators=(",", ":")).encode()).hexdigest()
    for fold, frame in excluded.items():
        ids = frame["spectrum_id"].to_list()
        digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if set(ids) != reference_ids or digest != reference_digest:
            raise ValueError(f"CV encoder excluded cache coverage mismatch at fold={fold}; expected_count={len(reference_ids)}, actual_count={len(ids)}, expected_order_digest={reference_digest!r}, actual_order_digest={digest!r}.")
    for fold, frame in included.items():
        ids = frame["spectrum_id"].to_list()
        if len(ids) != len(set(ids)):
            raise ValueError(f"CV encoder included cache has duplicate survivor IDs after train/val union: fold={fold}, rows={len(ids)}, unique={len(set(ids))}.")
        if set(ids) & reference_ids:
            raise ValueError(f"CV encoder included/excluded survivor overlap: fold={fold}, overlap_sample={list(set(ids) & reference_ids)[:10]!r}.")
    return included, excluded


def _derive_cv_finetune_features(*, data_config: Any, model_config: Any, training_config: Any, checkpoint_set: CVCheckpointSet, spectral_library: Any, pubchem: Any, lmdb_dir: str | None, device: str) -> tuple[dict[str, Any], dict[int, pl.DataFrame], pl.DataFrame]:
    """Build OOF/test inputs from Stage-1 native caches and fold annotations."""
    from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
    from ..data.mol_annotation import FLAT_CLASSES, annotation_column_name
    cache_included, cache_excluded = load_cv_encoder_feature_caches(
        checkpoint_set,
        embedding_source=model_config.classifier.embedding_source,
        embedding_target=model_config.classifier.cv_embedding_target,
    )
    profiles = [
        validate_cv_embedding_cache(
            member.cache_manifest_path,
            expected_checkpoint_sha256=member.checkpoint_sha256,
            expected_metadata_sha256=member.metadata_sha256,
        )["profile"]
        for member in checkpoint_set.members
        if member.cache_manifest_path is not None
    ]
    selection = resolve_cv_feature_selection(
        profiles,
        model_config.classifier.embedding_source,
        model_config.classifier.cv_embedding_target,
    )
    fidelity_target = None
    if model_config.classifier.ablation_ground_truth_embedding_fraction is not None:
        from .embedding_ablation import resolve_fidelity_target
        fidelity_target = resolve_fidelity_target(selection["effective_target"], selection["dimension"])
        required_annotations = {training_config.train_annotation, fidelity_target.target_name}
        missing_annotations = required_annotations.difference(data_config.annotations_to_generate)
        if missing_annotations:
            raise ValueError(
                "CV embedding-fidelity data config lacks selected annotations: "
                f"required={sorted(required_annotations)!r}, missing={sorted(missing_annotations)!r}, "
                f"configured={data_config.annotations_to_generate!r}."
            )
    # Validate and retain one immutable publication descriptor for the whole
    # operation.  Fold datamodules must consume this descriptor rather than
    # independently discovering or rebuilding a native split.
    publication_dm = SpectralLightningDataModule(
        spectral_library, pubchem, data_config, model_config.mask_logic,
        test_fraction=data_config.test_fraction, val_fraction=data_config.val_fraction,
        batch_size=training_config.batch_size, lmdb_dir=lmdb_dir or "data/lmdb_splits",
        train_annotation=training_config.train_annotation,
        target_classes=training_config.target_classes,
        multi_target=([training_config.train_annotation, fidelity_target.target_name] if fidelity_target is not None else training_config.multi_target),
        pooling_strategy=model_config.classifier.pooling_strategy,
    )
    try:
        publication_dm.prepare_data()
        split = getattr(publication_dm.engine, "cv_native_publication", None)
        if not isinstance(split, CVNativePublication):
            raise ValueError("CV finetune could not obtain a validated path-backed native split publication.")
        native_root = split.root
    finally:
        publication_dm.teardown()
        del publication_dm
    label_rows: list[pl.DataFrame] = []
    excluded_labels: pl.DataFrame | None = None
    ablation_col = annotation_column_name(fidelity_target.target_name) if fidelity_target is not None else None
    for fold in range(data_config.cv_folds):
        dm = SpectralLightningDataModule(spectral_library, pubchem, data_config, model_config.mask_logic, test_fraction=data_config.test_fraction, val_fraction=data_config.val_fraction, batch_size=training_config.batch_size, lmdb_dir=lmdb_dir or "data/lmdb_splits", train_annotation=training_config.train_annotation, target_classes=training_config.target_classes, multi_target=([training_config.train_annotation, fidelity_target.target_name] if fidelity_target is not None else training_config.multi_target), pooling_strategy=model_config.classifier.pooling_strategy, cv_heldout_fold=fold, cv_native_root=native_root, cv_native_publication=split)
        try:
            dm.prepare_data()
            dm.setup()
        except BaseException:
            dm.teardown()
            raise
        annotation = None
        try:
            # Excluded labels are independent of whether this fold's optional
            # validation survivor role is empty; collect them before any role
            # skip so an empty val cannot silently suppress test truth.
            if excluded_labels is None:
                test_annotation_path = dm.lmdb_dir / "test.parquet"
                if test_annotation_path.is_file():
                    excluded_labels = pl.read_parquet(test_annotation_path)
            annotation_path = dm.lmdb_dir / "val.parquet"
            if not annotation_path.is_file():
                role = getattr(dm.engine, "prepared_role_populations", {}).get("val")
                if role is not None and getattr(role, "survivor_count", -1) == 0:
                    continue
                raise ValueError(f"CV finetune fold={fold} is missing heldout annotations for a positive survivor role: path={annotation_path}.")
            annotation = pl.read_parquet(annotation_path)
            ann_col = annotation_column_name(training_config.train_annotation)
            if ann_col not in annotation.columns:
                raise ValueError(f"CV finetune fold={fold} annotations lack {ann_col!r}: columns={annotation.columns!r}.")
            needed = ["spectrum_id", ann_col]
            if ablation_col is not None:
                if ablation_col not in annotation.columns:
                    raise ValueError(f"CV finetune fold={fold} embedding-fidelity annotations lack {ablation_col!r}: columns={annotation.columns!r}.")
                needed.append(ablation_col)
            if "possible_targets" in annotation.columns:
                needed.append("possible_targets")
            if "mol_label" in annotation.columns:
                needed.append("mol_label")
            label_rows.append(annotation.select(needed))
        finally:
            dm.teardown()
            del dm, annotation
    if split is None or not label_rows:
        raise ValueError("CV finetune could not construct included heldout labels.")
    active_semantic_id = cv_split_semantic_identity(split.manifest)
    if active_semantic_id != checkpoint_set.split_manifest_id or split.manifest.assignment_digest != checkpoint_set.assignment_digest or split.manifest.exclusion["key_set_digest"] != checkpoint_set.exclusion_keys_digest or split.manifest.seed != checkpoint_set.splitting_seed or split.manifest.source_digest != checkpoint_set.source_digest or split.manifest.cv_folds != checkpoint_set.cv_folds:
        raise ValueError(f"CV active split does not match checkpoint set: active={{'semantic_id': active_semantic_id, 'publication_id': split.manifest.publication_id, 'assignment_digest': split.manifest.assignment_digest, 'exclusion_keys_digest': split.manifest.exclusion['key_set_digest'], 'seed': split.manifest.seed, 'source_digest': split.manifest.source_digest, 'cv_folds': split.manifest.cv_folds}}, checkpoint={{'semantic_id': checkpoint_set.split_manifest_id, 'assignment_digest': checkpoint_set.assignment_digest, 'exclusion_keys_digest': checkpoint_set.exclusion_keys_digest, 'seed': checkpoint_set.splitting_seed, 'source_digest': checkpoint_set.source_digest, 'cv_folds': checkpoint_set.cv_folds}}.")
    for member in checkpoint_set.members:
        expected_heldout = _key_digest_path(split.fold_path(member.fold_id))
        expected_complement = _cv_complement_key_digest(split, member.fold_id)
        metadata_payload = json.loads(member.metadata_path.read_text())
        if metadata_payload["heldout_key_digest"] != expected_heldout or metadata_payload["complement_key_digest"] != expected_complement:
            raise ValueError(f"CV checkpoint complement/heldout provenance mismatch: fold={member.fold_id}, expected_heldout={expected_heldout!r}, actual_heldout={metadata_payload['heldout_key_digest']!r}, expected_complement={expected_complement!r}, actual_complement={metadata_payload['complement_key_digest']!r}.")
    labels = pl.concat(label_rows, how="vertical_relaxed")
    target_names = list(training_config.target_classes or (FLAT_CLASSES if training_config.train_annotation == "all_classes" else []))
    if not target_names:
        raise ValueError("CV finetune requires explicit target_classes for non-all_classes annotations.")
    if len(set(target_names)) != len(target_names):
        raise ValueError(f"CV finetune target_classes must be unique and ordered; actual={target_names!r}.")
    unknown_targets = [name for name in target_names if name not in FLAT_CLASSES]
    if unknown_targets and training_config.train_annotation == "all_classes":
        raise ValueError(f"CV finetune target_classes contain unknown all_classes names={unknown_targets!r}; expected names from FLAT_CLASSES.")
    ann_col = annotation_column_name(training_config.train_annotation)

    def project_vectors(values: list[Any], *, field: str) -> list[list[float]]:
        if not values:
            return []
        arrays = [np.asarray(value, dtype=np.float32).reshape(-1) for value in values]
        widths = sorted({int(array.size) for array in arrays})
        expected = len(target_names)
        full_width = len(FLAT_CLASSES)
        if widths == [expected]:
            projected = arrays
        elif training_config.train_annotation == "all_classes" and widths == [full_width]:
            indices = [FLAT_CLASSES.index(name) for name in target_names]
            projected = [array[indices] for array in arrays]
        else:
            raise ValueError(f"CV {field} target dimension mismatch: observed_widths={widths!r}, target_names={target_names!r}, expected_width={expected}, full_FLAT_CLASSES_width={full_width}.")
        return [array.tolist() for array in projected]

    # Annotation and feasibility vectors are emitted in FLAT_CLASSES order by
    # Stage 1.  Project both to the configured ordered subset before any
    # pooling or backend fitting; positional truncation would change labels.
    labels = labels.with_columns(pl.Series(ann_col, project_vectors(labels[ann_col].to_list(), field=ann_col)))
    if "possible_targets" in labels.columns:
        labels = labels.with_columns(pl.Series("possible_targets", project_vectors(labels["possible_targets"].to_list(), field="possible_targets")))
    y_raw = labels[ann_col].to_list()
    y = np.vstack(y_raw).astype(np.float32)
    p_raw = labels["possible_targets"].to_list() if "possible_targets" in labels.columns else None
    possible = np.vstack(p_raw).astype(np.float32) if p_raw else np.ones_like(y)
    label_frame = labels.select(["spectrum_id"] + (["mol_label"] if "mol_label" in labels.columns else []))
    assignments = pl.concat([pl.scan_parquet(path).select(["spectrum_id", "heldout_fold_id"]).collect() for path in split.fold_paths], how="vertical").unique("spectrum_id")
    metadata = pl.concat([pl.scan_parquet(path).select([column for column in ("spectrum_id", "mol_label") if column in pl.scan_parquet(path).collect_schema()]).collect() for path in split.fold_paths], how="vertical").unique("spectrum_id")
    feature_outputs = {}
    for fold, frame in cache_included.items():
        vector_columns = [name for name in frame.columns if name != "spectrum_id"]
        if len(vector_columns) != 1:
            raise ValueError(f"CV fold={fold} selected feature cache must contain exactly one vector column after loader resolution: columns={frame.columns!r}.")
        column = vector_columns[0]
        feature_outputs[fold] = frame.select(["spectrum_id", column]).rename({column: "feature"})
    training_frame = assemble_cv_training_features(feature_outputs, assignments, float(model_config.classifier.cv_encoder_mix_weight), molecule_key="mol_label" if model_config.classifier.pooling_strategy else None, metadata=metadata, pooling=model_config.classifier.pooling_strategy)
    join_key = "mol_label" if model_config.classifier.pooling_strategy and "mol_label" in training_frame.columns else "spectrum_id"
    if join_key == "mol_label":
        group_columns = [pl.col(ann_col).first()]
        if ablation_col is not None and ablation_col in labels.columns:
            conflicts = labels.group_by("mol_label").agg(pl.col(ablation_col).n_unique().alias("target_count")).filter(pl.col("target_count") > 1)
            if conflicts.height:
                raise ValueError(f"CV embedding-fidelity targets conflict within molecules: target={ablation_col!r}, molecules={conflicts.head(10).to_dicts()!r}.")
        if "possible_targets" in labels.columns:
            group_columns.append(pl.col("possible_targets").first())
        if ablation_col is not None and ablation_col in labels.columns:
            group_columns.append(pl.col(ablation_col).first())
        labels = labels.group_by("mol_label").agg(group_columns)
        y_raw = labels[ann_col].to_list(); y = np.vstack(y_raw).astype(np.float32)
        possible = np.vstack(labels["possible_targets"].to_list()).astype(np.float32) if "possible_targets" in labels.columns else np.ones_like(y)
    # Reorder labels by the actual post-pooling feature keys.  Pooling is
    # nonlinear and may change row order, so positional label arrays are not
    # authoritative.
    label_map = {row[join_key]: row[ann_col] for row in labels.iter_rows(named=True)}
    possible_map = {row[join_key]: row["possible_targets"] for row in labels.iter_rows(named=True)} if "possible_targets" in labels.columns else {}
    feature_keys = training_frame[join_key].to_list()
    missing_labels = [key for key in feature_keys if key not in label_map]
    if missing_labels:
        raise ValueError(f"CV finetune labels are missing feature keys={missing_labels[:10]!r}; missing_count={len(missing_labels)}.")
    ordered_raw = [label_map[key] for key in feature_keys]
    y = np.vstack(ordered_raw).astype(np.float32) if ordered_raw and isinstance(ordered_raw[0], (list, tuple, np.ndarray)) else np.asarray(ordered_raw, dtype=np.float32)[:, None]
    ordered_possible = [possible_map[key] for key in feature_keys] if possible_map else None
    possible = np.vstack(ordered_possible).astype(np.float32) if ordered_possible and isinstance(ordered_possible[0], (list, tuple, np.ndarray)) else (np.asarray(ordered_possible, dtype=np.float32)[:, None] if ordered_possible else np.ones_like(y))
    feature_values = np.asarray(training_frame["feature"].to_list(), dtype=np.float32)
    if model_config.classifier.ablation_ground_truth_embedding_fraction is not None:
        if ablation_col is None or ablation_col not in labels.columns:
            raise ValueError(f"CV embedding ablation requires annotation column={ablation_col!r} in every included fold.")
        target_map = {row[join_key]: row[ablation_col] for row in labels.iter_rows(named=True)}
        target_rows = [target_map.get(key) for key in feature_keys]
        if any(value is None for value in target_rows):
            missing = [key for key, value in zip(feature_keys, target_rows) if value is None][:10]
            raise ValueError(f"CV embedding ablation target is missing for feature keys={missing!r}.")
        target_values = np.asarray(target_rows, dtype=np.float32)
        if target_values.shape != feature_values.shape:
            raise ValueError(f"CV embedding ablation dimension mismatch: predicted_shape={feature_values.shape}, target_shape={target_values.shape}, fraction={model_config.classifier.ablation_ground_truth_embedding_fraction!r}.")
        from .embedding_ablation import mix_embeddings_numpy
        if fidelity_target is None:
            raise ValueError("Active CV embedding-fidelity lacks a validated selected target.")
        feature_values = mix_embeddings_numpy(
            feature_values, target_values,
            model_config.classifier.ablation_ground_truth_embedding_fraction,
            expected_dim=fidelity_target.output_dim,
        ).astype(np.float32)
    training_features = {"X": feature_values, "y": y, "possible_targets": possible, "target_names": target_names, "stage1_feature_selection": {**selection, "dimension": int(feature_values.shape[1])}, "features": {"X": feature_values, "y": y, "possible_targets": possible}}
    excluded_ids = next(iter(cache_excluded.values())).select("spectrum_id")
    native_schema = pl.scan_parquet(split.excluded_path).collect_schema().names()
    excluded_metadata = pl.scan_parquet(split.excluded_path).select([column for column in ("spectrum_id", "mol_label") if column in native_schema]).join(excluded_ids.lazy(), on="spectrum_id", how="semi").collect()
    if excluded_labels is not None and "spectrum_id" in excluded_labels.columns:
        excluded_columns = [column for column in ("spectrum_id", ann_col, "possible_targets", "mol_label", ablation_col) if column is not None and column in excluded_labels.columns]
        if len(excluded_columns) > 1:
            excluded_metadata = excluded_metadata.join(excluded_labels.select(excluded_columns), on="spectrum_id", how="left", validate="1:1")
            if ann_col in excluded_metadata.columns:
                excluded_metadata = excluded_metadata.with_columns(pl.Series(ann_col, project_vectors(excluded_metadata[ann_col].to_list(), field=f"excluded {ann_col}")))
            if "possible_targets" in excluded_metadata.columns:
                excluded_metadata = excluded_metadata.with_columns(pl.Series("possible_targets", project_vectors(excluded_metadata["possible_targets"].to_list(), field="excluded possible_targets")))
    if fidelity_target is not None:
        if excluded_metadata.height == 0:
            if ablation_col not in excluded_metadata.columns:
                excluded_metadata = excluded_metadata.with_columns(
                    pl.Series(ablation_col, [], dtype=pl.List(pl.Float32))
                )
        elif ablation_col not in excluded_metadata.columns or excluded_metadata[ablation_col].null_count():
            raise ValueError(
                f"CV excluded embedding-fidelity truth is required for every nonempty excluded row: "
                f"column={ablation_col!r}, rows={excluded_metadata.height}, "
                f"available={excluded_metadata.columns!r}, "
                f"nulls={excluded_metadata[ablation_col].null_count() if ablation_col in excluded_metadata.columns else 'missing'}."
            )
    return training_features, cache_excluded, excluded_metadata


def train_cv_finetune(*, data_config: Any, model_config: Any, training_config: Any, spectral_library: Any = None, pubchem: Any = None, lmdb_dir: str | None = None, generate_data_only: bool = False, feature_inputs: Any = None, output_dir: str | Path | None = None, device: str = "cpu") -> tuple[Any, Any, Any]:
    """Public CV finetune boundary with train-only TabPFN fitting.

    The complete encoder manifest is verified before any classifier tensors are
    loaded.  ``feature_inputs`` is supplied by the fold-native extraction
    coordinator; its absence is an actionable error rather than a legacy
    validation fallback.
    """
    manifest = training_config.cv_checkpoint_manifest
    if not manifest:
        raise ValueError("CV finetuning requires cv_checkpoint_manifest before feature extraction.")
    checkpoint_set = validate_cv_checkpoint_set(manifest, expected_manifest_sha256=training_config.cv_checkpoint_manifest_sha256)
    if model_config.classifier.classifier_type != "tabpfn":
        raise ValueError(f"CV finetuning supports only TabPFN; actual={model_config.classifier.classifier_type!r}.")
    if generate_data_only:
        return None, None, None
    effective_lmdb_dir = lmdb_dir or data_config.lmdb_dir or "data/lmdb_splits"
    if feature_inputs is None:
        if spectral_library is None and data_config.spectral_library_path is None:
            raise ValueError("CV finetune extraction requires spectral_library or data_config.spectral_library_path; neither was provided.")
        feature_inputs, excluded_outputs, excluded_metadata = _derive_cv_finetune_features(
            data_config=data_config, model_config=model_config, training_config=training_config,
            checkpoint_set=checkpoint_set,
            spectral_library=(spectral_library if spectral_library is not None else data_config.spectral_library_path),
            pubchem=pubchem, lmdb_dir=effective_lmdb_dir, device=device,
        )
    else:
        excluded_outputs, excluded_metadata = {}, None
    attempt_env_present = "EXPERIMENT_ATTEMPT_ID" in os.environ
    attempt_id = os.environ.get("EXPERIMENT_ATTEMPT_ID")
    if attempt_env_present and not attempt_id:
        raise ValueError("EXPERIMENT_ATTEMPT_ID is present but empty; seeded CV publication requires a non-empty attempt identifier.")
    if attempt_id is not None and os.environ.get("CUSTOM_LOG_DIR") and os.environ.get("CUSTOM_LOG_NAME"):
        # Seeded artifacts and the ownership marker must share the immutable
        # version directory adopted by the multiple-seed runner.  A configured
        # checkpoint_dir remains authoritative only for standalone CV runs.
        output_dir = Path(os.environ["CUSTOM_LOG_DIR"]) / os.environ["CUSTOM_LOG_NAME"] / "version_0"
    elif output_dir is None:
        if training_config.checkpoint_dir is not None:
            output_dir = training_config.checkpoint_dir
        elif os.environ.get("CUSTOM_LOG_DIR") and os.environ.get("CUSTOM_LOG_NAME"):
            output_dir = Path(os.environ["CUSTOM_LOG_DIR"]) / os.environ["CUSTOM_LOG_NAME"] / "version_0"
        else:
            raise ValueError("CV finetuning requires output_dir or training_config.checkpoint_dir for immutable model publication.")
    if isinstance(feature_inputs, Mapping):
        target_names = feature_inputs["target_names"]
        fit_config = CVFitConfig.from_config(model_config, training_config, target_names)
        features = feature_inputs["features"]
        if feature_inputs.get("stage1_feature_selection") is not None:
            fit_config = replace(fit_config, stage1_feature_selection=dict(feature_inputs["stage1_feature_selection"]))
    else:
        target_names = feature_inputs.target_names
        if not target_names:
            raise ValueError("CV fold-native training features must declare ordered target_names before TabPFN fitting.")
        fit_config = CVFitConfig.from_config(model_config, training_config, target_names)
        features = feature_inputs
    fidelity_target = None
    if model_config.classifier.ablation_ground_truth_embedding_fraction is not None:
        profiles = []
        for member in checkpoint_set.members:
            if member.cache_manifest_path is None:
                raise ValueError(f"CV fidelity target selection requires a validated cache profile for fold={member.fold_id}.")
            cache_payload = validate_cv_embedding_cache(member.cache_manifest_path, expected_checkpoint_sha256=member.checkpoint_sha256, expected_metadata_sha256=member.metadata_sha256)
            profiles.append(cache_payload["profile"])
        bound_selection = resolve_cv_feature_selection(profiles, model_config.classifier.embedding_source, model_config.classifier.cv_embedding_target)
        from .embedding_ablation import resolve_fidelity_target
        fidelity_target = resolve_fidelity_target(bound_selection["effective_target"], bound_selection["dimension"])
        supplied_selection = fit_config.stage1_feature_selection
        if not isinstance(supplied_selection, Mapping) or dict(supplied_selection) != bound_selection:
            raise ValueError(
                "CV active fidelity feature inputs must supply the complete selection bound to checkpoint profiles: "
                f"configured={supplied_selection!r}, bound={bound_selection!r}."
            )
        feature_matrix = np.asarray(features["X"] if isinstance(features, Mapping) else features.X)
        if feature_matrix.ndim != 2 or feature_matrix.shape[1] != fidelity_target.output_dim:
            raise ValueError(
                "CV active fidelity feature matrix width disagrees with the bound selected target: "
                f"target={fidelity_target.target_name!r}, expected_width={fidelity_target.output_dim}, "
                f"actual_shape={feature_matrix.shape!r}."
            )
        fit_config = replace(fit_config, stage1_feature_selection=bound_selection)
    # Bind the exact train-only feature content into the fitted identity.  The
    # report threshold is intentionally absent from this digest.
    feature_manifest_sha = _digest({
        "schema": "list-exclude-cv-training-features-v1",
        "X_shape": list(np.asarray(features["X"] if isinstance(features, Mapping) else features.X).shape),
        "X_dtype": str(np.asarray(features["X"] if isinstance(features, Mapping) else features.X).dtype),
        "X_sha256": hashlib.sha256(np.asarray(features["X"] if isinstance(features, Mapping) else features.X).tobytes()).hexdigest(),
        "y_sha256": hashlib.sha256(np.asarray(features["y"] if isinstance(features, Mapping) else features.y).tobytes()).hexdigest(),
        "possible_sha256": hashlib.sha256(np.asarray(features["possible_targets"] if isinstance(features, Mapping) else features.possible_targets).tobytes()).hexdigest(),
        "target_names": list(target_names),
        "aggregation_policy": OOF_MIX_POLICY,
        "mix_weight": fit_config.cv_encoder_mix_weight,
        "embedding_source": fit_config.embedding_source,
        "pooling_strategy": fit_config.pooling_strategy,
        "ablation_fraction": fit_config.ablation_fraction,
        "stage1_feature_selection": fit_config.stage1_feature_selection,
    })
    fit_config = replace(fit_config, training_feature_manifest_sha256=feature_manifest_sha)
    bundle = fit_cv_tabpfn(features, fit_config, output_dir=None, device=device)
    bundle.provenance = {
        "checkpoint_set_sha256": checkpoint_set.set_sha256,
        "checkpoint_manifest": str(checkpoint_set.manifest_path),
        "cv_folds": checkpoint_set.cv_folds,
        "split_manifest_id": checkpoint_set.split_manifest_id,
        "source_digest": checkpoint_set.source_digest,
        "splitting_seed": checkpoint_set.splitting_seed,
        "assignment_digest": checkpoint_set.assignment_digest,
        "exclusion_keys_digest": checkpoint_set.exclusion_keys_digest,
        "stage1_feature_selection": fit_config.stage1_feature_selection,
    }
    model_manifest = None
    if attempt_id is None:
        model_manifest = bundle.save(output_dir)
    else:
        fit_payload = {
            "schema": "list-exclude-cv-tabpfn-fit-v1",
            "output_mode": fit_config.output_mode,
            "target_names": list(target_names),
            "fit_config": fit_config.as_dict(),
            "provenance": dict(bundle.provenance or {}),
            "model_persistence": "disabled",
        }
        fit_payload["fit_identity"] = _digest(fit_payload)
        _atomic_json(Path(output_dir) / "cv_fit_manifest.json", fit_payload)
    from ..data.mol_annotation import annotation_column_name
    ablation_col = annotation_column_name(fidelity_target.target_name) if fidelity_target is not None else None
    if excluded_outputs and excluded_metadata is not None:
        raw_test = {}
        for fold, frame in excluded_outputs.items():
            vector_columns = [name for name in frame.columns if name != "spectrum_id"]
            if len(vector_columns) != 1:
                raise ValueError(f"Excluded CV feature cache must contain one resolved vector column: fold={fold}, columns={frame.columns!r}.")
            source_column = vector_columns[0]
            raw_test[fold] = frame.select(["spectrum_id", source_column]).rename({source_column: "feature"})
        if ablation_col is not None and ablation_col not in excluded_metadata.columns:
            raise ValueError(f"CV excluded embedding-fidelity requires truth annotation {ablation_col!r}; available={excluded_metadata.columns!r}.")
        test_features = assemble_cv_inference_features(raw_test, molecule_key="mol_label" if "mol_label" in excluded_metadata.columns else None, metadata=excluded_metadata, pooling=model_config.classifier.pooling_strategy, ablation_target_column=ablation_col, ablation_fraction=model_config.classifier.ablation_ground_truth_embedding_fraction, ablation_expected_dim=fidelity_target.output_dim if fidelity_target is not None else None)
        test_matrix = np.asarray(test_features["feature"].to_list(), dtype=np.float32)
        test_count = len(target_names)
        test_key = "mol_label" if "mol_label" in test_features.columns else "spectrum_id"
        if "possible_targets" not in excluded_metadata.columns:
            if test_features.height:
                raise ValueError(f"Excluded CV scoring requires aligned possible_targets; metadata columns={excluded_metadata.columns!r}, feature_rows={test_features.height}.")
            test_possible = np.empty((0, test_count), dtype=np.float32)
        else:
            possible_source = excluded_metadata.select([test_key, "possible_targets"])
            if test_key == "mol_label":
                possible_source = possible_source.group_by(test_key).agg(pl.col("possible_targets").first())
            else:
                possible_source = possible_source.unique(test_key)
            possible_map = {row[test_key]: row["possible_targets"] for row in possible_source.iter_rows(named=True)}
            missing_possible = [key for key in test_features[test_key].to_list() if key not in possible_map]
            if missing_possible:
                raise ValueError(f"Excluded CV feasibility mask is missing feature keys={missing_possible[:10]!r}; missing_count={len(missing_possible)}.")
            test_possible = np.asarray([possible_map[key] for key in test_features[test_key].to_list()], dtype=np.float32)
            if test_possible.shape != (test_features.height, test_count):
                raise ValueError(f"Excluded CV feasibility mask alignment mismatch: expected={(test_features.height, test_count)}, actual={test_possible.shape}.")
        if test_features.height:
            test_scores = predict_cv_tabpfn_probabilities(bundle, {"X": test_matrix, "y": np.zeros((len(test_matrix), test_count), dtype=np.float32), "possible_targets": test_possible})
        else:
            test_scores = np.empty((0, test_count), dtype=np.float32)
        evaluation = Path(output_dir) / "evaluation"
        evaluation.mkdir(parents=True, exist_ok=True)
        probability_frame = test_features.select([column for column in ("spectrum_id", "mol_label") if column in test_features.columns])
        # Attach labels and feasibility only after feature construction.  The
        # possible_* columns are validity masks, never ground-truth labels.
        from ..data.mol_annotation import annotation_column_name
        ann_col = annotation_column_name(training_config.train_annotation)
        test_key = "mol_label" if "mol_label" in probability_frame.columns else "spectrum_id"
        if test_key in excluded_metadata.columns and ann_col in excluded_metadata.columns:
            label_source = excluded_metadata.select([test_key, ann_col] + (["possible_targets"] if "possible_targets" in excluded_metadata.columns else [])).group_by(test_key).agg([pl.col(ann_col).first()] + ([pl.col("possible_targets").first()] if "possible_targets" in excluded_metadata.columns else []))
            label_map = {row[test_key]: row[ann_col] for row in label_source.iter_rows(named=True)}
            possible_map = {row[test_key]: row["possible_targets"] for row in label_source.iter_rows(named=True)} if "possible_targets" in label_source.columns else {}
            probability_frame = probability_frame.with_columns(pl.Series(ann_col, [label_map.get(key) for key in probability_frame[test_key].to_list()]))
            if possible_map:
                probability_frame = probability_frame.with_columns(pl.Series("possible_targets", [possible_map.get(key) for key in probability_frame[test_key].to_list()]))
        for idx, name in enumerate(target_names):
            probability_frame = probability_frame.with_columns(pl.Series(f"score_{name}", test_scores[:, idx], dtype=pl.Float32))
            if ann_col in probability_frame.columns:
                probability_frame = probability_frame.with_columns(pl.col(ann_col).list.get(idx).alias(f"label_{name}"))
            if "possible_targets" in probability_frame.columns:
                probability_frame = probability_frame.with_columns(pl.col("possible_targets").list.get(idx).cast(pl.Boolean).alias(f"possible_{name}"))
        probability_frame = probability_frame.drop([column for column in (ann_col, "possible_targets") if column in probability_frame.columns])
        probability_path = evaluation / "probabilities.parquet"
        probability_frame.write_parquet(probability_path)
        from .cv_reporting import publish_cv_report
        publish_cv_report(probabilities_path=probability_path, output_dir=Path(output_dir) / "reports" / f"threshold_{float(training_config.positive_threshold):g}", threshold=float(training_config.positive_threshold), target_names=target_names)
        if attempt_id is None:
            prediction_manifest = {"schema": "list-exclude-cv-predictions-v1", "model_manifest": str(model_manifest), "aggregation_policy": "all_encoder_spectrum_mean_v1", "probabilities": "probabilities.parquet", "target_names": target_names, "labels": True, "feasibility": "possible_*"}
        else:
            prediction_manifest = {
                "schema": "list-exclude-cv-predictions-v2",
                "complete": True,
                "fit_manifest": "../cv_fit_manifest.json",
                "fit_identity": fit_payload["fit_identity"],
                "aggregation_policy": "all_encoder_spectrum_mean_v1",
                "probabilities": "probabilities.parquet",
                "probabilities_sha256": sha256_file(probability_path),
                "target_names": list(target_names),
                "labels": True,
                "feasibility": "possible_*",
            }
        _atomic_json(evaluation / "predictions.manifest.json", prediction_manifest)
    # Artifacts above and this ownership marker belong to one immutable version.
    if attempt_id is not None:
        version_dir = Path(output_dir)
        version_dir.mkdir(parents=True, exist_ok=True)
        marker = {
            "attempt_id": attempt_id,
            "phase": os.environ.get("EXPERIMENT_PHASE"),
            "phase_digest": os.environ.get("EXPERIMENT_PHASE_DIGEST"),
            "semantic_identity": os.environ.get("EXPERIMENT_SEMANTIC_IDENTITY"),
            "seed": int(training_config.random_seed),
        }
        _atomic_json(version_dir / "experiment_attempt.json", marker)
    return None, bundle, None


def publish_cv_checkpoint_set(output_dir: str | Path, members: Sequence[Mapping[str, Any]], *, cv_folds: int, split_manifest_id: str, assignment_digest: str, exclusion_keys_digest: str, splitting_seed: int | None = None, source_digest: str | None = None) -> Path:
    """Publish and immediately validate a complete checkpoint set."""
    if len(members) != cv_folds:
        raise ValueError(f"Cannot publish CV checkpoint set: expected {cv_folds} members, actual={len(members)}.")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    normalized = [dict(member) for member in members]
    for member in normalized:
        metadata_path = Path(member["metadata_path"])
        if not metadata_path.is_absolute():
            metadata_path = root / metadata_path
        metadata = json.loads(metadata_path.read_text())
        splitting_seed = metadata["splitting_seed"] if splitting_seed is None else splitting_seed
        source_digest = metadata["source_digest"] if source_digest is None else source_digest
        for field in ("heldout_key_digest", "complement_key_digest"):
            if field not in member:
                member[field] = metadata[field]
    if splitting_seed is None or source_digest is None:
        raise ValueError("CV checkpoint publication requires splitting_seed and source_digest bound to member metadata.")
    payload = {"schema": "list-exclude-cv-checkpoints-v2", "native_schema": CV_NATIVE_SCHEMA, "cv_folds": cv_folds, "splitting_seed": int(splitting_seed), "source_digest": source_digest, "split_manifest_id": split_manifest_id, "assignment_digest": assignment_digest, "exclusion_keys_digest": exclusion_keys_digest, "folds": normalized}
    _atomic_json(root / "cv_checkpoints.json", payload)
    validate_cv_checkpoint_set(root / "cv_checkpoints.json", expected_folds=cv_folds, expected_split_manifest_id=split_manifest_id, expected_assignment_digest=assignment_digest, expected_exclusion_keys_digest=exclusion_keys_digest, expected_splitting_seed=int(splitting_seed), expected_source_digest=source_digest)
    return root / "cv_checkpoints.json"


__all__ = ["CVFitConfig", "CVTabPFNBundle", "fit_cv_tabpfn", "predict_cv_tabpfn_probabilities", "train_cv_pretraining", "publish_cv_checkpoint_set"]
