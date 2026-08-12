"""Reverse ablation: ground-truth molecular embeddings to class predictions.

This module deliberately never constructs an encoder or reads a checkpoint.
Production split/target cache preparation is delegated to the existing token
DataModule; only its published target parquets are used as model input.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, cast

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from ..configs import ReverseAblationConfig
from ..threshold_calibration import calibrate_threshold
from ..data.mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES, annotation_column_name
from ..data.run_dir_manager import resolve_requested_split_dir, select_or_create_run_dir


_SPLITS = ("train", "val", "test")


def _array_equal(left: Any, right: Any) -> bool:
    """Compare scalar/list/array Polars values without dtype-sensitive surprises."""
    return np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True)


def _validate_unique_ids(frame: pl.DataFrame, split: str, source: str) -> None:
    if "spectrum_id" not in frame.columns or "mol_label" not in frame.columns:
        raise ValueError(
            f"Reverse-ablation {source} target for split={split!r} must contain "
            f"spectrum_id and mol_label; columns={frame.columns}."
        )
    duplicate = frame.group_by("spectrum_id").len().filter(pl.col("len") > 1)
    if duplicate.height:
        raise ValueError(
            f"Reverse-ablation {source} target has duplicate spectrum_id values in "
            f"split={split!r}; count={duplicate.height}, sample="
            f"{duplicate.head(5).to_dicts()}. Exact target joins require unique IDs."
        )


def _deduplicate_rows(
    frame: pl.DataFrame,
    *,
    split: str,
    embedding_column: str,
    class_column: str,
    mask_column: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reduce target rows by molecule, requiring identical duplicate annotations."""
    required = ["mol_label", embedding_column, class_column, mask_column]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Reverse-ablation target split={split!r} is missing required columns "
            f"{missing}; available={frame.columns}."
        )
    if frame.height == 0:
        raise ValueError(f"Reverse-ablation target split={split!r} is empty.")
    rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for mol_label, group in frame.group_by("mol_label", maintain_order=True):
        label = int(mol_label[0])
        values = group.select([embedding_column, class_column, mask_column]).iter_rows()
        first = next(values)
        if any(value is None for value in first):
            raise ValueError(
                f"Reverse-ablation target split={split!r} has null embedding, "
                f"class annotation, or mask for mol_label={label}; targets must be complete."
            )
        embedding, classes, mask = (np.asarray(first[0]), np.asarray(first[1]), np.asarray(first[2]))
        for duplicate in values:
            if any(value is None for value in duplicate):
                raise ValueError(
                    f"Reverse-ablation target split={split!r} has a null duplicate "
                    f"annotation for mol_label={label}; targets must be complete."
                )
            if not (_array_equal(embedding, duplicate[0]) and _array_equal(classes, duplicate[1]) and _array_equal(mask, duplicate[2])):
                raise ValueError(
                    f"Reverse-ablation duplicate mol_label={label} has disagreeing "
                    f"target rows in split={split!r}; every spectrum row for a "
                    f"molecule must agree on embedding, class annotation, and mask."
                )
        rows.append((label, embedding.astype(np.float32), classes.astype(np.float32), mask.astype(np.float32)))
    rows.sort(key=lambda row: row[0])
    labels = np.asarray([row[0] for row in rows], dtype=np.int64)
    X = np.stack([row[1] for row in rows]).astype(np.float32)
    y = np.stack([row[2] for row in rows]).astype(np.float32)
    possible = np.stack([row[3] for row in rows]).astype(np.float32)
    return X, y, possible, labels


def _exact_join_targets(
    class_frame: pl.DataFrame,
    embedding_frame: pl.DataFrame,
    *,
    split: str,
    embedding_column: str,
    class_column: str,
) -> pl.DataFrame:
    """Join class/mask and embedding targets on the exact spectrum identity."""
    _validate_unique_ids(class_frame, split, "class")
    _validate_unique_ids(embedding_frame, split, "embedding")
    class_keys = class_frame.select(["spectrum_id", "mol_label"])
    embed_keys = embedding_frame.select(["spectrum_id", "mol_label"])
    if class_keys.height != embed_keys.height or class_keys.join(embed_keys, on=["spectrum_id", "mol_label"], how="inner").height != class_keys.height:
        raise ValueError(
            f"Reverse-ablation target join is not exact for split={split!r}: "
            f"class_rows={class_keys.height}, embedding_rows={embed_keys.height}. "
            "Spectrum IDs and mol_labels must match one-for-one."
        )
    mismatched = class_frame.join(embedding_frame, on="spectrum_id", suffix="_embedding").filter(
        pl.col("mol_label") != pl.col("mol_label_embedding")
    )
    if mismatched.height:
        raise ValueError(
            f"Reverse-ablation target join found {mismatched.height} mol_label mismatches "
            f"in split={split!r}; sample={mismatched.head(5).to_dicts()}."
        )
    return class_frame.join(
        embedding_frame.select(["spectrum_id", embedding_column]), on="spectrum_id", how="inner"
    )


def build_reverse_ablation_arrays(
    class_targets: dict[str, pl.DataFrame],
    embedding_targets: dict[str, pl.DataFrame],
    *,
    target_names: list[str],
    embedding_annotation: str = "chemberta-v3",
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, None]]:
    """Build molecule-level arrays from two published target-parquet families."""
    if embedding_annotation not in EMBEDDING_DIMS:
        raise ValueError(f"Unknown reverse-ablation embedding annotation {embedding_annotation!r}.")
    unknown = [name for name in target_names if name not in FLAT_CLASSES]
    if unknown:
        raise ValueError(f"Reverse-ablation target_classes are unknown: {unknown}; known={FLAT_CLASSES}.")
    class_column = annotation_column_name("all_classes")
    mask_column = "possible_targets"
    embedding_column = annotation_column_name(embedding_annotation)
    indices = [FLAT_CLASSES.index(name) for name in target_names]
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    seen: dict[int, str] = {}
    for split in _SPLITS:
        if split not in class_targets or split not in embedding_targets:
            raise ValueError(f"Reverse-ablation target inputs must contain split={split!r}.")
        joined = _exact_join_targets(
            class_targets[split], embedding_targets[split], split=split,
            embedding_column=embedding_column, class_column=class_column,
        )
        X, y_full, possible_full, ids = _deduplicate_rows(
            joined, split=split, embedding_column=embedding_column,
            class_column=class_column, mask_column=mask_column,
        )
        expected_dim = EMBEDDING_DIMS[embedding_annotation]
        if X.ndim != 2 or X.shape[1] != expected_dim:
            raise ValueError(
                f"Reverse-ablation embedding dimension mismatch in split={split!r}: "
                f"expected ({X.shape[0]}, {expected_dim}), got {X.shape}."
            )
        nonfinite = ~np.isfinite(X)
        if nonfinite.any():
            offending_rows = np.flatnonzero(nonfinite.any(axis=1))
            first_row = int(offending_rows[0])
            offending_values = X[first_row, nonfinite[first_row]].tolist()
            offending_labels = ids[offending_rows].tolist()
            raise ValueError(
                "Reverse-ablation embedding contains non-finite values: "
                f"split={split!r}, mol_label={int(ids[first_row])}, "
                f"embedding_annotation={embedding_annotation!r}, "
                f"embedding_column={embedding_column!r} (published embedding target parquet), "
                f"offending_values={offending_values!r}, offending_count={int(nonfinite.sum())}, "
                f"affected_mol_labels={offending_labels!r}."
            )
        if y_full.ndim != 2 or y_full.shape[1] != len(FLAT_CLASSES) or possible_full.shape != y_full.shape:
            raise ValueError(
                f"Reverse-ablation class/mask dimensions mismatch in split={split!r}: "
                f"labels={y_full.shape}, masks={possible_full.shape}, expected classes={len(FLAT_CLASSES)}."
            )
        y, possible = y_full[:, indices], possible_full[:, indices]
        for label in ids.tolist():
            if label in seen:
                raise ValueError(
                    f"Reverse-ablation split isolation failed: mol_label={label} appears in "
                    f"both {seen[label]!r} and {split!r}."
                )
            seen[label] = split
        # Both identifier slots are molecule IDs: reverse ablation has no
        # spectrum-level prediction output, and all evaluation is molecular.
        result[split] = (X, y, possible, ids, ids.copy())
    return result


def _target_is_valid(path: Path, required_columns: list[str]) -> bool:
    if not path.is_file():
        return False
    try:
        schema = pl.scan_parquet(str(path)).collect_schema().names()
        if any(column not in schema for column in required_columns):
            return False
        return pl.scan_parquet(str(path)).select(pl.len()).collect().item() > 0
    except (OSError, ValueError, pl.exceptions.PolarsError):
        return False


def prepare_reverse_ablation_targets(
    config: ReverseAblationConfig,
    *,
    datamodule_factory: Callable[..., Any] | None = None,
) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame], dict[str, Any]]:
    """Reuse or generate class and embedding target parquets on the canonical split."""
    data_cfg = config.data_config
    spectral_value = data_cfg.spectral_library_path
    lmdb_value = data_cfg.lmdb_dir
    if spectral_value is None or lmdb_value is None:
        raise ValueError(
            "Reverse-ablation requires non-null spectral_library_path and lmdb_dir; "
            f"spectral_library_path={spectral_value!r}, lmdb_dir={lmdb_value!r}."
        )
    spectral = Path(spectral_value)
    base_lmdb = Path(lmdb_value)
    split_dir = resolve_requested_split_dir(base_lmdb, data_cfg, spectral)
    class_dir = select_or_create_run_dir(base_lmdb, data_cfg, spectral, "all_classes")["lmdb_dir"]
    embedding_dir = select_or_create_run_dir(base_lmdb, data_cfg, spectral, config.embedding_annotation)["lmdb_dir"]
    factory = datamodule_factory
    if factory is None:
        from ..data.lightning_spectral_datamodule import SpectralLightningDataModule
        factory = SpectralLightningDataModule

    required_class = ["spectrum_id", "mol_label", annotation_column_name("all_classes"), "possible_targets"]
    required_embedding = ["spectrum_id", "mol_label", annotation_column_name(config.embedding_annotation)]
    dirs = ((class_dir, ["all_classes"], required_class), (embedding_dir, [config.embedding_annotation], required_embedding))
    for target_dir, annotations, required in dirs:
        target_cfg = copy.deepcopy(data_cfg)
        target_cfg.annotations_to_generate = cast(Any, list(annotations))
        dm = factory(
            spectral_library_path=spectral,
            pubchem_path=None,
            data_config=target_cfg,
            mask_logic="none",
            test_fraction=data_cfg.test_fraction,
            val_fraction=data_cfg.val_fraction,
            batch_size=config.training_config.batch_size,
            lmdb_dir=str(base_lmdb),
            train_annotation=annotations[0],
            target_classes=config.training_config.target_classes,
        )
        # Existing production validation and atomic target publication are
        # owned by TokenDataEngine.prepare_data; it validates and reuses a
        # complete target parquet, or generates/publicizes it when absent.
        dm.prepare_data()
        for split in _SPLITS:
            if not _target_is_valid(target_dir / f"{split}.parquet", required):
                raise RuntimeError(
                    f"Reverse-ablation target preparation returned an invalid {target_dir / f'{split}.parquet'}; "
                    f"required_columns={required}."
                )
    class_targets = {split: pl.read_parquet(class_dir / f"{split}.parquet") for split in _SPLITS}
    embedding_targets = {split: pl.read_parquet(embedding_dir / f"{split}.parquet") for split in _SPLITS}
    provenance: dict[str, Any] = {
        "resolved_split_dir": str(split_dir.resolve()),
        # Reverse predictions are molecule-level (mol_label), so analysis
        # needs the canonical split annotations to recover base_inchikey.
        "annotation_paths": [str(split_dir.resolve())],
        "class_target_dir": str(Path(class_dir).resolve()),
        "embedding_target_dir": str(Path(embedding_dir).resolve()),
        "embedding_annotation": config.embedding_annotation,
        "feature_source": config.feature_source,
        "feature_columns": [annotation_column_name(config.embedding_annotation)],
        "forbidden_features": ["spectrum_tokens", "encoder_checkpoint", "head_checkpoint", "predicted_values", "spectral_metadata"],
        "target_parquet_splits": {split: {"class": str(class_dir / f"{split}.parquet"), "embedding": str(embedding_dir / f"{split}.parquet")} for split in _SPLITS},
        "split_config": {
            "splitting_method": data_cfg.splitting_method,
            "splitting_seed": data_cfg.splitting_seed,
            "test_fraction": data_cfg.test_fraction,
            "val_fraction": data_cfg.val_fraction,
        },
        "base_split_parquets": {split: str(split_dir / f"{split}_base.parquet") for split in _SPLITS},
    }
    manifest = split_dir / "split_manifest.json"
    if manifest.is_file():
        provenance["split_manifest"] = json.loads(manifest.read_text())
    return class_targets, embedding_targets, provenance


def _metric(y: np.ndarray, probs: np.ndarray, mask: np.ndarray, threshold: float) -> dict[str, Any]:
    from ..common_tabpfn import independent_binary_metrics
    return independent_binary_metrics(y, probs, mask.astype(bool), threshold)


def _run_mlp(
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, None]],
    config: ReverseAblationConfig,
    output_dir: Path,
) -> dict[str, Any]:
    from ..model.classifier_backends import MLPClassifierBackend
    target_names = config.training_config.target_classes
    if target_names is None:
        raise ValueError("Reverse-ablation requires non-null target_classes.")
    X_train, y_train, mask_train, _, _ = arrays["train"]
    X_val, y_val, mask_val, _, _ = arrays["val"]
    backend = MLPClassifierBackend(X_train.shape[1], len(target_names), config.classifier.mlp_head)
    optimizer = torch.optim.Adam(backend.parameters(), lr=config.training_config.lr, weight_decay=config.training_config.weight_decay)
    generator = torch.Generator().manual_seed(config.training_config.random_seed)
    best_state, best_score = None, -float("inf")
    for _epoch in range(config.training_config.epochs):
        backend.train()
        order = torch.randperm(len(X_train), generator=generator)
        for batch in order.split(config.training_config.batch_size):
            logits = backend(torch.from_numpy(X_train[batch.numpy()]).float())
            labels = torch.from_numpy(y_train[batch.numpy()]).float()
            valid = torch.from_numpy(mask_train[batch.numpy()]).float()
            denom = valid.sum().clamp_min(1.0)
            loss = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * valid).sum() / denom
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        backend.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(backend(torch.from_numpy(X_val).float())).numpy()
        val_metrics = [_metric(y_val[:, i], val_probs[:, i], mask_val[:, i], config.training_config.positive_threshold) for i in range(len(target_names))]
        scores = [m["f1"] for m in val_metrics if m.get("f1") is not None]
        score = float(np.mean(scores)) if scores else -float("inf")
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(backend.state_dict())
    if best_state is None:
        raise RuntimeError("Reverse-ablation MLP did not produce a train/val checkpoint.")
    backend.load_state_dict(best_state)
    split_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    predictions: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in target_names}
    for split in _SPLITS:
        X, y, mask, ids, _ = arrays[split]
        with torch.no_grad():
            probs = torch.sigmoid(backend(torch.from_numpy(X).float())).numpy()
        split_metrics[split] = {}
        for i, name in enumerate(target_names):
            metrics = _metric(y[:, i], probs[:, i], mask[:, i], config.training_config.positive_threshold)
            split_metrics[split][name] = metrics
            predictions[name][split] = {"ids": ids.copy(), "probs": probs[:, i], "preds": (probs[:, i] >= config.training_config.positive_threshold).astype(np.int8), "labels": y[:, i].astype(np.int8), "in_bounds": mask[:, i].astype(bool)}
    validation_labels = np.concatenate([predictions[name]["val"]["labels"] for name in target_names])
    validation_probs = np.concatenate([predictions[name]["val"]["probs"] for name in target_names])
    validation_masks = np.concatenate([predictions[name]["val"]["in_bounds"] for name in target_names])
    validation_class_ids = np.concatenate([
        np.full(len(predictions[name]["val"]["labels"]), name, dtype=object)
        for name in target_names
    ])
    beta = float(config.training_config.fbeta_beta)
    if beta != 1.0:
        raise ValueError(f"Reverse-ablation requires the project F1 objective (beta=1.0), got fbeta_beta={beta!r}.")
    calibration = calibrate_threshold(
        validation_labels, validation_probs, validation_masks,
        beta=1.0, class_ids=validation_class_ids,
    )
    threshold = float(calibration["threshold"])
    calibration.update({"policy_id": "validation_macro_f1_v1", "source": "reverse-ablation validation probabilities", "scope": "global"})
    output_dir.mkdir(parents=True, exist_ok=True)
    for class_name, class_predictions in predictions.items():
        for split, item in class_predictions.items():
            item["preds"] = (item["probs"] >= threshold).astype(np.int8)
            split_metrics[split][class_name] = _metric(
                item["labels"], item["probs"], item["in_bounds"], threshold
            )
    (output_dir / "threshold_calibration.json").write_text(json.dumps(calibration, indent=2))
    backend.save(output_dir / "mlp_classifier.pt")
    from ..training.trainer import _save_non_mlp_predictions, _write_canonical_mlp_metrics
    _save_non_mlp_predictions(predictions, target_names, {s: arrays[s][3] for s in _SPLITS}, output_dir / "predictions.parquet", id_col_name="mol_label")
    _write_canonical_mlp_metrics(output_dir, split_metrics)
    return {"per_class_metrics": split_metrics, "predictions": predictions, "best_val_macro_f1": best_score}


def run_reverse_ablation(config: ReverseAblationConfig) -> dict[str, Any]:
    """Prepare canonical targets, fit the selected backend, and publish results.

    When invoked by the multi-seed runner, use the same CSVLogger versioned
    directory and attempt marker contract as the normal training stages. A
    standalone invocation retains the configured ``output_dir``.
    """
    output_dir = Path(config.output_dir)
    if os.environ.get("EXPERIMENT_ATTEMPT_ID"):
        from .trainer import _create_csv_logger, _write_experiment_attempt_marker
        save_dir = os.environ["CUSTOM_LOG_DIR"]
        log_name = os.environ["CUSTOM_LOG_NAME"]
        logger = _create_csv_logger(save_dir=save_dir, log_name=log_name)
        output_dir = Path(logger.log_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_experiment_attempt_marker(output_dir, config.training_config)
    class_targets, embedding_targets, provenance = prepare_reverse_ablation_targets(config)
    target_names = config.training_config.target_classes
    if target_names is None:
        raise ValueError("Reverse-ablation requires non-null target_classes.")
    arrays = build_reverse_ablation_arrays(
        class_targets, embedding_targets,
        target_names=target_names,
        embedding_annotation=config.embedding_annotation,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = dict(provenance)
    provenance["reverse_ablation"] = True
    provenance["feature_source"] = config.feature_source
    provenance["classifier_type"] = config.classifier.classifier_type
    (output_dir / "reverse_ablation_provenance.json").write_text(json.dumps(provenance, indent=2, default=str))
    if config.classifier.classifier_type == "mlp":
        result = _run_mlp(arrays, config, output_dir)
    else:
        from ..training.trainer import _train_non_mlp_classifier
        classifier_input_dim = arrays["train"][0].shape[1]
        proxy = SimpleNamespace(
            config=SimpleNamespace(classifier=config.classifier),
            classifier_input_dim=classifier_input_dim,
        )
        result = _train_non_mlp_classifier(
            model=proxy, datamodule=None, training_cfg=config.training_config,
            target_names=target_names, ckpt_dir=output_dir,
            device="cuda" if torch.cuda.is_available() else "cpu", embedding_results=arrays,
            force_molecule_ids=True,
        )
    return {"provenance": provenance, "arrays": arrays, "result": result}
