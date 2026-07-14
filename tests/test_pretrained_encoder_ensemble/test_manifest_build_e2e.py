"""
Phase 1D — End-to-end manifest build test.

Invokes the real module CLI from the repository CWD against a complete
explicit-mapping fixture whose YAML lives in a different temporary directory.
Validates the full output layout, digest chain, and strict reader round-trips.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import polars as pl
import pytest

from src.training.pretrained_encoder_ensemble_manifests import (
    deserialize_parent_manifest,
    deserialize_fold_manifest,
    deserialize_child_manifest,
    deserialize_annotation_lock_manifest,
    _sha256_of_file,
    _content_sha256,
    _sha256_of_int_list,
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION_FOLD,
    MANIFEST_SCHEMA_VERSION_CHILD,
    MANIFEST_SCHEMA_VERSION_LOCK,
)
from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
)


# =========================================================================
# Fixtures
# =========================================================================


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")


def _write_parquet(path: Path, data: Dict[str, List]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(data).write_parquet(path)


def _write_yaml(path: Path, data: Any) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(data, default_flow_style=False))


@pytest.fixture
def e2e_fixtures() -> Dict[str, Any]:
    """Create a complete hermetic fixture set for the end-to-end test.

    Returns a dict with paths to all generated files and their checksums.
    """
    base = Path(tempfile.mkdtemp())
    work = base / "workdir"
    work.mkdir()

    # ── Target schema ──
    classes = ["class_A", "class_B", "class_C"]
    schema_path = work / "targets" / "schema.json"
    _write_json(schema_path, classes)
    schema_hash = _sha256_of_file(schema_path)
    schema_sha_str = schema_hash

    # ── Annotation data (30 rows) ──
    n_ann = 30
    rng = np.random.RandomState(42)
    ann_data: Dict[str, Any] = {"annot_id": list(range(1000, 1000 + n_ann))}
    for cls in classes:
        ann_data[cls] = rng.binomial(1, 0.4, size=n_ann).tolist()
    ann_data_path = work / "annotations" / "data.parquet"
    _write_parquet(ann_data_path, ann_data)
    ann_data_sha = _sha256_of_file(ann_data_path)

    # ── Explicit ID mapping (30 entries: canonical 0..29 → annotation 1000..1029) ──
    mapping_data = {
        "canonical_id": list(range(n_ann)),
        "annotation_id": list(range(1000, 1000 + n_ann)),
    }
    mapping_path = work / "mappings" / "id_map.parquet"
    _write_parquet(mapping_path, mapping_data)
    mapping_sha = _sha256_of_file(mapping_path)

    # ── Annotation manifest ──
    # Use relative paths that resolve correctly from manifest parent dir (work/ann/)
    ann_manifest = {
        "annotation_data_path": "../annotations/data.parquet",
        "annotation_data_sha256": ann_data_sha,
        "annotation_id_column": "annot_id",
        "target_schema_hash": schema_sha_str,
        "true_representation": 1,
        "false_representation": 0,
        "target_columns": classes,
        "id_mapping": {
            "path": "../mappings/id_map.parquet",
            "sha256": mapping_sha,
        },
    }
    ann_manifest_path = work / "ann" / "manifest.json"
    _write_json(ann_manifest_path, ann_manifest)
    ann_manifest_sha = _sha256_of_file(ann_manifest_path)

    # ── Split manifest (train=0..19, val=20..24, test=25..29) ──
    split_manifest = {
        "train_ids": list(range(0, 20)),
        "validation_ids": list(range(20, 25)),
        "test_ids": list(range(25, 30)),
    }
    split_manifest_path = work / "splits" / "source_split.json"
    _write_json(split_manifest_path, split_manifest)
    split_sha = _sha256_of_file(split_manifest_path)

    # ── Three raw source Parquet files (with spectrum_id column) ──
    raw_sources = {}
    for label in ("pretrain", "head_pretrain", "finetune"):
        src_data = {"spectrum_id": list(range(n_ann))}
        src_path = work / "sources" / f"{label}.parquet"
        _write_parquet(src_path, src_data)
        src_sha = _sha256_of_file(src_path)

        # Source manifest (relative path resolving from source_manifests parent)
        src_manifest = {
            "source_path": f"../sources/{label}.parquet",
            "source_sha256": src_sha,
            "id_column": "spectrum_id",
        }
        src_manifest_path = work / "source_manifests" / f"{label}_manifest.json"
        _write_json(src_manifest_path, src_manifest)
        src_manifest_sha = _sha256_of_file(src_manifest_path)

        raw_sources[label] = {
            "data_path": src_path,
            "data_sha": src_sha,
            "manifest_path": src_manifest_path,
            "manifest_sha": src_manifest_sha,
        }

    # ── Stage config files (placeholder YAMLs) ──
    configs_dir = work / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    for label in ("pretrain", "head_pretrain", "finetune"):
        cfg_path = configs_dir / f"{label}.yaml"
        cfg_path.write_text(f"stage: {label}\n")

    # ── Ensemble config YAML (uses relative paths, placed in a subdirectory) ──
    config_dir = work / "ensemble_configs"
    config_dir.mkdir()
    config_yaml_path = config_dir / "ensemble.yaml"

    cv_block = {
        "source_split_manifest_path": "../splits/source_split.json",
        "pretrain_config_path": "../configs/pretrain.yaml",
        "pretrain_source_manifest_path": "../source_manifests/pretrain_manifest.json",
        "head_pretrain_config_path": "../configs/head_pretrain.yaml",
        "head_pretrain_source_manifest_path": "../source_manifests/head_pretrain_manifest.json",
        "finetune_config_path": "../configs/finetune.yaml",
        "finetune_source_manifest_path": "../source_manifests/finetune_manifest.json",
        "k_folds": 3,
        "outer_splitting_method": "multilabel_stratified",
        "outer_seed": 0,
        "inner_splitting_method": "multilabel_stratified",
        "inner_validation_fraction": 0.2,
        "inner_seed": 0,
    }

    config_yaml = {
        "pretrained_encoder_ensemble_config": {
            "stage": "pretrained_encoder_ensemble",
            "mode": "full_cross_validation",
            "output_dir": "../output/run_e2e",
            "target_schema_path": "../targets/schema.json",
            "annotation_label_source": {
                "manifest_path": "../ann/manifest.json",
                "manifest_sha256": ann_manifest_sha,
            },
            "finetuned_positive_threshold": 0.5,
            "tabpfn_positive_threshold": 0.5,
            "tabpfn": {
                "max_context_size": 10000,
                "min_examples_per_target": 1,
                "n_estimators": 2,
                "kv_cache": True,
            },
            "full_cross_validation": cv_block,
        }
    }
    _write_yaml(config_yaml_path, config_yaml)

    return {
        "base_dir": base,
        "work_dir": work,
        "config_yaml_path": config_yaml_path,
        "output_dir": work / "output" / "run_e2e",
        "classes": classes,
        "schema_hash": schema_sha_str,
        "split_sha": split_sha,
        "raw_sources": raw_sources,
        "ann_manifest_sha": ann_manifest_sha,
        "ann_data_sha": ann_data_sha,
        "mapping_sha": mapping_sha,
        "n_ann": n_ann,
        "n_classes": len(classes),
        "k_folds": 3,
        "eligible_ids": list(range(0, 25)),  # train + val
        "test_ids": list(range(25, 30)),
    }


# =========================================================================
# End-to-end test
# =========================================================================


def test_e2e_manifest_build(e2e_fixtures):
    """Run the real CLI from the repository CWD with the fixture config,
    then validate the full output layout and digest chain."""
    fx = e2e_fixtures

    # Run the module CLI
    result = subprocess.run(
        [sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests",
         "--config", str(fx["config_yaml_path"])],
        capture_output=True, text=True, timeout=60,
        cwd=Path(__file__).parents[2],  # repository root
    )
    if result.returncode != 0:
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
    assert result.returncode == 0, f"CLI failed: {result.stderr}"

    output_dir = fx["output_dir"]
    assert output_dir.exists(), f"Output dir {output_dir} not created"

    # ── Validate output layout ──
    manifests_dir = output_dir / "manifests"
    folds_dir = output_dir / "folds"
    assert manifests_dir.exists()
    assert folds_dir.exists()

    parent_path = manifests_dir / "parent_manifest.json"
    lock_path = manifests_dir / "annotation_label_source.lock.json"
    assert parent_path.exists()
    assert lock_path.exists()

    # There should be k_folds fold directories
    fold_dirs = sorted([d for d in folds_dir.iterdir() if d.is_dir()])
    assert len(fold_dirs) == fx["k_folds"]

    # ── Validate parent manifest ──
    parent = deserialize_parent_manifest(parent_path)
    assert parent.schema_version == MANIFEST_SCHEMA_VERSION
    assert parent.k_folds == fx["k_folds"]
    assert len(parent.folds) == fx["k_folds"]
    # Parent digest must be consistent
    assert len(parent.content_sha256) == 64

    # ── Validate annotation lock manifest ──
    lock = deserialize_annotation_lock_manifest(lock_path)
    assert lock.schema_version == MANIFEST_SCHEMA_VERSION_LOCK
    assert lock.annotation_label_source_manifest_sha256 == fx["ann_manifest_sha"]
    assert lock.parent_config_hash == parent.config_hash
    # Annotation lock should list eligible non-test ID hash
    eligible_non_test_hash = _sha256_of_int_list(fx["eligible_ids"])
    assert lock.eligible_non_test_id_hash == eligible_non_test_hash

    # ── Validate each fold ──
    all_val_ids: List[int] = []
    for fold_dir in fold_dirs:
        fold_manifest_path = fold_dir / "fold_manifest.json"
        assert fold_manifest_path.exists()

        fm = deserialize_fold_manifest(fold_manifest_path)
        assert fm.schema_version == MANIFEST_SCHEMA_VERSION_FOLD
        assert len(fm.outer_train_ids) > 0
        assert len(fm.outer_validation_ids) > 0

        # No test IDs in fold partitions
        assert not (set(fm.outer_train_ids) & set(fx["test_ids"]))
        assert not (set(fm.outer_validation_ids) & set(fx["test_ids"]))

        # Inner split sizes must respect inner_validation_fraction=0.2
        n_outer_train = len(fm.outer_train_ids)
        expected_inner_val = max(1, min(n_outer_train - 1, int(n_outer_train * 0.2 + 0.5)))
        assert len(fm.inner_validation_ids) == expected_inner_val, (
            f"Fold {fm.fold_id}: expected {expected_inner_val} inner val IDs "
            f"(fraction=0.2, n_outer_train={n_outer_train}), "
            f"got {len(fm.inner_validation_ids)}"
        )

        # Outer/inner disjointness
        assert not (set(fm.outer_train_ids) & set(fm.outer_validation_ids))
        assert not (set(fm.inner_train_ids) & set(fm.inner_validation_ids))

        all_val_ids.extend(fm.outer_validation_ids)

        # Validate child input manifests
        inputs_dir = fold_dir / "inputs"
        assert inputs_dir.exists()
        for child_label in ("pretrain", "head_pretrain", "finetune"):
            child_path = inputs_dir / f"{child_label}_source.json"
            assert child_path.exists()
            child = deserialize_child_manifest(child_path)
            assert child.schema_version == MANIFEST_SCHEMA_VERSION_CHILD
            assert len(child.fit_ids) > 0
            assert len(child.monitor_ids) > 0

    # ── OOF coverage: every eligible ID must appear in exactly one val set ──
    assert sorted(all_val_ids) == fx["eligible_ids"], (
        f"OOF coverage: expected {len(fx['eligible_ids'])} unique IDs, "
        f"got {len(set(all_val_ids))}"
    )

    # ── Parent → fold digest chain ──
    for fold_entry in parent.folds:
        fold_id = fold_entry["fold_id"]
        fold_digest = fold_entry["content_sha256"]
        fold_path = folds_dir / f"fold_{fold_id}" / "fold_manifest.json"
        loaded_fm = deserialize_fold_manifest(fold_path)
        assert loaded_fm.content_sha256 == fold_digest, (
            f"Parent → fold {fold_id} digest mismatch"
        )

    # ── Parent → lock digest chain ──
    assert len(parent.annotation_label_source) > 0
    assert parent.annotation_label_source["data_sha256"] == fx["ann_data_sha"]
    # Parent must include the lock's content_sha256 for chain verification
    assert "content_sha256" in parent.annotation_label_source, (
        "Parent manifest must include annotation lock content_sha256"
    )
    assert len(parent.annotation_label_source["content_sha256"]) == 64, (
        "lock content_sha256 must be 64 hex chars"
    )
    # The lock content_sha256 must match the lock file's computed digest
    lock_path = manifests_dir / "annotation_label_source.lock.json"
    lock_loaded = deserialize_annotation_lock_manifest(lock_path)
    assert lock_loaded.content_sha256 == parent.annotation_label_source["content_sha256"], (
        "Parent → lock content_sha256 chain mismatch"
    )

    print("E2E manifest build validation passed.")
