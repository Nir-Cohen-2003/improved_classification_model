"""
Phase 1D — Strict artifact readers and atomic publication tests.

Hermetic: all fixtures are temporary JSON/directory structures.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import pytest

from src.training.pretrained_encoder_ensemble_manifests import (
    deserialize_parent_manifest,
    deserialize_fold_manifest,
    deserialize_child_manifest,
    deserialize_annotation_lock_manifest,
    _write_json_atomic,
    _create_staging_root,
    _publish_staged,
    _rollback_staging,
    _content_sha256,
    _strict_deserialize_from_dict,
    _fsync_tree,
    _fold_manifest_to_dict,
    _child_input_manifest_to_dict,
    _annotation_lock_to_dict,
    _parent_manifest_to_dict,
    _sha256_of_int_list,
    ParentManifest,
    FoldManifest,
    ChildInputManifest,
    AnnotationLockManifest,
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION_FOLD,
    MANIFEST_SCHEMA_VERSION_CHILD,
    MANIFEST_SCHEMA_VERSION_LOCK,
)


# =========================================================================
# Helpers
# =========================================================================


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _make_parent_dict(**overrides) -> Dict[str, Any]:
    data = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_hash": "a" * 64,
        "target_schema_path": "/tmp/schema.json",
        "target_schema_hash": "b" * 64,
        "mode": "full_cross_validation",
        "output_dir": "/tmp/out",
        "finetuned_positive_threshold": 0.5,
        "tabpfn_positive_threshold": 0.5,
        "k_folds": 3,
        "outer_splitting_method": "multilabel_stratified",
        "outer_seed": 0,
        "inner_splitting_method": "multilabel_stratified",
        "inner_validation_fraction": 0.15,
        "inner_seed": 0,
        "eligible_pool_size": 90,
        "original_train_size": 80,
        "original_validation_size": 10,
        "original_test_size": 10,
        "source_split_checksum": "c" * 64,
        "total_folds": 3,
        "folds": [],
        "annotation_label_source": {
            "manifest_path": "/tmp/ann.json",
            "data_sha256": "e" * 64,
            "mapping_sha256": "",
            "id_column": "spectrum_id",
        },
        "created_at": "2026-01-01T00:00:00",
    }
    data.update(overrides)
    cs = _content_sha256(data, exclude_keys={"content_sha256", "created_at"})
    data["content_sha256"] = cs
    return data


def _make_fold_dict(**overrides) -> Dict[str, Any]:
    data = {
        "schema_version": MANIFEST_SCHEMA_VERSION_FOLD,
        "config_hash": "a" * 64,
        "target_schema_hash": "b" * 64,
        "fold_id": 0,
        "outer_train_ids": [1, 2, 3],
        "outer_validation_ids": [4, 5],
        "immutable_test_ids": [6],
        "outer_splitter": "multilabel_stratified",
        "outer_seed": 0,
        "source_split_checksum": "c" * 64,
        "inner_train_ids": [1, 2],
        "inner_validation_ids": [3],
        "inner_splitter": "multilabel_stratified",
        "inner_validation_fraction": 0.15,
        "inner_derived_seed": 12345,
        "pretrain_source_manifest_path": "/tmp/ps.json",
        "pretrain_source_raw_checksum": "d" * 64,
        "pretrain_source_id_column": "spectrum_id",
        "pretrain_selected_id_hash": "e" * 64,
        "head_pretrain_source_manifest_path": "/tmp/hs.json",
        "head_pretrain_source_raw_checksum": "f" * 64,
        "head_pretrain_source_id_column": "spectrum_id",
        "head_pretrain_selected_id_hash": "g" * 64,
        "finetune_source_manifest_path": "/tmp/fs.json",
        "finetune_source_raw_checksum": "h" * 64,
        "finetune_source_id_column": "spectrum_id",
        "finetune_selected_id_hash": "i" * 64,
        "annotation_manifest_path": "/tmp/ann.json",
        "annotation_data_sha256": "j" * 64,
        "annotation_mapping_sha256": "",
        "annotation_id_column": "annotation_id",
        "annotation_target_schema_hash": "k" * 64,
        "annotation_mapped_non_test_id_hash": "l" * 64,
        "pretrain_output_dir": "/tmp/out/folds/0/pretrain",
        "head_pretrain_output_dir": "/tmp/out/folds/0/head_pretrain",
        "finetune_output_dir": "/tmp/out/folds/0/finetune",
        "permitted_checkpoint_lineage": ["fold_0/pretrain"],
        "created_at": "2026-01-01T00:00:00",
    }
    data.update(overrides)
    cs = _content_sha256(data, exclude_keys={"content_sha256", "created_at"})
    data["content_sha256"] = cs
    return data


def _make_child_dict(**overrides) -> Dict[str, Any]:
    data = {
        "schema_version": MANIFEST_SCHEMA_VERSION_CHILD,
        "raw_source_path": "/tmp/data.parquet",
        "raw_source_checksum": "a" * 64,
        "id_column": "spectrum_id",
        "allowed_outer_train_ids": [1, 2],
        "fit_ids": [1],
        "monitor_ids": [2],
    }
    data.update(overrides)
    cs = _content_sha256(data, exclude_keys={"content_sha256"})
    data["content_sha256"] = cs
    return data


def _make_lock_dict(**overrides) -> Dict[str, Any]:
    data = {
        "schema_version": MANIFEST_SCHEMA_VERSION_LOCK,
        "locked_at": "2026-01-01T00:00:00",
        "annotation_label_source_manifest_path": "/tmp/ann.json",
        "annotation_label_source_manifest_sha256": "a" * 64,
        "target_schema_hash": "b" * 64,
        "annotation_id_column": "annotation_id",
        "eligible_non_test_id_hash": "c" * 64,
        "original_source_split_checksum": "d" * 64,
        "parent_config_hash": "e" * 64,
    }
    data.update(overrides)
    cs = _content_sha256(data, exclude_keys={"content_sha256", "locked_at"})
    data["content_sha256"] = cs
    return data


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, sort_keys=True) + "\n")


# =========================================================================
# Strict deserializer content_sha256 validation tests
# =========================================================================


def test_strict_deserialize_missing_content_sha256(temp_dir):
    """Deserializer must reject artifact with missing content_sha256."""
    d = _make_parent_dict()
    del d["content_sha256"]
    p = temp_dir / "no_cs.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_parent_manifest(p)


def test_strict_deserialize_empty_content_sha256(temp_dir):
    """Deserializer must reject artifact with empty content_sha256."""
    d = _make_parent_dict()
    d["content_sha256"] = ""
    p = temp_dir / "empty_cs.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_parent_manifest(p)


def test_strict_deserialize_invalid_hex_digest(temp_dir):
    """Deserializer must reject artifact with non-64-hex content_sha256."""
    d = _make_parent_dict()
    d["content_sha256"] = "z" * 64  # not hex
    p = temp_dir / "bad_hex.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_parent_manifest(p)


def test_strict_deserialize_uppercase_hex_rejected(temp_dir):
    """Deserializer must reject uppercase hex in content_sha256."""
    d = _make_parent_dict()
    d["content_sha256"] = "A" * 64  # uppercase hex
    p = temp_dir / "upper.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_parent_manifest(p)


def test_strict_deserialize_short_hex_rejected(temp_dir):
    """Deserializer must reject too-short content_sha256."""
    d = _make_parent_dict()
    d["content_sha256"] = "a" * 63  # too short
    p = temp_dir / "short.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_parent_manifest(p)


def test_strict_deserialize_valid_sha256_accepts(temp_dir):
    """Deserializer must accept a valid 64-character lowercase hex digest."""
    d = _make_parent_dict()
    # content_sha256 is already valid - should load fine
    p = temp_dir / "valid.json"
    _write_json(p, d)
    pm = deserialize_parent_manifest(p)
    assert len(pm.content_sha256) == 64
    assert pm.config_hash == "a" * 64


def test_strict_deserialize_lock_missing_content_sha256(temp_dir):
    """Lock deserializer must reject manifest with missing content_sha256."""
    d = _make_lock_dict()
    del d["content_sha256"]
    p = temp_dir / "lock_no_cs.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_annotation_lock_manifest(p)


def test_strict_deserialize_child_missing_content_sha256(temp_dir):
    """Child deserializer must reject manifest with missing content_sha256."""
    d = _make_child_dict()
    del d["content_sha256"]
    p = temp_dir / "child_no_cs.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_child_manifest(p)


# =========================================================================
# Parent manifest reader tests
# =========================================================================


def test_parent_manifest_successful_read(temp_dir):
    """Valid parent manifest must deserialize successfully."""
    d = _make_parent_dict()
    p = temp_dir / "parent_manifest.json"
    _write_json(p, d)
    pm = deserialize_parent_manifest(p)
    assert pm.config_hash == "a" * 64
    assert pm.total_folds == 3


def test_parent_manifest_unknown_key_rejected(temp_dir):
    """Parent manifest with extra unknown keys must fail."""
    d = _make_parent_dict()
    d["unknown_field"] = "should_fail"
    p = temp_dir / "parent_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="unknown key"):
        deserialize_parent_manifest(p)


def test_parent_manifest_missing_key_rejected(temp_dir):
    """Parent manifest with missing keys must fail via checksum mismatch
    (since dataclass defaults may fill in missing keys)."""
    d = _make_parent_dict()
    # Remove a key without recomputing checksum — the stored checksum
    # will not match the recomputed value from the reduced dict.
    del d["config_hash"]
    # Keep the original checksum (which was computed WITH config_hash)
    p = temp_dir / "parent_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        deserialize_parent_manifest(p)


def test_parent_manifest_checksum_corruption(temp_dir):
    """Parent manifest with wrong content_sha256 must fail."""
    d = _make_parent_dict()
    # Use a valid-format but wrong digest (not matching the recomputed content)
    d["content_sha256"] = "a" * 64
    p = temp_dir / "parent_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        deserialize_parent_manifest(p)


def test_parent_manifest_wrong_schema_version(temp_dir):
    """Parent manifest with wrong schema_version must fail."""
    d = _make_parent_dict()
    d["schema_version"] = "wrong-version"
    cs = _content_sha256({k: v for k, v in d.items() if k not in ("content_sha256", "created_at")},
                          exclude_keys={"content_sha256", "created_at"})
    d["content_sha256"] = cs
    p = temp_dir / "parent_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="schema_version"):
        deserialize_parent_manifest(p)


# =========================================================================
# Fold manifest reader tests
# =========================================================================


def test_fold_manifest_successful_read(temp_dir):
    """Valid fold manifest must deserialize successfully."""
    d = _make_fold_dict()
    p = temp_dir / "fold_manifest.json"
    _write_json(p, d)
    fm = deserialize_fold_manifest(p)
    assert fm.fold_id == 0
    assert fm.outer_train_ids == [1, 2, 3]


def test_fold_manifest_unknown_key_rejected(temp_dir):
    """Fold manifest with extra unknown keys must fail."""
    d = _make_fold_dict()
    d["extra_field"] = "bad"
    p = temp_dir / "fold_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="unknown key"):
        deserialize_fold_manifest(p)


def test_fold_manifest_checksum_corruption(temp_dir):
    """Fold manifest with corrupted checksum must fail."""
    d = _make_fold_dict()
    d["content_sha256"] = "bad"
    p = temp_dir / "fold_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_fold_manifest(p)


# =========================================================================
# Child manifest reader tests
# =========================================================================


def test_child_manifest_successful_read(temp_dir):
    """Valid child manifest must deserialize successfully."""
    d = _make_child_dict()
    p = temp_dir / "child_manifest.json"
    _write_json(p, d)
    cm = deserialize_child_manifest(p)
    assert cm.fit_ids == [1]
    assert cm.monitor_ids == [2]


def test_child_manifest_unknown_key_rejected(temp_dir):
    """Child manifest with extra unknown keys must fail."""
    d = _make_child_dict()
    d["bogus"] = "bad"
    p = temp_dir / "child_manifest.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="unknown key"):
        deserialize_child_manifest(p)


# =========================================================================
# Annotation lock reader tests
# =========================================================================


def test_annotation_lock_successful_read(temp_dir):
    """Valid annotation lock must deserialize successfully."""
    d = _make_lock_dict()
    p = temp_dir / "lock.json"
    _write_json(p, d)
    alm = deserialize_annotation_lock_manifest(p)
    assert alm.target_schema_hash == "b" * 64


def test_annotation_lock_unknown_key_rejected(temp_dir):
    """Lock manifest with extra unknown keys must fail."""
    d = _make_lock_dict()
    d["extra_key"] = "bad"
    p = temp_dir / "lock.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="unknown key"):
        deserialize_annotation_lock_manifest(p)


def test_annotation_lock_checksum_corruption(temp_dir):
    """Lock manifest with corrupted checksum must fail."""
    d = _make_lock_dict()
    d["content_sha256"] = "corrupted"
    p = temp_dir / "lock.json"
    _write_json(p, d)
    with pytest.raises(ValueError, match="missing or invalid"):
        deserialize_annotation_lock_manifest(p)


# =========================================================================
# Atomic write tests
# =========================================================================


def test_atomic_write_creates_file(temp_dir):
    """_write_json_atomic must create the target file with correct content."""
    target = temp_dir / "subdir" / "test.json"
    data = {"key": "value", "num": 42}
    _write_json_atomic(data, target)
    assert target.exists()
    loaded = json.loads(target.read_text())
    assert loaded == data


def test_atomic_write_sibling_temp_cleaned(temp_dir):
    """No temporary sibling file should remain after successful write."""
    target = temp_dir / "test.json"
    data = {"a": 1}
    _write_json_atomic(data, target)
    # Check no .tmp files remain in the directory
    tmp_files = [f for f in temp_dir.iterdir() if f.name.startswith(".test.json")]
    assert len(tmp_files) == 0, f"Temp files remain: {tmp_files}"


def test_atomic_write_idempotent(temp_dir):
    """Writing twice to the same path must produce identical content."""
    target = temp_dir / "test.json"
    data = {"key": "value"}
    _write_json_atomic(data, target)
    content1 = target.read_text()
    _write_json_atomic(data, target)
    content2 = target.read_text()
    assert content1 == content2


# =========================================================================
# Staging and atomic publication tests
# =========================================================================


def test_staging_publication_success(temp_dir):
    """Complete staging + publication sequence must produce final output."""
    output_dir = temp_dir / "output" / "run_001"
    staging_root, token = _create_staging_root(output_dir)
    assert staging_root.exists()
    assert token

    # Write a test file in staging
    test_file = staging_root / "manifests" / "test.json"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(json.dumps({"hello": "world"}))

    # Fsync tree and publish
    _fsync_tree(staging_root)
    _publish_staged(staging_root, output_dir)

    assert output_dir.exists()
    assert (output_dir / "manifests" / "test.json").exists()
    assert json.loads((output_dir / "manifests" / "test.json").read_text()) == {"hello": "world"}
    # Staging root should be gone (replaced)
    assert not staging_root.exists()


def test_staging_publication_rejects_existing_output(temp_dir):
    """Publishing when output_dir already exists must fail."""
    output_dir = temp_dir / "existing_output"
    output_dir.mkdir(parents=True)
    (output_dir / "dummy.txt").write_text("pre-existing")

    staging_root, _ = _create_staging_root(output_dir)
    test_file = staging_root / "manifest.json"
    test_file.write_text(json.dumps({"a": 1}))
    _fsync_tree(staging_root)

    with pytest.raises(FileExistsError, match="already exists"):
        _publish_staged(staging_root, output_dir)

    # Original output must be untouched
    assert (output_dir / "dummy.txt").exists()
    # Staging must still exist for cleanup
    assert staging_root.exists()
    _rollback_staging(staging_root)
    assert not staging_root.exists()


def test_rollback_removes_only_staging(temp_dir):
    """Rollback must remove the staging root but leave other files untouched."""
    output_dir = temp_dir / "output"
    output_dir.mkdir(parents=True)
    (output_dir / "keep_me.txt").write_text("important")

    staging_root, _ = _create_staging_root(output_dir)
    (staging_root / "bad_file.json").write_text("{}")
    _fsync_tree(staging_root)

    _rollback_staging(staging_root)
    assert not staging_root.exists()
    assert (output_dir / "keep_me.txt").exists()


def test_fault_injection_rename_failure(temp_dir):
    """Inject a rename failure and verify no partial output is visible and
    staging rollback is confined."""
    output_dir = temp_dir / "protected_output"
    staging_root, _ = _create_staging_root(output_dir)
    (staging_root / "manifest.json").write_text(json.dumps({"a": 1}))
    _fsync_tree(staging_root)

    # Create a guarded path that blocks publication (simulate existing output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "lock.txt").write_text("lock")

    with pytest.raises(FileExistsError):
        _publish_staged(staging_root, output_dir)

    # Assert no final tree was created (output_dir already existed)
    assert (output_dir / "lock.txt").exists()
    # No partial manifest should be visible in output
    assert not (output_dir / "manifest.json").exists()
    # Clean up staging
    _rollback_staging(staging_root)
    assert not staging_root.exists()
