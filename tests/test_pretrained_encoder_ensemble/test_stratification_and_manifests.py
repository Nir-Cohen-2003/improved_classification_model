"""
Phase 1C — Stratification and deterministic manifest tests.

Hermetic: all fixtures are temporary in-memory numpy/polars data.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import polars as pl
import pytest

from src.training.pretrained_encoder_ensemble_manifests import (
    _iterative_multilabel_split,
    _iterative_multilabel_partition,
    _compute_inner_split,
    _build_label_matrix,
    _content_sha256,
    _sha256_of_int_list,
    deserialize_parent_manifest,
    deserialize_fold_manifest,
    deserialize_child_manifest,
    ParentManifest,
    FoldManifest,
    ChildInputManifest,
    _fold_manifest_to_dict,
    _child_input_manifest_to_dict,
    MANIFEST_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION_FOLD,
    MANIFEST_SCHEMA_VERSION_CHILD,
)


# =========================================================================
# Deterministic stratification tests
# =========================================================================


def _make_label_matrix(n: int, n_classes: int, seed: int = 42) -> np.ndarray:
    """Create a random boolean label matrix for testing."""
    rng = np.random.RandomState(seed)
    return rng.binomial(1, 0.3, size=(n, n_classes)).astype(bool)


def test_iterative_split_nonempty_folds():
    """Each fold's validation set must be nonempty."""
    n = 100
    n_folds = 5
    ids = list(range(n))
    labels = _make_label_matrix(n, 3)
    folds = _iterative_multilabel_split(labels, ids, n_folds, seed=0)
    assert len(folds) == n_folds
    for f, (train_ids, val_ids) in enumerate(folds):
        assert len(val_ids) > 0, f"Fold {f} has empty validation"
        assert len(train_ids) > 0, f"Fold {f} has empty train"


def test_iterative_split_full_coverage():
    """All IDs must be assigned to exactly one fold."""
    n = 100
    ids = list(range(n))
    labels = _make_label_matrix(n, 3)
    folds = _iterative_multilabel_split(labels, ids, 5, seed=0)
    all_val = []
    for _, val_ids in folds:
        all_val.extend(val_ids)
    assert sorted(all_val) == ids


def test_iterative_split_disjoint():
    """Train and validation sets within each fold must be disjoint."""
    n = 100
    ids = list(range(n))
    labels = _make_label_matrix(n, 3)
    folds = _iterative_multilabel_split(labels, ids, 5, seed=0)
    for f, (train_ids, val_ids) in enumerate(folds):
        assert not (set(train_ids) & set(val_ids)), f"Fold {f}: train/val overlap"


def test_iterative_split_test_exclusion():
    """Test IDs must never appear in outer folds."""
    n = 100
    ids = list(range(n))
    test_ids = {99}  # ID 99 is "test"
    eligible = [i for i in ids if i not in test_ids]
    labels = _make_label_matrix(len(eligible), 3)
    folds = _iterative_multilabel_split(labels, eligible, 5, seed=0)
    for f, (train_ids, val_ids) in enumerate(folds):
        assert not (set(train_ids) & test_ids), f"Fold {f}: test in train"
        assert not (set(val_ids) & test_ids), f"Fold {f}: test in val"


def test_iterative_split_deterministic():
    """Same inputs must produce identical folds."""
    n = 100
    ids = list(range(n))
    labels = _make_label_matrix(n, 5)
    folds1 = _iterative_multilabel_split(labels, ids, 5, seed=42)
    folds2 = _iterative_multilabel_split(labels, ids, 5, seed=42)
    for f in range(5):
        assert folds1[f][0] == folds2[f][0], f"Fold {f} train differs"
        assert folds1[f][1] == folds2[f][1], f"Fold {f} val differs"


def test_iterative_split_seed_changes_partition():
    """Different seeds should produce different partitions."""
    n = 100
    ids = list(range(n))
    labels = _make_label_matrix(n, 5)
    folds1 = _iterative_multilabel_split(labels, ids, 3, seed=0)
    folds2 = _iterative_multilabel_split(labels, ids, 3, seed=1)
    # At least one fold should differ
    all_same = all(f1 == f2 for f1, f2 in zip(folds1, folds2))
    assert not all_same, "Different seeds produced identical folds"


def test_iterative_split_too_few_ids():
    """Fewer IDs than folds must raise."""
    with pytest.raises(ValueError, match="Cannot create"):
        labels = _make_label_matrix(3, 2)
        _iterative_multilabel_split(labels, [0, 1, 2], 5, seed=0)


# =========================================================================
# Inner split tests
# =========================================================================


def test_inner_split_coverage():
    """Inner split must cover all outer_train_ids."""
    outer_train = list(range(80))
    n_classes = 3
    labels = _make_label_matrix(100, n_classes)
    eligible = list(range(100))
    train_ids, val_ids, seed = _compute_inner_split(
        outer_train, labels, eligible, 0.15, fold_id=0, inner_seed=42,
    )
    union = set(train_ids) | set(val_ids)
    assert union == set(outer_train), "Inner split does not cover outer_train"


def test_inner_split_disjoint():
    """Inner train and validation must be disjoint."""
    outer_train = list(range(80))
    n_classes = 3
    labels = _make_label_matrix(100, n_classes)
    eligible = list(range(100))
    train_ids, val_ids, _ = _compute_inner_split(
        outer_train, labels, eligible, 0.15, fold_id=0, inner_seed=42,
    )
    assert not (set(train_ids) & set(val_ids)), "Inner train/val overlap"


def test_inner_split_deterministic():
    """Same inputs must produce identical inner splits."""
    outer_train = list(range(80))
    labels = _make_label_matrix(100, 3)
    eligible = list(range(100))
    r1 = _compute_inner_split(outer_train, labels, eligible, 0.15, 0, 42)
    r2 = _compute_inner_split(outer_train, labels, eligible, 0.15, 0, 42)
    assert r1[0] == r2[0], "Inner train differs"
    assert r1[1] == r2[1], "Inner val differs"
    assert r1[2] == r2[2], "Inner derived seed differs"


def test_inner_derived_seed():
    """Derived seed must be deterministic and fold-dependent."""
    labels = _make_label_matrix(100, 3)
    eligible = list(range(100))
    r0 = _compute_inner_split(list(range(80)), labels, eligible, 0.15, 0, 42)
    r1 = _compute_inner_split(list(range(80)), labels, eligible, 0.15, 1, 42)
    assert r0[2] != r1[2], "Different folds must produce different derived seeds"


def test_inner_split_fraction_015():
    """inner_fraction=0.15 on 80 rows must produce ~12 validation rows."""
    n_outer = 80
    outer_train = list(range(n_outer))
    labels = _make_label_matrix(100, 5)
    eligible = list(range(100))
    train_ids, val_ids, _ = _compute_inner_split(
        outer_train, labels, eligible, 0.15, fold_id=0, inner_seed=42,
    )
    expected = max(1, min(n_outer - 1, int(n_outer * 0.15 + 0.5)))
    assert len(val_ids) == expected, (
        f"Expected {expected} inner validation IDs for fraction=0.15, "
        f"got {len(val_ids)}"
    )
    assert len(train_ids) == n_outer - expected


def test_inner_split_fraction_040():
    """inner_fraction=0.40 on 80 rows must produce ~32 validation rows."""
    n_outer = 80
    outer_train = list(range(n_outer))
    labels = _make_label_matrix(100, 5)
    eligible = list(range(100))
    train_ids, val_ids, _ = _compute_inner_split(
        outer_train, labels, eligible, 0.40, fold_id=0, inner_seed=42,
    )
    expected = max(1, min(n_outer - 1, int(n_outer * 0.40 + 0.5)))
    assert len(val_ids) == expected, (
        f"Expected {expected} inner validation IDs for fraction=0.40, "
        f"got {len(val_ids)}"
    )
    assert len(train_ids) == n_outer - expected


def test_inner_split_fraction_010_on_100():
    """inner_fraction=0.10 on 100 rows must produce ~10 validation rows."""
    n_outer = 100
    outer_train = list(range(n_outer))
    labels = _make_label_matrix(120, 3)
    eligible = list(range(120))
    train_ids, val_ids, _ = _compute_inner_split(
        outer_train, labels, eligible, 0.10, fold_id=0, inner_seed=42,
    )
    expected = max(1, min(n_outer - 1, int(n_outer * 0.10 + 0.5)))
    assert len(val_ids) == expected, (
        f"Expected {expected} inner validation IDs for fraction=0.10, "
        f"got {len(val_ids)}"
    )
    assert len(train_ids) == n_outer - expected


def test_inner_split_fraction_two_different():
    """Different fractions on the same labels must produce different sizes."""
    n_outer = 80
    labels = _make_label_matrix(100, 5)
    eligible = list(range(100))
    _, val_ids_015, _ = _compute_inner_split(
        list(range(n_outer)), labels, eligible, 0.15, 0, 42,
    )
    _, val_ids_040, _ = _compute_inner_split(
        list(range(n_outer)), labels, eligible, 0.40, 0, 42,
    )
    assert len(val_ids_015) != len(val_ids_040), (
        f"Different fractions must produce different inner validation sizes: "
        f"0.15 -> {len(val_ids_015)}, 0.40 -> {len(val_ids_040)}"
    )


def test_proportional_label_allocation():
    """Unequal inner partitions must receive label counts proportional to size.

    For two partitions with sizes p0 and p1, the rare-label allocation must
    favor the larger partition proportionally, not equally.
    """
    n = 100
    ids = list(range(n))
    rng = np.random.RandomState(42)
    # Single-label matrix so label distribution is easy to track
    labels = np.zeros((n, 1), dtype=bool)
    true_indices = list(range(30))  # 30 true labels concentrated at start
    for i in true_indices:
        labels[i, 0] = True

    # Unequal partition: 70 / 30 split
    partitions = _iterative_multilabel_partition(
        label_matrix=labels,
        ids=ids,
        partition_sizes=[70, 30],
        seed=0,
    )
    assert len(partitions) == 2
    p0_true = sum(1 for lid in partitions[0] if labels[lid, 0])
    p1_true = sum(1 for lid in partitions[1] if labels[lid, 0])

    # The larger partition (70) should have more true labels than the smaller (30)
    assert p0_true > p1_true, (
        f"Larger partition (size 70) should receive more true labels than "
        f"smaller (size 30): p0_true={p0_true}, p1_true={p1_true}"
    )
    # The total true labels must be preserved
    assert p0_true + p1_true == 30, (
        f"Total true labels must be preserved: {p0_true + p1_true} != 30"
    )

    # Both partitions should be non-empty in labels
    assert p0_true >= 1, f"Larger partition must have at least 1 true label"
    assert p1_true >= 1, f"Smaller partition must have at least 1 true label"


# =========================================================================
# Content digest tests
# =========================================================================


def test_content_sha256_deterministic():
    """Same content must produce identical SHA-256."""
    d = {"a": 1, "b": [2, 3]}
    h1 = _content_sha256(d)
    h2 = _content_sha256(d)
    assert h1 == h2
    assert len(h1) == 64


def test_content_sha256_exclude_keys():
    """Excluded keys must not affect the digest."""
    d1 = {"a": 1, "ts": "now"}
    d2 = {"a": 1, "ts": "later"}
    h1 = _content_sha256(d1, exclude_keys={"ts"})
    h2 = _content_sha256(d2, exclude_keys={"ts"})
    assert h1 == h2, "Excluded keys affected digest"


def test_content_sha256_different_excluded():
    """Including a different value for a non-excluded key must change digest."""
    d1 = {"a": 1}
    d2 = {"a": 2}
    assert _content_sha256(d1) != _content_sha256(d2)


def test_sha256_of_int_list_deterministic():
    """ID list hash must be deterministic independent of ordering."""
    h1 = _sha256_of_int_list([3, 1, 2])
    h2 = _sha256_of_int_list([1, 2, 3])
    assert h1 == h2


# =========================================================================
# Serialization/deserialization round-trip tests
# =========================================================================


def _make_fold_manifest(fold_id: int = 0) -> FoldManifest:
    return FoldManifest(
        config_hash="a" * 64,
        target_schema_hash="def",
        fold_id=fold_id,
        outer_train_ids=[1, 2, 3],
        outer_validation_ids=[4, 5],
        immutable_test_ids=[6],
        inner_train_ids=[1, 2],
        inner_validation_ids=[3],
        inner_derived_seed=12345,
    )


def test_fold_manifest_round_trip():
    """FoldManifest serialization/deserialization must preserve content_sha256."""
    fm = _make_fold_manifest(fold_id=0)
    d = _fold_manifest_to_dict(fm)
    cs = _content_sha256(d, exclude_keys={"content_sha256", "created_at"})
    d["content_sha256"] = cs

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(d, f)
        tmp = f.name
    try:
        loaded = deserialize_fold_manifest(Path(tmp))
        assert loaded.content_sha256 == cs
        assert loaded.fold_id == 0
        assert loaded.outer_train_ids == [1, 2, 3]
        assert loaded.outer_validation_ids == [4, 5]
    finally:
        Path(tmp).unlink(missing_ok=True)


def test_fold_manifest_timestamp_varied():
    """content_sha256 must not change when only created_at differs."""
    d1 = _fold_manifest_to_dict(_make_fold_manifest())
    d2 = _fold_manifest_to_dict(_make_fold_manifest())
    d2["created_at"] = "different_time"
    cs1 = _content_sha256(d1, exclude_keys={"content_sha256", "created_at"})
    cs2 = _content_sha256(d2, exclude_keys={"content_sha256", "created_at"})
    assert cs1 == cs2


def test_child_manifest_round_trip():
    """ChildInputManifest serialization/deserialization must preserve content_sha256."""
    ci = ChildInputManifest(
        raw_source_path="/tmp/data.parquet",
        raw_source_checksum="a" * 64,
        id_column="spectrum_id",
        allowed_outer_train_ids=[1, 2],
        fit_ids=[1],
        monitor_ids=[2],
    )
    d = _child_input_manifest_to_dict(ci)
    cs = _content_sha256(d, exclude_keys={"content_sha256"})
    d["content_sha256"] = cs

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(d, f)
        tmp = f.name
    try:
        loaded = deserialize_child_manifest(Path(tmp))
        assert loaded.content_sha256 == cs
        assert loaded.raw_source_path == "/tmp/data.parquet"
        assert loaded.fit_ids == [1]
    finally:
        Path(tmp).unlink(missing_ok=True)


def test_parent_manifest_round_trip():
    """ParentManifest serialization/deserialization with fold digests."""
    pm_dict = {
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
        "folds": [
            {"fold_id": 0, "fold_manifest_path": "/tmp/f0.json", "content_sha256": "d" * 64},
        ],
        "annotation_label_source": {
            "manifest_path": "/tmp/ann.json",
            "data_sha256": "e" * 64,
            "mapping_sha256": "",
            "id_column": "spectrum_id",
        },
        "created_at": "2026-01-01T00:00:00",
    }
    cs = _content_sha256(pm_dict, exclude_keys={"content_sha256", "created_at"})
    pm_dict["content_sha256"] = cs

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(pm_dict, f)
        tmp = f.name
    try:
        loaded = deserialize_parent_manifest(Path(tmp))
        assert loaded.content_sha256 == cs
        assert loaded.total_folds == 3
        assert loaded.config_hash == "a" * 64
    finally:
        Path(tmp).unlink(missing_ok=True)


def test_fold_manifest_corrupted_checksum():
    """Loading a manifest with wrong content_sha256 must fail."""
    fm = _make_fold_manifest()
    d = _fold_manifest_to_dict(fm)
    d["content_sha256"] = "bad"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(d, f)
        tmp = f.name
    try:
        with pytest.raises(ValueError, match="missing or invalid"):
            deserialize_fold_manifest(Path(tmp))
    finally:
        Path(tmp).unlink(missing_ok=True)
