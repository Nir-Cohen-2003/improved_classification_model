"""
Phase 1B — Verified preflight: source and annotation checksum/ID/schema/feasibility tests.

Hermetic: all fixtures are temporary JSON/YAML/Parquet files.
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

from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
    PretrainedEncoderAnnotationSourceConfig,
    PretrainedEncoderFullCVConfig,
    PretrainedEncoderTabPFNConfig,
    resolve_stage_d_paths,
)
from src.training.pretrained_encoder_ensemble_manifests import (
    _load_and_verify_source_manifest,
    _load_and_verify_split_manifest,
    _load_and_verify_annotation_source,
    _build_label_matrix,
    _sha256_of_file,
    _load_source_ids,
)


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, default=str))
    return path


def _write_parquet(path: Path, data: Dict[str, List]) -> Path:
    df = pl.DataFrame(data)
    df.write_parquet(path)
    return path


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _make_source_manifest(
    source_path: Path,
    id_column: str = "spectrum_id",
) -> Dict[str, Any]:
    sha = _sha256_of_file(source_path)
    return {
        "source_path": str(source_path),
        "source_sha256": sha,
        "id_column": id_column,
    }


# =========================================================================
# Split manifest tests
# =========================================================================


def test_split_manifest_missing_keys(temp_dir):
    mf = _write_json(temp_dir / "split.json", {"train_ids": [1]})
    with pytest.raises(ValueError, match="missing required keys"):
        _load_and_verify_split_manifest(mf)


def test_split_manifest_duplicate_ids(temp_dir):
    mf = _write_json(temp_dir / "split.json", {
        "train_ids": [1, 1],
        "validation_ids": [2],
        "test_ids": [3],
    })
    with pytest.raises(ValueError, match="duplicate"):
        _load_and_verify_split_manifest(mf)


def test_split_manifest_overlap(temp_dir):
    mf = _write_json(temp_dir / "split.json", {
        "train_ids": [1, 2],
        "validation_ids": [2, 3],
        "test_ids": [4],
    })
    with pytest.raises(ValueError, match="overlapping"):
        _load_and_verify_split_manifest(mf)


# =========================================================================
# Source manifest tests
# =========================================================================


def test_source_manifest_missing_keys(temp_dir):
    mf = _write_json(temp_dir / "src.json", {"source_path": "/tmp/x.parquet"})
    with pytest.raises(ValueError, match="missing required keys"):
        _load_and_verify_source_manifest(mf)


def test_source_manifest_sha_mismatch(temp_dir):
    src = _write_parquet(temp_dir / "data.parquet", {"spectrum_id": [1, 2]})
    mf_data = _make_source_manifest(src)
    # Corrupt the SHA
    mf_data["source_sha256"] = "a" * 64
    mf = _write_json(temp_dir / "src.json", mf_data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_verify_source_manifest(mf)


def test_source_manifest_missing_raw_file(temp_dir):
    mf = _write_json(temp_dir / "src.json", {
        "source_path": str(temp_dir / "nonexistent.parquet"),
        "source_sha256": "a" * 64,
        "id_column": "spectrum_id",
    })
    with pytest.raises(FileNotFoundError, match="not found"):
        _load_and_verify_source_manifest(mf)


def test_source_ids_null_check(temp_dir):
    src = _write_parquet(temp_dir / "data.parquet", {"spectrum_id": [1, None, 3]})
    with pytest.raises(ValueError, match="null"):
        _load_source_ids(src, "spectrum_id")


def test_source_ids_duplicate_check(temp_dir):
    src = _write_parquet(temp_dir / "data.parquet", {"spectrum_id": [1, 1, 3]})
    with pytest.raises(ValueError, match="duplicate"):
        _load_source_ids(src, "spectrum_id")


def test_source_ids_missing_column(temp_dir):
    src = _write_parquet(temp_dir / "data.parquet", {"wrong_col": [1, 2]})
    with pytest.raises(ValueError, match="not found"):
        _load_source_ids(src, "spectrum_id")


# =========================================================================
# Annotation source tests
# =========================================================================


def _make_annotation_fixtures(
    temp_dir: Path,
    n_eligible: int = 10,
    n_classes: int = 3,
    true_rep: Any = True,
    false_rep: Any = False,
    id_mapping: Any = "identity",
    class_names: List[str] = None,
) -> Dict[str, Any]:
    """Create hermetic annotation data, manifest, target schema, and return paths."""
    if class_names is None:
        class_names = [f"class_{i}" for i in range(n_classes)]

    # Target schema
    schema_path = _write_json(temp_dir / "target_schema.json", class_names)
    schema_hash = _sha256_of_file(schema_path)

    # Annotation data
    ann_ids = list(range(n_eligible))
    ann_data: Dict[str, Any] = {"annotation_id": ann_ids}
    rng = np.random.RandomState(42)
    true_count = 0
    false_count = 0
    for c in class_names:
        vals = rng.binomial(1, 0.4, size=n_eligible).tolist()
        true_count += sum(vals)
        false_count += n_eligible - sum(vals)
        ann_data[c] = [true_rep if v else false_rep for v in vals]
    ann_path = _write_parquet(temp_dir / "annotations.parquet", ann_data)
    ann_sha = _sha256_of_file(ann_path)

    # Annotation manifest
    ann_manifest = {
        "annotation_data_path": str(ann_path),
        "annotation_data_sha256": ann_sha,
        "annotation_id_column": "annotation_id",
        "target_schema_hash": schema_hash,
        "true_representation": true_rep,
        "false_representation": false_rep,
        "target_columns": class_names,
        "id_mapping": id_mapping,
    }
    ann_manifest_path = _write_json(temp_dir / "ann_manifest.json", ann_manifest)
    ann_manifest_sha = _sha256_of_file(ann_manifest_path)

    return {
        "ann_manifest_path": ann_manifest_path,
        "ann_manifest_sha": ann_manifest_sha,
        "ann_data_path": ann_path,
        "schema_path": schema_path,
        "class_names": class_names,
        "true_count": true_count,
        "false_count": false_count,
    }


def test_annotation_manifest_sha_assertion(temp_dir):
    """Configured manifest_sha256 must match actual annotation manifest bytes."""
    fx = _make_annotation_fixtures(temp_dir, n_eligible=10)
    # Wrong SHA
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        config = PretrainedEncoderEnsembleConfig(
            mode="full_cross_validation",
            output_dir=str(temp_dir / "out"),
            target_schema_path=str(fx["schema_path"]),
            annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
                manifest_path=str(fx["ann_manifest_path"]),
                manifest_sha256="b" * 64,
            ),
            full_cross_validation=PretrainedEncoderFullCVConfig(
                source_split_manifest_path=str(temp_dir / "split.json"),
                pretrain_config_path=str(temp_dir / "p.yaml"),
                pretrain_source_manifest_path=str(temp_dir / "ps.json"),
                head_pretrain_config_path=str(temp_dir / "h.yaml"),
                head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
                finetune_config_path=str(temp_dir / "f.yaml"),
                finetune_source_manifest_path=str(temp_dir / "fs.json"),
                k_folds=3,
            ),
        )
        _load_and_verify_annotation_source(config)


def test_annotation_data_sha_assertion(temp_dir):
    """Annotation data SHA-256 must match manifest declaration."""
    fx = _make_annotation_fixtures(temp_dir)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=3,
        ),
    )
    # Corrupt the annotation data file
    fx["ann_data_path"].write_text("corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_verify_annotation_source(config)


def test_annotation_target_schema_mismatch(temp_dir):
    """Target schema hash must match annotation manifest declaration."""
    fx = _make_annotation_fixtures(temp_dir)
    # Corrupt schema
    fx["schema_path"].write_text(json.dumps(["wrong_class"]))
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=3,
        ),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_verify_annotation_source(config)


def test_annotation_non_boolean_representation(temp_dir):
    """Annotation values that don't match true/false representation must fail."""
    # Create annotation data with "yes"/"no" representation, then inject a bad value
    fx = _make_annotation_fixtures(temp_dir, true_rep="yes", false_rep="no",
                                     n_eligible=20, n_classes=2)
    # Manually corrupt one value to break the representation
    import polars as pl
    df = pl.read_parquet(fx["ann_data_path"])
    # Replace first value of class_0 with a different string
    col_name = "class_0"
    vals = df[col_name].to_list()
    if vals:
        vals[0] = "maybe"  # Not "yes" or "no"
    # Cast to string type to allow mixed content
    df = df.with_columns(pl.Series(col_name, vals, dtype=pl.Utf8))
    df.write_parquet(fx["ann_data_path"])
    # Update manifest SHA since data changed
    from src.training.pretrained_encoder_ensemble_manifests import _sha256_of_file
    new_data_sha = _sha256_of_file(fx["ann_data_path"])
    # Re-read the manifest to update
    import json as _json
    ann_manifest = _json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["annotation_data_sha256"] = new_data_sha
    fx["ann_manifest_path"].write_text(_json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=2,
        ),
    )
    # Build label matrix on eligible IDs with non-boolean values
    ann_data = _load_and_verify_annotation_source(config)
    eligible_ids = list(range(20))
    with pytest.raises(ValueError, match="does not match"):
        _build_label_matrix(
            ann_data, eligible_ids,
            min_examples_per_target=1, k_folds=2,
        )


def test_raw_label_feasibility(temp_dir):
    """Insufficient raw true/false labels must fail with class/count context."""
    fx = _make_annotation_fixtures(temp_dir, n_eligible=5, n_classes=2)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        tabpfn=PretrainedEncoderTabPFNConfig(
            max_context_size=100, min_examples_per_target=10,
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=3,
        ),
    )
    ann_data = _load_and_verify_annotation_source(config)
    eligible_ids = list(range(5))
    with pytest.raises(ValueError, match="insufficient|min_examples_per_target"):
        _build_label_matrix(
            ann_data, eligible_ids,
            min_examples_per_target=10, k_folds=3,
        )


def test_raw_label_positive_count_ge_k_folds(temp_dir):
    """Each class must have at least k_folds true labels."""
    fx = _make_annotation_fixtures(temp_dir, n_eligible=10, n_classes=2,
                                    true_rep=1, false_rep=0)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=20,  # more folds than positive samples
        ),
    )
    ann_data = _load_and_verify_annotation_source(config)
    eligible_ids = list(range(10))
    with pytest.raises(ValueError, match="k_folds"):
        _build_label_matrix(
            ann_data, eligible_ids,
            min_examples_per_target=1, k_folds=20,
        )


def test_missing_eligible_ids_in_annotation(temp_dir):
    """Eligible IDs missing from the annotation data must produce an error."""
    fx = _make_annotation_fixtures(temp_dir, n_eligible=5, n_classes=2)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=PretrainedEncoderFullCVConfig(
            source_split_manifest_path=str(temp_dir / "split.json"),
            pretrain_config_path=str(temp_dir / "p.yaml"),
            pretrain_source_manifest_path=str(temp_dir / "ps.json"),
            head_pretrain_config_path=str(temp_dir / "h.yaml"),
            head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
            finetune_config_path=str(temp_dir / "f.yaml"),
            finetune_source_manifest_path=str(temp_dir / "fs.json"),
            k_folds=3,
        ),
    )
    ann_data = _load_and_verify_annotation_source(config)
    # Ask for IDs that don't exist in annotation
    missing_ids = [100, 200]
    with pytest.raises(ValueError, match="no corresponding"):
        _build_label_matrix(
            ann_data, missing_ids,
            min_examples_per_target=1, k_folds=2,
        )


# =========================================================================
# Explicit mapping checksum tests (must require and verify sha256)
# =========================================================================


def _make_explicit_mapping_fixtures(
    temp_dir: Path,
    n_eligible: int = 10,
    n_classes: int = 2,
) -> Dict[str, Any]:
    """Create hermetic fixtures with explicit ID mapping."""
    class_names = [f"class_{i}" for i in range(n_classes)]

    # Target schema
    schema_path = _write_json(temp_dir / "target_schema.json", class_names)
    schema_hash = _sha256_of_file(schema_path)

    # Annotation data (with separate annotation IDs)
    ann_ids = list(range(100, 100 + n_eligible))  # annotation IDs: 100-109
    ann_data: Dict[str, Any] = {"annotation_id": ann_ids}
    rng = np.random.RandomState(42)
    for c in class_names:
        vals = rng.binomial(1, 0.4, size=n_eligible).tolist()
        ann_data[c] = vals
    ann_path = _write_parquet(temp_dir / "annotations.parquet", ann_data)
    ann_sha = _sha256_of_file(ann_path)

    # Mapping file: canonical_id 0..9 -> annotation_id 100..109
    mapping_data = {
        "canonical_id": list(range(n_eligible)),
        "annotation_id": list(range(100, 100 + n_eligible)),
    }
    mapping_path = _write_parquet(temp_dir / "mapping.parquet", mapping_data)
    mapping_sha = _sha256_of_file(mapping_path)

    # Annotation manifest with explicit id_mapping dict
    ann_manifest = {
        "annotation_data_path": str(ann_path),
        "annotation_data_sha256": ann_sha,
        "annotation_id_column": "annotation_id",
        "target_schema_hash": schema_hash,
        "true_representation": 1,
        "false_representation": 0,
        "target_columns": class_names,
        "id_mapping": {
            "path": str(mapping_path),
            "sha256": mapping_sha,
        },
    }
    ann_manifest_path = _write_json(temp_dir / "ann_manifest.json", ann_manifest)
    ann_manifest_sha = _sha256_of_file(ann_manifest_path)

    return {
        "ann_manifest_path": ann_manifest_path,
        "ann_manifest_sha": ann_manifest_sha,
        "ann_data_path": ann_path,
        "schema_path": schema_path,
        "mapping_path": mapping_path,
        "mapping_sha": mapping_sha,
        "class_names": class_names,
    }


def test_explicit_mapping_success(temp_dir):
    """Explicit mapping with correct sha256 must succeed."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    ann_data = _load_and_verify_annotation_source(config)
    assert ann_data["mapping_sha256"] == fx["mapping_sha"]


def test_explicit_mapping_missing_sha256(temp_dir):
    """Explicit mapping without sha256 must fail."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    # Remove sha256 from manifest id_mapping
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    del ann_manifest["id_mapping"]["sha256"]
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="sha256"):
        _load_and_verify_annotation_source(config)


def test_explicit_mapping_checksum_mismatch(temp_dir):
    """Explicit mapping with wrong sha256 must fail."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    # Corrupt sha256 in manifest
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["id_mapping"]["sha256"] = "b" * 64
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_verify_annotation_source(config)


def test_explicit_mapping_missing_mapping_file(temp_dir):
    """Explicit mapping with missing mapping file must fail."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    # Point to nonexistent mapping file
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["id_mapping"]["path"] = str(temp_dir / "nonexistent.parquet")
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(FileNotFoundError, match="mapping"):
        _load_and_verify_annotation_source(config)


def test_explicit_mapping_duplicate_canonical(temp_dir):
    """Mapping with duplicate canonical IDs must fail."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    # Create mapping with duplicate canonical_id
    bad_mapping = {
        "canonical_id": [0, 0, 2],
        "annotation_id": [100, 101, 102],
    }
    bad_path = _write_parquet(temp_dir / "bad_mapping.parquet", bad_mapping)
    bad_sha = _sha256_of_file(bad_path)
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["id_mapping"] = {"path": str(bad_path), "sha256": bad_sha}
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="duplicate canonical"):
        _load_and_verify_annotation_source(config)


def test_explicit_mapping_mapped_to_absent_row(temp_dir):
    """Mapping to an annotation ID not present in annotation data must fail."""
    fx = _make_explicit_mapping_fixtures(temp_dir)
    # Create mapping where annotation_id doesn't exist in annotation data
    bad_mapping = {
        "canonical_id": [0],
        "annotation_id": [999],  # ID 999 not in annotation data
    }
    bad_path = _write_parquet(temp_dir / "bad_mapping.parquet", bad_mapping)
    bad_sha = _sha256_of_file(bad_path)
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["id_mapping"] = {"path": str(bad_path), "sha256": bad_sha}
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="not found in annotation data"):
        _load_and_verify_annotation_source(config)


def test_explicit_mapping_unmapped_eligible_id(temp_dir):
    """Eligible ID not in mapping must fail during label matrix build."""
    fx = _make_explicit_mapping_fixtures(temp_dir, n_eligible=5)
    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    ann_data = _load_and_verify_annotation_source(config)
    # Ask for ID 999 which is not in the mapping
    with pytest.raises(ValueError, match="no corresponding"):
        _build_label_matrix(
            ann_data, [999],
            min_examples_per_target=1, k_folds=2,
        )


# =========================================================================
# Target columns ordering tests
# =========================================================================


def test_target_columns_missing_kv(temp_dir):
    """Annotation manifest without target_columns key must fail."""
    fx = _make_annotation_fixtures(temp_dir)
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    del ann_manifest["target_columns"]
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="target_columns"):
        _load_and_verify_annotation_source(config)


def test_target_columns_order_mismatch(temp_dir):
    """Target columns order must match target schema order exactly."""
    fx = _make_annotation_fixtures(temp_dir, n_classes=3)
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    # Reverse the order
    ann_manifest["target_columns"] = list(reversed(ann_manifest["target_columns"]))
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="ordering"):
        _load_and_verify_annotation_source(config)


def test_target_columns_physical_column_order_mismatch(temp_dir):
    """Annotation data column order must match target_columns as contiguous subsequence."""
    fx = _make_annotation_fixtures(temp_dir, n_classes=3)
    # Reorder columns in the parquet file (swap class_0 and class_1)
    import polars as pl
    df = pl.read_parquet(fx["ann_data_path"])
    # Create a new order: [annotation_id, class_1, class_0, class_2]
    cols = df.columns
    new_order = [cols[0], cols[2], cols[1], cols[3]]  # swap class_0 and class_1
    df = df.select(new_order)
    df.write_parquet(fx["ann_data_path"])
    # Update data SHA
    new_data_sha = _sha256_of_file(fx["ann_data_path"])
    ann_manifest = json.loads(fx["ann_manifest_path"].read_text())
    ann_manifest["annotation_data_sha256"] = new_data_sha
    fx["ann_manifest_path"].write_text(json.dumps(ann_manifest))
    fx["ann_manifest_sha"] = _sha256_of_file(fx["ann_manifest_path"])

    config = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        output_dir=str(temp_dir / "out"),
        target_schema_path=str(fx["schema_path"]),
        annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
            manifest_path=str(fx["ann_manifest_path"]),
            manifest_sha256=fx["ann_manifest_sha"],
        ),
        full_cross_validation=_make_minimal_cv(temp_dir),
    )
    with pytest.raises(ValueError, match="column order mismatch|contiguous subsequence"):
        _load_and_verify_annotation_source(config)


def _make_minimal_cv(temp_dir: Path) -> PretrainedEncoderFullCVConfig:
    return PretrainedEncoderFullCVConfig(
        source_split_manifest_path=str(temp_dir / "split.json"),
        pretrain_config_path=str(temp_dir / "p.yaml"),
        pretrain_source_manifest_path=str(temp_dir / "ps.json"),
        head_pretrain_config_path=str(temp_dir / "h.yaml"),
        head_pretrain_source_manifest_path=str(temp_dir / "hs.json"),
        finetune_config_path=str(temp_dir / "f.yaml"),
        finetune_source_manifest_path=str(temp_dir / "fs.json"),
        k_folds=3,
    )
