"""
Phase 1A — Strict configuration tests.

Hermetic: all fixtures are inline JSON/YAML strings; no external files.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest
import yaml

from src.configs.pretrained_encoder_ensemble import (
    PretrainedEncoderEnsembleConfig,
    PretrainedEncoderAnnotationSourceConfig,
    PretrainedEncoderTabPFNConfig,
    PretrainedEncoderFullCVConfig,
    PretrainedEncoderSingleCheckpointConfig,
)
from src.configs.definitions import load_yaml_to_dataclass


# =========================================================================
# Helpers
# =========================================================================


def _make_full_cv_yaml(**overrides) -> str:
    """Generate a valid full_cross_validation YAML string (absolute paths)."""
    base = {
        "pretrained_encoder_ensemble_config": {
            "stage": "pretrained_encoder_ensemble",
            "mode": "full_cross_validation",
            "output_dir": "/tmp/test_phase1_output",
            "target_schema_path": "/tmp/test_target_schema.json",
            "annotation_label_source": {
                "manifest_path": "/tmp/test_ann_manifest.json",
                "manifest_sha256": "a" * 64,
            },
            "finetuned_positive_threshold": 0.5,
            "tabpfn_positive_threshold": 0.5,
            "tabpfn": {
                "max_context_size": 10000,
                "min_examples_per_target": 2,
                "n_estimators": 8,
                "kv_cache": True,
            },
            "full_cross_validation": {
                "source_split_manifest_path": "/tmp/test_split.json",
                "pretrain_config_path": "/tmp/test_pretrain.yaml",
                "pretrain_source_manifest_path": "/tmp/test_pretrain_src.json",
                "head_pretrain_config_path": "/tmp/test_head.yaml",
                "head_pretrain_source_manifest_path": "/tmp/test_head_src.json",
                "finetune_config_path": "/tmp/test_finetune.yaml",
                "finetune_source_manifest_path": "/tmp/test_finetune_src.json",
                "k_folds": 5,
                "outer_splitting_method": "multilabel_stratified",
                "outer_seed": 0,
                "inner_splitting_method": "multilabel_stratified",
                "inner_validation_fraction": 0.15,
                "inner_seed": 0,
            },
        }
    }
    # Apply overrides as dotted keys into the nested dict
    for key, value in overrides.items():
        parts = key.split(".")
        d = base["pretrained_encoder_ensemble_config"]
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = value
    return yaml.dump(base, default_flow_style=False)


def _write_and_load(yaml_str: str, strict: bool = True) -> PretrainedEncoderEnsembleConfig:
    """Write YAML to temp file and load it."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_str)
        tmp = f.name
    try:
        return load_yaml_to_dataclass(Path(tmp), PretrainedEncoderEnsembleConfig, strict=strict)
    finally:
        Path(tmp).unlink(missing_ok=True)


# =========================================================================
# Strict YAML root tests
# =========================================================================


def test_null_yaml_root_rejected():
    """Strict mode must reject a null/empty YAML root."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("")
        tmp = f.name
    try:
        with pytest.raises(TypeError, match="None|null"):
            load_yaml_to_dataclass(Path(tmp), PretrainedEncoderEnsembleConfig, strict=True)
    finally:
        Path(tmp).unlink(missing_ok=True)


def test_scalar_yaml_root_rejected():
    """Strict mode must reject a scalar YAML root."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("hello")
        tmp = f.name
    try:
        with pytest.raises(TypeError, match="mapping"):
            load_yaml_to_dataclass(Path(tmp), PretrainedEncoderEnsembleConfig, strict=True)
    finally:
        Path(tmp).unlink(missing_ok=True)


def test_list_yaml_root_rejected():
    """Strict mode must reject a list/sequence YAML root."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("- one\n- two")
        tmp = f.name
    try:
        with pytest.raises(TypeError, match="mapping"):
            load_yaml_to_dataclass(Path(tmp), PretrainedEncoderEnsembleConfig, strict=True)
    finally:
        Path(tmp).unlink(missing_ok=True)


# =========================================================================
# Unknown key rejection tests
# =========================================================================


def test_root_unknown_key_rejected():
    """Unknown keys at the root level (outside the wrapper) must fail in strict mode."""
    yaml_str = yaml.dump({
        "pretrained_encoder_ensemble_config": {
            "stage": "pretrained_encoder_ensemble",
            "mode": "full_cross_validation",
            "output_dir": "/tmp/test",
            "target_schema_path": "/tmp/schema.json",
            "annotation_label_source": {
                "manifest_path": "/tmp/ann.json",
                "manifest_sha256": "a" * 64,
            },
            "full_cross_validation": _minimal_cv_dict(),
        },
        "some_unknown_key": "should_fail",
    })
    with pytest.raises(ValueError, match="unknown key"):
        _write_and_load(yaml_str)


def _minimal_cv_dict() -> dict:
    return {
        "source_split_manifest_path": "/tmp/s.json",
        "pretrain_config_path": "/tmp/p.yaml",
        "pretrain_source_manifest_path": "/tmp/ps.json",
        "head_pretrain_config_path": "/tmp/h.yaml",
        "head_pretrain_source_manifest_path": "/tmp/hs.json",
        "finetune_config_path": "/tmp/f.yaml",
        "finetune_source_manifest_path": "/tmp/fs.json",
        "k_folds": 5,
    }


def test_nested_unknown_key_rejected():
    """Unknown keys at nested dataclass levels must be rejected."""
    cfg_dict = {
        "stage": "pretrained_encoder_ensemble",
        "mode": "full_cross_validation",
        "output_dir": "/tmp/test",
        "target_schema_path": "/tmp/schema.json",
        "annotation_label_source": {
            "manifest_path": "/tmp/ann.json",
            "manifest_sha256": "a" * 64,
        },
        "full_cross_validation": _minimal_cv_dict(),
        "tabpfn": {
            "max_context_size": 10000,
            "min_examples_per_target": 2,
            "n_estimators": 8,
            "kv_cache": True,
            "unknown_tabpfn_key": 42,
        },
    }
    yaml_str = yaml.dump({"pretrained_encoder_ensemble_config": cfg_dict})
    with pytest.raises((ValueError, TypeError), match="Unknown field|unknown"):
        _write_and_load(yaml_str)


# =========================================================================
# Config constraint tests
# =========================================================================


def test_valid_full_cv_config():
    """A well-formed full_cross_validation config must load successfully."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        # Write a minimal valid config without referencing files (post_init won't check existence)
        cfg = PretrainedEncoderEnsembleConfig(
            mode="full_cross_validation",
            output_dir="/tmp/valid_test_out",
            target_schema_path="/tmp/schema.json",
            annotation_label_source=PretrainedEncoderAnnotationSourceConfig(
                manifest_path="/tmp/ann.json",
                manifest_sha256="a" * 64,
            ),
            full_cross_validation=PretrainedEncoderFullCVConfig(
                source_split_manifest_path="/tmp/s.json",
                pretrain_config_path="/tmp/p.yaml",
                pretrain_source_manifest_path="/tmp/ps.json",
                head_pretrain_config_path="/tmp/h.yaml",
                head_pretrain_source_manifest_path="/tmp/hs.json",
                finetune_config_path="/tmp/f.yaml",
                finetune_source_manifest_path="/tmp/fs.json",
                k_folds=5,
            ),
        )
        assert cfg.mode == "full_cross_validation"
        assert cfg.full_cross_validation is not None
        assert cfg.full_cross_validation.k_folds == 5
        assert cfg.single_checkpoint is None
        assert cfg.get_config_hash()
        assert len(cfg.get_config_hash()) == 64  # full SHA-256


def _valid_als() -> PretrainedEncoderAnnotationSourceConfig:
    return PretrainedEncoderAnnotationSourceConfig(
        manifest_path="/tmp/ann.json",
        manifest_sha256="a" * 64,
    )


def _make_minimal_cv() -> PretrainedEncoderFullCVConfig:
    return PretrainedEncoderFullCVConfig(
        source_split_manifest_path="/tmp/s.json",
        pretrain_config_path="/tmp/p.yaml",
        pretrain_source_manifest_path="/tmp/ps.json",
        head_pretrain_config_path="/tmp/h.yaml",
        head_pretrain_source_manifest_path="/tmp/hs.json",
        finetune_config_path="/tmp/f.yaml",
        finetune_source_manifest_path="/tmp/fs.json",
        k_folds=5,
    )


def test_inactive_mode_block_rejected():
    """Inactive mode block (full_cross_validation present when mode=single_checkpoint) must fail."""
    with pytest.raises(ValueError, match="inactive mode block"):
        PretrainedEncoderEnsembleConfig(
            mode="single_checkpoint",
            single_checkpoint=None,
            annotation_label_source=_valid_als(),
            full_cross_validation=_make_minimal_cv(),
        )


def test_missing_active_block_rejected():
    """Missing active block (single_checkpoint=None when mode=single_checkpoint) must fail."""
    with pytest.raises(ValueError, match="single_checkpoint block is required"):
        PretrainedEncoderEnsembleConfig(
            mode="single_checkpoint",
            single_checkpoint=None,
            annotation_label_source=_valid_als(),
        )


# =========================================================================
# Threshold tests
# =========================================================================


def test_threshold_range():
    """Thresholds must be in [0, 1] and not bool, NaN, or Inf."""
    _als = _valid_als()
    _cv = _make_minimal_cv()

    # valid
    cfg = PretrainedEncoderEnsembleConfig(
        mode="full_cross_validation",
        annotation_label_source=_als,
        finetuned_positive_threshold=0.0,
        tabpfn_positive_threshold=1.0,
        full_cross_validation=_cv,
    )
    assert cfg.finetuned_positive_threshold == 0.0
    assert cfg.tabpfn_positive_threshold == 1.0

    # out of range
    for val in [-0.1, 1.5]:
        with pytest.raises(ValueError, match="must be in"):
            PretrainedEncoderEnsembleConfig(
                mode="full_cross_validation",
                annotation_label_source=_als,
                finetuned_positive_threshold=val,
                full_cross_validation=_cv,
            )

    # bool rejected
    with pytest.raises(ValueError, match="bool"):
        PretrainedEncoderEnsembleConfig(
            mode="full_cross_validation",
            annotation_label_source=_als,
            finetuned_positive_threshold=True,  # type: ignore[arg-type]
            full_cross_validation=_cv,
        )

    # NaN rejected
    with pytest.raises(ValueError, match="finite"):
        PretrainedEncoderEnsembleConfig(
            mode="full_cross_validation",
            annotation_label_source=_als,
            finetuned_positive_threshold=math.nan,
            full_cross_validation=_cv,
        )

    # Inf rejected
    with pytest.raises(ValueError, match="finite"):
        PretrainedEncoderEnsembleConfig(
            mode="full_cross_validation",
            annotation_label_source=_als,
            finetuned_positive_threshold=math.inf,
            full_cross_validation=_cv,
        )


# =========================================================================
# TabPFN constraint tests
# =========================================================================


def test_tabpfn_constraints():
    """TabPFN config must have valid scalar/boolean values."""
    # min_examples_per_target < 1
    with pytest.raises(ValueError, match="min_examples_per_target"):
        PretrainedEncoderTabPFNConfig(min_examples_per_target=0)

    # n_estimators < 1
    with pytest.raises(ValueError, match="n_estimators"):
        PretrainedEncoderTabPFNConfig(n_estimators=0)

    # max_context_size < 2 * min_examples_per_target
    with pytest.raises(ValueError, match="max_context_size"):
        PretrainedEncoderTabPFNConfig(max_context_size=3, min_examples_per_target=2)

    # kv_cache must be bool
    with pytest.raises(ValueError, match="kv_cache"):
        PretrainedEncoderTabPFNConfig(kv_cache=1)  # type: ignore[arg-type]


# =========================================================================
# Splitter tests
# =========================================================================


def test_splitters_must_be_multilabel_stratified():
    """Both splitting methods must be exactly multilabel_stratified."""
    for method_key, bad_val in [
        ("outer_splitting_method", "random"),
        ("inner_splitting_method", "mces_stratified"),
    ]:
        kwargs = {
            "source_split_manifest_path": "/tmp/s.json",
            "pretrain_config_path": "/tmp/p.yaml",
            "pretrain_source_manifest_path": "/tmp/ps.json",
            "head_pretrain_config_path": "/tmp/h.yaml",
            "head_pretrain_source_manifest_path": "/tmp/hs.json",
            "finetune_config_path": "/tmp/f.yaml",
            "finetune_source_manifest_path": "/tmp/fs.json",
            "k_folds": 5,
            method_key: bad_val,
        }
        with pytest.raises(ValueError, match="multilabel_stratified"):
            PretrainedEncoderFullCVConfig(**kwargs)


# =========================================================================
# SHA-256 format test
# =========================================================================


def test_annotation_sha256_format():
    """manifest_sha256 must be 64 lowercase hex characters."""
    # Wrong length
    with pytest.raises(ValueError, match="64 lowercase"):
        PretrainedEncoderAnnotationSourceConfig(
            manifest_path="/tmp/ann.json",
            manifest_sha256="too_short",
        )
    # Uppercase
    with pytest.raises(ValueError, match="64 lowercase"):
        PretrainedEncoderAnnotationSourceConfig(
            manifest_path="/tmp/ann.json",
            manifest_sha256="A" + "b" * 63,
        )


# =========================================================================
# Single-checkpoint distinctness test
# =========================================================================


def test_single_checkpoint_distinct():
    """finetune and pretrained_encoder checkpoints must be distinct."""
    with pytest.raises(ValueError, match="distinct"):
        PretrainedEncoderSingleCheckpointConfig(
            finetune_checkpoint_path="/tmp/same.ckpt",
            pretrained_encoder_checkpoint_path="/tmp/same.ckpt",
            context_split_manifest_path="/tmp/ctx.json",
            test_split_manifest_path="/tmp/test.json",
        )


# =========================================================================
# YAML-relative path resolution tests
# =========================================================================


def _make_minimal_cv_dict_rel() -> dict:
    return {
        "source_split_manifest_path": "split.json",
        "pretrain_config_path": "p.yaml",
        "pretrain_source_manifest_path": "ps.json",
        "head_pretrain_config_path": "h.yaml",
        "head_pretrain_source_manifest_path": "hs.json",
        "finetune_config_path": "f.yaml",
        "finetune_source_manifest_path": "fs.json",
        "k_folds": 5,
    }


def test_yaml_relative_paths_resolved(temp_dir):
    """Relative paths must be resolved from YAML parent directory."""
    config_dir = temp_dir / "configs"
    config_dir.mkdir()
    yaml_path = config_dir / "ensemble.yaml"

    yaml_data = {
        "pretrained_encoder_ensemble_config": {
            "stage": "pretrained_encoder_ensemble",
            "mode": "full_cross_validation",
            "output_dir": "output/run_001",
            "target_schema_path": "targets/schema.json",
            "annotation_label_source": {
                "manifest_path": "ann/manifest.json",
                "manifest_sha256": "a" * 64,
            },
            "full_cross_validation": _make_minimal_cv_dict_rel(),
        }
    }
    yaml_path.write_text(yaml.dump(yaml_data))

    config = load_yaml_to_dataclass(yaml_path, PretrainedEncoderEnsembleConfig, strict=True)

    # All paths must be resolved to absolute under config_dir
    assert config.output_dir == str((config_dir / "output/run_001").resolve())
    assert config.target_schema_path == str((config_dir / "targets/schema.json").resolve())
    assert config.annotation_label_source.manifest_path == str(
        (config_dir / "ann/manifest.json").resolve()
    )

    cv = config.full_cross_validation
    assert cv.source_split_manifest_path == str((config_dir / "split.json").resolve())
    assert cv.pretrain_config_path == str((config_dir / "p.yaml").resolve())
    assert cv.pretrain_source_manifest_path == str((config_dir / "ps.json").resolve())
    assert cv.head_pretrain_config_path == str((config_dir / "h.yaml").resolve())
    assert cv.head_pretrain_source_manifest_path == str((config_dir / "hs.json").resolve())
    assert cv.finetune_config_path == str((config_dir / "f.yaml").resolve())
    assert cv.finetune_source_manifest_path == str((config_dir / "fs.json").resolve())


def test_yaml_absolute_paths_preserved(temp_dir):
    """Absolute paths must remain unchanged after resolution."""
    config_dir = temp_dir / "configs"
    config_dir.mkdir()
    yaml_path = config_dir / "ensemble.yaml"

    yaml_data = {
        "pretrained_encoder_ensemble_config": {
            "stage": "pretrained_encoder_ensemble",
            "mode": "full_cross_validation",
            "output_dir": "/absolute/output",
            "target_schema_path": "/absolute/schema.json",
            "annotation_label_source": {
                "manifest_path": "/absolute/ann.json",
                "manifest_sha256": "a" * 64,
            },
            "full_cross_validation": _minimal_cv_dict(),
        }
    }
    yaml_path.write_text(yaml.dump(yaml_data))

    config = load_yaml_to_dataclass(yaml_path, PretrainedEncoderEnsembleConfig, strict=True)

    assert config.output_dir == "/absolute/output"
    assert config.target_schema_path == "/absolute/schema.json"
    assert config.annotation_label_source.manifest_path == "/absolute/ann.json"


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)
