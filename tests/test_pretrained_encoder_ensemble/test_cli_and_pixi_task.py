"""
Phase 1D — CLI and Pixi task tests.

Hermetic: no external config files; uses temporary paths.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml
import tomllib


# =========================================================================
# Pixi task configuration test
# =========================================================================


def test_pixi_task_no_default_config():
    """The pixi task must NOT reference a nonexistent default config."""
    pixi_toml = Path(__file__).parents[2] / "pixi.toml"
    assert pixi_toml.exists(), f"pixi.toml not found at {pixi_toml}"

    text = pixi_toml.read_text()
    # Parse TOML
    data = tomllib.loads(text)
    tasks = data.get("tasks", {})
    ensemble_task = tasks.get("pretrained-encoder-ensemble-build-manifests", None)
    assert ensemble_task is not None, (
        "pretrained-encoder-ensemble-build-manifests task not found in pixi.toml"
    )

    # The task must be a table (dict) with args
    assert "args" in ensemble_task, (
        "pretrained-encoder-ensemble-build-manifests must use args syntax "
        "(required --config argument)"
    )
    cmd = ensemble_task.get("cmd", "")
    assert "--config {{ config }}" in cmd, (
        f"Task cmd must use --config {{{{ config }}}} argument, got: {cmd}"
    )

    # Ensure no default config path exists
    default_config = Path("configs/pretrained_encoder_ensemble/default.yaml")
    assert not default_config.exists(), (
        f"Default config {default_config} should not exist. "
        f"The pixi task requires an explicit --config argument."
    )


# =========================================================================
# CLI help test
# =========================================================================


def test_cli_help():
    """--help must display usage information."""
    result = subprocess.run(
        [sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"CLI --help failed: {result.stderr}"
    assert "Phase 1" in result.stdout
    assert "--config" in result.stdout


def test_cli_requires_config():
    """Running without --config must fail."""
    result = subprocess.run(
        [sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0, "CLI should fail without --config"
    assert "required" in result.stderr.lower()


def test_cli_config_path_resolution():
    """Passing a nonexistent config path must fail with a clear error."""
    result = subprocess.run(
        [
            sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests",
            "--config", "/nonexistent/path/config.yaml",
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode != 0
    assert "not found" in result.stderr.lower() or "exist" in result.stderr.lower()


# =========================================================================
# CLI with broken YAML test
# =========================================================================


def test_cli_strict_mode_rejects_unknown_keys():
    """CLI in strict mode must reject unknown YAML keys."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump({
            "pretrained_encoder_ensemble_config": {
                "stage": "pretrained_encoder_ensemble",
                "mode": "full_cross_validation",
                "output_dir": "/tmp/out",
                "target_schema_path": "/tmp/schema.json",
                "annotation_label_source": {
                    "manifest_path": "/tmp/ann.json",
                    "manifest_sha256": "a" * 64,
                },
                "tabular_backend": "tabpfn",  # rejected legacy key
                "full_cross_validation": {
                    "source_split_manifest_path": "/tmp/s.json",
                    "pretrain_config_path": "/tmp/p.yaml",
                    "pretrain_source_manifest_path": "/tmp/ps.json",
                    "head_pretrain_config_path": "/tmp/h.yaml",
                    "head_pretrain_source_manifest_path": "/tmp/hs.json",
                    "finetune_config_path": "/tmp/f.yaml",
                    "finetune_source_manifest_path": "/tmp/fs.json",
                    "k_folds": 5,
                },
            }
        }, f)
        tmp = f.name
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests",
                "--config", tmp,
            ],
            capture_output=True, text=True, timeout=30,
        )
        # Must fail with an error about unknown key
        assert result.returncode != 0, "CLI should reject unknown keys"
        assert "Unknown field" in result.stderr or "unknown" in result.stderr.lower()
    finally:
        Path(tmp).unlink(missing_ok=True)


# =========================================================================
# CLI override rejection test
# =========================================================================


def test_cli_rejects_output_dir_override():
    """The Phase 1 CLI must NOT accept --output-dir (removed override)."""
    result = subprocess.run(
        [
            sys.executable, "-m", "src.training.pretrained_encoder_ensemble_manifests",
            "--help",
        ],
        capture_output=True, text=True, timeout=30,
    )
    # The help should not mention --output-dir
    assert "--output-dir" not in result.stdout, (
        "--output-dir override was removed; it must not appear in help"
    )
    assert "--annotation-source" not in result.stdout, (
        "--annotation-source override was removed; it must not appear in help"
    )
