import json
from types import SimpleNamespace

import polars as pl
import pytest

from src.data import cache_validation
from src.data.cache_validation import validate_existing_token_data
from src.data.canonical_mass import CANONICAL_MASS_POLICY_VERSION


def _empty_base():
    return pl.DataFrame(
        {
            "mol_label": pl.Series([], dtype=pl.UInt32),
            "smiles": pl.Series([], dtype=pl.String),
            "precursor_mz": pl.Series([], dtype=pl.Float64),
            "canonical_mass": pl.Series([], dtype=pl.Float64),
        }
    )


def test_token_validation_accepts_intentional_empty_optional_splits(tmp_path, monkeypatch):
    split_dir = tmp_path / "splits"
    lmdb_dir = split_dir / "lmdb"
    split_dir.mkdir()
    lmdb_dir.mkdir()
    train = pl.DataFrame({
        "mol_label": [1], "spectrum_id": [10], "base_inchikey": ["A"],
        "precursor_mz": [100.0],
    })
    empty = pl.DataFrame({
        "mol_label": pl.Series([], dtype=pl.Int64),
        "spectrum_id": pl.Series([], dtype=pl.Int64),
        "base_inchikey": pl.Series([], dtype=pl.String),
        "precursor_mz": pl.Series([], dtype=pl.Float64),
    })
    train.write_parquet(split_dir / "train_base.parquet")
    for split in ("val", "test"):
        empty.write_parquet(split_dir / f"{split}_base.parquet")
    train.write_parquet(lmdb_dir / "train.parquet")
    (lmdb_dir / "train_meta.json").write_text(json.dumps({"total": 1}))
    lmdb_paths = {}
    for split in ("train", "val", "test"):
        path = lmdb_dir / f"{split}.lmdb"
        if split == "train":
            path.touch()
        lmdb_paths[split] = path
    full_tokens = lmdb_dir / "full_tokens.lmdb"
    full_tokens.touch()
    monkeypatch.setattr(
        cache_validation,
        "_count_token_lmdb_entries",
        lambda path: {"train.lmdb": 1, "full_tokens.lmdb": 1}[path.name],
    )
    monkeypatch.setattr(cache_validation, "validate_schema", lambda *args: [])

    result = validate_existing_token_data(
        lmdb_dir, lmdb_paths, full_tokens,
        SimpleNamespace(formula_length=7, fingerprint_params=None, splitting_method="random"), "all_classes",
    )

    assert result["logical_empty_splits"] == ["val", "test"]
    assert result["valid"]["val_parquet"] is True
    assert result["valid"]["val_lmdb"] is True
    assert result["valid"]["test_meta"] is True
    assert result["needs_full_regeneration"] is False


def test_token_validation_marks_count_mismatches_invalid(tmp_path, monkeypatch):
    split_dir = tmp_path / "splits"
    lmdb_dir = split_dir / "lmdb"
    split_dir.mkdir()
    lmdb_dir.mkdir()
    frame = pl.DataFrame({
        "mol_label": [1],
        "spectrum_id": [10],
        "base_inchikey": ["A"],
        "precursor_mz": [100.0],
    })
    for split in ("train", "val", "test"):
        frame.write_parquet(split_dir / f"{split}_base.parquet")
        frame.write_parquet(lmdb_dir / f"{split}.parquet")
        (lmdb_dir / f"{split}_meta.json").write_text(json.dumps({"total": 1}))

    lmdb_paths = {}
    for split in ("train", "val", "test"):
        path = lmdb_dir / f"{split}.lmdb"
        path.touch()
        lmdb_paths[split] = path
    full_tokens = lmdb_dir / "full_tokens.lmdb"
    full_tokens.touch()
    counts = {"train.lmdb": 2, "val.lmdb": 1, "test.lmdb": 1, "full_tokens.lmdb": 3}
    monkeypatch.setattr(
        cache_validation,
        "_count_token_lmdb_entries",
        lambda path: counts[path.name],
    )
    monkeypatch.setattr(cache_validation, "validate_schema", lambda *args: [])

    result = validate_existing_token_data(
        lmdb_dir,
        lmdb_paths,
        full_tokens,
        SimpleNamespace(formula_length=7, fingerprint_params=None, splitting_method="random"),
        "all_classes",
    )

    assert result["valid"]["train_parquet"] is False
    assert result["valid"]["train_lmdb"] is False
    assert result["valid"]["train_meta"] is False
    assert "train_count_mismatch" in result["invalid_reasons"]
    assert "train_meta_mismatch" in result["invalid_reasons"]
    assert result["needs_full_regeneration"] is True
