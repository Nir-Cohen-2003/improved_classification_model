from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data import dataset_splitting as splitting
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import read_and_validate


def _ann(index=None):
    values = [0.0] * len(FLAT_CLASSES)
    if index is not None:
        values[index] = 1.0
    return values


def test_primary_strata_and_manifest_are_molecule_based(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    rows = [
        {"base_inchikey": "A", "smiles": "CC", "universal_all_classes": _ann(1)},
        {"base_inchikey": "A", "smiles": "CC", "universal_all_classes": _ann(0)},
        {"base_inchikey": "B", "smiles": "CCC", "universal_all_classes": _ann(0)},
        {"base_inchikey": "F", "smiles": "CCN", "universal_all_classes": _ann(1)},
        {"base_inchikey": "C", "smiles": "CCCC", "universal_all_classes": _ann()},
        {"base_inchikey": "D", "smiles": "CCCCC", "universal_all_classes": _ann()},
        {"base_inchikey": "E", "smiles": "CCCCCC", "universal_all_classes": _ann()},
    ]
    pl.DataFrame(rows, schema={
        "base_inchikey": pl.String,
        "smiles": pl.String,
        "universal_all_classes": pl.Array(pl.Float64, len(FLAT_CLASSES)),
    }).write_parquet(source)

    monkeypatch.setattr(
        splitting.bblean,
        "fps_from_smiles",
        lambda smiles, **kwargs: np.zeros((len(smiles), (kwargs["n_features"] + 7) // 8), dtype=np.uint8),
    )

    class SingletonBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]

        def get_cluster_mol_ids(self, sort=True):
            return [[index] for index in range(self.count)]

    monkeypatch.setattr(splitting.bblean, "BitBirch", lambda **kwargs: SingletonBitBirch())
    split_dir = tmp_path / "bitbirch"
    result = splitting.split_by_bitbirch_stratified(
        source, split_dir, test_fraction=0.2, validate_fraction=0.2, bitbirch_fp_size=8,
    )

    assert result.source_molecule_count == 6
    assert result.train_base_path == split_dir / "train_base.parquet"
    manifest = read_and_validate(split_dir, expected_config={
        "seed": 42,
        "test_fraction": 0.2,
        "validate_fraction": 0.2,
        "bitbirch_threshold": 0.3,
        "bitbirch_fp_kind": "ecfp4",
        "bitbirch_fp_size": 8,
        "bitbirch_branching_factor": 50,
        "bitbirch_tolerance": 0.8,
    })
    assert manifest["schema"] == "primary-class-bitbirch-molecule-allocation-v3"
    assert manifest["subset_outcomes"]["0"]["outcome"] == "label_aware_fallback_gt_50_percent"
    assert manifest["subset_outcomes"]["1"]["outcome"] == "label_aware_fallback_gt_50_percent"
    assigned = {
        key: fold
        for fold, name in enumerate(("train", "val", "test"))
        for key in pl.read_parquet(split_dir / f"{name}_base.parquet")["base_inchikey"].unique().to_list()
        for fold in [fold]
    }
    original_train = pl.read_parquet(split_dir / "train_base.parquet")
    donor = next(
        pl.read_parquet(split_dir / f"{name}_base.parquet").head(1)
        for name in ("val", "test")
        if (split_dir / f"{name}_base.parquet").exists()
        and pl.read_parquet(split_dir / f"{name}_base.parquet").height > 0
    )
    pl.concat([original_train, donor]).write_parquet(split_dir / "train_base.parquet")
    with pytest.raises(ValueError, match="overlap molecule key"):
        read_and_validate(split_dir)
    original_train.write_parquet(split_dir / "train_base.parquet")
    monkeypatch.setattr(
        pl,
        "read_parquet",
        lambda *args, **kwargs: pytest.fail("manifest validation must use lazy scans"),
    )
    assert read_and_validate(split_dir)["assignment_digest"] == manifest["assignment_digest"]
    assert set(assigned) == {"A", "B", "C", "D", "E", "F"}
    assert len(assigned) == 6
