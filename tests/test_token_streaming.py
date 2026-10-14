from types import SimpleNamespace
from pathlib import Path

import polars as pl
import pytest

from src.data import lmdb_token_ops
from src.data import token_datamodule


class _FakeTokenWriter:
    instances = []

    def __init__(self, path, formula_length, mask_logic, store_mask, write_batch_size):
        self.rows = []
        self.path = path
        self.__class__.instances.append(self)

    def write_chunk(self, frame):
        self.rows.extend(frame["spectrum_id"].to_list())

    def finalize(self):
        return len(self.rows)


def _config():
    return SimpleNamespace(formula_length=2, store_mask=False)


def test_train_dataloaders_use_nonpersistent_forkserver_workers(monkeypatch, tmp_path):
    """All train-loader variants keep workers only for an active iteration."""
    captured = []

    class FakeLoader:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset
            self.kwargs = kwargs

    class FakeSampler:
        num_unique_molecules = 2

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(token_datamodule, "DataLoader", FakeLoader)
    monkeypatch.setattr(token_datamodule, "ManagedDataLoader", FakeLoader)
    monkeypatch.setattr(token_datamodule, "MoleculeGroupingBatchSampler", FakeSampler)
    monkeypatch.setattr(token_datamodule, "MoleculeExclusiveSampler", FakeSampler)
    monkeypatch.setattr(
        token_datamodule.pl,
        "read_parquet",
        lambda *args, **kwargs: pl.DataFrame({"mol_label": [1]}),
    )

    engine = token_datamodule.TokenDataEngine.__new__(token_datamodule.TokenDataEngine)
    engine.datasets = {"train": SimpleNamespace(collate=lambda batch: batch)}
    import weakref
    engine._loader_iterators = weakref.WeakSet()
    engine._associations = {"train": SimpleNamespace(mol_label=(1,), spectrum_id=(1,))}
    engine.batch_size = 2
    engine.lmdb_dir = Path(tmp_path)
    engine.lmdb_dir.joinpath("train.parquet").touch()

    for pooling_strategy, barlow_exclusive_batches in (("mean", False), (None, True), (None, False)):
        engine.pooling_strategy = pooling_strategy
        engine.barlow_exclusive_batches = barlow_exclusive_batches
        captured.append(engine.train_dataloader().kwargs)

    assert len(captured) == 3
    for kwargs in captured:
        assert kwargs["num_workers"] == 4
        assert kwargs["prefetch_factor"] == 4
        assert kwargs["pin_memory"] is True
        assert kwargs["persistent_workers"] is False
        assert kwargs["multiprocessing_context"] == "forkserver"


def test_full_token_parquet_scan_preserves_order_across_batches(tmp_path, monkeypatch):
    source = tmp_path / "base_dataset.parquet"
    pl.DataFrame(
        {
            "spectrum_id": [10, 11, 12, 13, 14],
            "precursor_formula_array": pl.Series(
                [[1, 2]] * 5, dtype=pl.Array(pl.Int32, 2)
            ),
        }
    ).write_parquet(source)
    monkeypatch.setattr(lmdb_token_ops.token_loader, "TokenWriter", _FakeTokenWriter)
    monkeypatch.setattr(
        pl,
        "read_parquet",
        lambda *args, **kwargs: pytest.fail("full token construction must not read eagerly"),
    )
    _FakeTokenWriter.instances.clear()

    lmdb_token_ops.build_full_tokens_from_parquet(
        source, _config(), tmp_path / "full_tokens.lmdb", mask_logic="none",
        dataprep_batch_size=2,
    )

    assert _FakeTokenWriter.instances[0].rows == [10, 11, 12, 13, 14]


def test_full_token_parquet_scan_validates_scalar_row_count(tmp_path, monkeypatch):
    source = tmp_path / "base_dataset.parquet"
    pl.DataFrame({"spectrum_id": [1, 2]}).write_parquet(source)

    class WrongCountWriter(_FakeTokenWriter):
        def finalize(self):
            return len(self.rows) - 1

    monkeypatch.setattr(lmdb_token_ops.token_loader, "TokenWriter", WrongCountWriter)
    with pytest.raises(ValueError, match="expected_rows=2.*recorded_rows=1"):
        lmdb_token_ops.build_full_tokens_from_parquet(
            source, _config(), tmp_path / "full_tokens.lmdb", mask_logic="none",
            dataprep_batch_size=1,
        )
