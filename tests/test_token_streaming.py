from types import SimpleNamespace

import polars as pl
import pytest

from src.data import lmdb_token_ops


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
