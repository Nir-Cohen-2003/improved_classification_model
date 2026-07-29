from types import SimpleNamespace

import polars as pl
import pytest

from src.data.canonical_mass import add_canonical_mass, canonical_mass_map
from src.data.canonical_mass import CANONICAL_MASS_POLICY_VERSION
from src.data.class_mass_policy import (
    mask_all_classes_vector,
    mask_single_class_vector,
    resolve_all_class_max_mass,
    resolve_single_class_max_mass,
    validate_configured_mass_values,
)
from src.data.token_datamodule import _mass_mask_universal_classes
from src.data import mol_annotation


def _config(maxes=None, elemental=None):
    return SimpleNamespace(per_class_max_mass=maxes, per_class_elemental_bounds=elemental)


def test_precursor_mass_is_minimum_and_broadcast():
    frame = pl.DataFrame({"mol_label": [1, 1, 2], "precursor_mz": [20.0, 10.0, 30.0]})
    assert canonical_mass_map(frame).sort("mol_label")["canonical_mass"].to_list() == [10.0, 30.0]
    assert add_canonical_mass(frame)["canonical_mass"].to_list() == [10.0, 10.0, 30.0]


def test_exact_mass_and_mw_are_ignored():
    frame = pl.DataFrame({"mol_label": [1, 1], "precursor_mz": [20.0, 10.0], "exact_mass": [1.0, 2.0], "MW": [3.0, 4.0]})
    assert canonical_mass_map(frame)["canonical_mass"].to_list() == [10.0]


@pytest.mark.parametrize("value", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_precursor_mass_fails(value):
    with pytest.raises(ValueError, match="precursor_mz.*finite and positive"):
        canonical_mass_map(pl.DataFrame({"mol_label": [7], "precursor_mz": [value]}))


def test_missing_precursor_mass_has_diagnostic():
    with pytest.raises(ValueError, match="precursor_mz.*available columns"):
        canonical_mass_map(pl.DataFrame({"mol_label": [7]}))


def test_all_class_precedence_and_inclusive_boundary():
    cfg = _config({"cathines": 500.0, "cathinone": 600.0}, {"cathines": {"max_mass": 550.0}, "cathinone": {"max_mass": 700.0}})
    mapping = {"cathines": "cathines", "cathinone": "cathines"}
    assert resolve_all_class_max_mass(cfg, "cathines", mapping) == 500.0
    assert resolve_all_class_max_mass(cfg, "cathinone", mapping) == 600.0
    assert mask_all_classes_vector([1, 1], 500.0, ["cathines", "cathinone"], [500.0, 400.0]) == [1.0, 0.0]


def test_mass_aware_all_classes_masks_natively_and_preserves_array_abi(monkeypatch):
    raw = pl.Series(
        "raw",
        [[1.0, 1.0], [1.0, 1.0]],
        dtype=pl.Array(pl.Float32, shape=(2,)),
    )
    monkeypatch.setattr(mol_annotation, "is_all_classes_polars", lambda _: raw)
    cfg = _config({"cathinone": 10.0})

    masked = mol_annotation.is_all_classes_mass_aware_polars(
        pl.Series("smiles", ["CC", "CCC"]),
        pl.Series("canonical_mass", [10.0, 11.0]),
        cfg,
        class_names=["cathinone", "cathines"],
        class_to_toplevel={"cathinone": "cathinone", "cathines": "cathines"},
    )

    assert masked.to_list() == [[1.0, 1.0], [0.0, 1.0]]
    assert masked.dtype == pl.Array(pl.Float32, shape=(2,))
    assert masked.name == ""


def test_mass_aware_single_class_masks_natively_and_preserves_array_abi(monkeypatch):
    raw = pl.Series(
        "raw",
        [[1.0, 0.0], [1.0, 1.0]],
        dtype=pl.Array(pl.Float32, shape=(2,)),
    )
    monkeypatch.setattr(mol_annotation, "is_class_polars", lambda *_: raw)
    masked = mol_annotation.is_class_mass_aware_polars(
        pl.Series("smiles", ["CC", "CCC"]),
        "cathinone",
        pl.Series("canonical_mass", [10.0, 11.0]),
        _config({"cathinone": 10.0}),
    )

    assert masked.to_list() == [[1.0, 0.0], [0.0, 0.0]]
    assert masked.dtype == pl.Array(pl.Float32, shape=(2,))
    assert masked.name == ""


def test_mass_aware_masking_broadcasts_scalar_mass(monkeypatch):
    raw = pl.Series(
        "raw",
        [[1.0, 1.0], [1.0, 0.0]],
        dtype=pl.Array(pl.Float32, shape=(2,)),
    )
    monkeypatch.setattr(mol_annotation, "is_class_polars", lambda *_: raw)
    masked = mol_annotation.is_class_mass_aware_polars(
        pl.Series("smiles", ["CC", "CCC"]),
        "cathinone",
        10.0,
        _config({"cathinone": 10.0}),
    )

    assert masked.to_list() == [[1.0, 1.0], [1.0, 0.0]]


def test_mass_aware_masking_rejects_boolean_mass(monkeypatch):
    raw_all = pl.Series(
        "raw",
        [[1.0], [1.0]],
        dtype=pl.Array(pl.Float32, shape=(1,)),
    )
    raw_single = pl.Series(
        "raw",
        [[1.0, 1.0], [1.0, 0.0]],
        dtype=pl.Array(pl.Float32, shape=(2,)),
    )
    monkeypatch.setattr(mol_annotation, "is_all_classes_polars", lambda _: raw_all)
    monkeypatch.setattr(mol_annotation, "is_class_polars", lambda *_: raw_single)
    smiles = pl.Series("smiles", ["CC", "CCC"])

    with pytest.raises(ValueError, match="boolean"):
        mol_annotation.is_all_classes_mass_aware_polars(
            smiles,
            pl.Series("canonical_mass", [True, False]),
            _config({"cathinone": 10.0}),
            class_names=["cathinone"],
            class_to_toplevel={"cathinone": "cathinone"},
        )
    with pytest.raises(ValueError, match="boolean"):
        mol_annotation.is_class_mass_aware_polars(
            smiles, "cathinone", True, _config({"cathinone": 10.0})
        )


def test_all_class_elemental_and_shadowed_values_are_validated():
    mapping = {"cathines": "cathines"}
    assert resolve_all_class_max_mass(_config(None, {"cathines": {"max_mass": 550.0}}), "cathines", mapping) == 550.0
    assert resolve_all_class_max_mass(_config(None, {"cathinone": {"max_mass": 700.0}}), "cathines", {"cathines": "cathinone"}) == 700.0
    with pytest.raises(ValueError, match="global"):
        resolve_single_class_max_mass(_config({"cathines": 500.0, "global": 0.0}), "cathines")


def test_single_class_out_of_bound_positive_is_unknown():
    cfg = _config({"global": 500.0, "cathines": 600.0}, {"global": {"max_mass": 700.0}})
    assert resolve_single_class_max_mass(cfg, "cathines") == 500.0
    assert mask_single_class_vector([1, 0], 501.0, 500.0) == [0.0, 0.0]
    assert mask_single_class_vector([0, 1], 501.0, 500.0) == [0.0, 1.0]


def test_unknown_bound_key_fails_with_value_and_supported_classes():
    with pytest.raises(ValueError, match="cathine.*400.*supported classes/aliases") as exc:
        validate_configured_mass_values(_config({"cathine": 400}))
    assert "cathines" in str(exc.value)
    with pytest.raises(ValueError, match="per_class_elemental_bounds.*cathine"):
        validate_configured_mass_values(_config(None, {"cathine": {"max_mass": 400}}))


def test_cached_mass_validation_recomputes_precursor_minimum():
    frame = pl.DataFrame({"mol_label": [7, 7], "smiles": ["CC", "CC"], "precursor_mz": [10.0, 12.0], "canonical_mass": [9.0, 9.0], "universal_all_classes": [[1.0] * 2] * 2})
    with pytest.raises(ValueError, match="minimum precursor_mz"):
        _mass_mask_universal_classes(frame, _config())


def test_cached_mass_validation_handles_duplicate_spectra_without_row_expansion():
    frame = pl.DataFrame({"mol_label": [7, 7, 7], "smiles": ["CC"] * 3, "precursor_mz": [10.0, 12.0, 11.0], "canonical_mass": [10.0] * 3, "universal_all_classes": [[1.0] * 2] * 3})
    masked = _mass_mask_universal_classes(frame, _config())
    assert masked.height == frame.height
    assert masked["canonical_mass"].to_list() == [10.0] * 3
