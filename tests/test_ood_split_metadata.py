import json

import numpy as np
import polars as pl
import pytest
from types import SimpleNamespace

from src.data.dataset_splitting import _resolve_ood_pairs, split_by_bitbirch_ood
from src.data.token_datamodule import TokenDataEngine
from src.data.mol_annotation import FLAT_CLASSES
from src.data.ood_split_metadata import build_metadata, validate_ood_cache


def _frame():
    width = len(FLAT_CLASSES)
    a, b = [0] * width, [0] * width
    a[0], b[1] = 1, 1
    zero = [0] * width
    return pl.DataFrame({
        "base_inchikey": ["A", "B", "N", "N"],
        "smiles": ["CC", "CCC", "CCCC", "CCCCC"],
        "universal_all_classes": [a, b, zero, zero],
    }, schema={
        "base_inchikey": pl.String,
        "smiles": pl.String,
        "universal_all_classes": pl.Array(pl.Int64, width),
    })


def test_resolve_ood_pairs_preserves_direction_and_same_role_duplicates():
    a, b, specs = _resolve_ood_pairs([
        [FLAT_CLASSES[0], FLAT_CLASSES[1]],
        [FLAT_CLASSES[0], FLAT_CLASSES[1]],
        [FLAT_CLASSES[0], FLAT_CLASSES[2]],
    ])
    assert a == [0]
    assert b == [1, 2]
    assert specs == [
        (0, 1, FLAT_CLASSES[0], FLAT_CLASSES[1]),
        (0, 1, FLAT_CLASSES[0], FLAT_CLASSES[1]),
        (0, 2, FLAT_CLASSES[0], FLAT_CLASSES[2]),
    ]


def test_resolve_ood_pairs_rejects_cross_role_and_same_pair_roles():
    with pytest.raises(ValueError, match="cannot be in both roles"):
        _resolve_ood_pairs([[FLAT_CLASSES[0], FLAT_CLASSES[1]], [FLAT_CLASSES[1], FLAT_CLASSES[2]]])
    with pytest.raises(ValueError, match="both trainval and test"):
        _resolve_ood_pairs([[FLAT_CLASSES[0], FLAT_CLASSES[0]]])


def test_bitbirch_ood_any_b_guard_and_unrelated_primary_behavior(monkeypatch):
    width = len(FLAT_CLASSES)
    def vector(*positive):
        result = [0] * width
        for index in positive:
            result[index] = 1
        return result
    frame = pl.DataFrame({
        "base_inchikey": ["A", "B", "AB", "C"],
        "smiles": ["CC", "CCC", "CCCC", "CCCCC"],
        "universal_all_classes": [vector(0), vector(2), vector(0, 2), vector(1, 2)],
    }, schema={
        "base_inchikey": pl.String, "smiles": pl.String,
        "universal_all_classes": pl.Array(pl.Int64, width),
    })
    train, val, test = split_by_bitbirch_ood(
        frame, test_fraction=0.0, validate_fraction=0.0,
        bitbirch_fp_size=8, ood_class_pairs=[[FLAT_CLASSES[0], FLAT_CLASSES[2]]],
    )
    assert set(test["base_inchikey"].to_list()) == {"B", "AB"}
    assert set(train["base_inchikey"].to_list()) == {"A", "C"}
    assert val is None


def test_bitbirch_ood_directed_roles_and_molecule_conservation(monkeypatch):
    class SingletonBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]

        def get_cluster_mol_ids(self, sort=True):
            return [[index] for index in range(self.count)]

    monkeypatch.setattr("src.data.dataset_splitting.bblean.fps_from_smiles", lambda smiles, **kwargs: np.zeros((len(smiles), 1), dtype=np.uint8))
    monkeypatch.setattr("src.data.dataset_splitting.bblean.BitBirch", lambda **kwargs: SingletonBitBirch())
    train, val, test = split_by_bitbirch_ood(
        _frame(), test_fraction=0.2, validate_fraction=0.2,
        bitbirch_fp_size=8, ood_class_pairs=[[FLAT_CLASSES[0], FLAT_CLASSES[1]]],
    )
    assert set(test["base_inchikey"].unique()) == {"B"}
    assert set(train["base_inchikey"].unique()) | (set() if val is None else set(val["base_inchikey"].unique())) | set(test["base_inchikey"].unique()) == {"A", "B", "N"}


@pytest.mark.parametrize("negative_rows", [
    [("N1", 1), ("N2", 3), ("N3", 2)],
    [("N1", 1)],
])
def test_ood_negative_assignment_matches_stratified_for_unequal_and_tiny_pools(tmp_path, monkeypatch, negative_rows):
    class SingletonBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]

        def get_cluster_mol_ids(self, sort=True):
            return [[index] for index in range(self.count)]

    monkeypatch.setattr("src.data.dataset_splitting.bblean.fps_from_smiles", lambda smiles, **kwargs: np.zeros((len(smiles), 1), dtype=np.uint8))
    monkeypatch.setattr("src.data.dataset_splitting.bblean.BitBirch", lambda **kwargs: SingletonBitBirch())
    base = _frame().filter(pl.col("base_inchikey").is_in(["A", "B"]))
    width = len(FLAT_CLASSES)
    zero = [0] * width
    negative = pl.concat([
        pl.DataFrame({"base_inchikey": [name] * count, "smiles": ["NCC"] * count,
                      "universal_all_classes": [zero] * count}, schema={
                          "base_inchikey": pl.String, "smiles": pl.String,
                          "universal_all_classes": pl.Array(pl.Int64, width),
                      })
        for name, count in negative_rows
    ])
    source_frame = pl.concat([base, negative])
    source = tmp_path / "source.parquet"
    source_frame.write_parquet(source)
    stratified_dir = tmp_path / "stratified"
    from src.data.dataset_splitting import split_by_bitbirch_stratified
    split_by_bitbirch_stratified(source, stratified_dir, test_fraction=.2, validate_fraction=.2, bitbirch_fp_size=8)
    train, val, test = split_by_bitbirch_ood(source_frame, test_fraction=.2, validate_fraction=.2, bitbirch_fp_size=8, ood_class_pairs=[[FLAT_CLASSES[0], FLAT_CLASSES[1]]])
    actual = {}
    for fold, split_frame in enumerate((train, val, test)):
        if split_frame is not None:
            for key in split_frame.filter(pl.col("base_inchikey").str.starts_with("N"))["base_inchikey"].unique().to_list():
                actual[key] = fold
    expected = {
        key: fold
        for fold, name in enumerate(("train", "val", "test"))
        for key in pl.read_parquet(str(stratified_dir / f"{name}_base.parquet"))["base_inchikey"].unique().to_list()
        if key.startswith("N")
    }
    assert actual == expected


def test_token_engine_ood_sparse_role_generation_and_reuse(tmp_path, monkeypatch):
    width = len(FLAT_CLASSES)
    a = [0] * width
    b = [0] * width
    a[0] = 1
    b[1] = 1
    source = pl.DataFrame({
        "base_inchikey": ["A", "B"], "mol_label": [1, 2],
        "smiles": ["CC", "CCC"], "precursor_mz": [10.0, 20.0],
        "canonical_mass": [10.0, 20.0],
        "universal_all_classes": [a, b],
    }, schema={
        "base_inchikey": pl.String, "mol_label": pl.Int64, "smiles": pl.String,
        "precursor_mz": pl.Float64, "canonical_mass": pl.Float64,
        "universal_all_classes": pl.Array(pl.Int64, width),
    })
    graph_dir = tmp_path / "graph"
    split_dir = tmp_path / "split"
    graph_dir.mkdir()
    split_dir.mkdir()
    source.write_parquet(graph_dir / "base_dataset.parquet")
    (graph_dir / "full_tokens.lmdb").touch()
    (graph_dir / "featurizer_meta.json").write_text("{}")
    config = SimpleNamespace(
        splitting_method="bitbirch_ood", splitting_seed=42, test_fraction=0.1, val_fraction=0.1,
        bitbirch_threshold=0.3,
        bitbirch_fp_kind="ecfp4", bitbirch_fp_size=8, bitbirch_branching_factor=50,
        bitbirch_tolerance=0.8, ood_class_pairs=[[FLAT_CLASSES[0], FLAT_CLASSES[1]]],
    )
    monkeypatch.setattr("src.data.token_datamodule._mass_mask_universal_classes", lambda frame, _: frame)
    monkeypatch.setattr("src.data.token_datamodule._canonical_table_projection", lambda frame: frame.select(["mol_label"]))
    monkeypatch.setattr("src.data.token_datamodule._compute_canonical_molecule_table", lambda frame: frame.unique())
    monkeypatch.setattr("src.data.token_datamodule.split_tokens_to_lmdb", lambda *args, **kwargs: kwargs.get("sid_to_idx"))
    monkeypatch.setattr(
        "src.data.token_datamodule.split_by_bitbirch_ood",
        lambda frame, **kwargs: (frame.head(0), frame.filter(pl.col("base_inchikey") == "A"), frame.filter(pl.col("base_inchikey") == "B")),
    )
    engine = TokenDataEngine.__new__(TokenDataEngine)
    engine.data_config = config
    engine.graph_dir = graph_dir
    engine.split_dir = split_dir
    engine.full_tokens_path = graph_dir / "full_tokens.lmdb"
    engine.test_fraction = 0.1
    engine.val_fraction = 0.1
    engine.mask_logic = "none"
    engine.primary_annotation = "all_classes"
    engine.lmdb_dir = tmp_path / "lmdb"
    engine.lmdb_dir.mkdir()
    engine.lmdb_paths = {name: engine.lmdb_dir / f"{name}.lmdb" for name in ("train", "val", "test")}
    engine._prepare_base_tokens(0.0)
    assert (split_dir / "train_base.parquet").is_file()
    assert pl.read_parquet(split_dir / "train_base.parquet").schema == source.schema
    engine._prepare_base_tokens(0.0)
    assert engine.ood_meta["schema"] == "directed-ordered-ood-pairs-v3"
    assert pl.read_parquet(split_dir / "train_base.parquet").height == 0


def test_ood_metadata_rejects_ood_row_not_in_canonical_test(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    width = len(FLAT_CLASSES)
    zero = [0] * width
    b_vector = list(zero)
    b_vector[1] = 1
    for name, key, vector in (("train", "A", zero), ("val", "N", zero), ("test", "B", b_vector)):
        pl.DataFrame({"base_inchikey": [key], "universal_all_classes": [vector]}).write_parquet(split / f"{name}_base.parquet")
    rows = pl.DataFrame({
        "base_inchikey": ["FORGED"], "universal_all_classes": [b_vector], "ood_pair_id": [0],
        "ood_source_class": [FLAT_CLASSES[1]], "ood_target_class": [FLAT_CLASSES[0]], "ood_is_pure": [True],
    })
    rows.write_parquet(split / "ood_test_base.parquet")
    config = {
        "splitting_seed": 42, "test_fraction": 0.1, "val_fraction": 0.1,
        "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4", "bitbirch_fp_size": 2048,
        "bitbirch_branching_factor": 50, "bitbirch_tolerance": 0.8,
        "ood_class_pairs": [[FLAT_CLASSES[0], FLAT_CLASSES[1]]],
    }
    pair = {"pair": config["ood_class_pairs"][0], "a_class": FLAT_CLASSES[0], "a_index": 0,
            "b_class": FLAT_CLASSES[1], "b_index": 1, "n_ood_test_molecules": 1,
            "n_ood_test_spectra": 1, "n_ood_trainval_molecules": 0, "n_ood_trainval_spectra": 0}
    (split / "ood_meta.json").write_text(json.dumps(build_metadata(split, config, config["ood_class_pairs"], [pair])))
    with pytest.raises(ValueError, match="absent from canonical test_base"):
        validate_ood_cache(split, config)


def test_ood_metadata_rejects_tampered_digest_and_pair_rows(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    width = len(FLAT_CLASSES)
    zero = [0] * width
    b_vector = list(zero)
    b_vector[1] = 1
    for name, key, vector in (("train", "A", zero), ("val", "N", zero), ("test", "B", b_vector)):
        pl.DataFrame({"base_inchikey": [key], "universal_all_classes": [vector]}).write_parquet(split / f"{name}_base.parquet")
    rows = pl.DataFrame({
        "base_inchikey": ["B"], "universal_all_classes": [b_vector], "ood_pair_id": [0], "ood_source_class": [FLAT_CLASSES[1]],
        "ood_target_class": [FLAT_CLASSES[0]], "ood_is_pure": [True],
    })
    rows.write_parquet(split / "ood_test_base.parquet")
    config = {
        "splitting_seed": 42, "test_fraction": 0.1, "val_fraction": 0.1,
        "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4", "bitbirch_fp_size": 2048,
        "bitbirch_branching_factor": 50, "bitbirch_tolerance": 0.8,
        "ood_class_pairs": [[FLAT_CLASSES[0], FLAT_CLASSES[1]]],
    }
    pair = {"pair": config["ood_class_pairs"][0], "a_class": FLAT_CLASSES[0], "a_index": 0, "b_class": FLAT_CLASSES[1], "b_index": 1, "n_ood_test_molecules": 1, "n_ood_test_spectra": 1, "n_ood_trainval_molecules": 0, "n_ood_trainval_spectra": 0}
    metadata = build_metadata(split, config, config["ood_class_pairs"], [pair])
    (split / "ood_meta.json").write_text(json.dumps(metadata))
    assert validate_ood_cache(split, config)["schema"] == "directed-ordered-ood-pairs-v3"
    metadata["base_assignment_digest"] = "tampered"
    (split / "ood_meta.json").write_text(json.dumps(metadata))
    try:
        validate_ood_cache(split, config)
    except ValueError as exc:
        assert "digest" in str(exc)
    else:
        raise AssertionError("tampered OOD base digest was accepted")


def test_ood_metadata_rejects_omitted_canonical_b_projection_with_lowered_counts(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    width = len(FLAT_CLASSES)
    zero = [0] * width
    b_vector = list(zero)
    b_vector[1] = 1
    for name, keys, vectors in (
        ("train", ["A"], [zero]),
        ("val", ["N"], [zero]),
        ("test", ["B1", "B2"], [b_vector, b_vector]),
    ):
        pl.DataFrame({"base_inchikey": keys, "universal_all_classes": vectors}).write_parquet(
            split / f"{name}_base.parquet"
        )
    rows = pl.DataFrame({
        "base_inchikey": ["B1"],
        "universal_all_classes": [b_vector],
        "ood_pair_id": [0],
        "ood_source_class": [FLAT_CLASSES[1]],
        "ood_target_class": [FLAT_CLASSES[0]],
        "ood_is_pure": [True],
    })
    rows.write_parquet(split / "ood_test_base.parquet")
    config = {
        "splitting_seed": 42, "test_fraction": 0.1, "val_fraction": 0.1,
        "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4", "bitbirch_fp_size": 2048,
        "bitbirch_branching_factor": 50, "bitbirch_tolerance": 0.8,
        "ood_class_pairs": [[FLAT_CLASSES[0], FLAT_CLASSES[1]]],
    }
    pair = {
        "pair": config["ood_class_pairs"][0], "a_class": FLAT_CLASSES[0], "a_index": 0,
        "b_class": FLAT_CLASSES[1], "b_index": 1, "n_ood_test_molecules": 1,
        "n_ood_test_spectra": 1, "n_ood_trainval_molecules": 0, "n_ood_trainval_spectra": 0,
    }
    # Mutable counts are lowered to match the omitted artifact row; canonical
    # projection validation must still require both B-positive test rows.
    (split / "ood_meta.json").write_text(
        json.dumps(build_metadata(split, config, config["ood_class_pairs"], [pair]))
    )
    with pytest.raises(ValueError, match="projection differs from canonical test_base"):
        validate_ood_cache(split, config)
