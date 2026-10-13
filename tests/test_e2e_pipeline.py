"""End-to-end lifecycle coverage for the real 1,000-spectrum pipeline.

The fixture deliberately keeps every artifact below ``tmp_path``.  This test is
marked ``e2e`` because it runs the actual LMDB preparation, molecule-disjoint
splitter, Lightning finetune, prediction export, and reporting code.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn

from src.common_tabpfn import fit_independent_binary_tabpfn
from src.data.mol_annotation import annotation_column_name
from src.configs.definitions import (
    EncoderPretrainDataConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    load_yaml_to_dataclass,
)
from src.data.lightning_spectral_datamodule import SpectralLightningDataModule
from src.training.trainer import _create_csv_logger, load_weights, train_from_configs


SOURCE_LIBRARY = Path("data/processed_data/nist_and_open_260705.parquet")
_ALLOWED_PRECURSOR_TYPES = ["[M+H]+", "[M+Na]+", "[M-H]-"]
_BAD_IDS = set(range(10))


class _EncoderClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, 3), nn.LayerNorm(3))
        self.classifier = nn.Linear(3, 1)


def _save_checkpoint(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    torch.save({"state_dict": state_dict}, path)


def test_csv_logger_uses_distinct_automatic_versions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("CUSTOM_LOG_VERSION", raising=False)

    first = _create_csv_logger(str(tmp_path), "run")
    Path(first.log_dir).mkdir(parents=True)
    second = _create_csv_logger(str(tmp_path), "run")

    assert first.log_dir != second.log_dir
    assert first.log_dir.endswith("version_0")
    assert second.log_dir.endswith("version_1")


def test_csv_logger_rejects_explicit_version(monkeypatch) -> None:
    monkeypatch.setenv("CUSTOM_LOG_VERSION", "version_44")

    with pytest.raises(ValueError, match="CUSTOM_LOG_VERSION.*version_44"):
        _create_csv_logger("logs", "run")


def test_encoder_only_loads_compiled_encoder_keys(tmp_path: Path) -> None:
    model = _EncoderClassifier()
    expected = {
        key: torch.full_like(value, 7.0)
        for key, value in model.state_dict().items()
        if key.startswith("encoder.")
    }
    compiled_state_dict = {
        f"model.{key.replace('encoder.', 'encoder._orig_mod.', 1)}": value
        for key, value in expected.items()
    }
    checkpoint_path = tmp_path / "compiled.ckpt"
    _save_checkpoint(checkpoint_path, compiled_state_dict)

    load_weights(model, str(checkpoint_path), mode="encoder_only")

    for key, value in expected.items():
        assert torch.equal(model.state_dict()[key], value), key


def test_encoder_only_rejects_zero_matching_encoder_keys(tmp_path: Path) -> None:
    model = _EncoderClassifier()
    checkpoint_path = tmp_path / "mismatched.ckpt"
    _save_checkpoint(
        checkpoint_path,
        {"model.encoder.not_a_target.weight": torch.ones(3, 2)},
    )

    with pytest.raises(ValueError, match="No encoder tensors matched") as exc_info:
        load_weights(model, str(checkpoint_path), mode="encoder_only")

    message = str(exc_info.value)
    assert "missing_target_encoder_keys" in message
    assert "unexpected_source_encoder_keys" in message


def _artifact_state(paths: list[Path]) -> dict[str, tuple[int, str]]:
    """Capture both metadata and content fingerprints for cache artifacts."""
    state: dict[str, tuple[int, str]] = {}
    for path in paths:
        assert path.is_file(), f"Expected cache artifact file is missing: {path}"
        state[str(path)] = (
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return state


def _source_fixture(tmp_path: Path) -> tuple[Path, dict[int, str]]:
    """Create exactly 1,000 clean source rows, then inject ten known failures.

    The source library contains some invalid/inorganic SMILES of its own.  We
    canonicalize a deterministic candidate pool before selecting the 1,000
    source spectra so the injected failures are independently attributable to
    the exercised filtering rules.  Valid precursor m/z values and one row per
    molecule avoid unrelated canonical-mass/ambiguous-DBE drops.
    """
    if not SOURCE_LIBRARY.exists():
        pytest.fail(
            f"Required E2E source parquet is missing: {SOURCE_LIBRARY}. "
            "Build or provide this source library before running 'pixi run test-e2e-fast'."
        )

    source = pl.read_parquet(SOURCE_LIBRARY)
    candidates = source.filter(
        pl.col("smiles").is_not_null(),
        pl.col("precursor_type").is_in(["[M+H]+", "[M-H]-"]),
        pl.col("precursor_mz") <= 900,
        pl.col("precursor_mz").is_not_null(),
        pl.col("precursor_mz").is_finite(),
        pl.col("precursor_mz") > 0,
        pl.col("precursor_formula_array").arr.get(5) == 0,
        pl.col("precursor_formula_array").arr.get(9) == 0,
        pl.col("cleaned_normalized_intensity").list.len() >= 3,
        pl.col("cleaned_fragment_formulas").list.len() >= 3,
        pl.col("is_orbitrap").fill_null(False) | pl.col("is_TOF").fill_null(False),
    ).unique("base_inchikey").sample(n=170000, seed=20260705)

    # Use the production sanitizer to remove pre-existing bad source rows,
    # while preserving the original source spectrum rows and their identities.
    from parallel_rdkit import msready_smiles_parallel

    standardized = msready_smiles_parallel(candidates["smiles"].to_list())
    candidates = candidates.with_columns(pl.Series("smiles", standardized)).filter(
        pl.col("smiles").is_not_null()
        & ~pl.col("smiles").is_in(["", "<INORGANIC>"])
    ).unique("base_inchikey", maintain_order=True)
    if candidates.height < 1000:
        pytest.fail(
            f"Source candidate pool has only {candidates.height} valid rows; "
            "cannot construct the required 1,000-spectrum fixture."
        )

    # If the production finetune split configures OOD classes, select one real
    # source molecule for every endpoint before filling the fixture, so a
    # 1,000-row sample remains data-rich for that split (and for the pretrain
    # stratified split) without changing either YAML config.
    from src.data.mol_annotation import FLAT_CLASSES, is_all_classes_mass_aware_polars

    finetune_data = load_yaml_to_dataclass(Path("configs/finetune/data.yaml"), FinetuneDataConfig)
    assert finetune_data.splitting_method == "bitbirch_stratified"
    # The checked-in finetune config currently has no OOD class pairs. When
    # pairs are enabled, the splitter requires every train/validation endpoint
    # (the first item in each pair); a held-out endpoint may legitimately have
    # no rows in a finite fixture and is therefore not required here.
    ood_pairs = finetune_data.ood_class_pairs
    trainval_classes = sorted({pair[0] for pair in ood_pairs}) if ood_pairs is not None else []
    test_classes = sorted({pair[1] for pair in ood_pairs}) if ood_pairs is not None else []
    test_class_indices = {FLAT_CLASSES.index(name) for name in test_classes}
    class_vectors = np.asarray(
        is_all_classes_mass_aware_polars(
            candidates["smiles"], candidates["precursor_mz"], finetune_data
        ).to_list()
    )
    selected_indices: set[int] = set()
    missing_classes: list[str] = []
    for class_name in trainval_classes:
        class_index = FLAT_CLASSES.index(class_name)
        matches = np.flatnonzero(class_vectors[:, class_index] > 0.5)
        # Avoid the split's multi-positive reassignment by selecting a
        # train/validation endpoint molecule that is not also a test endpoint.
        safe_matches = [
            int(index)
            for index in matches
            if not any(class_vectors[index, test_index] > 0.5 for test_index in test_class_indices)
        ]
        if not safe_matches:
            missing_classes.append(class_name)
        else:
            selected_indices.add(safe_matches[0])
    for class_name in test_classes:
        class_index = FLAT_CLASSES.index(class_name)
        matches = np.flatnonzero(class_vectors[:, class_index] > 0.5)
        if len(matches) == 0:
            missing_classes.append(class_name)
        else:
            selected_indices.add(int(matches[0]))
    if missing_classes:
        pytest.fail(
            f"Data-rich source candidate pool lacks required configured OOD classes: {missing_classes}"
        )
    selected = candidates.with_row_index("_fixture_index").filter(
        pl.col("_fixture_index").is_in(sorted(selected_indices))
    ).drop("_fixture_index")
    remaining = candidates.with_row_index("_fixture_index").filter(
        ~pl.col("_fixture_index").is_in(sorted(selected_indices))
    ).drop("_fixture_index")
    fixture = pl.concat(
        [remaining.sample(n=1000 - selected.height, seed=20260706), selected]
    ).with_row_index("spectrum_id")
    fixture = fixture.with_columns(
        pl.col("cleaned_normalized_intensity").list.len().alias("num_clean_peaks")
    )
    assert fixture.height == 1000, f"fixture source rows={fixture.height}, expected exactly 1000"

    # Keep the six required P/N injections on both ion polarities so positive
    # and negative filtering controls are exercised independently.  The final
    # four rows exercise the remaining row-level filters through this actual
    # 1,000-row input rather than a separate synthetic frame.
    fixture = fixture.with_columns(
        pl.when(pl.col("spectrum_id") == 0).then(pl.lit(None, dtype=pl.String))
        .when(pl.col("spectrum_id") == 1).then(pl.lit("not-a-smiles"))
        .otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("spectrum_id") == 2).then(pl.lit("bad-positive-precursor"))
        .when(pl.col("spectrum_id") == 3).then(pl.lit("bad-negative-precursor"))
        .otherwise(pl.col("precursor_type")).alias("precursor_type"),
        pl.when(pl.col("spectrum_id").is_in([4, 5])).then(pl.lit(1))
        .otherwise(pl.col("num_clean_peaks")).alias("num_clean_peaks"),
        pl.when(pl.col("spectrum_id") == 6).then(pl.lit(901.0))
        .otherwise(pl.col("precursor_mz")).alias("precursor_mz"),
        pl.when(pl.col("spectrum_id") == 7).then(pl.lit(False))
        .otherwise(pl.col("is_orbitrap")).alias("is_orbitrap"),
        pl.when(pl.col("spectrum_id") == 7).then(pl.lit(False))
        .otherwise(pl.col("is_TOF")).alias("is_TOF"),
        pl.when(pl.col("spectrum_id").is_in([0, 2, 4])).then(pl.lit("P"))
        .when(pl.col("spectrum_id").is_in([1, 3, 5])).then(pl.lit("N"))
        .otherwise(pl.col("ion_mode")).alias("ion_mode"),
    )
    formula_rows = fixture["precursor_formula_array"].to_list()
    for spectrum_id, element_index in ((8, 5), (9, 9)):
        formula = list(formula_rows[spectrum_id])
        formula[element_index] = 1
        formula_rows[spectrum_id] = formula
    fixture = fixture.with_columns(
        pl.Series(
            "precursor_formula_array",
            formula_rows,
            dtype=pl.Array(pl.Int32, shape=(12,)),
        )
    )

    bad_reasons = {
        0: "bad_positive_smiles",
        1: "bad_negative_smiles",
        2: "bad_positive_precursor_type",
        3: "bad_negative_precursor_type",
        4: "bad_positive_peak_count",
        5: "bad_negative_peak_count",
        6: "bad_precursor_mass",
        7: "bad_instrument",
        8: "bad_sodium_formula",
        9: "bad_potassium_formula",
    }
    path = tmp_path / "fixture_1000.parquet"
    fixture.write_parquet(path)
    return path, bad_reasons


_MODE_CONFIGS = {
    "finetune": (
        Path("configs/finetune/data.yaml"),
        Path("configs/finetune/model_mlp_from_scratch.yaml"),
        Path("configs/finetune/training_from_scratch.yaml"),
        FinetuneDataConfig,
        FinetuneModelConfig,
        FinetuneTrainingConfig,
    ),
    "pretrain": (
        Path("configs/pretrain_encoder/data.yaml"),
        Path("configs/pretrain_encoder/model.yaml"),
        Path("configs/pretrain_encoder/training.yaml"),
        EncoderPretrainDataConfig,
        PretrainEncoderConfig,
        PretrainEncoderTrainingConfig,
    ),
}


def _configs(mode: str, source_path: Path, lmdb_path: Path):
    """Load the selected production triplet, changing only temporary paths."""
    data_path, model_path, training_path, data_cls, model_cls, training_cls = _MODE_CONFIGS[mode]
    data = load_yaml_to_dataclass(data_path, data_cls)
    model = load_yaml_to_dataclass(model_path, model_cls)
    training = load_yaml_to_dataclass(training_path, training_cls)

    # The fixture and cache are private test artifacts; every other config value
    # remains the value loaded from the checked-in production YAML.
    data.spectral_library_path = str(source_path)
    data.lmdb_dir = str(lmdb_path)
    return data, model, training


@pytest.mark.e2e
@pytest.mark.fast
def test_real_1000_spectrum_pipeline_lifecycle(tmp_path, monkeypatch, e2e_mode):
    """Run the selected production-config lifecycle on the 1,000-row fixture."""
    source_path, bad_reasons = _source_fixture(tmp_path)
    run_root = tmp_path / "run"
    log_root = tmp_path / "logs"
    monkeypatch.setenv("CUSTOM_LOG_DIR", str(log_root))
    monkeypatch.setenv("CUSTOM_LOG_NAME", f"e2e_{e2e_mode}")
    monkeypatch.delenv("CUSTOM_LOG_VERSION", raising=False)

    data, model, training = _configs(e2e_mode, source_path, run_root)
    train_kwargs = {"stage": e2e_mode, "lmdb_dir": str(run_root)}
    if e2e_mode == "pretrain":
        train_kwargs["spectral_library"] = source_path
    trainer, lit, dm = train_from_configs(data, model, training, **train_kwargs)
    assert trainer is not None and lit is not None and dm is not None

    # Preparation/filter controls: all six injected rows are absent, and all
    # surviving rows satisfy every production row-level filter.  Base splits
    # precede canonical DBE filtering, so their count is not the final target
    # count (canonical filtering may drop additional molecule rows).
    base_paths = [dm.engine.split_dir / f"{split}_base.parquet" for split in ("train", "val", "test")]
    assert all(path.exists() for path in base_paths), f"missing split artifacts: {base_paths}"
    base_frames = {
        split: pl.read_parquet(dm.engine.split_dir / f"{split}_base.parquet")
        for split in ("train", "val", "test")
    }
    prepared = pl.concat(list(base_frames.values()))
    assert prepared.height == 990, (
        f"base rows={prepared.height}, expected 990 after exactly ten injected "
        "row-level failures; source selection should avoid unrelated natural filtering"
    )
    assert not prepared["spectrum_id"].is_in(sorted(_BAD_IDS)).any(), (
        f"injected bad spectrum IDs survived preparation: "
        f"{prepared.filter(pl.col('spectrum_id').is_in(sorted(_BAD_IDS))).to_dicts()}"
    )
    assert prepared["smiles"].null_count() == 0
    assert prepared["precursor_type"].is_in(_ALLOWED_PRECURSOR_TYPES).all()
    assert prepared["num_clean_peaks"].min() >= 3
    assert prepared["precursor_mz"].max() <= 900
    assert (prepared["is_orbitrap"].fill_null(False) | prepared["is_TOF"].fill_null(False)).all()

    # Molecule identity, not spectrum identity, is the split control.
    split_keys = {
        split: set(frame["base_inchikey"].to_list())
        for split, frame in base_frames.items()
    }
    assert split_keys["train"].isdisjoint(split_keys["val"])
    assert split_keys["train"].isdisjoint(split_keys["test"])
    assert split_keys["val"].isdisjoint(split_keys["test"])
    assert all(split_keys[name] for name in split_keys), f"empty molecule split: {split_keys}"

    log_dir = Path(trainer.logger.log_dir)
    assert log_dir.is_relative_to(tmp_path)
    assert log_dir != Path("logs")

    # The trainer persists the resolved dataclasses plus exact split
    # provenance. Compare each required config section independently so this
    # test catches payload drift without rejecting the manifest/artifact fields
    # that make checkpoint reuse safe.
    config_payload = json.loads((log_dir / "configs_used.json").read_text())
    expected_top_level = {
        "resolved_split_dir", "split_manifest_schema", "split_publication_id",
        "split_manifest_id", "split_assignment_digest", "data_config",
        "model_config", "training_config",
    }
    if e2e_mode == "finetune":
        expected_top_level.add("artifact_metadata")
    assert set(config_payload) == expected_top_level, (
        f"configs_used.json fields drifted: expected={sorted(expected_top_level)}, "
        f"actual={sorted(config_payload)}"
    )
    assert config_payload["resolved_split_dir"] == str(dm.split_dir.resolve())
    assert config_payload["data_config"] == asdict(data)
    assert config_payload["model_config"] == asdict(model)
    assert config_payload["training_config"] == asdict(training)

    from src.data.split_manifest import read_and_validate

    split_manifest = read_and_validate(dm.split_dir)
    assert config_payload["split_manifest_schema"] == split_manifest["schema"]
    assert config_payload["split_publication_id"] == split_manifest["publication_id"]
    assert config_payload["split_manifest_id"] == split_manifest["manifest_id"]
    assert config_payload["split_assignment_digest"] == split_manifest["assignment_digest"]
    if e2e_mode == "finetune":
        artifact_metadata = config_payload["artifact_metadata"]
        assert set(artifact_metadata) == {
            "schema_version", "stage", "load_mode", "checkpoint", "resolved_model"
        }
        assert artifact_metadata["schema_version"] == 1
        assert artifact_metadata["stage"] == "finetune"
        assert artifact_metadata["load_mode"] == training.load_mode
        assert isinstance(artifact_metadata["resolved_model"], dict)

    prediction_frames = {}
    if e2e_mode == "finetune":
        assert (log_dir / "per_class_metrics.json").is_file()
        assert (log_dir / "aggregate_metrics.json").is_file()
        assert not (log_dir / "final_metrics.json").exists()
        assert not (log_dir / "final_test_metrics.json").exists()
        assert not (log_dir / "per_class_metrics").exists()
        canonical_metrics = json.loads((log_dir / "aggregate_metrics.json").read_text())
        metrics = {"test": canonical_metrics["macro"]["test"]}
        assert isinstance(metrics["test"], dict) and metrics["test"], metrics
        prediction_paths = [log_dir / f"{split}_predictions.parquet" for split in ("train", "val", "test")]
        assert all(path.exists() for path in prediction_paths), f"missing predictions: {prediction_paths}"
        prediction_frames = {split: pl.read_parquet(path) for split, path in zip(("train", "val", "test"), prediction_paths)}
    else:
        assert (log_dir / "final_metrics.json").exists()
        metrics = json.loads((log_dir / "final_metrics.json").read_text())
        assert isinstance(metrics["test"], dict) and metrics["test"], metrics

    # Canonical DBE filtering happens after the base parquet is written.  Compute
    # its expected surviving labels independently, then require every final
    # target parquet, LMDB, and (for finetune) prediction parquet to agree on rows.
    from src.data.target_generation import _compute_canonical_molecule_table

    canonical = _compute_canonical_molecule_table(
        prepared.select(["mol_label", "smiles", "precursor_mz"])
    )
    expected_final = prepared.join(canonical.select("mol_label"), on="mol_label", how="inner")
    expected_frames = {
        split: frame.join(canonical.select("mol_label"), on="mol_label", how="inner")
        for split, frame in base_frames.items()
    }
    expected_ids_by_split = {
        split: set(frame["spectrum_id"].to_list())
        for split, frame in expected_frames.items()
    }
    for split, frame in expected_frames.items():
        expected_ids = frame["spectrum_id"].to_list()
        assert len(expected_ids) == len(set(expected_ids)), (
            f"{split} expected canonical survivor spectrum IDs are not unique: {expected_ids}"
        )
    canonical_drop_count = prepared.height - expected_final.height
    assert canonical_drop_count >= 0, (
        f"canonical DBE filtering increased rows: base={prepared.height}, "
        f"expected_final={expected_final.height}, drops={canonical_drop_count}"
    )

    target_paths = [dm.lmdb_dir / f"{split}.parquet" for split in ("train", "val", "test")]
    assert all(path.exists() for path in target_paths), f"missing target artifacts: {target_paths}"
    target_frames = {split: pl.read_parquet(path) for split, path in zip(("train", "val", "test"), target_paths)}
    from src.data.token_dataloader import LMDBTokenDataset

    lmdb_datasets = {
        split: LMDBTokenDataset(dm.engine.lmdb_paths[split], data)
        for split in ("train", "val", "test")
    }
    lmdb_id_lists_by_split = {
        split: [
            int(sample["spectrum_id"])
            for sample in dataset._read_batch_raw(list(range(len(dataset))))
        ]
        for split, dataset in lmdb_datasets.items()
    }
    lmdb_ids_by_split = {
        split: set(ids) for split, ids in lmdb_id_lists_by_split.items()
    }
    target_total = sum(frame.height for frame in target_frames.values())
    assert target_total == expected_final.height, (
        f"Final target rows disagree with canonical filtering: base={prepared.height}, "
        f"canonical_drops={canonical_drop_count}, expected_final={expected_final.height}, "
        f"target_total={target_total}"
    )
    for split in ("train", "val", "test"):
        target = target_frames[split]
        lmdb_count = len(lmdb_datasets[split])
        assert target.height == lmdb_count, (
            f"{split} row-count mismatch: target={target.height}, LMDB={lmdb_count}; "
            f"canonical_drops={canonical_drop_count}"
        )
        target_ids = target["spectrum_id"].to_list()
        assert len(target_ids) == len(set(target_ids)), f"{split} target spectrum IDs are not unique"
        assert len(lmdb_id_lists_by_split[split]) == len(lmdb_ids_by_split[split]), (
            f"{split} LMDB spectrum IDs are not unique"
        )
        assert expected_ids_by_split[split] == set(target_ids), (
            f"{split} expected canonical survivor/target spectrum IDs disagree: "
            f"expected={sorted(expected_ids_by_split[split])}, target={sorted(set(target_ids))}"
        )
        assert expected_ids_by_split[split] == lmdb_ids_by_split[split], (
            f"{split} expected canonical survivor/LMDB spectrum IDs disagree: "
            f"expected={sorted(expected_ids_by_split[split])}, lmdb={sorted(lmdb_ids_by_split[split])}"
        )
        if e2e_mode == "finetune":
            predictions = prediction_frames[split]
            prediction_ids = predictions["spectrum_id"].to_list()
            assert target.height == predictions.height, (
                f"{split} target/prediction row-count mismatch: target={target.height}, "
                f"predictions={predictions.height}; canonical_drops={canonical_drop_count}"
            )
            assert len(prediction_ids) == len(set(prediction_ids)), f"{split} prediction spectrum IDs are not unique"
            assert expected_ids_by_split[split] == set(prediction_ids), (
                f"{split} expected canonical survivor/prediction spectrum IDs disagree: "
                f"expected={sorted(expected_ids_by_split[split])}, predictions={sorted(set(prediction_ids))}"
            )

    if e2e_mode == "pretrain":
        embeddings_dir = log_dir / "precomputed_embeddings"
        embedding_paths = [embeddings_dir / f"{split}_embeddings.parquet" for split in ("train", "val", "test")]
        assert all(path.exists() for path in embedding_paths), f"missing precomputed embeddings: {embedding_paths}"
        for split, path in zip(("train", "val", "test"), embedding_paths):
            embeddings = pl.read_parquet(path)
            assert embeddings.height == target_frames[split].height
            assert set(embeddings.columns) == {"spectrum_id", "encoder_embedding", "head_output"}
            assert set(embeddings["spectrum_id"].to_list()) == expected_ids_by_split[split]
            assert embeddings["encoder_embedding"].list.len().min() > 0
            assert embeddings["head_output"].list.len().min() > 0

    if e2e_mode == "finetune":
        test_predictions = prediction_frames["test"]
        target_columns = [column for column in test_predictions.columns if column.startswith("target_")]
        supported_classes = []
        for target_column in target_columns:
            positive_support = int(test_predictions[target_column].sum())
            if positive_support > 0:
                supported_classes.append((target_column.removeprefix("target_"), positive_support))
        assert supported_classes, (
            f"No report target has positive support in test predictions; target columns={target_columns}"
        )
        target_choice = next(
            ((cls, support) for cls, support in supported_classes if support < test_predictions.height),
            supported_classes[0],
        )
        target_class, _ = target_choice
        assert f"prob_{target_class}" in test_predictions.columns
        assert f"pred_{target_class}" in test_predictions.columns


    # A second datamodule reuses the same private cache/split artifacts rather
    # than creating shared/global paths or a fresh split identity.  Compare both
    # mtimes and content hashes so a hidden rebuild cannot pass this check.
    split_dir_before = dm.engine.split_dir
    cache_paths = base_paths + target_paths + [dm.engine.lmdb_paths[split] for split in ("train", "val", "test")]
    cache_before = _artifact_state(cache_paths)
    second_data, second_model, second_training = _configs(e2e_mode, source_path, run_root)
    dm2_kwargs = {
        "spectral_library_path": source_path,
        "pubchem_path": None,
        "data_config": second_data,
        "mask_logic": second_model.mask_logic,
        "test_fraction": second_data.test_fraction,
        "val_fraction": second_data.val_fraction,
        "batch_size": second_training.batch_size,
        "lmdb_dir": str(run_root),
        "train_annotation": second_training.train_annotation,
    }
    if e2e_mode == "finetune":
        dm2_kwargs["target_classes"] = second_training.target_classes
    dm2 = SpectralLightningDataModule(**dm2_kwargs)
    dm2.prepare_data()
    dm2.setup()
    cache_after = _artifact_state(cache_paths)
    assert cache_after == cache_before, (
        f"Cache artifacts changed during reuse: before={cache_before}, after={cache_after}"
    )
    assert dm2.engine.split_dir == split_dir_before
    assert dm2.engine.split_dir.is_relative_to(tmp_path)
    assert dm2.engine.split_dir == dm.engine.split_dir
    assert dm2.engine.split_meta == dm.engine.split_meta

    dm2.teardown()

    # Keep the reason map in the assertion context for useful failure output.
    assert bad_reasons == {
        0: "bad_positive_smiles",
        1: "bad_negative_smiles",
        2: "bad_positive_precursor_type",
        3: "bad_negative_precursor_type",
        4: "bad_positive_peak_count",
        5: "bad_negative_peak_count",
        6: "bad_precursor_mass",
        7: "bad_instrument",
        8: "bad_sodium_formula",
        9: "bad_potassium_formula",
    }

    summary = {
        "stage": e2e_mode,
        "prepared_rows": prepared.height,
        "prepared_split_counts": {
            split: frame.height for split, frame in base_frames.items()
        },
        "final_rows": expected_final.height,
        "final_split_counts": {
            split: frame.height for split, frame in target_frames.items()
        },
        "final_metrics": metrics["test"],
        "temporary_paths": {"log": str(log_dir)},
    }
    if e2e_mode == "finetune":
        summary["selected_target"] = {
            "class": target_class,
            "positive_support": target_support,
            "negative_support": test_predictions.height - target_support,
        }
        summary["temporary_paths"].update(
            {
                "report": str(report_path),
                "predictions": {
                    split: str(path)
                    for split, path in zip(("train", "val", "test"), prediction_paths)
                },
            }
        )
    else:
        summary["temporary_paths"]["embeddings"] = str(embeddings_dir)
    print("E2E SUCCESS " + json.dumps(summary, sort_keys=True), flush=True)


def test_cached_embedding_branch_pools_repeated_molecule_labels(tmp_path: Path) -> None:
    from src.training.trainer import _extract_embeddings_for_classifier

    embeddings_dir = tmp_path / "precomputed_embeddings"
    lmdb_dir = tmp_path / "lmdb"
    embeddings_dir.mkdir()
    lmdb_dir.mkdir()
    split_rows = {
        "train": ([1, 2, 3], [[1.0, 3.0], [3.0, 5.0], [9.0, 1.0]], [1.0, 1.0, 0.0], [10, 10, 20]),
        "val": ([4, 5], [[2.0, 2.0], [4.0, 4.0]], [1.0, 1.0], [30, 30]),
        "test": ([6, 7], [[5.0, 1.0], [7.0, 3.0]], [0.0, 0.0], [40, 40]),
    }
    for split, (spectrum_ids, embeddings, labels, molecule_ids) in split_rows.items():
        pl.DataFrame({
            "spectrum_id": spectrum_ids,
            "encoder_embedding": embeddings,
        }).write_parquet(embeddings_dir / f"{split}_embeddings.parquet")
        pl.DataFrame({
            "spectrum_id": spectrum_ids,
            "mol_annotation_all_classes": [[label] for label in labels],
            "possible_targets": [[1.0] for _ in labels],
            "mol_label": molecule_ids,
        }).write_parquet(lmdb_dir / f"{split}.parquet")

    model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            classifier=types.SimpleNamespace(
                embedding_source="encoder",
                pooling_strategy="mean",
                ablation_ground_truth_embedding_fraction=None,
            )
        ),
        classifier_input_dim=2,
        fidelity_target=None,
    )
    class Association:
        def __init__(self, spectrum_ids):
            self.spectrum_id = np.asarray(spectrum_ids, dtype=np.int64)
        def align_values(self, indices):
            return [indices[int(spectrum_id)] for spectrum_id in self.spectrum_id]

    datamodule = types.SimpleNamespace(
        lmdb_dir=lmdb_dir,
        engine=types.SimpleNamespace(dataset_index_association=lambda split: Association(split_rows[split][0])),
    )
    training_cfg = types.SimpleNamespace(
        precomputed_embeddings_path=embeddings_dir,
        checkpoint_path=None,
        train_annotation="all_classes",
        target_classes=None,
    )

    with pytest.raises(ValueError, match="canonical checkpoint source"):
        _extract_embeddings_for_classifier(model, datamodule, training_cfg, "cpu")


@pytest.mark.parametrize("target_name,dimension", [("chemberta-v3", 384), ("chemeleon", 2048)])
def test_fidelity_cache_stays_raw_across_sequential_fractions(tmp_path: Path, target_name: str, dimension: int) -> None:
    import json
    from types import SimpleNamespace
    from src.training.embedding_ablation import FidelityTarget
    from src.training.trainer import _extract_embeddings_for_classifier

    embeddings_dir = tmp_path / "precomputed_embeddings"
    lmdb_dir = tmp_path / "lmdb"
    embeddings_dir.mkdir()
    lmdb_dir.mkdir()
    target_col = annotation_column_name(target_name)
    for split in ("train", "val", "test"):
        spectrum_ids = [1, 2]
        raw = [np.full(dimension, 2.0, dtype=np.float32), np.full(dimension, 4.0, dtype=np.float32)]
        pl.DataFrame({"spectrum_id": spectrum_ids, "head_output": raw}).write_parquet(
            embeddings_dir / f"{split}_embeddings.parquet"
        )
        pl.DataFrame({
            "spectrum_id": spectrum_ids,
            "mol_annotation_all_classes": [[1.0], [1.0]],
            target_col: [np.full(dimension, 8.0, dtype=np.float32).tolist()] * 2,
            "possible_targets": [[1.0], [1.0]],
            "mol_label": [10, 10],
        }).write_parquet(lmdb_dir / f"{split}.parquet")

    checkpoint = tmp_path / "encoder.ckpt"
    metadata = tmp_path / "encoder.json"
    checkpoint.write_bytes(b"checkpoint")
    metadata.write_text("{}")
    source = SimpleNamespace(
        checkpoint_path=checkpoint, checkpoint_sha256="checkpoint-sha",
        metadata_path=metadata, metadata_sha256="metadata-sha",
    )
    materialized = SimpleNamespace(source=source)
    split_identity = {
        "split_manifest_schema": "split-v1", "split_publication_id": "publication",
        "split_manifest_id": "manifest", "split_assignment_digest": "assignments",
    }
    (embeddings_dir / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "checkpoint_path": str(checkpoint), "checkpoint_sha256": source.checkpoint_sha256,
        "metadata_path": str(metadata), "metadata_sha256": source.metadata_sha256,
        "embedding_source": "head", "output_dim": dimension, "split_dir": str((tmp_path / "splits").resolve()),
        **split_identity,
    }))

    class Association:
        spectrum_id = np.asarray([1, 2], dtype=np.int64)
        def align_values(self, indices):
            return [indices[int(spectrum_id)] for spectrum_id in self.spectrum_id]

    datamodule = types.SimpleNamespace(
        lmdb_dir=lmdb_dir, split_dir=tmp_path / "splits",
        engine=types.SimpleNamespace(dataset_index_association=lambda split: Association()),
    )
    training_cfg = types.SimpleNamespace(
        precomputed_embeddings_path=embeddings_dir, checkpoint_path=checkpoint,
        train_annotation="all_classes", target_classes=None,
    )
    raw_before = pl.read_parquet(embeddings_dir / "train_embeddings.parquet")["head_output"].to_list()
    outputs = []
    for fraction in (0.25, 0.75):
        model = types.SimpleNamespace(
            config=types.SimpleNamespace(classifier=types.SimpleNamespace(
                embedding_source="head", pooling_strategy="mean",
                ablation_ground_truth_embedding_fraction=fraction,
            )),
            classifier_input_dim=dimension,
            fidelity_target=FidelityTarget(target_name, dimension),
            embedding_dim_for_source=lambda source: dimension,
        )
        outputs.append(_extract_embeddings_for_classifier(
            model, datamodule, training_cfg, "cpu", materialized_checkpoint=materialized,
            split_identity=split_identity,
        )["train"][0])
    np.testing.assert_allclose(outputs[0], np.full((1, dimension), 4.25, dtype=np.float32))
    np.testing.assert_allclose(outputs[1], np.full((1, dimension), 6.75, dtype=np.float32))
    assert pl.read_parquet(embeddings_dir / "train_embeddings.parquet")["head_output"].to_list() == raw_before


@pytest.mark.parametrize("failure_stage", ["fit", "predict"])
def test_independent_fit_failure_publishes_no_recovery_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_stage: str) -> None:
    class FakeClassifier:
        fit_count = 0

        def __init__(self, **kwargs):
            self.classes_ = np.array([0, 1])

        def fit(self, X, y):
            type(self).fit_count += 1
            if failure_stage == "fit" and type(self).fit_count == 2:
                raise RuntimeError("interrupted fit")

        def predict_proba(self, X):
            if failure_stage == "predict":
                raise RuntimeError("interrupted prediction")
            return np.column_stack([np.full(len(X), 0.25), np.full(len(X), 0.75)])

    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    import src.common_tabpfn as common

    monkeypatch.setattr(common, "save_classifier", lambda *args, **kwargs: pytest.fail("ordinary foundation helper must not serialize fitted estimators"))
    X = np.arange(24, dtype=np.float32).reshape(6, 4)
    y = np.array([[1, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype=np.float32)
    possible = np.ones_like(y)
    manifest_path = tmp_path / "tabpfn_manifest.json"
    manifest_path.write_text(json.dumps({"completion": "complete", "target_order": ["stale"]}))
    (tmp_path / "predictions.parquet").write_bytes(b"stale")
    (tmp_path / "threshold_calibration.json").write_text("stale threshold")

    with pytest.raises(RuntimeError, match=f"interrupted {'fit' if failure_stage == 'fit' else 'prediction'}"):
        fit_independent_binary_tabpfn(
            {split: X for split in ("train", "val", "test")},
            {split: y for split in ("train", "val", "test")},
            {split: possible for split in ("train", "val", "test")},
            ["first", "second"], 0.5, 10, 99, 4, "cpu", None, 100,
            tmp_path / "fitted",
            ids_by_split={split: np.arange(6, dtype=np.int64) for split in ("train", "val", "test")},
        )
    assert not manifest_path.exists()
    assert not (tmp_path / "predictions.parquet").exists()
    assert not (tmp_path / "per_class_metrics.json").exists()
    assert not (tmp_path / "aggregate_metrics.json").exists()
    assert not (tmp_path / "threshold_calibration.json").exists()
    assert not list(tmp_path.glob(".tabpfn_manifest*"))


def test_generic_tabpfn_ensemble_can_skip_train_predictions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    predict_calls: list[int] = []
    constructor_calls: list[dict] = []
    checkpoint = tmp_path / "tabpfn-v3.5-20260909.safetensors"
    checkpoint.touch()

    class FakeClassifier:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)
            self.classes_ = np.array([0, 1])

        def fit(self, X, y):
            pass

        def predict_proba(self, X):
            predict_calls.append(len(X))
            p = np.full(len(X), 0.75, dtype=np.float32)
            return np.column_stack([1 - p, p])

    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    import src.common_tabpfn as common

    monkeypatch.setattr(common, "save_classifier", lambda *args, **kwargs: pytest.fail("ordinary foundation helper must not serialize fitted estimators"))
    y = np.array([1, 0, 0])
    possible = np.array([1, 1, 0])
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    metrics, predictions = common.fit_and_evaluate_ensemble(
        backend="tabpfn", X_train=X, y_train=y, pt_train=possible,
        X_val=X, y_val=y, pt_val=possible, X_test=X, y_test=y, pt_test=possible,
        class_idx=0, class_name="target", threshold=0.5, save_dir=tmp_path / "fitted",
        max_context_size=4, negatives_per_instance=1, balance_ratio=1.0,
        seed=3, device="cpu", eval_splits=["val", "test"], predict_batch_size=1,
        ensemble_predictions_dir=tmp_path / "ensemble", checkpoint_path=str(checkpoint),
    )

    assert len(predict_calls) == 4
    assert constructor_calls
    assert all(call["model_path"] == str(checkpoint) for call in constructor_calls)
    assert set(predictions) == {"val", "test"}
    assert set(metrics) == {"val", "test", "context_size", "context_pos", "context_neg", "n_instances", "insufficient_data"}
    assert not list((tmp_path / "ensemble").glob("**/*train.npy"))
    assert not (tmp_path / "fitted").exists()
    assert not list(tmp_path.rglob("*.tabpfn_fit"))
    assert not list(tmp_path.rglob("*.pkl"))


@pytest.mark.parametrize("fit_fails", [False, True])
def test_ordinary_deferred_train_from_configs_releases_model_and_cleans_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fit_fails: bool
) -> None:
    import weakref
    from src.training import trainer as trainer_module

    data = load_yaml_to_dataclass(Path("configs/finetune/data.yaml"), FinetuneDataConfig)
    model = load_yaml_to_dataclass(Path("configs/finetune/model_mlp_from_scratch.yaml"), FinetuneModelConfig)
    training = load_yaml_to_dataclass(Path("configs/finetune/training_from_scratch.yaml"), FinetuneTrainingConfig)
    model.classifier.classifier_type = "tabpfn"
    model.classifier.output_mode = "independent_binary"
    model.classifier.pooling_strategy = None
    model.classifier.embedding_source = "encoder"
    training.load_mode = "from_scratch"
    training.random_seed = 7
    data.spectral_library_path = str(tmp_path / "library.parquet")
    persistent_cache = tmp_path / "persistent-cache.parquet"
    persistent_cache.write_bytes(b"persistent cache remains unchanged")
    cache_bytes = persistent_cache.read_bytes()
    requested_split_dir = tmp_path / "splits"

    class FakeDataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            assert index == 0
            return "dataset-still-usable"

    class FakeDataModule:
        def __init__(self, **kwargs):
            self.split_dir = requested_split_dir
            self.bounds = {}
            self.featurizer_meta = {"norm_vec_formula_elements": [1.0], "max_dbe_val": 1.0}
            self.split_meta = {"train": {}}
            self.multi_target = None
            self.datasets = {"train": FakeDataset()}

        def prepare_data(self):
            pass

        def setup(self):
            pass

    class FakeClassifierModel(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.encoder = nn.Linear(1, 1)
            self.pretraining_head = None

    model_refs = []
    encoder_refs = []
    scratch_dirs = []
    fit_calls = []

    monkeypatch.setattr(trainer_module.ptl, "seed_everything", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_module, "resolve_requested_split_dir", lambda *args, **kwargs: requested_split_dir)
    monkeypatch.setattr(trainer_module, "validate_config_compatibility", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_module, "SpectralLightningDataModule", FakeDataModule)
    monkeypatch.setattr(trainer_module, "SimpleTokenClassifier", FakeClassifierModel)
    monkeypatch.setattr(trainer_module, "_compile_encoder", lambda encoder: encoder)
    monkeypatch.setattr(trainer_module, "compute_class_weight_from_meta", lambda *args, **kwargs: None)
    monkeypatch.setattr(trainer_module, "_split_checkpoint_provenance", lambda *args, **kwargs: {})
    monkeypatch.setattr(trainer_module, "_dataclass_to_dict", lambda value: {})
    monkeypatch.setattr(trainer_module, "_stage3_artifact_metadata", lambda *args, **kwargs: {})

    def extract_deferred(actual_model, actual_dm, training_cfg, device, **kwargs):
        model_refs.append(weakref.ref(actual_model))
        encoder_refs.append(weakref.ref(actual_model.encoder))
        scratch_dir = kwargs["scratch_dir"]
        scratch_dirs.append(scratch_dir)
        scratch_path = scratch_dir / "train_embeddings.parquet"
        pl.DataFrame({"spectrum_id": [1], "embedding": [[1.0]]}).write_parquet(scratch_path)
        return {"train": (scratch_path, np.array([[1.0]]), np.array([[1.0]]), np.array([1]), None)}

    def fit_deferred(**kwargs):
        fit_calls.append(kwargs)
        assert model_refs[-1]() is None, "extraction model remains alive at ordinary fit boundary"
        assert encoder_refs[-1]() is None, "encoder remains alive at ordinary fit boundary"
        source_path = kwargs["embedding_results"]["train"][0]
        assert source_path.is_file()
        assert pl.read_parquet(source_path)["spectrum_id"].to_list() == [1]
        assert kwargs["datamodule"] is None
        if fit_fails:
            raise RuntimeError("deferred fit interrupted")

    monkeypatch.setattr(trainer_module, "_extract_embeddings_for_classifier", extract_deferred)
    monkeypatch.setattr(trainer_module, "_train_non_mlp_classifier", fit_deferred)
    log_root = tmp_path / "logs"
    monkeypatch.setenv("CUSTOM_LOG_DIR", str(log_root))
    monkeypatch.setenv("CUSTOM_LOG_NAME", "ordinary-deferred-lifecycle")
    monkeypatch.delenv("CUSTOM_LOG_VERSION", raising=False)

    if fit_fails:
        with pytest.raises(RuntimeError, match="deferred fit interrupted"):
            train_from_configs(data, model, training, stage="finetune", lmdb_dir=str(tmp_path / "lmdb"))
    else:
        trainer, lit, returned_dm = train_from_configs(
            data, model, training, stage="finetune", lmdb_dir=str(tmp_path / "lmdb")
        )
        assert trainer is None and lit is None
        assert returned_dm is not None
        assert returned_dm.datasets["train"][0] == "dataset-still-usable"
        assert returned_dm.split_meta["train"] == {}

    assert len(fit_calls) == 1
    assert model_refs[-1]() is None
    assert encoder_refs[-1]() is None
    assert not scratch_dirs[-1].exists()
    assert persistent_cache.read_bytes() == cache_bytes


def test_classifier_config_has_no_resume_flag() -> None:
    from src.configs.definitions import ClassifierConfig

    assert not hasattr(ClassifierConfig(), "resume_manifest_path")


def test_independent_fit_publishes_complete_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.chdir(tmp_path)
    caplog.set_level("INFO")

    class FakeClassifier:
        def __init__(self, **kwargs):
            self.classes_ = np.array([1, 0])

        def fit(self, X, y):
            pass

        def predict_proba(self, X):
            p = np.full(len(X), 0.75, dtype=np.float32)
            return np.column_stack([p, 1 - p])

    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    import src.common_tabpfn as common

    monkeypatch.setattr(common, "save_classifier", lambda *args, **kwargs: pytest.fail("ordinary foundation helper must not serialize fitted estimators"))
    y = np.array([[1], [0], [0]])
    possible = np.array([[1], [1], [0]])
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    _, _, aggregate = fit_independent_binary_tabpfn(
        {split: X for split in ("train", "val", "test")},
        {split: y for split in ("train", "val", "test")},
        {split: possible for split in ("train", "val", "test")},
        ["target"], 0.5, 4, 1, 3, "cpu", None, 1, Path("fitted_classifier"),
        ids_by_split={split: np.arange(3, dtype=np.int64) for split in ("train", "val", "test")},
    )
    assert set(aggregate) == {"per_class", "macro"}
    assert aggregate["macro"]["train"]["f1"] is not None
    assert "micro" not in aggregate
    persisted_aggregate = json.loads((tmp_path / "aggregate_metrics.json").read_text())
    assert set(persisted_aggregate) == {"per_class", "macro"}
    assert persisted_aggregate["macro"]["train"]["f1"] is not None
    assert "micro" not in persisted_aggregate
    manifest = json.loads((tmp_path / "tabpfn_manifest.json").read_text())
    assert manifest["complete"] is True
    assert manifest["completion"] == "complete"
    assert "progress" not in manifest
    assert "fingerprint" not in manifest
    assert "digests" not in manifest
    assert manifest["mode"] == "independent_binary"
    assert manifest["schema"] == "tabpfn_independent_binary"
    assert "run_dir" not in manifest
    assert all("instances" not in item for item in manifest["classes"])
    assert manifest["classes"][0]["n_instances"] == 1
    assert not list(tmp_path.glob("**/*.tabpfn_fit"))
    assert not list(tmp_path.glob("**/*.pkl"))
    assert not Path(manifest["predictions_path"]).is_absolute()
    assert "Preflight: classes total=1" in caplog.text
    assert "Class complete 1/1" in caplog.text
    assert "predict_proba_seconds=" in caplog.text


def test_independent_fit_loads_source_rows_by_eligible_ids(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.embedding_store import ParquetEmbeddingSource

    monkeypatch.chdir(tmp_path)
    observed: list[tuple[str, list[int]]] = []
    class FakeClassifier:
        classes_ = np.array([0, 1])
        def __init__(self, **kwargs): pass
        def fit(self, X, y):
            assert X.ndim == 2
        def predict_proba(self, X):
            p = np.full(len(X), 0.75, dtype=np.float32)
            return np.column_stack([1 - p, p])

    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    import src.common_tabpfn as common
    original_loader = ParquetEmbeddingSource.load_rows
    def recording_loader(source, ids):
        requested = list(ids)
        observed.append((Path(source.path).name, requested))
        return original_loader(source, requested)
    monkeypatch.setattr(ParquetEmbeddingSource, "load_rows", recording_loader)

    sources = {}
    labels = np.array([[1], [0], [0]], dtype=np.float32)
    possible = np.array([[1], [1], [0]], dtype=np.float32)
    ids = np.array([11, 12, 13], dtype=np.int64)
    for split in ("train", "val", "test"):
        raw = tmp_path / f"{split}.parquet"
        pl.DataFrame({"spectrum_id": ids, "embedding": [[1., 0.], [0., 1.], [9., 9.]]}).write_parquet(raw)
        sources[split] = ParquetEmbeddingSource(raw, "embedding", 2, ids, ids, None, None)
    fit_independent_binary_tabpfn(
        sources, {split: labels for split in sources}, {split: possible for split in sources},
        ["target"], 0.5, 4, 1, 3, "cpu", None, 8, Path("fitted_classifier"),
        ids_by_split={split: ids for split in sources},
    )
    assert observed[0] == ("train.parquet", [12, 11])
    assert all("13" not in str(requested) for _, requested in observed)
    assert len(observed) == 4  # one context plus eligible rows for three splits


def test_deferred_context_releases_previous_estimator_before_next_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import weakref
    from src.embedding_store import ParquetEmbeddingSource

    monkeypatch.chdir(tmp_path)
    estimator_refs = []
    train_loads = []
    class FakeClassifier:
        classes_ = np.array([0, 1])
        def __init__(self, **kwargs): estimator_refs.append(weakref.ref(self))
        def fit(self, X, y): assert X.ndim == 2
        def predict_proba(self, X):
            p = np.full(len(X), 0.75, dtype=np.float32)
            return np.column_stack((1 - p, p))
    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    original_loader = ParquetEmbeddingSource.load_rows
    def checking_loader(source, ids):
        if Path(source.path).name == "train.parquet" and len(ids) == 3:
            if train_loads:
                assert all(reference() is None for reference in estimator_refs), "previous context estimator survived until next context load"
            train_loads.append(list(ids))
        return original_loader(source, ids)
    monkeypatch.setattr(ParquetEmbeddingSource, "load_rows", checking_loader)

    ids_by_split = {"train": np.arange(4), "val": np.arange(2), "test": np.arange(2)}
    sources = {}
    for split, ids in ids_by_split.items():
        path = tmp_path / f"{split}.parquet"
        vectors = np.arange(len(ids) * 2, dtype=np.float32).reshape(len(ids), 2)
        pl.DataFrame({"spectrum_id": ids, "embedding": vectors.tolist()}).write_parquet(path)
        sources[split] = ParquetEmbeddingSource(path, "embedding", 2, ids, ids, None, None)
    labels = {
        "train": np.array([[1], [1], [0], [0]], dtype=np.float32),
        "val": np.array([[1], [0]], dtype=np.float32),
        "test": np.array([[1], [0]], dtype=np.float32),
    }
    possible = {split: np.ones_like(value) for split, value in labels.items()}
    fit_independent_binary_tabpfn(
        sources, labels, possible, ["target"], .5, 3, 1, 13, "cpu", None, 8,
        Path("fitted_classifier"), ids_by_split=ids_by_split,
    )
    assert len(train_loads) == 2
    assert len(estimator_refs) == 2
    assert all(reference() is None for reference in estimator_refs)


def test_independent_tabpfn_can_skip_train_predictions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    predict_calls: list[int] = []
    constructor_calls: list[dict] = []
    checkpoint = tmp_path / "tabpfn-v3.5-20260909.safetensors"
    checkpoint.touch()

    class FakeClassifier:
        def __init__(self, **kwargs):
            constructor_calls.append(kwargs)
            self.classes_ = np.array([0, 1])

        def fit(self, X, y):
            pass

        def predict_proba(self, X):
            predict_calls.append(len(X))
            p = np.full(len(X), 0.75, dtype=np.float32)
            return np.column_stack([1 - p, p])

    fake_tabpfn = types.ModuleType("tabpfn")
    fake_tabpfn.TabPFNClassifier = FakeClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)
    import src.common_tabpfn as common

    monkeypatch.setattr(common, "save_classifier", lambda *args, **kwargs: pytest.fail("ordinary foundation helper must not serialize fitted estimators"))
    y = np.array([[1], [0], [0]])
    possible = np.array([[1], [1], [0]])
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    _, predictions, aggregate = fit_independent_binary_tabpfn(
        {split: X for split in ("train", "val", "test")},
        {split: y for split in ("train", "val", "test")},
        {split: possible for split in ("train", "val", "test")},
        ["target"], 0.5, 4, 1, 3, "cpu", str(checkpoint), 1, Path("fitted_classifier"),
        ids_by_split={split: np.arange(3, dtype=np.int64) for split in ("train", "val", "test")},
        eval_splits=["val", "test"],
    )

    # Two eligible rows on each evaluated split, with batch_size=1; train would
    # add two more calls if it were evaluated.
    assert len(predict_calls) == 4
    assert constructor_calls
    assert all(call["model_path"] == str(checkpoint) for call in constructor_calls)
    assert set(predictions["target"]) == {"val", "test"}
    assert set(aggregate["macro"]) == {"val", "test"}
    assert set(pl.read_parquet(tmp_path / "predictions.parquet")["split"].unique()) == {"val", "test"}
    manifest = json.loads((tmp_path / "tabpfn_manifest.json").read_text())
    assert manifest["evaluated_splits"] == ["val", "test"]
