import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from src.configs.definitions import (
    ClassifierConfig,
    EncoderArchitectureConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
)
from src.configs.validation import validate_finetune_data_config_against_checkpoint as _validate_finetune_data_config_against_checkpoint
from src.model.checkpoint_metadata import resolve_checkpoint_source


def validate_finetune_data_config_against_checkpoint(data_config, checkpoint_path, requested_split_dir=None):
    """Test adapter resolves the canonical source before invoking the validator."""
    source = resolve_checkpoint_source(checkpoint_path)
    return _validate_finetune_data_config_against_checkpoint(
        data_config, source, requested_split_dir
    )
from src.data import dataset_splitting
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import assignment_digest, class_order_digest, publish, read_and_validate, SCHEMA as SPLIT_SCHEMA
from src.training.tuning_logger import TuningStudyLogger


@pytest.fixture
def active_data_config() -> FinetuneDataConfig:
    return FinetuneDataConfig(
        spectral_library_path="library.parquet",
        splitting_method="bitbirch_stratified",
        splitting_seed=17,
    )


def _write_canonical_split(split_dir, seed=17):
    split_dir.mkdir(parents=True, exist_ok=True)
    assignments = {}
    fold_keys = (("train", "K0"), ("val", "K1"), ("test", "K2"))
    for fold, (split, key) in enumerate(fold_keys):
        assignments[key] = fold
        pl.DataFrame({"base_inchikey": [key], "spectrum_id": [fold]}).write_parquet(
            split_dir / f"{split}_base.parquet"
        )
    zero = [0] * len(FLAT_CLASSES)
    payload = {
        "schema": SPLIT_SCHEMA,
        "molecule_key": "base_inchikey",
        "flat_classes": list(FLAT_CLASSES),
        "class_order_digest": class_order_digest(list(FLAT_CLASSES)),
        "annotation_width": len(FLAT_CLASSES),
        "primary_class_rule": "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index",
        "fallback_contract": dataset_splitting.FALLBACK_CONTRACT,
        "ordering_contract": dataset_splitting.ORDERING_CONTRACT,
        "splitting_config": {
            "seed": seed, "test_fraction": 0.1, "validate_fraction": 0.1,
            "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4", "bitbirch_fp_size": 2048,
            "bitbirch_branching_factor": 50, "bitbirch_tolerance": 0.8,
        },
        "subset_counts": {"positive": {"molecules": 0, "spectra": 0, "fold_molecules": [0, 0, 0], "fold_spectra": [0, 0, 0]}, "negative": {"molecules": 3, "spectra": 3, "fold_molecules": [1, 1, 1], "fold_spectra": [1, 1, 1]}},
        "subset_outcomes": {"positive": {"outcome": "bitbirch", "molecule_count": 0, "cluster_count": 0, "fold_counts": [0, 0, 0], "bitbirch_fold_counts": [0, 0, 0], "fold_relative_errors": {}, "local_seed": 0, "large_cluster_count": 0, "small_cluster_count": 0, "large_cluster_molecules": 0, "small_cluster_molecules": 0}, "negative": {"outcome": "bitbirch", "molecule_count": 3, "cluster_count": 3, "fold_counts": [1, 1, 1], "bitbirch_fold_counts": [1, 1, 1], "fold_relative_errors": {}, "local_seed": 0, "large_cluster_count": 3, "small_cluster_count": 0, "large_cluster_molecules": 3, "small_cluster_molecules": 0}},
        "totals": {"molecules": 3, "spectra": 3, "fold_molecules": [1, 1, 1], "fold_spectra": [1, 1, 1]},
        "assignment_digest": assignment_digest(assignments),
    }
    manifest = publish(payload, split_dir)
    return manifest


def write_checkpoint_config(tmp_path, data_config):
    checkpoint_path = tmp_path / "best_model.ckpt"
    checkpoint_path.touch()
    split_dir = tmp_path / "encoder_split"
    manifest = _write_canonical_split(split_dir)
    (tmp_path / "configs_used.json").write_text(
        json.dumps({"resolved_split_dir": str(split_dir), "split_manifest_schema": manifest["schema"], "split_publication_id": manifest["publication_id"], "split_manifest_id": manifest["manifest_id"], "split_assignment_digest": manifest["assignment_digest"], "model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": "none", "use_collision_energy": "always"}, "training_config": {"train_annotation": "class"}, "data_config": data_config})
    )
    return str(checkpoint_path)


def test_finetune_training_config_rejects_unsupported_load_mode():
    with pytest.raises(ValueError, match="head_only.*Supported|must be one of"):
        FinetuneTrainingConfig(load_mode="head_only")


def test_matching_checkpoint_data_config_passes(tmp_path, active_data_config):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "library.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )

    validate_finetune_data_config_against_checkpoint(
        active_data_config, checkpoint_path, tmp_path / "encoder_split"
    )


def test_provenance_validation_consumes_source_without_tensor_load(tmp_path, active_data_config, monkeypatch):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "library.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )
    source = resolve_checkpoint_source(checkpoint_path)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("provenance validation loaded tensors"))
    _validate_finetune_data_config_against_checkpoint(
        active_data_config, source, tmp_path / "encoder_split"
    )


def _write_list_exclusion_checkpoint(tmp_path, mask_logic="none"):
    from dataclasses import asdict
    from src.data import token_datamodule
    from src.data.list_exclusion_manifest import publish_list_exclusion_split, split_list_exclusion

    source_path = tmp_path / "library.parquet"
    source_path.write_bytes(b"raw-source")
    exclusion = tmp_path / "excluded.csv"
    exclusion.write_text("base_inchikey\nDROP\n")
    config = FinetuneDataConfig(
        spectral_library_path=str(source_path), splitting_method="list_exclusion",
        exclusion_list_csv=str(exclusion), cv_folds=1,
    )
    prepared = pl.DataFrame({
        "base_inchikey": ["KEEP", "DROP"], "spectrum_id": [1, 2],
        "mol_label": [10, 20], "precursor_mz": [100.0, 200.0],
    })
    requested = tmp_path / "split"
    prepared.write_parquet(tmp_path / "base_dataset.parquet")
    identity = token_datamodule._cv_base_cache_identity(source_path, config, mask_logic)
    split = split_list_exclusion(
        prepared, exclusion, source_bytes_sha256=identity["source_bytes_sha256"],
        preparation_identity=identity["preparation_contract"],
    )
    publish_list_exclusion_split(split, requested)
    manifest = split.manifest
    checkpoint_dir = tmp_path / "encoder"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "best_model.ckpt"
    checkpoint_path.touch()
    payload = {
        "resolved_split_dir": str(requested.resolve()),
        "split_manifest_schema": manifest["schema"],
        "split_manifest_id": manifest["manifest_id"],
        "split_publication_id": manifest["publication_id"],
        "split_assignment_digest": manifest["assignment_digest"],
        "split_source_bytes_sha256": manifest["source_bytes_sha256"],
        "split_prepared_source_digest": manifest["prepared_source_digest"],
        "split_exclusion_keys_digest": manifest["exclusion_keys_digest"],
        "split_preparation_digest": manifest["preparation_digest"],
        "data_config": asdict(config),
        "model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": mask_logic, "use_collision_energy": "always"},
    }
    (checkpoint_dir / "configs_used.json").write_text(json.dumps(payload))
    return config, requested, checkpoint_path


def test_list_exclusion_preflight_rejects_current_preparation_before_tensor_load(tmp_path, monkeypatch):
    config, requested, checkpoint_path = _write_list_exclusion_checkpoint(tmp_path)
    source = resolve_checkpoint_source(checkpoint_path)
    config.store_mask = not config.store_mask
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("tensor materialized before current preparation preflight"))
    with pytest.raises(ValueError, match="preparation identity mismatch"):
        _validate_finetune_data_config_against_checkpoint(
            config, source, requested, mask_logic="none",
        )


@pytest.mark.parametrize("mask_logic", ["none", "formula_dominance"])
def test_trainer_and_tuning_use_real_list_exclusion_preflight_for_inherited_mask(
    tmp_path, monkeypatch, mask_logic,
):
    import src.model.checkpoint_metadata as checkpoint_metadata
    import src.training.trainer as trainer
    import src.training.hyperparam_tune as hyperparam_tune

    data, requested, checkpoint = _write_list_exclusion_checkpoint(tmp_path, mask_logic)
    monkeypatch.setattr(trainer, "resolve_requested_split_dir", lambda *args: requested)
    monkeypatch.setattr(hyperparam_tune, "resolve_requested_split_dir", lambda *args: requested)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("caller loaded checkpoint tensors during provenance preflight"))

    class ReachedMaterialization(Exception):
        pass

    monkeypatch.setattr(
        checkpoint_metadata, "materialize_checkpoint",
        lambda *args, **kwargs: (_ for _ in ()).throw(ReachedMaterialization()),
    )
    monkeypatch.setattr(
        trainer, "SpectralLightningDataModule",
        lambda **kwargs: pytest.fail("trainer constructed a datamodule before materialization boundary"),
    )
    model = FinetuneModelConfig()
    training = FinetuneTrainingConfig(
        random_seed=17, threshold_strategy="fixed", load_mode="encoder_only",
        checkpoint_path=str(checkpoint),
    )
    with pytest.raises(ReachedMaterialization):
        trainer._train_from_configs_impl(data, model, training, lmdb_dir=str(tmp_path / "lmdb"))
    assert model.mask_logic is None

    source = hyperparam_tune._validate_finetune_checkpoint_before_tuning(
        data, checkpoint, "encoder_only", model_cfg=model, requested_split_dir=requested,
    )
    assert source.mask_logic == mask_logic
    assert model.mask_logic is None

    data.store_mask = not data.store_mask
    with pytest.raises(ValueError, match="preparation identity mismatch"):
        trainer._train_from_configs_impl(data, model, training, lmdb_dir=str(tmp_path / "lmdb"))
    with pytest.raises(ValueError, match="preparation identity mismatch"):
        hyperparam_tune._validate_finetune_checkpoint_before_tuning(
            data, checkpoint, "encoder_only", model_cfg=model, requested_split_dir=requested,
        )


def test_trainer_and_tuning_preflight_receive_checkpoint_owned_mask(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import src.model.checkpoint_metadata as checkpoint_metadata
    import src.training.trainer as trainer
    import src.training.hyperparam_tune as hyperparam_tune

    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.touch()
    source = SimpleNamespace(
        checkpoint_path=checkpoint, checkpoint_sha256="hash", metadata_path=checkpoint.with_suffix(".json"),
        metadata_sha256="metadata-hash", stage="pretrain", mask_logic="formula_dominance",
        head_provenance=None,
    )
    monkeypatch.setattr(checkpoint_metadata, "resolve_checkpoint_source", lambda *args, **kwargs: source)
    split = tmp_path / "split"
    monkeypatch.setattr(trainer, "resolve_requested_split_dir", lambda *args: split)
    captured = []
    monkeypatch.setattr(
        trainer, "validate_finetune_data_config_against_checkpoint",
        lambda **kwargs: captured.append(kwargs["mask_logic"]),
    )
    class ReachedPreflightBoundary(Exception):
        pass
    monkeypatch.setattr(
        checkpoint_metadata, "materialize_checkpoint",
        lambda *args, **kwargs: (_ for _ in ()).throw(ReachedPreflightBoundary()),
    )
    data = FinetuneDataConfig(spectral_library_path=str(tmp_path / "library.parquet"))
    model = FinetuneModelConfig()
    training = FinetuneTrainingConfig(
        random_seed=17, load_mode="encoder_only", checkpoint_path=str(checkpoint),
    )
    with pytest.raises(ReachedPreflightBoundary):
        trainer._train_from_configs_impl(data, model, training, lmdb_dir=str(tmp_path / "lmdb"))
    assert captured == ["formula_dominance"]
    assert model.mask_logic is None

    monkeypatch.setattr(hyperparam_tune, "resolve_checkpoint_source", lambda *args, **kwargs: source)
    monkeypatch.setattr(
        hyperparam_tune, "validate_finetune_data_config_against_checkpoint",
        lambda **kwargs: captured.append(kwargs["mask_logic"]),
    )
    returned = hyperparam_tune._validate_finetune_checkpoint_before_tuning(
        data, checkpoint, "encoder_only", model_cfg=model, requested_split_dir=split,
    )
    assert returned is source
    assert captured == ["formula_dominance", "formula_dominance"]
    assert model.mask_logic is None


def test_bitbirch_same_path_republication_rejects_checkpoint_provenance(tmp_path, monkeypatch):
    """A replaced manifest at the same path is not the encoder's split."""
    source = tmp_path / "library.parquet"
    values = []
    for index in range(len(FLAT_CLASSES)):
        row = [0] * len(FLAT_CLASSES)
        row[index] = 1
        values.append(row)
    pl.DataFrame(
        {
            "base_inchikey": [f"K{i}" for i in range(8)],
            "smiles": ["CC", "CCC", "CCN", "CCCl", "CCO", "CCCC", "CCCCC", "CCCCCC"],
            "universal_all_classes": values[:5] + [[0] * len(FLAT_CLASSES)] * 3,
        },
        schema={
            "base_inchikey": pl.String,
            "smiles": pl.String,
            "universal_all_classes": pl.Array(pl.Int64, len(FLAT_CLASSES)),
        },
    ).write_parquet(source)
    monkeypatch.setattr(
        dataset_splitting.bblean,
        "fps_from_smiles",
        lambda smiles, **kwargs: np.zeros(
            (len(smiles), (kwargs["n_features"] + 7) // 8), dtype=np.uint8
        ),
    )

    class SingletonBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]

        def get_cluster_mol_ids(self, sort=True):
            return [[index] for index in range(self.count)]

    monkeypatch.setattr(dataset_splitting.bblean, "BitBirch", lambda **kwargs: SingletonBitBirch())
    split_dir = tmp_path / "split"
    dataset_splitting.split_by_bitbirch_stratified(
        source,
        split_dir,
        test_fraction=0.2,
        validate_fraction=0.2,
        bitbirch_fp_size=8,
    )
    original = read_and_validate(split_dir)
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    checkpoint_path = checkpoint_dir / "best_model.ckpt"
    checkpoint_path.touch()
    data_payload = {
        "spectral_library_path": str(source),
        "splitting_method": "bitbirch_stratified",
        "splitting_seed": 42,
    }
    (checkpoint_dir / "configs_used.json").write_text(json.dumps({
        "resolved_split_dir": str(split_dir.resolve()),
        "split_manifest_schema": original["schema"],
        "split_publication_id": original["publication_id"],
        "split_manifest_id": original["manifest_id"],
        "split_assignment_digest": original["assignment_digest"],
        "model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": "none", "use_collision_energy": "always"},
        "training_config": {"train_annotation": "class"},
        "data_config": data_payload,
    }))
    config = FinetuneDataConfig(
        spectral_library_path=str(source),
        splitting_method="bitbirch_stratified",
        splitting_seed=42,
        test_fraction=0.2,
        val_fraction=0.2,
        bitbirch_fp_size=8,
    )
    validate_finetune_data_config_against_checkpoint(config, str(checkpoint_path), split_dir)

    replacement = dict(original)
    replacement.pop("publication_id")
    replacement.pop("manifest_id")
    # Publication is intentionally exclusive; replacing a cache requires an
    # explicit removal by the caller rather than an atomic overwrite.
    (split_dir / "split_manifest.json").unlink()
    republished = publish(replacement, split_dir)
    assert republished["assignment_digest"] == original["assignment_digest"]
    assert republished["publication_id"] != original["publication_id"]
    with pytest.raises(ValueError, match="split_publication_id"):
        validate_finetune_data_config_against_checkpoint(config, str(checkpoint_path), split_dir)


def test_bitbirch_tuning_config_save_records_validated_manifest_provenance(
    tmp_path, monkeypatch
):
    source = tmp_path / "library.parquet"
    zero = [0] * len(FLAT_CLASSES)
    positive = list(zero)
    positive[0] = 1
    pl.DataFrame(
        {
            "base_inchikey": ["P0", "P1", "N0", "N1"],
            "smiles": ["CC", "CCC", "CCO", "CCCC"],
            "universal_all_classes": [positive, positive, zero, zero],
        },
        schema={
            "base_inchikey": pl.String,
            "smiles": pl.String,
            "universal_all_classes": pl.Array(pl.Int64, len(FLAT_CLASSES)),
        },
    ).write_parquet(source)
    monkeypatch.setattr(
        dataset_splitting.bblean,
        "fps_from_smiles",
        lambda smiles, **kwargs: np.zeros(
            (len(smiles), (kwargs["n_features"] + 7) // 8), dtype=np.uint8
        ),
    )

    class SingletonBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]
        def get_cluster_mol_ids(self, sort=True):
            return [[index] for index in range(self.count)]

    monkeypatch.setattr(dataset_splitting.bblean, "BitBirch", lambda **kwargs: SingletonBitBirch())
    split_dir = tmp_path / "split"
    dataset_splitting.split_by_bitbirch_stratified(
        source, split_dir, test_fraction=.25, validate_fraction=.25, bitbirch_fp_size=8
    )
    data_config = FinetuneDataConfig(
        spectral_library_path=str(source), splitting_method="bitbirch_stratified",
        splitting_seed=42, test_fraction=.25, val_fraction=.25, bitbirch_fp_size=8,
    )
    study_logger = TuningStudyLogger(study_name="manifest", base_dir=str(tmp_path / "logs"))
    study_logger.save_trial_config(
        trial_number=0, data_cfg=data_config, model_cfg=FinetuneModelConfig(mask_logic="none"),
        training_cfg=FinetuneTrainingConfig(), resolved_split_dir=split_dir,
    )
    payload = json.loads((study_logger.get_log_dir() / "trial_0" / "configs_used.json").read_text())
    manifest = read_and_validate(split_dir)
    assert payload["resolved_split_dir"] == str(split_dir.resolve())
    assert payload["split_manifest_schema"] == manifest["schema"]
    assert payload["split_publication_id"] == manifest["publication_id"]
    assert payload["split_manifest_id"] == manifest["manifest_id"]
    assert payload["split_assignment_digest"] == manifest["assignment_digest"]


def test_tuning_trial_checkpoint_writes_strict_provenance_and_is_reusable(
    tmp_path, active_data_config
):
    split_dir = tmp_path / "encoder_split"
    _write_canonical_split(split_dir)

    study_logger = TuningStudyLogger(
        study_name="provenance", base_dir=str(tmp_path / "tuning")
    )
    model_config = FinetuneModelConfig(
        encoder_architecture=EncoderArchitectureConfig(hidden_dim=16, depth=2, heads=4),
        mask_logic="none",
        use_collision_energy="always",
    )
    training_config = FinetuneTrainingConfig()
    study_logger.save_trial_config(
        trial_number=3,
        data_cfg=active_data_config,
        model_cfg=model_config,
        training_cfg=training_config,
        resolved_split_dir=tmp_path / "encoder_split",
    )
    checkpoint_path = study_logger.get_log_dir() / "trial_3" / "best_model.ckpt"
    checkpoint_path.touch()

    configs_path = checkpoint_path.parent / "configs_used.json"
    payload = json.loads(configs_path.read_text())
    assert payload["resolved_split_dir"] == str((tmp_path / "encoder_split").resolve())
    assert "trial_number" not in payload

    validate_finetune_data_config_against_checkpoint(
        active_data_config,
        str(checkpoint_path),
        tmp_path / "encoder_split",
    )

    study_logger.save_best_trial_config(
        trial_number=3,
        data_cfg=active_data_config,
        model_cfg=model_config,
        training_cfg=training_config,
        resolved_split_dir=split_dir,
    )
    best_checkpoint_path = study_logger.get_log_dir() / "best_model.ckpt"
    best_checkpoint_path.touch()
    validate_finetune_data_config_against_checkpoint(
        active_data_config,
        str(best_checkpoint_path),
        split_dir,
    )


@pytest.mark.parametrize(
    ("field", "checkpoint_value", "expected_text"),
    [
        (
            "spectral_library_path",
            "other_library.parquet",
            "spectral_library_path (spectral library source file)",
        ),
        ("splitting_method", "random", "splitting_method (split method)"),
        ("splitting_seed", 18, "splitting_seed (split seed)"),
    ],
)
def test_mismatching_checkpoint_data_config_fails_with_both_values(
    tmp_path, active_data_config, field, checkpoint_value, expected_text
):
    checkpoint_data_config = {
        "spectral_library_path": "library.parquet",
        "splitting_method": "bitbirch_stratified",
        "splitting_seed": 17,
    }
    checkpoint_data_config[field] = checkpoint_value
    checkpoint_path = write_checkpoint_config(tmp_path, checkpoint_data_config)

    with pytest.raises(ValueError) as exc_info:
        validate_finetune_data_config_against_checkpoint(
            active_data_config, checkpoint_path, tmp_path / "encoder_split"
        )

    message = str(exc_info.value)
    assert expected_text in message
    assert "active_config=" in message
    assert "checkpoint=" in message
    assert checkpoint_path in message


def test_tuning_validates_checkpoint_before_logger_or_datamodule(
    tmp_path, active_data_config, monkeypatch
):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "different.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )

    from types import SimpleNamespace

    import src.training.hyperparam_tune as tuning_module
    from src.configs.definitions import TuningConfig

    args = SimpleNamespace(
        stage="finetune",
        spectral_library=None,
        pubchem=None,
        lmdb_dir=None,
        data_config=object(),
        model_config=object(),
        training_config=object(),
        tuning_config=object(),
        checkpoint_path=Path(checkpoint_path),
        load_mode="encoder_only",
    )
    monkeypatch.setattr(tuning_module, "parse_args", lambda: args)

    data_cfg = active_data_config
    model_cfg = FinetuneModelConfig(mask_logic="none")
    training_cfg = FinetuneTrainingConfig(
        load_mode="encoder_only", checkpoint_path=checkpoint_path
    )
    tuning_cfg = TuningConfig(trials=1)

    def fake_load_yaml(_path, config_type):
        configs = {
            FinetuneDataConfig: data_cfg,
            FinetuneModelConfig: model_cfg,
            FinetuneTrainingConfig: training_cfg,
            TuningConfig: tuning_cfg,
        }
        return configs[config_type]

    monkeypatch.setattr(tuning_module, "load_yaml_to_dataclass", fake_load_yaml)
    monkeypatch.setattr(tuning_module, "validate_config_compatibility", lambda *_: None)
    monkeypatch.setattr(tuning_module, "resolve_requested_split_dir", lambda *_: tmp_path / "encoder_split")
    monkeypatch.setattr(
        tuning_module,
        "TuningStudyLogger",
        lambda **_: pytest.fail("study logger was constructed before validation"),
    )
    monkeypatch.setattr(
        tuning_module,
        "SpectralLightningDataModule",
        lambda **_: pytest.fail("datamodule was constructed before validation"),
    )
    monkeypatch.setattr(
        tuning_module.optuna,
        "create_study",
        lambda **_: pytest.fail("study was created before validation"),
    )

    with pytest.raises(ValueError, match="spectral_library_path"):
        tuning_module.main()


def test_cli_spectral_library_is_rejected_for_finetuning(monkeypatch):
    from types import SimpleNamespace

    import src.training.main as main_module

    args = SimpleNamespace(
        stage="finetune",
        data_config=object(),
        model_config=object(),
        training_config=object(),
        config=None,
        spectral_library=Path("runtime.parquet"),
        lmdb_dir=None,
        pubchem=None,
        ssl_method=None,
        ssl_weight=None,
        ssl_start_epoch=None,
        checkpoint_path=None,
        load_mode=None,
        encoder_checkpoint_dir=None,
        head_checkpoint_dir=None,
        generate_data_only=False,
        fold_id=None,
        output_dir_override=None,
        checkpoint_path_override=None,
        source_file=None,
        embedding_type=None,
        cache_dir=None,
    )
    loaded = {
        FinetuneDataConfig: FinetuneDataConfig(spectral_library_path="configured.parquet"),
        FinetuneModelConfig: FinetuneModelConfig(mask_logic="none"),
        FinetuneTrainingConfig: FinetuneTrainingConfig(),
    }

    monkeypatch.setattr(main_module.argparse.ArgumentParser, "parse_args", lambda self: args)
    monkeypatch.setattr(
        main_module,
        "load_config_with_fallback",
        lambda _path, config_type: loaded[config_type],
    )

    with pytest.raises(ValueError, match="does not accept --spectral-library"):
        main_module.main()


def test_runtime_spectral_library_is_rejected_for_finetuning(
    active_data_config,
):
    import src.training.trainer as trainer_module

    with pytest.raises(ValueError, match="does not accept a runtime spectral-library"):
        trainer_module.train_from_configs(
            data_cfg=active_data_config,
            model_cfg=FinetuneModelConfig(mask_logic="none"),
            training_cfg=FinetuneTrainingConfig(load_mode="from_scratch"),
            spectral_library=Path("runtime.parquet"),
            lmdb_dir="unused",
        )


@pytest.mark.parametrize("embedding_source", ["head", "last_hidden_layer"])
def test_pretraining_head_checkpoint_is_validated_even_from_scratch(
    tmp_path, active_data_config, monkeypatch, embedding_source
):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "different.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )

    import src.training.trainer as trainer_module

    monkeypatch.setattr(
        trainer_module,
        "SpectralLightningDataModule",
        lambda **kwargs: pytest.fail("data module was reached before compatibility validation"),
    )
    model_cfg = FinetuneModelConfig(
        mask_logic="none",
        classifier=ClassifierConfig(embedding_source=embedding_source),
    )

    with pytest.raises(ValueError, match="different split"):
        trainer_module.train_from_configs(
            data_cfg=active_data_config,
            model_cfg=model_cfg,
            training_cfg=FinetuneTrainingConfig(
                load_mode="encoder_and_representation_head", checkpoint_path=checkpoint_path
            ),
            spectral_library=None,
            lmdb_dir="unused",
        )


def test_encoder_loading_mode_without_checkpoint_fails_before_tuning_setup(
    active_data_config, monkeypatch
):
    import src.training.hyperparam_tune as tuning_module

    monkeypatch.setattr(
        tuning_module,
        "validate_finetune_data_config_against_checkpoint",
        lambda **kwargs: pytest.fail("provenance validation should not run without a checkpoint"),
    )

    with pytest.raises(ValueError, match="requires checkpoint_path"):
        tuning_module._validate_finetune_checkpoint_before_tuning(
            data_cfg=active_data_config,
            checkpoint_path=None,
            load_mode="encoder_only",
        )


def test_missing_checkpoint_data_config_fails_without_fallback(
    tmp_path, active_data_config
):
    checkpoint_path = tmp_path / "best_model.ckpt"
    checkpoint_path.touch()
    (tmp_path / "configs_used.json").write_text(json.dumps({"model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": "none", "use_collision_energy": "always"}}))

    with pytest.raises(ValueError, match="no 'data_config'") as exc_info:
        validate_finetune_data_config_against_checkpoint(
            active_data_config, str(checkpoint_path)
        )

    assert str(checkpoint_path) in str(exc_info.value)


@pytest.mark.parametrize(
    "load_mode",
    [
        "resume",
        "encoder_only",
        "encoder_and_representation_head",
        "strict",
        "finetuned_encoder",
        "finetuned_full",
    ],
)
def test_encoder_loading_modes_validate_before_datamodule_or_load_weights(
    tmp_path, active_data_config, load_mode, monkeypatch
):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "different.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )

    import src.training.trainer as trainer_module

    monkeypatch.setattr(
        trainer_module,
        "SpectralLightningDataModule",
        lambda **kwargs: pytest.fail("data module was reached before compatibility validation"),
    )
    monkeypatch.setattr(
        trainer_module,
        "load_weights",
        lambda *args, **kwargs: pytest.fail("load_weights was reached before compatibility validation"),
    )

    with pytest.raises(ValueError, match="different split"):
        trainer_module.train_from_configs(
            data_cfg=active_data_config,
            model_cfg=FinetuneModelConfig(mask_logic="none"),
            training_cfg=FinetuneTrainingConfig(
                load_mode=load_mode, checkpoint_path=checkpoint_path
            ),
            spectral_library=None,
            lmdb_dir="unused",
        )


@pytest.mark.parametrize("embedding_source", ["head", "last_hidden_layer"])
def test_tuning_pretraining_head_path_validates_provenance_before_materialization(
    tmp_path, active_data_config, embedding_source
):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "different.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )

    from src.training.hyperparam_tune import (
        _validate_finetune_checkpoint_before_tuning,
    )

    model_cfg = FinetuneModelConfig(
        mask_logic="none",
        classifier=ClassifierConfig(embedding_source=embedding_source),
    )
    with pytest.raises(ValueError, match="spectral_library_path"):
        _validate_finetune_checkpoint_before_tuning(
            data_cfg=active_data_config,
            checkpoint_path=Path(checkpoint_path),
            load_mode="encoder_and_representation_head",
            model_cfg=model_cfg,
            requested_split_dir=tmp_path / "encoder_split",
        )


def test_exact_split_mismatch_rejected_even_when_split_metadata_matches(tmp_path, active_data_config):
    checkpoint_path = write_checkpoint_config(
        tmp_path,
        {
            "spectral_library_path": "library.parquet",
            "splitting_method": "bitbirch_stratified",
            "splitting_seed": 17,
        },
    )
    requested = tmp_path / "different_split"
    requested.mkdir()
    for split in ("train", "val", "test"):
        pl.DataFrame({"spectrum_id": [1]}).write_parquet(
            requested / f"{split}_base.parquet"
        )

    with pytest.raises(ValueError) as exc_info:
        validate_finetune_data_config_against_checkpoint(
            active_data_config, checkpoint_path, requested
        )
    message = str(exc_info.value)
    assert "encoder split" in message
    assert str(tmp_path / "encoder_split") in message
    assert str(requested) in message
    assert "Pretrained encoder weights cannot be used with a different split" in message


def test_historical_checkpoint_without_resolved_split_provenance_is_rejected(
    tmp_path, active_data_config
):
    checkpoint_path = tmp_path / "best_model.ckpt"
    checkpoint_path.touch()
    (tmp_path / "configs_used.json").write_text(
        json.dumps(
            {
                "model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": "none", "use_collision_energy": "always"},
                "data_config": {
                    "spectral_library_path": "library.parquet",
                    "splitting_method": "bitbirch_stratified",
                    "splitting_seed": 17,
                }
            }
        )
    )
    requested = tmp_path / "requested"
    with pytest.raises(ValueError, match="no resolved_split_dir provenance") as exc_info:
        validate_finetune_data_config_against_checkpoint(
            active_data_config, checkpoint_path, requested
        )
    assert str(checkpoint_path) in str(exc_info.value)
    assert str(requested.resolve()) in str(exc_info.value)


def test_recorded_split_must_be_complete(tmp_path, active_data_config):
    checkpoint_path = tmp_path / "best_model.ckpt"
    checkpoint_path.touch()
    recorded = tmp_path / "incomplete"
    recorded.mkdir()
    (recorded / "train_base.parquet").write_bytes(b"not parquet")
    (tmp_path / "configs_used.json").write_text(
        json.dumps({"resolved_split_dir": str(recorded), "model_config": {"architecture": {"hidden_dim": 16, "depth": 2, "heads": 4}, "mask_logic": "none", "use_collision_energy": "always"}, "data_config": {}})
    )
    requested = tmp_path / "requested"
    with pytest.raises(ValueError, match="not a complete base split"):
        validate_finetune_data_config_against_checkpoint(
            active_data_config, checkpoint_path, requested
        )


def test_tuning_preserves_configured_embedding_source_and_model_fields():
    from src.training.hyperparam_tune import _copy_tuned_model_config

    base_model_cfg = FinetuneModelConfig(
        mask_logic="none",
        classifier=ClassifierConfig(embedding_source="last_hidden_layer"),
        encoder_checkpoint_dir="encoder-dir",
        head_checkpoint_dir="head-dir",
    )
    tuned_architecture = EncoderArchitectureConfig(hidden_dim=64, heads=4)

    tuned_model_cfg = _copy_tuned_model_config(base_model_cfg, tuned_architecture)

    assert tuned_model_cfg is not base_model_cfg
    # Checkpoint-backed tuning keeps the encoder architecture checkpoint-owned;
    # the sampled architecture is intentionally not copied into the config.
    assert tuned_model_cfg.encoder_architecture is None
    assert tuned_model_cfg.classifier.embedding_source == "last_hidden_layer"
    assert tuned_model_cfg.mask_logic == "none"
    assert tuned_model_cfg.encoder_checkpoint_dir == "encoder-dir"
    assert tuned_model_cfg.head_checkpoint_dir == "head-dir"


def test_tuning_pretraining_head_path_without_checkpoint_fails_before_setup(
    active_data_config,
):
    from src.training.hyperparam_tune import (
        _validate_finetune_checkpoint_before_tuning,
    )

    model_cfg = FinetuneModelConfig(
        mask_logic="none",
        classifier=ClassifierConfig(embedding_source="head"),
    )
    with pytest.raises(ValueError, match="embedding_source='head'.*checkpoint"):
        _validate_finetune_checkpoint_before_tuning(
            data_cfg=active_data_config,
            checkpoint_path=None,
            load_mode="encoder_and_representation_head",
            model_cfg=model_cfg,
        )
