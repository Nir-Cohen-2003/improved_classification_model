import json
from pathlib import Path

import pytest
import yaml

from src.experiments.multiple_seeds import _apply_overrides, load_experiment, run_experiment, _write_generated
from src.configs.definitions import FinetuneTrainingConfig, load_yaml_to_dataclass


def _config(tmp_path: Path) -> Path:
    value = {
        "schema_version": 1,
        "output_root": str(tmp_path / "logs"),
        "seeds": [0, 1, 2],
        "split": {"method": "bitbirch_stratified"},
        "normalization": {"threshold": 0.5, "molecule_pooling": "mean"},
        "phases": [{"name": "p", "stage": "pretrain", "data_config": "d.yaml", "model_config": "m.yaml", "training_config": "t.yaml"}],
        "ensemble": {"members": ["p"], "combination": "unweighted_mean", "selection": {"scope": "global", "split": "validation", "metric": "f1"}},
    }
    path = tmp_path / "experiment.yaml"; path.write_text(yaml.safe_dump(value)); return path


def test_dry_run_materializes_requested_seed_configs_and_argv(tmp_path):
    sources = {
        "data.yaml": {"data_config": {"splitting_method": "placeholder", "splitting_seed": 0}},
        "model.yaml": {"model_config": {"architecture": {"hidden_dim": 8}}},
        "training.yaml": {"training_config": {"random_seed": 0, "epochs": 1}},
    }
    for name, value in sources.items():
        (tmp_path / name).write_text(yaml.safe_dump(value))
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"][0].update({
        "data_config": str(tmp_path / "data.yaml"),
        "model_config": str(tmp_path / "model.yaml"),
        "training_config": str(tmp_path / "training.yaml"),
    })
    path = tmp_path / "dry_run.yaml"
    path.write_text(yaml.safe_dump(value))

    run_experiment(path, dry_run=True, seeds=[2])

    events = [json.loads(line) for line in (tmp_path / "logs" / "journal.jsonl").read_text().splitlines()]
    planned = next(event for event in events if event["event"] == "phase_dry_run")
    generated = {key: Path(path) for key, path in planned["generated_configs"].items()}
    assert all(path.is_file() for path in generated.values())
    assert all(str(path) in planned["command"] for path in generated.values())
    assert not any(str(tmp_path / name) in planned["command"] for name in sources)
    data = yaml.safe_load(generated["data_config"].read_text())["data_config"]
    training = yaml.safe_load(generated["training_config"].read_text())["training_config"]
    assert data["splitting_method"] == "bitbirch_stratified"
    assert data["splitting_seed"] == 2
    assert training["random_seed"] == 2


@pytest.mark.parametrize(
    ("classifier_type", "expected_path"),
    [
        ("tabpfn", ("classifier", "ensemble_seed")),
        ("xgboost", ("classifier", "xgboost_params", "random_state")),
    ],
)
def test_root_classifier_rng_uses_experiment_seed(tmp_path, classifier_type, expected_path):
    sources = {
        "data.yaml": {"data_config": {"splitting_method": "placeholder", "splitting_seed": 0}},
        "model.yaml": {
            "model_config": {
                "architecture": {"hidden_dim": 8},
                "classifier": {"classifier_type": classifier_type},
            }
        },
        "training.yaml": {"training_config": {"random_seed": 0, "epochs": 1}},
    }
    for name, value in sources.items():
        (tmp_path / name).write_text(yaml.safe_dump(value))
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"][0].update({
        "stage": "finetune",
        "data_config": str(tmp_path / "data.yaml"),
        "model_config": str(tmp_path / "model.yaml"),
        "training_config": str(tmp_path / "training.yaml"),
    })
    path = tmp_path / "root_classifier.yaml"
    path.write_text(yaml.safe_dump(value))
    spec = load_experiment(path)
    outputs = _write_generated(spec, spec.phases[0], 2, "root-classifier-digest", None)
    generated = yaml.safe_load(outputs["model_config"].read_text())["model_config"]
    current = generated
    for key in expected_path:
        current = current[key]
    assert current == 2


def test_legacy_split_seed_is_rejected(tmp_path):
    path = _config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["split"]["seed"] = 0
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match=r"split\.seed.*use each requested experiment seed"):
        load_experiment(path)


def test_strict_schema_rejects_unknown_execution_key(tmp_path):
    path = _config(tmp_path); value = yaml.safe_load(path.read_text()); value["phases"][0]["unexpected"] = 1; path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match=r"phases\[0\]\.unexpected"):
        load_experiment(path)


def test_flat_training_yaml_requires_explicit_seed(tmp_path):
    path = tmp_path / "training.yaml"
    path.write_text("epochs: 1\n")
    with pytest.raises(ValueError, match="Missing required field random_seed"):
        load_yaml_to_dataclass(path, FinetuneTrainingConfig)


def test_metadata_does_not_change_phase_schema(tmp_path):
    first = load_experiment(_config(tmp_path))
    value = yaml.safe_load((_config(tmp_path)).read_text()); value["metadata"] = {"note": {"arbitrary": True}}
    path = tmp_path / "with_metadata.yaml"; path.write_text(yaml.safe_dump(value)); second = load_experiment(path)
    assert first.phases == second.phases


def test_phase_overrides_apply_recursively_to_generated_yaml(tmp_path):
    sources = {
        "data.yaml": {"data_config": {"splitting_method": "old", "splitting_seed": 99, "nested": {"value": 1}}},
        "model.yaml": {"model_config": {"architecture": {"hidden_dim": 128}}},
        "training.yaml": {"training_config": {"random_seed": 0, "epochs": 1}},
    }
    for name, value in sources.items():
        (tmp_path / name).write_text(yaml.safe_dump(value))
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"][0].update({
        "data_config": str(tmp_path / "data.yaml"), "model_config": str(tmp_path / "model.yaml"),
        "training_config": str(tmp_path / "training.yaml"),
        "overrides": {"data_config": {"nested": {"value": 7}}, "model_config": {"architecture": {"hidden_dim": 512}}, "training_config": {"epochs": 9}},
    })
    path = tmp_path / "overrides.yaml"; path.write_text(yaml.safe_dump(value)); spec = load_experiment(path)
    outputs = _write_generated(spec, spec.phases[0], 2, "override-digest", None)
    assert yaml.safe_load(outputs["data_config"].read_text())["data_config"] == {"splitting_method": "bitbirch_stratified", "splitting_seed": 2, "nested": {"value": 7}}
    assert yaml.safe_load(outputs["model_config"].read_text())["model_config"]["architecture"]["hidden_dim"] == 512
    training = yaml.safe_load(outputs["training_config"].read_text())["training_config"]
    assert training["epochs"] == 9
    assert training["random_seed"] == 2


@pytest.mark.parametrize(
    ("config_name", "document", "overrides", "override_path"),
    [
        (
            "data_config",
            {"data_config": {"splitting_seed": 0}},
            {"splitting_seed": 99},
            "data_config.splitting_seed",
        ),
        (
            "training_config",
            {"training_config": {"random_seed": 0}},
            {"random_seed": 99},
            "training_config.random_seed",
        ),
        (
            "model_config",
            {"model_config": {"classifier": {"ensemble_seed": 0}}},
            {"classifier": {"ensemble_seed": 99}},
            "model_config.classifier.ensemble_seed",
        ),
        (
            "model_config",
            {"model_config": {"classifier": {"xgboost_params": {"random_state": 0}}}},
            {"classifier": {"xgboost_params": {"random_state": 99}}},
            "model_config.classifier.xgboost_params.random_state",
        ),
    ],
)
def test_phase_overrides_reject_rng_fields(config_name, document, overrides, override_path):
    with pytest.raises(ValueError, match=rf"{override_path}=99.*expected experiment seed 2"):
        _apply_overrides(
            document,
            {config_name: overrides},
            config_name=config_name,
            phase_name="phase",
            expected_seed=2,
        )


def test_generated_config_snapshot_rejects_tampering(tmp_path):
    sources = {
        "data.yaml": {"data_config": {"existing": 1}},
        "model.yaml": {"model_config": {"existing": 1}},
        "training.yaml": {"training_config": {"random_seed": 0, "epochs": 1}},
    }
    for name, value in sources.items():
        (tmp_path / name).write_text(yaml.safe_dump(value))
    value = yaml.safe_load((_config(tmp_path)).read_text()); value["phases"][0].update({
        "data_config": str(tmp_path / "data.yaml"), "model_config": str(tmp_path / "model.yaml"), "training_config": str(tmp_path / "training.yaml"),
    })
    path = tmp_path / "snapshot.yaml"; path.write_text(yaml.safe_dump(value)); spec = load_experiment(path)
    outputs = _write_generated(spec, spec.phases[0], 2, "snapshot-digest", None)
    outputs["model_config"].write_text(outputs["model_config"].read_text() + "\n")
    with pytest.raises(ValueError, match="snapshot was modified"):
        _write_generated(spec, spec.phases[0], 2, "snapshot-digest", None)


def test_phase_override_rejects_missing_yaml_path(tmp_path):
    for name, value in (("data.yaml", {"data_config": {"existing": 1}}), ("model.yaml", {"model_config": {"existing": 1}}), ("training.yaml", {"training_config": {"random_seed": 0, "epochs": 1}})):
        (tmp_path / name).write_text(yaml.safe_dump(value))
    value = yaml.safe_load((_config(tmp_path)).read_text()); value["phases"][0].update({
        "data_config": str(tmp_path / "data.yaml"), "model_config": str(tmp_path / "model.yaml"), "training_config": str(tmp_path / "training.yaml"),
        "overrides": {"data_config": {"missing": 2}},
    })
    path = tmp_path / "bad_override.yaml"; path.write_text(yaml.safe_dump(value)); spec = load_experiment(path)
    with pytest.raises(ValueError, match=r"overrides\.data_config\.missing"):
        _write_generated(spec, spec.phases[0], 2, "bad-digest", None)


def test_schema_rejects_multi_parent_dependencies(tmp_path):
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"] += [
        {"name": "p2", "stage": "pretrain", "data_config": "d2.yaml", "model_config": "m2.yaml", "training_config": "t2.yaml"},
        {"name": "child", "stage": "finetune", "data_config": "d3.yaml", "model_config": "m3.yaml", "training_config": "t3.yaml", "dependencies": ["p", "p2"]},
    ]
    path = tmp_path / "multi_parent.yaml"; path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="multi-parent graphs are unsupported"):
        load_experiment(path)


def test_schema_rejects_multi_level_dependencies(tmp_path):
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"] += [
        {"name": "child", "stage": "finetune", "data_config": "d2.yaml", "model_config": "m2.yaml", "training_config": "t2.yaml", "dependencies": ["p"]},
        {"name": "grandchild", "stage": "finetune", "data_config": "d3.yaml", "model_config": "m3.yaml", "training_config": "t3.yaml", "dependencies": ["child"]},
    ]
    path = tmp_path / "multi_level.yaml"; path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="multi-level graphs are unsupported"):
        load_experiment(path)
