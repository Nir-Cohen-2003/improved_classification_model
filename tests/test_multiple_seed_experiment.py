import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.experiments.multiple_seeds import _apply_overrides, load_experiment, main, run_experiment, _write_generated, validate_attempt
from src.configs.definitions import FinetuneTrainingConfig, load_yaml_to_dataclass


def _config(tmp_path: Path) -> Path:
    value = {
        "schema_version": 1,
        "output_root": str(tmp_path / "logs"),
        "seeds": [0, 1, 2],
        "split": {"method": "bitbirch_stratified"},
        "normalization": {"threshold": 0.5, "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "phases": [{"name": "p", "stage": "pretrain", "data_config": "d.yaml", "model_config": "m.yaml", "training_config": "t.yaml"}],
        "ensemble": {"members": ["p"], "combination": "unweighted_mean", "selection": {"scope": "global", "split": "validation", "metric": "f1"}},
    }
    path = tmp_path / "experiment.yaml"; path.write_text(yaml.safe_dump(value)); return path


def test_phases_selection_is_nonforcing_and_validates_unknown_before_writes(tmp_path):
    path = _config(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["phases"][0].update({"stage": "finetune", "data_config": str(tmp_path / "d.yaml"), "model_config": str(tmp_path / "m.yaml"), "training_config": str(tmp_path / "t.yaml")})
    for name in ("d.yaml", "m.yaml", "t.yaml"):
        (tmp_path / name).write_text("{}")
    path.write_text(yaml.safe_dump(raw))
    manifest = run_experiment(path, dry_run=True, seeds=[0], phases=["p"])
    assert (tmp_path / "logs" / "generated_configs" / "seed_0" / "p").is_dir()
    with pytest.raises(ValueError, match="Unknown requested phase"):
        run_experiment(path, dry_run=True, phases=["missing"])
    assert not (tmp_path / "logs" / "missing").exists()


def test_reverse_ablation_dry_run_materializes_three_seed_strict_configs(tmp_path):
    value = yaml.safe_load(Path("configs/multiple_seeds/reverse_ablation/experiment.yaml").read_text())
    value["output_root"] = str(tmp_path / "reverse")
    for phase in value["phases"]:
        phase["reverse_config"] = str(Path(phase["reverse_config"]).resolve())
    path = tmp_path / "reverse.yaml"
    path.write_text(yaml.safe_dump(value))

    run_experiment(path, dry_run=True)
    events = [json.loads(line) for line in (tmp_path / "reverse" / "journal.jsonl").read_text().splitlines()]
    planned = [event for event in events if event["event"] == "phase_dry_run"]
    assert len(planned) == 9
    assert all(event["command"][3:6] == ["--stage", "reverse_ablation", "--config"] for event in planned)
    for event in planned:
        generated = Path(event["generated_configs"]["reverse_config"])
        document = yaml.safe_load(generated.read_text())["reverse_ablation_config"]
        assert document["data_config"]["splitting_seed"] == event["seed"]
        assert document["training_config"]["random_seed"] == event["seed"]
        classifier = document["classifier"]
        if classifier["classifier_type"] == "xgboost":
            assert classifier["xgboost_params"]["random_state"] == event["seed"]
        if classifier["classifier_type"] == "tabpfn":
            assert classifier["ensemble_seed"] == event["seed"]


def test_reverse_ablation_runner_wires_attempt_marker_and_orphan_resume(tmp_path, monkeypatch):
    reverse_config = tmp_path / "reverse.yaml"
    reverse_config.write_text(yaml.safe_dump({
        "reverse_ablation_config": {
            "data_config": {"placeholder": True},
            "classifier": {"classifier_type": "mlp"},
            "training_config": {"random_seed": 0},
        }
    }))
    experiment = {
        "schema_version": 1,
        "output_root": str(tmp_path / "logs"),
        "seeds": [7],
        "split": {"method": "bitbirch_stratified"},
        "normalization": {"threshold": 0.5, "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "phases": [{
            "name": "reverse_mlp",
            "stage": "reverse_ablation",
            "reverse_config": str(reverse_config),
            "artifact_profile": "reverse_mlp",
        }],
        "ensemble": {
            "members": ["reverse_mlp"],
            "combination": "unweighted_mean",
            "selection": {"scope": "global", "split": "validation", "metric": "f1"},
        },
    }
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment))
    calls = []

    def fake_reverse_process(command, *, env, check):
        assert check is False
        calls.append((command, env.copy()))
        version = Path(env["CUSTOM_LOG_DIR"]) / env["CUSTOM_LOG_NAME"] / "version_0"
        version.mkdir(parents=True)
        (version / "experiment_attempt.json").write_text(json.dumps({
            "attempt_id": env["EXPERIMENT_ATTEMPT_ID"],
            "phase": env["EXPERIMENT_PHASE"],
            "phase_digest": env["EXPERIMENT_PHASE_DIGEST"],
        }))
        (version / "reverse_ablation_provenance.json").write_text(json.dumps({
            "reverse_ablation": True,
            "feature_source": "ground_truth_molecular_embedding",
            "classifier_type": "mlp",
        }))
        (version / "predictions.parquet").write_bytes(b"mock parquet")
        (version / "mlp_classifier.pt").write_bytes(b"mock classifier")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", fake_reverse_process)
    with pytest.raises(subprocess.CalledProcessError):
        run_experiment(experiment_path)

    assert len(calls) == 1
    command, env = calls[0]
    assert command[command.index("--stage") + 1] == "reverse_ablation"
    assert env["CUSTOM_LOG_DIR"] == str(tmp_path / "logs")
    assert env["CUSTOM_LOG_NAME"] == "seed_7_reverse_mlp"
    assert env["EXPERIMENT_ATTEMPT_ID"]
    assert env["EXPERIMENT_PHASE"] == "reverse_mlp"
    assert env["EXPERIMENT_PHASE_DIGEST"]
    version = tmp_path / "logs" / "seed_7_reverse_mlp" / "version_0"
    marker = json.loads((version / "experiment_attempt.json").read_text())
    assert marker["attempt_id"] == env["EXPERIMENT_ATTEMPT_ID"]
    assert (version / "reverse_ablation_provenance.json").is_file()

    manifest = run_experiment(experiment_path)
    assert len(calls) == 1
    record = manifest["attempts"]["7:reverse_mlp"]
    assert record["status"] == "completed"
    assert record["version_path"] == str(version)
    events = [json.loads(line) for line in (tmp_path / "logs" / "journal.jsonl").read_text().splitlines()]
    assert any(event["event"] == "orphan_adopted" for event in events)


def test_cli_does_not_expose_or_accept_resume_flag(tmp_path, capsys):
    with pytest.raises(SystemExit) as help_exit:
        main(["--help"])
    assert help_exit.value.code == 0
    assert "--resume" not in capsys.readouterr().out

    with pytest.raises(SystemExit) as parse_exit:
        main(["--config", str(tmp_path / "experiment.yaml"), "--resume"])
    assert parse_exit.value.code == 2
    assert "unrecognized arguments: --resume" in capsys.readouterr().err


def test_reverse_ablation_rejects_dependencies(tmp_path):
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["phases"][0] = {
        "name": "reverse",
        "stage": "reverse_ablation",
        "reverse_config": "reverse.yaml",
        "dependencies": ["p"],
    }
    path = tmp_path / "reverse-dependency.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="reverse_ablation phases are dependency-free"):
        load_experiment(path)


def test_validate_reverse_attempt_requires_provenance_predictions_and_mlp_artifact(tmp_path):
    version = tmp_path / "version_0"
    version.mkdir()
    record = {"status": "completed", "version_path": str(version), "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "reverse_mlp"}
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    assert not validate_attempt(record)
    (version / "reverse_ablation_provenance.json").write_text("{}")
    (version / "predictions.parquet").write_text("placeholder")
    assert not validate_attempt(record)
    (version / "mlp_classifier.pt").write_text("placeholder")
    assert validate_attempt(record)


def test_fidelity_phases_share_main_manifest_and_pretraining_dependency():
    spec = load_experiment("configs/multiple_seeds/experiment.yaml")
    assert spec.output_root == Path("logs/multiple_seeds")
    fidelity_names = {entry["phase"] for entry in spec.metadata["embedding_fidelity"]["phases"]}
    assert len(fidelity_names) == 15
    assert all(name.startswith("fidelity_") for name in fidelity_names)
    assert {phase.name for phase in spec.phases} >= fidelity_names | {"chemberta_v3_pretrain"}
    assert all(phase.dependencies == ("chemberta_v3_pretrain",) for phase in spec.phases if phase.name in fidelity_names)
    assert {phase.name for phase in spec.phases if phase.name.startswith("fidelity_")} == fidelity_names
    assert spec.ensemble["members"] == ["mlp_from_scratch", "mlp_finetune_encoder", "tabpfn_encoder_ood"]


def test_embedding_fidelity_metadata_requires_complete_condition_matrix(tmp_path):
    value = yaml.safe_load(Path("configs/multiple_seeds/experiment.yaml").read_text())
    value["output_root"] = str(tmp_path / "logs")
    value["metadata"]["embedding_fidelity"]["phases"] = value["metadata"]["embedding_fidelity"]["phases"][:-1]
    path = tmp_path / "malformed-fidelity.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="exactly 15 conditions"):
        load_experiment(path)


def test_embedding_fidelity_metadata_rejects_model_fraction_mismatch(tmp_path):
    value = yaml.safe_load(Path("configs/multiple_seeds/experiment.yaml").read_text())
    value["output_root"] = str(tmp_path / "logs")
    entries = value["metadata"]["embedding_fidelity"]["phases"]
    entries[0]["fraction"], entries[1]["fraction"] = entries[1]["fraction"], entries[0]["fraction"]
    path = tmp_path / "mismatched-fidelity.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="model config fraction"):
        load_experiment(path)


def test_canonical_fidelity_mlp_config_binds_seed_checkpoint_and_freezes_encoder(tmp_path):
    spec = replace(load_experiment("configs/multiple_seeds/experiment.yaml"), output_root=tmp_path / "logs")
    phase = next(phase for phase in spec.phases if phase.name == "fidelity_mlp_fraction_000")
    assert phase.dependencies == ("chemberta_v3_pretrain",)
    assert phase.artifact_profile == "mlp"
    assert phase.overrides == {"training_config": {"freeze_encoder": True}, "model_config": {"classifier.ablation_ground_truth_embedding_fraction": 0.0}}
    model = yaml.safe_load(Path(phase.model_config).read_text())["model_config"]
    assert model["classifier"] == {
        "classifier_type": "mlp",
        "embedding_source": "head",
        "pooling_strategy": "mean",
        "ablation_ground_truth_embedding_fraction": 0.0,
        "mlp_head": {
            "hidden_layers_sizes": [512, 64],
            "use_layer_norm": True,
            "dropout": 0.1,
        },
    }

    checkpoint = tmp_path / "best_model.ckpt"
    binding = {
        "attempt_id": "pretrain-attempt",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": "checkpoint-digest",
    }
    generated = _write_generated(spec, phase, 2, "mlp-on-head-digest", binding)
    generated_model = yaml.safe_load(generated["model_config"].read_text())["model_config"]
    generated_training = yaml.safe_load(generated["training_config"].read_text())["training_config"]
    assert generated_model["classifier"]["embedding_source"] == "head"
    assert generated_training["random_seed"] == 2
    assert generated_training["checkpoint_path"] == str(checkpoint)
    assert generated_training["load_mode"] == "encoder_and_representation_head"
    assert generated_training["checkpoint_sha256"] == "checkpoint-digest"
    assert generated_training["freeze_encoder"] is True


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
