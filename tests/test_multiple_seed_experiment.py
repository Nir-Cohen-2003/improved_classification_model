import json
import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.experiments.multiple_seeds import (
    _apply_overrides,
    _command,
    _materialize_configs,
    _runtime_dataclass_identity,
    _write_generated,
    MultipleSeedExperimentError,
    load_experiment,
    main,
    run_experiment,
    sha256,
    validate_attempt,
)
from src.configs.definitions import FinetuneModelConfig, FinetuneTrainingConfig, load_yaml_to_dataclass


def _config(tmp_path: Path) -> Path:
    value = {
        "schema_version": 1,
        "output_root": str(tmp_path / "logs"),
        "seeds": [0, 1, 2],
        "split": {"method": "bitbirch_stratified"},
        "normalization": {"threshold": 0.5, "threshold_scope": "global", "threshold_strategy": "validation_fbeta", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "phases": [{"name": "p", "stage": "pretrain", "data_config": "d.yaml", "model_config": "m.yaml", "training_config": "t.yaml"}],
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
    assert not (tmp_path / "logs").exists()
    with pytest.raises(ValueError, match="Unknown requested phase"):
        run_experiment(path, dry_run=True, phases=["missing"])
    assert not (tmp_path / "logs" / "missing").exists()


def test_reverse_ablation_dry_run_does_not_persist_artifacts(tmp_path):
    value = yaml.safe_load(Path("configs/multiple_seeds/reverse_ablation/experiment.yaml").read_text())
    value["output_root"] = str(tmp_path / "reverse")
    for phase in value["phases"]:
        phase["reverse_config"] = str(Path(phase["reverse_config"]).resolve())
    path = tmp_path / "reverse.yaml"
    path.write_text(yaml.safe_dump(value))

    run_experiment(path, dry_run=True)
    assert not (tmp_path / "reverse").exists()


def test_reverse_ablation_runner_wires_attempt_marker_and_orphan_resume(tmp_path, monkeypatch):
    # Reverse configs are validated with the same strict loader as the
    # production reverse-ablation CLI; use a complete production fixture so
    # this test exercises runner marker/orphan handling rather than schema
    # rejection.
    reverse_config = Path("configs/reverse_ablation/chemberta-v3_mlp.yaml").resolve()
    experiment = {
        "schema_version": 1,
        "output_root": str(tmp_path / "logs"),
        "seeds": [7],
        "split": {"method": "bitbirch_stratified"},
        "normalization": {"threshold": 0.5, "threshold_scope": "global", "threshold_strategy": "validation_fbeta", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "phases": [{
            "name": "reverse_mlp",
            "stage": "reverse_ablation",
            "reverse_config": str(reverse_config),
            "artifact_profile": "reverse_mlp",
        }],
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
            "semantic_identity": env["EXPERIMENT_SEMANTIC_IDENTITY"],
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
    with pytest.raises(MultipleSeedExperimentError) as failure:
        run_experiment(experiment_path)

    assert len(failure.value.failures) == 1
    assert failure.value.failures[0].seed == 7
    assert failure.value.failures[0].phase == "reverse_mlp"
    assert isinstance(failure.value.failures[0].exception, subprocess.CalledProcessError)
    assert failure.value.failures[0].exception.returncode == 1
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


def test_legacy_attempt_without_attestation_remains_compatible(tmp_path):
    version = tmp_path / "version_0"
    version.mkdir()
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    record = {
        "status": "completed",
        "version_path": str(version),
        "attempt_id": "attempt",
        "phase_digest": "digest",
        "artifact_profile": "default",
    }
    assert validate_attempt(record)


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
    assert "ensemble" not in yaml.safe_load(Path("configs/multiple_seeds/experiment.yaml").read_text())
    phases_by_name = {phase.name: phase for phase in spec.phases}
    assert "mlp_finetune_encoder_no_formula_loss_mask" in phases_by_name
    no_mask_phase = phases_by_name["mlp_finetune_encoder_no_formula_loss_mask"]
    assert no_mask_phase.dependencies == ("chemberta_v3_pretrain",)
    assert no_mask_phase.overrides["training_config"] == {"use_formula_to_mask_loss": False}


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


def test_dry_run_does_not_materialize_requested_seed_configs(tmp_path):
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
    assert not (tmp_path / "logs").exists()


def test_dry_run_orphan_adoption_does_not_mutate_existing_root(tmp_path):
    output_root = tmp_path / "logs"
    experiment = _runner_phase_experiment(tmp_path, output_root)
    output_root.mkdir()
    version = output_root / "seed_0_p" / "version_0"
    version.mkdir(parents=True)
    (version / "best_model.ckpt").write_bytes(b"orphan")
    (version / "experiment_attempt.json").write_text(json.dumps({
        "attempt_id": "orphan-attempt", "phase": "p", "phase_digest": "old-digest",
    }))
    manifest = {
        "schema_version": 1, "attempts": {"0:p": {
            "attempt_id": "orphan-attempt", "seed": 0, "phase": "p",
            "phase_digest": "old-digest", "status": "running",
            "artifact_profile": "mlp", "version_path": None,
        }}, "audit": [], "surplus": [],
    }
    manifest_path = output_root / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))
    before = {path.relative_to(output_root): path.read_bytes() for path in output_root.rglob("*") if path.is_file()}
    run_experiment(experiment, dry_run=True)
    after = {path.relative_to(output_root): path.read_bytes() for path in output_root.rglob("*") if path.is_file()}
    assert after == before


def test_dry_run_materializes_effective_training_config_in_plan(tmp_path, capsys):
    training = tmp_path / "training.yaml"
    training.write_text(yaml.safe_dump({"training_config": {
        "random_seed": 0, "epochs": 1, "use_formula_to_mask_loss": False,
    }}))
    experiment = _runner_phase_experiment(tmp_path, tmp_path / "logs", training_path=training)
    run_experiment(experiment, dry_run=True, seeds=[0])
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    plan = next(event for event in events if event["event"] == "phase_dry_run")
    effective_training = plan["materialized_configs"]["training_config"]["training_config"]
    assert effective_training["random_seed"] == 0
    assert effective_training["use_formula_to_mask_loss"] is False
    generated_training_path = Path(plan["generated_configs"]["training_config"])
    assert generated_training_path == tmp_path / "logs" / "generated_configs" / "seed_0" / "p" / plan["phase_digest"] / "training.yaml"
    assert str(training) not in str(generated_training_path)
    assert plan["command_executable"] is False
    assert "command" not in plan
    assert plan["command_preview"][plan["command_preview"].index("--training-config") + 1] == str(generated_training_path)


def test_unpooled_head_model_config_disables_fidelity_ablation():
    config = load_yaml_to_dataclass(
        Path("configs/multiple_seeds/finetune/model_mlp_on_head_unpooled.yaml"),
        FinetuneModelConfig,
    )
    assert config.classifier.embedding_source == "head"
    assert config.classifier.pooling_strategy is None
    assert config.classifier.ablation_ground_truth_embedding_fraction is None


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


def _runner_phase_experiment(tmp_path: Path, output_root: Path, training_path: Path | None = None, data_path: Path | None = None) -> Path:
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["output_root"] = str(output_root)
    value["seeds"] = [0]
    phase = value["phases"][0]
    phase.update({
        "stage": "finetune",
        "data_config": str((data_path or Path("configs/multiple_seeds/finetune/data.yaml")).resolve()),
        "model_config": str(Path("configs/multiple_seeds/finetune/model_mlp_from_scratch.yaml").resolve()),
        "training_config": str((training_path or Path("configs/multiple_seeds/finetune/training_from_scratch.yaml")).resolve()),
        "artifact_profile": "mlp",
    })
    path = tmp_path / f"experiment-{output_root.name}.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def _fake_mlp_process(calls: list, command, *, env, check):
    calls.append(command)
    root = Path(env["CUSTOM_LOG_DIR"]) / env["CUSTOM_LOG_NAME"]
    versions = sorted(root.glob("version_*"), key=lambda path: int(path.name.split("_")[1])) if root.exists() else []
    version = root / f"version_{len(versions)}"
    version.mkdir(parents=True)
    (version / "best_model.ckpt").write_bytes(f"checkpoint-{len(versions)}".encode())
    (version / "experiment_attempt.json").write_text(json.dumps({
        "attempt_id": env["EXPERIMENT_ATTEMPT_ID"],
        "phase": env["EXPERIMENT_PHASE"],
        "phase_digest": env["EXPERIMENT_PHASE_DIGEST"],
        "semantic_identity": env["EXPERIMENT_SEMANTIC_IDENTITY"],
    }))
    return subprocess.CompletedProcess(command, 0)


def test_failed_attempts_do_not_block_independent_seeds_or_same_seed_dependents(tmp_path, monkeypatch):
    value = yaml.safe_load((_config(tmp_path)).read_text())
    value["seeds"] = [0, 1, 2]
    value["phases"] = [
        {
            "name": "parent",
            "stage": "pretrain",
            "data_config": str(Path("configs/multiple_seeds/pretrain_encoder/data.yaml").resolve()),
            "model_config": str(Path("configs/multiple_seeds/pretrain_encoder/model.yaml").resolve()),
            "training_config": str(Path("configs/multiple_seeds/pretrain_encoder/training.yaml").resolve()),
            "artifact_profile": "pretraining",
        },
        {
            "name": "child",
            "stage": "finetune",
            "data_config": str(Path("configs/multiple_seeds/finetune/data.yaml").resolve()),
            "model_config": str(Path("configs/multiple_seeds/finetune/model_mlp_finetune.yaml").resolve()),
            "training_config": str(Path("configs/multiple_seeds/finetune/training_from_encoder.yaml").resolve()),
            "dependencies": ["parent"],
            "artifact_profile": "mlp",
        },
    ]
    output_root = tmp_path / "continuation-logs"
    value["output_root"] = str(output_root)
    experiment_path = tmp_path / "continuation.yaml"
    experiment_path.write_text(yaml.safe_dump(value))
    calls = []
    failed = {"seed_0_parent", "seed_2_child"}

    def fake_process(command, *, env, check):
        assert check is False
        log_name = env["CUSTOM_LOG_NAME"]
        calls.append((command, env.copy()))
        if log_name in failed:
            return subprocess.CompletedProcess(command, 1)
        root = Path(env["CUSTOM_LOG_DIR"]) / log_name
        version = root / "version_0"
        version.mkdir(parents=True)
        (version / "best_model.ckpt").write_bytes(log_name.encode())
        (version / "experiment_attempt.json").write_text(json.dumps({
            "attempt_id": env["EXPERIMENT_ATTEMPT_ID"],
            "phase": env["EXPERIMENT_PHASE"],
            "phase_digest": env["EXPERIMENT_PHASE_DIGEST"],
            "semantic_identity": env["EXPERIMENT_SEMANTIC_IDENTITY"],
        }))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", fake_process)
    with pytest.raises(MultipleSeedExperimentError) as failure:
        run_experiment(experiment_path)

    assert [(item.seed, item.phase) for item in failure.value.failures] == [(0, "parent"), (2, "child")]
    assert all(isinstance(item.exception, subprocess.CalledProcessError) for item in failure.value.failures)
    assert [env["CUSTOM_LOG_NAME"] for _, env in calls] == [
        "seed_0_parent", "seed_1_parent", "seed_2_parent", "seed_1_child", "seed_2_child",
    ]
    manifest = json.loads((output_root / "experiment_manifest.json").read_text())
    assert manifest["attempts"]["0:parent"]["status"] == "failed"
    assert manifest["attempts"]["1:parent"]["status"] == "completed"
    assert manifest["attempts"]["2:parent"]["status"] == "completed"
    assert "0:child" not in manifest["attempts"]
    assert manifest["attempts"]["1:child"]["status"] == "completed"
    assert manifest["attempts"]["2:child"]["status"] == "failed"
    assert manifest["attempts"]["1:child"]["binding"]["checkpoint_path"] == manifest["attempts"]["1:parent"]["version_path"] + "/best_model.ckpt"
    assert manifest["attempts"]["2:child"]["binding"]["checkpoint_path"] == manifest["attempts"]["2:parent"]["version_path"] + "/best_model.ckpt"
    events = [json.loads(line) for line in (output_root / "journal.jsonl").read_text().splitlines()]
    pending = [event for event in events if event["event"] == "phase_pending"]
    assert [(event["seed"], event["phase"]) for event in pending] == [(0, "child")]
    assert manifest["audit"][-1]["event"] == "reconciled"


@pytest.mark.parametrize(
    ("child_name", "expected_load_mode"),
    [
        ("fidelity_mlp_fraction_000", "encoder_and_representation_head"),
        ("mlp_finetune_encoder", "encoder_only"),
    ],
)
def test_legacy_dependent_attempt_reuses_with_materialized_load_mode(tmp_path, child_name, expected_load_mode):
    """Legacy evidence must skip dependent phases using either load mode."""
    base = load_experiment("configs/multiple_seeds/experiment.yaml")
    phases = tuple(
        phase for phase in base.phases
        if phase.name in {"chemberta_v3_pretrain", child_name}
    )
    spec = replace(base, output_root=tmp_path / "logs", seeds=(0,), phases=phases)
    attempts = {}

    for phase in phases:
        parent = attempts.get("0:chemberta_v3_pretrain")
        if phase.dependencies:
            checkpoint = Path(parent["version_path"]) / "best_model.ckpt"
            binding = {
                "attempt_id": parent["attempt_id"],
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint),
            }
        else:
            binding = None
        materialized = _materialize_configs(spec, phase, 0, binding)
        phase_digest = f"legacy-{phase.name}"
        generated = _write_generated(spec, phase, 0, phase_digest, binding, materialized)
        version = tmp_path / "logs" / f"seed_0_{phase.name}" / "version_0"
        version.mkdir(parents=True)
        (version / "best_model.ckpt").write_bytes(b"legacy-checkpoint")
        configs_used = {
            key: _runtime_dataclass_identity(document, key, phase)
            for key, document in materialized.items()
        }
        (version / "configs_used.json").write_text(json.dumps(configs_used))
        command = _command(spec, phase, generated, binding)
        if phase.name == child_name:
            assert command[command.index("--load-mode") + 1] == expected_load_mode
        marker = {
            "attempt_id": f"legacy-{phase.name}",
            "phase": phase.name,
            "seed": 0,
            "phase_digest": phase_digest,
        }
        if binding:
            marker.update({
                "upstream_checkpoint": binding["checkpoint_path"],
                "upstream_checkpoint_sha256": binding["checkpoint_sha256"],
            })
        (version / "experiment_attempt.json").write_text(json.dumps(marker))
        attempts[f"0:{phase.name}"] = {
            "attempt_id": marker["attempt_id"],
            "seed": 0,
            "phase": phase.name,
            "phase_digest": phase_digest,
            "artifact_profile": phase.artifact_profile,
            "status": "completed",
            "version_path": str(version),
            "binding": binding,
            "command": command,
            "generated_configs": {
                key: {"path": str(path), "sha256": sha256(path)}
                for key, path in generated.items()
            },
        }

    spec.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "attempts": attempts,
        "audit": [],
        "surplus": [],
        "normalization": dict(spec.normalization),
        "metadata": dict(spec.metadata),
        "phase_order": [phase.name for phase in phases],
    }
    (spec.output_root / "experiment_manifest.json").write_text(json.dumps(manifest))

    experiment_document = yaml.safe_load(Path("configs/multiple_seeds/experiment.yaml").read_text())
    experiment_document["output_root"] = str(spec.output_root)
    experiment_document["seeds"] = [0]
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment_document))
    result = run_experiment(experiment_path, seeds=[0], phases=[child_name])
    assert result["attempts"][f"0:{child_name}"]["attempt_id"] == f"legacy-{child_name}"


def test_runner_skips_when_only_annotation_generation_targets_change(tmp_path, monkeypatch):
    output_root = tmp_path / "annotation-logs"
    calls: list = []
    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", lambda command, *, env, check: _fake_mlp_process(calls, command, env=env, check=check))
    original_data = Path("configs/multiple_seeds/finetune/data.yaml").resolve()
    changed_data = tmp_path / "data-with-extra-annotations.yaml"
    document = yaml.safe_load(original_data.read_text())
    document["data_config"]["annotations_to_generate"] = ["chemberta-v3", "all_classes", "fingerprint"]
    changed_data.write_text(yaml.safe_dump(document, sort_keys=False))

    run_experiment(_runner_phase_experiment(tmp_path, output_root))
    run_experiment(_runner_phase_experiment(tmp_path, output_root, data_path=changed_data))
    assert len(calls) == 1


def test_runner_reuses_semantics_across_source_paths_and_comments_but_runs_parameter_change(tmp_path, monkeypatch):
    output_root = tmp_path / "logs"
    calls: list = []
    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", lambda command, *, env, check: _fake_mlp_process(calls, command, env=env, check=check))
    first_path = _runner_phase_experiment(tmp_path, output_root)
    run_experiment(first_path)

    alternate = tmp_path / "alternate-training.yaml"
    source = Path("configs/multiple_seeds/finetune/training_from_scratch.yaml").resolve()
    alternate.write_text("# formatting-only source change\n" + source.read_text())
    second_path = _runner_phase_experiment(tmp_path, output_root, alternate)
    run_experiment(second_path)
    assert len(calls) == 1

    document = yaml.safe_load(alternate.read_text())
    document["training_config"]["epochs"] += 1
    alternate.write_text(yaml.safe_dump(document, sort_keys=False))
    run_experiment(second_path)
    assert len(calls) == 2


def test_invalid_legacy_evidence_starts_new_attempt_and_retains_surplus(tmp_path, monkeypatch):
    output_root = tmp_path / "legacy-recovery"
    calls: list = []
    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", lambda command, *, env, check: _fake_mlp_process(calls, command, env=env, check=check))
    experiment = _runner_phase_experiment(tmp_path, output_root)
    first = run_experiment(experiment)
    old = first["attempts"]["0:p"]
    old_version = old["version_path"]
    phase = load_experiment(experiment).phases[0]
    configs_used = {
        key: _runtime_dataclass_identity(yaml.safe_load(Path(item["path"]).read_text()), key, phase)
        for key, item in old["generated_configs"].items()
    }
    (Path(old_version) / "configs_used.json").write_text(json.dumps(configs_used))
    manifest_path = output_root / "experiment_manifest.json"
    raw = json.loads(manifest_path.read_text())
    del raw["attempts"]["0:p"]["semantic_identity"]
    configs_used["model_config"] = {}
    (Path(old_version) / "configs_used.json").write_text(json.dumps(configs_used))
    manifest_path.write_text(json.dumps(raw))

    result = run_experiment(experiment)
    active = result["attempts"]["0:p"]
    assert len(calls) == 2
    assert active["attempt_id"] != old["attempt_id"]
    assert active["version_path"] != old_version
    assert any(item["attempt_id"] == old["attempt_id"] and item["version_path"] == old_version for item in result["surplus"])
    events = [json.loads(line) for line in (output_root / "journal.jsonl").read_text().splitlines()]
    rejected = [event for event in events if event["event"] == "phase_reuse_rejected"]
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "legacy_evidence_invalid"
    assert any(event["event"] == "phase_start" and event["attempt_id"] == active["attempt_id"] for event in events)


def test_runner_rejects_snapshot_checkpoint_and_marker_tampering(tmp_path, monkeypatch):
    for tamper_kind in ("snapshot", "checkpoint", "marker"):
        output_root = tmp_path / tamper_kind
        calls: list = []
        monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", lambda command, *, env, check: _fake_mlp_process(calls, command, env=env, check=check))
        experiment_path = _runner_phase_experiment(tmp_path, output_root)
        manifest = run_experiment(experiment_path)
        record = manifest["attempts"]["0:p"]
        version = Path(record["version_path"])
        if tamper_kind == "snapshot":
            generated = Path(record["generated_configs"]["training_config"]["path"])
            generated.write_text(generated.read_text() + "# tampered\n")
            with pytest.raises(ValueError, match="Immutable generated config snapshot"):
                run_experiment(experiment_path)
        elif tamper_kind == "checkpoint":
            checkpoint = version / "best_model.ckpt"
            checkpoint.write_bytes(b"tampered checkpoint")
            with pytest.raises(ValueError, match="Published checkpoint integrity.*expected_sha256.*actual_sha256.*path="):
                run_experiment(experiment_path)
        else:
            marker = version / "experiment_attempt.json"
            marker.write_text(marker.read_text().replace("semantic_identity", "semantic_identity_tampered"))
            with pytest.raises(ValueError, match="Attempt semantic identity marker mismatch"):
                run_experiment(experiment_path)
        assert len(calls) == 1


def test_semantic_identity_body_tampering_is_rejected_before_reuse(tmp_path, monkeypatch):
    output_root = tmp_path / "identity-logs"
    calls: list = []
    monkeypatch.setattr("src.experiments.multiple_seeds.subprocess.run", lambda command, *, env, check: _fake_mlp_process(calls, command, env=env, check=check))
    experiment = _runner_phase_experiment(tmp_path, output_root)
    manifest = run_experiment(experiment)
    manifest_path = output_root / "experiment_manifest.json"
    raw = json.loads(manifest_path.read_text())
    raw["attempts"]["0:p"]["semantic_identity"]["body"]["seed"] = 99
    manifest_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="identity_integrity_mismatch.*stored_sha256.*recomputed_sha256"):
        run_experiment(experiment)
    assert len(calls) == 1


def test_reverse_unknown_field_fails_before_reuse(tmp_path):
    source = Path("configs/reverse_ablation/chemberta-v3_mlp.yaml").resolve()
    document = yaml.safe_load(source.read_text())
    document["reverse_ablation_config"]["unexpected_runner_field"] = True
    reverse = tmp_path / "reverse-unknown.yaml"
    reverse.write_text(yaml.safe_dump(document))
    value = yaml.safe_load(Path("configs/multiple_seeds/reverse_ablation/experiment.yaml").read_text())
    value["output_root"] = str(tmp_path / "reverse-logs")
    value["seeds"] = [0]
    value["phases"] = [{
        "name": "reverse_ablation_mlp",
        "stage": "reverse_ablation",
        "reverse_config": str(reverse),
        "artifact_profile": "reverse_mlp",
    }]
    # Ensemble membership is now configured only by the standalone ensemble manifest.
    experiment = tmp_path / "reverse-unknown-experiment.yaml"
    experiment.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="Unknown field.*unexpected_runner_field"):
        run_experiment(experiment, dry_run=True)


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


def test_tabpfn_cv_prediction_only_publication_is_reusable_and_attested(tmp_path):
    version = tmp_path / "version_0"
    evaluation = version / "evaluation"
    evaluation.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    probability_path = evaluation / "probabilities.parquet"
    probability_path.write_bytes(b"small prediction payload")
    fit = {
        "schema": "list-exclude-cv-tabpfn-fit-v1",
        "output_mode": "categorical",
        "target_names": ["a"],
        "fit_config": {},
        "provenance": {},
        "model_persistence": "disabled",
    }
    fit["fit_identity"] = hashlib.sha256(json.dumps(fit, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    (version / "cv_fit_manifest.json").write_text(json.dumps(fit))
    publication = {
        "schema": "list-exclude-cv-predictions-v2",
        "complete": True,
        "fit_manifest": "../cv_fit_manifest.json",
        "fit_identity": fit["fit_identity"],
        "aggregation_policy": "all_encoder_spectrum_mean_v1",
        "probabilities": "probabilities.parquet",
        "probabilities_sha256": hashlib.sha256(probability_path.read_bytes()).hexdigest(),
        "target_names": ["a"],
        "labels": True,
        "feasibility": "possible_*",
    }
    (evaluation / "predictions.manifest.json").write_text(json.dumps(publication))
    record = {"status": "completed", "version_path": str(version), "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "tabpfn_cv"}
    assert validate_attempt(record)
    probability_path.write_bytes(b"tampered")
    assert not validate_attempt(record)


def test_tabpfn_cv_prediction_only_publication_accepts_relative_root(tmp_path, monkeypatch):
    root = tmp_path / "relative-root"
    version = root / "version_0"
    evaluation = version / "evaluation"
    evaluation.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    probability_path = evaluation / "probabilities.parquet"
    probability_path.write_bytes(b"small prediction payload")
    fit = {
        "schema": "list-exclude-cv-tabpfn-fit-v1", "output_mode": "categorical",
        "target_names": ["a"], "fit_config": {}, "provenance": {},
        "model_persistence": "disabled",
    }
    fit["fit_identity"] = hashlib.sha256(json.dumps(fit, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    (version / "cv_fit_manifest.json").write_text(json.dumps(fit))
    (evaluation / "predictions.manifest.json").write_text(json.dumps({
        "schema": "list-exclude-cv-predictions-v2", "complete": True,
        "fit_manifest": "../cv_fit_manifest.json", "fit_identity": fit["fit_identity"],
        "aggregation_policy": "all_encoder_spectrum_mean_v1", "probabilities": "probabilities.parquet",
        "probabilities_sha256": hashlib.sha256(probability_path.read_bytes()).hexdigest(),
        "target_names": ["a"], "labels": True, "feasibility": "possible_*",
    }))
    monkeypatch.chdir(tmp_path)
    record = {"status": "completed", "version_path": "relative-root/version_0", "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "tabpfn_cv"}
    assert validate_attempt(record)


@pytest.mark.parametrize("manifest_value", [[], None])
def test_tabpfn_cv_rejects_non_mapping_publication_manifest(tmp_path, monkeypatch, manifest_value):
    version = tmp_path / "version_0"
    evaluation = version / "evaluation"
    evaluation.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    (evaluation / "probabilities.parquet").write_bytes(b"probabilities")
    (evaluation / "predictions.manifest.json").write_text(json.dumps(manifest_value))
    record = {"status": "completed", "version_path": str(version), "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "tabpfn_cv"}
    assert not validate_attempt(record)


@pytest.mark.parametrize("fit_value", [[], None])
def test_tabpfn_cv_rejects_non_mapping_fit_manifest(tmp_path, fit_value):
    version = tmp_path / "version_0"
    evaluation = version / "evaluation"
    evaluation.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    probability_path = evaluation / "probabilities.parquet"
    probability_path.write_bytes(b"probabilities")
    (version / "cv_fit_manifest.json").write_text(json.dumps(fit_value))
    publication = {
        "schema": "list-exclude-cv-predictions-v2", "complete": True,
        "fit_manifest": "../cv_fit_manifest.json", "fit_identity": "unused",
        "aggregation_policy": "all_encoder_spectrum_mean_v1", "probabilities": "probabilities.parquet",
        "probabilities_sha256": hashlib.sha256(probability_path.read_bytes()).hexdigest(),
        "target_names": ["a"], "labels": True, "feasibility": "possible_*",
    }
    (evaluation / "predictions.manifest.json").write_text(json.dumps(publication))
    record = {"status": "completed", "version_path": str(version), "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "tabpfn_cv"}
    assert not validate_attempt(record)


def test_tabpfn_cv_legacy_predictions_reusable_without_model_files(tmp_path):
    version = tmp_path / "version_0"
    evaluation = version / "evaluation"
    evaluation.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    (evaluation / "probabilities.parquet").write_bytes(b"legacy probabilities")
    (evaluation / "predictions.manifest.json").write_text(json.dumps({
        "schema": "list-exclude-cv-predictions-v1",
        "model_manifest": "../cv_model_manifest.json",
        "aggregation_policy": "all_encoder_spectrum_mean_v1",
        "probabilities": "probabilities.parquet",
        "target_names": ["a"], "labels": True, "feasibility": "possible_*",
    }))
    record = {"status": "completed", "version_path": str(version), "attempt_id": "attempt", "phase_digest": "digest", "artifact_profile": "tabpfn_cv"}
    assert validate_attempt(record)
    (evaluation / "predictions.manifest.json").unlink()
    (version / "cv_model_manifest.json").write_text("{}")
    (version / "cv_inference_manifest.json").write_text("{}")
    assert not validate_attempt(record)
