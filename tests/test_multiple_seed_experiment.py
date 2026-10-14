import json
import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.utils.managed_subprocess import ProcessGroupCleanupError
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
    _reuse_identity,
)
from src.configs.definitions import FinetuneModelConfig, FinetuneTrainingConfig, load_yaml_to_dataclass
from src.training.stage1_export import resolve_stage1_embedding_target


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


def test_list_exclusion_pretraining_adoption_requires_final_checkpoint_and_two_role_cache(tmp_path):
    version = tmp_path / "version_0"; version.mkdir()
    checkpoint = version / "best_model.ckpt"; checkpoint.write_bytes(b"final weights")
    checkpoint_sha = sha256(checkpoint)
    split_provenance = {
        "split_manifest_schema": "list-exclusion-v1", "split_manifest_id": "manifest-id",
        "split_assignment_digest": "assignment", "split_source_bytes_sha256": "source-sha",
        "split_prepared_source_digest": "prepared", "split_exclusion_keys_digest": "keys-sha",
        "split_preparation_digest": "preparation", "split_validation": "absent",
    }
    metadata_path = version / "configs_used.json"
    metadata_path.write_text(json.dumps({
        **split_provenance, "checkpoint_selection_policy": "final_epoch", "configured_epochs": 3,
        "completed_epochs": 3, "last_trained_epoch_index": 2,
        "final_checkpoint_sha256": checkpoint_sha,
    }))
    import polars as pl
    cache = version / "precomputed_embeddings"; cache.mkdir()
    role_artifacts = {}
    for role, ids in (("train", [10, 11]), ("test", [])):
        artifact = cache / f"{role}_embeddings.parquet"
        pl.DataFrame({"spectrum_id": pl.Series(ids, dtype=pl.Int64), "encoder_embedding": pl.Series([[0.1, 0.2] for _ in ids], dtype=pl.List(pl.Float64))}).write_parquet(artifact)
        ordered_digest = _ordered_id_digest(ids)
        role_artifacts[role] = {
            "file": artifact.name, "sha256": sha256(artifact), "row_count": len(ids),
            "schema": {name: str(dtype) for name, dtype in pl.read_parquet(artifact).schema.items()},
            "id_column": "spectrum_id", "ordered_id_digest": ordered_digest,
            "population": {"survivor_count": len(ids), "survivor_ordered_id_digest": ordered_digest,
                          "status": "present" if ids else "attested_empty"},
        }
    (cache / "manifest.json").write_text(json.dumps({
        "required_splits": ["train", "test"], "checkpoint_sha256": checkpoint_sha,
        "metadata_sha256": sha256(metadata_path), "profile": {
            "required_columns": ["encoder_embedding"], "output_columns": {"target": "encoder_embedding"},
            "output_dims": {"target": 2},
        }, "role_artifacts": role_artifacts, **split_provenance,
    }))
    identity = _reuse_identity({"version": 2, "body": {"configs": {"data_config": {
        "splitting_method": "list_exclusion", "source_bytes_sha256": "source-sha",
        "exclusion_keys_digest": "keys-sha",
    }}}})
    marker = {"attempt_id": "one-shot", "phase_digest": "digest", "semantic_identity": identity["sha256"]}
    (version / "experiment_attempt.json").write_text(json.dumps(marker))
    record = {
        "status": "completed", "version_path": str(version), "attempt_id": "one-shot", "phase_digest": "digest",
        "artifact_profile": "pretraining", "semantic_identity": identity, "generated_configs": {},
        "checkpoint_sha256": checkpoint_sha,
    }
    assert validate_attempt(record)
    (cache / "train_embeddings.parquet").write_bytes(b"not parquet")
    assert not validate_attempt(record)
    train_frame = pl.DataFrame({"spectrum_id": pl.Series([10, 11], dtype=pl.Int64), "encoder_embedding": pl.Series([[0.1, 0.2], [0.3, 0.4]], dtype=pl.List(pl.Float64))})
    train_frame.write_parquet(cache / "train_embeddings.parquet")
    role_artifacts["train"]["sha256"] = sha256(cache / "train_embeddings.parquet")
    role_artifacts["train"]["schema"] = {name: str(dtype) for name, dtype in train_frame.schema.items()}
    (cache / "manifest.json").write_text(json.dumps({
        "required_splits": ["train", "test"], "checkpoint_sha256": checkpoint_sha,
        "metadata_sha256": sha256(metadata_path), "profile": {
            "required_columns": ["encoder_embedding"], "output_columns": {"target": "encoder_embedding"},
            "output_dims": {"target": 2},
        }, "role_artifacts": role_artifacts, **split_provenance,
    }))
    assert validate_attempt(record)
    (cache / "val_embeddings.parquet").write_bytes(b"forbidden")
    assert not validate_attempt(record)
    (cache / "val_embeddings.parquet").unlink()
    metadata = json.loads((version / "configs_used.json").read_text())
    metadata["final_checkpoint_sha256"] = "stale"
    (version / "configs_used.json").write_text(json.dumps(metadata))
    assert not validate_attempt(record)


def _ordered_id_digest(ids):
    digest = hashlib.sha256()
    for value in ids:
        digest.update(int(value).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


def _write_role_parquet(path, role, ids):
    import polars as pl
    ids = list(ids)
    frame = pl.DataFrame({
        "spectrum_id": pl.Series(ids, dtype=pl.Int64),
        "prob_class": pl.Series([0.7] * len(ids), dtype=pl.Float32),
        "pred_class": pl.Series([1] * len(ids), dtype=pl.Int8),
        "target_class": pl.Series([1] * len(ids), dtype=pl.Int8),
        "valid_class": pl.Series([True] * len(ids), dtype=pl.Boolean),
    })
    frame.write_parquet(path)
    ordered_digest = _ordered_id_digest(ids)
    return {
        "file": Path(path).name, "sha256": sha256(path), "row_count": len(ids),
        "schema": {name: str(dtype) for name, dtype in frame.schema.items()},
        "id_column": "spectrum_id", "ordered_id_digest": ordered_digest,
        "population": {"survivor_count": len(ids), "survivor_ordered_id_digest": ordered_digest,
                      "status": "present" if ids else "attested_empty"},
    }


def test_frozen_backend_adoption_accepts_declared_test_only_and_empty_roles(tmp_path):
    import polars as pl
    from src.experiments.multiple_seeds import validate_attempt

    for predict_train, test_ids in ((True, [30]), (True, []), (False, [30]), (False, [])):
        version = tmp_path / f"backend-{predict_train}-{bool(test_ids)}"; version.mkdir()
        artifact = version / "predictions.parquet"
        split_rows = (["train"] if predict_train else []) + (["test"] if test_ids else [])
        id_rows = ([10] if predict_train else []) + test_ids
        pl.DataFrame({
            "spectrum_id": pl.Series(id_rows, dtype=pl.Int64),
            "split": pl.Series(split_rows, dtype=pl.String),
            "prob_class": pl.Series([0.7] * len(id_rows), dtype=pl.Float32),
        }).write_parquet(artifact)
        roles = ("train", "test") if predict_train else ("test",)
        attestations = {}
        for role in roles:
            selected = [10] if role == "train" and predict_train else test_ids if role == "test" else []
            frame = pl.read_parquet(artifact).filter(pl.col("split") == role)
            ids = frame.get_column("spectrum_id").to_list()
            ordered_digest = _ordered_id_digest(ids)
            attestations[role] = {
                "file": "predictions.parquet", "sha256": sha256(artifact), "row_count": frame.height,
                "schema": {name: str(dtype) for name, dtype in pl.read_parquet(artifact).schema.items()},
                "id_column": "spectrum_id", "ordered_id_digest": ordered_digest,
                "population": {"survivor_count": len(ids), "survivor_ordered_id_digest": ordered_digest,
                              "status": "present" if ids else "attested_empty"},
            }
        metadata_path = version / "configs_used.json"
        metadata_path.write_text(json.dumps({"training_config": {"threshold_strategy": "fixed"}}))
        (version / "predictions.manifest.json").write_text(json.dumps({
            "evaluated_splits": list(roles), "role_artifacts": attestations,
            "metadata_sha256": sha256(metadata_path),
        }))
        identity = _reuse_identity({"version": 2, "body": {"configs": {
            "data_config": {"splitting_method": "list_exclusion"},
            "model_config": {"classifier": {"predict_train_split": predict_train}},
        }}})
        attempt_id = f"backend-{predict_train}-{bool(test_ids)}"
        (version / "experiment_attempt.json").write_text(json.dumps({
            "attempt_id": attempt_id, "phase_digest": "digest", "semantic_identity": identity["sha256"],
        }))
        record = {"status": "completed", "version_path": str(version), "attempt_id": attempt_id,
                  "phase_digest": "digest", "semantic_identity": identity, "generated_configs": {},
                  "artifact_profile": "tabpfn"}
        assert validate_attempt(record)
        artifact.write_bytes(b"corrupt parquet")
        assert not validate_attempt(record)


def test_mlp_adoption_rejects_corrupt_role_prediction_parquet(tmp_path):
    import polars as pl
    from src.experiments.multiple_seeds import validate_attempt

    version = tmp_path / "mlp"; version.mkdir()
    checkpoint = version / "best_model.ckpt"; checkpoint.write_bytes(b"final")
    checkpoint_sha = sha256(checkpoint)
    split_provenance = {
        "split_manifest_schema": "list-exclusion-v1", "split_source_bytes_sha256": "source-sha",
        "split_exclusion_keys_digest": "keys-sha", "split_validation": "absent",
    }
    metadata = {
        **split_provenance, "checkpoint_selection_policy": "final_epoch", "configured_epochs": 2,
        "completed_epochs": 2, "last_trained_epoch_index": 1, "final_checkpoint_sha256": checkpoint_sha,
        "training_config": {"threshold_strategy": "fixed"},
    }
    metadata_path = version / "configs_used.json"; metadata_path.write_text(json.dumps(metadata))
    attestations = {}
    for role, ids in (("train", [1, 2]), ("test", [])):
        attestations[role] = _write_role_parquet(version / f"{role}_predictions.parquet", role, ids)
    (version / "predictions.manifest.json").write_text(json.dumps({
        "evaluated_splits": ["train", "test"], "role_artifacts": attestations,
        "checkpoint_sha256": checkpoint_sha, "metadata_sha256": sha256(metadata_path),
    }))
    identity = _reuse_identity({"version": 2, "body": {"configs": {
        "data_config": {"splitting_method": "list_exclusion", "source_bytes_sha256": "source-sha",
                        "exclusion_keys_digest": "keys-sha"},
        "model_config": {"classifier": {"classifier_type": "mlp"}},
    }}})
    attempt_id = "mlp-adoption"
    (version / "experiment_attempt.json").write_text(json.dumps({
        "attempt_id": attempt_id, "phase_digest": "digest", "semantic_identity": identity["sha256"],
    }))
    record = {"status": "completed", "version_path": str(version), "attempt_id": attempt_id,
              "phase_digest": "digest", "semantic_identity": identity, "generated_configs": {},
              "artifact_profile": "mlp", "checkpoint_sha256": checkpoint_sha}
    assert validate_attempt(record)
    (version / "test_predictions.parquet").write_bytes(b"corrupt parquet")
    assert not validate_attempt(record)


def test_experiment_parser_accepts_list_exclusion_without_cv_allocation_contract(tmp_path):
    path = _config(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["split"]["method"] = "list_exclusion"
    path.write_text(yaml.safe_dump(raw))
    spec = load_experiment(path)
    assert spec.split["method"] == "list_exclusion"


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

    def fake_reverse_process(command, *, env):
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

    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", fake_reverse_process)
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
    fidelity_names = {phase.name for phase in spec.phases if phase.name.startswith("fidelity_")}
    assert "embedding_fidelity" not in spec.metadata
    assert len(fidelity_names) == 15
    assert {phase.name for phase in spec.phases} >= fidelity_names | {"chemberta_v3_pretrain"}
    assert all(phase.dependencies == ("chemberta_v3_pretrain",) for phase in spec.phases if phase.name in fidelity_names)
    assert "ensemble" not in yaml.safe_load(Path("configs/multiple_seeds/experiment.yaml").read_text())
    phases_by_name = {phase.name: phase for phase in spec.phases}
    assert "mlp_finetune_encoder_no_formula_loss_mask" in phases_by_name
    no_mask_phase = phases_by_name["mlp_finetune_encoder_no_formula_loss_mask"]
    assert no_mask_phase.dependencies == ("chemberta_v3_pretrain",)
    assert no_mask_phase.overrides["training_config"] == {"use_formula_to_mask_loss": False}


def test_cv_export_selection_keeps_explicit_named_multi_target_contract():
    from src.training.stage1_export import Stage1ExportProfile, resolve_cv_feature_selection
    profile = Stage1ExportProfile(
        schema="stage1-export-profile-v1", mode="multi", encoder_dim=16,
        targets=("chemberta-v3", "chemeleon"), output_dims=(("chemberta-v3", 384), ("chemeleon", 2048)),
        hidden_dims=(("chemberta-v3", 8), ("chemeleon", 8)),
        output_columns=(("chemberta-v3", "out-a"), ("chemeleon", "out-b")),
        hidden_columns=(("chemberta-v3", "hidden-a"), ("chemeleon", "hidden-b")), profile_hash="profile",
    )
    selected = resolve_cv_feature_selection(profile, "head", "chemeleon")
    assert selected["effective_target"] == "chemeleon" and selected["dimension"] == 2048
    with pytest.raises(ValueError, match="requires cv_embedding_target"):
        resolve_cv_feature_selection(profile, "head", None)


def test_stage1_fidelity_target_selection_uses_registered_head_dimensions_and_requires_cv_multi_selection():
    training = {"train_annotation": "chemberta-v3", "multi_target": ["chemberta-v3", "chemeleon"]}
    assert resolve_stage1_embedding_target(training, "chemeleon") == {"target_name": "chemeleon", "output_dim": 2048}
    assert resolve_stage1_embedding_target(training, "chemberta-v3") == {"target_name": "chemberta-v3", "output_dim": 384}
    with pytest.raises(ValueError, match="explicit selected target"):
        resolve_stage1_embedding_target(training, None)
    with pytest.raises(ValueError, match="not exported"):
        resolve_stage1_embedding_target(training, "fingerprint")


def test_partial_active_fidelity_phases_load_without_duplicate_metadata(tmp_path):
    value = yaml.safe_load(Path("configs/multiple_seeds/experiment_chemeleon.yaml").read_text())
    value["output_root"] = str(tmp_path / "logs")
    assert "embedding_fidelity" not in value.get("metadata", {})
    path = tmp_path / "partial-fidelity.yaml"
    path.write_text(yaml.safe_dump(value))
    spec = load_experiment(path)
    active = [phase for phase in spec.phases if phase.name.startswith("fidelity_")]
    assert {phase.name for phase in active} == {
        "fidelity_tabpfn_fraction_000", "fidelity_mlp_fraction_000", "fidelity_xgboost_fraction_000"
    }
    assert all(
        phase.overrides["data_config"]["annotations_to_generate"] == ["all_classes", "chemeleon"]
        for phase in active
    )


def test_materialize_active_cv_fidelity_accepts_tabpfn_cv_profile_and_configured_manifest(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from src.training import cv_artifacts, cv_embedding_cache, stage1_export

    spec = load_experiment("configs/multiple_seeds/experiment.yaml")
    phase = next(item for item in spec.phases if item.name == "fidelity_tabpfn_fraction_000")
    copied = {}
    for key in ("data_config", "model_config", "training_config"):
        source = Path(getattr(phase, key))
        raw = yaml.safe_load(source.read_text())
        wrapper = key if key in raw else None
        payload = raw[wrapper] if wrapper else raw
        if key == "model_config":
            payload["classifier"].update({"embedding_source": "head", "pooling_strategy": "mean", "cv_embedding_target": "chemeleon", "ablation_ground_truth_embedding_fraction": 0.0})
        elif key == "data_config":
            payload["annotations_to_generate"] = list(dict.fromkeys([*payload["annotations_to_generate"], "chemeleon"]))
        else:
            payload["cv_checkpoint_manifest"] = str(tmp_path / "configured-cv.json")
            payload["cv_checkpoint_manifest_sha256"] = "configured-cv-sha"
            payload.pop("checkpoint_path", None); payload.pop("checkpoint_sha256", None)
        path = tmp_path / f"{key}.yaml"
        path.write_text(yaml.safe_dump({wrapper: payload} if wrapper else payload))
        copied[key] = str(path)
    manifest_path = Path(tmp_path / "configured-cv.json"); manifest_path.write_text("{}")
    cv_member = SimpleNamespace(cache_manifest_path=tmp_path / "cache.json", checkpoint_sha256="checkpoint", metadata_sha256="metadata")
    checkpoint_set = SimpleNamespace(members=[cv_member])
    monkeypatch.setattr(cv_artifacts, "validate_cv_checkpoint_set", lambda *args, **kwargs: checkpoint_set)
    monkeypatch.setattr(cv_embedding_cache, "validate_cv_embedding_cache", lambda *args, **kwargs: {"profile": {"validated": True}})
    calls = []
    def resolve_selection(profiles, source, requested):
        calls.append((profiles, source, requested))
        return {"source": source, "requested_target": requested, "effective_target": requested, "dimension": 2048, "profile_hash": "profile"}
    monkeypatch.setattr(stage1_export, "resolve_cv_feature_selection", resolve_selection)
    cv_phase = replace(phase, dependencies=(), artifact_profile="tabpfn_cv", **copied)
    cv_spec = replace(spec, phases=(cv_phase,))
    generated = _materialize_configs(cv_spec, cv_phase, 0, None)
    training = generated["training_config"]["training_config"]
    assert training["cv_checkpoint_manifest"] == str(manifest_path)
    assert calls == [([{"validated": True}], "head", "chemeleon")]
    from src.experiments.multiple_seeds import _semantic_identity
    identity = _semantic_identity(cv_spec, cv_phase, 0, None, generated)
    assert identity["body"]["fidelity_contract"] == {"target_name": "chemeleon", "output_dim": 2048}


def test_pending_tabpfn_cv_child_materializes_fidelity_preview_before_binding_validation(tmp_path):
    spec = load_experiment("configs/multiple_seeds/experiment.yaml")
    parent = next(item for item in spec.phases if item.name == "chemberta_v3_pretrain")
    parent = replace(parent, name="pretraining_cv", artifact_profile="pretraining_cv")
    child = next(item for item in spec.phases if item.name == "fidelity_tabpfn_fraction_000")
    child = replace(child, name="pending_tabpfn_cv", dependencies=(parent.name,), artifact_profile="tabpfn_cv")
    pending_spec = replace(spec, phases=(parent, child))

    materialized = _materialize_configs(pending_spec, child, 0, None)

    assert materialized["training_config"]["training_config"].get("cv_checkpoint_manifest") is None
    assert materialized["data_config"]["data_config"]["annotations_to_generate"]


def test_canonical_fidelity_mlp_config_binds_seed_checkpoint_and_freezes_encoder(tmp_path, monkeypatch):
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
    from types import SimpleNamespace
    monkeypatch.setattr(
        "src.model.checkpoint_metadata.resolve_checkpoint_source",
        lambda *args, **kwargs: SimpleNamespace(head_provenance={"target_kind": "EMBEDDING", "target_name": "chemberta-v3", "single_target": True, "output_dim": 384}),
    )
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


def test_process_group_cleanup_failure_retains_scratch_and_aborts_scheduling(tmp_path, monkeypatch):
    output_root = tmp_path / "cleanup-failure"
    experiment = _runner_phase_experiment(tmp_path, output_root)
    calls = []

    def fail_cleanup(command, *, env):
        calls.append(env["CUSTOM_LOG_NAME"])
        raise ProcessGroupCleanupError("unverified child group")

    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", fail_cleanup)
    with pytest.raises(ProcessGroupCleanupError, match="unverified child group"):
        run_experiment(experiment)
    assert calls == ["seed_0_p"]
    manifest = json.loads((output_root / "experiment_manifest.json").read_text())
    record = manifest["attempts"]["0:p"]
    assert record["status"] == "failed"
    assert Path(record["scratch_retained"]).is_dir()


def test_attempt_scratch_removal_failure_aborts_seed_scheduling(tmp_path, monkeypatch):
    import src.experiments.multiple_seeds as multiple_seeds

    output_root = tmp_path / "scratch-cleanup-failure"
    experiment = _runner_phase_experiment(tmp_path, output_root)
    value = yaml.safe_load(experiment.read_text())
    value["seeds"] = [0, 1]
    experiment.write_text(yaml.safe_dump(value))
    calls = []
    monkeypatch.setattr(
        "src.experiments.multiple_seeds.run_managed",
        lambda command, *, env: (calls.append(env["CUSTOM_LOG_NAME"]) or subprocess.CompletedProcess(command, 0)),
    )
    original_rmtree = multiple_seeds.shutil.rmtree

    def fail_runtime_removal(path, *args, **kwargs):
        if Path(path).parent.name == ".runtime":
            raise PermissionError("scratch cleanup denied")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(multiple_seeds.shutil, "rmtree", fail_runtime_removal)
    with pytest.raises(ProcessGroupCleanupError, match="scratch cleanup denied"):
        run_experiment(experiment)
    assert calls == ["seed_0_p"]
    manifest = json.loads((output_root / "experiment_manifest.json").read_text())
    scratch = Path(manifest["attempts"]["0:p"]["scratch_retained"])
    assert scratch.is_dir()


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

    def fake_process(command, *, env):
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

    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", fake_process)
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
    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", lambda command, *, env: _fake_mlp_process(calls, command, env=env, check=False))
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
    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", lambda command, *, env: _fake_mlp_process(calls, command, env=env, check=False))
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
    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", lambda command, *, env: _fake_mlp_process(calls, command, env=env, check=False))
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
        monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", lambda command, *, env: _fake_mlp_process(calls, command, env=env, check=False))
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
    monkeypatch.setattr("src.experiments.multiple_seeds.run_managed", lambda command, *, env: _fake_mlp_process(calls, command, env=env, check=False))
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


def test_moljepa_experiment_mirrors_seven_active_chemeleon_phases():
    spec = load_experiment("configs/multiple_seeds/experiment_moljepa.yaml")
    expected = {
        "moljepa_pretrain",
        "mlp_finetune_encoder",
        "mlp_finetune_encoder_no_formula_loss_mask",
        "mlp_on_head_unpooled",
        "fidelity_tabpfn_fraction_000",
        "fidelity_mlp_fraction_000",
        "fidelity_xgboost_fraction_000",
    }
    assert {phase.name for phase in spec.phases} == expected
    assert spec.seeds == (0, 1, 2)
    fidelity = [phase for phase in spec.phases if phase.name.startswith("fidelity_")]
    assert all(
        phase.overrides["data_config"]["annotations_to_generate"] == ["all_classes", "mol-jepa"]
        for phase in fidelity
    )
    assert all(phase.dependencies == ("moljepa_pretrain",) for phase in spec.phases if phase.name != "moljepa_pretrain")

    from src.configs.definitions import (
        EncoderPretrainDataConfig,
        PretrainEncoderConfig,
        PretrainEncoderTrainingConfig,
        load_yaml_to_dataclass,
    )
    base = Path("configs/multiple_seeds/pretrain_encoder_moljepa")
    data = load_yaml_to_dataclass(base / "data.yaml", EncoderPretrainDataConfig, strict=True)
    model = load_yaml_to_dataclass(base / "model.yaml", PretrainEncoderConfig, strict=True)
    training = load_yaml_to_dataclass(base / "training.yaml", PretrainEncoderTrainingConfig, strict=True)
    assert data.annotations_to_generate == ["mol-jepa"]
    assert training.train_annotation == "mol-jepa"
    assert not hasattr(model, "fingerprint_dim") or model.fingerprint_dim == 2048

    pretrain = next(phase for phase in spec.phases if phase.name == "moljepa_pretrain")
    materialized = _materialize_configs(spec, pretrain, 0, None)
    assert materialized["data_config"]["data_config"]["annotations_to_generate"] == ["mol-jepa"]
    assert materialized["training_config"]["training_config"]["train_annotation"] == "mol-jepa"


def test_pretrain_semantic_identity_changes_with_materialized_embedding_target(tmp_path):
    from src.experiments.multiple_seeds import _semantic_identity

    spec = load_experiment("configs/multiple_seeds/experiment_moljepa.yaml")
    phase = next(phase for phase in spec.phases if phase.name == "moljepa_pretrain")
    changed_data = tmp_path / "data.yaml"
    changed_training = tmp_path / "training.yaml"
    data_document = yaml.safe_load(Path(phase.data_config).read_text())
    data_document["data_config"]["annotations_to_generate"] = ["chemberta-v3"]
    changed_data.write_text(yaml.safe_dump(data_document, sort_keys=False))
    training_document = yaml.safe_load(Path(phase.training_config).read_text())
    training_document["training_config"]["train_annotation"] = "chemberta-v3"
    changed_training.write_text(yaml.safe_dump(training_document, sort_keys=False))

    mol_spec = replace(spec, phases=(phase,))
    other_phase = replace(
        phase, data_config=str(changed_data), training_config=str(changed_training)
    )
    other_spec = replace(spec, phases=(other_phase,))
    mol_configs = _materialize_configs(mol_spec, phase, 0, None)
    other_configs = _materialize_configs(other_spec, other_phase, 0, None)
    mol_identity = _semantic_identity(mol_spec, phase, 0, None, mol_configs)
    other_identity = _semantic_identity(other_spec, other_phase, 0, None, other_configs)

    assert phase.name == other_phase.name
    assert mol_configs["training_config"]["training_config"]["train_annotation"] == "mol-jepa"
    assert other_configs["training_config"]["training_config"]["train_annotation"] == "chemberta-v3"
    assert mol_identity["sha256"] != other_identity["sha256"]
