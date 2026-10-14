"""Focused tests for checkpoint-owned Stage 3 encoder metadata."""
import json
from pathlib import Path

import pytest
import torch

from src.configs.definitions import EncoderArchitectureConfig, FinetuneModelConfig
from src.model.checkpoint_metadata import (
    build_effective_finetune_model_config,
    materialize_checkpoint,
    resolve_checkpoint_metadata,
    resolve_checkpoint_source,
)
from src.model.mlp_heads import create_mlp_head


def _write_checkpoint(tmp_path: Path, payload: dict) -> Path:
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save({"state_dict": {"model.encoder.weight": torch.ones(1)}}, checkpoint)
    (tmp_path / "configs_used.json").write_text(json.dumps(payload))
    return checkpoint


def test_materialized_stage1_and_finetuned_encoder_restore_encoder_without_head(tmp_path):
    from types import SimpleNamespace
    from src.inference.main import _restore_embedding_transfer

    checkpoint = tmp_path / "best_model.ckpt"
    torch.save({"state_dict": {
        "model.encoder.weight": torch.tensor([[3.0]]),
        "model.pretraining_head.weight": torch.tensor([[7.0]]),
    }}, checkpoint)
    (tmp_path / "configs_used.json").write_text(json.dumps({
        "model_config": {"architecture": {"hidden_dim": 1, "depth": 1, "heads": 1},
                         "mask_logic": "none", "use_collision_energy": False},
        "training_config": {"train_annotation": "class"},
    }))
    materialized = materialize_checkpoint(resolve_checkpoint_source(checkpoint))

    class TransferModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(1, 1, bias=False)
            self.pretraining_head = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(self.encoder.weight)
            torch.nn.init.zeros_(self.pretraining_head.weight)

    for stage in ("pretrain", "finetune"):
        model = TransferModel()
        _restore_embedding_transfer(model, materialized, SimpleNamespace(stage=stage), "encoder")
        assert model.encoder.weight.item() == 3.0
        assert model.pretraining_head.weight.item() == 0.0


def test_source_resolution_is_metadata_only_and_materialization_is_single_load(tmp_path, monkeypatch):
    checkpoint = _write_checkpoint(
        tmp_path,
        {
            "model_config": {
                "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                "mask_logic": "none", "use_collision_energy": False,
            },
            "training_config": {"train_annotation": "class"},
        },
    )
    calls = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: calls.append(args[0]) or real_load(*args, **kwargs))
    source = resolve_checkpoint_source(checkpoint)
    assert calls == []
    materialized = materialize_checkpoint(source)
    assert calls == [source.checkpoint_path]
    assert materialized.state_dict["encoder.weight"].shape == (1,)
    with pytest.raises(ValueError, match="expected_sha256=.*actual_sha256"):
        resolve_checkpoint_source(checkpoint, expected_checkpoint_sha256="bad")


def test_legacy_stage1_metadata_normalizes_bool_and_attests_fingerprint(tmp_path):
    checkpoint = _write_checkpoint(
        tmp_path,
        {
            "model_config": {
                "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                "mask_logic": "none",
                "use_collision_energy": False,
                "fingerprint_dim": 8,
                "fingerprint_head": {"hidden_layers_sizes": [4]},
            },
            "training_config": {"train_annotation": "fingerprint", "multi_target": None},
        },
    )
    resolved = resolve_checkpoint_metadata(checkpoint)
    assert resolved.use_collision_energy == "never"
    assert resolved.head_provenance["target_kind"] == "FINGERPRINT"
    assert resolved.head_provenance["single_target"] is True


def test_legacy_stage1_chemberta_metadata_attests_representation_head(tmp_path):
    checkpoint = _write_checkpoint(
        tmp_path,
        {
            "model_config": {
                "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                "mask_logic": "none",
                "use_collision_energy": "always",
                "fingerprint_dim": 384,
                "fingerprint_head": {"hidden_layers_sizes": [16]},
            },
            # Older configs may omit multi_target; the explicit annotation is
            # still sufficient to attest this known single-target target.
            "training_config": {"train_annotation": "chemberta-v3"},
        },
    )
    resolved = resolve_checkpoint_metadata(checkpoint)
    assert resolved.head_provenance == {
        "target_kind": "EMBEDDING",
        "single_target": True,
        "head_config": {"hidden_layers_sizes": [16], "use_layer_norm": True, "dropout": 0.1},
        "output_dim": 384,
        "source_stage": "pretrain",
        "source_path": str(tmp_path / "configs_used.json"),
        "target_name": "chemberta-v3",
    }


@pytest.mark.parametrize(
    ("annotation", "fingerprint_dim"),
    [("class", 384), ("chemberta-v3", 8)],
)
def test_legacy_representation_head_rejects_unsupported_or_mismatched_target(
    tmp_path, annotation, fingerprint_dim
):
    checkpoint = _write_checkpoint(
        tmp_path,
        {
            "model_config": {
                "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                "mask_logic": "none",
                "use_collision_energy": "always",
                "fingerprint_dim": fingerprint_dim,
                "fingerprint_head": {"hidden_layers_sizes": [16]},
            },
            "training_config": {"train_annotation": annotation},
        },
    )
    if annotation == "class":
        resolved = resolve_checkpoint_metadata(checkpoint)
        assert resolved.head_provenance is None
    else:
        with pytest.raises(ValueError, match="does not match"):
            resolve_checkpoint_metadata(checkpoint)


def test_legacy_values_report_all_mismatches(tmp_path):
    checkpoint = _write_checkpoint(
        tmp_path,
        {
            "model_config": {
                "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                "mask_logic": "none",
                "use_collision_energy": "always",
            }
        },
    )
    requested = FinetuneModelConfig(
        encoder_architecture=EncoderArchitectureConfig(hidden_dim=16),
        mask_logic="formula_dominance",
        use_collision_energy="never",
    )
    with pytest.raises(ValueError, match="encoder_architecture"):
        resolve_checkpoint_metadata(checkpoint, requested)


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("schema_version", "1", "malformed schema_version"),
        ("schema_version", 2, "unsupported schema_version"),
        ("stage", "invalid", "malformed stage"),
    ],
)
def test_modern_artifact_metadata_is_strict(tmp_path, field, value, expected):
    artifact = {
        "schema_version": 1,
        "stage": "finetune",
        "resolved_model": {
            "encoder_architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
            "mask_logic": "none",
            "use_collision_energy": "never",
        },
    }
    artifact[field] = value
    checkpoint = _write_checkpoint(tmp_path, {"artifact_metadata": artifact})
    with pytest.raises(ValueError, match=expected):
        resolve_checkpoint_metadata(checkpoint)


def test_legacy_chemberta_head_reconstructs_strictly(tmp_path):
    from src.training.trainer import _load_pretraining_head_from_checkpoint

    head_config = {"hidden_layers_sizes": [16], "use_layer_norm": True, "dropout": 0.1}
    head = create_mlp_head(
        input_dim=32,
        output_dim=384,
        hidden_layers_sizes=head_config["hidden_layers_sizes"],
        dropout_rate=head_config["dropout"],
        use_layer_norm=head_config["use_layer_norm"],
    )
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"state_dict": {f"model.fingerprint_head.{k}": v for k, v in head.state_dict().items()}},
        checkpoint,
    )
    (tmp_path / "configs_used.json").write_text(
        json.dumps(
            {
                "model_config": {
                    "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                    "mask_logic": "none",
                    "use_collision_energy": "always",
                    "fingerprint_dim": 384,
                    "fingerprint_head": head_config,
                },
                "training_config": {"train_annotation": "chemberta-v3"},
            }
        )
    )
    loaded = _load_pretraining_head_from_checkpoint(
        str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
    )
    assert loaded.output_dim == 384
    assert loaded.target_kind == "EMBEDDING"
    assert loaded.target_name == "chemberta-v3"
    assert loaded.single_target is True


def test_stage3_artifact_reuses_attested_pretraining_head(tmp_path):
    from src.training.trainer import _load_pretraining_head_from_checkpoint

    head_config = {"hidden_layers_sizes": [16], "use_layer_norm": True, "dropout": 0.1}
    head = create_mlp_head(
        input_dim=32,
        output_dim=8,
        hidden_layers_sizes=head_config["hidden_layers_sizes"],
        dropout_rate=head_config["dropout"],
        use_layer_norm=head_config["use_layer_norm"],
    )
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"state_dict": {f"model.pretraining_head.{k}": v for k, v in head.state_dict().items()}},
        checkpoint,
    )
    (tmp_path / "configs_used.json").write_text(
        json.dumps(
            {
                "artifact_metadata": {
                    "schema_version": 1,
                    "stage": "finetune",
                    "resolved_model": {
                        "encoder_architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
                        "mask_logic": "none",
                        "use_collision_energy": "never",
                        "pretrained_head": {
                            "target_kind": "FINGERPRINT",
                            "single_target": True,
                            "head_config": head_config,
                            "output_dim": 8,
                        },
                    },
                }
            }
        )
    )
    loaded = _load_pretraining_head_from_checkpoint(
        str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
    )
    assert loaded.output_dim == 8
    assert loaded.target_kind == "FINGERPRINT"
    assert loaded.single_target is True


def _legacy_representation_payload(*, annotation="fingerprint", fingerprint_dim=8, head_config=None):
    return {
        "model_config": {
            "architecture": {"hidden_dim": 32, "depth": 2, "heads": 4},
            "mask_logic": "none",
            "use_collision_energy": "always",
            "fingerprint_dim": fingerprint_dim,
            "fingerprint_head": head_config or {"hidden_layers_sizes": [4]},
        },
        "training_config": {"train_annotation": annotation},
    }


def test_loader_rejects_multi_target_state_even_with_single_target_provenance(tmp_path):
    from src.training.trainer import _load_pretraining_head_from_checkpoint

    head = create_mlp_head(input_dim=32, output_dim=8, hidden_layers_sizes=[4], dropout_rate=0.1, use_layer_norm=True)
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"state_dict": {
            **{f"model.fingerprint_head.{k}": v for k, v in head.state_dict().items()},
            "model.target_heads.chemberta-v3.weight": torch.ones(8, 32),
        }},
        checkpoint,
    )
    (tmp_path / "configs_used.json").write_text(json.dumps(_legacy_representation_payload()))

    with pytest.raises(ValueError, match="target_heads"):
        _load_pretraining_head_from_checkpoint(
            str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
        )


def test_loader_rejects_missing_representation_provenance(tmp_path):
    from src.training.trainer import _load_pretraining_head_from_checkpoint

    head = create_mlp_head(input_dim=32, output_dim=8, hidden_layers_sizes=[4], dropout_rate=0.1, use_layer_norm=True)
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"state_dict": {f"model.fingerprint_head.{k}": v for k, v in head.state_dict().items()}},
        checkpoint,
    )
    (tmp_path / "configs_used.json").write_text(
        json.dumps(_legacy_representation_payload(annotation="class"))
    )

    with pytest.raises(ValueError, match="explicitly attested"):
        _load_pretraining_head_from_checkpoint(
            str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
        )


def test_loader_rejects_head_state_that_does_not_match_saved_config(tmp_path):
    from src.training.trainer import _load_pretraining_head_from_checkpoint

    state_head = create_mlp_head(input_dim=32, output_dim=8, hidden_layers_sizes=[8], dropout_rate=0.1, use_layer_norm=True)
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save(
        {"state_dict": {f"model.fingerprint_head.{k}": v for k, v in state_head.state_dict().items()}},
        checkpoint,
    )
    (tmp_path / "configs_used.json").write_text(
        json.dumps(_legacy_representation_payload(head_config={"hidden_layers_sizes": [4]}))
    )

    with pytest.raises(ValueError, match="does not match its saved head config"):
        _load_pretraining_head_from_checkpoint(
            str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
        )


def test_effective_config_is_a_copy_and_scratch_is_explicit():
    requested = FinetuneModelConfig(
        encoder_architecture=EncoderArchitectureConfig(hidden_dim=16),
        mask_logic="none",
        use_collision_energy="never",
    )
    effective = build_effective_finetune_model_config(requested, None, from_scratch=True)
    assert effective is not requested
    assert effective.encoder_architecture == requested.encoder_architecture
    assert requested.encoder_architecture.hidden_dim == 16

    with pytest.raises(ValueError, match="encoder_architecture"):
        build_effective_finetune_model_config(FinetuneModelConfig(), None, from_scratch=True)


def test_stage1_modern_artifact_reconstructs_moljepa_head_at_service_width_and_rejects_corruption(tmp_path):
    from mol_embed_service import get_embedding_size
    from src.configs.definitions import PretrainEncoderConfig, PretrainEncoderTrainingConfig
    from src.training.trainer import _load_pretraining_head_from_checkpoint, _stage1_artifact_metadata

    width = get_embedding_size("mol-jepa")
    model = PretrainEncoderConfig(mask_logic="none")
    training = PretrainEncoderTrainingConfig(train_annotation="mol-jepa")
    head_config = model.fingerprint_head
    head = create_mlp_head(
        input_dim=model.architecture.hidden_dim,
        output_dim=width,
        hidden_layers_sizes=head_config.hidden_layers_sizes,
        dropout_rate=head_config.dropout,
        use_layer_norm=head_config.use_layer_norm,
    )
    metadata_path = tmp_path / "configs_used.json"
    artifact = _stage1_artifact_metadata(model, training, width, metadata_path)
    payload = {
        "model_config": {
            "architecture": model.architecture.__dict__,
            "mask_logic": model.mask_logic,
            "use_collision_energy": model.use_collision_energy,
            "fingerprint_head": head_config.__dict__,
            "fingerprint_dim": model.fingerprint_dim,
        },
        "training_config": {"train_annotation": "mol-jepa"},
        "artifact_metadata": artifact,
    }
    checkpoint = tmp_path / "best_model.ckpt"
    torch.save({"state_dict": {f"model.fingerprint_head.{k}": v for k, v in head.state_dict().items()}}, checkpoint)
    metadata_path.write_text(json.dumps(payload))
    resolved = resolve_checkpoint_source(checkpoint)
    assert resolved.head_provenance["output_dim"] == width
    reconstructed = _load_pretraining_head_from_checkpoint(
        str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
    )
    assert reconstructed.output_dim == width
    assert reconstructed.target_name == "mol-jepa"
    assert reconstructed.target_kind == "EMBEDDING"
    assert reconstructed.single_target is True
    payload["artifact_metadata"]["pretrained_head"]["output_dim"] += 1
    metadata_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="does not match its attested target"):
        resolve_checkpoint_source(checkpoint)


def test_stage1_nondefault_fingerprint_width_is_attested_and_reconstructed(tmp_path):
    from src.configs.definitions import PretrainEncoderConfig, PretrainEncoderTrainingConfig
    from src.training.trainer import _load_pretraining_head_from_checkpoint, _stage1_artifact_metadata

    width = 13
    model = PretrainEncoderConfig(mask_logic="none")
    training = PretrainEncoderTrainingConfig(train_annotation="fingerprint")
    head = create_mlp_head(
        input_dim=model.architecture.hidden_dim,
        output_dim=width,
        hidden_layers_sizes=model.fingerprint_head.hidden_layers_sizes,
        dropout_rate=model.fingerprint_head.dropout,
        use_layer_norm=model.fingerprint_head.use_layer_norm,
    )
    checkpoint = tmp_path / "best_model.ckpt"
    metadata_path = tmp_path / "configs_used.json"
    torch.save({"state_dict": {f"model.fingerprint_head.{k}": v for k, v in head.state_dict().items()}}, checkpoint)
    metadata_path.write_text(json.dumps({
        "model_config": {
            "architecture": model.architecture.__dict__, "mask_logic": model.mask_logic,
            "use_collision_energy": model.use_collision_energy,
            "fingerprint_head": model.fingerprint_head.__dict__, "fingerprint_dim": model.fingerprint_dim,
        },
        "training_config": {"train_annotation": "fingerprint"},
        "artifact_metadata": _stage1_artifact_metadata(model, training, width, metadata_path),
    }))
    resolved = resolve_checkpoint_source(checkpoint)
    assert resolved.head_provenance["output_dim"] == width
    reconstructed = _load_pretraining_head_from_checkpoint(
        str(checkpoint), torch.ones(7), torch.tensor(1.0), "none"
    )
    assert reconstructed.output_dim == width
    assert reconstructed.target_kind == "FINGERPRINT"
    assert reconstructed.single_target is True


@pytest.mark.parametrize(
    ("annotation", "multi_target"),
    [("class", None), ("multi", ["mol-jepa", "chemberta-v3"])],
)
def test_stage1_class_and_multi_target_artifacts_do_not_attest_single_head(
    tmp_path, annotation, multi_target
):
    from src.configs.definitions import PretrainEncoderConfig, PretrainEncoderTrainingConfig
    from src.training.trainer import _stage1_artifact_metadata

    model = PretrainEncoderConfig(mask_logic="none")
    training = PretrainEncoderTrainingConfig(
        train_annotation=annotation,
        multi_target=multi_target,
        multi_target_weights=None if multi_target is None else [1.0, 1.0],
    )
    artifact = _stage1_artifact_metadata(model, training, 8, tmp_path / "configs_used.json")
    assert artifact["pretrained_head"] is None
    checkpoint = _write_checkpoint(tmp_path, {"artifact_metadata": artifact})
    assert resolve_checkpoint_source(checkpoint).head_provenance is None
