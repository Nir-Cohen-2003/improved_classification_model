import json
from pathlib import Path

import polars as pl
import pytest

from src.analysis.multiple_seeds import _analysis_event, _ensemble_settings, ensemble, metrics, normalize, summary


def test_analysis_event_writes_journal_without_stdout(tmp_path, capsys):
    output = tmp_path / "analysis" / "result.parquet"

    _analysis_event(tmp_path, "summary", output)

    assert capsys.readouterr().out == ""
    event = json.loads((tmp_path / "journal.jsonl").read_text())
    assert event["event"] == "analysis_publication"
    assert event["phase"] == "summary"
    assert event["output"] == str(output)


def test_normalize_real_mlp_wide_and_spectrum_mapping_without_repooling(tmp_path):
    split_dir = tmp_path / "splits"; split_dir.mkdir()
    for split in ("val", "test"):
        pl.DataFrame({"spectrum_id": [10, 11], "base_inchikey": ["M1", "M1"]}).write_parquet(split_dir / f"{split}_base.parquet")
    data_config = tmp_path / "data.yaml"
    data_config.write_text("data_config:\n  splitting_method: bitbirch_stratified\n  split_dir: " + str(split_dir) + "\n")
    mlp_version = tmp_path / "seed_0_mlp_from_scratch" / "version_0"; mlp_version.mkdir(parents=True)
    (mlp_version / "best_model.ckpt").write_bytes(b"checkpoint")
    (mlp_version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "mlp", "phase_digest": "d"}))
    (mlp_version / "configs_used.json").write_text(json.dumps({"resolved_split_dir": str(split_dir)}))
    for split in ("val", "test"):
        pl.DataFrame({"spectrum_id": [10, 11], "prob_A": [0.2, 0.8], "target_A": [1, 1]}).write_parquet(mlp_version / f"{split}_predictions.parquet")

    tree_version = tmp_path / "seed_0_tabpfn_encoder" / "version_0"; tree_version.mkdir(parents=True)
    (tree_version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "tab", "phase_digest": "t"}))
    pl.DataFrame({"split": ["validation", "test"], "base_inchikey": ["M1", "M1"], "class": ["A", "A"], "score": [0.9, 0.1], "label": [1, 1], "valid": [True, True]}).write_parquet(tree_version / "predictions.parquet")
    manifest = {"attempts": {
        "0:mlp_from_scratch": {"status": "completed", "seed": 0, "phase": "mlp_from_scratch", "artifact_profile": "mlp", "attempt_id": "mlp", "phase_digest": "d", "version_path": str(mlp_version), "generated_configs": {"data_config": {"path": str(data_config)} }},
        "0:tabpfn_encoder": {"status": "completed", "seed": 0, "phase": "tabpfn_encoder", "artifact_profile": "tabpfn", "attempt_id": "tab", "phase_digest": "t", "version_path": str(tree_version)},
    }}
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))
    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    mlp = result.filter(pl.col("method") == "mlp_from_scratch")
    assert mlp.select("base_inchikey").unique().height == 1
    assert mlp.filter(pl.col("split") == "validation").item(0, "score") == 0.5
    assert result.filter(pl.col("method") == "tabpfn_encoder").height == 2


def test_normalize_rejects_spectrum_mapping_without_captured_configs(tmp_path):
    raw_library = tmp_path / "raw_library.parquet"
    pl.DataFrame({"spectrum_id": [1], "base_inchikey": ["WRONG_RAW"]}).write_parquet(raw_library)
    raw_config = tmp_path / "raw_config.yaml"
    raw_config.write_text("data_config:\n  spectral_library_path: " + str(raw_library) + "\n")
    version = tmp_path / "seed_0_mlp" / "version_0"
    version.mkdir(parents=True)
    (version / "best_model.ckpt").write_bytes(b"checkpoint")
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "attempt", "phase_digest": "digest"})
    )
    pl.DataFrame({"spectrum_id": [1], "prob_A": [0.9], "target_A": [1]}).write_parquet(
        version / "test_predictions.parquet"
    )
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": {
        "0:mlp": {
            "status": "completed", "seed": 0, "phase": "mlp", "artifact_profile": "mlp",
            "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version),
            "generated_configs": {"data_config": {"path": str(raw_config)}},
        }
    }}))

    with pytest.raises(ValueError, match="without captured split provenance") as error:
        normalize(tmp_path)
    message = str(error.value)
    assert str(version / "configs_used.json") in message
    assert "split='test'" in message
    assert "spectral_library_path" in message


def test_normalize_uses_each_seed_captured_split_over_misleading_raw_library(tmp_path):
    raw_library = tmp_path / "raw_library.parquet"
    pl.DataFrame({"spectrum_id": [1], "base_inchikey": ["WRONG_RAW"]}).write_parquet(raw_library)
    raw_config = tmp_path / "raw_config.yaml"
    raw_config.write_text("data_config:\n  spectral_library_path: " + str(raw_library) + "\n")
    attempts = {}
    expected = {}
    for seed in (0, 1):
        split_dir = tmp_path / f"split_{seed}"
        split_dir.mkdir()
        pl.DataFrame({"spectrum_id": [1], "base_inchikey": [f"SEED_{seed}"]}).write_parquet(
            split_dir / "test_base.parquet"
        )
        version = tmp_path / f"seed_{seed}_mlp" / "version_0"
        version.mkdir(parents=True)
        (version / "best_model.ckpt").write_bytes(b"checkpoint")
        (version / "experiment_attempt.json").write_text(
            json.dumps({"attempt_id": f"attempt-{seed}", "phase_digest": f"digest-{seed}"})
        )
        (version / "configs_used.json").write_text(json.dumps({"resolved_split_dir": str(split_dir)}))
        pl.DataFrame({"spectrum_id": [1], "prob_A": [0.9], "target_A": [1]}).write_parquet(
            version / "test_predictions.parquet"
        )
        expected[seed] = f"SEED_{seed}"
        attempts[f"{seed}:mlp"] = {
            "status": "completed", "seed": seed, "phase": "mlp", "artifact_profile": "mlp",
            "attempt_id": f"attempt-{seed}", "phase_digest": f"digest-{seed}",
            "version_path": str(version),
            "generated_configs": {"data_config": {"path": str(raw_config)}},
        }
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": attempts}))

    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert result.get_column("base_inchikey").to_list() == [expected[0]]
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_1/predictions.parquet")
    assert result.get_column("base_inchikey").to_list() == [expected[1]]


def test_normalize_combined_artifact_uses_split_local_spectrum_mappings(tmp_path):
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    for split, key in (("train", "TRAIN"), ("val", "VALIDATION"), ("test", "TEST")):
        pl.DataFrame({"spectrum_id": [1], "base_inchikey": [key]}).write_parquet(
            split_dir / f"{split}_base.parquet"
        )
    version = tmp_path / "seed_0_xgboost" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "attempt", "phase_digest": "digest"})
    )
    (version / "configs_used.json").write_text(json.dumps({"resolved_split_dir": str(split_dir)}))
    pl.DataFrame({
        "split": ["train", "validation", "test"], "spectrum_id": [1, 1, 1],
        "class": ["A", "A", "A"], "score": [0.9, 0.8, 0.7],
        "label": [1, 1, 1], "valid": [True, True, True],
    }).write_parquet(version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": {
        "0:xgboost": {
            "status": "completed", "seed": 0, "phase": "xgboost", "artifact_profile": "xgboost",
            "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version),
        }
    }}))

    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert result.select(["split", "base_inchikey"]).sort("split").to_dicts() == [
        {"split": "test", "base_inchikey": "TEST"},
        {"split": "train", "base_inchikey": "TRAIN"},
        {"split": "validation", "base_inchikey": "VALIDATION"},
    ]


def test_normalize_rejects_invalid_captured_split_provenance(tmp_path):
    version = tmp_path / "seed_0_xgboost" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "attempt", "phase_digest": "digest"})
    )
    (version / "configs_used.json").write_text(json.dumps({"resolved_split_dir": str(tmp_path / "missing") }))
    pl.DataFrame({
        "spectrum_id": [1], "class": ["A"], "score": [0.9], "label": [1], "valid": [True],
    }).write_parquet(version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": {
        "0:xgboost": {
            "status": "completed", "seed": 0, "phase": "xgboost", "artifact_profile": "xgboost",
            "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version),
        }
    }}))

    with pytest.raises(ValueError, match="resolved_split_dir.*does not exist"):
        normalize(tmp_path)


def test_normalize_combined_non_mlp_wide_uses_in_bounds_and_pooled_mol_label(tmp_path):
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    # The split annotation carries mol_label; its sibling base split resolves
    # that pooled identifier to the canonical molecule key.
    pl.DataFrame({"mol_label": [10, 20]}).write_parquet(split_dir / "test.parquet")
    for split in ("val", "test"):
        pl.DataFrame({"mol_label": [10, 20], "base_inchikey": ["M1", "M2"]}).write_parquet(
            split_dir / f"{split}_base.parquet"
        )
    data_config = tmp_path / "data.yaml"
    data_config.write_text("data_config:\n  splitting_method: bitbirch_stratified\n  split_dir: " + str(split_dir) + "\n")

    version = tmp_path / "seed_0_tabpfn_encoder" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "tab", "phase_digest": "digest"})
    )
    (version / "configs_used.json").write_text(json.dumps({"resolved_split_dir": str(split_dir)}))
    pl.DataFrame(
        {
            "mol_label": [10, 20, 10, 20],
            "split": ["validation", "validation", "test", "test"],
            "prob_A": [0.8, 0.2, 0.7, 0.3],
            "label_A": [1, 1, 1, 1],
            "in_bounds_A": [False, True, True, False],
        }
    ).write_parquet(version / "predictions.parquet")
    manifest = {
        "attempts": {
            "0:tabpfn_encoder": {
                "status": "completed",
                "seed": 0,
                "phase": "tabpfn_encoder",
                "artifact_profile": "tabpfn",
                "attempt_id": "tab",
                "phase_digest": "digest",
                "version_path": str(version),
                "generated_configs": {"data_config": {"path": str(data_config)}},
            }
        }
    }
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))

    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert result.height == 4  # pooled molecule rows are not pooled again
    assert set(result.get_column("base_inchikey")) == {"M1", "M2"}
    assert result.filter((pl.col("split") == "validation") & (pl.col("base_inchikey") == "M1")).select("valid").item() is False
    assert result.filter((pl.col("split") == "test") & (pl.col("base_inchikey") == "M2")).select("valid").item() is False
    assert result.filter((pl.col("split") == "validation") & (pl.col("base_inchikey") == "M1")).select("score").item() == 0.8


def test_reverse_mol_label_predictions_use_split_provenance_for_canonicalization(tmp_path):
    split_dir = tmp_path / "canonical_split"
    split_dir.mkdir()
    for split in ("val", "test"):
        pl.DataFrame({"mol_label": [10, 20], "base_inchikey": ["M1", "M2"]}).write_parquet(
            split_dir / f"{split}_base.parquet"
        )

    # This is the shape emitted by the multi-seed runner for reverse phases;
    # unlike ordinary data configs, it has no annotation_dir or split_dir key.
    generated_config = tmp_path / "generated_reverse.yaml"
    generated_config.write_text(
        "reverse_ablation_config:\n"
        "  feature_source: ground_truth_molecular_embedding\n"
        "  data_config:\n"
        "    spectral_library_path: data/processed_data/iibr_260708.parquet\n"
        "    lmdb_dir: data/lmdb_splits\n"
    )
    version = tmp_path / "seed_0_reverse_ablation_mlp" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "reverse", "phase_digest": "digest"})
    )
    (version / "reverse_ablation_provenance.json").write_text(
        json.dumps({
            "reverse_ablation": True,
            "feature_source": "ground_truth_molecular_embedding",
            "annotation_paths": [str(split_dir)],
            "resolved_split_dir": str(split_dir),
        })
    )
    (version / "mlp_classifier.pt").write_bytes(b"classifier")
    pl.DataFrame({
        "split": ["validation", "test"],
        "mol_label": [10, 20],
        "prob_A": [0.9, 0.1],
        "target_A": [1, 0],
        "valid_A": [True, True],
    }).write_parquet(version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": {
        "0:reverse_ablation_mlp": {
            "status": "completed", "seed": 0,
            "phase": "reverse_ablation_mlp", "artifact_profile": "reverse_mlp",
            "attempt_id": "reverse", "phase_digest": "digest",
            "version_path": str(version),
            "generated_configs": {"reverse_config": {"path": str(generated_config)}},
        }
    }}))

    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert set(result.get_column("base_inchikey")) == {"M1", "M2"}
    assert result.get_column("base_inchikey").to_list() == ["M1", "M2"]


def test_reverse_combined_predictions_map_each_split_base_file(tmp_path):
    split_dir = tmp_path / "canonical_split"
    split_dir.mkdir()
    # mol_label values intentionally overlap across split files.  A single
    # test_base mapping would therefore map the combined artifact incorrectly.
    for split, mol_label, base_inchikey in (
        ("train", 101, "TRAIN"),
        ("val", 202, "VAL"),
        ("test", 303, "TEST"),
    ):
        pl.DataFrame({"mol_label": [mol_label], "base_inchikey": [base_inchikey]}).write_parquet(
            split_dir / f"{split}_base.parquet"
        )

    version = tmp_path / "seed_0_reverse_ablation_mlp" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(
        json.dumps({"attempt_id": "reverse", "phase_digest": "digest"})
    )
    (version / "reverse_ablation_provenance.json").write_text(
        json.dumps({"annotation_paths": [str(split_dir)]})
    )
    (version / "mlp_classifier.pt").write_bytes(b"classifier")
    pl.DataFrame(
        {
            "split": ["train", "validation", "test"],
            "mol_label": [101, 202, 303],
            "prob_A": [0.9, 0.8, 0.7],
            "target_A": [1, 1, 1],
            "valid_A": [True, True, True],
        }
    ).write_parquet(version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": {
        "0:reverse_ablation_mlp": {
            "status": "completed", "seed": 0,
            "phase": "reverse_ablation_mlp", "artifact_profile": "reverse_mlp",
            "attempt_id": "reverse", "phase_digest": "digest",
            "version_path": str(version),
        }
    }}))

    normalize(tmp_path)
    result = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert result.select(["split", "base_inchikey"]).sort("split").to_dicts() == [
        {"split": "test", "base_inchikey": "TEST"},
        {"split": "train", "base_inchikey": "TRAIN"},
        {"split": "validation", "base_inchikey": "VAL"},
    ]


def test_ensemble_settings_falls_back_to_manual_root_experiment_yaml(tmp_path):
    (tmp_path / "experiment.yaml").write_text(
        "seeds: [0]\n"
        "ensemble:\n"
        "  members: [model]\n"
        "  allow_singletons: true\n"
        "  tie_breakers: [configured_subset_order]\n"
        "  selection:\n"
        "    split: validation\n"
    )

    methods, allow_singletons, tie_breakers, split = _ensemble_settings(tmp_path, {}, {"model"})

    assert methods == ("model",)
    assert allow_singletons is True
    assert tie_breakers == ("configured_subset_order",)
    assert split == "validation"


def test_independent_analysis_and_validation_selection(tmp_path, capsys):
    attempts = {}
    methods = ("mlp_from_scratch", "mlp_finetune_encoder", "tabpfn_encoder", "xgboost_encoder")
    for seed in (0, 1, 2):
        for method in methods:
            version = tmp_path / f"seed_{seed}_{method}" / "version_0"; version.mkdir(parents=True)
            attempt = f"{seed}-{method}"; digest = f"digest-{attempt}"
            (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": attempt, "phase_digest": digest}))
            rows = []
            for split in ("validation", "test"):
                for i in range(4): rows.append({"split": split, "base_inchikey": f"M{i}", "class": "A", "score": 0.9 if i % 2 == 0 else 0.1, "label": i % 2, "valid": True})
            pl.DataFrame(rows).write_parquet(version / "predictions.parquet")
            attempts[f"{seed}:{method}"] = {"status": "completed", "seed": seed, "phase": method, "artifact_profile": "xgboost", "attempt_id": attempt, "phase_digest": digest, "version_path": str(version)}
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": attempts, "ensemble": {"members": ["xgboost_encoder", "tabpfn_encoder", "mlp_finetune_encoder", "mlp_from_scratch"], "combination": "unweighted_mean", "allow_singletons": True, "tie_breakers": ["fewer_members", "configured_subset_order"], "selection": {"scope": "global", "split": "validation", "metric": "f1"}}}))
    normalize(tmp_path); metrics(tmp_path); summary(tmp_path)
    ensemble_dir = tmp_path / "analysis" / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    (ensemble_dir / "selection.json").write_text("stale")
    (ensemble_dir / "validation_summary.parquet").write_bytes(b"stale")
    ensemble(tmp_path)
    assert capsys.readouterr().out == ""
    global_summary = json.loads((ensemble_dir / "global_summary.json").read_text())
    assert sorted(path.name for path in ensemble_dir.iterdir()) == ["global_summary.json"]
    assert len(global_summary) == 30  # 15 configured subsets across validation and test
    assert {row["split"] for row in global_summary} == {"validation", "test"}
    assert all("class" not in row for row in global_summary)
    assert all(row["seed_count"] == 3 for row in global_summary)
    assert all(row["precision_mean"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["recall_mean"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["f1_mean"] is None for row in global_summary)
    assert all(row["precision_std"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["recall_std"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["f1_std"] is None for row in global_summary)
    assert global_summary[0]["subset"] == "xgboost_encoder"
    assert global_summary[0]["split"] == "validation"

def test_custom_configured_predictive_phase_is_normalized_and_ensembled(tmp_path):
    """A future phase name is governed by manifest configuration, not a name allowlist."""
    attempts = {}
    members = ["mlp_from_scratch", "future_predictive_model"]
    for member in members:
        version = tmp_path / f"seed_0_{member}" / "version_0"
        version.mkdir(parents=True)
        attempt = f"0-{member}"
        digest = f"digest-{attempt}"
        (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": attempt, "phase_digest": digest}))
        pl.DataFrame(
            {
                "split": ["validation", "test"],
                "base_inchikey": ["M1", "M1"],
                "class": ["A", "A"],
                "score": [0.9, 0.1],
                "label": [1, 1],
                "valid": [True, True],
            }
        ).write_parquet(version / "predictions.parquet")
        if member == "mlp_from_scratch":
            (version / "best_model.ckpt").write_bytes(b"checkpoint")
        attempts[f"0:{member}"] = {
            "status": "completed", "seed": 0, "phase": member,
            "artifact_profile": "xgboost", "attempt_id": attempt,
            "phase_digest": digest, "version_path": str(version),
        }
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "attempts": attempts,
        "ensemble": {
            "members": members, "allow_singletons": True,
            "tie_breakers": ["configured_subset_order"],
            "selection": {"split": "validation", "metric": "f1"},
        },
    }))

    normalize(tmp_path)
    normalized = pl.read_parquet(tmp_path / "analysis/normalized/seed_0/predictions.parquet")
    assert "future_predictive_model" in normalized.get_column("method").unique().to_list()
    metrics(tmp_path)
    ensemble(tmp_path)
    summary = json.loads((tmp_path / "analysis/ensemble/global_summary.json").read_text())
    subsets = {row["subset"] for row in summary}
    assert "future_predictive_model" in subsets
    assert "mlp_from_scratch+future_predictive_model" in subsets
    assert {row["split"] for row in summary} == {"validation", "test"}
    assert sorted(path.name for path in (tmp_path / "analysis" / "ensemble").glob("*.json")) == ["global_summary.json"]


def test_metrics_emit_existing_global_f1(tmp_path):
    rows = [
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "A1", "class": "A", "score": 0.9, "label": 1, "valid": True, "prediction": True},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "A2", "class": "A", "score": 0.1, "label": 0, "valid": True, "prediction": False},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "B1", "class": "B", "score": 0.9, "label": 1, "valid": True, "prediction": True},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "B2", "class": "B", "score": 0.1, "label": 1, "valid": True, "prediction": False},
    ]
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(normalized / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0]}))

    metrics(tmp_path)
    global_metrics = pl.read_parquet(tmp_path / "analysis" / "metrics" / "global_metrics.parquet")
    assert "f1" in global_metrics.columns
    assert "macro_f1" not in global_metrics.columns
    assert global_metrics.item(0, "f1") == pytest.approx(0.8)


def test_summary_writes_json_records_matching_parquet(tmp_path):
    metrics_dir = tmp_path / "analysis" / "metrics"
    metrics_dir.mkdir(parents=True)
    pl.DataFrame([
        {"seed": 0, "method": "model", "split": "validation", "precision": 0.5, "recall": 0.5, "f1": 0.5},
        {"seed": 1, "method": "model", "split": "validation", "precision": 1.0, "recall": 1.0, "f1": 1.0},
    ]).write_parquet(metrics_dir / "global_metrics.parquet")
    pl.DataFrame([
        {"seed": 0, "method": "model", "split": "validation", "class": "A", "precision": 0.5, "recall": 0.5, "f1": 0.5},
        {"seed": 1, "method": "model", "split": "validation", "class": "A", "precision": 1.0, "recall": 1.0, "f1": 1.0},
        {"seed": 0, "method": "model", "split": "validation", "class": "B", "precision": 0.25, "recall": 0.25, "f1": 0.25},
    ]).write_parquet(metrics_dir / "per_class_metrics.parquet")

    output = tmp_path / "custom-summary"
    summary(tmp_path, output)

    def records(path):
        rows = json.loads(path.read_text()) if path.suffix == ".json" else pl.read_parquet(path).to_dicts()
        return sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))

    assert records(output / "global_summary.json") == records(output / "global_summary.parquet")
    assert records(output / "per_class_summary.json") == records(output / "per_class_summary.parquet")
    class_summary = records(output / "per_class_summary.json")
    singleton = next(row for row in class_summary if row["class"] == "B")
    assert singleton["seed_count"] == 1
    assert singleton["precision_std"] is None
    assert singleton["recall_std"] is None
    assert singleton["f1_std"] is None


def test_global_f1_selection_uses_all_validation_rows(tmp_path):
    members = ["strong_first_class", "balanced"]
    rows = []
    for member in members:
        for split in ("validation", "test"):
            rows.extend(
                {
                    "seed": 0,
                    "method": member,
                    "split": split,
                    "base_inchikey": molecule,
                    "class": class_name,
                    "score": score,
                    "label": label,
                    "valid": True,
                }
                for molecule, class_name, score, label in (
                    ("A1", "A", 0.9, 1),
                    ("B1", "B", 0.1 if member == members[0] else 0.9, 1),
                )
            )
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    configured = pl.DataFrame(rows).with_columns(
        (pl.col("score") >= 0.5).alias("prediction")
    )
    configured.write_parquet(normalized / "predictions.parquet")
    # A stale artifact from a previous run must not contribute to either
    # metrics aggregation or ensemble selection/test evaluation.
    stale = (
        pl.DataFrame(rows)
        .with_columns(
            (pl.col("score") >= 0.5).alias("prediction"),
            pl.lit(99).alias("seed"),
            pl.when(
                (pl.col("method") == members[0]) & (pl.col("base_inchikey") == "B1")
            )
            .then(0.9)
            .when(
                (pl.col("method") == members[1]) & (pl.col("base_inchikey") == "B1")
            )
            .then(0.1)
            .otherwise(pl.col("score"))
            .alias("score"),
        )
    )
    stale_dir = tmp_path / "analysis" / "normalized" / "seed_99"
    stale_dir.mkdir(parents=True)
    stale.write_parquet(stale_dir / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "seeds": [0],
                "ensemble": {
                    "members": members,
                    "allow_singletons": True,
                    "tie_breakers": ["fewer_members", "configured_subset_order"],
                    "selection": {"split": "validation", "metric": "f1"},
                },
            }
        )
    )

    metrics(tmp_path)
    global_metrics = pl.read_parquet(tmp_path / "analysis" / "metrics" / "global_metrics.parquet")
    assert set(global_metrics.get_column("seed")) == {0}

    ensemble(tmp_path)

    summary = json.loads((tmp_path / "analysis" / "ensemble" / "global_summary.json").read_text())
    assert {row["seed_count"] for row in summary} == {1}
    assert {row["split"] for row in summary} == {"validation", "test"}
    first_member = next(
        row for row in summary
        if row["subset"] == members[0] and row["split"] == "validation"
    )
    assert first_member["f1_mean"] == pytest.approx(2 / 3)
    assert first_member["f1_std"] is None
    assert sorted(path.name for path in (tmp_path / "analysis" / "ensemble").glob("*.json")) == ["global_summary.json"]


def test_ensemble_rejects_member_missing_from_one_configured_seed(tmp_path):
    members = ["from_scratch", "tabpfn"]
    for seed in (0, 1, 2):
        rows = []
        for member in members:
            if seed == 1 and member == "tabpfn":
                continue
            rows.extend(
                {
                    "seed": seed,
                    "method": member,
                    "split": split,
                    "base_inchikey": "M1",
                    "class": "A",
                    "score": 0.9,
                    "label": 1,
                    "valid": True,
                    "prediction": True,
                }
                for split in ("validation", "test")
            )
        (tmp_path / "analysis" / "normalized" / f"seed_{seed}").mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(
            tmp_path / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
        )
    (tmp_path / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "seeds": [0, 1, 2],
                "ensemble": {
                    "members": members,
                    "allow_singletons": True,
                    "tie_breakers": ["configured_subset_order"],
                    "selection": {"split": "validation", "metric": "f1"},
                },
            }
        )
    )

    with pytest.raises(ValueError, match='"seed": 1') as error:
        ensemble(tmp_path)
    message = str(error.value)
    assert '"member": "tabpfn"' in message
    assert '"subset": "from_scratch+tabpfn"' in message
