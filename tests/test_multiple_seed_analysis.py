import json
import math
from pathlib import Path

import polars as pl
import pytest

from src.analysis.multiple_seeds import (
    _analysis_event,
    _class_size_analysis,
    _ensemble_settings,
    _normalization_records,
    _pairwise_f1_report,
    _paired_mlp_class_report,
    _rates,
    _validated_split_provenance,
    ensemble,
    metrics,
    normalize,
    summary,
    run_selected_analysis,
)
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import assignment_digest, class_order_digest, publish


@pytest.mark.parametrize("ensemble_config", [None, {"members": None}])
def test_disabled_ensemble_discovers_predictors_for_normalization_but_not_ensemble(tmp_path, ensemble_config):
    version = tmp_path / "seed_0_binary_mlp" / "version_0"
    version.mkdir(parents=True)
    pl.DataFrame({
        "split": ["validation"],
        "base_inchikey": ["M1"],
        "class": ["A"],
        "score": [0.8],
        "label": [1],
        "valid": [True],
    }).write_parquet(version / "predictions.parquet")
    manifest = {
        "attempts": {
            "0:binary_mlp": {
                "status": "completed",
                "seed": 0,
                "phase": "binary_mlp",
                "version_path": str(version),
            }
        }
    }
    if ensemble_config is not None:
        manifest["ensemble"] = ensemble_config

    records = _normalization_records(manifest, tmp_path)

    assert records == [manifest["attempts"]["0:binary_mlp"]]
    with pytest.raises(ValueError, match="Ensemble analysis is disabled"):
        _ensemble_settings(tmp_path, manifest, {"binary_mlp"})


def test_rates_publish_zero_f1_when_both_defined_rates_are_zero():
    rows = pl.DataFrame({
        "valid": [True, True, True],
        "label": [True, True, False],
        "prediction": [False, False, True],
        "score": [0.9, 0.1, 0.8],
    })

    assert _rates(rows) == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "pr_auc": 0.8333333333333333, "n": 3}


def test_rates_calculate_pr_auc_from_continuous_scores_not_predictions():
    rows = pl.DataFrame({
        "valid": [True, True, True], "label": [1, 1, 0],
        "prediction": [True, False, True], "score": [0.9, 0.1, 0.8],
    })
    assert _rates(rows)["pr_auc"] == pytest.approx(5 / 6)


@pytest.mark.parametrize(
    "rows",
    [
        # No valid rows: there is no population on which to calculate rates.
        {"valid": [False], "label": [True], "prediction": [False]},
        # No predicted positives: precision has a zero denominator.
        {"valid": [True], "label": [True], "prediction": [False]},
        # No actual positives: recall has a zero denominator.
        {"valid": [True], "label": [False], "prediction": [True]},
    ],
)
def test_rates_retain_null_f1_for_undefined_cases(rows):
    rates = _rates(pl.DataFrame(rows))

    assert rates["f1"] is None


def _authoritative_split(tmp_path, seed=0):
    split_dir = tmp_path / f"authoritative_split_{seed}"
    split_dir.mkdir()
    keys_by_split = {"train": [f"SOURCE_{seed}_TRAIN"], "val": [f"SOURCE_{seed}_VAL"], "test": [f"SOURCE_{seed}_TEST"]}
    assignments = {}
    for fold, split in enumerate(("train", "val", "test")):
        keys = keys_by_split[split]
        assignments.update({key: fold for key in keys})
        vectors = []
        for index, _key in enumerate(keys):
            vector = [0.0] * len(FLAT_CLASSES)
            vector[0] = 1.0
            if index == 0:
                vector[1] = 1.0
            vectors.append(vector)
        frame = pl.DataFrame({"base_inchikey": keys, "smiles": ["CC"] * len(keys)})
        frame = frame.with_columns(pl.Series("universal_all_classes", vectors, dtype=pl.Array(pl.Float32, shape=(len(FLAT_CLASSES),))))
        frame.write_parquet(split_dir / f"{split}_base.parquet")
    fold_molecules = [1, 1, 1]
    payload = {
        "molecule_key": "base_inchikey",
        "splitting_config": {
            "seed": seed, "test_fraction": 0.1, "validate_fraction": 0.1,
            "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4",
            "bitbirch_fp_size": 2048, "bitbirch_branching_factor": 50,
            "bitbirch_tolerance": 0.8,
        },
        "flat_classes": list(FLAT_CLASSES),
        "class_order_digest": class_order_digest(list(FLAT_CLASSES)),
        "annotation_width": len(FLAT_CLASSES),
        "primary_class_rule": "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index",
        "fallback_contract": "positive strata only; fallback when any enabled fold relative error is strictly greater than 0.50; equality retains BitBirch; negative clusters remain whole",
        "ordering_contract": "primary-class-v2: clusters >3% of each molecule stratum are processed first in descending size with stable cluster-ID tiebreak; clusters <=3% are seed-permuted; greedy largest-deficit allocation; whole clusters",
        "subset_outcomes": {"negative": {
            "outcome": "bitbirch", "molecule_count": 3, "cluster_count": 3,
            "fold_counts": fold_molecules, "bitbirch_fold_counts": fold_molecules,
            "fold_relative_errors": {}, "local_seed": seed,
            "large_cluster_count": 0, "small_cluster_count": 3,
            "large_cluster_molecules": 0, "small_cluster_molecules": 3,
        }},
        "subset_counts": {"negative": {
            "molecules": 3, "spectra": 3, "fold_molecules": fold_molecules,
            "fold_spectra": fold_molecules,
        }},
        "totals": {"molecules": 3, "spectra": 3, "fold_molecules": fold_molecules, "fold_spectra": fold_molecules},
        "assignment_digest": assignment_digest(assignments),
    }
    published = publish(payload, split_dir)
    return split_dir, published


def _capture_provenance(version, split_dir, published):
    (version / "configs_used.json").write_text(json.dumps({
        "resolved_split_dir": str(split_dir),
        "split_manifest_schema": published["schema"],
        "split_publication_id": published["publication_id"],
        "split_manifest_id": published["manifest_id"],
        "split_assignment_digest": published["assignment_digest"],
    }))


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
    manifest = {"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": attempts}))

    with pytest.raises(ValueError, match="valid validation cell"):
        normalize(tmp_path)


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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
        "normalization": {"fbeta_beta": 1.0},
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"fbeta_beta": 1.0}, "attempts": {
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
        "normalization:\n"
        "  fbeta_beta: 1.0\n"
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
    split_dir, published = _authoritative_split(tmp_path)
    methods = ("mlp_from_scratch", "mlp_finetune_encoder", "mlp_on_head", "tabpfn_encoder", "xgboost_encoder")
    for seed in (0, 1, 2):
        for method in methods:
            version = tmp_path / f"seed_{seed}_{method}" / "version_0"; version.mkdir(parents=True)
            attempt = f"{seed}-{method}"; digest = f"digest-{attempt}"
            (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": attempt, "phase_digest": digest}))
            _capture_provenance(version, split_dir, published)
            rows = []
            for split in ("validation", "test"):
                for i in range(4): rows.append({"split": split, "base_inchikey": f"M{i}", "class": FLAT_CLASSES[0], "score": 0.9 if i % 2 == 0 else 0.1, "label": i % 2, "valid": True})
            pl.DataFrame(rows).write_parquet(version / "predictions.parquet")
            attempts[f"{seed}:{method}"] = {"status": "completed", "seed": seed, "phase": method, "artifact_profile": "xgboost", "attempt_id": attempt, "phase_digest": digest, "version_path": str(version)}
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": attempts, "normalization": {"threshold_strategy": "validation_fbeta", "fbeta_beta": 1.0, "molecule_pooling": "mean"}, "ensemble": {"members": ["xgboost_encoder", "tabpfn_encoder", "mlp_finetune_encoder", "mlp_on_head", "mlp_from_scratch"], "combination": "unweighted_mean", "allow_singletons": True, "tie_breakers": ["fewer_members", "configured_subset_order"], "selection": {"scope": "global", "split": "validation", "metric": "f1"}}}))
    normalize(tmp_path); metrics(tmp_path); summary(tmp_path)
    ensemble_dir = tmp_path / "analysis" / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    (ensemble_dir / "selection.json").write_text("stale")
    (ensemble_dir / "validation_summary.parquet").write_bytes(b"stale")
    ensemble(tmp_path)
    assert capsys.readouterr().out == ""
    global_summary = json.loads((ensemble_dir / "global_summary.json").read_text())
    assert sorted(path.name for path in ensemble_dir.iterdir()) == ["global_summary.json", "selection.json", "thresholds.json"]
    selection = json.loads((ensemble_dir / "selection.json").read_text())
    assert selection["selected_subset"]
    assert len(selection["thresholds"]) == 3
    assert selection["metric"] == "f1"
    assert selection["threshold_calibration"]["strategy"] == "validation_macro_f1"
    assert selection["threshold_calibration"]["beta"] == pytest.approx(1.0)
    assert selection["threshold_calibration"]["selection_metric"] == selection["metric"]
    assert "beta" not in selection["metric"]
    assert len(global_summary) == 62  # 31 configured subsets across validation and test
    expected_subsets = [row["subset"] for row in global_summary if row["split"] == "validation"]
    assert [option["subset"] for option in selection["options"]] == expected_subsets
    assert sum(option["selected"] for option in selection["options"]) == 1
    assert next(option for option in selection["options"] if option["selected"])["subset"] == selection["selected_subset"]
    for option in selection["options"]:
        for performance_key, split in (("selection", "validation"), ("test", "test")):
            summary_row = next(
                row for row in global_summary
                if row["subset"] == option["subset"] and row["split"] == split
            )
            assert option[performance_key]["split"] == split
            assert option[performance_key]["metric"] == "f1"
            for metric_key in (
                "precision_mean", "precision_std", "recall_mean", "recall_std",
                "f1_mean", "f1_std", "seed_count",
            ):
                assert option[performance_key][metric_key] == summary_row[metric_key]
    assert {row["split"] for row in global_summary} == {"validation", "test"}
    assert all("class" not in row for row in global_summary)
    assert all(row["seed_count"] == 3 for row in global_summary)
    assert all(row["precision_mean"] == pytest.approx(0.5) for row in global_summary)
    assert all(row["recall_mean"] == pytest.approx(1.0) for row in global_summary)
    assert all(row["f1_mean"] == pytest.approx(2 / 3) for row in global_summary)
    assert all(row["precision_std"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["recall_std"] == pytest.approx(0.0) for row in global_summary)
    assert all(row["f1_std"] == pytest.approx(0.0) for row in global_summary)
    assert global_summary[0]["subset"] == "xgboost_encoder"
    assert global_summary[0]["split"] == "validation"

def test_custom_configured_predictive_phase_is_normalized_and_ensembled(tmp_path):
    """A future phase name is governed by manifest configuration, not a name allowlist."""
    attempts = {}
    split_dir, published = _authoritative_split(tmp_path)
    members = ["mlp_from_scratch", "future_predictive_model"]
    for member in members:
        version = tmp_path / f"seed_0_{member}" / "version_0"
        version.mkdir(parents=True)
        attempt = f"0-{member}"
        digest = f"digest-{attempt}"
        (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": attempt, "phase_digest": digest}))
        _capture_provenance(version, split_dir, published)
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
        "normalization": {"fbeta_beta": 1.0},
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
    assert sorted(path.name for path in (tmp_path / "analysis" / "ensemble").glob("*.json")) == ["global_summary.json", "selection.json", "thresholds.json"]


def _write_minimal_ensemble_fixture(tmp_path, rows, members, seeds=(0,)):
    for seed in seeds:
        frame = pl.DataFrame([row for row in rows if row["seed"] == seed])
        directory = tmp_path / "analysis" / "normalized" / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(directory / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": list(seeds),
        "normalization": {"fbeta_beta": 1.0},
        "ensemble": {
            "members": list(members), "allow_singletons": True,
            "tie_breakers": ["configured_subset_order"],
            "selection": {"split": "validation", "metric": "f1"},
        },
    }))


def test_ensemble_selection_uses_validation_even_when_test_winner_differs(tmp_path):
    rows = []
    scores = {
        "validation": {
            "first": (0.9, 0.1),
            "second": (0.1, 1.0),
        },
        "test": {
            "first": (0.2, 0.1),
            "second": (0.9, 0.1),
        },
    }
    for split, member_scores in scores.items():
        for method, values in member_scores.items():
            rows.extend(
                {
                    "seed": 0,
                    "method": method,
                    "split": split,
                    "base_inchikey": molecule,
                    "class": "A",
                    "score": score,
                    "label": label,
                    "valid": True,
                    "prediction": score >= 0.5,
                }
                for molecule, score, label in zip(("positive", "negative"), values, (1, 0))
            )
    _write_minimal_ensemble_fixture(tmp_path, rows, ("first", "second"))

    ensemble(tmp_path)
    payload = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())
    options = {option["subset"]: option for option in payload["options"]}

    assert payload["selected_subset"] == "first"
    assert options["first"]["selection"]["f1_mean"] > options["second"]["selection"]["f1_mean"]
    assert options["first"]["test"]["f1_mean"] is None
    assert options["second"]["test"]["f1_mean"] == pytest.approx(2 / 3)
    assert options["first"]["test"]["split"] == "test"


def test_ensemble_reports_null_test_for_validation_only_inputs(tmp_path):
    rows = [
        {
            "seed": 0,
            "method": method,
            "split": "validation",
            "base_inchikey": molecule,
            "class": "A",
            "score": score,
            "label": label,
            "valid": True,
            "prediction": score >= 0.5,
        }
        for method, scores in (("first", (0.9, 0.1)), ("second", (0.1, 0.9)))
        for molecule, score, label in zip(("positive", "negative"), scores, (1, 0))
    ]
    _write_minimal_ensemble_fixture(tmp_path, rows, ("first", "second"))

    ensemble(tmp_path)
    ensemble_dir = tmp_path / "analysis" / "ensemble"
    payload = json.loads((ensemble_dir / "selection.json").read_text())
    global_summary = json.loads((ensemble_dir / "global_summary.json").read_text())

    assert {row["split"] for row in global_summary} == {"validation"}
    assert payload["options"]
    assert all(option["test"] is None for option in payload["options"])


def test_ensemble_fits_isolated_threshold_per_seed_and_ignores_test_labels(tmp_path):
    rows = []
    for seed, scores in ((0, (0.9, 0.8)), (1, (0.2, 0.1))):
        rows.extend(
            {"seed": seed, "method": "model", "split": split, "base_inchikey": molecule,
             "class": "A", "score": score, "label": label if split == "validation" else 1 - label,
             "valid": True, "prediction": score >= 0.5}
            for split in ("validation", "test")
            for molecule, score, label in zip(("positive", "negative"), scores, (1, 0))
        )
    _write_minimal_ensemble_fixture(tmp_path, rows, ("model",), seeds=(0, 1))
    ensemble(tmp_path)
    payload = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())
    thresholds = {record["seed"]: record["threshold"] for record in payload["thresholds"]}
    assert thresholds == {0: 0.9, 1: 0.2}


def test_ensemble_averages_member_scores_before_threshold_fit(tmp_path):
    rows = []
    for method, scores in (("first", (0.9, 0.1)), ("second", (0.1, 0.1))):
        rows.extend(
            {"seed": 0, "method": method, "split": split, "base_inchikey": molecule,
             "class": "A", "score": score, "label": label, "valid": True,
             "prediction": score >= 0.5}
            for split in ("validation", "test")
            for molecule, score, label in zip(("positive", "negative"), scores, (1, 0))
        )
    _write_minimal_ensemble_fixture(tmp_path, rows, ("first", "second"))
    ensemble(tmp_path)
    payload = json.loads((tmp_path / "analysis" / "ensemble" / "thresholds.json").read_text())
    singleton = next(record for record in payload["records"] if record["subset"] == "first+second")
    assert singleton["threshold"] == 0.5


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
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_model" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "normalization": {"fbeta_beta": 1.0}, "attempts": {
        "0:model": {"status": "completed", "seed": 0, "phase": "model", "artifact_profile": "xgboost",
                     "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version)}
    }}))

    metrics(tmp_path)
    global_metrics = pl.read_parquet(tmp_path / "analysis" / "metrics" / "global_metrics.parquet")
    assert "f1" in global_metrics.columns
    assert "macro_f1" not in global_metrics.columns
    assert global_metrics.item(0, "f1") == pytest.approx(0.8)
    metadata = json.loads((tmp_path / "analysis" / "metrics" / "metadata.json").read_text())
    assert metadata["zero_denominator"] == {
        "precision_or_recall": "null when its denominator is zero",
        "f1_when_both_rates_defined_zero": 0.0,
        "f1_when_either_rate_undefined": None,
    }


def test_metrics_uses_validated_split_annotations_for_multilabel_population(tmp_path):
    attempts = {}
    split_dir, published = _authoritative_split(tmp_path)
    normalized = tmp_path / "analysis" / "normalized"
    for seed, molecules in ((0, [("A1", FLAT_CLASSES[0]), ("B1", FLAT_CLASSES[1])]), (1, [("A2", FLAT_CLASSES[0])])):
        version = tmp_path / f"seed_{seed}_model" / "version_0"
        version.mkdir(parents=True)
        attempt_id, digest = f"attempt-{seed}", f"digest-{seed}"
        (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": attempt_id, "phase_digest": digest}))
        _capture_provenance(version, split_dir, published)
        (version / "predictions.parquet").write_bytes(b"placeholder")
        attempts[f"{seed}:model"] = {
            "status": "completed", "seed": seed, "phase": "model", "artifact_profile": "xgboost",
            "attempt_id": attempt_id, "phase_digest": digest, "version_path": str(version),
        }
        seed_dir = normalized / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        pl.DataFrame([
            {"seed": seed, "method": "model", "split": "validation", "base_inchikey": molecule,
             "class": class_name, "score": 0.9, "label": 1, "valid": True, "prediction": True}
            for molecule, class_name in molecules
        ]).write_parquet(seed_dir / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": attempts, "seeds": [0, 1], "normalization": {"fbeta_beta": 1.0}}))

    metrics(tmp_path)

    sizes = pl.read_parquet(tmp_path / "analysis/metrics/class_sizes.parquet")
    assert sizes.filter(pl.col("class") == FLAT_CLASSES[0]).item(0, "class_size") == 3
    assert sizes.filter(pl.col("class") == FLAT_CLASSES[1]).item(0, "class_size") == 3


def test_metrics_rejects_tampered_captured_split_manifest(tmp_path):
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_model" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    pl.DataFrame([{"seed": 0, "method": "model", "split": "validation", "base_inchikey": "M1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True, "prediction": True}]).write_parquet(normalized / "predictions.parquet")
    tampered = json.loads((split_dir / "split_manifest.json").read_text())
    tampered["manifest_id"] = "tampered"
    (split_dir / "split_manifest.json").write_text(json.dumps(tampered))
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "normalization": {"fbeta_beta": 1.0}, "attempts": {
        "0:model": {"status": "completed", "seed": 0, "phase": "model", "artifact_profile": "xgboost", "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version)}
    }}))

    with pytest.raises(ValueError, match="file may be tampered"):
        metrics(tmp_path)


def test_metrics_and_summary_publish_class_size_f1_analysis(tmp_path):
    rows = []
    for seed in (0, 1):
        for method in ("model_a", "model_b"):
            for split in ("validation", "test"):
                # A and C intentionally have equal size; their plotted scores
                # must therefore collapse into one size point.
                rows.extend([
                    {"seed": seed, "method": method, "split": split, "base_inchikey": "A1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True, "prediction": True},
                    {"seed": seed, "method": method, "split": split, "base_inchikey": "A2", "class": FLAT_CLASSES[0], "score": 0.9 if seed == 0 else 0.1, "label": 1, "valid": True, "prediction": seed == 0},
                    {"seed": seed, "method": method, "split": split, "base_inchikey": "C1", "class": FLAT_CLASSES[1], "score": 0.9, "label": 1, "valid": True, "prediction": True},
                    {"seed": seed, "method": method, "split": split, "base_inchikey": "C2", "class": FLAT_CLASSES[1], "score": 0.9 if seed == 0 else 0.1, "label": 1, "valid": True, "prediction": seed == 0},
                    {"seed": seed, "method": method, "split": split, "base_inchikey": "B1", "class": FLAT_CLASSES[2], "score": 0.9, "label": 1, "valid": True, "prediction": True},
                ])
    normalized = tmp_path / "analysis" / "normalized"
    split_dir, published = _authoritative_split(tmp_path)
    attempts = {}
    for seed in (0, 1):
        version = tmp_path / f"seed_{seed}_model_a" / "version_0"
        version.mkdir(parents=True)
        _capture_provenance(version, split_dir, published)
        attempts[f"{seed}:model_a"] = {"status": "completed", "seed": seed, "phase": "model_a", "artifact_profile": "xgboost", "attempt_id": f"attempt-{seed}", "phase_digest": f"digest-{seed}", "version_path": str(version)}
        normalized_seed = normalized / f"seed_{seed}"
        normalized_seed.mkdir(parents=True)
        pl.DataFrame([row for row in rows if row["seed"] == seed]).write_parquet(normalized_seed / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0, 1], "normalization": {"fbeta_beta": 1.0}, "attempts": attempts}))

    metrics(tmp_path)
    summary(tmp_path)

    sizes = pl.read_parquet(tmp_path / "analysis/metrics/class_sizes.parquet")
    assert sizes.filter(pl.col("class").is_in(FLAT_CLASSES[:3])).sort("class").to_dicts() == [
        {"class": FLAT_CLASSES[2], "class_size": 0},
        {"class": FLAT_CLASSES[1], "class_size": 3},
        {"class": FLAT_CLASSES[0], "class_size": 3},
    ]
    plot_source = pl.read_parquet(tmp_path / "analysis/summary/class_size_f1_plot_source.parquet")
    assert plot_source.filter((pl.col("method") == "model_a") & (pl.col("split") == "validation") & (pl.col("class_size") == 3)).select("class_count").item() == 2
    correlations = pl.read_parquet(tmp_path / "analysis/summary/class_size_f1_correlations.parquet")
    assert correlations.height == 4
    assert {"log_class_size_class_count", "log_class_size_pearson", "log_class_size_spearman"} <= set(correlations.columns)
    assert correlations.select("log_class_size_class_count").to_series().unique().to_list() == [2]
    report = (tmp_path / "analysis/summary/class_size_f1_report.md").read_text()
    assert "Raw classes used" in report
    assert "Log-size classes used" in report
    assert (tmp_path / "analysis/summary/class_size_f1_report.md").is_file()
    assert (tmp_path / "analysis/summary/class_size_f1.png").is_file()


def test_class_size_report_uses_prediction_class_alias_for_f1(tmp_path):
    alias = "benzodiazepine_1_4"
    canonical = "benzodiazepine_1,4"
    per_class = pl.DataFrame([{
        "method": "model",
        "split": "validation",
        "class": alias,
        "precision_mean": 0.75,
        "precision_std": 0.1,
        "recall_mean": 0.8,
        "recall_std": 0.1,
        "f1_mean": 0.77,
        "f1_std": 0.05,
        "seed_count": 2,
    }])
    output = tmp_path / "summary"
    _class_size_analysis(output, pl.DataFrame({"class": [canonical], "class_size": [12]}), per_class)

    report = (output / "class_size_f1_report.md").read_text()
    assert f"| {alias} | 12 |" in report
    assert "0.77 ± 0.05" in report
    artifact = pl.read_parquet(output / "class_size_f1_summary.parquet")
    assert artifact.select("class").to_series().to_list() == [alias]
    assert artifact.item(0, "class_size") == 12


def test_class_size_correlations_report_raw_and_log_sizes_with_parity(tmp_path):
    output = tmp_path / "summary"
    classes = ["zero", "one", "ten", "hundred"]
    _class_size_analysis(
        output,
        pl.DataFrame({"class": classes, "class_size": [0, 1, 10, 100]}),
        pl.DataFrame([
            {
                "method": "model",
                "split": "validation",
                "class": class_name,
                "precision_mean": 0.5,
                "precision_std": None,
                "recall_mean": 0.5,
                "recall_std": None,
                "f1_mean": f1,
                "f1_std": None,
                "seed_count": 1,
            }
            for class_name, f1 in zip(classes, [0.1, 0.2, 0.5, 0.9])
        ]),
    )

    parquet = pl.read_parquet(output / "class_size_f1_correlations.parquet").to_dicts()
    json_rows = json.loads((output / "class_size_f1_correlations.json").read_text())
    assert parquet == json_rows
    row = parquet[0]
    assert row["class_count"] == 4
    assert row["log_class_size_class_count"] == 3
    for field in ("pearson", "spearman", "log_class_size_pearson", "log_class_size_spearman"):
        assert row[field] is not None
        assert math.isfinite(row[field])
    report = (output / "class_size_f1_report.md").read_text()
    assert "| Split | Model | Raw classes used | Raw Pearson | Raw Spearman | Log-size classes used | Log-size Pearson | Log-size Spearman |" in report


def test_reverse_provenance_rejects_current_manifest_with_different_identity(tmp_path):
    (tmp_path / "captured").mkdir()
    (tmp_path / "current").mkdir()
    captured_dir, captured = _authoritative_split(tmp_path / "captured", seed=0)
    current_dir, _current = _authoritative_split(tmp_path / "current", seed=0)
    version = tmp_path / "seed_0_reverse_ablation_mlp" / "version_0"
    version.mkdir(parents=True)
    (version / "reverse_ablation_provenance.json").write_text(json.dumps({
        "annotation_paths": [str(current_dir)],
        "split_manifest": captured,
    }))
    record = {"version_path": str(version)}

    with pytest.raises(ValueError, match="training-time split identity"):
        _validated_split_provenance(tmp_path, record)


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
    pl.DataFrame({"class": ["A", "B"], "class_size": [2, 1]}).write_parquet(metrics_dir / "class_sizes.parquet")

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


def test_summary_pairwise_f1_differences_match_seeds_and_render_singleton_sd(tmp_path):
    metrics_dir = tmp_path / "analysis" / "metrics"
    metrics_dir.mkdir(parents=True)
    pl.DataFrame([
        {"seed": 0, "method": "model_a", "split": "validation", "precision": 0.8, "recall": 0.8, "f1": 0.8},
        {"seed": 1, "method": "model_a", "split": "validation", "precision": 0.6, "recall": 0.6, "f1": 0.6},
        {"seed": 0, "method": "model_b", "split": "validation", "precision": 0.5, "recall": 0.5, "f1": 0.5},
        {"seed": 1, "method": "model_b", "split": "validation", "precision": 0.2, "recall": 0.2, "f1": 0.2},
        {"seed": 0, "method": "model_a", "split": "test", "precision": 0.7, "recall": 0.7, "f1": 0.7},
        {"seed": 1, "method": "model_a", "split": "test", "precision": None, "recall": None, "f1": None},
        {"seed": 0, "method": "model_b", "split": "test", "precision": 0.1, "recall": 0.1, "f1": 0.1},
        {"seed": 1, "method": "model_b", "split": "test", "precision": 0.3, "recall": 0.3, "f1": 0.3},
    ]).write_parquet(metrics_dir / "global_metrics.parquet")
    pl.DataFrame([
        {"seed": 0, "method": "model_a", "split": "validation", "class": "A", "precision": 0.8, "recall": 0.8, "f1": 0.8},
    ]).write_parquet(metrics_dir / "per_class_metrics.parquet")
    pl.DataFrame({"class": ["A"], "class_size": [1]}).write_parquet(metrics_dir / "class_sizes.parquet")

    output = tmp_path / "summary"
    summary(tmp_path, output)

    report = (output / "pairwise_f1_differences.txt").read_text()
    assert report.isascii()
    assert "delta = F1(method_a) - F1(method_b)" in report
    assert "method_a_wins" in report
    assert "method_b_wins" in report
    assert "ties" in report
    validation = next(line for line in report.splitlines() if line.startswith("validation |"))
    assert "0.35" in validation
    assert "0.0707107" in validation
    assert validation.rstrip().endswith("2")
    test = next(line for line in report.splitlines() if line.startswith("test       |"))
    assert "0.6" in test
    assert "NA" in test
    assert test.rstrip().endswith("1")


def test_pairwise_f1_report_counts_oriented_wins_losses_and_ties():
    metrics = pl.DataFrame([
        {"seed": 0, "method": "model_a", "split": "validation", "f1": 0.8},
        {"seed": 0, "method": "model_b", "split": "validation", "f1": 0.5},
        {"seed": 1, "method": "model_a", "split": "validation", "f1": 0.4},
        {"seed": 1, "method": "model_b", "split": "validation", "f1": 0.6},
        {"seed": 2, "method": "model_a", "split": "validation", "f1": 0.7},
        {"seed": 2, "method": "model_b", "split": "validation", "f1": 0.7},
        # Null F1 values do not participate in the matched paired counts.
        {"seed": 3, "method": "model_a", "split": "validation", "f1": None},
        {"seed": 3, "method": "model_b", "split": "validation", "f1": 0.9},
    ])

    report = _pairwise_f1_report(metrics)
    assert report.isascii()
    lines = report.splitlines()
    header = next(line for line in lines if line.startswith("split"))
    values = next(line for line in lines if line.startswith("validation"))
    row = dict(zip(header.split(" | "), values.split(" | ")))

    assert row["method_a_wins"].strip() == "1"
    assert row["method_b_wins"].strip() == "1"
    assert row["ties"].strip() == "1"
    assert row["seed_count"].strip() == "3"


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
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_strong_first_class" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    configured.write_parquet(version / "predictions.parquet")
    balanced_version = tmp_path / "seed_0_balanced" / "version_0"
    balanced_version.mkdir(parents=True)
    _capture_provenance(balanced_version, split_dir, published)
    (balanced_version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt-balanced", "phase_digest": "digest-balanced"}))
    configured.write_parquet(balanced_version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "seeds": [0],
                "normalization": {"fbeta_beta": 1.0},
                "attempts": {
                    "0:strong_first_class": {"status": "completed", "seed": 0, "phase": "strong_first_class", "artifact_profile": "xgboost", "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version)},
                    "0:balanced": {"status": "completed", "seed": 0, "phase": "balanced", "artifact_profile": "xgboost", "attempt_id": "attempt-balanced", "phase_digest": "digest-balanced", "version_path": str(balanced_version)},
                },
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
    assert first_member["f1_mean"] == pytest.approx(1.0)
    assert first_member["f1_std"] is None
    assert sorted(path.name for path in (tmp_path / "analysis" / "ensemble").glob("*.json")) == ["global_summary.json", "selection.json", "thresholds.json"]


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
                "normalization": {"fbeta_beta": 1.0},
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
