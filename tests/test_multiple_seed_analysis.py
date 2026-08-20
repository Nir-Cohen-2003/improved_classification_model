import json
import math
import shutil
import warnings
from pathlib import Path

import polars as pl
import pytest

import src.analysis.multiple_seeds as multiple_seeds
from src.analysis.multiple_seeds import (
    _analysis_event,
    _canonicalize,
    _class_size_analysis,
    _normalization_records,
    analyze,
    collect_sources,
    _pairwise_f1_report,
    _pairwise_metric_report,
    _rates,
    _ensemble_from_root,
    _validated_split_provenance,
    metrics,
    normalize,
    summary,
    ensemble,
)
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import assignment_digest, class_order_digest, publish
from src.training.trainer import _write_tabpfn_manifest


def _write_normalized_ensemble_fixture(root, methods=("a/m1", "a/m2")):
    for seed in (0, 1):
        seed_dir = root / "analysis" / "normalized" / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        rows = []
        for split in ("validation", "test"):
            for molecule, label in (("positive", 1), ("negative", 0)):
                for index, method in enumerate(methods):
                    if split == "validation":
                        score = ((0.9, 0.1), (0.6, 0.4))[seed][index] if label else ((0.8, 0.2), (0.7, 0.3))[seed][index]
                    else:
                        score = ((0.2, 0.8), (0.3, 0.7))[seed][index] if label else ((0.1, 0.9), (0.4, 0.6))[seed][index]
                    rows.append({"seed": seed, "method": method, "split": split, "base_inchikey": molecule,
                                 "class": "A", "score": score, "label": label, "valid": True,
                                 "prediction": score >= 0.5})
        pl.DataFrame(rows).write_parquet(seed_dir / "predictions.parquet")
    (root / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0, 1],
        "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "ensemble": {"members": list(methods), "allow_singletons": True,
                      "tie_breakers": ["configured_subset_order"],
                      "selection": {"scope": "global", "split": "validation", "metric": "pr_auc", "direction": "maximize"}},
    }))


def test_pr_auc_selection_can_differ_from_f1_selection(tmp_path):
    methods = ("a/m1", "a/m2", "a/m3")
    scores = {
        0: {
            "a/m1": [0.4749, 0.2684, 0.7405, 0.1247, 0.8672, 0.0076],
            "a/m2": [0.6903, 0.5583, 0.6986, 0.0985, 0.7804, 0.1669],
            "a/m3": [0.1422, 0.5874, 0.7449, 0.9997, 0.3136, 0.2516],
        },
        1: {
            "a/m1": [0.0772, 0.2204, 0.7315, 0.7034, 0.1942, 0.7699],
            "a/m2": [0.8594, 0.8420, 0.8941, 0.3313, 0.2490, 0.0406],
            "a/m3": [0.2023, 0.1182, 0.8878, 0.6380, 0.2895, 0.6827],
        },
    }
    labels = [1, 1, 1, 0, 0, 0]
    for seed in (0, 1):
        rows = []
        for method in methods:
            for split in ("validation", "test"):
                rows.extend({
                    "seed": seed, "method": method, "split": split,
                    "base_inchikey": f"M_{split}_{index}_{seed}", "class": "A",
                    "score": score, "label": labels[index], "valid": True,
                    "prediction": score >= 0.5,
                } for index, score in enumerate(scores[seed][method]))
        seed_dir = tmp_path / "analysis" / "normalized" / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(seed_dir / "predictions.parquet")
    manifest = {
        "seeds": [0, 1], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "ensemble": {"members": list(methods), "allow_singletons": True, "tie_breakers": ["configured_subset_order"], "selection": {"scope": "global", "split": "validation", "metric": "pr_auc", "direction": "maximize"}},
    }
    manifest_path = tmp_path / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    _ensemble_from_root(tmp_path)
    pr_auc_selected = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())["selected_subset"]
    manifest["ensemble"]["selection"]["metric"] = "f1"
    manifest_path.write_text(json.dumps(manifest))
    _ensemble_from_root(tmp_path)
    f1_selected = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())["selected_subset"]
    assert pr_auc_selected == "a/m2+a/m3"
    assert f1_selected == "a/m2"


def test_ensemble_selection_metric_and_test_ranking_are_published(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    for seed in (0, 1):
        path = tmp_path / "analysis" / "normalized" / f"seed_{seed}" / "predictions.parquet"
        frame = pl.read_parquet(path).with_columns(
            pl.when((pl.col("split") == "test") & (pl.col("method") == "a/m1"))
            .then(pl.lit(0.1))
            .when((pl.col("split") == "test") & (pl.col("method") == "a/m2"))
            .then(pl.when(pl.col("label") == 1).then(pl.lit(0.99)).otherwise(pl.lit(0.01)))
            .otherwise(pl.col("score")).alias("score")
        )
        frame.write_parquet(path)
    _ensemble_from_root(tmp_path)
    selection = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())
    assert selection["metric"] == "pr_auc"
    assert selection["ranking"] == {"split": "test", "metric": "pr_auc", "semantics": "post-hoc presentation only; no test values affect subset selection", "sample_sd": "ddof=1"}
    assert [option["rank"] for option in selection["options"]] == [1, 2, 3]
    assert selection["selected_subset"] == "a/m1"
    assert selection["options"][0]["subset"] == "a/m2"
    assert all("test_metric_mean" in option and "test_metric_sd" in option and "test_seed_count" in option for option in selection["options"])
    assert selection["options"][0]["test_seed_count"] == 2


def test_ensemble_metric_specific_seed_count_excludes_null_pr_auc(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    validation = tmp_path / "analysis" / "normalized" / "seed_1" / "predictions.parquet"
    frame = pl.read_parquet(validation).with_columns(
        pl.when(pl.col("split") == "validation").then(pl.lit(0)).otherwise(pl.col("label")).alias("label")
    )
    frame.write_parquet(validation)
    _ensemble_from_root(tmp_path)
    selection = json.loads((tmp_path / "analysis" / "ensemble" / "selection.json").read_text())
    selected = selection["selection_summary"]
    assert selected["pr_auc_seed_count"] == 1
    assert selected["seed_count"] == 1
    assert selection["selected_test_seed_count"] == 2


def test_named_model_sets_publish_paired_reports_and_delta_sd(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text())
    manifest["ensemble"]["model_sets"] = [
        {"name": "ensemble", "members": [{"subdir": "a", "model": "m1"}, {"subdir": "a", "model": "m2"}]},
        {"name": "singleton", "members": [{"subdir": "a", "model": "m1"}]},
    ]
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))
    _ensemble_from_root(tmp_path)
    output = tmp_path / "analysis" / "ensemble"
    assert (output / "per_seed_summary.parquet").is_file()
    report = (output / "pairwise_f1_differences.txt").read_text()
    assert "delta = F1(method_a) - F1(method_b)" in report
    assert "ensemble" in report and "singleton" in report and "seed_count" in report
    selection = json.loads((output / "selection.json").read_text())
    assert {item["name"] for item in selection["model_sets"]} == {"ensemble", "singleton"}
    assert "validation | ensemble | singleton" in report
    assert all(item["thresholds"] for item in selection["model_sets"])
    assert (output / "pairwise_pr_auc_differences.txt").is_file()
    assert any(json.loads(line)["event"] == "analysis_publication" for line in (tmp_path / "journal.jsonl").read_text().splitlines())
    rows = pl.read_parquet(output / "per_seed_summary.parquet")
    assert set(rows["method"].unique()) == {"ensemble", "singleton"}
    delta = rows.filter(pl.col("split") == "test").group_by("method").agg(pl.col("f1").mean()).sort("method")
    assert delta.height == 2


def test_model_sets_require_at_least_two_named_nonempty_sets(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text())
    manifest["ensemble"]["model_sets"] = [{"name": "only", "members": [{"subdir": "a", "model": "m1"}]}]
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="at least two"):
        _ensemble_from_root(tmp_path)


def test_named_model_sets_support_more_than_two_overlapping_pairs(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text())
    manifest["ensemble"]["model_sets"] = [
        {"name": "m1_m2", "members": [{"subdir": "a", "model": "m1"}, {"subdir": "a", "model": "m2"}]},
        {"name": "m1", "members": [{"subdir": "a", "model": "m1"}]},
        {"name": "m2", "members": [{"subdir": "a", "model": "m2"}]},
    ]
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))
    _ensemble_from_root(tmp_path)
    report = (tmp_path / "analysis" / "ensemble" / "pairwise_pr_auc_differences.txt").read_text()
    assert report.count("validation") == 3
    data_rows = [line for line in report.splitlines() if line.startswith(("validation", "test"))]
    assert len(data_rows) == 6
    assert sum("m1_m2" in line for line in data_rows) == 4


def test_allowed_member_sets_select_validation_subset_and_publish_report(tmp_path):
    _write_normalized_ensemble_fixture(tmp_path)
    manifest = json.loads((tmp_path / "experiment_manifest.json").read_text())
    manifest["ensemble"].update({
        "allow_singletons": False,
        "model_sets_mode": "allowed_members",
        "model_sets": [
            {"name": "wide", "members": [{"subdir": "a", "model": "m1"}, {"subdir": "a", "model": "m2"}]},
            {"name": "singleton", "members": [{"subdir": "a", "model": "m1"}]},
        ],
    })
    (tmp_path / "experiment_manifest.json").write_text(json.dumps(manifest))
    _ensemble_from_root(tmp_path)
    output = tmp_path / "analysis" / "ensemble"
    summaries = json.loads((output / "model_sets_summary.json").read_text())
    wide = next(item for item in summaries if item["name"] == "wide")
    assert wide["allowed_members"] == ["a/m1", "a/m2"]
    assert wide["selected_subset"] == ["a/m1"]
    assert wide["selection"]["split"] == "validation"
    assert wide["test"]["split"] == "test"
    assert "Test metrics are reported post hoc" in (output / "model_set_selection.md").read_text()
    rows = pl.read_parquet(output / "per_seed_summary.parquet")
    assert set(rows["method"].unique()) == {"wide", "singleton"}
    pairwise = (output / "pairwise_pr_auc_differences.txt").read_text()
    data_rows = [line for line in pairwise.splitlines() if line.startswith(("validation", "test"))]
    assert len(data_rows) == 2 and all("wide" in line and "singleton" in line for line in data_rows)


def test_collect_sources_accepts_explicit_aggregate_root_sentinel(tmp_path, monkeypatch):
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "attempts": {}}))
    version = tmp_path / "version"
    version.mkdir()

    def fake_read(source, name, manifest_path, *, qualify_phase, skip_invalid_records=False):
        assert source == tmp_path.resolve()
        assert name == "."
        assert qualify_phase is False
        return {
            "name": name, "root": source, "manifest": {"seeds": [0]},
            "manifest_path": manifest_path, "records": [{"seed": 0, "phase": "model", "version_path": str(version)}],
            "seeds": (0,), "normalization": {}, "skipped": [],
        }

    monkeypatch.setattr(multiple_seeds, "_read_manifest_source", fake_read)
    collection = collect_sources(tmp_path, ["."])
    assert collection["sources"][0]["name"] == "."
    assert collection["attempts"]["0:model"]["phase"] == "model"


def test_collect_sources_root_selection_ignores_unselected_unfinished_model(tmp_path):
    good_source = _write_source_run(tmp_path, "source", model="good")
    child_manifest = json.loads((good_source / "experiment_manifest.json").read_text())
    good_record = child_manifest["attempts"]["0:good"]
    broken_version = tmp_path / "unfinished" / "version_0"
    broken_version.mkdir(parents=True)
    broken_record = dict(good_record)
    broken_record.update({"phase": "unfinished", "version_path": str(broken_version)})
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0],
        "phase_order": ["good", "unfinished"],
        "normalization": child_manifest["normalization"],
        "attempts": {"0:good": good_record, "0:unfinished": broken_record},
    }))

    selected = collect_sources(
        tmp_path,
        ["."],
        selected_pairs=[(".", "good")],
    )
    assert set(selected["attempts"]) == {"0:good"}

    with pytest.raises(ValueError, match=r"unreadable attempt marker.*unfinished"):
        collect_sources(
            tmp_path,
            ["."],
            selected_pairs=[(".", "unfinished")],
        )


def test_collect_sources_rejects_analysis_only_aggregate_root_sentinel(tmp_path):
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "analysis_only": True,
        "metadata": {"source_manifest": str(tmp_path / "experiment_manifest.json")},
        "seeds": [0], "attempts": {},
    }))
    with pytest.raises(ValueError, match="analysis-only"):
        collect_sources(tmp_path, ["."])


def test_collect_sources_rejects_analysis_only_root_linked_to_another_aggregate(tmp_path):
    other_root = tmp_path / "other_aggregate"
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "analysis_only": True,
        "metadata": {
            "analysis_only": True,
            "source_manifest": str(other_root / "experiment_manifest.json"),
        },
        "seeds": [0], "attempts": {},
    }))
    with pytest.raises(ValueError, match=r"analysis-only.*analysis_only=true"):
        collect_sources(tmp_path, ["."])


def test_ensemble_root_sentinel_requires_exact_phase_identity():
    assert not multiple_seeds._ensemble_record_matches(
        {"phase": "other/model"}, (".", "model")
    )
    assert multiple_seeds._ensemble_record_matches(
        {"phase": "model"}, (".", "model")
    )


def test_ensemble_global_summary_retains_pr_auc_aggregation(tmp_path):
    for seed, scores in ((0, (0.9, 0.1)), (1, (0.2, 0.8))):
        seed_dir = tmp_path / "analysis" / "normalized" / f"seed_{seed}"
        seed_dir.mkdir(parents=True)
        pl.DataFrame([
            {"seed": seed, "method": "model", "split": split,
             "base_inchikey": molecule, "class": "A", "score": score,
             "label": label, "valid": True, "prediction": score >= 0.5}
            for split in ("validation", "test")
            for molecule, score, label in zip(("positive", "negative"), scores, (1, 0))
        ]).write_parquet(seed_dir / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0, 1],
        "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "ensemble": {"members": ["model"], "allow_singletons": True,
                      "tie_breakers": ["configured_subset_order"],
                      "selection": {"scope": "global", "split": "validation", "metric": "f1", "direction": "maximize"}},
    }))

    _ensemble_from_root(tmp_path)
    summary = json.loads((tmp_path / "analysis" / "ensemble" / "global_summary.json").read_text())

    assert all(row["pr_auc_mean"] == pytest.approx(0.75) for row in summary)
    assert all(row["pr_auc_std"] == pytest.approx(2**-0.5 / 2) for row in summary)
    assert all("pr_auc_mean" in row and "pr_auc_std" in row for row in summary)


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
    split_dir.mkdir(parents=True, exist_ok=True)
    existing_manifest = split_dir / "split_manifest.json"
    if existing_manifest.is_file():
        return split_dir, json.loads(existing_manifest.read_text())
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


def _write_source_run(root, name, model="model", seed=0, splits=("validation",)):
    source = root / name
    version = source / f"seed_{seed}_{model}" / "version_0"
    version.mkdir(parents=True)
    (version / "experiment_attempt.json").write_text(json.dumps({
        "attempt_id": f"{name}-{model}", "phase": model, "seed": seed,
        "phase_digest": f"digest-{name}-{model}",
    }))
    split_dir, published = _authoritative_split(root / name)
    _capture_provenance(version, split_dir, published)
    pl.DataFrame([{"split": split, "base_inchikey": f"M_{split}", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True} for split in splits]).write_parquet(version / "predictions.parquet")
    manifest = {"seeds": [seed], "phase_order": [model], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {f"{seed}:{model}": {"status": "completed", "seed": seed, "phase": model, "artifact_profile": "xgboost", "attempt_id": f"{name}-{model}", "phase_digest": f"digest-{name}-{model}", "version_path": str(version)}}}
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))
    return source


def _write_direct_seed_attempt(root, *, seed=0, phase="direct_model", completed=True, journal=True, attempt_id=None, marker_updates=None, end_updates=None, normalization=None, include_normalization=True):
    source = root / f"seed_{seed}_{phase}"
    version = source / "version_0"
    version.mkdir(parents=True)
    attempt_id = attempt_id or f"attempt-{seed}-{phase}"
    digest = f"digest-{seed}-{phase}"
    marker = {
        "attempt_id": attempt_id, "phase": phase, "seed": seed,
        "phase_digest": digest,
    }
    marker.update(marker_updates or {})
    (version / "experiment_attempt.json").write_text(json.dumps(marker))
    split_dir, published = _authoritative_split(root)
    _capture_provenance(version, split_dir, published)
    pl.DataFrame([
        {"split": split, "base_inchikey": f"M_{split}", "class": FLAT_CLASSES[0], "score": 0.9,
         "label": 1, "valid": True}
        for split in ("train", "val", "test")
    ]).write_parquet(version / "predictions.parquet")
    (version / "configs_used.json").write_text(json.dumps({
        "resolved_split_dir": str(split_dir),
        "split_manifest_schema": published["schema"],
        "split_publication_id": published["publication_id"],
        "split_manifest_id": published["manifest_id"],
        "split_assignment_digest": published["assignment_digest"],
        "model_config": {"classifier": {"classifier_type": "xgboost"}},
        "training_config": {"random_seed": seed, "threshold_strategy": "validation_fbeta", "fbeta_beta": 1.0},
    }))
    if journal:
        start = {
            "event": "phase_start", "status": "running", "attempt_id": attempt_id,
            "seed": seed, "phase": phase, "phase_digest": digest,
            "artifact_profile": "xgboost",
        }
        if include_normalization:
            start["normalization"] = normalization or {
                "threshold_strategy": "validation_fbeta", "threshold_scope": "global",
                "molecule_pooling": "mean", "fbeta_beta": 1.0,
            }
        events = [start]
        if completed:
            end = {
                "event": "phase_end", "status": "completed", "attempt_id": attempt_id,
                "seed": seed, "phase": phase, "version_path": str(version.resolve()),
            }
            end.update(end_updates or {})
            events.append(end)
        with (root / "journal.jsonl").open("a") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")
    return source, version


def test_collect_sources_discovers_journal_attested_direct_seed_attempt(tmp_path):
    _write_direct_seed_attempt(tmp_path)
    collection = collect_sources(tmp_path)
    assert set(collection["attempts"]) == {"0:direct_model"}
    assert collection["attempts"]["0:direct_model"]["phase"] == "direct_model"


def test_direct_source_propagates_root_normalization_policy_and_analyzes_end_to_end(tmp_path):
    root = tmp_path / "logs" / "multiple_seeds"
    root.mkdir(parents=True)
    _, version = _write_direct_seed_attempt(root, include_normalization=False)
    policy = {
        "threshold_strategy": "validation_fbeta", "threshold_scope": "global",
        "molecule_pooling": "mean", "fbeta_beta": 1.0,
    }
    (root / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0], "normalization": policy, "attempts": {},
    }))

    collection = collect_sources(root)
    assert collection["attempts"]["0:direct_model"]["normalization"] == policy

    output = analyze(root, output=tmp_path / "analysis")
    metadata = json.loads((output / "analysis" / "normalized" / "metadata.json").read_text())
    assert metadata["policies"]["direct_model"] == policy


def test_direct_source_analyzes_without_root_manifest_journal_or_child_manifest(tmp_path):
    root = tmp_path / "logs" / "multiple_seeds"
    root.mkdir(parents=True)
    _write_direct_seed_attempt(root, journal=False)

    output = analyze(root, output=tmp_path / "analysis")
    manifest = json.loads((output / "experiment_manifest.json").read_text())
    assert set(manifest["attempts"]) == {"0:direct_model"}
    assert (output / "analysis" / "summary" / "global_summary.json").is_file()


def test_collect_sources_does_not_recover_manifest_child_from_journal_twice(tmp_path):
    source, version = _write_direct_seed_attempt(tmp_path)
    policy = {
        "threshold_strategy": "validation_fbeta", "threshold_scope": "global",
        "molecule_pooling": "mean", "fbeta_beta": 1.0,
    }
    (source / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0], "phase_order": ["direct_model"], "normalization": policy,
        "attempts": {"0:direct_model": {
            "status": "completed", "seed": 0, "phase": "direct_model",
            "artifact_profile": "xgboost", "attempt_id": "attempt-0-direct_model",
            "phase_digest": "digest-0-direct_model", "version_path": str(version),
        }},
    }))

    collection = collect_sources(tmp_path)
    assert len(collection["attempts"]) == 1
    assert collection["attempts"]["0:direct_model"]["version_path"] == str(version.resolve())
    assert not any("same version directory" in item["reason"] for item in collection["skipped"])


def test_collect_sources_resolves_runner_relative_journal_path_from_absolute_root(tmp_path, monkeypatch):
    root = tmp_path / "logs" / "multiple_seeds"
    root.mkdir(parents=True)
    _, version = _write_direct_seed_attempt(root)
    journal = root / "journal.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    events[-1]["version_path"] = "logs/multiple_seeds/seed_0_direct_model/version_0"
    journal.write_text("".join(json.dumps(event) + "\n" for event in events))
    other_cwd = tmp_path / "unrelated-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    collection = collect_sources(root.resolve())
    assert collection["attempts"]["0:direct_model"]["version_path"] == str(version.resolve())


def test_collect_sources_ignores_missing_journal_completion_for_complete_direct_artifact(tmp_path):
    _write_direct_seed_attempt(tmp_path, completed=False)
    collection = collect_sources(tmp_path)
    assert "0:direct_model" in collection["attempts"]


def test_collect_sources_discovers_direct_attempt_without_journal(tmp_path):
    _write_direct_seed_attempt(tmp_path, journal=False)
    collection = collect_sources(tmp_path)
    assert "0:direct_model" in collection["attempts"]


def test_collect_sources_ignores_root_journal_identity_for_direct_attempt(tmp_path):
    _write_direct_seed_attempt(tmp_path, end_updates={"attempt_id": "other-attempt"})
    collection = collect_sources(tmp_path)
    assert "0:direct_model" in collection["attempts"]


def test_direct_discovery_falls_back_from_incomplete_newest_version(tmp_path):
    source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    newest = source / "version_1"
    shutil.copytree(version, newest)
    (newest / "predictions.parquet").unlink()

    collection = collect_sources(tmp_path)
    assert collection["attempts"]["0:direct_model"]["version_path"] == str(version.resolve())
    assert any("No prediction artifact" in item["reason"] for item in collection["skipped"])


@pytest.mark.parametrize("invalid_column", ["label", "valid"])
def test_direct_discovery_falls_back_from_newer_canonical_artifact_with_null_values(tmp_path, invalid_column):
    source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    newest = source / "version_1"
    shutil.copytree(version, newest)
    predictions = pl.read_parquet(newest / "predictions.parquet").with_columns(
        pl.lit(None).cast(pl.Boolean if invalid_column == "valid" else pl.Int64).alias(invalid_column)
    )
    predictions.write_parquet(newest / "predictions.parquet")

    collection = collect_sources(tmp_path)
    assert collection["attempts"]["0:direct_model"]["version_path"] == str(version.resolve())
    assert any("canonical-long prediction artifact has null" in item["reason"] for item in collection["skipped"])


@pytest.mark.parametrize("bad_score", [float("nan"), None])
def test_direct_discovery_rejects_null_and_nonfinite_scores(tmp_path, bad_score):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    frame = pl.read_parquet(version / "predictions.parquet").with_columns(pl.lit(bad_score).alias("score"))
    frame.write_parquet(version / "predictions.parquet")

    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_direct_discovery_validates_declared_split_values_not_split_filenames(tmp_path):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    frame = pl.read_parquet(version / "predictions.parquet").with_columns(pl.lit("test").alias("split"))
    frame.write_parquet(version / "predictions.parquet")

    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_direct_discovery_requires_marker_seed_identity(tmp_path):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    marker_path = version / "experiment_attempt.json"
    marker = json.loads(marker_path.read_text())
    marker.pop("seed")
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_direct_discovery_accepts_wide_global_label_and_valid_fallbacks(tmp_path):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    pl.DataFrame({
        "split": ["train", "val", "test"], "base_inchikey": ["M_train", "M_val", "M_test"],
        "prob_A": [0.9, 0.8, 0.7], "target_A": [1, 1, 0], "valid": [True, True, True],
    }).write_parquet(version / "predictions.parquet")

    collection = collect_sources(tmp_path)
    assert set(collection["attempts"]) == {"0:direct_model"}


def test_direct_discovery_rejects_marker_config_seed_mismatch(tmp_path):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    config = json.loads((version / "configs_used.json").read_text())
    config["training_config"]["random_seed"] = 9
    (version / "configs_used.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_direct_discovery_requires_explicit_normalization_policy(tmp_path):
    _source, version = _write_direct_seed_attempt(tmp_path, journal=False)
    config = json.loads((version / "configs_used.json").read_text())
    config["training_config"] = {"random_seed": 0}
    (version / "configs_used.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_collect_sources_does_not_infer_non_seed_directories(tmp_path):
    source = tmp_path / "ordinary_run" / "version_0"
    source.mkdir(parents=True)
    (source / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "orphan"}))
    with pytest.raises(ValueError, match="No usable source directories"):
        collect_sources(tmp_path)


def test_collect_sources_blocks_conflicting_direct_and_manifest_identity(tmp_path):
    _, direct_version = _write_direct_seed_attempt(tmp_path)
    manifest_version = tmp_path / "manifest_version"
    manifest_version.mkdir()
    (manifest_version / "experiment_attempt.json").write_text(json.dumps({
        "attempt_id": "manifest-attempt", "phase": "direct_model", "seed": 0,
        "phase_digest": "manifest-digest",
    }))
    pl.DataFrame([{"split": "validation", "base_inchikey": "M1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True}]).write_parquet(manifest_version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0], "phase_order": ["direct_model"],
        "attempts": {"0:direct_model": {
            "status": "completed", "seed": 0, "phase": "direct_model",
            "artifact_profile": "xgboost", "attempt_id": "manifest-attempt",
            "phase_digest": "manifest-digest", "version_path": str(manifest_version.resolve()),
        }},
    }))
    _write_direct_seed_attempt(tmp_path, seed=1, phase="other_model")
    collection = collect_sources(tmp_path)
    assert set(collection["attempts"]) == {"0:direct_model", "1:other_model"}
    assert not any("conflicting artifacts claim the same seed/phase" in item["reason"] for item in collection["skipped"])


def test_collect_sources_inventories_unmanifested_auto_discovery(tmp_path):
    _write_source_run(tmp_path, "good")
    (tmp_path / "broken").mkdir()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        collection = collect_sources(tmp_path)
    assert [source["name"] for source in collection["sources"]] == ["good"]
    assert not any("broken" in str(item.message) for item in caught)
    broken = next(item for item in collection["discovery_inventory"]["children"] if item["name"] == "broken")
    assert broken["status"] == "not_read"
    assert broken["reason"] == "no experiment_manifest.json"


def test_collect_sources_does_not_exclude_valid_prefix_named_child(tmp_path):
    _write_source_run(tmp_path, "analysis_valid")

    collection = collect_sources(tmp_path)

    assert [source["name"] for source in collection["sources"]] == ["analysis_valid"]
    assert not collection["skipped"]


def test_collect_sources_excludes_identified_generated_aggregate_with_diagnostic(tmp_path):
    _write_source_run(tmp_path, "good")
    generated = _write_source_run(tmp_path, "analysis_generated")
    (generated / "analysis_manifest.json").write_text(json.dumps({"root": str(tmp_path.resolve())}))

    with pytest.warns(UserWarning, match="positively identified generated aggregate output"):
        collection = collect_sources(tmp_path)

    assert [source["name"] for source in collection["sources"]] == ["good"]
    assert any(
        item["source"] == str(generated.resolve())
        and "positively identified generated aggregate output" in item["reason"]
        for item in collection["skipped"]
    )
    entry = next(item for item in collection["discovery_inventory"]["children"] if item["name"] == "analysis_generated")
    assert entry["status"] == "excluded"


def test_collect_sources_excludes_analysis_only_selected_manifest_without_record_noise(tmp_path):
    _write_source_run(tmp_path, "good")
    selected = _write_source_run(tmp_path, "analysis_selected_completed")
    selected_manifest = json.loads((selected / "experiment_manifest.json").read_text())
    selected_manifest["analysis_only"] = True
    selected_manifest["metadata"] = {
        "analysis_only": True,
        "source_manifest": str((tmp_path / "experiment_manifest.json").resolve()),
    }
    (selected / "experiment_manifest.json").write_text(json.dumps(selected_manifest))
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "attempts": {}}))

    with pytest.warns(UserWarning, match="analysis-only manifest tied") as caught:
        collection = collect_sources(tmp_path)

    assert len([item for item in caught if "analysis-only manifest tied" in str(item.message)]) == 1
    assert [source["name"] for source in collection["sources"]] == ["good"]
    excluded = [item for item in collection["skipped"] if item["source"] == str(selected.resolve())]
    assert len(excluded) == 1
    assert excluded[0]["phase"] is None
    entry = next(item for item in collection["discovery_inventory"]["children"] if item["name"] == selected.name)
    assert entry["status"] == "excluded"


def test_collect_sources_groups_record_warnings_but_preserves_details(tmp_path):
    source = _write_source_run(tmp_path, "source")
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    manifest["seeds"] = [0, 1]
    manifest["phase_order"] = ["model", "stale"]
    manifest["attempts"]["1:stale"] = {
        "status": "completed", "seed": 1, "phase": "stale", "artifact_profile": "xgboost",
        "attempt_id": "missing", "phase_digest": "missing", "version_path": str(tmp_path / "missing"),
    }
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        collection = collect_sources(tmp_path)
    assert len(caught) == 1
    assert "unreadable attempt marker=1" in str(caught[0].message)
    assert len(collection["skipped"]) == 1
    assert collection["skipped"][0]["phase"] == "stale"


def test_collect_sources_skips_invalid_manifest_seed_entries_automatically(tmp_path):
    source = _write_source_run(tmp_path, "source")
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    manifest["seeds"] = [0, False, 1.0, "not-an-int"]
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))

    with pytest.warns(UserWarning, match=r"invalid seed=3"):
        collection = collect_sources(tmp_path)

    invalid = [item for item in collection["skipped"] if "manifest seeds entry is invalid" in item["reason"]]
    assert [item["seed"] for item in invalid] == [False, 1.0, "not-an-int"]
    assert set(collection["attempts"]) == {"0:source/model"}

    with pytest.raises(ValueError, match="manifest seeds entry is invalid"):
        collect_sources(tmp_path, ["source"])


def test_collect_sources_skips_non_mapping_attempt_automatically(tmp_path):
    source = _write_source_run(tmp_path, "source")
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    manifest["attempts"]["0:malformed"] = ["not", "an", "attempt"]
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))

    with pytest.warns(UserWarning, match=r"malformed attempt entry=1"):
        collection = collect_sources(tmp_path)

    diagnostics = [
        item for item in collection["skipped"]
        if item["attempt_key"] == "0:malformed"
    ]
    assert len(diagnostics) == 1
    assert diagnostics[0]["manifest_path"] == str((source / "experiment_manifest.json").resolve())
    assert "attempts entry is not a mapping" in diagnostics[0]["reason"]
    assert "value_summary" in diagnostics[0]["reason"]
    assert set(collection["attempts"]) == {"0:source/model"}


def test_collect_sources_rejects_non_mapping_attempt_explicitly(tmp_path):
    source = _write_source_run(tmp_path, "source")
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    manifest["attempts"]["0:malformed"] = None
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(
        ValueError,
        match=r"attempt_key='0:malformed'.*type=NoneType.*value_summary.*manifest_path",
    ):
        collect_sources(tmp_path, ["source"])


def test_collect_sources_skips_completed_record_with_malformed_manifest_seed(tmp_path):
    bad = _write_source_run(tmp_path, "bad", model="bad_model")
    manifest = json.loads((bad / "experiment_manifest.json").read_text())
    manifest["attempts"]["0:bad_model"]["seed"] = "not-an-int"
    (bad / "experiment_manifest.json").write_text(json.dumps(manifest))
    _write_source_run(tmp_path, "good")

    with pytest.warns(UserWarning, match=r"invalid seed=1"):
        collection = collect_sources(tmp_path)

    assert any(
        item["source"] == str(bad.resolve())
        and item["phase"] == "bad_model"
        and item["seed"] == "not-an-int"
        and "invalid manifest seed" in item["reason"]
        for item in collection["skipped"]
    )
    assert [source["name"] for source in collection["sources"]] == ["good"]


def test_collect_sources_skips_completed_attempts_outside_manifest_inventory(tmp_path):
    source = _write_source_run(tmp_path, "source")
    manifest = json.loads((source / "experiment_manifest.json").read_text())
    manifest["attempts"].update({
        "9:rogue": {
            "status": "completed", "seed": 9, "phase": "rogue",
            "artifact_profile": "xgboost", "version_path": str(tmp_path / "rogue-a"),
        },
        "9:rogue-copy": {
            "status": "completed", "seed": 9, "phase": "rogue",
            "artifact_profile": "xgboost", "version_path": str(tmp_path / "rogue-b"),
        },
        "0:undeclared": {
            "status": "completed", "seed": 0, "phase": "undeclared",
            "artifact_profile": "xgboost", "version_path": str(tmp_path / "undeclared"),
        },
    })
    (source / "experiment_manifest.json").write_text(json.dumps(manifest))

    with pytest.warns(UserWarning, match="outside manifest inventory"):
        collection = collect_sources(tmp_path)

    assert set(collection["attempts"]) == {"0:source/model"}
    rogue = [item for item in collection["skipped"] if item["seed"] == 9 and item["phase"] == "rogue"]
    assert len(rogue) == 2
    assert all("multiple completed attempts claim the same phase/seed" in item["reason"] for item in rogue)
    assert any(item["phase"] == "undeclared" and item["seed"] == 0 for item in collection["skipped"])

    with pytest.raises(ValueError, match="outside manifest inventory"):
        collect_sources(tmp_path, ["source"])


def test_collect_sources_skips_completed_record_with_missing_version_path(tmp_path):
    bad = _write_source_run(tmp_path, "bad", model="bad_model")
    manifest = json.loads((bad / "experiment_manifest.json").read_text())
    manifest["attempts"]["0:bad_model"]["version_path"] = None
    (bad / "experiment_manifest.json").write_text(json.dumps(manifest))
    _write_source_run(tmp_path, "good")

    with pytest.warns(UserWarning, match=r"invalid version path=1"):
        collection = collect_sources(tmp_path)

    assert any(
        item["source"] == str(bad.resolve())
        and item["phase"] == "bad_model"
        and "non-empty string" in item["reason"]
        for item in collection["skipped"]
    )
    assert [source["name"] for source in collection["sources"]] == ["good"]


def test_collect_sources_warns_for_every_conflicting_duplicate_after_blocking(tmp_path, monkeypatch):
    for name in ("first", "second", "third", "good"):
        source = tmp_path / name
        source.mkdir()
        (source / "experiment_manifest.json").write_text("{}")

    def fake_read(source, name, manifest_path, *, qualify_phase, skip_invalid_records=False):
        version = source / "version_0"
        seed, phase = (1, "other") if name == "good" else (0, "model")
        return {
            "name": name,
            "root": source,
            "manifest": {},
            "manifest_path": manifest_path,
            "records": [{"seed": seed, "phase": phase, "version_path": str(version)}],
            "seeds": (seed,),
            "normalization": {},
            "skipped": [],
        }

    monkeypatch.setattr(multiple_seeds, "_read_manifest_source", fake_read)
    with pytest.warns(UserWarning, match=r"conflicting duplicate identity=1"):
        collection = collect_sources(tmp_path)

    assert len(collection["skipped"]) == 3
    assert all(item["seed"] == 0 and item["phase"] == "model" for item in collection["skipped"])
    assert set(collection["attempts"]) == {"1:other"}


def test_collect_sources_uses_root_manifest_and_recorded_version_paths(tmp_path):
    attempts = {}
    versions = {}
    for seed in (0, 1):
        version = tmp_path / f"artifact_{seed}" / "version_0"
        version.mkdir(parents=True)
        attempt_id, digest = f"attempt-{seed}", f"digest-{seed}"
        (version / "experiment_attempt.json").write_text(json.dumps({
            "attempt_id": attempt_id, "phase": "model", "random_seed": seed,
            "phase_digest": digest,
        }))
        split_dir, published = _authoritative_split(tmp_path, seed=seed)
        _capture_provenance(version, split_dir, published)
        pl.DataFrame([{
            "split": "validation", "base_inchikey": f"M{seed}",
            "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True,
        }]).write_parquet(version / "predictions.parquet")
        versions[seed] = version.resolve()
        attempts[f"{seed}:model"] = {
            "status": "completed", "seed": seed, "phase": "model",
            "artifact_profile": "xgboost", "attempt_id": attempt_id,
            "phase_digest": digest, "version_path": str(version),
        }
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0, 1], "phase_order": ["model"], "attempts": attempts,
    }))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        collection = collect_sources(tmp_path)

    assert not caught
    assert [source["root"] for source in collection["sources"]] == [tmp_path.resolve()]
    assert {record["phase"] for record in collection["sources"][0]["records"]} == {"model"}
    assert {int(record["seed"]): Path(record["version_path"]) for record in collection["sources"][0]["records"]} == versions


def test_collect_sources_skips_stale_root_record_and_keeps_valid_child(tmp_path):
    child = _write_source_run(tmp_path, "child")
    version = child / "seed_0_model" / "version_0"
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0, 1], "phase_order": ["model", "stale"],
        "attempts": {
            "0:model": {
                "status": "completed", "seed": 0, "phase": "model",
                "artifact_profile": "xgboost", "attempt_id": "child-model",
                "phase_digest": "digest-child-model", "version_path": str(version),
            },
            "1:stale": {
                "status": "completed", "seed": 1, "phase": "stale",
                "artifact_profile": "xgboost", "attempt_id": "missing",
                "phase_digest": "digest-missing", "version_path": str(tmp_path / "relocated" / "version_0"),
            },
        },
    }))

    with pytest.warns(UserWarning, match=r"unreadable attempt marker=1"):
        collection = collect_sources(tmp_path)

    assert collection["seeds"] == (0,)
    assert {record["phase"] for record in collection["attempts"].values()} == {"model"}
    assert any(item["phase"] == "stale" and item["seed"] == 1 for item in collection["skipped"])
    assert any("same version directory is selected under different phase identities" in item["reason"] for item in collection["skipped"])


def test_collect_sources_skips_conflicting_duplicate_identity(tmp_path):
    child = _write_source_run(tmp_path, "child")
    root_version = tmp_path / "root_version"
    shutil.copytree(child / "seed_0_model" / "version_0", root_version)
    marker = json.loads((root_version / "experiment_attempt.json").read_text())
    marker["phase"] = "child/model"
    marker["attempt_id"] = "root-conflict"
    (root_version / "experiment_attempt.json").write_text(json.dumps(marker))
    _write_source_run(tmp_path, "good")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0], "phase_order": ["child/model"],
        "attempts": {"0:child/model": {
            "status": "completed", "seed": 0, "phase": "child/model",
            "artifact_profile": "xgboost", "attempt_id": "root-conflict",
            "phase_digest": "digest-child-model", "version_path": str(root_version),
        }},
    }))

    with pytest.warns(UserWarning, match=r"conflicting duplicate identity=1"):
        collection = collect_sources(tmp_path)

    assert [source["name"] for source in collection["sources"]] == ["good"]
    assert all(record["phase"] != "child/model" for record in collection["attempts"].values())
    assert any(item["phase"] == "child/model" for item in collection["skipped"])


def test_collect_sources_rejects_manifest_marker_phase_seed_mismatch(tmp_path):
    _write_source_run(tmp_path, "source")
    marker_path = tmp_path / "source" / "seed_0_model" / "version_0" / "experiment_attempt.json"
    marker = json.loads(marker_path.read_text())
    marker["phase"] = "other"
    marker["seed"] = 9
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError, match=r"manifest phase='model', seed=0.*marker phase='other', seed=9"):
        collect_sources(tmp_path, ["source"])


def test_collect_sources_rejects_conflicting_marker_seed_spellings(tmp_path):
    _write_source_run(tmp_path, "source")
    marker_path = tmp_path / "source" / "seed_0_model" / "version_0" / "experiment_attempt.json"
    marker = json.loads(marker_path.read_text())
    marker["random_seed"] = 9
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError, match=r"marker seed=0, marker random_seed=9"):
        collect_sources(tmp_path, ["source"])


@pytest.mark.parametrize(
    ("seed", "field", "value"),
    [
        (0, "random_seed", False),
        (0, "seed", False),
        (1, "random_seed", 1.0),
        (1, "seed", 1.0),
    ],
)
def test_collect_sources_rejects_non_boolean_int_marker_seed_fields(tmp_path, seed, field, value):
    _write_source_run(tmp_path, "source", seed=seed)
    marker_path = tmp_path / "source" / f"seed_{seed}_model" / "version_0" / "experiment_attempt.json"
    marker = json.loads(marker_path.read_text())
    marker[field] = value
    marker_path.write_text(json.dumps(marker))

    with pytest.raises(ValueError) as exc_info:
        collect_sources(tmp_path, ["source"])

    message = str(exc_info.value)
    assert f"marker_path={marker_path}" in message
    assert f"field={field!r}" in message
    assert f"value={value!r}" in message


def test_discovery_summary_prints_deterministic_directory_statuses(tmp_path, capsys):
    multiple_seeds._print_discovery_summary({
        "discovery_inventory": {
            "root_manifest": {"status": "read", "reason": None},
            "children": [
                {"name": "zeta", "status": "excluded", "reason": "analysis-only"},
                {"name": "alpha", "status": "not_read", "reason": "no experiment_manifest.json"},
                {"name": "beta", "status": "read", "reason": None},
            ],
        },
    })
    output = capsys.readouterr().out
    assert "Root manifest: read" in output
    assert output.index("beta") < output.index("alpha") < output.index("zeta")
    assert "alpha (no experiment_manifest.json)" in output
    assert "zeta (analysis-only)" in output


def test_analyze_runs_normalize_metrics_and_summary_together(tmp_path):
    _write_source_run(tmp_path, "run_a")
    _write_source_run(tmp_path, "run_b")
    output = analyze(tmp_path, ["run_a", "run_b"])
    assert output == tmp_path.parent / f"{tmp_path.name}_analysis"
    assert (output / "analysis" / "normalized" / "seed_0" / "predictions.parquet").is_file()
    assert (output / "analysis" / "metrics" / "global_metrics.parquet").is_file()
    assert (output / "analysis" / "summary" / "global_summary.parquet").is_file()
    output_manifest = json.loads((output / "experiment_manifest.json").read_text())
    analysis_manifest = json.loads((output / "analysis_manifest.json").read_text())
    assert output_manifest["metadata"]["discovery_inventory"]["mode"] == "explicit"
    assert analysis_manifest["discovery_inventory"]["mode"] == "explicit"


def test_analysis_explicit_missing_source_crashes(tmp_path):
    _write_source_run(tmp_path, "present")
    with pytest.raises(ValueError, match="missing"):
        analyze(tmp_path, ["present", "missing"])


def test_standalone_ensemble_manifest_selects_source_model(tmp_path):
    _write_source_run(tmp_path, "run_a", splits=("train", "validation", "test"))
    output = tmp_path.parent / "ensemble_output"
    manifest = tmp_path / "ensemble.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        f"root: {tmp_path}\n"
        f"output_root: {output}\n"
        "members:\n  - subdir: run_a\n    model: model\n"
        "combination: unweighted_mean\n"
        "selection:\n  scope: global\n  split: validation\n  metric: f1\n  direction: maximize\n"
        "allow_singletons: true\n"
        "model_sets_mode: allowed_members\n"
        "tie_breakers: [configured_subset_order]\n"
    )
    result = ensemble(manifest)
    assert result == output
    assert (result / "selection.json").is_file()
    assert (output / "ensemble_manifest.json").is_file()
    generated = json.loads((result / "experiment_manifest.json").read_text())
    assert generated["ensemble"]["model_sets_mode"] == "allowed_members"
    normalized = pl.read_parquet(output / "analysis" / "normalized" / "seed_0" / "predictions.parquet")
    assert set(normalized.get_column("split").unique()) == {"validation", "test"}


@pytest.mark.parametrize("train_mode", ["absent", "incompatible"])
def test_standalone_ensemble_ignores_train_artifact(tmp_path, train_mode):
    source = _write_source_run(tmp_path, "run_a", splits=("validation", "test"))
    version = source / "seed_0_model" / "version_0"
    combined = pl.read_parquet(version / "predictions.parquet")
    (version / "predictions.parquet").unlink()
    combined.filter(pl.col("split") == "validation").write_parquet(version / "val_predictions.parquet")
    combined.filter(pl.col("split") == "test").write_parquet(version / "test_predictions.parquet")
    if train_mode == "incompatible":
        pl.DataFrame({"split": ["train"], "score": ["not-a-score"]}).write_parquet(version / "train_predictions.parquet")
    output = tmp_path.parent / f"ensemble_output_{train_mode}"
    manifest = tmp_path / f"ensemble_{train_mode}.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        f"root: {tmp_path}\n"
        f"output_root: {output}\n"
        "members:\n  - subdir: run_a\n    model: model\n"
        "combination: unweighted_mean\n"
        "selection:\n  scope: global\n  split: validation\n  metric: f1\n  direction: maximize\n"
        "evaluated_splits: [validation, test]\n"
        "allow_singletons: true\n"
        "tie_breakers: [configured_subset_order]\n"
    )
    ensemble(manifest)
    normalized = pl.read_parquet(output / "analysis" / "normalized" / "seed_0" / "predictions.parquet")
    assert set(normalized.get_column("split").unique()) == {"validation", "test"}


@pytest.mark.parametrize("present_split", ["validation", "test"])
def test_standalone_ensemble_rejects_missing_evaluated_split(tmp_path, present_split):
    _write_source_run(tmp_path, "incomplete", splits=(present_split,))
    output = tmp_path.parent / "ensemble_output"
    manifest = tmp_path / "ensemble.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        f"root: {tmp_path}\n"
        f"output_root: {output}\n"
        "members:\n  - subdir: incomplete\n    model: model\n"
        "combination: unweighted_mean\n"
        "selection:\n  scope: global\n  split: validation\n  metric: f1\n  direction: maximize\n"
        "evaluated_splits: [validation, test]\n"
        "allow_singletons: true\n"
        "tie_breakers: [configured_subset_order]\n"
    )
    with pytest.raises(ValueError, match=r"source=.*incomplete.*record=.*version_path=.*required split coverage"):
        ensemble(manifest)


def _tabpfn_val_test_version(tmp_path):
    source = _write_source_run(tmp_path, "tabpfn_validation", splits=("val", "test"))
    source_manifest_path = source / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_manifest["attempts"]["0:model"]["artifact_profile"] = "tabpfn"
    source_manifest_path.write_text(json.dumps(source_manifest))
    version = source / "seed_0_model" / "version_0"
    (version / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary", "mode": "independent_binary", "version": 2,
        "evaluated_splits": ["val", "test"], "complete": True, "completion": "complete",
    }))
    return version


def _tabpfn_legacy_version(tmp_path, *, splits=("train", "val", "test"), predict_train_split=None):
    source = _write_source_run(tmp_path, "tabpfn_legacy", splits=splits)
    source_manifest_path = source / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_manifest["attempts"]["0:model"]["artifact_profile"] = "tabpfn"
    source_manifest_path.write_text(json.dumps(source_manifest))
    version = source / "seed_0_model" / "version_0"
    (version / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary", "mode": "independent_binary", "version": 2,
        "complete": True, "completion": "complete",
    }))
    if predict_train_split is not None:
        config_path = version / "configs_used.json"
        config = json.loads(config_path.read_text())
        config["model_config"] = {"classifier": {"predict_train_split": predict_train_split}}
        config_path.write_text(json.dumps(config))
    return version


def test_tabpfn_legacy_manifest_without_split_policy_requires_all_splits(tmp_path):
    version = _tabpfn_legacy_version(tmp_path / "complete")
    multiple_seeds._validate_prediction_files(version, "tabpfn")

    incomplete = _tabpfn_legacy_version(tmp_path / "incomplete", splits=("val", "test"))
    with pytest.raises(ValueError, match="required split coverage"):
        multiple_seeds._validate_prediction_files(incomplete, "tabpfn")


def test_tabpfn_legacy_manifest_classifier_mapping_without_policy_defaults_to_all_splits(tmp_path):
    version = _tabpfn_legacy_version(tmp_path / "complete")
    config_path = version / "configs_used.json"
    config = json.loads(config_path.read_text())
    config["model_config"] = {"classifier": {"output_mode": "independent_binary"}}
    config_path.write_text(json.dumps(config))
    multiple_seeds._validate_prediction_files(version, "tabpfn")

    incomplete = _tabpfn_legacy_version(tmp_path / "incomplete", splits=("val", "test"))
    incomplete_config_path = incomplete / "configs_used.json"
    incomplete_config = json.loads(incomplete_config_path.read_text())
    incomplete_config["model_config"] = {"classifier": {"output_mode": "independent_binary"}}
    incomplete_config_path.write_text(json.dumps(incomplete_config))
    with pytest.raises(ValueError, match="required split coverage"):
        multiple_seeds._validate_prediction_files(incomplete, "tabpfn")


def test_tabpfn_legacy_manifest_rejects_malformed_present_train_policy(tmp_path):
    for index, policy in enumerate(("false", None)):
        version = _tabpfn_legacy_version(tmp_path / f"malformed_{index}")
        config_path = version / "configs_used.json"
        config = json.loads(config_path.read_text())
        config["model_config"] = {"classifier": {"predict_train_split": policy}}
        config_path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="must be boolean"):
            multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_tabpfn_legacy_manifest_uses_explicit_false_train_policy(tmp_path):
    version = _tabpfn_legacy_version(tmp_path, splits=("val", "test"), predict_train_split=False)
    multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_tabpfn_manifest_rejects_malformed_present_evaluated_splits(tmp_path):
    version = _tabpfn_val_test_version(tmp_path)
    manifest_path = version / "tabpfn_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["evaluated_splits"] = ["validation"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported or duplicate evaluated_splits"):
        multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_tabpfn_val_test_manifest_rejects_incomplete_or_invalid_metadata(tmp_path):
    invalid_manifests = [
        {"complete": False},
        {"schema": None},
        {"completion": None},
        {"version": 1},
    ]
    for index, update in enumerate(invalid_manifests):
        version = _tabpfn_val_test_version(tmp_path / f"invalid_{index}")
        manifest_path = version / "tabpfn_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(update)
        if "schema" in update and update["schema"] is None:
            manifest.pop("schema")
        if "completion" in update and update["completion"] is None:
            manifest.pop("completion")
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="incomplete or has invalid schema/completion"):
            multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_tabpfn_val_test_manifest_rejects_conflicting_classifier_metadata(tmp_path):
    version = _tabpfn_val_test_version(tmp_path)
    (version / "classifier_meta.json").write_text(json.dumps({
        "backend": "tabpfn", "evaluated_splits": ["train", "val", "test"],
    }))
    with pytest.raises(ValueError, match="conflicts with classifier metadata"):
        multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_generic_tabpfn_manifest_round_trips_through_analysis_validation(tmp_path):
    version = _write_source_run(tmp_path, "generic_tabpfn", splits=("val", "test")) / "seed_0_model" / "version_0"
    source_manifest_path = tmp_path / "generic_tabpfn" / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_manifest["attempts"]["0:model"]["artifact_profile"] = "tabpfn"
    source_manifest_path.write_text(json.dumps(source_manifest))

    _write_tabpfn_manifest(
        version,
        mode="categorical",
        evaluated_splits=("val", "test"),
        target_names=[FLAT_CLASSES[0]],
        id_col_name="base_inchikey",
    )

    manifest = json.loads((version / "tabpfn_manifest.json").read_text())
    assert manifest == {
        "complete": True,
        "completion": "complete",
        "evaluated_splits": ["val", "test"],
        "id_col_name": "base_inchikey",
        "mode": "categorical",
        "predictions_path": "predictions.parquet",
        "schema": "tabpfn_categorical",
        "target_order": [FLAT_CLASSES[0]],
        "version": 1,
    }
    multiple_seeds._validate_prediction_files(version, "tabpfn")


def test_standalone_ensemble_accepts_tabpfn_val_test_artifact_with_explicit_policy(tmp_path):
    source = _write_source_run(tmp_path, "tabpfn", splits=("val", "test"))
    source_manifest_path = source / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_manifest["attempts"]["0:model"]["artifact_profile"] = "tabpfn"
    source_manifest_path.write_text(json.dumps(source_manifest))
    version = source / "seed_0_model" / "version_0"
    (version / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary",
        "mode": "independent_binary",
        "version": 2,
        "evaluated_splits": ["val", "test"],
        "complete": True,
        "completion": "complete",
    }))
    output = tmp_path.parent / "tabpfn_ensemble_output"
    manifest = tmp_path / "tabpfn_ensemble.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        f"root: {tmp_path}\n"
        f"output_root: {output}\n"
        "members:\n  - subdir: tabpfn\n    model: model\n"
        "combination: unweighted_mean\n"
        "selection:\n  scope: global\n  split: validation\n  metric: f1\n  direction: maximize\n"
        "allow_singletons: true\n"
        "tie_breakers: [configured_subset_order]\n"
    )

    result = ensemble(manifest)

    assert result == output
    assert set(pl.read_parquet(output / "analysis" / "normalized" / "seed_0" / "predictions.parquet")["split"].unique()) == {"val", "test"}
    assert (output / "selection.json").is_file()


def test_standalone_ensemble_rejects_tabpfn_val_test_artifact_without_policy(tmp_path):
    source = _write_source_run(tmp_path, "tabpfn", splits=("val", "test"))
    source_manifest_path = source / "experiment_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    source_manifest["attempts"]["0:model"]["artifact_profile"] = "tabpfn"
    source_manifest_path.write_text(json.dumps(source_manifest))
    output = tmp_path.parent / "tabpfn_missing_policy_output"
    manifest = tmp_path / "tabpfn_missing_policy.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        f"root: {tmp_path}\n"
        f"output_root: {output}\n"
        "members:\n  - subdir: tabpfn\n    model: model\n"
        "combination: unweighted_mean\n"
        "selection:\n  scope: global\n  split: validation\n  metric: f1\n  direction: maximize\n"
        "allow_singletons: true\n"
        "tie_breakers: [configured_subset_order]\n"
    )

    with pytest.raises(ValueError, match="required"):
        ensemble(manifest)


def test_analysis_event_writes_journal_without_stdout(tmp_path, capsys):
    output = tmp_path / "analysis" / "result.parquet"

    _analysis_event(tmp_path, "summary", output)

    assert capsys.readouterr().out == ""
    event = json.loads((tmp_path / "journal.jsonl").read_text())
    assert event["event"] == "analysis_publication"
    assert event["phase"] == "summary"
    assert event["output"] == str(output)


def test_canonicalize_wide_multi_class_pairs_class_specific_and_fallback_columns():
    frame = pl.DataFrame(
        {
            "split": ["validation", "test"],
            "base_inchikey": ["M1", "M2"],
            "prob_A": [0.9, 0.2],
            "prob_B": [0.1, 0.8],
            "prob_C": [0.7, 0.3],
            "target_A": [1, 0],
            "label_B": [1, 0],
            "label": [0, 1],
            "valid_A": [True, False],
            "mask_B": [False, True],
            "valid": [True, True],
        }
    )

    result = _canonicalize(frame, seed=3, method="mlp")

    assert result.sort(["base_inchikey", "class"]).select(
        ["base_inchikey", "class", "score", "label", "valid"]
    ).to_dicts() == [
        {"base_inchikey": "M1", "class": "A", "score": 0.9, "label": 1, "valid": True},
        {"base_inchikey": "M1", "class": "B", "score": 0.1, "label": 1, "valid": False},
        {"base_inchikey": "M1", "class": "C", "score": 0.7, "label": 0, "valid": True},
        {"base_inchikey": "M2", "class": "A", "score": 0.2, "label": 0, "valid": False},
        {"base_inchikey": "M2", "class": "B", "score": 0.8, "label": 0, "valid": True},
        {"base_inchikey": "M2", "class": "C", "score": 0.3, "label": 1, "valid": True},
    ]


def test_canonicalize_wide_preserves_row_major_class_order_without_sorting():
    frame = pl.DataFrame(
        {
            "base_inchikey": ["M1", "M2"],
            "prob_B": [0.2, 0.8],
            "prob_A": [0.9, 0.1],
            "target_B": [0, 1],
            "target_A": [1, 0],
        }
    )

    result = _canonicalize(frame, seed=3, method="mlp")

    assert result.select(["base_inchikey", "class", "score", "label"]).to_dicts() == [
        {"base_inchikey": "M1", "class": "B", "score": 0.2, "label": 0},
        {"base_inchikey": "M1", "class": "A", "score": 0.9, "label": 1},
        {"base_inchikey": "M2", "class": "B", "score": 0.8, "label": 1},
        {"base_inchikey": "M2", "class": "A", "score": 0.1, "label": 0},
    ]


def test_canonicalize_wide_prefers_prob_prefix_when_score_columns_collide():
    frame = pl.DataFrame(
        {
            "base_inchikey": ["M1"],
            "score_A": [0.1],
            "pred_A": [0.2],
            "prob_A": [0.9],
            "pred_B": [0.8],
            "target_A": [1],
            "target_B": [1],
        }
    )

    result = _canonicalize(frame, seed=3, method="mlp")

    assert result.select(["class", "score"]).to_dicts() == [
        {"class": "A", "score": 0.9},
        {"class": "B", "score": 0.8},
    ]


def test_canonicalize_wide_reports_missing_target_column_diagnostic():
    frame = pl.DataFrame({"base_inchikey": ["M1"], "prob_A": [0.9]})

    with pytest.raises(
        ValueError,
        match=r"Wide prediction lacks target_ label for class 'A'; columns=.*base_inchikey",
    ):
        _canonicalize(frame, seed=3, method="mlp")


def test_canonicalize_wide_reports_class_for_null_target():
    frame = pl.DataFrame(
        {
            "base_inchikey": ["M1"],
            "prob_A": [0.9],
            "prob_B": [0.1],
            "target_A": [1],
            "target_B": [None],
        },
        schema={"base_inchikey": pl.String, "prob_A": pl.Float64, "prob_B": pl.Float64,
                "target_A": pl.Int64, "target_B": pl.Int64},
    )

    with pytest.raises(ValueError, match="class 'B'"):
        _canonicalize(frame, seed=3, method="mlp")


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
    (tree_version / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary", "mode": "independent_binary", "version": 2,
        "evaluated_splits": ["val", "test"], "complete": True, "completion": "complete",
    }))
    manifest = {"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": attempts}))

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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (version / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary", "mode": "independent_binary", "version": 2,
        "evaluated_splits": ["val", "test"], "complete": True, "completion": "complete",
    }))
    manifest = {
        "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    pl.DataFrame(rows if "rows" in locals() else [{"split": "validation", "base_inchikey": "M1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True}]).write_parquet(version / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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


def test_metrics_publish_confusion_and_authoritative_population_json(tmp_path):
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_model" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    rows = [
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "TP", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True, "prediction": True},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "FP", "class": FLAT_CLASSES[0], "score": 0.8, "label": 0, "valid": True, "prediction": True},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "TN", "class": FLAT_CLASSES[0], "score": 0.1, "label": 0, "valid": True, "prediction": False},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "FN", "class": FLAT_CLASSES[0], "score": 0.2, "label": 1, "valid": True, "prediction": False},
        {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "ignored", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": False, "prediction": True},
        {"seed": 0, "method": "model", "split": "test", "base_inchikey": "TEST", "class": FLAT_CLASSES[1], "score": 0.9, "label": 1, "valid": True, "prediction": True},
    ]
    pl.DataFrame(rows).write_parquet(version / "predictions.parquet")
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(normalized / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0],
        "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "attempts": {"0:model": {"status": "completed", "seed": 0, "phase": "model", "artifact_profile": "xgboost", "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version)}},
    }))

    metrics(tmp_path)
    output = tmp_path / "analysis" / "metrics"
    confusion = json.loads((output / "per_class_confusion_counts.json").read_text())
    row = next(item for item in confusion if item["class"] == FLAT_CLASSES[0] and item["split"] == "validation")
    assert set(row) == {"seed", "method", "split", "fold", "class", "true_positive", "false_positive", "true_negative", "false_negative"}
    assert row["fold"] == "validation"
    assert {key: row[key] for key in ("true_positive", "false_positive", "true_negative", "false_negative")} == {"true_positive": 1, "false_positive": 1, "true_negative": 1, "false_negative": 1}
    populations = json.loads((output / "per_class_population_counts.json").read_text())
    assert all("method" not in item and "model" not in item for item in populations)
    positive = next(item for item in populations if item["seed"] == 0 and item["split"] == "train" and item["class"] == FLAT_CLASSES[0])
    assert set(positive) == {"seed", "split", "fold", "class", "positive_spectra", "negative_spectra", "positive_molecules", "negative_molecules"}
    assert positive["fold"] == "train"
    assert (positive["positive_spectra"], positive["negative_spectra"], positive["positive_molecules"], positive["negative_molecules"]) == (1, 0, 1, 0)
    negative = next(item for item in populations if item["seed"] == 0 and item["split"] == "test" and item["class"] == FLAT_CLASSES[2])
    assert (negative["positive_spectra"], negative["negative_spectra"], negative["positive_molecules"], negative["negative_molecules"]) == (0, 1, 0, 1)
    assert (output / "global_metrics.parquet").is_file()
    assert (output / "per_class_metrics.parquet").is_file()


def test_metrics_confusion_json_canonicalizes_prediction_class_alias(tmp_path):
    alias = "benzodiazepine_1_4"
    canonical = "benzodiazepine_1,4"
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_model" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    row = {"seed": 0, "method": "model", "split": "validation", "base_inchikey": "M", "class": alias, "score": 0.9, "label": 1, "valid": True, "prediction": True}
    pl.DataFrame([row]).write_parquet(version / "predictions.parquet")
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    pl.DataFrame([row]).write_parquet(normalized / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({
        "seeds": [0],
        "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0},
        "attempts": {"0:model": {"status": "completed", "seed": 0, "phase": "model", "artifact_profile": "xgboost", "attempt_id": "attempt", "phase_digest": "digest", "version_path": str(version)}},
    }))

    metrics(tmp_path)
    output = tmp_path / "analysis" / "metrics"
    confusion = json.loads((output / "per_class_confusion_counts.json").read_text())
    assert any(item["class"] == canonical for item in confusion)
    assert all(item["class"] != alias for item in confusion)
    populations = json.loads((output / "per_class_population_counts.json").read_text())
    assert any(item["class"] == canonical for item in populations)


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
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"attempts": attempts, "seeds": [0, 1], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}}))

    metrics(tmp_path)

    sizes = pl.read_parquet(tmp_path / "analysis/metrics/class_sizes.parquet")
    assert sizes.filter(pl.col("class") == FLAT_CLASSES[0]).item(0, "class_size") == 3
    assert sizes.filter(pl.col("class") == FLAT_CLASSES[1]).item(0, "class_size") == 3


def test_metrics_rejects_tampered_captured_split_manifest(tmp_path):
    split_dir, published = _authoritative_split(tmp_path)
    version = tmp_path / "seed_0_model" / "version_0"
    version.mkdir(parents=True)
    _capture_provenance(version, split_dir, published)
    (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": "attempt", "phase_digest": "digest"}))
    pl.DataFrame([{"split": "validation", "base_inchikey": "M1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True}]).write_parquet(version / "predictions.parquet")
    normalized = tmp_path / "analysis" / "normalized" / "seed_0"
    normalized.mkdir(parents=True)
    pl.DataFrame([{"seed": 0, "method": "model", "split": "validation", "base_inchikey": "M1", "class": FLAT_CLASSES[0], "score": 0.9, "label": 1, "valid": True, "prediction": True}]).write_parquet(normalized / "predictions.parquet")
    tampered = json.loads((split_dir / "split_manifest.json").read_text())
    tampered["manifest_id"] = "tampered"
    (split_dir / "split_manifest.json").write_text(json.dumps(tampered))
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": {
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
        (version / "experiment_attempt.json").write_text(json.dumps({"attempt_id": f"attempt-{seed}", "phase_digest": f"digest-{seed}"}))
        pl.DataFrame([row for row in rows if row["seed"] == seed]).write_parquet(version / "predictions.parquet")
        attempts[f"{seed}:model_a"] = {"status": "completed", "seed": seed, "phase": "model_a", "artifact_profile": "xgboost", "attempt_id": f"attempt-{seed}", "phase_digest": f"digest-{seed}", "version_path": str(version)}
        normalized_seed = normalized / f"seed_{seed}"
        normalized_seed.mkdir(parents=True)
        pl.DataFrame([row for row in rows if row["seed"] == seed]).write_parquet(normalized_seed / "predictions.parquet")
    (tmp_path / "experiment_manifest.json").write_text(json.dumps({"seeds": [0, 1], "normalization": {"threshold_strategy": "validation_fbeta", "threshold_scope": "global", "molecule_pooling": "mean", "fbeta_beta": 1.0}, "attempts": attempts}))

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


def test_pairwise_metric_report_renders_sample_delta_sd():
    metrics = pl.DataFrame([
        {"seed": 0, "method": "ensemble", "split": "test", "pr_auc": 0.8},
        {"seed": 0, "method": "singleton", "split": "test", "pr_auc": 0.5},
        {"seed": 1, "method": "ensemble", "split": "test", "pr_auc": 0.6},
        {"seed": 1, "method": "singleton", "split": "test", "pr_auc": 0.2},
    ])
    report = _pairwise_metric_report(metrics, "pr_auc", "PR-AUC")
    assert "0.35" in report
    assert "0.0707107" in report
    assert "seed_count" in report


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
