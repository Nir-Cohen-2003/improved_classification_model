import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from scripts.compare_finetuned_models import (
    PROJECT_ROOT,
    ModelConfig,
    _aggregate_metrics,
    _build_shared_masks,
    _metrics,
    _prediction_classes,
    _resolve_comparison_split,
    load_config,
    load_model,
    main,
    run,
)
from src.data.canonical_mass import CANONICAL_MASS_POLICY_VERSION
from src.data.class_mass_policy import universal_policy_fingerprint
from src.data.mol_annotation import CLASS_TO_TOPLEVEL, FLAT_CLASSES
from src.data.run_dir_manager import resolve_requested_split_dir
from src.data.split_manifest import assignment_digest, class_order_digest, publish


def _canonical_data_config(root: Path) -> dict:
    return {
        "lmdb_dir": str(root / "lmdb"),
        "spectral_library_path": str(root / "library.mgf"),
        "splitting_method": "bitbirch_stratified",
        "splitting_seed": 42,
        "test_fraction": 0.1,
        "val_fraction": 0.1,
        "bitbirch_threshold": 0.3,
        "bitbirch_fp_kind": "ecfp4",
        "bitbirch_fp_size": 2048,
        "bitbirch_branching_factor": 50,
        "bitbirch_tolerance": 0.8,
        "ood_class_pairs": [],
        "formula_length": 100,
        "token_feature_spec": "default",
        "filter_ion_mode": None,
        "filter_collision_energy": None,
        "per_class_max_mass": None,
        "per_class_elemental_bounds": None,
    }


def _make_run(
    root: Path,
    name: str,
    split_dir: Path,
    *,
    pooled: bool = False,
    offset: float = 0.0,
    include_valid: bool = True,
    classifier_type: str = "mlp",
) -> Path:
    run_dir = root / name
    run_dir.mkdir()
    (run_dir / "configs_used.json").write_text(json.dumps({
        "data_config": _canonical_data_config(root),
        "training_config": {"train_annotation": "all_classes", "target_classes": ["c"]},
        "model_config": {"classifier": {"classifier_type": classifier_type}},
    }))
    for split in ("val", "test"):
        values = {
            "target_c": [1, 0] if pooled else [1, 1, 0],
            "prob_c": [0.9 - offset, 0.1 + offset] if pooled else [0.9 - offset, 0.8 - offset, 0.1 + offset],
        }
        if include_valid:
            values["valid_c"] = [True, True] if pooled else [True, True, True]
        values["mol_label" if pooled else "spectrum_id"] = [10, 20] if pooled else [1, 2, 3]
        pl.DataFrame(values).write_parquet(run_dir / f"{split}_predictions.parquet")
    return run_dir


def _config(root: Path, output: str = "report.json", **extra: str) -> Path:
    lines = [
        "version: 1",
        f"output: {root / output}",
        *[f"{k}: {v}" for k, v in extra.items()],
        "models:",
        "  - name: a",
        f"    predictions: {root / 'a'}",
        "  - name: b",
        f"    predictions: {root / 'b'}",
    ]
    path = root / "ensemble.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_valid_base_splits(split: Path, data_config: dict | None = None):
    config = data_config or {}
    bases = {
        "train": pl.DataFrame({
            "spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20],
            "base_inchikey": ["TRAIN_A", "TRAIN_A", "TRAIN_B"],
            "precursor_mz": [10.0, 10.0, 20.0], "canonical_mass": [10.0, 10.0, 20.0],
        }),
        "val": pl.DataFrame({
            "spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20],
            "base_inchikey": ["A", "A", "B"],
            "precursor_mz": [10.0, 10.0, 20.0], "canonical_mass": [10.0, 10.0, 20.0],
        }),
        "test": pl.DataFrame({
            "spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20],
            "base_inchikey": ["C", "C", "D"],
            "precursor_mz": [10.0, 10.0, 20.0], "canonical_mass": [10.0, 10.0, 20.0],
        }),
    }
    assignments = {}
    fold_rows = []
    fold_molecules = []
    for fold, split_name in enumerate(("train", "val", "test")):
        base = bases[split_name]
        base.write_parquet(split / f"{split_name}_base.parquet")
        keys = base["base_inchikey"].unique().to_list()
        assignments.update({str(key): fold for key in keys})
        fold_rows.append(base.height)
        fold_molecules.append(len(keys))
    (split.parent / "universal_class_policy.json").write_text(json.dumps({
        "schema": CANONICAL_MASS_POLICY_VERSION,
        "mass_source": "minimum_precursor_mz_per_molecule",
        "fingerprint": universal_policy_fingerprint(config, FLAT_CLASSES, CLASS_TO_TOPLEVEL),
    }))
    if config:
        counts = {"molecules": 6, "spectra": 9, "fold_molecules": fold_molecules, "fold_spectra": fold_rows}
        outcome = {
            "outcome": "bitbirch", "molecule_count": 6, "cluster_count": 1,
            "fold_counts": fold_molecules, "bitbirch_fold_counts": fold_molecules,
            "fold_relative_errors": {}, "local_seed": int(config["splitting_seed"]),
            "large_cluster_count": 0, "small_cluster_count": 1,
            "large_cluster_molecules": 0, "small_cluster_molecules": 6,
        }
        payload = {
            "molecule_key": "base_inchikey", "splitting_config": {
                "seed": int(config["splitting_seed"]), "test_fraction": float(config["test_fraction"]),
                "validate_fraction": float(config["val_fraction"]), "bitbirch_threshold": float(config["bitbirch_threshold"]),
                "bitbirch_fp_kind": config["bitbirch_fp_kind"], "bitbirch_fp_size": int(config["bitbirch_fp_size"]),
                "bitbirch_branching_factor": int(config["bitbirch_branching_factor"]), "bitbirch_tolerance": float(config["bitbirch_tolerance"]),
            }, "flat_classes": list(FLAT_CLASSES), "class_order_digest": class_order_digest(list(FLAT_CLASSES)),
            "annotation_width": len(FLAT_CLASSES),
            "primary_class_rule": "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index",
            "fallback_contract": "positive strata only may use random fallback; negative clusters remain whole",
            "ordering_contract": "primary-class-v2: clusters >3% of each molecule stratum are processed first in descending size with stable cluster-ID tiebreak; clusters <=3% are seed-permuted; greedy largest-deficit allocation; whole clusters",
            "subset_counts": {"negative": counts}, "subset_outcomes": {"negative": outcome},
            "totals": counts, "assignment_digest": assignment_digest(assignments),
        }
        publish(payload, split)


def _setup(tmp_path: Path):
    data_config = _canonical_data_config(tmp_path)
    split = resolve_requested_split_dir(
        tmp_path / "lmdb",
        SimpleNamespace(**data_config),
        tmp_path / "library.mgf",
    )
    split.mkdir(parents=True)
    _write_valid_base_splits(split, data_config)
    # The shared target parquet is the authoritative validity source.  Keep its
    # metadata explicit so tests never rely on FLAT_CLASSES ordering.
    (tmp_path / "class_stats.json").write_text(json.dumps({"class_names": ["c"]}))
    target = split / "all_classes"
    target.mkdir()
    (target / "classes.json").write_text(json.dumps({"train_annotation": "all_classes", "classes": ["c"]}))
    for split_name in ("train", "val", "test"):
        pl.DataFrame({"spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20], "possible_targets": [[1.0], [1.0], [1.0]]}).write_parquet(target / f"{split_name}.parquet")
    _make_run(tmp_path, "a", split, offset=0.0)
    _make_run(tmp_path, "b", split, offset=0.1)
    return split


def _write_target_child(split_dir: Path, name: str, possible_targets: list[list[bool]]) -> Path:
    child = split_dir / name
    child.mkdir()
    (child / "classes.json").write_text(json.dumps({"train_annotation": "all_classes", "classes": ["c"]}))
    for split_name in ("train", "val", "test"):
        pl.DataFrame({
            "spectrum_id": [1, 2, 3],
            "mol_label": [10, 10, 20],
            "possible_targets": possible_targets,
        }).write_parquet(child / f"{split_name}.parquet")
    return child


def test_target_mask_unanimous_provenance_hint_selects_nonfirst_candidate(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    first = _write_target_child(split, "a_candidate", [[True], [True], [True]])
    selected = _write_target_child(split, "z_candidate", [[False], [False], [True]])

    _, target_dir, _ = _build_shared_masks(
        split,
        ["c"],
        "all_classes",
        {"mlp": selected, "tabpfn": selected},
    )

    assert first < selected
    assert target_dir == selected.resolve()


def test_target_mask_equivalent_candidates_are_accepted(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    first = _write_target_child(split, "a_candidate", [[True], [True], [False]])
    second = _write_target_child(split, "z_candidate", [[True], [True], [False]])

    _, target_dir, _ = _build_shared_masks(split, ["c"], "all_classes")

    assert target_dir == first.resolve()
    assert second.is_dir()


def test_target_mask_differing_candidates_without_hint_fail_with_diagnostics(tmp_path):
    split = tmp_path / "split"
    split.mkdir()
    first = _write_target_child(split, "a_candidate", [[True], [True], [True]])
    second = _write_target_child(split, "z_candidate", [[True], [True], [False]])

    with pytest.raises(ValueError, match="Ambiguous target directories") as exc:
        _build_shared_masks(split, ["c"], "all_classes")

    message = str(exc.value)
    assert str(first) in message
    assert str(second) in message
    assert "possible_targets" in message


def test_removed_external_split_provenance_is_rejected(tmp_path):
    data = _canonical_data_config(tmp_path)
    data["existing_split_dir"] = str(tmp_path / "external")
    with pytest.raises(ValueError, match="existing_split_dir"):
        from src.data.run_dir_manager import resolve_split_dir_from_saved_configs
        resolve_split_dir_from_saved_configs(data, {"train_annotation": "all_classes"})


@pytest.mark.parametrize("classifier_type", ["mlp", "xgboost", "random_forest", "tabicl", "tabfm"])
@pytest.mark.parametrize("pooled", [False, True])
def test_supported_non_tabpfn_classifier_predictions_load_for_both_id_modes(
    tmp_path, classifier_type, pooled
):
    split = _setup(tmp_path)
    run_dir = _make_run(
        tmp_path,
        f"{classifier_type}_{'pooled' if pooled else 'unpooled'}",
        split,
        pooled=pooled,
        classifier_type=classifier_type,
    )
    masks, _, _ = _build_shared_masks(split, ["c"], "all_classes")

    normalized, metadata = load_model(
        run_dir.name,
        ModelConfig(run_dir.name, run_dir),
        "mean",
        split,
        masks,
    )

    assert normalized.height == 4
    assert set(normalized["base_inchikey"].to_list()) == {"A", "B", "C", "D"}
    assert metadata["classes"] == ["c"]


def test_unknown_classifier_type_fails_with_supported_values(tmp_path):
    split = _setup(tmp_path)
    run_dir = _make_run(tmp_path, "unknown", split, classifier_type="not_a_backend")
    masks, _, _ = _build_shared_masks(split, ["c"], "all_classes")

    with pytest.raises(ValueError, match="supported values are None.*xgboost.*random_forest.*tabicl.*tabfm"):
        load_model("unknown", ModelConfig("unknown", run_dir), "mean", split, masks)


def test_config_defaults_and_strict_keys(tmp_path):
    _setup(tmp_path)
    config = load_config(_config(tmp_path))
    assert config.threshold == 0.5
    assert config.inner_pooling == config.outer_pooling == "mean"
    assert config.overwrite is False
    with pytest.raises(ValueError, match="Unknown ensemble config keys"):
        _config(tmp_path, "bad.json", unknown="true")
        load_config(tmp_path / "ensemble.yaml")
    with pytest.raises(ValueError, match="overwrite must be boolean"):
        _config(tmp_path, "bad_type.json", overwrite="1")
        load_config(tmp_path / "ensemble.yaml")


def test_output_overwrite_requires_opt_in_and_replaces_all_artifacts(tmp_path, monkeypatch):
    _setup(tmp_path)
    config_path = _config(tmp_path, "report.json")
    config = load_config(config_path)
    artifacts = (
        config.output,
        config.output.with_suffix(".predictions.parquet"),
        config.output.with_suffix(".metrics.json"),
        config.output.with_suffix(".metadata.json"),
    )
    for artifact in artifacts:
        artifact.write_text("sentinel")
    artifacts[2].write_text(json.dumps({"sentinel": "metrics"}))
    artifacts[3].write_text(json.dumps({"sentinel": "metadata"}))

    monkeypatch.setattr(sys, "argv", ["compare_finetuned_models", "--config", str(config_path)])
    with pytest.raises(FileExistsError, match="set overwrite: true"):
        main()

    overwrite_path = _config(tmp_path, "report.json", overwrite="true")
    monkeypatch.setattr(sys, "argv", ["compare_finetuned_models", "--config", str(overwrite_path)])
    assert main() == 0
    assert json.loads(artifacts[0].read_text())["version"] == 1
    assert all(artifact.stat().st_size > 0 for artifact in artifacts)
    assert artifacts[1].read_bytes() != b"sentinel"
    metrics = json.loads(artifacts[2].read_text())
    metadata = json.loads(artifacts[3].read_text())
    assert "sentinel" not in metrics
    assert "sentinel" not in metadata
    assert "models" in metrics
    assert {"macro", "global"}.issubset(metrics["models"]["a"]["val"])
    assert {"macro", "global"}.issubset(metrics["ensemble"]["test"])
    report = json.loads(artifacts[0].read_text())
    assert metrics["macro"] == report["metrics"]["macro"]
    assert metrics["macro"]["models"]["a"]["val"] == metrics["models"]["a"]["val"]["macro"]
    assert metrics["macro"]["models"]["a"]["test"] == metrics["models"]["a"]["test"]["macro"]
    assert metrics["macro"]["ensemble"]["val"] == metrics["ensemble"]["val"]["macro"]
    assert metrics["macro"]["ensemble"]["test"] == metrics["ensemble"]["test"]["macro"]
    assert "target_classes" in metadata


def test_relative_config_paths_use_project_root_not_config_location(tmp_path):
    config_text = """version: 1
output: reports/ensemble/result.json
models:
  - name: a
    predictions: logs/model_a
  - name: b
    predictions: logs/model_b
"""
    first = tmp_path / "configs" / "first" / "ensemble.yaml"
    second = tmp_path / "configs" / "second" / "ensemble.yaml"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text(config_text)
    second.write_text(config_text)

    first_config = load_config(first)
    second_config = load_config(second)

    assert first_config == second_config
    assert first_config.output == (PROJECT_ROOT / "reports/ensemble/result.json").resolve()
    assert [model.predictions for model in first_config.models] == [
        (PROJECT_ROOT / "logs/model_a").resolve(),
        (PROJECT_ROOT / "logs/model_b").resolve(),
    ]


def test_stable_molecule_pooling_and_report(tmp_path):
    _setup(tmp_path)
    result = run(load_config(_config(tmp_path)))
    canonical = result["canonical"]
    assert canonical.filter(pl.col("source") == "ensemble").height == 4
    assert set(canonical["base_inchikey"].to_list()) == {"A", "B", "C", "D"}


def test_array_possible_targets_masks_are_supported(tmp_path):
    split = _setup(tmp_path)
    target = split / "all_classes"
    for split in ("train", "val", "test"):
        path = target / f"{split}.parquet"
        frame = pl.read_parquet(path).with_columns(
            pl.col("possible_targets").cast(pl.Array(pl.Float32, 1))
        )
        frame.write_parquet(path)
    result = run(load_config(_config(tmp_path, "array_masks.json")))
    assert result["canonical"].filter(pl.col("source") == "ensemble").height == 4


def test_legacy_predictions_without_valid_columns_use_shared_possible_targets(tmp_path):
    _setup(tmp_path)
    for name in ("a", "b"):
        for split in ("val", "test"):
            path = tmp_path / name / f"{split}_predictions.parquet"
            pl.read_parquet(path).drop("valid_c").write_parquet(path)
    result = run(load_config(_config(tmp_path, "legacy.json")))
    assert result["canonical"].filter(pl.col("source") == "ensemble").select("valid").to_series().all()


def test_mixed_validity_artifacts_use_same_shared_mask(tmp_path):
    _setup(tmp_path)
    for split in ("val", "test"):
        path = tmp_path / "b" / f"{split}_predictions.parquet"
        pl.read_parquet(path).drop("valid_c").write_parquet(path)
    result = run(load_config(_config(tmp_path, "mixed_valid.json")))
    sources = result["canonical"].filter(pl.col("source").is_in(["a", "b"]))
    assert sources.group_by("source").agg(pl.col("valid").n_unique()).select("valid").to_series().to_list() == [1, 1]


def test_class_specific_shared_masks_control_metrics(tmp_path):
    split = _setup(tmp_path)
    target = split / "all_classes"
    pl.DataFrame({"spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20], "possible_targets": [[1.0], [1.0], [0.0]]}).write_parquet(target / "val.parquet")
    for name in ("a", "b"):
        path = tmp_path / name / "val_predictions.parquet"
        pl.read_parquet(path).drop("valid_c").write_parquet(path)
    result = run(load_config(_config(tmp_path, "class_mask.json")))
    assert result["report"]["metrics"]["models"]["a"]["val"]["c"]["n_samples"] == 1


def test_supplied_validity_mismatch_with_shared_possible_targets_fails(tmp_path):
    split = _setup(tmp_path)
    target = split / "all_classes"
    pl.DataFrame({"spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20], "possible_targets": [[1.0], [1.0], [0.0]]}).write_parquet(target / "val.parquet")
    with pytest.raises(ValueError, match="supplied valid mask disagrees"):
        run(load_config(_config(tmp_path, "mask_mismatch.json")))


def test_compare_reports_model_split_mapping_when_masks_cannot_be_shared(tmp_path, capsys):
    _setup(tmp_path)
    other_root = tmp_path / "other_root"
    other_data = _canonical_data_config(other_root)
    other = resolve_requested_split_dir(
        other_root / "lmdb",
        SimpleNamespace(**other_data),
        other_root / "library.mgf",
    )
    other.mkdir(parents=True)
    _write_valid_base_splits(other, other_data)
    payload = json.loads((tmp_path / "b" / "configs_used.json").read_text())
    payload["data_config"] = other_data
    (tmp_path / "b" / "configs_used.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="different split directories") as exc:
        run(load_config(_config(tmp_path, "mismatch.json")))
    message = str(exc.value)
    output = capsys.readouterr().out
    assert "a:" in message and "b:" in message
    assert "NOTICE: models use different resolved split directories" in output
    assert str(other) in output


def _write_identity_predictions(run_dir: Path, ids: list[int]) -> None:
    run_dir.mkdir()
    for split in ("val", "test"):
        pl.DataFrame({"spectrum_id": ids, "target_c": [1] * len(ids), "prob_c": [0.5] * len(ids)}).write_parquet(
            run_dir / f"{split}_predictions.parquet"
        )


def test_weighted_test_only(tmp_path):
    _setup(tmp_path)
    cfg = load_config(_config(tmp_path, "weighted.json", weight_by_val_f1="true"))
    result = run(cfg)
    assert "test_weighted" in result["report"]["metrics"]["ensemble"]
    assert "test_weighted" not in result["report"]["metrics"]["ensemble"].get("val", {})
    assert result["report"]["weights"]["c"] == {"a": 0.5, "b": 0.5}
    assert result["report"]["weighting"]["zero_total_validation_f1_classes"] == []


def test_weighted_zero_total_validation_f1_uses_equal_weights_and_is_reported(tmp_path):
    _setup(tmp_path)
    for name in ("a", "b"):
        path = tmp_path / name / "val_predictions.parquet"
        frame = pl.read_parquet(path).with_columns(
            pl.Series("prob_c", [0.1, 0.2, 0.1])
        )
        frame.write_parquet(path)

    result = run(load_config(_config(tmp_path, "zero_f1.json", weight_by_val_f1="true")))

    assert "test_weighted" in result["report"]["metrics"]["ensemble"]
    assert result["report"]["weights"]["c"] == {"a": 0.5, "b": 0.5}
    weighting = result["report"]["weighting"]
    assert weighting["zero_total_validation_f1_policy"] == "equal_normalized_weights"
    assert weighting["zero_total_validation_f1_classes"] == ["c"]
    assert result["metadata"]["weighting"] == weighting


def test_weighted_positive_validation_f1_uses_class_specific_normalized_values(tmp_path):
    _setup(tmp_path)
    path = tmp_path / "b" / "val_predictions.parquet"
    pl.read_parquet(path).with_columns(
        pl.Series("prob_c", [0.8, 0.2, 0.8])
    ).write_parquet(path)

    result = run(load_config(_config(tmp_path, "positive_f1.json", weight_by_val_f1="true")))

    assert result["report"]["weights"]["c"]["a"] == pytest.approx(0.6)
    assert result["report"]["weights"]["c"]["b"] == pytest.approx(0.4)
    assert result["report"]["weighting"]["zero_total_validation_f1_classes"] == []


def test_pooled_predictions_use_base_key(tmp_path):
    _setup(tmp_path)
    pooled = _make_run(tmp_path, "pooled", tmp_path / "split", pooled=True)
    for split in ("val", "test"):
        pl.DataFrame({"mol_label": [10, 20], "target_c": [1, 0], "prob_c": [0.85, 0.2], "valid_c": [True, True]}).write_parquet(pooled / f"{split}_predictions.parquet")
    path = tmp_path / "ensemble_pooled.yaml"
    path.write_text(f"""version: 1
output: {tmp_path / 'pooled.json'}
models:
  - name: a
    predictions: {tmp_path / 'a'}
  - name: pooled
    predictions: {pooled}
""")
    result = run(load_config(path))
    pooled_rows = result["canonical"].filter(pl.col("source") == "pooled")
    assert pooled_rows.height == 4
    assert set(pooled_rows["base_inchikey"].to_list()) == {"A", "B", "C", "D"}


def test_model_class_subset_uses_superset_target_child_masks(tmp_path):
    split = _setup(tmp_path)
    (tmp_path / "class_stats.json").write_text(json.dumps({"class_names": ["c", "d"]}))
    target = split / "all_classes"
    (target / "classes.json").write_text(json.dumps({"train_annotation": "all_classes", "classes": ["c", "d"]}))
    for split_name in ("train", "val", "test"):
        pl.DataFrame({
            "spectrum_id": [1, 2, 3],
            "mol_label": [10, 10, 20],
            "possible_targets": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        }).write_parquet(target / f"{split_name}.parquet")
    for name in ("a", "b"):
        payload = json.loads((tmp_path / name / "configs_used.json").read_text())
        payload["training_config"]["target_classes"] = ["c"]
        (tmp_path / name / "configs_used.json").write_text(json.dumps(payload))
        for split_name in ("val", "test"):
            path = tmp_path / name / f"{split_name}_predictions.parquet"
            pl.read_parquet(path).drop("valid_c").write_parquet(path)
    result = run(load_config(_config(tmp_path, "subset.json")))
    assert result["metadata"]["target_classes"] == ["c", "d"]
    assert result["report"]["metrics"]["models"]["a"]["val"]["c"]["n_samples"] == 1


def test_mixed_models_match_classes_as_sets_and_map_manifest_columns(tmp_path):
    split = _setup(tmp_path)
    (tmp_path / "class_stats.json").write_text(json.dumps({"class_names": ["a", "z"]}))
    target = split / "all_classes"
    (target / "classes.json").write_text(json.dumps({"train_annotation": "all_classes", "classes": ["a", "z"]}))
    for split_name in ("train", "val", "test"):
        pl.DataFrame({"spectrum_id": [1, 2, 3], "mol_label": [10, 10, 20], "possible_targets": [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]}).write_parquet(target / f"{split_name}.parquet")
    for name in ("a", "b"):
        payload = json.loads((tmp_path / name / "configs_used.json").read_text())
        payload["training_config"]["target_classes"] = ["a", "z"]
        (tmp_path / name / "configs_used.json").write_text(json.dumps(payload))
    mlp = tmp_path / "a"
    for split in ("val", "test"):
        pl.DataFrame({
            "spectrum_id": [1, 2, 3],
            "target_a": [1, 1, 0],
            "prob_a": [0.2, 0.2, 0.4],
            "valid_a": [True, True, True],
            "target_z": [0, 0, 1],
            "prob_z": [0.8, 0.8, 0.6],
            "valid_z": [True, True, True],
        }).write_parquet(mlp / f"{split}_predictions.parquet")

    tab = tmp_path / "tab_ordered"
    tab.mkdir()
    source = json.loads((tmp_path / "b" / "configs_used.json").read_text())
    source["model_config"]["classifier"] = {"classifier_type": "tabpfn", "output_mode": "independent_binary"}
    (tab / "configs_used.json").write_text(json.dumps(source))
    (tab / "tabpfn_manifest.json").write_text(json.dumps({
        "schema": "tabpfn_independent_binary",
        "mode": "independent_binary",
        "target_order": ["z", "a"],
        "id_col_name": "spectrum_id",
        "complete": True,
    }))
    tab_predictions = []
    for split in ("val", "test"):
        tab_predictions.append(pl.DataFrame({
            "split": [split] * 3,
            "spectrum_id": [1, 2, 3],
            # The manifest order is z, a; values must still be aligned by name.
            "label_z": [0, 0, 1],
            "prob_z": [0.6, 0.6, 0.2],
            "valid_z": [True, True, True],
            "label_a": [1, 1, 0],
            "prob_a": [0.4, 0.4, 0.8],
            "valid_a": [True, True, True],
        }))
    pl.concat(tab_predictions).write_parquet(tab / "predictions.parquet")

    path = tmp_path / "ordered_classes.yaml"
    path.write_text(f"""version: 1
output: {tmp_path / 'ordered_classes.json'}
models:
  - name: mlp
    predictions: {tmp_path / 'a'}
  - name: tabpfn
    predictions: {tab}
""")
    result = run(load_config(path))

    assert result["report"]["classes"] == ["a", "z"]
    assert result["metadata"]["models"]["tabpfn"]["manifest"]["target_order"] == ["z", "a"]
    ensemble = result["canonical"].filter(pl.col("source") == "ensemble")
    scores = {
        (row["base_inchikey"], row["class"]): row["score"]
        for row in ensemble.iter_rows(named=True)
    }
    expected = {
        ("A", "a"): 0.3, ("A", "z"): 0.7, ("B", "a"): 0.6, ("B", "z"): 0.4,
        ("C", "a"): 0.3, ("C", "z"): 0.7, ("D", "a"): 0.6, ("D", "z"): 0.4,
    }
    assert scores.keys() == expected.keys()
    for key, value in expected.items():
        assert scores[key] == pytest.approx(value)


def test_independent_binary_tabpfn_manifest(tmp_path):
    _setup(tmp_path)
    tab = tmp_path / "tab"
    tab.mkdir()
    source = json.loads((tmp_path / "b" / "configs_used.json").read_text())
    source["model_config"]["classifier"] = {"classifier_type": "tabpfn", "output_mode": "independent_binary"}
    (tab / "configs_used.json").write_text(json.dumps(source))
    (tab / "tabpfn_manifest.json").write_text(json.dumps({"schema": "tabpfn_independent_binary", "mode": "independent_binary", "target_order": ["c"], "id_col_name": "spectrum_id", "complete": True}))
    pl.DataFrame({"split": ["val", "val", "val", "test", "test", "test"], "spectrum_id": [1, 2, 3, 1, 2, 3], "label_c": [1, 1, 0, 1, 1, 0], "prob_c": [0.9, 0.8, 0.1, 0.9, 0.8, 0.1], "valid_c": [True] * 6}).write_parquet(tab / "predictions.parquet")
    path = tmp_path / "ensemble_tab.yaml"
    path.write_text(f"""version: 1
output: {tmp_path / 'tab.json'}
models:
  - name: a
    predictions: {tmp_path / 'a'}
  - name: tab
    predictions: {tab}
""")
    result = run(load_config(path))
    assert result["metadata"]["models"]["tab"]["manifest"]["mode"] == "independent_binary"


def test_metrics_macro_and_global_respect_class_specific_masks_and_fpr():
    class_a = _metrics(
        pl.DataFrame({"label": [1, 1, 0, 0], "score": [0.9, 0.1, 0.8, 0.2], "valid": [True] * 4}),
        "score",
        0.5,
    )
    class_b = _metrics(
        pl.DataFrame({"label": [1, 0, 1], "score": [0.9, 0.9, 0.1], "valid": [True, False, True]}),
        "score",
        0.5,
    )
    summaries = _aggregate_metrics({"a": class_a, "b": class_b}, 0.5)

    assert class_a["fpr"] == pytest.approx(0.5)
    assert class_a["support_positive"] == 2
    assert class_a["support_negative"] == 2
    assert class_a["n_valid"] == class_a["n_samples"] == 4
    assert summaries["macro"]["n_classes"] == 2
    assert summaries["macro"]["precision"] == pytest.approx((0.5 + 1.0) / 2)
    assert summaries["macro"]["recall"] == pytest.approx((0.5 + 0.5) / 2)
    assert summaries["macro"]["f1"] == pytest.approx((0.5 + (2 / 3)) / 2)
    assert summaries["macro"]["fpr"] == pytest.approx((0.5 + 0.0) / 2)
    assert summaries["global"]["tp"] == 2
    assert summaries["global"]["fp"] == 1
    assert summaries["global"]["fn"] == 2
    assert summaries["global"]["tn"] == 1
    assert summaries["global"]["precision"] == pytest.approx(2 / 3)
    assert summaries["global"]["recall"] == pytest.approx(0.5)
    assert summaries["global"]["f1"] == pytest.approx(4 / 7)
    assert summaries["global"]["fpr"] == pytest.approx(0.5)
    assert summaries["global"]["support_positive"] == 4
    assert summaries["global"]["support_negative"] == 2
    assert summaries["global"]["n_valid"] == summaries["global"]["n_samples"] == 6
    json.dumps(summaries, allow_nan=False)


def test_reserved_class_names_are_rejected_in_discovery_and_aggregation():
    with pytest.raises(ValueError, match=r"Class name 'macro'.*reserved.*global.*macro"):
        _prediction_classes(
            pl.DataFrame({"prob_macro": [0.5], "target_macro": [1]}),
            None,
            Path("predictions.parquet"),
        )

    metric = _metrics(
        pl.DataFrame({"label": [1], "score": [0.9], "valid": [True]}),
        "score",
        0.5,
    )
    with pytest.raises(ValueError, match=r"Class name 'global'.*reserved.*global.*macro"):
        _aggregate_metrics({"global": metric}, 0.5)


def test_empty_metric_summaries_are_json_null():
    summaries = _aggregate_metrics({}, 0.5)
    for scope in ("macro", "global"):
        assert summaries[scope]["n_classes"] == 0
        assert summaries[scope]["n_valid"] == summaries[scope]["n_samples"] == 0
        for metric in ("precision", "recall", "f1", "fpr"):
            assert summaries[scope][metric] is None
    json.dumps(summaries, allow_nan=False)


def test_report_contains_summaries_for_models_ensemble_and_weighted_test(tmp_path):
    _setup(tmp_path)
    result = run(load_config(_config(tmp_path, "summary.json", weight_by_val_f1="true")))
    metrics = result["report"]["metrics"]
    for scope in ("a", "b"):
        for split in ("val", "test"):
            assert {"macro", "global"}.issubset(metrics["models"][scope][split])
    for split in ("val", "test"):
        assert {"macro", "global"}.issubset(metrics["ensemble"][split])
    assert {"macro", "global"}.issubset(metrics["ensemble"]["test_weighted"])
    assert metrics["ensemble"]["test_weighted"]["global"]["n_classes"] == 1
    for scope in ("a", "b"):
        for split in ("val", "test"):
            assert metrics["macro"]["models"][scope][split] == metrics["models"][scope][split]["macro"]
    for split in ("val", "test", "test_weighted"):
        assert metrics["macro"]["ensemble"][split] == metrics["ensemble"][split]["macro"]
    json.dumps(result["report"], allow_nan=False)
