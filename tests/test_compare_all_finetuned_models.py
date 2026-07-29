import json
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl

import pytest

import scripts.compare_all_finetuned_models as all_ensembles
from scripts.compare_all_finetuned_models import load_config, main, run
from scripts.compare_finetuned_models import load_config as load_legacy_config
from tests.test_compare_finetuned_models import _make_run, _setup


def _all_config(root: Path, *, output: str = "all.json", overwrite: bool = True, weighted: bool = True, outer: str = "mean", model_names: tuple[str, ...] = ("a", "b", "c")) -> Path:
    path = root / "all.yaml"
    models = "\n".join(
        f"  - name: {name}\n    predictions: {root / name}" for name in model_names
    )
    path.write_text(
        f"""version: 1
threshold: 0.5
inner_pooling: mean
outer_pooling: {outer}
weight_by_val_f1: {'true' if weighted else 'false'}
overwrite: {'true' if overwrite else 'false'}
output: {root / output}
models:
{models}
"""
    )
    return path


def test_n1_configuration_enumerates_its_singleton_without_relaxing_legacy_loader(tmp_path):
    _setup(tmp_path)
    config_path = _all_config(tmp_path, model_names=("a",))
    with pytest.raises(ValueError, match="at least 2 entries"):
        load_legacy_config(config_path)

    report = run(load_config(config_path))
    assert [item["models"] for item in report["ensembles"]] == [["a"]]
    assert report["ensembles"][0]["weights"]["c"] == {"a": 1.0}


def test_all_nonempty_subsets_include_singletons_and_compact_metrics(tmp_path):
    split = _setup(tmp_path)
    _make_run(tmp_path, "c", split, offset=0.2)

    report = run(load_config(_all_config(tmp_path)))

    assert [item["models"] for item in report["ensembles"]] == [
        ["a"], ["b"], ["c"], ["a", "b"], ["a", "c"], ["b", "c"], ["a", "b", "c"]
    ]
    assert [item["enumeration_index"] for item in report["ensembles"]] == list(range(7))
    for item in report["ensembles"]:
        assert set(item["metrics"]) == {"unweighted", "validation_f1_weighted"}
        for weighting in item["metrics"].values():
            assert set(weighting) == {"val", "test"}
            for split_metrics in weighting.values():
                assert set(split_metrics) == {"macro", "global"}
                assert set(split_metrics["macro"]) == {"f1", "precision", "recall"}
                assert set(split_metrics["global"]) == {"f1", "precision", "recall"}
        assert "zero_total_validation_f1_classes" in item["weighting"]
    assert all(not path.exists() for path in (
        tmp_path / "all.predictions.parquet",
        tmp_path / "all.metrics.json",
        tmp_path / "all.metadata.json",
    ))


def test_singleton_weights_and_zero_f1_fallback_are_reported(tmp_path):
    split = _setup(tmp_path)
    _make_run(tmp_path, "c", split, offset=0.2)
    for name in ("a", "b", "c"):
        for split_name in ("val", "test"):
            path = tmp_path / name / f"{split_name}_predictions.parquet"
            import polars as pl
            frame = pl.read_parquet(path).with_columns(pl.lit(0.1).alias("prob_c"))
            frame.write_parquet(path)

    report = run(load_config(_all_config(tmp_path, output="fallback.json")))
    singleton = report["ensembles"][0]
    assert singleton["weights"]["c"] == {"a": 1.0}
    assert singleton["weighting"]["zero_total_validation_f1_classes"] == ["c"]
    pair = next(item for item in report["ensembles"] if item["models"] == ["a", "b"])
    assert pair["weights"]["c"] == {"a": 0.5, "b": 0.5}


def test_best_selection_references_nonzero_enumeration_index(tmp_path):
    split = _setup(tmp_path)
    import polars as pl

    for split_name in ("val", "test"):
        path = tmp_path / "a" / f"{split_name}_predictions.parquet"
        frame = pl.read_parquet(path).with_columns(pl.lit(0.1).alias("prob_c"))
        frame.write_parquet(path)

    report = run(load_config(_all_config(tmp_path, model_names=("a", "b"))))

    assert report["best"]["enumeration_index"] == 1
    best_record = report["ensembles"][report["best"]["enumeration_index"]]
    assert best_record["models"] == report["best"]["models"] == ["b"]
    assert (
        best_record["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"]
        == report["best"]["validation_f1_weighted_macro_val_f1"]
    )
    assert (
        best_record["metrics"]["unweighted"]["val"]["macro"]["f1"]
        == report["best"]["unweighted_macro_val_f1"]
    )
    assert best_record["weights"] == {"c": {"b": 1.0}}


def test_unweighted_validation_f1_is_primary_best_selection_criterion(monkeypatch):
    rows = []
    labels = {"c": [1, 1, 0, 0], "d": [1, 0, 1, 0]}
    scores = {
        "a": {"c": [1.0, 1.0, 1.0, 1.0], "d": [1.0, 1.0, 1.0, 0.0]},
        "b": {"c": [1.0, 1.0, 0.0, 0.0], "d": [1.0, 0.0, 0.0, 1.0]},
    }
    for source, classes_scores in scores.items():
        for split in ("val", "test"):
            for cls in ("c", "d"):
                for index, score in enumerate(classes_scores[cls]):
                    rows.append({
                        "source": source,
                        "split": split,
                        "base_inchikey": f"{cls}{index}",
                        "class": cls,
                        "score": score,
                        "label": labels[cls][index],
                        "valid": True,
                    })
    config = SimpleNamespace(
        outer_pooling="mean",
        weight_by_val_f1=True,
        models=(SimpleNamespace(name="a"), SimpleNamespace(name="b")),
        threshold=0.5,
        version=1,
        inner_pooling="mean",
    )
    monkeypatch.setattr(
        all_ensembles,
        "_load_and_normalize",
        lambda ignored_config: {"canonical": pl.DataFrame(rows), "report": {"classes": ["c", "d"]}},
    )

    report = run(config)

    best = report["best"]
    weighted_pair = next(item for item in report["ensembles"] if item["models"] == ["a", "b"])
    singleton_b = next(item for item in report["ensembles"] if item["models"] == ["b"])
    assert weighted_pair["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"] > singleton_b["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"]
    assert weighted_pair["metrics"]["unweighted"]["val"]["macro"]["f1"] < singleton_b["metrics"]["unweighted"]["val"]["macro"]["f1"]
    assert best["models"] == ["b"]
    assert best["enumeration_index"] == singleton_b["enumeration_index"]


def test_weighted_validation_f1_breaks_unweighted_tie(monkeypatch):
    labels = {"c": [1, 1, 0, 0], "d": [1, 1, 0, 0]}
    scores = {
        "a": {"c": [0, 0, 0, 1], "d": [1, 0, 0, 1]},
        "b": {"c": [1, 1, 0, 1], "d": [0, 0, 1, 0]},
        "c": {"c": [1, 0, 0, 0], "d": [0, 1, 1, 1]},
    }
    rows = []
    for source, classes_scores in scores.items():
        for split in ("val", "test"):
            for cls in ("c", "d"):
                for index, score in enumerate(classes_scores[cls]):
                    rows.append({
                        "source": source,
                        "split": split,
                        "base_inchikey": f"{cls}{index}",
                        "class": cls,
                        "score": score,
                        "label": labels[cls][index],
                        "valid": True,
                    })
    config = SimpleNamespace(
        outer_pooling="mean",
        weight_by_val_f1=True,
        models=tuple(SimpleNamespace(name=name) for name in scores),
        threshold=0.5,
        version=1,
        inner_pooling="mean",
    )
    monkeypatch.setattr(
        all_ensembles,
        "_load_and_normalize",
        lambda ignored_config: {"canonical": pl.DataFrame(rows), "report": {"classes": ["c", "d"]}},
    )

    report = run(config)

    weighted_candidate = next(item for item in report["ensembles"] if item["models"] == ["a", "b"])
    tied_candidate = next(item for item in report["ensembles"] if item["models"] == ["b", "c"])
    assert weighted_candidate["metrics"]["unweighted"]["val"]["macro"]["f1"] == pytest.approx(
        tied_candidate["metrics"]["unweighted"]["val"]["macro"]["f1"]
    )
    assert weighted_candidate["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"] > (
        tied_candidate["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"]
    )
    assert report["best"]["models"] == weighted_candidate["models"]
    assert report["best"]["enumeration_index"] == weighted_candidate["enumeration_index"]


def test_best_selection_and_atomic_overwrite(tmp_path, capsys, monkeypatch):
    split = _setup(tmp_path)
    _make_run(tmp_path, "c", split, offset=0.2)
    config_path = _all_config(tmp_path, output="best.json", overwrite=False)
    output = tmp_path / "best.json"
    output.write_text("sentinel")
    monkeypatch.setattr(sys, "argv", ["compare_finetuned_all", "--config", str(config_path)])
    with pytest.raises(FileExistsError):
        main()

    config_path = _all_config(tmp_path, output="best.json", overwrite=True)
    monkeypatch.setattr(sys, "argv", ["compare_finetuned_all", "--config", str(config_path)])
    assert main() == 0
    printed = capsys.readouterr().out
    report = json.loads(output.read_text())
    assert printed.splitlines()[0].startswith("[compare-finetuned-all] best models=")
    assert report["best"]["models"] == ["a"]
    best_record = report["ensembles"][report["best"]["enumeration_index"]]
    assert best_record["models"] == report["best"]["models"]
    assert best_record["enumeration_index"] == report["best"]["enumeration_index"]
    assert output.read_text() != "sentinel"
    assert not (tmp_path / "best.json.tmp").exists()


def test_all_comparison_requires_mean_outer_pooling_and_weighting(tmp_path):
    _setup(tmp_path)
    with pytest.raises(ValueError, match="outer_pooling='mean'"):
        load_config(_all_config(tmp_path, outer="median"))
    with pytest.raises(ValueError, match="weight_by_val_f1=true"):
        load_config(_all_config(tmp_path, weighted=False))
