"""End-to-end lifecycle coverage for the real 1,000-spectrum pipeline.

The fixture deliberately keeps every artifact below ``tmp_path``.  This test is
marked ``e2e`` because it runs the actual LMDB preparation, molecule-disjoint
splitter, Lightning finetune, prediction export, and reporting code.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import polars as pl
import pytest

from src.configs.definitions import (
    ClassifierConfig,
    EncoderArchitectureConfig,
    FinetuneDataConfig,
    FinetuneModelConfig,
    FinetuneTrainingConfig,
    MLPHeadConfig,
)
from src.data.lightning_spectral_datamodule import SpectralLightningDataModule
from src.training.trainer import train_from_configs


SOURCE_LIBRARY = Path("data/processed_data/nist_and_open_260705.parquet")
_ALLOWED_PRECURSOR_TYPES = ["[M+H]+", "[M+Na]+", "[M-H]-"]
_BAD_IDS = set(range(10))


def _artifact_state(paths: list[Path]) -> dict[str, tuple[int, str]]:
    """Capture both metadata and content fingerprints for cache artifacts."""
    state: dict[str, tuple[int, str]] = {}
    for path in paths:
        assert path.is_file(), f"Expected cache artifact file is missing: {path}"
        state[str(path)] = (
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return state


def _source_fixture(tmp_path: Path) -> tuple[Path, dict[int, str]]:
    """Create exactly 1,000 clean source rows, then inject ten known failures.

    The source library contains some invalid/inorganic SMILES of its own.  We
    canonicalize a deterministic candidate pool before selecting the 1,000
    source spectra so the injected failures are independently attributable to
    the exercised filtering rules.  Valid exact masses and one row per
    molecule avoid unrelated canonical-mass/ambiguous-DBE drops.
    """
    if not SOURCE_LIBRARY.exists():
        pytest.fail(
            f"Required E2E source parquet is missing: {SOURCE_LIBRARY}. "
            "Build or provide this source library before running 'pixi run test-e2e-fast'."
        )

    source = pl.read_parquet(SOURCE_LIBRARY)
    candidates = source.filter(
        pl.col("smiles").is_not_null(),
        pl.col("precursor_type").is_in(["[M+H]+", "[M-H]-"]),
        pl.col("precursor_mz") <= 900,
        pl.col("exact_mass").is_not_null(),
        pl.col("exact_mass").is_finite(),
        pl.col("exact_mass") > 0,
        pl.col("precursor_formula_array").arr.get(5) == 0,
        pl.col("precursor_formula_array").arr.get(9) == 0,
        pl.col("cleaned_normalized_intensity").list.len() >= 3,
        pl.col("cleaned_fragment_formulas").list.len() >= 3,
        pl.col("is_orbitrap").fill_null(False) | pl.col("is_TOF").fill_null(False),
    ).sample(n=1400, seed=20260705)

    # Use the production sanitizer to remove pre-existing bad source rows,
    # while preserving the original source spectrum rows and their identities.
    from parallel_rdkit import msready_smiles_parallel

    standardized = msready_smiles_parallel(candidates["smiles"].to_list())
    candidates = candidates.with_columns(pl.Series("smiles", standardized)).filter(
        pl.col("smiles").is_not_null()
        & ~pl.col("smiles").is_in(["", "<INORGANIC>"])
    ).unique("base_inchikey", maintain_order=True)
    if candidates.height < 1000:
        pytest.fail(
            f"Source candidate pool has only {candidates.height} valid rows; "
            "cannot construct the required 1,000-spectrum fixture."
        )

    fixture = candidates.sample(n=1000, seed=20260706).with_row_index("spectrum_id")
    fixture = fixture.with_columns(
        pl.col("cleaned_normalized_intensity").list.len().alias("num_clean_peaks")
    )
    assert fixture.height == 1000, f"fixture source rows={fixture.height}, expected exactly 1000"

    # Keep the six required P/N injections on both ion polarities so positive
    # and negative filtering controls are exercised independently.  The final
    # four rows exercise the remaining row-level filters through this actual
    # 1,000-row input rather than a separate synthetic frame.
    fixture = fixture.with_columns(
        pl.when(pl.col("spectrum_id") == 0).then(pl.lit(None, dtype=pl.String))
        .when(pl.col("spectrum_id") == 1).then(pl.lit("not-a-smiles"))
        .otherwise(pl.col("smiles")).alias("smiles"),
        pl.when(pl.col("spectrum_id") == 2).then(pl.lit("bad-positive-precursor"))
        .when(pl.col("spectrum_id") == 3).then(pl.lit("bad-negative-precursor"))
        .otherwise(pl.col("precursor_type")).alias("precursor_type"),
        pl.when(pl.col("spectrum_id").is_in([4, 5])).then(pl.lit(1))
        .otherwise(pl.col("num_clean_peaks")).alias("num_clean_peaks"),
        pl.when(pl.col("spectrum_id") == 6).then(pl.lit(901.0))
        .otherwise(pl.col("precursor_mz")).alias("precursor_mz"),
        pl.when(pl.col("spectrum_id") == 7).then(pl.lit(False))
        .otherwise(pl.col("is_orbitrap")).alias("is_orbitrap"),
        pl.when(pl.col("spectrum_id") == 7).then(pl.lit(False))
        .otherwise(pl.col("is_TOF")).alias("is_TOF"),
        pl.when(pl.col("spectrum_id").is_in([0, 2, 4])).then(pl.lit("P"))
        .when(pl.col("spectrum_id").is_in([1, 3, 5])).then(pl.lit("N"))
        .otherwise(pl.col("ion_mode")).alias("ion_mode"),
    )
    formula_rows = fixture["precursor_formula_array"].to_list()
    for spectrum_id, element_index in ((8, 5), (9, 9)):
        formula = list(formula_rows[spectrum_id])
        formula[element_index] = 1
        formula_rows[spectrum_id] = formula
    fixture = fixture.with_columns(
        pl.Series(
            "precursor_formula_array",
            formula_rows,
            dtype=pl.Array(pl.Int32, shape=(12,)),
        )
    )

    bad_reasons = {
        0: "bad_positive_smiles",
        1: "bad_negative_smiles",
        2: "bad_positive_precursor_type",
        3: "bad_negative_precursor_type",
        4: "bad_positive_peak_count",
        5: "bad_negative_peak_count",
        6: "bad_precursor_mass",
        7: "bad_instrument",
        8: "bad_sodium_formula",
        9: "bad_potassium_formula",
    }
    path = tmp_path / "fixture_1000.parquet"
    fixture.write_parquet(path)
    return path, bad_reasons


def _configs(source_path: Path, lmdb_path: Path):
    data = FinetuneDataConfig(
        formula_length=7,
        annotations_to_generate=["all_classes"],
        filter_ion_mode=None,
        filter_collision_energy=False,
        splitting_method="random",
        splitting_seed=17,
        test_fraction=0.1,
        val_fraction=0.1,
        dataprep_batch_size=256,
        spectral_library_path=str(source_path),
        lmdb_dir=str(lmdb_path),
    )
    architecture = EncoderArchitectureConfig(
        formula_length=7,
        hidden_dim=16,
        depth=1,
        heads=1,
        pooling="cls",
        flex_attention_compile=False,
    )
    model = FinetuneModelConfig(
        encoder_architecture=architecture,
        mask_logic="none",
        use_collision_energy="when_available",
        classifier=ClassifierConfig(
            classifier_type="mlp",
            embedding_source="encoder",
            mlp_head=MLPHeadConfig(hidden_layers_sizes=[8], dropout=0.0),
        ),
    )
    training = FinetuneTrainingConfig(
        epochs=1,
        lr=0.001,
        optimizer="adam",
        batch_size=512,
        precision="32-true",
        early_stop_patience=1,
        min_delta=0.0,
        train_annotation="all_classes",
        target_classes=None,
        use_asl=False,
        use_focal_loss=False,
        load_mode="from_scratch",
    )
    return data, model, training


@pytest.mark.e2e
@pytest.mark.fast
def test_real_1000_spectrum_pipeline_lifecycle(tmp_path, monkeypatch):
    """Run preparation, splitting, finetune, prediction, metrics, and report."""
    source_path, bad_reasons = _source_fixture(tmp_path)
    run_root = tmp_path / "run"
    log_root = tmp_path / "logs"
    monkeypatch.setenv("CUSTOM_LOG_DIR", str(log_root))
    monkeypatch.setenv("CUSTOM_LOG_NAME", "e2e_finetune")
    monkeypatch.delenv("CUSTOM_LOG_VERSION", raising=False)
    monkeypatch.setenv("DISABLE_TORCH_COMPILE", "1")

    data, model, training = _configs(source_path, run_root)
    trainer, lit, dm = train_from_configs(
        data,
        model,
        training,
        stage="finetune",
        spectral_library=source_path,
        lmdb_dir=str(run_root),
    )
    assert trainer is not None and lit is not None and dm is not None

    # Preparation/filter controls: all six injected rows are absent, and all
    # surviving rows satisfy every production row-level filter.  Base splits
    # precede canonical DBE filtering, so their count is not the final target
    # count (canonical filtering may drop additional molecule rows).
    base_paths = [dm.engine.split_dir / f"{split}_base.parquet" for split in ("train", "val", "test")]
    assert all(path.exists() for path in base_paths), f"missing split artifacts: {base_paths}"
    base_frames = {
        split: pl.read_parquet(dm.engine.split_dir / f"{split}_base.parquet")
        for split in ("train", "val", "test")
    }
    prepared = pl.concat(list(base_frames.values()))
    assert prepared.height == 990, (
        f"base rows={prepared.height}, expected 990 after exactly ten injected "
        "row-level failures; source selection should avoid unrelated natural filtering"
    )
    assert not prepared["spectrum_id"].is_in(sorted(_BAD_IDS)).any(), (
        f"injected bad spectrum IDs survived preparation: "
        f"{prepared.filter(pl.col('spectrum_id').is_in(sorted(_BAD_IDS))).to_dicts()}"
    )
    assert prepared["smiles"].null_count() == 0
    assert prepared["precursor_type"].is_in(_ALLOWED_PRECURSOR_TYPES).all()
    assert prepared["num_clean_peaks"].min() >= 3
    assert prepared["precursor_mz"].max() <= 900
    assert (prepared["is_orbitrap"].fill_null(False) | prepared["is_TOF"].fill_null(False)).all()

    # Molecule identity, not spectrum identity, is the split control.
    split_keys = {
        split: set(frame["base_inchikey"].to_list())
        for split, frame in base_frames.items()
    }
    assert split_keys["train"].isdisjoint(split_keys["val"])
    assert split_keys["train"].isdisjoint(split_keys["test"])
    assert split_keys["val"].isdisjoint(split_keys["test"])
    assert all(split_keys[name] for name in split_keys), f"empty molecule split: {split_keys}"

    log_dir = Path(trainer.logger.log_dir)
    assert log_dir.is_relative_to(tmp_path)
    assert log_dir != Path("logs")
    assert (log_dir / "final_metrics.json").exists()
    assert (log_dir / "final_test_metrics.json").exists()
    metrics = json.loads((log_dir / "final_test_metrics.json").read_text())
    assert isinstance(metrics["test"], dict) and metrics["test"], metrics

    prediction_paths = [log_dir / f"{split}_predictions.parquet" for split in ("train", "val", "test")]
    assert all(path.exists() for path in prediction_paths), f"missing predictions: {prediction_paths}"
    prediction_frames = {split: pl.read_parquet(path) for split, path in zip(("train", "val", "test"), prediction_paths)}

    # Canonical DBE filtering happens after the base parquet is written.  Compute
    # its expected surviving labels independently, then require every final
    # target parquet, LMDB, and prediction parquet to agree on rows.
    from src.data.target_generation import _compute_canonical_molecule_table

    canonical = _compute_canonical_molecule_table(
        prepared.select(["mol_label", "smiles", "exact_mass"])
    )
    expected_final = prepared.join(canonical.select("mol_label"), on="mol_label", how="inner")
    expected_frames = {
        split: frame.join(canonical.select("mol_label"), on="mol_label", how="inner")
        for split, frame in base_frames.items()
    }
    expected_ids_by_split = {
        split: set(frame["spectrum_id"].to_list())
        for split, frame in expected_frames.items()
    }
    for split, frame in expected_frames.items():
        expected_ids = frame["spectrum_id"].to_list()
        assert len(expected_ids) == len(set(expected_ids)), (
            f"{split} expected canonical survivor spectrum IDs are not unique: {expected_ids}"
        )
    canonical_drop_count = prepared.height - expected_final.height
    assert canonical_drop_count >= 0, (
        f"canonical DBE filtering increased rows: base={prepared.height}, "
        f"expected_final={expected_final.height}, drops={canonical_drop_count}"
    )

    target_paths = [dm.lmdb_dir / f"{split}.parquet" for split in ("train", "val", "test")]
    assert all(path.exists() for path in target_paths), f"missing target artifacts: {target_paths}"
    target_frames = {split: pl.read_parquet(path) for split, path in zip(("train", "val", "test"), target_paths)}
    from src.data.token_dataloader import LMDBTokenDataset

    lmdb_datasets = {
        split: LMDBTokenDataset(dm.engine.lmdb_paths[split], data)
        for split in ("train", "val", "test")
    }
    lmdb_id_lists_by_split = {
        split: [
            int(sample["spectrum_id"])
            for sample in dataset._read_batch_raw(list(range(len(dataset))))
        ]
        for split, dataset in lmdb_datasets.items()
    }
    lmdb_ids_by_split = {
        split: set(ids) for split, ids in lmdb_id_lists_by_split.items()
    }
    target_total = sum(frame.height for frame in target_frames.values())
    assert target_total == expected_final.height, (
        f"Final target rows disagree with canonical filtering: base={prepared.height}, "
        f"canonical_drops={canonical_drop_count}, expected_final={expected_final.height}, "
        f"target_total={target_total}"
    )
    for split in ("train", "val", "test"):
        target = target_frames[split]
        predictions = prediction_frames[split]
        lmdb_count = len(lmdb_datasets[split])
        assert target.height == lmdb_count == predictions.height, (
            f"{split} row-count mismatch: target={target.height}, LMDB={lmdb_count}, "
            f"predictions={predictions.height}; canonical_drops={canonical_drop_count}"
        )
        target_ids = target["spectrum_id"].to_list()
        prediction_ids = predictions["spectrum_id"].to_list()
        assert len(target_ids) == len(set(target_ids)), f"{split} target spectrum IDs are not unique"
        assert len(prediction_ids) == len(set(prediction_ids)), f"{split} prediction spectrum IDs are not unique"
        assert len(lmdb_id_lists_by_split[split]) == len(lmdb_ids_by_split[split]), (
            f"{split} LMDB spectrum IDs are not unique"
        )
        assert expected_ids_by_split[split] == set(target_ids), (
            f"{split} expected canonical survivor/target spectrum IDs disagree: "
            f"expected={sorted(expected_ids_by_split[split])}, target={sorted(set(target_ids))}"
        )
        assert expected_ids_by_split[split] == lmdb_ids_by_split[split], (
            f"{split} expected canonical survivor/LMDB spectrum IDs disagree: "
            f"expected={sorted(expected_ids_by_split[split])}, lmdb={sorted(lmdb_ids_by_split[split])}"
        )
        assert expected_ids_by_split[split] == set(prediction_ids), (
            f"{split} expected canonical survivor/prediction spectrum IDs disagree: "
            f"expected={sorted(expected_ids_by_split[split])}, predictions={sorted(set(prediction_ids))}"
        )

    test_predictions = prediction_frames["test"]
    target_columns = [column for column in test_predictions.columns if column.startswith("target_")]
    supported_classes = []
    for target_column in target_columns:
        positive_support = int(test_predictions[target_column].sum())
        if positive_support > 0:
            supported_classes.append((target_column.removeprefix("target_"), positive_support))
    assert supported_classes, (
        f"No report target has positive support in test predictions; target columns={target_columns}"
    )
    target_choice = next(
        ((cls, support) for cls, support in supported_classes if support < test_predictions.height),
        supported_classes[0],
    )
    target_class, target_support = target_choice
    assert f"prob_{target_class}" in test_predictions.columns
    assert f"pred_{target_class}" in test_predictions.columns

    # Independently calculate the report's confusion matrix and metrics from
    # the exported prediction rows; do not use the reporting implementation to
    # derive these expected values.
    y_true = [int(value) for value in test_predictions[f"target_{target_class}"].to_list()]
    y_pred = [int(value) for value in test_predictions[f"pred_{target_class}"].to_list()]
    tp = sum(actual == 1 and predicted == 1 for actual, predicted in zip(y_true, y_pred))
    fp = sum(actual == 0 and predicted == 1 for actual, predicted in zip(y_true, y_pred))
    tn = sum(actual == 0 and predicted == 0 for actual, predicted in zip(y_true, y_pred))
    fn = sum(actual == 1 and predicted == 0 for actual, predicted in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    beta = 2.0
    beta_squared = beta * beta
    fbeta = (
        (1.0 + beta_squared) * precision * recall / (beta_squared * precision + recall)
        if beta_squared * precision + recall
        else 0.0
    )

    # Exercise the real reporting CLI (not only report.write_csv) against the
    # produced test predictions and retain its machine-readable output.
    report_config = tmp_path / "report.yaml"
    report_config.write_text(f"target_classes:\n  - {target_class}\nfbeta_beta: 2.0\n")
    report_path = log_dir / "test_class_metrics.csv"
    cli = subprocess.run(
        [
            sys.executable,
            str(Path("scripts/evaluate_finetuned_class_metrics.py")),
            str(log_dir),
            str(report_config),
            "--split",
            "test",
            "--output",
            str(report_path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, f"report CLI failed (stderr={cli.stderr!r}, stdout={cli.stdout!r})"
    assert "Wrote CSV metrics to" in cli.stdout
    report = pl.read_csv(report_path)
    assert report.height == 3  # class + micro + macro rows
    assert set(report["scope"].to_list()) == {"class", "micro_all_classes", "macro_all_classes"}
    class_report = report.filter(pl.col("scope") == "class")
    assert class_report.height == 1 and class_report["class"][0] == target_class
    assert int(class_report["support_positive"][0]) == target_support
    assert int(class_report["support_negative"][0]) == test_predictions.height - target_support
    expected_report_metrics = {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fbeta_2": fbeta,
    }
    for scope in ("class", "micro_all_classes", "macro_all_classes"):
        scope_report = report.filter(pl.col("scope") == scope)
        assert scope_report.height == 1, f"expected one report row for scope={scope}: {report}"
        for metric, expected in expected_report_metrics.items():
            actual = scope_report[metric][0]
            if metric in {"tp", "fp", "tn", "fn"}:
                assert int(actual) == expected, (
                    f"{scope} {metric} disagrees with independently calculated prediction export"
                )
            else:
                assert actual == pytest.approx(expected), (
                    f"{scope} {metric} disagrees with independently calculated prediction export"
                )
    assert report_path.exists() and report_path.stat().st_size > 0

    # A second datamodule reuses the same private cache/split artifacts rather
    # than creating shared/global paths or a fresh split identity.  Compare both
    # mtimes and content hashes so a hidden rebuild cannot pass this check.
    split_dir_before = dm.engine.split_dir
    cache_paths = base_paths + target_paths + [dm.engine.lmdb_paths[split] for split in ("train", "val", "test")]
    cache_before = _artifact_state(cache_paths)
    second_data, second_model, _ = _configs(source_path, run_root)
    dm2 = SpectralLightningDataModule(
        spectral_library_path=source_path,
        pubchem_path=None,
        data_config=second_data,
        mask_logic=second_model.mask_logic,
        test_fraction=second_data.test_fraction,
        val_fraction=second_data.val_fraction,
        batch_size=training.batch_size,
        lmdb_dir=str(run_root),
        train_annotation="all_classes",
    )
    dm2.prepare_data()
    dm2.setup()
    cache_after = _artifact_state(cache_paths)
    assert cache_after == cache_before, (
        f"Cache artifacts changed during reuse: before={cache_before}, after={cache_after}"
    )
    assert dm2.engine.split_dir == split_dir_before
    assert dm2.engine.split_dir.is_relative_to(tmp_path)
    assert dm2.engine.split_dir == dm.engine.split_dir
    assert dm2.engine.split_meta == dm.engine.split_meta

    # The terminal finally in train_from_configs must leave no persistent
    # loader registry entries or worker diagnostics behind.
    assert dm.registered_loader_count == 0
    assert dm.engine.registered_loader_diagnostics() == []
    assert dm2.registered_loader_count == 0
    dm2.teardown()
    assert dm2.engine.registered_loader_diagnostics() == []

    # Keep the reason map in the assertion context for useful failure output.
    assert bad_reasons == {
        0: "bad_positive_smiles",
        1: "bad_negative_smiles",
        2: "bad_positive_precursor_type",
        3: "bad_negative_precursor_type",
        4: "bad_positive_peak_count",
        5: "bad_negative_peak_count",
        6: "bad_precursor_mass",
        7: "bad_instrument",
        8: "bad_sodium_formula",
        9: "bad_potassium_formula",
    }
