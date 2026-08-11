from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn

from scripts.evaluate_finetuned_class_metrics import (
    _class_counts,
    _metrics_from_counts,
    evaluate,
)
import src.training.trainer as trainer_module
from src.common_tabpfn import (
    _compute_metrics_at_threshold,
    _compute_split_metrics,
    compute_aggregate_metrics,
    independent_binary_metrics,
)
from src.training.trainer import (
    EpochMetricsLogger,
    FinalMetricsWriter,
    _canonical_mlp_split_metrics,
    _clean_legacy_mlp_metric_artifacts,
    _clean_mlp_artifacts_before_fit,
    _write_canonical_mlp_metrics,
    _gather_test_step_outputs,
)
from src.training.head_pretrain_module import (
    HeadPretrainLitModule,
    _reduce_epoch_loss_totals,
)
from src.training.stage1_module import Stage1LitModule, _reduce_epoch_metric_total
from src.configs.definitions import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
    PretrainHeadTrainingConfig,
)


def _assert_count_contract(record: dict, expected: dict[str, int]) -> None:
    for key, value in expected.items():
        assert record[key] == value
    assert record["tp"] + record["fn"] == record["support_positive"]
    assert record["tn"] + record["fp"] == record["support_negative"]
    assert all(isinstance(record[key], int) for key in ("tp", "fp", "tn", "fn"))


def test_independent_binary_pr_auc_is_ranking_sensitive_and_handles_null_edges() -> None:
    ranking = independent_binary_metrics(
        np.array([1, 1, 0]), np.array([0.9, 0.1, 0.8]), np.ones(3, dtype=bool), 0.5
    )
    assert ranking["pr_auc"] == pytest.approx(5 / 6)
    assert independent_binary_metrics(np.array([0, 0]), np.array([0.1, 0.2]), np.ones(2, dtype=bool), 0.5)["pr_auc"] is None
    assert independent_binary_metrics(np.array([1, 1]), np.array([0.1, 0.2]), np.ones(2, dtype=bool), 0.5)["pr_auc"] == 1.0
    assert independent_binary_metrics(np.array([1]), np.array([np.nan]), np.ones(1, dtype=bool), 0.5)["pr_auc"] is None


def test_mlp_canonical_metrics_match_independent_binary_schema(tmp_path: Path) -> None:
    logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0], [0.0, 0.0]])
    labels = torch.tensor([[1, 0], [0, 1], [1, 1]])
    possible = torch.tensor([[1, 1], [1, 1], [0, 1]], dtype=torch.bool)
    split = _canonical_mlp_split_metrics(logits, labels, possible, ["A", "B"], 0.5)
    _write_canonical_mlp_metrics(tmp_path, {"train": split, "val": split, "test": split})
    per_class = json.loads((tmp_path / "per_class_metrics.json").read_text())
    aggregate = json.loads((tmp_path / "aggregate_metrics.json").read_text())
    expected_keys = {
        "valid_count", "n_valid", "support_positive", "support_negative",
        "tp", "fp", "tn", "fn", "precision", "recall", "f1",
        "specificity", "auroc", "pr_auc", "log_loss",
    }
    assert set(per_class["A"]["train"]) == expected_keys
    assert aggregate["per_class"] == per_class
    assert set(aggregate["macro"]["test"]) == {"precision", "recall", "f1", "specificity", "auroc", "pr_auc", "log_loss"}
    assert per_class["A"]["train"]["valid_count"] == 2
    assert per_class["A"]["train"]["n_valid"] == 2


def test_stale_mlp_metric_artifacts_are_removed(tmp_path: Path) -> None:
    (tmp_path / "final_metrics.json").write_text("legacy")
    (tmp_path / "final_test_metrics.json").write_text("legacy")
    stale_dir = tmp_path / "per_class_metrics"
    stale_dir.mkdir()
    (stale_dir / "A.csv").write_text("legacy")
    (tmp_path / "per_class_metrics.json").write_text("stale canonical")
    (tmp_path / "aggregate_metrics.json").write_text("stale canonical")
    _clean_legacy_mlp_metric_artifacts(tmp_path)
    assert not (tmp_path / "final_metrics.json").exists()
    assert not (tmp_path / "final_test_metrics.json").exists()
    assert not (tmp_path / "per_class_metrics.json").exists()
    assert not (tmp_path / "aggregate_metrics.json").exists()
    assert not stale_dir.exists()


def test_mlp_startup_cleanup_is_global_zero_only_and_barriered(tmp_path: Path) -> None:
    stale_path = tmp_path / "final_metrics.json"
    stale_path.write_text("legacy")
    barriers: list[str | None] = []

    class FakeStrategy:
        is_global_zero = True

        def barrier(self, name: str | None = None) -> None:
            barriers.append(name)

    _clean_mlp_artifacts_before_fit(SimpleNamespace(strategy=FakeStrategy()), tmp_path)
    assert not stale_path.exists()
    assert barriers == ["mlp_legacy_metric_artifact_cleanup"]

    nonzero_stale_path = tmp_path / "final_test_metrics.json"
    nonzero_stale_path.write_text("legacy")
    barriers.clear()

    class NonzeroStrategy(FakeStrategy):
        is_global_zero = False

    _clean_mlp_artifacts_before_fit(SimpleNamespace(strategy=NonzeroStrategy()), tmp_path)
    assert nonzero_stale_path.exists()
    assert barriers == ["mlp_legacy_metric_artifact_cleanup"]


def test_mlp_canonical_pair_is_absent_when_publication_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0]])
    labels = torch.tensor([[1, 0], [0, 1]])
    possible = torch.ones_like(labels, dtype=torch.bool)
    split = _canonical_mlp_split_metrics(logits, labels, possible, ["A", "B"], 0.5)
    original_replace = trainer_module.os.replace

    def fail_aggregate(source: Path, destination: Path) -> None:
        if Path(destination).name == "aggregate_metrics.json":
            raise OSError("injected aggregate publication failure")
        original_replace(source, destination)

    monkeypatch.setattr(trainer_module.os, "replace", fail_aggregate)
    with pytest.raises(OSError, match="injected aggregate publication failure"):
        _write_canonical_mlp_metrics(tmp_path, {"train": split, "val": split, "test": split})
    assert not (tmp_path / "per_class_metrics.json").exists()
    assert not (tmp_path / "aggregate_metrics.json").exists()
    assert not list(tmp_path.glob(".mlp-metrics-*"))


def test_class_counts_ignore_masked_rows_and_metrics_use_exact_counts() -> None:
    predictions = pl.DataFrame(
        {
            "base_inchikey": ["A", "B", "C", "D", "E"],
            "target_A": [1, 1, 0, 0, 1],
            "pred_A": [1, 0, 1, 0, 1],
            # The final row is not a candidate and must not affect counts.
            "valid_A": [True, True, True, True, False],
        }
    )

    tp, fp, tn, fn, source = _class_counts(predictions, "A", None)
    assert source == "pred_A"
    record = _metrics_from_counts(tp, fp, tn, fn, [2.0])
    _assert_count_contract(record, {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
    assert record["support_positive"] == 2
    assert record["support_negative"] == 2

    split_record = _compute_split_metrics(
        predictions.filter(pl.col("valid_A"))["target_A"].to_numpy(),
        predictions.filter(pl.col("valid_A"))["pred_A"].to_numpy().astype(float),
        0.5,
    )
    assert split_record is not None
    _assert_count_contract(split_record, {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
    assert split_record["pr_auc"] == pytest.approx(0.5)

    threshold_record = _compute_metrics_at_threshold(
        predictions.filter(pl.col("valid_A"))["target_A"].to_numpy(),
        np.array([0.9, 0.1, 0.9, 0.1]),
        0.5,
        beta=2.0,
    )
    assert threshold_record is not None
    _assert_count_contract(threshold_record, {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
    assert threshold_record["pr_auc"] == pytest.approx(0.5)

    for compute in (_compute_split_metrics, _compute_metrics_at_threshold):
        assert compute(np.array([]), np.array([]), 0.5) is None
        assert compute(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)["pr_auc"] is None
        assert compute(np.array([1, 1]), np.array([0.1, 0.2]), 0.5)["pr_auc"] == 1.0


def test_cli_evaluate_emits_one_masked_row_per_class(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pl.DataFrame(
        {
            "base_inchikey": ["A", "B", "C"],
            "target_A": [1, 0, 1],
            "pred_A": [1, 1, 0],
            "valid_A": [True, True, False],
            "target_B": [0, 1, 1],
            "pred_B": [0, 0, 1],
            "valid_B": [True, True, True],
        }
    ).write_parquet(predictions_dir / "test_predictions.parquet")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target_classes: [A, B]\nfbeta_beta: 1.0\n"
    )

    report = evaluate(predictions_dir, config_path, "test")
    assert report.height == 2
    assert report["scope"].to_list() == ["class", "class"]
    assert set(report["class"].to_list()) == {"A", "B"}
    assert "micro_all_classes" not in report["scope"].to_list()
    counts = {
        row["class"]: {key: row[key] for key in ("tp", "fp", "tn", "fn")}
        for row in report.to_dicts()
    }
    assert counts == {
        "A": {"tp": 1, "fp": 1, "tn": 0, "fn": 0},
        "B": {"tp": 1, "fp": 0, "tn": 1, "fn": 1},
    }


def test_class_counts_mean_pool_spectra_per_molecule() -> None:
    predictions = pl.DataFrame(
        {
            "base_inchikey": ["M1", "M1", "M2"],
            "target_A": [1, 1, 0],
            "pred_A": [1, 0, 0],
            "valid_A": [True, True, True],
        }
    )

    tp, fp, tn, fn, source = _class_counts(predictions, "A", None)

    assert source == "pred_A"
    # M1 is one molecule: mean([1, 0]) == 0.5 and therefore predicts positive.
    _assert_count_contract(_metrics_from_counts(tp, fp, tn, fn, [1.0]), {"tp": 1, "fp": 0, "tn": 1, "fn": 0})


def test_probability_scores_are_mean_pooled_before_molecule_threshold(tmp_path: Path) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    pl.DataFrame(
        {
            "base_inchikey": ["M1", "M1", "M2"],
            "target_A": [1, 1, 0],
            # Thresholding each M1 spectrum first would yield one FN and one
            # TP; mean-pooling [0.4, 0.6] first yields one positive molecule.
            "prob_A": [0.4, 0.6, 0.4],
            "valid_A": [True, True, True],
        }
    ).write_parquet(predictions_dir / "test_predictions.parquet")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "target_classes: [A]\nfbeta_beta: 1.0\npositive_threshold: 0.5\n"
    )

    report = evaluate(predictions_dir, config_path, "test")
    record = report.row(0, named=True)

    assert record["prediction_source"] == "prob_A >= 0.5"
    _assert_count_contract(record, {"tp": 1, "fp": 0, "tn": 1, "fn": 0})
    assert record["support_positive"] == 1
    assert record["support_negative"] == 1


def test_aggregate_metrics_is_macro_only() -> None:
    per_class = {
        "A": {
            "val": {
                "precision": 0.5,
                "recall": 0.25,
                "f1": 1 / 3,
                "f4": 0.26,
                "auroc": None,
            }
        },
        "B": {
            "val": {
                "precision": 1.0,
                "recall": 0.5,
                "f1": 2 / 3,
                "f4": 0.55,
                "auroc": 0.75,
            }
        },
    }
    aggregate = compute_aggregate_metrics(per_class, ["val"])
    assert set(aggregate["val"]) == {"macro", "n_classes_evaluated", "n_classes_skipped"}
    assert "micro" not in json.dumps(aggregate).lower()
    assert aggregate["val"]["n_classes_evaluated"] == 2
    assert aggregate["val"]["macro"]["precision"] == pytest.approx(0.75)

    skipped = compute_aggregate_metrics(
        {"A": {"insufficient_data": True}}, ["val"]
    )
    assert skipped["val"]["macro"] is None
    assert "micro" not in json.dumps(skipped).lower()


def _class_record(tp: int, fp: int, tn: int, fn: int) -> dict:
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
        "precision": 0.5,
        "recall": 0.5,
        "fpr": 0.5,
        "f1": 0.5,
        "fbeta_1.0": 0.5,
    }


def test_epoch_metrics_logger_skips_non_global_zero(tmp_path: Path) -> None:
    module = SimpleNamespace(finalized_epoch_metrics=[{"epoch": 0, "train": {}, "val": {}}])
    log_dir = tmp_path / "logger"
    log_dir.mkdir()
    trainer = SimpleNamespace(
        logger=SimpleNamespace(log_dir=str(log_dir)),
        is_global_zero=False,
        sanity_checking=False,
    )

    EpochMetricsLogger().on_validation_epoch_end(trainer, module)
    assert not (log_dir / "epoch_metrics.csv").exists()


def test_distributed_loss_reduction_helper_sums_source_owned_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _reduce_epoch_loss_totals(2.5, 3, device=torch.device("cpu")) == (2.5, 3)
    calls = []
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(values: torch.Tensor, **kwargs) -> None:
        calls.append(kwargs["op"])
        values.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    total, weight = _reduce_epoch_loss_totals(2.5, 3, device=torch.device("cpu"))

    assert total == pytest.approx(5.0)
    assert weight == 6
    assert calls == [torch.distributed.ReduceOp.SUM]


def test_head_pretrain_metrics_use_global_torchmetrics_sync() -> None:
    module = HeadPretrainLitModule(
        model=nn.Linear(2, 2),
        training_config=PretrainHeadTrainingConfig(
            target_classes=["A", "B"], fbeta_beta=1.0, precision="32-true"
        ),
        batch_size=2,
        target_indices=[0, 1],
        flat_classes=["A", "B"],
    )
    assert all(
        metric.sync_on_compute
        for split_metrics in module.metrics.values()
        for metric in split_metrics.values()
    )


def test_stage1_metric_reduction_helper_sums_source_owned_totals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _reduce_epoch_metric_total(2.5, 3, device=torch.device("cpu")) == (2.5, 3)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(values: torch.Tensor, **kwargs) -> None:
        values.add_(torch.tensor((4.0, 5.0), dtype=values.dtype, device=values.device))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    total, weight = _reduce_epoch_metric_total(2.5, 3, device=torch.device("cpu"))

    assert total == pytest.approx(6.5)
    assert weight == 8


def test_stage1_history_creates_epoch_csv_from_source_owned_averages(tmp_path: Path) -> None:
    module = Stage1LitModule(
        model_config=PretrainEncoderConfig(mask_logic="none"),
        training_config=PretrainEncoderTrainingConfig(),
        data_config=EncoderPretrainDataConfig(),
        norm_vec_formula_elements=torch.ones(5),
        max_dbe_val=torch.tensor(1.0),
        target_dim=2,
        model=nn.Linear(1, 1),
    )
    module._epoch_metric_totals = {
        "train": {"loss": 6.0},
        "val": {"loss_fp": 4.0},
    }
    module._epoch_metric_weights = {
        "train": {"loss": 2},
        "val": {"loss_fp": 1},
    }
    module._finalize_epoch_metrics()

    trainer = SimpleNamespace(
        current_epoch=0,
        logger=SimpleNamespace(log_dir=str(tmp_path)),
        callback_metrics={"train/loss": 999.0, "val/loss_fp": 999.0},
        sanity_checking=False,
    )
    epoch_logger = EpochMetricsLogger()
    epoch_logger.on_validation_epoch_end(trainer, module)
    epoch_logger.on_fit_end(trainer, module)

    report = pl.read_csv(tmp_path / "epoch_metrics.csv")
    assert report.height == 1
    assert report.row(0, named=True)["train_loss"] == pytest.approx(3.0)
    assert report.row(0, named=True)["val_loss_fp"] == pytest.approx(4.0)


def test_head_pretrain_history_creates_epoch_csv_without_duplicate_fit_drain(tmp_path: Path) -> None:
    config = PretrainHeadTrainingConfig(
        target_classes=["A", "B"], fbeta_beta=1.0, precision="32-true"
    )
    module = HeadPretrainLitModule(
        model=nn.Linear(2, 2),
        training_config=config,
        batch_size=2,
        target_indices=[0, 1],
        flat_classes=["A", "B"],
    )
    # The direct lifecycle test has no attached Trainer; metric values are
    # still finalized by the module, while Lightning's normal log sink is not
    # needed to verify the reporting contract.
    module.log = lambda *args, **kwargs: None
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([[1, 0], [0, 1]])
    trainer = SimpleNamespace(
        current_epoch=0,
        logger=SimpleNamespace(log_dir=str(tmp_path)),
        callback_metrics={},
        is_global_zero=True,
        sanity_checking=False,
    )
    epoch_logger = EpochMetricsLogger()
    train_losses = []
    # This is the real callback ordering: the callback runs before the module
    # hook, then fit-end drains the module-owned finalized snapshot.
    for epoch in range(2):
        object.__setattr__(module, "_trainer", None)
        train_loss = module.training_step((embeddings, labels), epoch)
        module.on_train_epoch_end()
        module.validation_step((embeddings, labels), epoch)
        train_losses.append(float(train_loss.detach().item()))

        trainer.current_epoch = epoch
        module_trainer = SimpleNamespace(current_epoch=epoch, sanity_checking=False)
        object.__setattr__(module, "_trainer", module_trainer)
        epoch_logger.on_validation_epoch_end(trainer, module)
        module.on_validation_epoch_end()
        epoch_logger.on_fit_end(trainer, module)

    # A second fit-end drain must not duplicate the final epoch.
    epoch_logger.on_fit_end(trainer, module)
    csv_path = tmp_path / "epoch_metrics.csv"
    assert csv_path.exists()
    report = pl.read_csv(csv_path)
    assert report.height == 2
    assert report["epoch"].to_list() == [1, 2]
    assert report["train_loss"].to_list() == pytest.approx(train_losses)
    assert report["val_loss"].to_list() == pytest.approx(
        [float(record["val"]["loss"]) for record in module.finalized_epoch_metrics]
    )
    assert "train_f1" in report.columns
    assert "val_fbeta_1.0" in report.columns


def test_final_artifacts_include_best_validation_and_global_test_per_class_counts(
    tmp_path: Path,
) -> None:
    class_names = ["A", "B"]
    epoch_one = {
        "train": {"f1": 0.4, "per_class": {"A": _class_record(1, 2, 3, 4), "B": _class_record(2, 1, 4, 3)}},
        "val": {"fbeta_1.0": 0.6, "per_class": {"A": _class_record(3, 1, 5, 2), "B": _class_record(4, 2, 6, 1)}},
    }
    epoch_two = {
        "train": {"f1": 0.8, "per_class": {"A": _class_record(8, 0, 7, 1), "B": _class_record(7, 1, 8, 0)}},
        "val": {"fbeta_1.0": 0.7, "per_class": {"A": _class_record(9, 0, 8, 1), "B": _class_record(8, 1, 9, 0)}},
    }
    metrics_logger = EpochMetricsLogger()
    checkpoint = ModelCheckpoint(monitor="val/fbeta_1.0", mode="max", filename="best_model")

    class FinalLifecycleModule:
        current_epoch = 0
        training_config = SimpleNamespace(example_hparam=3)
        is_multilabel = True
        target_names = class_names
        fbeta_metric_name = "fbeta_1.0"
        last_epoch_metrics = {"train": {}, "val": {}}

        def __init__(self):
            self.pending_metrics = None
            self.finalized_epoch_metrics = []

        def on_validation_epoch_end(self):
            self.last_epoch_metrics = self.pending_metrics
            self.finalized_epoch_metrics.append({"epoch": self.current_epoch, **self.pending_metrics})

    module = FinalLifecycleModule()
    trainer = SimpleNamespace(
        logger=SimpleNamespace(log_dir=str(tmp_path)),
        callbacks=[checkpoint, metrics_logger],
        callback_metrics={},
        sanity_checking=False,
    )
    for epoch, epoch_metrics in enumerate((epoch_one, epoch_two)):
        trainer.current_epoch = epoch
        module.current_epoch = epoch
        module.pending_metrics = epoch_metrics
        trainer.callback_metrics = {
            "train/f1": epoch_metrics["train"]["f1"],
            "val/fbeta_1.0": epoch_metrics["val"]["fbeta_1.0"],
        }
        metrics_logger.on_validation_epoch_end(trainer, module)
        module.on_validation_epoch_end()

    # A tied later score must not replace the earlier global checkpoint epoch.
    module.finalized_epoch_metrics.append({"epoch": 2, **epoch_two})
    writer = FinalMetricsWriter()
    writer.on_fit_end(trainer, module)
    final_validation = json.loads((tmp_path / "final_metrics.json").read_text())
    assert final_validation["epoch"] == 1
    assert set(final_validation["per_class"]) == set(class_names)
    _assert_count_contract(final_validation["per_class"]["A"]["val"], {"tp": 9, "fp": 0, "tn": 8, "fn": 1})
    _assert_count_contract(final_validation["per_class"]["B"]["train"], {"tp": 7, "fp": 1, "tn": 8, "fn": 0})
    assert "micro" not in json.dumps(final_validation).lower()

    test_metrics = {
        "precision": 0.5,
        "per_class": {
            "A": _class_record(10, 2, 11, 1),
            "B": _class_record(12, 1, 10, 2),
        },
    }
    # Test reports are module-owned and written after on_test_epoch_end;
    # callback-time hooks must not serialize transient state.
    module.finalized_test_metrics = test_metrics
    writer.on_test_end(trainer, module)
    assert not (tmp_path / "final_test_metrics.json").exists()


def test_final_metrics_writer_skips_non_global_zero(tmp_path: Path) -> None:
    writer = FinalMetricsWriter()
    trainer = SimpleNamespace(is_global_zero=False, logger=None)
    module = SimpleNamespace(last_epoch_metrics={"test": {}}, current_epoch=0)

    writer.on_test_end(trainer, module)

    assert not (tmp_path / "final_test_metrics.json").exists()


def test_distributed_test_prediction_gather_keeps_all_rank_shards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local = [{"ids": ["rank0"], "logits": torch.ones(1, 2)}]
    other_rank = [{"ids": ["rank1"], "logits": torch.zeros(1, 2)}]
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def fake_all_gather_object(gathered, outputs) -> None:
        gathered[0] = outputs
        gathered[1] = other_rank

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)

    gathered = _gather_test_step_outputs(local)

    assert [row["ids"][0] for row in gathered] == ["rank0", "rank1"]
