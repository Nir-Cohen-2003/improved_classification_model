from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.threshold_calibration import calibrate_threshold


def canonical_mlp_metrics_from_artifacts(log_dir: str | Path, threshold: float) -> dict[str, dict[str, dict]]:
    """Recompute canonical metrics from the final persisted predictions.

    The prediction parquets are the publication source of truth after threshold
    calibration; metrics captured by Lightning before calibration necessarily
    use the configured training threshold and must not be republished.
    """
    from src.common_tabpfn import independent_binary_metrics

    root = Path(log_dir)
    paths = {split: root / f"{split}_predictions.parquet" for split in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Cannot recompute canonical MLP metrics: required final artifacts are missing={missing!r}.")
    validation = pl.read_parquet(paths["val"])
    probability_columns = sorted(c for c in validation.columns if c.startswith("prob_"))
    if not probability_columns:
        raise ValueError(f"Cannot recompute canonical MLP metrics: validation artifact has no prob_* columns, columns={validation.columns!r}.")
    result: dict[str, dict[str, dict]] = {}
    for split, path in paths.items():
        frame = pl.read_parquet(path)
        split_metrics: dict[str, dict] = {}
        for probability_column in probability_columns:
            suffix = probability_column.removeprefix("prob_")
            label_column = f"target_{suffix}"
            valid_column = f"valid_{suffix}"
            missing_columns = [column for column in (label_column, valid_column, probability_column) if column not in frame.columns]
            if missing_columns:
                raise ValueError(
                    f"Cannot recompute canonical MLP metrics for split={split!r}, class={suffix!r}: "
                    f"missing columns={missing_columns!r}, columns={frame.columns!r}."
                )
            split_metrics[suffix] = independent_binary_metrics(
                frame[label_column].to_numpy(),
                frame[probability_column].to_numpy(),
                frame[valid_column].to_numpy().astype(bool),
                float(threshold),
            )
        result[split] = split_metrics
    return result


def calibrate_mlp_prediction_artifacts(log_dir: str | Path, beta: float) -> dict:
    """Calibrate wide MLP prediction parquet files from validation only."""
    root = Path(log_dir)
    validation_path = root / "val_predictions.parquet"
    if not validation_path.is_file():
        raise ValueError(f"Cannot calibrate MLP threshold: validation artifact is missing at {validation_path}.")
    val = pl.read_parquet(validation_path)
    probability_columns = sorted(c for c in val.columns if c.startswith("prob_"))
    if not probability_columns:
        raise ValueError(f"Cannot calibrate MLP threshold: validation artifact has no prob_* columns, columns={val.columns!r}.")
    labels = []
    probabilities = []
    masks = []
    for probability_column in probability_columns:
        suffix = probability_column.removeprefix("prob_")
        label_column = f"target_{suffix}"
        valid_column = f"valid_{suffix}"
        missing = [column for column in (label_column, valid_column) if column not in val.columns]
        if missing:
            raise ValueError(f"Cannot calibrate MLP threshold for {probability_column}: missing columns={missing!r}, columns={val.columns!r}.")
        labels.append(val[label_column].to_numpy())
        probabilities.append(val[probability_column].to_numpy())
        masks.append(val[valid_column].to_numpy().astype(bool))
    calibration = calibrate_threshold(np.concatenate(labels), np.concatenate(probabilities), np.concatenate(masks), beta=beta)
    calibration.update({"source": "val_predictions.parquet", "scope": "global"})
    missing_splits = [split for split in ("train", "val", "test") if not (root / f"{split}_predictions.parquet").is_file()]
    if missing_splits:
        raise ValueError(f"Cannot calibrate MLP threshold: required final prediction artifacts are missing for splits={missing_splits!r}.")
    for split in ("train", "val", "test"):
        path = root / f"{split}_predictions.parquet"
        frame = pl.read_parquet(path)
        expressions = []
        for probability_column in probability_columns:
            suffix = probability_column.removeprefix("prob_")
            prediction_column = f"pred_{suffix}"
            if probability_column not in frame.columns:
                raise ValueError(
                    f"Cannot calibrate MLP threshold for split={split!r}, class={suffix!r}: "
                    f"missing probability column={probability_column!r}, columns={frame.columns!r}."
                )
            expressions.append((pl.col(probability_column) >= calibration["threshold"]).cast(pl.Int8).alias(prediction_column))
        frame = frame.with_columns(expressions)
        frame.write_parquet(path)
    (root / "threshold_calibration.json").write_text(json.dumps(calibration, indent=2))
    return calibration
