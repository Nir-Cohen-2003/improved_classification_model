#!/usr/bin/env python
"""Evaluate class metrics from a finetuned prediction directory.

The config YAML must contain::

    target_classes:
      - amphetamine_common
      - benzodiazepine_1,4
    fbeta_beta: 1.0        # project objective (validation_macro_f1_v1)

By default the script reads ``{split}_predictions.parquet`` from the finetuned
run directory and uses existing ``pred_{class}`` columns. If
``positive_threshold`` is present in the YAML, scores are read from
``prob_{class}`` and thresholded after pooling. In both cases, spectrum scores
are mean-pooled per required ``base_inchikey`` before metrics are computed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl
import yaml


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config YAML not found: {path}")
    with path.open("r") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(
            f"Config YAML {path} must parse to a mapping with keys "
            f"'target_classes' and 'fbeta_beta', got {type(data).__name__}: {data!r}"
        )
    return data


def _parse_target_classes(config: dict[str, Any], config_path: Path) -> list[str]:
    if "target_classes" not in config:
        raise ValueError(f"Config YAML {config_path} is missing required key 'target_classes'.")
    classes = config["target_classes"]
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c for c in classes):
        raise ValueError(
            f"Config key 'target_classes' in {config_path} must be a non-empty list of "
            f"non-empty strings, got {classes!r}."
        )
    duplicates = sorted({c for c in classes if classes.count(c) > 1})
    if duplicates:
        raise ValueError(f"Duplicate target classes in {config_path}: {duplicates}")
    return classes


def _parse_betas(config: dict[str, Any], config_path: Path) -> list[float]:
    if "fbeta_beta" not in config:
        raise ValueError(f"Config YAML {config_path} is missing required key 'fbeta_beta'.")
    raw = config["fbeta_beta"]
    raw_values = raw if isinstance(raw, list) else [raw]
    betas: list[float] = []
    for value in raw_values:
        if isinstance(value, bool):
            raise ValueError(f"fbeta_beta values must be numeric, got boolean value {value!r} in {config_path}.")
        try:
            beta = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"fbeta_beta values must be numeric, got {value!r} in {config_path}.") from exc
        if beta <= 0.0:
            raise ValueError(f"fbeta_beta values must be > 0, got {beta} in {config_path}.")
        betas.append(beta)
    if not betas:
        raise ValueError(f"fbeta_beta in {config_path} must be a float or non-empty list of floats, got {raw!r}.")
    if betas != [1.0]:
        raise ValueError(f"Only fbeta_beta=1.0 (validation_macro_f1_v1) is supported; got {betas!r} in {config_path}.")
    return betas


def _load_predictions(finetuned_dir: Path, split: str) -> pl.DataFrame:
    split_path = finetuned_dir / f"{split}_predictions.parquet"
    single_path = finetuned_dir / "predictions.parquet"
    if split_path.exists():
        return pl.read_parquet(split_path)
    if single_path.exists():
        df = pl.read_parquet(single_path)
        if "split" not in df.columns:
            raise ValueError(
                f"Found {single_path}, but it lacks a 'split' column needed to select split={split!r}. "
                f"Available columns: {df.columns}"
            )
        split_df = df.filter(pl.col("split") == split)
        if split_df.height == 0:
            available = sorted(df["split"].unique().to_list())
            raise ValueError(f"No rows with split={split!r} in {single_path}. Available splits: {available}")
        return split_df
    found = sorted(p.name for p in finetuned_dir.iterdir()) if finetuned_dir.exists() else []
    raise FileNotFoundError(
        f"Could not find predictions in {finetuned_dir}. Expected {split_path.name} or predictions.parquet. "
        f"Found entries: {found}"
    )


def _target_col(df: pl.DataFrame, cls: str) -> str:
    target = f"target_{cls}"
    label = f"label_{cls}"
    if target in df.columns:
        return target
    if label in df.columns:
        return label
    raise ValueError(
        f"Missing target/label column for class {cls!r}. Expected {target!r} or {label!r}. "
        f"Available columns: {df.columns}"
    )


def _safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _fbeta(precision: float, recall: float, beta: float) -> float:
    beta_sq = beta * beta
    denom = beta_sq * precision + recall
    return ((1.0 + beta_sq) * precision * recall / denom) if denom else 0.0


def _metrics_from_counts(tp: int, fp: int, tn: int, fn: int, betas: list[float]) -> dict[str, float | int]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    fpr = _safe_div(fp, fp + tn)
    out: dict[str, float | int] = {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_positive": tp + fn,
        "support_negative": tn + fp,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": _fbeta(precision, recall, 1.0),
    }
    for beta in betas:
        out[f"fbeta_{beta:g}"] = _fbeta(precision, recall, beta)
    return out


def _class_counts(df: pl.DataFrame, cls: str, positive_threshold: float | None) -> tuple[int, int, int, int, str]:
    if "base_inchikey" not in df.columns:
        raise ValueError(
            "Prediction exports must contain required molecule identity column 'base_inchikey'. "
            f"Available columns: {df.columns}"
        )
    if df.select(pl.col("base_inchikey").is_null().any()).item():
        raise ValueError(
            f"Prediction exports contain null base_inchikey values for class {cls!r}; "
            f"rows={df.height}."
        )

    target_col = _target_col(df, cls)
    pred_col = f"pred_{cls}"
    prob_col = f"prob_{cls}"

    if positive_threshold is None:
        if pred_col not in df.columns:
            raise ValueError(
                f"Missing prediction column {pred_col!r} for class {cls!r}. Add 'positive_threshold' "
                f"to the YAML to compute predictions from probabilities. Available columns: {df.columns}"
            )
        score_expr = pl.col(pred_col).cast(pl.Float64).alias("score")
        score_source = pred_col
        threshold = 0.5
    else:
        if prob_col not in df.columns:
            raise ValueError(
                f"Missing probability column {prob_col!r} for class {cls!r}; required because "
                f"positive_threshold={positive_threshold} was provided. Available columns: {df.columns}"
            )
        score_expr = pl.col(prob_col).cast(pl.Float64).alias("score")
        score_source = f"{prob_col} >= {positive_threshold:g}"
        threshold = positive_threshold

    valid_col = f"valid_{cls}"
    if valid_col not in df.columns:
        raise ValueError(
            f"Missing mandatory validity column {valid_col!r} for class {cls!r}. "
            "Prediction exports must include validity masks."
        )
    raw = df.select(
        pl.col("base_inchikey").cast(pl.String),
        pl.col(target_col).alias("y_true"),
        score_expr,
        pl.col(valid_col).cast(pl.Boolean).alias("valid"),
    )
    null_counts = raw.select("y_true", "score", "valid").null_count().row(0)
    if null_counts != (0, 0, 0):
        raise ValueError(
            f"Null labels/scores/validity for class {cls!r}: y_true nulls={null_counts[0]}, "
            f"score nulls={null_counts[1]}, valid nulls={null_counts[2]}, rows={raw.height}."
        )
    bad_labels = raw.filter(~pl.col("y_true").is_in([0, 1]))
    if bad_labels.height:
        raise ValueError(
            f"Labels must be binary 0/1 for class {cls!r}; first bad rows: "
            f"{bad_labels.head(10).to_dicts()}"
        )
    bad_scores = raw.filter(
        (pl.col("score") < 0) | (pl.col("score") > 1) | pl.col("score").is_nan()
    )
    if bad_scores.height:
        raise ValueError(
            f"Prediction scores must be finite values in [0, 1] for class {cls!r}; "
            f"first bad rows: {bad_scores.head(10).to_dicts()}"
        )

    # Match compare_all_finetuned_models.py: validate labels/masks within each
    # molecule, then mean-pool spectrum scores before applying the threshold.
    grouped = raw.group_by("base_inchikey").agg(
        pl.col("y_true").n_unique().alias("labels"),
        pl.col("valid").n_unique().alias("valids"),
    )
    inconsistent = grouped.filter((pl.col("labels") != 1) | (pl.col("valids") != 1))
    if inconsistent.height:
        raise ValueError(
            f"Prediction exports have disagreeing labels or valid masks within molecules for class {cls!r}: "
            f"{inconsistent.head(10).to_dicts()}"
        )
    molecule = raw.group_by("base_inchikey").agg(
        pl.col("score").mean().alias("score"),
        pl.col("y_true").first(),
        pl.col("valid").first(),
    ).with_columns((pl.col("score") >= threshold).cast(pl.Int8).alias("y_pred"))
    tmp = molecule.filter(pl.col("valid"))

    counts = tmp.select(
        ((pl.col("y_true") == 1) & (pl.col("y_pred") == 1)).sum().alias("tp"),
        ((pl.col("y_true") == 0) & (pl.col("y_pred") == 1)).sum().alias("fp"),
        ((pl.col("y_true") == 0) & (pl.col("y_pred") == 0)).sum().alias("tn"),
        ((pl.col("y_true") == 1) & (pl.col("y_pred") == 0)).sum().alias("fn"),
    ).row(0, named=True)
    return int(counts["tp"]), int(counts["fp"]), int(counts["tn"]), int(counts["fn"]), score_source


def evaluate(finetuned_dir: Path, config_path: Path, split: str) -> pl.DataFrame:
    config = _load_yaml(config_path)
    classes = _parse_target_classes(config, config_path)
    betas = _parse_betas(config, config_path)
    positive_threshold = config["positive_threshold"] if "positive_threshold" in config else None
    if positive_threshold is not None:
        if isinstance(positive_threshold, bool):
            raise ValueError(f"positive_threshold must be numeric, got boolean {positive_threshold!r} in {config_path}.")
        positive_threshold = float(positive_threshold)
        if not 0.0 <= positive_threshold <= 1.0:
            raise ValueError(f"positive_threshold must be in [0, 1], got {positive_threshold} in {config_path}.")

    df = _load_predictions(finetuned_dir, split)
    rows: list[dict[str, Any]] = []
    for cls in classes:
        tp, fp, tn, fn, source = _class_counts(df, cls, positive_threshold)
        rows.append({
            "scope": "class",
            "class": cls,
            "split": split,
            "prediction_source": source,
            **_metrics_from_counts(tp, fp, tn, fn, betas),
        })

    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finetuned_dir", type=Path, help="Directory containing finetuned prediction parquet files.")
    parser.add_argument("config", type=Path, help="YAML with target_classes and fbeta_beta.")
    parser.add_argument("--split", default="test", help="Prediction split to evaluate, e.g. test/val/train. Default: test.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path. Default: <finetuned_dir>/<split>_class_metrics.csv")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    metrics = evaluate(args.finetuned_dir, args.config, args.split)
    output = args.output or (args.finetuned_dir / f"{args.split}_class_metrics.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_csv(output)

    json_output = args.json_output
    if json_output is not None:
        json_output.parent.mkdir(parents=True, exist_ok=True)
        with json_output.open("w") as fh:
            json.dump(metrics.to_dicts(), fh, indent=2)

    print(metrics)
    print(f"Wrote CSV metrics to {output}")
    if json_output is not None:
        print(f"Wrote JSON metrics to {json_output}")


if __name__ == "__main__":
    main()
