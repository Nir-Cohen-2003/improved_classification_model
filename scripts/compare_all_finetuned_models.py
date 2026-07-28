#!/usr/bin/env python
"""Compare every non-empty ensemble of configured finetuned models.

This command deliberately keeps publication separate from the historical
``compare_finetuned_models`` command: it writes one compact JSON report and no
prediction companions.  Normalization and alignment are delegated to the
existing comparison implementation so model identities and validity masks are
handled identically by both commands.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from scripts.compare_finetuned_models import (
    POOLINGS,
    PROJECT_ROOT,
    SPLITS,
    _aggregate_metrics,
    _metrics,
    run as _load_and_normalize,
)


_METRIC_NAMES = ("f1", "precision", "recall")


@dataclass(frozen=True)
class AllModelConfig:
    name: str
    predictions: Path
    inner_pooling: str | None = None


@dataclass(frozen=True)
class AllEnsembleConfig:
    version: int
    output: Path
    models: tuple[AllModelConfig, ...]
    threshold: float = 0.5
    inner_pooling: str = "mean"
    outer_pooling: str = "mean"
    weight_by_val_f1: bool = False
    overwrite: bool = False


def _strict_dict(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}: {value!r}.")
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} must be a non-empty string, got {value!r}.")
    return value


def load_config(path: Path) -> AllEnsembleConfig:
    """Load the all-ensemble schema independently from the legacy loader."""
    if not path.is_file():
        raise FileNotFoundError(f"All-ensemble config does not exist: {path}")
    raw = yaml.safe_load(path.read_text())
    top = _strict_dict(raw, f"All-ensemble config {path}")
    allowed = {
        "version", "threshold", "inner_pooling", "outer_pooling",
        "weight_by_val_f1", "overwrite", "output", "models",
    }
    unknown = sorted(set(top) - allowed)
    if unknown:
        raise ValueError(f"Unknown all-ensemble config keys: {unknown}. Allowed keys: {sorted(allowed)}.")
    for key in ("version", "output", "models"):
        if key not in top:
            raise ValueError(f"All-ensemble config is missing required key {key!r}; keys={sorted(top)}.")
    version = top["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError(f"All-ensemble config version must be integer 1, got {version!r}.")
    threshold = top.get("threshold", 0.5)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0 <= float(threshold) <= 1
    ):
        raise ValueError(f"threshold must be a finite number in [0, 1], got {threshold!r}.")
    inner = top.get("inner_pooling", "mean")
    outer = top.get("outer_pooling", "mean")
    if inner not in POOLINGS or outer not in POOLINGS:
        raise ValueError(
            f"inner_pooling and outer_pooling must each be one of {POOLINGS}; "
            f"got inner={inner!r}, outer={outer!r}."
        )
    weighted = top.get("weight_by_val_f1", False)
    if not isinstance(weighted, bool):
        raise ValueError(f"weight_by_val_f1 must be boolean, got {weighted!r}.")
    overwrite = top.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ValueError(f"overwrite must be boolean, got {overwrite!r}.")
    output = Path(_string(top["output"], "output"))
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    raw_models = top["models"]
    if not isinstance(raw_models, list) or len(raw_models) < 1:
        raise ValueError(
            f"models must be a list containing at least 1 entry, got {raw_models!r}."
        )
    models: list[AllModelConfig] = []
    names: set[str] = set()
    for index, item in enumerate(raw_models):
        entry = _strict_dict(item, f"models[{index}]")
        unknown_model = sorted(set(entry) - {"name", "predictions", "inner_pooling"})
        if unknown_model:
            raise ValueError(
                f"Unknown keys in models[{index}]: {unknown_model}. "
                "Allowed keys: ['inner_pooling', 'name', 'predictions']."
            )
        name = _string(entry.get("name"), f"models[{index}].name")
        if name in names:
            raise ValueError(f"Duplicate model name {name!r} in models list.")
        names.add(name)
        predictions = Path(_string(entry.get("predictions"), f"models[{index}].predictions"))
        if not predictions.is_absolute():
            predictions = (PROJECT_ROOT / predictions).resolve()
        model_inner = entry.get("inner_pooling")
        if model_inner is not None and model_inner not in POOLINGS:
            raise ValueError(
                f"models[{index}].inner_pooling must be one of {POOLINGS} or null, got {model_inner!r}."
            )
        models.append(AllModelConfig(name, predictions, model_inner))
    config = AllEnsembleConfig(
        version, output, tuple(models), float(threshold), inner, outer, weighted, overwrite
    )
    if config.outer_pooling != "mean":
        raise ValueError(
            "compare-finetuned-all requires outer_pooling='mean' for every ensemble; "
            f"got {config.outer_pooling!r}."
        )
    if not config.weight_by_val_f1:
        raise ValueError(
            "compare-finetuned-all requires weight_by_val_f1=true so validation-F1 weighting is enabled."
        )
    return config


def _metric_triples(summary: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Keep only the compact macro/global metric contract."""
    return {
        scope: {name: summary[scope][name] for name in _METRIC_NAMES}
        for scope in ("macro", "global")
    }


def _frame_metrics(frame: pl.DataFrame, classes: list[str], threshold: float) -> dict[str, Any]:
    per_class = {
        cls: _metrics(frame.filter(pl.col("class") == cls), "score", threshold)
        for cls in classes
    }
    return _aggregate_metrics(per_class, threshold)


def _combine_frame(
    frames: dict[str, pl.DataFrame],
    names: tuple[str, ...],
    scores: list[float],
) -> pl.DataFrame:
    """Attach one computed score vector to an already aligned model frame."""
    reference = frames[names[0]].select(
        "split", "base_inchikey", "class", "label", "valid"
    )
    expected_rows = reference.height
    if len(scores) != expected_rows:
        raise ValueError(
            "Internal all-ensemble score construction has an unexpected row count: "
            f"models={names!r}, expected_rows={expected_rows}, score_rows={len(scores)}."
        )
    return reference.with_columns(pl.Series("score", scores, dtype=pl.Float64))


def _weights(
    frames: dict[str, pl.DataFrame],
    names: tuple[str, ...],
    classes: list[str],
    threshold: float,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Derive normalized per-class validation-F1 weights for one combination."""
    val_metrics = {
        name: _frame_metrics(frames[name].filter(pl.col("split") == "val"), classes, threshold)
        for name in names
    }
    weights: dict[str, dict[str, float]] = {}
    fallback_classes: list[str] = []
    for cls in classes:
        raw = {name: float(val_metrics[name][cls]["f1"]) for name in names}
        total = sum(raw.values())
        if total == 0.0:
            fallback_classes.append(cls)
            equal = 1.0 / len(names)
            weights[cls] = {name: equal for name in names}
        else:
            weights[cls] = {name: value / total for name, value in raw.items()}
    return weights, fallback_classes


def _scores(
    frames: dict[str, pl.DataFrame],
    names: tuple[str, ...],
    weights: dict[str, dict[str, float]],
    weighted: bool,
) -> list[float]:
    columns = [frames[name]["score"].to_list() for name in names]
    rows: list[float] = []
    reference = frames[names[0]]
    for index, row in enumerate(reference.select("class").iter_rows(named=True)):
        if weighted:
            cls_weights = weights[row["class"]]
            rows.append(
                sum(columns[column][index] * cls_weights[name] for column, name in enumerate(names))
            )
        else:
            rows.append(sum(columns[column][index] for column in range(len(names))) / len(names))
    return rows


def _frame_keys(frame: pl.DataFrame) -> list[tuple[str, str, str]]:
    return [
        (str(row["split"]), str(row["base_inchikey"]), str(row["class"]))
        for row in frame.select("split", "base_inchikey", "class").iter_rows(named=True)
    ]


def run(config) -> dict[str, Any]:
    """Normalize configured models once, then evaluate all combinations."""
    if config.outer_pooling != "mean":
        raise ValueError(
            "compare-finetuned-all requires outer_pooling='mean' for every ensemble; "
            f"got {config.outer_pooling!r}."
        )
    if not config.weight_by_val_f1:
        raise ValueError(
            "compare-finetuned-all requires weight_by_val_f1=true so validation-F1 weighting is enabled."
        )
    # The existing run performs provenance resolution, shared-mask selection,
    # prediction normalization, and exact alignment.  Its canonical in-memory
    # frame is used here; no old or new artifacts are published by this call.
    # The legacy helper reports per-model resolution to stdout.  Keep this
    # command's output stable: only its best-line/publication messages are
    # part of the all-ensemble CLI contract.
    with contextlib.redirect_stdout(io.StringIO()):
        normalized = _load_and_normalize(config)
    canonical = normalized["canonical"]
    names = tuple(model.name for model in config.models)
    classes = list(normalized["report"]["classes"])
    frames = {
        name: canonical.filter(pl.col("source") == name).select(
            "split", "base_inchikey", "class", "score", "label", "valid"
        )
        for name in names
    }
    for name in names:
        if frames[name].height == 0:
            raise ValueError(
                f"Normalized model {name!r} produced no rows in the canonical comparison frame."
            )
    reference_keys = _frame_keys(frames[names[0]])
    for name in names[1:]:
        actual_keys = _frame_keys(frames[name])
        if actual_keys != reference_keys:
            raise ValueError(
                "Normalized all-ensemble model rows are not identically ordered: "
                f"reference={names[0]!r}, model={name!r}, "
                f"reference_rows={len(reference_keys)}, model_rows={len(actual_keys)}."
            )

    combinations: list[dict[str, Any]] = []
    for size in range(1, len(names) + 1):
        # ``itertools.combinations`` preserves the explicit configured order.
        for selected in itertools.combinations(names, size):
            weights, fallback_classes = _weights(
                frames, selected, classes, config.threshold
            )
            unweighted_scores = _scores(frames, selected, weights, weighted=False)
            weighted_scores = _scores(frames, selected, weights, weighted=True)
            unweighted_frame = _combine_frame(frames, selected, unweighted_scores)
            weighted_frame = _combine_frame(frames, selected, weighted_scores)
            unweighted_metrics = {
                split: _metric_triples(
                    _frame_metrics(
                        unweighted_frame.filter(pl.col("split") == split),
                        classes,
                        config.threshold,
                    )
                )
                for split in SPLITS
            }
            weighted_metrics = {
                split: _metric_triples(
                    _frame_metrics(
                        weighted_frame.filter(pl.col("split") == split),
                        classes,
                        config.threshold,
                    )
                )
                for split in SPLITS
            }
            combinations.append(
                {
                    "enumeration_index": len(combinations),
                    "models": list(selected),
                    "metrics": {
                        "unweighted": unweighted_metrics,
                        "validation_f1_weighted": weighted_metrics,
                    },
                    "weights": weights,
                    "weighting": {
                        "enabled": True,
                        "method": "validation_f1_per_class",
                        "zero_total_validation_f1_policy": "equal_normalized_weights",
                        "zero_total_validation_f1_classes": fallback_classes,
                    },
                }
            )

    if not combinations:
        raise ValueError("At least one configured model is required to enumerate all ensembles.")

    def rank_key(item: dict[str, Any], enumeration_index: int) -> tuple[float, float, int, int]:
        weighted_f1 = item["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"]
        unweighted_f1 = item["metrics"]["unweighted"]["val"]["macro"]["f1"]
        if weighted_f1 is None or unweighted_f1 is None:
            raise ValueError(
                "Cannot rank an ensemble with null macro validation F1: "
                f"models={item['models']!r}, weighted={weighted_f1!r}, unweighted={unweighted_f1!r}."
            )
        return (-float(unweighted_f1), -float(weighted_f1), len(item["models"]), enumeration_index)

    best_index, best = min(
        enumerate(combinations), key=lambda pair: rank_key(pair[1], pair[0])
    )
    best_summary = {
        "models": best["models"],
        "enumeration_index": best_index,
        "validation_f1_weighted_macro_val_f1": best["metrics"]["validation_f1_weighted"]["val"]["macro"]["f1"],
        "unweighted_macro_val_f1": best["metrics"]["unweighted"]["val"]["macro"]["f1"],
    }
    return {
        "version": config.version,
        "threshold": config.threshold,
        "inner_pooling": config.inner_pooling,
        "outer_pooling": config.outer_pooling,
        "weight_by_val_f1": config.weight_by_val_f1,
        "classes": classes,
        "models": list(names),
        "ensembles": combinations,
        "best": best_summary,
    }


def _publish(output: Path, report: dict[str, Any]) -> None:
    """Atomically replace the one JSON report, leaving no companions."""
    temporary = output.with_name(output.name + ".tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare every non-empty ensemble of finetuned model predictions."
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    if config.output.exists() and not config.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite all-ensemble report: {config.output}. "
            "Choose a new output path or set overwrite: true."
        )
    report = run(config)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    _publish(config.output, report)
    best = report["best"]
    print(
        "[compare-finetuned-all] best "
        f"models={','.join(best['models'])} "
        f"validation_f1_weighted_macro_val_f1={best['validation_f1_weighted_macro_val_f1']:.6f} "
        f"unweighted_macro_val_f1={best['unweighted_macro_val_f1']:.6f}"
    )
    print(f"Wrote all-ensemble report to {config.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, FileExistsError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
