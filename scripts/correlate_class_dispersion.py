#!/usr/bin/env python3
"""Correlate persisted class-dispersion metrics with per-class model scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import polars as pl


_REQUIRED_DISPERSION_COLUMNS = {"representation", "class_name", "pairwise_metric"}
_REQUIRED_MODEL_COLUMNS = {"method", "split", "class", "seed_count"}
_EXCLUDED_DISPERSION_FIELDS = {
    "representation",
    "class_name",
    "pairwise_metric",
    "n_molecules",
    "n_vectors_used_for_pairs",
    "n_pairs_evaluated",
    "n_pairs_total",
    "n_molecules_with_nearest_neighbor",
}
_MODEL_METRICS = (
    "precision_mean",
    "recall_mean",
    "fbeta_mean",
    "f1_mean",
    "pr_auc_mean",
)
_ALIAS_PATTERN = re.compile(r"_(\d+)_(\d+)$")
_CorrelationKey = tuple[str, str, str, str, str]


def _correlation_key(
    representation: str,
    dispersion_metric: str,
    method: str,
    split: str,
    model_metric: str,
) -> _CorrelationKey:
    """Build an unambiguous internal identity for one correlation tuple."""
    return (representation, dispersion_metric, method, split, model_metric)


def _fail(message: str) -> None:
    raise ValueError(message)


def _unique(values: list[str] | None) -> list[str]:
    """Keep repeatable CLI selections deterministic and free of duplicates."""
    return list(dict.fromkeys(values or []))


def _validate_selector_values(label: str, values: list[str], options: list[str]) -> None:
    unknown = [value for value in values if value not in options]
    if unknown:
        _fail(f"Unknown {label} {unknown}; available {label}: {options}")


def _load_dispersion(path: Path) -> pl.DataFrame:
    if not path.is_file():
        _fail(f"Dispersion input does not exist: {path}")
    if path.suffix.lower() != ".csv":
        _fail(f"Dispersion input must be a CSV file, got {path}")
    frame = pl.read_csv(path, infer_schema_length=10000)
    missing = _REQUIRED_DISPERSION_COLUMNS - set(frame.columns)
    if missing:
        _fail(
            f"Dispersion input {path} is missing columns {sorted(missing)}; "
            f"available columns: {frame.columns}"
        )
    return frame


def _load_model_summary(path: Path) -> pl.DataFrame:
    if not path.is_file():
        _fail(f"Model summary input does not exist: {path}")
    if path.suffix.lower() != ".parquet":
        _fail(f"Model summary input must be a Parquet file, got {path}")
    frame = pl.read_parquet(path)
    missing = _REQUIRED_MODEL_COLUMNS - set(frame.columns)
    if missing:
        _fail(
            f"Model summary {path} is missing columns {sorted(missing)}; "
            f"available columns: {frame.columns}"
        )
    return frame


def _available_dispersion_metrics(frame: pl.DataFrame) -> list[str]:
    available: list[str] = []
    for name in frame.columns:
        if name in _EXCLUDED_DISPERSION_FIELDS:
            continue
        # CSV inference can leave an otherwise numeric column as Utf8 when it
        # contains a malformed value.  Such a column is not a numeric metric.
        try:
            converted = frame.get_column(name).cast(pl.Float64, strict=False)
        except (pl.exceptions.PolarsError, TypeError):
            continue
        original_non_null = frame.get_column(name).drop_nulls().len()
        if converted.drop_nulls().len() == original_non_null:
            available.append(name)
    return available


def _normalize_class_name(value: Any) -> str:
    if value is None:
        _fail("Class labels must not be null")
    text = str(value)
    return _ALIAS_PATTERN.sub(r"_\1,\2", text)


def _normalise_classes(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    values = frame.get_column(column).to_list()
    normalized = [_normalize_class_name(value) for value in values]
    return frame.with_columns(pl.Series("_normalized_class", normalized))


def _reject_duplicate_keys(frame: pl.DataFrame, key_columns: list[str], label_column: str, context: str) -> None:
    duplicate = frame.group_by(key_columns).agg(pl.len().alias("count")).filter(pl.col("count") > 1)
    if duplicate.height:
        duplicate_keys = {tuple(row) for row in duplicate.select(key_columns).iter_rows()}
        collisions: dict[str, list[str]] = {}
        for row in frame.iter_rows(named=True):
            key = tuple(row[column] for column in key_columns)
            if key in duplicate_keys:
                collisions.setdefault(str(key), []).append(str(row[label_column]))
        _fail(f"Duplicate or alias-colliding {context} keys: {collisions}")


def _select_dispersion(
    frame: pl.DataFrame, representation: str, metric: str
) -> tuple[pl.DataFrame, str]:
    available_representations = sorted(
        str(value) for value in frame.get_column("representation").drop_nulls().unique().to_list()
    )
    if representation not in available_representations:
        _fail(
            f"Unknown representation {representation!r}; available representations: "
            f"{available_representations}"
        )
    available_metrics = _available_dispersion_metrics(frame)
    if metric not in available_metrics:
        _fail(
            f"Unknown dispersion metric {metric!r}; available numeric dispersion metrics: "
            f"{available_metrics}"
        )
    selected = frame.filter(pl.col("representation") == representation)
    if selected.height == 0:
        _fail(f"No dispersion rows for representation {representation!r}")
    selected = _normalise_classes(selected, "class_name")
    _reject_duplicate_keys(selected, ["_normalized_class"], "class_name", "dispersion")
    pairwise = [v for v in selected.get_column("pairwise_metric").drop_nulls().unique().to_list()]
    if len(pairwise) != 1:
        _fail(
            f"Representation {representation!r} must have exactly one non-null pairwise_metric; "
            f"found {pairwise}"
        )
    return selected, str(pairwise[0])


def _available_model_metrics(frame: pl.DataFrame) -> list[str]:
    return [metric for metric in _MODEL_METRICS if metric in frame.columns]


def _validate_model_metrics(frame: pl.DataFrame, metrics: list[str]) -> None:
    available_metrics = _available_model_metrics(frame)
    invalid = [metric for metric in metrics if metric not in available_metrics]
    if invalid:
        _fail(
            f"Unknown or unavailable model metric(s) {invalid}; "
            f"available model metrics: {available_metrics}"
        )


def _validate_model_keys(frame: pl.DataFrame) -> pl.DataFrame:
    result = _normalise_classes(frame, "class")
    _reject_duplicate_keys(
        result,
        ["method", "split", "_normalized_class"],
        "class",
        "model summary",
    )
    return result


def _rank_values(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for position, _ in ordered[index:end]:
            ranks[position] = rank
        index = end
    return ranks


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(set(x)) <= 1 or len(set(y)) <= 1:
        return None
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator_x = math.sqrt(sum((a - x_mean) ** 2 for a in x))
    denominator_y = math.sqrt(sum((b - y_mean) ** 2 for b in y))
    if denominator_x == 0 or denominator_y == 0:
        return None
    value = numerator / (denominator_x * denominator_y)
    return value if math.isfinite(value) else None


def _correlations(x: list[float], y: list[float]) -> tuple[float | None, float | None]:
    pearson = _pearson(x, y)
    spearman = _pearson(_rank_values(x), _rank_values(y))
    return pearson, spearman


def _finite_value(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _compute_correlations(
    dispersion: pl.DataFrame,
    model: pl.DataFrame,
    representation: str,
    pairwise_metric: str,
    dispersion_metrics: list[str],
    methods: list[str],
    splits: list[str],
    model_metrics: list[str],
) -> tuple[
    list[dict[str, Any]],
    dict[_CorrelationKey, dict[str, Any]],
    dict[_CorrelationKey, list[dict[str, Any]]],
]:
    dispersion_rows = {
        row["_normalized_class"]: row
        for row in dispersion.iter_rows(named=True)
    }
    result_rows: list[dict[str, Any]] = []
    accounting: dict[_CorrelationKey, dict[str, Any]] = {}
    paired_records: dict[_CorrelationKey, list[dict[str, Any]]] = {}
    for dispersion_metric in dispersion_metrics:
        for method in methods:
            for split in splits:
                model_rows = model.filter((pl.col("method") == method) & (pl.col("split") == split))
                model_by_class = {row["_normalized_class"]: row for row in model_rows.iter_rows(named=True)}
                dispersion_classes = set(dispersion_rows)
                model_classes = set(model_by_class)
                overlap = dispersion_classes & model_classes
                dispersion_only = sorted(dispersion_classes - model_classes)
                model_only = sorted(model_classes - dispersion_classes)
                for model_metric in model_metrics:
                    x: list[float] = []
                    y: list[float] = []
                    points: list[dict[str, Any]] = []
                    null_dispersion: list[str] = []
                    nonfinite_dispersion: list[str] = []
                    null_model: list[str] = []
                    nonfinite_model: list[str] = []
                    for class_name in sorted(overlap):
                        dispersion_raw = dispersion_rows[class_name].get(dispersion_metric)
                        model_raw = model_by_class[class_name].get(model_metric)
                        if dispersion_raw is None:
                            null_dispersion.append(class_name)
                        elif _finite_value(dispersion_raw) is None:
                            nonfinite_dispersion.append(class_name)
                        if model_raw is None:
                            null_model.append(class_name)
                        elif _finite_value(model_raw) is None:
                            nonfinite_model.append(class_name)
                        dispersion_value = _finite_value(dispersion_raw)
                        model_value = _finite_value(model_raw)
                        if dispersion_value is not None and model_value is not None:
                            x.append(dispersion_value)
                            y.append(model_value)
                            points.append(
                                {
                                    "class": class_name,
                                    "dispersion_value": dispersion_value,
                                    "model_value": model_value,
                                }
                            )
                    dropped = len(overlap) - len(x)
                    if not overlap:
                        status = "no_class_overlap"
                        reason = "No classes overlap between dispersion and model summary"
                    elif len(x) < 2:
                        status = "insufficient_pairs"
                        reason = f"Only {len(x)} finite paired classes; at least 2 are required"
                    elif len(set(x)) <= 1 or len(set(y)) <= 1:
                        status = "constant_input"
                        reason = "Dispersion or model values are constant across paired classes"
                    else:
                        status = "ok"
                        reason = ""
                    pearson, spearman = _correlations(x, y) if status == "ok" else (None, None)
                    key = _correlation_key(representation, dispersion_metric, method, split, model_metric)
                    accounting[key] = {
                        "dispersion_only_classes": dispersion_only,
                        "model_only_classes": model_only,
                        "null_dispersion_classes": null_dispersion,
                        "nonfinite_dispersion_classes": nonfinite_dispersion,
                        "null_model_classes": null_model,
                        "nonfinite_model_classes": nonfinite_model,
                    }
                    paired_records[key] = points
                    result_rows.append(
                        {
                            "representation": representation,
                            "dispersion_metric": dispersion_metric,
                            "pairwise_metric": pairwise_metric,
                            "method": method,
                            "split": split,
                            "model_metric": model_metric,
                            "dispersion_class_count": len(dispersion_classes),
                            "model_class_count": len(model_classes),
                            "overlap_class_count": len(overlap),
                            "paired_class_count": len(x),
                            "dispersion_only_class_count": len(dispersion_only),
                            "model_only_class_count": len(model_only),
                            "dropped_pair_count": dropped,
                            "null_dispersion_count": len(null_dispersion),
                            "nonfinite_dispersion_count": len(nonfinite_dispersion),
                            "null_model_count": len(null_model),
                            "nonfinite_model_count": len(nonfinite_model),
                            "pearson": pearson,
                            "spearman": spearman,
                            "status": status,
                            "reason": reason,
                        }
                    )
    return result_rows, accounting, paired_records


def _print_options(label: str, options: list[str], selected: set[str]) -> None:
    print(f"\nSelect {label}; use 'x <indices>' to toggle and 'done' to confirm:")
    for index, option in enumerate(options, start=1):
        mark = "x" if option in selected else " "
        print(f"  [{mark}] {index}: {option}")


def _select_with_x(label: str, options: list[str], initial: list[str], *, exactly_one: bool = False) -> list[str]:
    selected = set(initial)
    while True:
        _print_options(label, options, selected)
        command = input("> ").strip()
        if command.lower() == "done":
            if not selected:
                print(f"Error: select at least one {label}.", file=sys.stderr)
                continue
            if exactly_one and len(selected) != 1:
                print(f"Error: select exactly one {label}; currently selected {sorted(selected)}.", file=sys.stderr)
                continue
            return [option for option in options if option in selected]
        parts = command.split()
        if not parts or parts[0].lower() != "x" or len(parts) == 1:
            print("Error: use 'x <number> [<number> ...]' or 'done'.", file=sys.stderr)
            continue
        try:
            indices = [int(part) for part in parts[1:]]
        except ValueError:
            print("Error: toggle indices must be integers.", file=sys.stderr)
            continue
        if any(index < 1 or index > len(options) for index in indices):
            print(f"Error: indices must be between 1 and {len(options)}.", file=sys.stderr)
            continue
        for index in indices:
            option = options[index - 1]
            if option in selected:
                selected.remove(option)
            else:
                selected.add(option)


def _interactive_selections(
    dispersion: pl.DataFrame,
    model: pl.DataFrame,
    args: argparse.Namespace,
    available_metrics: list[str],
) -> tuple[str, list[str], list[str], list[str], list[str]]:
    if not sys.stdin.isatty():
        _fail("--interactive requires an interactive TTY; stdin is not a terminal")
    representations = sorted(str(v) for v in dispersion["representation"].drop_nulls().unique().to_list())
    methods = sorted(str(v) for v in model["method"].drop_nulls().unique().to_list())
    splits = sorted(str(v) for v in model["split"].drop_nulls().unique().to_list())

    # Validate supplied initial state before rendering the picker. Otherwise an
    # invalid value would be silently omitted from the set (or cause [0] below).
    initial_representation = [args.representation] if args.representation else []
    initial_metrics = _unique(args.dispersion_metric)
    initial_methods = _unique(args.model)
    initial_splits = _unique(args.split)
    initial_model_metrics = _unique(args.model_metric)
    _validate_selector_values("representation", initial_representation, representations)
    _validate_selector_values("dispersion metric", initial_metrics, available_metrics)
    _validate_selector_values("model method", initial_methods, methods)
    _validate_selector_values("split", initial_splits, splits)
    available_model_metrics = _available_model_metrics(model)
    _validate_selector_values("model metric", initial_model_metrics, available_model_metrics)

    representation = _select_with_x(
        "one representation", representations, initial_representation, exactly_one=True
    )[0]
    metrics = _select_with_x("dispersion metric(s)", available_metrics, initial_metrics)
    selected_methods = _select_with_x("model method(s)", methods, initial_methods or methods)
    selected_splits = _select_with_x("split(s)", splits, initial_splits or splits)
    selected_model_metrics = _select_with_x(
        "model metric(s)", available_model_metrics, initial_model_metrics
    )
    return representation, metrics, selected_methods, selected_splits, selected_model_metrics


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _build_metadata(
    args: argparse.Namespace,
    dispersion_path: Path,
    model_path: Path,
    representation: str,
    dispersion_metrics: list[str],
    methods: list[str],
    splits: list[str],
    model_metrics: list[str],
    pairwise_metric: str,
    accounting: dict[_CorrelationKey, dict[str, Any]],
    plot_models: list[str],
) -> dict[str, Any]:
    sidecar = dispersion_path.with_suffix(".json")
    metadata: dict[str, Any] = {
        "inputs": {"dispersion": str(dispersion_path), "model_summary": str(model_path)},
        "selections": {
            "representation": representation,
            "dispersion_metrics": dispersion_metrics,
            "methods": methods,
            "splits": splits,
            "model_metrics": model_metrics,
            "plot_models": plot_models,
        },
        "interactive": bool(args.interactive),
        "pairwise_metric": pairwise_metric,
        "class_alias_rule": "trailing _N_N is normalized to _N,N",
        "model_metric_semantics": "Selected *_mean values are per-class means aggregated across seeds; no *_std or raw seed rows are used.",
        "correlation_semantics": "Pearson and tie-aware Spearman are computed independently for each method, split, and selected model metric over finite paired classes.",
        "unmatched_and_exclusion_classes": accounting,
        "dispersion_sidecar_path": str(sidecar),
        "dispersion_sidecar_present": sidecar.is_file(),
    }
    if sidecar.is_file():
        with sidecar.open(encoding="utf-8") as handle:
            metadata["dispersion_sidecar"] = json.load(handle)
    return metadata


def _artifact_slug(value: str) -> str:
    """Create a bounded readable component for a figure artifact name."""
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "value"
    # The complete selector tuple is hashed by _figure_stem. Keep each field
    # short so even long, valid method names cannot exceed filesystem limits.
    return readable[:24].rstrip("._-") or "value"


def _figure_stem(
    representation: str,
    dispersion_metric: str,
    model_metric: str,
    method: str,
    split: str,
) -> str:
    fields = (representation, dispersion_metric, model_metric, method, split)
    tuple_digest = hashlib.sha256("\0".join(fields).encode("utf-8")).hexdigest()
    stem = "dispersion_vs_" + "__".join(_artifact_slug(field) for field in fields) + f"--{tuple_digest}"
    # Both generated suffixes must fit the common 255-byte component limit.
    if any(len((stem + suffix).encode("utf-8")) > 255 for suffix in (".png", "_figure_data.json")):
        _fail(f"Generated figure artifact name exceeds 255 bytes: {stem}")
    return stem


def _build_figure_specs(
    output_dir: Path,
    base_metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    accounting: dict[_CorrelationKey, dict[str, Any]],
    paired_records: dict[_CorrelationKey, list[dict[str, Any]]],
    plot_models: list[str],
    dispersion_metrics: list[str],
    methods: list[str],
    splits: list[str],
    model_metrics: list[str],
) -> list[dict[str, Any]]:
    row_by_key: dict[_CorrelationKey, dict[str, Any]] = {
        _correlation_key(
            row["representation"],
            row["dispersion_metric"],
            row["method"],
            row["split"],
            row["model_metric"],
        ): row
        for row in rows
    }
    destinations: dict[Path, tuple[str, str, str, str, str]] = {}
    specs: list[dict[str, Any]] = []
    for dispersion_metric in dispersion_metrics:
        for model_metric in model_metrics:
            for method in plot_models:
                for split in splits:
                    identity = (base_metadata["selections"]["representation"], dispersion_metric, model_metric, method, split)
                    key = _correlation_key(identity[0], identity[1], identity[3], identity[4], identity[2])
                    stem = _figure_stem(*identity)
                    for suffix in (".png", "_figure_data.json"):
                        destination = output_dir / f"{stem}{suffix}"
                        previous = destinations.get(destination)
                        if previous is not None and previous != identity:
                            _fail(
                                f"Figure artifact name collision: {destination} represents both "
                                f"{previous} and {identity}"
                            )
                        destinations[destination] = identity
                    points = paired_records.get(key, [])
                    payload = None
                    if points:
                        row = row_by_key[key]
                        payload = {
                            "metadata": {
                                "inputs": base_metadata["inputs"],
                                "selection": {
                                    "representation": identity[0],
                                    "dispersion_metric": identity[1],
                                    "model_metric": identity[2],
                                    "method": identity[3],
                                    "split": identity[4],
                                },
                                "pairwise_metric": row["pairwise_metric"],
                                "class_alias_rule": base_metadata["class_alias_rule"],
                                "correlation": row,
                                "accounting": accounting[key],
                                "dispersion_sidecar_path": base_metadata["dispersion_sidecar_path"],
                            },
                            "points": points,
                        }
                    specs.append(
                        {
                            "png_path": output_dir / f"{stem}.png",
                            "json_path": output_dir / f"{stem}_figure_data.json",
                            "payload": payload,
                        }
                    )
    return specs


def _render_figure(payload: dict[str, Any], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selection = payload["metadata"]["selection"]
    points = payload["points"]
    figure = None
    try:
        figure, axis = plt.subplots(figsize=(7, 5))
        axis.scatter(
            [point["dispersion_value"] for point in points],
            [point["model_value"] for point in points],
            s=32,
            alpha=0.75,
        )
        axis.set_xlabel(selection["dispersion_metric"])
        axis.set_ylabel(selection["model_metric"])
        axis.set_title(
            f"{selection['representation']}: {selection['method']} ({selection['split']})"
        )
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(destination, format="png", dpi=150, bbox_inches="tight")
    finally:
        if figure is not None:
            plt.close(figure)


def _write_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    overwrite: bool,
    figure_specs: list[dict[str, Any]] | None = None,
) -> list[Path]:
    parquet_path = output_dir / "correlations.parquet"
    json_path = output_dir / "correlations.json"
    figure_specs = figure_specs or []
    figure_destinations = [
        destination
        for spec in figure_specs
        for destination in (spec["png_path"], spec["json_path"])
    ]
    destinations = [parquet_path, json_path, *figure_destinations]
    if len(set(destinations)) != len(destinations):
        _fail(f"Duplicate output destinations requested: {destinations}")
    existing = [path for path in destinations if path.exists()]
    if existing and not overwrite:
        _fail(f"Output already exists: {existing}; pass --overwrite to replace all outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(rows).with_columns(
        pl.col("pearson").cast(pl.Float64), pl.col("spearman").cast(pl.Float64)
    )
    json_payload = {"metadata": _json_safe(metadata), "correlations": _json_safe(rows)}
    temporary: list[Path] = []
    staged: list[tuple[Path, Path]] = []
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    committed = False
    try:
        # Stage every artifact, including PNGs, before moving any existing output.
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".parquet.tmp", delete=False) as handle:
            parquet_tmp = Path(handle.name)
        with tempfile.NamedTemporaryFile(
            dir=output_dir, suffix=".json.tmp", mode="w", encoding="utf-8", delete=False
        ) as handle:
            json_tmp = Path(handle.name)
            json.dump(json_payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.extend((parquet_tmp, json_tmp))
        frame.write_parquet(parquet_tmp)
        staged.extend(((parquet_tmp, parquet_path), (json_tmp, json_path)))

        for spec in figure_specs:
            payload = spec["payload"]
            if payload is None:
                # Requested but empty tuples intentionally have no new artifacts;
                # overwrite removes any stale prior pair transactionally.
                continue
            with tempfile.NamedTemporaryFile(
                dir=output_dir, suffix="_figure_data.json.tmp", mode="w", encoding="utf-8", delete=False
            ) as handle:
                figure_json_tmp = Path(handle.name)
                json.dump(_json_safe(payload), handle, indent=2, allow_nan=False)
                handle.write("\n")
            with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".png.tmp", delete=False) as handle:
                figure_png_tmp = Path(handle.name)
            temporary.extend((figure_json_tmp, figure_png_tmp))
            _render_figure(payload, figure_png_tmp)
            staged.extend(
                ((figure_json_tmp, spec["json_path"]), (figure_png_tmp, spec["png_path"]))
            )

        for destination in destinations:
            if destination.exists():
                with tempfile.NamedTemporaryFile(
                    dir=output_dir, prefix=f".{destination.name}.backup.", delete=False
                ) as handle:
                    backup = Path(handle.name)
                os.replace(destination, backup)
                backups[destination] = backup
        for temporary_path, destination in staged:
            os.replace(temporary_path, destination)
            installed.append(destination)
        committed = True
        temporary.clear()
    except Exception:
        if not committed:
            for destination in installed:
                destination.unlink(missing_ok=True)
            for destination, backup in backups.items():
                if backup.exists():
                    os.replace(backup, destination)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
        if committed:
            for path in backups.values():
                path.unlink(missing_ok=True)
    return [parquet_path, json_path, *[path for _, path in staged if path not in (parquet_path, json_path)]]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Pearson and Spearman correlations between one class-dispersion "
            "field and selected across-seed model means."
        )
    )
    parser.add_argument("--dispersion", type=Path, default=Path("reports/class_dispersion.csv"))
    parser.add_argument(
        "--model-summary",
        type=Path,
        default=Path("logs/multiple_seeds_analysis/analysis/summary/per_class_summary_beta_1p0.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logs/multiple_seeds_analysis/analysis/summary/dispersion_correlations"),
    )
    parser.add_argument("--representation", help="Exactly one representation, e.g. morgan or chemberta-v3")
    parser.add_argument("--dispersion-metric", action="append", help="Numeric dispersion field; repeat in --interactive mode")
    parser.add_argument("--model", action="append", help="Exact model method; repeat to select multiple")
    parser.add_argument(
        "--plot-model",
        action="append",
        help="Exact selected model method to plot; repeat to create figures for multiple models",
    )
    parser.add_argument("--split", action="append", help="Model split; repeat to select multiple")
    parser.add_argument("--model-metric", action="append", help="Across-seed model mean; repeat to select multiple")
    parser.add_argument("--interactive", action="store_true", help="Opt-in TTY picker using 'x <indices>' and 'done'")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace all correlations and requested figure artifacts",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        # Normalize repeatable selections before any validation or computation so
        # duplicate flags cannot create duplicate result tuples.
        args.dispersion_metric = _unique(args.dispersion_metric)
        args.model = _unique(args.model)
        args.plot_model = _unique(args.plot_model)
        args.split = _unique(args.split)
        args.model_metric = _unique(args.model_metric)
        dispersion = _load_dispersion(args.dispersion)
        available_metrics = _available_dispersion_metrics(dispersion)
        if not available_metrics:
            _fail(f"No numeric dispersion metrics found in {args.dispersion}; available columns: {dispersion.columns}")
        if not args.interactive and not args.dispersion_metric:
            _fail("No dispersion metric was given; available numeric dispersion metrics: " + str(available_metrics))
        model = _load_model_summary(args.model_summary)
        if args.interactive:
            representation, dispersion_metrics, methods, splits, model_metrics = _interactive_selections(
                dispersion, model, args, available_metrics
            )
        else:
            if not args.representation:
                _fail("No representation was given; available representations: " + str(sorted(str(v) for v in dispersion["representation"].drop_nulls().unique().to_list())))
            if len(args.dispersion_metric) != 1:
                _fail("Exactly one --dispersion-metric is allowed outside --interactive mode")
            if not args.model_metric:
                _fail(
                    "No model metric was given; available model metrics: "
                    + str(_available_model_metrics(model))
                )
            representation = args.representation
            dispersion_metrics = args.dispersion_metric
            methods = args.model or sorted(str(v) for v in model["method"].drop_nulls().unique().to_list())
            splits = args.split or sorted(str(v) for v in model["split"].drop_nulls().unique().to_list())
            model_metrics = args.model_metric
        _validate_model_metrics(model, model_metrics)
        available_methods = sorted(str(v) for v in model["method"].drop_nulls().unique().to_list())
        unknown_methods = [value for value in methods if value not in available_methods]
        if unknown_methods:
            _fail(f"Unknown model method(s) {unknown_methods}; available methods: {available_methods}")
        unknown_plot_models = [value for value in args.plot_model if value not in available_methods]
        if unknown_plot_models:
            _fail(
                f"Unknown plot model(s) {unknown_plot_models}; available methods: {available_methods}"
            )
        unselected_plot_models = [value for value in args.plot_model if value not in methods]
        if unselected_plot_models:
            _fail(
                f"Plot models must be a subset of selected --model methods; "
                f"requested plot models: {args.plot_model}; selected methods: {methods}; "
                f"outside selection: {unselected_plot_models}"
            )
        available_splits = sorted(str(v) for v in model["split"].drop_nulls().unique().to_list())
        unknown_splits = [value for value in splits if value not in available_splits]
        if unknown_splits:
            _fail(f"Unknown split(s) {unknown_splits}; available splits: {available_splits}")
        selected_dispersion, pairwise_metric = _select_dispersion(dispersion, representation, dispersion_metrics[0])
        # Validate all selected metrics against the selected representation and its key contract.
        for metric in dispersion_metrics[1:]:
            _select_dispersion(dispersion, representation, metric)
        validated_model = _validate_model_keys(model)
        rows, accounting, paired_records = _compute_correlations(
            selected_dispersion,
            validated_model,
            representation,
            pairwise_metric,
            dispersion_metrics,
            methods,
            splits,
            model_metrics,
        )
        metadata = _build_metadata(
            args,
            args.dispersion,
            args.model_summary,
            representation,
            dispersion_metrics,
            methods,
            splits,
            model_metrics,
            pairwise_metric,
            accounting,
            args.plot_model,
        )
        figure_specs = _build_figure_specs(
            args.output_dir,
            metadata,
            rows,
            accounting,
            paired_records,
            args.plot_model,
            dispersion_metrics,
            methods,
            splits,
            model_metrics,
        )
        written = _write_outputs(args.output_dir, rows, metadata, args.overwrite, figure_specs)
        print(f"Wrote {len(rows)} correlation rows to {args.output_dir / 'correlations.parquet'} and {args.output_dir / 'correlations.json'}")
        for path in written[2:]:
            print(f"Wrote figure artifact: {path}")
        return 0
    except ValueError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
