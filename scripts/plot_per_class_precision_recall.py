#!/usr/bin/env python
"""Plot seed-level macro-averaged per-class precision-recall curves.

For each class, every selected seed keeps its own labels and scores.  Precision
and recall are evaluated at the shared union of observed score thresholds, then
averaged equally across seeds; rows are never pooled across seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

_REQUIRED_COLUMNS = {
    "seed",
    "method",
    "split",
    "class",
    "score",
    "label",
    "valid",
}
_SUPPORTED_SPLITS = {"train", "validation", "test"}


def _safe_class_filename(class_name: str) -> str:
    """Return a readable, deterministic filename component for one class."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", class_name).strip("._-") or "class"
    # A digest is needed whenever sanitizing changed the name, both to retain
    # distinct names and to make the mapping stable across invocations.
    if slug != class_name:
        slug = f"{slug}__{hashlib.sha256(class_name.encode('utf-8')).hexdigest()[:10]}"
    return f"class_{slug}"


def _validate_text_column(frame: pl.DataFrame, column: str, source: Path) -> None:
    values = frame.get_column(column)
    if values.dtype != pl.String or values.null_count():
        raise ValueError(
            f"Normalized artifact {source} column={column!r} must be a non-null string; "
            f"dtype={values.dtype!r}, null_count={values.null_count()}, "
            f"sample_values={values.head(5).to_list()!r}."
        )


def _authoritative_seeds(
    analysis_root: Path,
    requested_seeds: list[int] | None,
) -> list[int]:
    """Resolve expected seeds from the required multiple-seed manifest.

    Directory discovery is intentionally not a fallback: a missing artifact
    must be reported rather than silently changing the experiment population.
    This mirrors the established analysis seed contract, where the manifest's
    top-level ``seeds`` list is authoritative.
    """
    manifest_path = analysis_root / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing experiment manifest required for authoritative seed discovery: {manifest_path}."
        )
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Unable to read required experiment manifest for authoritative seed discovery: "
            f"path={manifest_path}, error={exc}."
        ) from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(
            f"Experiment manifest must be a JSON object: path={manifest_path}, actual={manifest!r}."
        )
    raw_seeds = manifest.get("seeds")
    if (
        not isinstance(raw_seeds, list)
        or not raw_seeds
        or any(type(seed) is not int or seed < 0 for seed in raw_seeds)
        or len(set(raw_seeds)) != len(raw_seeds)
    ):
        raise ValueError(
            f"Experiment manifest must contain unique non-negative integer seeds: "
            f"path={manifest_path}, seeds={raw_seeds!r}."
        )
    authoritative = sorted(raw_seeds)
    if requested_seeds is None:
        return authoritative
    if (
        any(type(seed) is not int or seed < 0 for seed in requested_seeds)
        or len(set(requested_seeds)) != len(requested_seeds)
    ):
        raise ValueError(
            f"Requested seeds must be unique non-negative integers: requested={requested_seeds!r}, "
            f"authoritative={authoritative!r}, manifest={manifest_path}."
        )
    requested = sorted(requested_seeds)
    unconfigured = sorted(set(requested) - set(authoritative))
    if unconfigured:
        raise ValueError(
            f"Requested seeds are not configured in the experiment manifest: "
            f"unconfigured_seeds={unconfigured!r}, requested_seeds={requested!r}, "
            f"authoritative_seeds={authoritative!r}, manifest={manifest_path}."
        )
    return requested


def _read_normalized(
    analysis_root: Path,
    model: str,
    split: str,
    *,
    required_seeds: list[int] | None = None,
) -> pl.DataFrame:
    """Read exact model/split artifacts for manifest-authoritative seeds.

    The normalized files can contain hundreds of millions of rows for many
    methods.  A lazy Polars predicate keeps this reporting script practical
    while still concatenating its per-seed selections into one frame.  Only
    artifacts for manifest-authoritative seeds are loaded; stale seed
    directories are ignored.
    """
    authoritative_seeds = _authoritative_seeds(analysis_root, required_seeds)
    normalized = analysis_root / "analysis" / "normalized"
    sources = [
        normalized / f"seed_{seed}" / "predictions.parquet"
        for seed in authoritative_seeds
    ]
    missing_artifacts = [str(source) for source in sources if not source.is_file()]
    if missing_artifacts:
        missing_seeds = [
            seed for seed, source in zip(authoritative_seeds, sources)
            if not source.is_file()
        ]
        raise FileNotFoundError(
            f"Missing normalized prediction artifacts for manifest-authoritative seeds: "
            f"missing_seeds={missing_seeds!r}, missing_artifacts={missing_artifacts!r}, "
            f"authoritative_seeds={authoritative_seeds!r}, manifest={analysis_root / 'experiment_manifest.json'}, "
            f"expected_artifact_pattern={normalized / 'seed_<seed>' / 'predictions.parquet'}."
        )

    frames: list[pl.DataFrame] = []
    selected_seed_ids: set[int] = set()
    available_methods: set[str] = set()
    available_by_seed: dict[int, list[tuple[Path, list[tuple[str, str]]]]] = {}
    selected_columns = ["seed", "method", "split", "class", "score", "label", "valid"]
    for source in sources:
        seed_dir = source.parent.name
        raw_seed = seed_dir.removeprefix("seed_")
        try:
            directory_seed = int(raw_seed)
        except ValueError as exc:
            raise ValueError(
                f"Normalized prediction directory {source.parent} has non-integer seed suffix "
                f"{raw_seed!r}; expected seed_<integer>."
            ) from exc
        schema = pl.read_parquet_schema(source)
        missing = sorted(_REQUIRED_COLUMNS - set(schema))
        if missing:
            raise ValueError(
                f"Normalized artifact {source} is missing required columns={missing!r}; "
                f"actual_columns={list(schema)!r}."
            )
        for column in ("method", "split", "class"):
            if schema[column] != pl.String:
                raise ValueError(
                    f"Normalized artifact {source} column={column!r} must be a string; "
                    f"dtype={schema[column]!r}."
                )
        if not schema["seed"].is_integer():
            raise ValueError(
                f"Normalized artifact {source} column='seed' must be integer; "
                f"dtype={schema['seed']!r}, expected a seed_<integer> directory."
            )
        if schema["valid"] != pl.Boolean:
            raise ValueError(
                f"Normalized artifact {source} column='valid' must be boolean; "
                f"dtype={schema['valid']!r}."
            )
        if not schema["label"].is_integer() and schema["label"] != pl.Boolean:
            raise ValueError(
                f"Normalized artifact {source} column='label' must be integer or boolean; "
                f"dtype={schema['label']!r}."
            )
        if not schema["score"].is_numeric():
            raise ValueError(
                f"Normalized artifact {source} column='score' must be numeric; "
                f"dtype={schema['score']!r}."
            )

        scan = pl.scan_parquet(source)
        method_split_values = scan.select(["method", "split"]).unique().collect()
        if method_split_values.get_column("method").null_count() or method_split_values.get_column("split").null_count():
            raise ValueError(
                f"Normalized artifact {source} has null method/split values; "
                f"method_null_count={method_split_values.get_column('method').null_count()}, "
                f"split_null_count={method_split_values.get_column('split').null_count()}."
            )
        available_methods.update(method_split_values.get_column("method").to_list())
        available_pairs = sorted(
            {
                (
                    method_name,
                    "validation" if split_name == "val" else split_name,
                )
                for method_name, split_name in method_split_values.iter_rows()
            },
            key=str,
        )
        available_by_seed.setdefault(directory_seed, []).append((source, available_pairs))
        split_values = method_split_values.get_column("split").to_list()
        invalid_splits = sorted(set(split_values) - _SUPPORTED_SPLITS - {"val"}, key=str)
        if invalid_splits:
            raise ValueError(
                f"Normalized artifact {source} has unsupported split values={invalid_splits!r}; "
                f"expected_values={sorted(_SUPPORTED_SPLITS)!r} (with 'val' accepted as 'validation')."
            )
        source_split_values = [split]
        if split == "validation":
            source_split_values.append("val")
        selected = (
            scan.filter(pl.col("method") == model)
            .filter(pl.col("split").is_in(source_split_values))
            .select(selected_columns)
            .collect()
        )
        if selected.is_empty():
            continue
        seed_values = selected.get_column("seed")
        if seed_values.null_count() or set(seed_values.unique().to_list()) != {directory_seed}:
            raise ValueError(
                f"Normalized artifact {source} seed column disagrees with its directory: "
                f"directory_seed={directory_seed}, column_seeds={seed_values.unique().to_list()!r}, "
                f"null_count={seed_values.null_count()}."
            )
        selected_seed_ids.update(seed_values.unique().to_list())
        for column in ("method", "split", "class"):
            _validate_text_column(selected, column, source)
        valid_values = selected.get_column("valid")
        if valid_values.null_count():
            raise ValueError(
                f"Normalized artifact {source} selected model={model!r}, split={split!r} "
                f"has null values in column='valid'; null_count={valid_values.null_count()}."
            )
        valid_labels = selected.filter(pl.col("valid")).get_column("label")
        if valid_labels.null_count():
            raise ValueError(
                f"Normalized artifact {source} selected model={model!r}, split={split!r} "
                f"has null labels among valid rows; null_count={valid_labels.null_count()}."
            )
        frames.append(
            selected.with_columns(
                pl.when(pl.col("split") == "val")
                .then(pl.lit("validation"))
                .otherwise(pl.col("split"))
                .alias("split")
            )
        )
    discovered_seeds = sorted(available_by_seed)
    required_seed_values = discovered_seeds if required_seeds is None else sorted(set(required_seeds))
    missing_seeds = sorted(set(required_seed_values) - selected_seed_ids)
    if missing_seeds:
        missing_details: list[dict[str, Any]] = []
        for missing_seed in missing_seeds:
            artifacts = available_by_seed.get(missing_seed)
            if artifacts is None:
                missing_details.append(
                    {
                        "seed": missing_seed,
                        "artifact": None,
                        "available_methods_splits": [],
                    }
                )
            else:
                missing_details.extend(
                    {
                        "seed": missing_seed,
                        "artifact": str(source),
                        "available_methods_splits": available_pairs,
                    }
                    for source, available_pairs in artifacts
                )
        raise ValueError(
            f"Selected exact model={model!r}, split={split!r} lacks coverage for required seeds; "
            f"missing_seeds={missing_seeds!r}, missing_seed_details={missing_details!r}, "
            f"requested_seeds={required_seed_values!r}, discovered_seeds={discovered_seeds!r}."
        )
    if model not in available_methods:
        raise ValueError(
            f"Requested exact model={model!r} is absent; available_models={sorted(available_methods)!r}."
        )
    if not frames:
        raise ValueError(
            f"No rows found for exact model={model!r}, split={split!r}; "
            f"available_models={sorted(available_methods)!r}, discovered_seeds={discovered_seeds!r}."
        )
    return pl.concat(frames, how="vertical_relaxed")


def _validate_selected_rows(rows: pl.DataFrame, model: str, split: str) -> None:
    """Validate score/label values used as a continuous PR input."""
    rows = rows.filter(pl.col("valid"))
    if rows.is_empty():
        return
    score = rows.get_column("score")
    if not score.dtype.is_numeric():
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have non-numeric score "
            f"dtype={score.dtype!r}; expected finite continuous numeric scores."
        )
    if score.null_count():
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have null scores; "
            f"null_count={score.null_count()}, selected_rows={rows.height}."
        )
    score_values = score.cast(pl.Float64).to_numpy()
    if not np.isfinite(score_values).all():
        bad = score.filter(~score.cast(pl.Float64).is_finite()).head(10).to_list()
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have non-finite scores; "
            f"bad_values={bad!r}, selected_rows={rows.height}."
        )
    labels = rows.get_column("label")
    if labels.null_count():
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have null labels; "
            f"null_count={labels.null_count()}"
        )
    invalid = rows.filter(~pl.col("label").is_in([0, 1]))
    if not invalid.is_empty():
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have non-binary labels; "
            f"invalid_values={invalid.get_column('label').unique().to_list()!r}, "
            f"sample_rows={invalid.head(5).to_dicts()!r}."
        )
    # Cast only after the binary invariant has been checked so out-of-range
    # integer labels produce this contextual error instead of a cast error.
    label_values = labels.cast(pl.Int8)
    # Keep this explicit so a future change cannot accidentally use another
    # label representation when calculating support and sklearn inputs.
    if label_values.null_count():
        raise ValueError(
            f"Selected normalized rows for model={model!r}, split={split!r} have null labels; "
            f"null_count={label_values.null_count()}."
        )


def _atomic_figure(path: Path, figure: Any, output_format: str, dpi: int) -> None:
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=f".{output_format}", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, format=output_format, dpi=dpi, bbox_inches="tight")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_summary(path: Path, frame: pl.DataFrame) -> None:
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".csv", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        frame.write_csv(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _ensure_output_available(
    output_dir: Path, generated: list[Path], force: bool
) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output destination {output_dir} exists but is not a directory.")
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(
            f"Refusing to use non-empty output directory {output_dir}; pass --force to overwrite generated files. "
            "Unrelated files will not be deleted."
        )
    if not force:
        existing = [str(path) for path in generated if path.exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing generated files={existing!r}; pass --force."
            )
    output_dir.mkdir(parents=True, exist_ok=True)


def _precision_recall_at_thresholds(
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    positive_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate one seed's PR counts without a threshold-by-row matrix.

    Sorting once makes the rows predicted positive at a threshold a suffix of
    the sorted scores.  ``side="left"`` is important: it preserves the
    ``score >= threshold`` boundary for tied scores.
    """
    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    first_predicted = np.searchsorted(sorted_scores, thresholds, side="left")
    suffix_true_positive = np.empty(sorted_labels.size + 1, dtype=np.int64)
    suffix_true_positive[-1] = 0
    suffix_true_positive[:-1] = np.cumsum(sorted_labels[::-1], dtype=np.int64)[::-1]
    predicted_positive = sorted_labels.size - first_predicted
    true_positive = suffix_true_positive[first_predicted]
    precision = np.divide(
        true_positive,
        predicted_positive,
        out=np.ones(thresholds.shape, dtype=float),
        where=predicted_positive != 0,
    )
    recall = true_positive / positive_count
    return precision, recall


def _plot_class(
    rows: pl.DataFrame,
    class_name: str,
    seeds: list[int],
    model: str,
    split: str,
) -> tuple[Any, dict[str, Any]]:
    """Plot one equally weighted mean PR curve over the selected seeds.

    The threshold grid is the sorted union of all finite observed scores.  It
    is ascending so recall is in the usual decreasing direction, followed by
    one no-predictions endpoint (precision=1, recall=0).  Counts are always
    calculated independently for each seed before taking the arithmetic mean.
    """
    figure, axis = plt.subplots(figsize=(8, 6))
    diagnostics: list[str] = []
    seed_data: list[tuple[int, np.ndarray, np.ndarray, int, int, int, float]] = []
    seed_counts: list[tuple[int, int, int]] = []

    for seed in seeds:
        class_rows = rows.filter((pl.col("class") == class_name) & (pl.col("seed") == seed))
        valid_rows = class_rows.filter(pl.col("valid"))
        valid_count = valid_rows.height
        if valid_count == 0:
            diagnostics.append(f"seed={seed}: no valid rows")
            seed_counts.append((0, 0, 0))
            continue
        labels = valid_rows.get_column("label").cast(pl.Int8).to_numpy()
        scores = valid_rows.get_column("score").cast(pl.Float64).to_numpy()
        positive_count = int(np.sum(labels == 1))
        negative_count = int(np.sum(labels == 0))
        seed_counts.append((valid_count, positive_count, negative_count))
        if positive_count == 0:
            diagnostics.append(f"seed={seed}: no positive valid labels (valid={valid_count})")
            continue
        ap = float(average_precision_score(labels, scores))
        if not np.isfinite(ap):
            diagnostics.append(f"seed={seed}: average precision is non-finite (valid={valid_count})")
            continue
        seed_data.append((seed, labels, scores, valid_count, positive_count, negative_count, ap))

    unavailable = len(seed_data) != len(seeds)
    if unavailable:
        reason = "; ".join(diagnostics)
        status = "unavailable"
        axis.text(
            0.5,
            0.5,
            "No mean curve available for all selected seeds",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    else:
        # Build the sorted union incrementally to avoid an all-seed score
        # concatenation temporary.  Each local array is released before the
        # next seed is processed, while ``thresholds`` remains the only union.
        thresholds = np.empty(0, dtype=np.float64)
        for _, _, scores, _, _, _, _ in seed_data:
            seed_thresholds = np.unique(scores[np.isfinite(scores)])
            thresholds = np.union1d(thresholds, seed_thresholds)
        # The extra threshold is strictly above every observed score and thus
        # gives the standard no-predictions endpoint for every seed.
        thresholds = np.concatenate([thresholds, [np.nextafter(thresholds[-1], np.inf)]])
        precision_sum = np.zeros(thresholds.shape, dtype=float)
        recall_sum = np.zeros(thresholds.shape, dtype=float)
        prevalences: list[float] = []
        aps: list[float] = []
        for _, labels, scores, valid_count, positive_count, negative_count, ap in seed_data:
            precision, recall = _precision_recall_at_thresholds(
                labels, scores, thresholds, positive_count
            )
            precision_sum += precision
            recall_sum += recall
            prevalences.append(positive_count / valid_count)
            aps.append(ap)
        mean_precision = precision_sum / len(seed_data)
        mean_recall = recall_sum / len(seed_data)
        mean_ap = float(np.mean(aps))
        std_ap = float(np.std(aps, ddof=0))
        mean_prevalence = float(np.mean(prevalences))
        axis.plot(
            mean_recall,
            mean_precision,
            color="tab:blue",
            linewidth=2,
            label=f"mean seed PR (AP={mean_ap:.3f} ± {std_ap:.3f}, n={len(seeds)})",
        )
        axis.axhline(
            mean_prevalence,
            color="tab:gray",
            linestyle=":",
            linewidth=1.2,
            label=f"mean seed prevalence baseline={mean_prevalence:.3f}",
        )
        status = "plotted"
        reason = ""

    total_valid = sum(counts[0] for counts in seed_counts)
    total_positive = sum(counts[1] for counts in seed_counts)
    total_negative = sum(counts[2] for counts in seed_counts)
    aps = [data[6] for data in seed_data]
    prevalences = [data[4] / data[3] for data in seed_data]
    summary = {
        "model": model,
        "split": split,
        "class": class_name,
        "selected_seeds": json.dumps(seeds),
        "seed_count": len(seeds),
        "total_valid_count": total_valid,
        "total_positive_count": total_positive,
        "total_negative_count": total_negative,
        "mean_seed_average_precision": float(np.mean(aps)) if aps and not unavailable else None,
        "std_seed_average_precision": float(np.std(aps, ddof=0)) if aps and not unavailable else None,
        "mean_seed_prevalence": float(np.mean(prevalences)) if prevalences and not unavailable else None,
        "status": status,
        "reason": reason,
    }

    axis.set_xlabel("Recall (unweighted mean across seeds)")
    axis.set_ylabel("Precision (unweighted mean across seeds)")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_title(f"Macro-averaged precision-recall: {model} | class={class_name} | split={split}")
    axis.grid(True, alpha=0.3)
    if not unavailable:
        axis.legend(loc="best", fontsize="small")
    figure.tight_layout()
    return figure, summary


def run(
    analysis_root: str | Path,
    model: str,
    output_dir: str | Path,
    *,
    split: str = "test",
    classes: list[str] | None = None,
    seeds: list[int] | None = None,
    output_format: str = "png",
    dpi: int = 150,
    force: bool = False,
) -> list[Path]:
    if split == "val":
        split = "validation"
    if split not in _SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {sorted(_SUPPORTED_SPLITS)!r} (or 'val').")
    if dpi <= 0:
        raise ValueError(f"DPI must be positive, got {dpi!r}.")
    root = Path(analysis_root).expanduser()
    frame = _read_normalized(root, model, split, required_seeds=seeds)
    selected = frame.filter((pl.col("method") == model) & (pl.col("split") == split))
    if selected.is_empty():
        raise ValueError(
            f"No rows found for exact model={model!r}, split={split!r}; "
            f"available_rows={frame.height}, available_splits={frame.get_column('split').unique().to_list()!r}."
        )
    available_seeds = sorted(selected.get_column("seed").unique().to_list())
    selected_seeds = available_seeds if seeds is None else sorted(set(seeds))
    missing_seeds = sorted(set(selected_seeds) - set(available_seeds))
    if missing_seeds:
        raise ValueError(
            f"Requested seeds={missing_seeds!r} are absent for model={model!r}, split={split!r}; "
            f"available_seeds={available_seeds!r}."
        )
    selected = selected.filter(pl.col("seed").is_in(selected_seeds))
    available_classes = sorted(selected.get_column("class").unique().to_list(), key=str)
    selected_classes = available_classes if classes is None else list(dict.fromkeys(classes))
    missing_classes = [name for name in selected_classes if name not in set(available_classes)]
    if missing_classes:
        raise ValueError(
            f"Requested classes={missing_classes!r} are absent for model={model!r}, split={split!r}, "
            f"seeds={selected_seeds!r}; available_classes={available_classes!r}."
        )
    if not selected_classes or not selected_seeds:
        raise ValueError(
            f"Selection is empty for model={model!r}, split={split!r}; "
            f"classes={selected_classes!r}, seeds={selected_seeds!r}."
        )
    _validate_selected_rows(selected, model, split)

    output = Path(output_dir).expanduser()
    figure_paths = [output / f"{_safe_class_filename(name)}.{output_format}" for name in selected_classes]
    summary_path = output / "precision_recall_summary.csv"
    generated = [*figure_paths, summary_path]
    if len({path.name for path in figure_paths}) != len(figure_paths):
        raise ValueError(
            f"Selected classes map to duplicate filenames; classes={selected_classes!r}, "
            f"filenames={[path.name for path in figure_paths]!r}."
        )
    _ensure_output_available(output, generated, force)

    all_summary: list[dict[str, Any]] = []
    written: list[Path] = []
    for class_name, destination in zip(selected_classes, figure_paths):
        figure, class_summary = _plot_class(selected, class_name, selected_seeds, model, split)
        _atomic_figure(destination, figure, output_format, dpi)
        plt.close(figure)
        all_summary.append(class_summary)
        written.append(destination)
    summary_frame = pl.DataFrame(all_summary).sort("class")
    _atomic_summary(summary_path, summary_frame)
    written.append(summary_path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-root",
        required=True,
        help="Multiple-seed analysis root containing experiment_manifest.json and normalized seed artifacts; manifest seeds are authoritative.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Exact method/model name; each class gets one unweighted mean-over-seeds PR curve.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for one macro-averaged per-class figure and one summary CSV.",
    )
    parser.add_argument("--split", choices=("train", "validation", "val", "test"), default="test")
    parser.add_argument("--class", dest="classes", action="append", help="Class to plot; repeatable (default: all).")
    parser.add_argument("--seed", dest="seeds", action="append", type=int, help="Seed to plot; repeatable (default: all).")
    parser.add_argument("--format", dest="output_format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--force", action="store_true", help="Allow overwriting generated files; unrelated files are preserved.")
    args = parser.parse_args(argv)
    run(
        args.analysis_root,
        args.model,
        args.output_dir,
        split=args.split,
        classes=args.classes,
        seeds=args.seeds,
        output_format=args.output_format,
        dpi=args.dpi,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
