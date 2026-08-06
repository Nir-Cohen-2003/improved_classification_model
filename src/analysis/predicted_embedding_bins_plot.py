"""Fast plotting of persisted predicted-embedding bin metrics.

This module is deliberately plotting-only: it reads ``metrics_by_bin.parquet``
and ``molecule_bins.parquet`` for the existing bin plots, and the producer's
validated ``prediction_rows.parquet`` for cumulative scores. It never imports
or invokes the analysis producer, inference, normalization, or embedding/bins
code. One title-free figure is written per split; reverse-ablation values are
shown as a filled Oracle-gap band.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_REQUIRED_COLUMNS = {
    "model", "seed", "split", "comparison", "bin", "n_molecules", "n_rows",
    "precision", "recall", "f1", "n",
}
_COMPARISONS = ("normal", "reverse")
_METRICS = ("f1", "precision", "recall")
_MODEL_NAMES = {"tabpfn": "TabPFN", "xgboost": "XGBoost", "mlp": "MLP"}
_MODEL_COLORS = ("#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")
_COSINE_COLUMNS = {"model", "seed", "split", "bin", "cosine_similarity"}
_PREDICTION_COLUMNS = {"model", "seed", "split", "comparison", "base_inchikey", "class", "label", "valid", "prediction"}


def _rates(rows: pl.DataFrame) -> dict[str, float | None]:
    """Calculate persisted prediction-row rates with producer-compatible semantics."""
    rows = rows.filter(pl.col("valid"))
    if rows.is_empty():
        return {"precision": None, "recall": None, "f1": None, "n": 0}
    labels = rows["label"].to_numpy().astype(bool)
    predictions = rows["prediction"].to_numpy().astype(bool)
    true_positives = int(np.sum(labels & predictions))
    false_positives = int(np.sum(~labels & predictions))
    false_negatives = int(np.sum(labels & ~predictions))
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else None
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else None
    # F1 is zero when both defined rates are zero, and undefined when either
    # rate has an undefined denominator.
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else 0.0 if precision == 0.0 and recall == 0.0 else None
    )
    return {"precision": precision, "recall": recall, "f1": f1, "n": int(len(labels))}


def _normalize_comparisons(comparisons: Iterable[str]) -> list[str]:
    return ["reverse" if comparison == "oracle" else comparison for comparison in comparisons]


def _validate_filter_values(frame: pl.DataFrame, column: str, values: Iterable[object]) -> None:
    requested = list(values)
    available = set(frame.get_column(column).drop_nulls().to_list())
    missing = [value for value in requested if value not in available]
    if missing:
        raise ValueError(
            f"Filter {column} values={missing!r} are absent from metrics artifact; "
            f"requested={requested!r}, available={sorted(available, key=str)!r}."
        )


def read_metrics(
    path: str | Path,
    *,
    models: Iterable[str] | None = None,
    splits: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    comparisons: Iterable[str] = _COMPARISONS,
) -> pl.DataFrame:
    """Read and validate only the persisted per-seed metrics table."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Metrics artifact does not exist: {source}.")
    if source.suffix != ".parquet":
        raise ValueError(f"Plot metrics input must be a parquet file, got {source}.")
    frame = pl.read_parquet(source)
    missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(
            f"Metrics artifact {source} is missing columns={missing!r}; "
            f"columns={frame.columns!r}."
        )
    if frame.is_empty():
        raise ValueError(f"Metrics artifact {source} is empty; cannot create a plot.")
    for column in ("model", "split", "comparison"):
        series = frame.get_column(column)
        if series.dtype != pl.String:
            raise ValueError(
                f"Metrics artifact {source} column={column!r} must be string; "
                f"dtype={series.dtype!r}, values={series.head(3).to_list()!r}."
            )
        if series.null_count():
            raise ValueError(
                f"Metrics artifact {source} has null values in column={column!r}: "
                f"null_count={series.null_count()}."
            )
    for column in ("seed", "bin"):
        series = frame.get_column(column)
        if not series.dtype.is_integer():
            raise ValueError(
                f"Metrics artifact {source} column={column!r} must be integer; "
                f"dtype={series.dtype!r}, values={series.head(5).to_list()!r}."
            )
        if series.null_count():
            raise ValueError(
                f"Metrics artifact {source} has null values in column={column!r}: "
                f"null_count={series.null_count()}, values={series.head(5).to_list()!r}."
            )
    invalid_comparisons = sorted(
        set(frame.get_column("comparison").unique().to_list()) - set(_COMPARISONS), key=str
    )
    if invalid_comparisons:
        raise ValueError(
            f"Metrics artifact {source} has unsupported comparison values={invalid_comparisons!r}; "
            f"expected={list(_COMPARISONS)!r}."
        )
    for column in _METRICS:
        series = frame.get_column(column)
        if series.dtype != pl.Null and not series.dtype.is_numeric():
            raise ValueError(
                f"Metrics artifact {source} column={column!r} must be numeric or null; dtype={series.dtype!r}."
            )
        # Published reports may contain nulls for metrics that are undefined
        # (for example, precision with no predicted positives).  They are
        # discarded only after the caller selects the metric to plot.
        values = series.drop_nulls()
        if values.is_empty():
            continue
        if not values.is_finite().all():
            raise ValueError(
                f"Metrics artifact {source} has non-finite metric values in column={column!r}: "
                f"values={series.to_list()!r}."
            )
    if frame.get_column("bin").null_count() or frame.filter(pl.col("bin") < 1).height:
        raise ValueError(
            f"Metrics artifact {source} has invalid bin values; "
            f"bins={frame.get_column('bin').to_list()!r}."
        )
    keys = ["model", "seed", "split", "comparison", "bin"]
    duplicates = frame.group_by(keys).len().filter(pl.col("len") > 1)
    if not duplicates.is_empty():
        raise ValueError(
            f"Metrics artifact {source} has duplicate per-seed bin rows; "
            f"examples={duplicates.head(3).to_dicts()!r}."
        )

    selected_comparisons = _normalize_comparisons(comparisons)
    if not selected_comparisons:
        raise ValueError("At least one comparison must be selected; expected normal, reverse, or both.")
    _validate_filter_values(frame, "comparison", selected_comparisons)
    invalid_requested = sorted(set(selected_comparisons) - set(_COMPARISONS), key=str)
    if invalid_requested:
        raise ValueError(
            f"Requested comparison values={invalid_requested!r} are unsupported; "
            f"expected={list(_COMPARISONS)!r}."
        )
    model_values = list(models) if models is not None else None
    split_values = list(splits) if splits is not None else None
    seed_values = list(seeds) if seeds is not None else None
    if model_values is not None:
        _validate_filter_values(frame, "model", model_values)
    if split_values is not None:
        _validate_filter_values(frame, "split", split_values)
    if seed_values is not None:
        _validate_filter_values(frame, "seed", seed_values)
    selected = frame.filter(pl.col("comparison").is_in(selected_comparisons))
    if model_values is not None:
        selected = selected.filter(pl.col("model").is_in(model_values))
    if split_values is not None:
        selected = selected.filter(pl.col("split").is_in(split_values))
    if seed_values is not None:
        selected = selected.filter(pl.col("seed").is_in(seed_values))
    if selected.is_empty():
        raise ValueError(
            f"Selected filters produced no metric rows from {source}: "
            f"models={model_values!r}, splits={split_values!r}, seeds={seed_values!r}, "
            f"comparisons={selected_comparisons!r}."
        )
    return selected


def aggregate_metrics(frame: pl.DataFrame, metric: str = "f1", *, aggregate_seeds: bool = True) -> pl.DataFrame:
    """Aggregate persisted seed values for display, with sample standard deviation."""
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {list(_METRICS)!r}.")
    required = _REQUIRED_COLUMNS - {"precision", "recall", "f1"} | {metric}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot aggregate metrics; missing columns={missing!r}; columns={frame.columns!r}.")
    selected = frame.filter(pl.col(metric).is_not_null())
    if selected.is_empty():
        raise ValueError(
            f"No non-null values remain for selected metric={metric!r}; "
            f"rows={frame.height}, null_count={frame.get_column(metric).null_count()}."
        )
    if aggregate_seeds:
        return (
            selected.group_by(["model", "split", "comparison", "bin"])
            .agg([
                pl.col(metric).mean().alias("metric_mean"),
                pl.col(metric).std(ddof=1).alias("metric_std"),
                pl.len().alias("seed_count"),
            ])
            .sort(["model", "split", "comparison", "bin"])
        )
    return selected.select(
        ["model", "seed", "split", "comparison", "bin", pl.col(metric).alias("metric_mean")]
    ).with_columns([
        pl.lit(None, dtype=pl.Float64).alias("metric_std"),
        pl.lit(1, dtype=pl.UInt32).alias("seed_count"),
    ]).sort(["model", "split", "comparison", "seed", "bin"])


def read_prediction_rows(
    path: str | Path,
    *,
    models: Iterable[str] | None = None,
    splits: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    comparisons: Iterable[str] = _COMPARISONS,
) -> pl.DataFrame:
    """Read the producer's provenance-backed molecule/class prediction rows."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Prediction-rows artifact does not exist: {source}.")
    if source.suffix != ".parquet":
        raise ValueError(f"Prediction-rows input must be a parquet file, got {source}.")
    frame = pl.read_parquet(source)
    missing = sorted(_PREDICTION_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Prediction-rows artifact {source} is missing columns={missing!r}; columns={frame.columns!r}.")
    if frame.is_empty():
        raise ValueError(f"Prediction-rows artifact {source} is empty; cannot calculate cumulative scores.")
    for column in ("model", "split", "comparison", "base_inchikey", "class"):
        values = frame.get_column(column)
        if values.dtype != pl.String or values.null_count():
            raise ValueError(f"Prediction-rows artifact {source} column={column!r} must be non-null string; dtype={values.dtype!r}, null_count={values.null_count()}.")
    for column in ("seed",):
        values = frame.get_column(column)
        if not values.dtype.is_integer() or values.null_count():
            raise ValueError(f"Prediction-rows artifact {source} column={column!r} must be non-null integer; dtype={values.dtype!r}, null_count={values.null_count()}.")
    label_values = frame.get_column("label")
    if not label_values.dtype.is_integer() or label_values.null_count():
        raise ValueError(
            f"Prediction-rows artifact {source} column='label' must be non-null integer; "
            f"dtype={label_values.dtype!r}, null_count={label_values.null_count()}, "
            f"values={label_values.head(10).to_list()!r}."
        )
    invalid_labels = frame.filter(~pl.col("label").is_in([0, 1]))
    if not invalid_labels.is_empty():
        raise ValueError(
            f"Prediction-rows artifact {source} column='label' must contain binary 0/1 values; "
            f"invalid_values={invalid_labels.get_column('label').unique().to_list()!r}, "
            f"sample_rows={invalid_labels.head(10).to_dicts()!r}."
        )
    for column in ("valid", "prediction"):
        values = frame.get_column(column)
        if values.dtype != pl.Boolean or values.null_count():
            raise ValueError(
                f"Prediction-rows artifact {source} column={column!r} must be non-null boolean; "
                f"dtype={values.dtype!r}, null_count={values.null_count()}, "
                f"values={values.head(10).to_list()!r}."
            )
    invalid = sorted(set(frame.get_column("comparison").unique().to_list()) - set(_COMPARISONS), key=str)
    if invalid:
        raise ValueError(f"Prediction-rows artifact {source} has unsupported comparison values={invalid!r}; expected={list(_COMPARISONS)!r}.")
    keys = ["model", "seed", "split", "comparison", "base_inchikey", "class"]
    duplicate = frame.group_by(keys).len().filter(pl.col("len") != 1)
    if not duplicate.is_empty():
        raise ValueError(f"Prediction-rows artifact {source} has duplicate molecule/class rows; examples={duplicate.head(3).to_dicts()!r}.")
    pair_columns = ["model", "seed", "split", "base_inchikey", "class", "label", "valid"]
    normal = frame.filter(pl.col("comparison") == "normal").select(pair_columns).sort(["model", "seed", "split", "base_inchikey", "class"])
    reverse = frame.filter(pl.col("comparison") == "reverse").select(pair_columns).sort(["model", "seed", "split", "base_inchikey", "class"])
    if normal.to_dicts() != reverse.to_dicts():
        raise ValueError(f"Prediction-rows artifact {source} has unpaired normal/reverse molecule/class labels or valid masks.")
    selected_comparisons = _normalize_comparisons(comparisons)
    if not selected_comparisons:
        raise ValueError("At least one comparison must be selected; expected normal, reverse, or both.")
    invalid_requested = sorted(set(selected_comparisons) - set(_COMPARISONS), key=str)
    if invalid_requested:
        raise ValueError(f"Requested comparison values={invalid_requested!r} are unsupported; expected={list(_COMPARISONS)!r}.")
    for column, values in (("model", models), ("split", splits), ("seed", seeds)):
        if values is not None:
            _validate_filter_values(frame, column, values)
    selected = frame.filter(pl.col("comparison").is_in(selected_comparisons))
    if models is not None:
        selected = selected.filter(pl.col("model").is_in(list(models)))
    if splits is not None:
        selected = selected.filter(pl.col("split").is_in(list(splits)))
    if seeds is not None:
        selected = selected.filter(pl.col("seed").is_in(list(seeds)))
    if selected.is_empty():
        raise ValueError(f"Selected prediction-row filters produced no rows from {source}: models={models!r}, splits={splits!r}, seeds={seeds!r}, comparisons={selected_comparisons!r}.")
    return selected


def _validate_cumulative_bounds(lower_bound: float, upper_bound: float, threshold_count: int) -> None:
    if not isinstance(lower_bound, (int, float)) or not np.isfinite(lower_bound) or not -1 <= lower_bound <= 1:
        raise ValueError(f"cumulative_lower_bound must be finite in [-1, 1], got {lower_bound!r}.")
    if not isinstance(upper_bound, (int, float)) or not np.isfinite(upper_bound) or not -1 <= upper_bound <= 1:
        raise ValueError(f"cumulative_upper_bound must be finite in [-1, 1], got {upper_bound!r}.")
    if lower_bound >= upper_bound:
        raise ValueError(f"cumulative_lower_bound must be less than cumulative_upper_bound, got lower={lower_bound!r}, upper={upper_bound!r}.")
    if not isinstance(threshold_count, int) or threshold_count < 2:
        raise ValueError(f"cumulative_threshold_count must be at least 2, got {threshold_count!r}.")


def cumulative_scores(
    prediction_rows: pl.DataFrame,
    molecule_bins: pl.DataFrame,
    *,
    lower_bound: float,
    upper_bound: float,
    threshold_count: int,
    metric: str = "f1",
) -> pl.DataFrame:
    """Score each seed/comparison at inclusive cosine thresholds.

    Rows are joined to molecule-level cosine values before filtering; no
    persisted bin-level metrics are used for this calculation.
    """
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {list(_METRICS)!r}.")
    _validate_cumulative_bounds(lower_bound, upper_bound, threshold_count)
    missing = sorted(_PREDICTION_COLUMNS - set(prediction_rows.columns))
    if missing:
        raise ValueError(f"Cannot calculate cumulative scores; prediction rows missing columns={missing!r}.")
    missing = sorted(_COSINE_COLUMNS - set(molecule_bins.columns))
    if missing:
        raise ValueError(f"Cannot calculate cumulative scores; molecule bins missing columns={missing!r}.")
    cosine_keys = ["model", "seed", "split", "base_inchikey"]
    duplicate_cosine = molecule_bins.group_by(cosine_keys).len().filter(pl.col("len") != 1)
    if not duplicate_cosine.is_empty():
        raise ValueError(f"Molecule-bin artifact has duplicate molecule cosine rows; examples={duplicate_cosine.head(3).to_dicts()!r}.")
    prediction_groups = prediction_rows.select(cosine_keys).unique()
    cosine_groups = molecule_bins.select(cosine_keys).unique()
    if prediction_groups.join(cosine_groups, on=cosine_keys, how="anti").height or cosine_groups.join(prediction_groups, on=cosine_keys, how="anti").height:
        raise ValueError("Prediction rows and molecule bins do not contain exactly matching model/seed/split/molecule keys.")
    joined = prediction_rows.join(molecule_bins.select(cosine_keys + ["cosine_similarity"]), on=cosine_keys, how="left", validate="m:1")
    if joined["cosine_similarity"].null_count():
        raise ValueError("Prediction rows contain molecules without a validated cosine-similarity value.")
    thresholds = np.linspace(lower_bound, upper_bound, threshold_count).tolist()
    results: list[dict[str, object]] = []
    for keys, group in joined.group_by(["model", "seed", "split", "comparison"], maintain_order=True):
        model, seed, split, comparison = keys
        for threshold in thresholds:
            selected = group.filter(pl.col("cosine_similarity") >= threshold)
            rates = _rates(selected)
            results.append({"model": model, "seed": seed, "split": split, "comparison": comparison, "threshold": float(threshold), "n_molecules": selected["base_inchikey"].n_unique(), "n_rows": selected.height, **rates})
    return pl.DataFrame(results).sort(["model", "seed", "split", "comparison", "threshold"])


def aggregate_cumulative_scores(frame: pl.DataFrame, metric: str = "f1", *, aggregate_seeds: bool = True) -> pl.DataFrame:
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {list(_METRICS)!r}.")
    if metric not in frame.columns:
        raise ValueError(f"Cumulative scores are missing metric={metric!r}; columns={frame.columns!r}.")
    selected = frame.filter(pl.col(metric).is_not_null())
    if selected.is_empty():
        raise ValueError(f"No non-null values remain for cumulative metric={metric!r}.")
    if not aggregate_seeds:
        return selected.select(["model", "seed", "split", "comparison", "threshold", pl.col(metric).alias("metric_mean")]).with_columns([pl.lit(None, dtype=pl.Float64).alias("metric_std"), pl.lit(1, dtype=pl.UInt32).alias("seed_count")]).sort(["model", "split", "comparison", "seed", "threshold"])
    return selected.group_by(["model", "split", "comparison", "threshold"]).agg([pl.col(metric).mean().alias("metric_mean"), pl.col(metric).std(ddof=1).alias("metric_std"), pl.len().alias("seed_count")]).sort(["model", "split", "comparison", "threshold"])


def _validate_cumulative_baselines(
    frame: pl.DataFrame,
    metric: str,
    *,
    aggregate_seeds: bool,
) -> None:
    """Require a normal baseline wherever reverse values would be plotted."""
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {list(_METRICS)!r}.")
    if metric not in frame.columns:
        raise ValueError(f"Cumulative scores are missing metric={metric!r}; columns={frame.columns!r}.")
    group_columns = ["model", "split"] if aggregate_seeds else ["model", "seed", "split"]
    issues: list[str] = []
    for key_values, group in frame.group_by(group_columns, maintain_order=True):
        key_values = key_values if isinstance(key_values, tuple) else (key_values,)
        normal = group.filter((pl.col("comparison") == "normal") & pl.col(metric).is_not_null())
        reverse = group.filter((pl.col("comparison") == "reverse") & pl.col(metric).is_not_null())
        if normal.is_empty() and not reverse.is_empty():
            identifiers = ", ".join(
                f"{column}={value!r}" for column, value in zip(group_columns, key_values)
            )
            thresholds = sorted(reverse.get_column("threshold").unique().to_list())
            issues.append(
                f"{identifiers}, metric={metric!r}, thresholds={thresholds!r}, "
                f"normal_non_null_count=0, reverse_non_null_count={reverse.height}"
            )
    if issues:
        raise ValueError(
            "Cumulative Oracle-gap plotting requires a defined normal baseline; "
            "the selected normal metric is undefined at every threshold while "
            f"reverse values exist: {'; '.join(issues)}."
        )


def _display_model(model: str) -> str:
    """Return the manuscript-facing capitalization for a model name."""
    return _MODEL_NAMES.get(model.casefold(), model.replace("_", " ").title())


def read_cosine_bins(path: str | Path) -> pl.DataFrame:
    """Read the persisted molecule/bin cosine artifact without recomputing it."""
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Molecule-bin cosine artifact does not exist: {source}.")
    if source.suffix != ".parquet":
        raise ValueError(f"Molecule-bin input must be a parquet file, got {source}.")
    frame = pl.read_parquet(source)
    missing = sorted(_COSINE_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(
            f"Molecule-bin artifact {source} is missing columns={missing!r}; "
            f"columns={frame.columns!r}."
        )
    if frame.is_empty():
        raise ValueError(f"Molecule-bin artifact {source} is empty; cannot summarize cosine quality.")
    for column in ("model", "split"):
        series = frame.get_column(column)
        if series.dtype != pl.String or series.null_count():
            raise ValueError(
                f"Molecule-bin artifact {source} column={column!r} must be non-null string; "
                f"dtype={series.dtype!r}, null_count={series.null_count()}."
            )
    for column in ("seed", "bin"):
        series = frame.get_column(column)
        if not series.dtype.is_integer() or series.null_count():
            raise ValueError(
                f"Molecule-bin artifact {source} column={column!r} must be non-null integer; "
                f"dtype={series.dtype!r}, null_count={series.null_count()}."
            )
    cosine = frame.get_column("cosine_similarity")
    if not cosine.dtype.is_numeric() or cosine.null_count() or not cosine.is_finite().all():
        raise ValueError(
            f"Molecule-bin artifact {source} cosine_similarity must be non-null finite numeric; "
            f"dtype={cosine.dtype!r}, null_count={cosine.null_count()}, values={cosine.head(5).to_list()!r}."
        )
    invalid_bins = frame.filter(pl.col("bin") < 1)
    if not invalid_bins.is_empty():
        raise ValueError(
            f"Molecule-bin artifact {source} has invalid bin values; "
            f"examples={invalid_bins.get_column('bin').head(5).to_list()!r}."
        )
    return frame


def summarize_cosine_quality(frame: pl.DataFrame) -> pl.DataFrame:
    """Summarize cosine quality by model/split/bin, keeping seed variation explicit.

    Counts and cosine means are first computed per seed.  Thus the output does
    not imply that molecules from different seeds form one pooled population.
    ``cosine_lower`` and ``cosine_upper`` are the range of per-seed means.
    """
    missing = sorted(_COSINE_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot summarize cosine quality; missing columns={missing!r}; columns={frame.columns!r}.")
    count_expression = (
        pl.col("base_inchikey").n_unique().alias("n_molecules")
        if "base_inchikey" in frame.columns
        else pl.len().alias("n_molecules")
    )
    per_seed = (
        frame.group_by(["model", "seed", "split", "bin"])
        .agg([
            pl.col("cosine_similarity").mean().alias("cosine_seed_mean"),
            count_expression,
        ])
    )
    summary = (
        per_seed.group_by(["model", "split", "bin"])
        .agg([
            pl.col("cosine_seed_mean").mean().alias("cosine_mean"),
            pl.col("cosine_seed_mean").std(ddof=1).alias("cosine_std"),
            pl.col("cosine_seed_mean").min().alias("cosine_lower"),
            pl.col("cosine_seed_mean").max().alias("cosine_upper"),
            pl.col("n_molecules").mean().alias("n_molecules"),
            pl.col("n_molecules").std(ddof=1).alias("n_molecules_std"),
            pl.len().alias("seed_count"),
        ])
        .sort(["model", "split", "bin"])
    )
    return summary


def _canonical_output_path(path: Path) -> Path:
    """Return the path identity used when checking a planned output set."""
    return path.expanduser().resolve(strict=False)


def _validate_planned_output_paths(paths: Iterable[Path], *, force: bool) -> None:
    """Reject ambiguous plans and, unless forced, every existing destination."""
    planned = list(paths)
    by_canonical: dict[Path, list[Path]] = {}
    for path in planned:
        by_canonical.setdefault(_canonical_output_path(path), []).append(path)
    duplicate_groups = [
        (canonical, aliases) for canonical, aliases in by_canonical.items() if len(aliases) > 1
    ]
    if duplicate_groups:
        details = [
            {"canonical": str(canonical), "planned": [str(path) for path in aliases]}
            for canonical, aliases in duplicate_groups
        ]
        raise ValueError(
            "Planned output paths are not unique; refusing to start because multiple outputs "
            f"would target the same file: duplicates={details!r}."
        )
    existing = [path for path in planned if path.exists() or path.is_symlink()]
    if existing and not force:
        raise FileExistsError(
            "Refusing to overwrite existing planned outputs without --force; "
            f"outputs={[str(path) for path in existing]!r}."
        )


def _plan_cumulative_destinations(
    parent: Path,
    output_stem: str,
    splits: Iterable[str],
    output_format: str,
    normal_destinations: Iterable[Path],
) -> list[Path]:
    """Keep legacy cumulative names unless they collide with normal figures.

    A split can itself be named ``cumulative_<other split>``.  In that case the
    colliding cumulative figure is placed in a deterministic namespace rather
    than allowing the later write to replace the normal figure.
    """
    selected_splits = list(splits)
    cumulative = [
        parent / f"{output_stem}_cumulative_{split}.{output_format}" for split in selected_splits
    ]
    normal_paths = {_canonical_output_path(path) for path in normal_destinations}
    collisions = {
        index for index, path in enumerate(cumulative)
        if _canonical_output_path(path) in normal_paths
    }
    if collisions:
        cumulative_dir = parent / "cumulative"
        for index in collisions:
            split = selected_splits[index]
            cumulative[index] = cumulative_dir / f"{output_stem}_{split}.{output_format}"
    return cumulative


def _atomic_csv(path: Path, frame: pl.DataFrame, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing cosine summary {path}; pass --force.")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".csv", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        frame.write_csv(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, text: str, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing text report {path}; pass --force.")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".txt", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_figure(path: Path, figure: Figure, *, format: str, dpi: int, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing plot {path}; pass --force.")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=f".{format}", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, format=format, dpi=dpi, bbox_inches="tight")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _quality_tick_labels(
    cosine_quality: pl.DataFrame | None,
    *,
    split: str,
    bins: list[int],
) -> list[str]:
    """Format shared x-tick labels from mean per-model/bin cosine quality.

    ``summarize_cosine_quality`` first averages molecule values within each
    seed, so this second mean averages the matching model summaries while
    keeping one shared quality label for all model lines.
    """
    if cosine_quality is None:
        return [str(bin_number) for bin_number in bins]
    required = {"model", "split", "bin", "cosine_mean"}
    missing = sorted(required - set(cosine_quality.columns))
    if missing:
        raise ValueError(
            f"Cannot label plot bins from cosine quality; missing columns={missing!r}; "
            f"columns={cosine_quality.columns!r}."
        )
    quality = (
        cosine_quality
        .filter(pl.col("split") == split)
        .group_by("bin")
        .agg(pl.col("cosine_mean").mean().alias("quality"))
    )
    quality_by_bin = {int(row["bin"]): float(row["quality"]) for row in quality.to_dicts()}
    missing_bins = [bin_number for bin_number in bins if bin_number not in quality_by_bin]
    if missing_bins:
        raise ValueError(
            f"Cosine quality has no values for split={split!r}, bins={missing_bins!r}; "
            f"available_bins={sorted(quality_by_bin)!r}."
        )
    return [f"{bin_number} ({quality_by_bin[bin_number]:.2f})" for bin_number in bins]


def plot_metrics(
    frame: pl.DataFrame,
    output: str | Path,
    *,
    metric: str = "f1",
    split: str | None = None,
    aggregate_seeds: bool = True,
    output_format: str = "png",
    dpi: int = 150,
    num_bins: int | None = None,
    cosine_quality: pl.DataFrame | None = None,
    force: bool = False,
) -> Path:
    """Create one title-free figure with predicted lines and Oracle-gap bands."""
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric={metric!r}; expected one of {list(_METRICS)!r}.")
    _validate_plot_comparisons(frame)
    if output_format not in {"png", "pdf", "svg"}:
        raise ValueError(f"Unsupported output format={output_format!r}; expected png, pdf, or svg.")
    if not isinstance(dpi, int) or dpi < 1:
        raise ValueError(f"dpi must be a positive integer, got {dpi!r}.")
    display = aggregate_metrics(frame, metric, aggregate_seeds=aggregate_seeds)
    available_splits = display.get_column("split").unique().sort().to_list()
    if split is None:
        if len(available_splits) != 1:
            raise ValueError(
                f"plot_metrics requires exactly one split, got splits={available_splits!r}; pass split explicitly."
            )
        split = str(available_splits[0])
    if split not in available_splits:
        raise ValueError(f"Requested split={split!r} is absent from metric rows; available={available_splits!r}.")
    display = display.filter(pl.col("split") == split)
    models = display.get_column("model").unique().sort().to_list()
    if not models:
        raise ValueError(f"No models remain for split={split!r} after metric filtering.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5.5))
    model_colors = {model: _MODEL_COLORS[index % len(_MODEL_COLORS)] for index, model in enumerate(models)}
    gap_label_used = False
    for model in models:
        subset = display.filter(pl.col("model") == model)
        base_color = model_colors[model]
        series_keys = ["comparison"] if aggregate_seeds else ["comparison", "seed"]
        for key_values, series in subset.group_by(series_keys, maintain_order=True):
            if not isinstance(key_values, tuple):
                key_values = (key_values,)
            comparison = str(key_values[0])
            # Only predicted (normal) values are plotted as lines. Oracle is
            # paired to each normal series and encoded by the filled gap band.
            if comparison != "normal":
                continue
            seed = series.get_column("seed").first() if not aggregate_seeds else None
            label = _display_model(model)
            if not aggregate_seeds:
                label = f"{label} (seed={seed})"
            series = series.sort("bin")
            x = series.get_column("bin").to_list()
            y = series.get_column("metric_mean").to_list()
            errors = series.get_column("metric_std").to_list()
            yerr = None if all(value is None for value in errors) else [0.0 if value is None else float(value) for value in errors]
            axis.errorbar(
                x, y, yerr=yerr, marker="o", linewidth=1.8, capsize=3, label=label,
                color=base_color, alpha=0.9 if aggregate_seeds else 0.65,
            )
            oracle = subset.filter(pl.col("comparison") == "reverse")
            if not aggregate_seeds:
                oracle = oracle.filter(pl.col("seed") == seed)
            oracle_by_bin = {
                int(row["bin"]): float(row["metric_mean"])
                for row in oracle.to_dicts()
                if row["metric_mean"] is not None
            }
            paired = [
                (bin_number, predicted, oracle_by_bin[bin_number])
                for bin_number, predicted in zip(x, y)
                if bin_number in oracle_by_bin
            ]
            if paired:
                paired_x, predicted_y, oracle_y = zip(*paired)
                axis.fill_between(
                    paired_x, predicted_y, oracle_y, color=base_color, alpha=0.15,
                    label="Oracle gap (filled)" if not gap_label_used else "_nolegend_",
                )
                gap_label_used = True
    bins = list(range(1, (num_bins or int(display.get_column("bin").max())) + 1))
    axis.set_xlabel("Cosine-similarity bin (low → high)")
    axis.set_ylabel(metric.upper(), rotation=90)
    axis.set_xticks(bins)
    axis.set_xticklabels(_quality_tick_labels(cosine_quality, split=split, bins=bins))
    axis.set_ylim(0.0, 1.0)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    destination = Path(output).expanduser()
    _atomic_figure(destination, figure, format=output_format, dpi=dpi, force=force)
    plt.close(figure)
    return destination


def plot_cumulative_scores(
    frame: pl.DataFrame,
    output: str | Path,
    *,
    metric: str = "f1",
    split: str | None = None,
    aggregate_seeds: bool = True,
    output_format: str = "png",
    dpi: int = 150,
    force: bool = False,
) -> Path:
    """Render cumulative normal scores and the paired reverse Oracle gap."""
    _validate_plot_comparisons(frame)
    _validate_cumulative_baselines(frame, metric, aggregate_seeds=aggregate_seeds)
    display = aggregate_cumulative_scores(frame, metric, aggregate_seeds=aggregate_seeds)
    available_splits = display.get_column("split").unique().sort().to_list()
    if split is None:
        if len(available_splits) != 1:
            raise ValueError(f"plot_cumulative_scores requires exactly one split, got splits={available_splits!r}; pass split explicitly.")
        split = str(available_splits[0])
    if split not in available_splits:
        raise ValueError(f"Requested split={split!r} is absent from cumulative rows; available={available_splits!r}.")
    if output_format not in {"png", "pdf", "svg"}:
        raise ValueError(f"Unsupported output format={output_format!r}; expected png, pdf, or svg.")
    display = display.filter(pl.col("split") == split)
    models = display.get_column("model").unique().sort().to_list()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(10, 5.5))
    model_colors = {model: _MODEL_COLORS[index % len(_MODEL_COLORS)] for index, model in enumerate(models)}
    gap_label_used = False
    for model in models:
        subset = display.filter(pl.col("model") == model)
        series_keys = ["comparison"] if aggregate_seeds else ["comparison", "seed"]
        for key_values, series in subset.group_by(series_keys, maintain_order=True):
            key_values = key_values if isinstance(key_values, tuple) else (key_values,)
            if str(key_values[0]) != "normal":
                continue
            seed = series.get_column("seed").first() if not aggregate_seeds else None
            label = _display_model(model) if aggregate_seeds else f"{_display_model(model)} (seed={seed})"
            series = series.sort("threshold")
            x = series["threshold"].to_list(); y = series["metric_mean"].to_list()
            errors = series["metric_std"].to_list()
            yerr = None if all(value is None for value in errors) else [0.0 if value is None else float(value) for value in errors]
            color = model_colors[model]
            axis.errorbar(x, y, yerr=yerr, marker="o", linewidth=1.8, capsize=3, label=label, color=color, alpha=0.9 if aggregate_seeds else 0.65)
            oracle = subset.filter(pl.col("comparison") == "reverse")
            if not aggregate_seeds:
                oracle = oracle.filter(pl.col("seed") == seed)
            oracle_by_threshold = {float(row["threshold"]): row["metric_mean"] for row in oracle.to_dicts() if row["metric_mean"] is not None}
            paired = [(threshold, predicted, oracle_by_threshold[float(threshold)]) for threshold, predicted in zip(x, y) if float(threshold) in oracle_by_threshold and predicted is not None]
            if paired:
                paired_x, predicted_y, oracle_y = zip(*paired)
                axis.fill_between(paired_x, predicted_y, oracle_y, color=color, alpha=0.15, label="Oracle gap (filled)" if not gap_label_used else "_nolegend_")
                gap_label_used = True
    axis.set_xlabel("Minimum cosine similarity (inclusive ≥ threshold)")
    axis.set_ylabel(metric.upper(), rotation=90)
    axis.set_ylim(0.0, 1.0)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    destination = Path(output).expanduser()
    _atomic_figure(destination, figure, format=output_format, dpi=dpi, force=force)
    plt.close(figure)
    return destination


_GROUP_COLUMNS = ("model", "seed", "split")


def _group_set(frame: pl.DataFrame) -> set[tuple[object, ...]]:
    """Return unique model/seed/split groups with stable tuple values."""
    return {
        tuple(row)
        for row in frame.select(list(_GROUP_COLUMNS)).unique().iter_rows()
    }


def _group_examples(groups: set[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return sorted(groups, key=str)[:5]


def _validate_plot_comparisons(frame: pl.DataFrame) -> None:
    """Require paired predicted and oracle groups for the gap visualization."""
    comparisons = set(frame.get_column("comparison").unique().to_list())
    if comparisons != set(_COMPARISONS):
        raise ValueError(
            "Plot rendering requires both normal and reverse comparisons so the Oracle gap can be shown; "
            f"selected comparisons={sorted(comparisons)!r}. Select both comparisons "
            "(oracle is an alias for reverse)."
        )
    normal_groups = _group_set(frame.filter(pl.col("comparison") == "normal"))
    reverse_groups = _group_set(frame.filter(pl.col("comparison") == "reverse"))
    if normal_groups != reverse_groups:
        raise ValueError(
            "Plot rendering requires matching normal and reverse model/seed/split groups; "
            f"normal_only={_group_examples(normal_groups - reverse_groups)!r}, "
            f"reverse_only={_group_examples(reverse_groups - normal_groups)!r}."
        )


def _validate_matching_groups(metrics: pl.DataFrame, cosine: pl.DataFrame) -> None:
    """Ensure cosine labels describe exactly the metric groups being plotted."""
    metric_groups = _group_set(metrics)
    cosine_groups = _group_set(cosine)
    if metric_groups != cosine_groups:
        raise ValueError(
            "Selected metrics and cosine-quality rows must contain exactly matching "
            "(model, seed, split) groups before bin validation and labeling; "
            f"metrics_group_count={len(metric_groups)}, cosine_group_count={len(cosine_groups)}, "
            f"metrics_only={_group_examples(metric_groups - cosine_groups)!r}, "
            f"cosine_only={_group_examples(cosine_groups - metric_groups)!r}."
        )


def _validate_num_bins(metrics: pl.DataFrame, cosine: pl.DataFrame, num_bins: int) -> None:
    if not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}.")
    expected = list(range(1, num_bins + 1))
    for name, frame, keys in (
        ("metrics", metrics, ["model", "seed", "split", "comparison"]),
        ("cosine", cosine, ["model", "seed", "split"]),
    ):
        for values, group in frame.group_by(keys, maintain_order=True):
            observed = sorted(group.get_column("bin").unique().to_list())
            if observed != expected:
                raise ValueError(
                    f"Requested num_bins={num_bins} does not match persisted {name} artifact for "
                    f"group={values!r}: observed_bins={observed!r}. Re-run the analysis producer with "
                    f"`--bins {num_bins}` before plotting."
                )


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    x_rank = _rank(x)
    y_rank = _rank(y)
    if np.std(x_rank) == 0.0 or np.std(y_rank) == 0.0:
        return None
    return float(np.corrcoef(x_rank, y_rank)[0, 1])


def _mean_sd(values: list[float]) -> str:
    if not values:
        return "NA (no valid seed-level estimate)"
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return f"{mean:.3f} ± {sd:.3f}" if np.isfinite(sd) else f"{mean:.3f} (one seed)"


def dependence_report(
    metrics: pl.DataFrame,
    cosine: pl.DataFrame,
    *,
    num_bins: int,
    cumulative_lower_bound: float | None = None,
    cumulative_upper_bound: float | None = None,
    cumulative_threshold_count: int | None = None,
) -> str:
    """Write manuscript-ready quality-dependence statistics from bin-level artifacts."""
    f1 = metrics.filter(pl.col("f1").is_not_null()).select(
        ["model", "seed", "split", "comparison", "bin", pl.col("f1").alias("f1")]
    )
    quality = cosine.group_by(["model", "seed", "split", "bin"]).agg(
        pl.col("cosine_similarity").mean().alias("cosine_mean")
    )
    joined = f1.join(quality, on=["model", "seed", "split", "bin"], how="inner")
    lines = [
        "Predicted-embedding quality dependence report",
        "",
        f"Analysis uses {num_bins} deterministic equal-count bins per model, seed, and split, ordered from lowest to highest mean cosine similarity.",
        "Cosine quality is the mean molecule-level cosine_similarity within each bin.",
        "For each model/split/comparison, Spearman rho is computed across bin-level F1 and mean cosine quality separately for each seed, then summarized as mean ± sample SD across seeds.",
        "Oracle-minus-normal is F1(reverse ablation, reported as Oracle) minus F1(normal), computed per seed and bin; low and high refer to the lowest- and highest-cosine bins.",
        "A positive rho or a larger low-to-high F1 change indicates greater dependence on embedding quality. A larger Oracle-minus-normal value indicates greater benefit from replacing the predicted embedding with the oracle/reference embedding.",
    ]
    if cumulative_lower_bound is not None or cumulative_upper_bound is not None or cumulative_threshold_count is not None:
        _validate_cumulative_bounds(cumulative_lower_bound, cumulative_upper_bound, cumulative_threshold_count)
        lines.extend([
            f"Cumulative scores use every molecule/class row whose molecule-level cosine_similarity is inclusive cosine_similarity >= threshold, with thresholds linearly spaced from {cumulative_lower_bound:g} through {cumulative_upper_bound:g} ({cumulative_threshold_count} thresholds).",
            "Cumulative metrics are calculated per seed directly after joining validated prediction_rows.parquet to molecule_bins.parquet; seed means and sample SDs are display-only aggregation.",
        ])
    lines.append("")
    for (model, split), group in joined.group_by(["model", "split"], maintain_order=True):
        display_model = _display_model(str(model))
        lines.append(f"{display_model} — {split}")
        rho_values: dict[str, list[float]] = {"normal": [], "reverse": []}
        for (comparison, seed), seed_group in group.group_by(["comparison", "seed"], maintain_order=True):
            ordered = seed_group.sort("bin")
            rho = _spearman(ordered["f1"].to_list(), ordered["cosine_mean"].to_list())
            if rho is not None:
                rho_values[str(comparison)].append(rho)
        lines.append(f"  Spearman rho (cosine quality vs F1), normal: {_mean_sd(rho_values['normal'])}")
        lines.append(f"  Spearman rho (cosine quality vs F1), Oracle: {_mean_sd(rho_values['reverse'])}")
        differences = group.group_by(["seed", "bin"]).agg([
            pl.col("f1").filter(pl.col("comparison") == "reverse").first().alias("oracle_f1"),
            pl.col("f1").filter(pl.col("comparison") == "normal").first().alias("normal_f1"),
            pl.col("cosine_mean").first().alias("cosine_mean"),
        ]).with_columns((pl.col("oracle_f1") - pl.col("normal_f1")).alias("oracle_minus_normal"))
        differences = differences.drop_nulls(["oracle_minus_normal"])
        low_rows = differences.filter(pl.col("bin") == 1).sort("seed").to_dicts()
        high_rows = differences.filter(pl.col("bin") == num_bins).sort("seed").to_dicts()
        low = [float(row["oracle_minus_normal"]) for row in low_rows]
        high = [float(row["oracle_minus_normal"]) for row in high_rows]
        low_quality = [float(row["cosine_mean"]) for row in low_rows]
        high_quality = [float(row["cosine_mean"]) for row in high_rows]
        lines.append(f"  Mean cosine quality, low → high bin: {_mean_sd(low_quality)} → {_mean_sd(high_quality)}")
        lines.append(f"  Oracle-minus-normal F1, low-quality bin: {_mean_sd(low)}")
        lines.append(f"  Oracle-minus-normal F1, high-quality bin: {_mean_sd(high)}")
        high_by_seed = {row["seed"]: float(row["oracle_minus_normal"]) for row in high_rows}
        paired_change = [high_by_seed[row["seed"]] - float(row["oracle_minus_normal"]) for row in low_rows if row["seed"] in high_by_seed]
        if paired_change:
            lines.append(f"  Change in Oracle-minus-normal from low to high quality: {_mean_sd(paired_change)}")
        else:
            lines.append("  Change in Oracle-minus-normal from low to high quality: NA (missing low/high seed pairs)")
        lines.append("")
    return "\n".join(lines)


def run(
    analysis_dir: str | Path = "logs/multiple_seeds/analysis/predicted_embedding_bins",
    *,
    metrics_file: str | Path | None = None,
    molecule_bins_file: str | Path | None = None,
    metric: str = "f1",
    models: Iterable[str] | None = None,
    splits: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    comparisons: Iterable[str] = _COMPARISONS,
    aggregate_seeds: bool = True,
    output: str | Path | None = None,
    dpi: int = 150,
    output_format: str | None = None,
    force: bool = False,
    num_bins: int = 4,
    cumulative_lower_bound: float | None = None,
    cumulative_upper_bound: float | None = None,
    cumulative_threshold_count: int | None = None,
    prediction_rows_file: str | Path | None = None,
) -> Path | list[Path]:
    """Render one figure per split and optionally write a cosine-quality CSV.

    ``output`` is treated as a base/prefix: split names are inserted before the
    extension (for example, ``plot_test.png`` and ``plot_validation.png``).
    The requested ``num_bins`` must match the already-produced equal-count
    artifacts. If it does not, rerun the producer with ``--bins num_bins``;
    plotting cannot correctly rebin aggregate F1 values. The bin count is part
    of every output filename. A cosine summary and manuscript-ready dependence
    report are written alongside the split figures.
    """
    if not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}.")
    cumulative_requested = any(value is not None for value in (cumulative_lower_bound, cumulative_upper_bound, cumulative_threshold_count))
    if cumulative_requested:
        if any(value is None for value in (cumulative_lower_bound, cumulative_upper_bound, cumulative_threshold_count)):
            raise ValueError("cumulative_lower_bound, cumulative_upper_bound, and cumulative_threshold_count must be supplied together.")
        _validate_cumulative_bounds(cumulative_lower_bound, cumulative_upper_bound, cumulative_threshold_count)
    directory = Path(analysis_dir).expanduser()
    models = list(models) if models is not None else None
    splits = list(splits) if splits is not None else None
    seeds = list(seeds) if seeds is not None else None
    source = Path(metrics_file).expanduser() if metrics_file is not None else directory / "metrics_by_bin.parquet"
    if metrics_file is not None and not source.is_absolute():
        source = directory / source
    if output is None:
        base = directory / f"predicted_embedding_bins_{metric}"
        selected_format = output_format or "png"
    else:
        base = Path(output).expanduser()
        selected_format = output_format or (base.suffix.lower().lstrip(".") if base.suffix else "png")
        if base.suffix:
            base = base.with_suffix("")
    if selected_format not in {"png", "pdf", "svg"}:
        raise ValueError(f"Cannot infer a supported output format from output={output}; pass --format png, pdf, or svg.")
    frame = read_metrics(source, models=models, splits=splits, seeds=seeds, comparisons=comparisons)
    _validate_plot_comparisons(frame)
    selected_splits = sorted(frame.get_column("split").unique().to_list())
    if not selected_splits:
        raise ValueError("No splits remain after metric filtering; cannot create split figures.")
    output_stem = f"{base.name}_bins{num_bins}"
    destinations = [base.parent / f"{output_stem}_{split}.{selected_format}" for split in selected_splits]

    cosine_source = (
        Path(molecule_bins_file).expanduser()
        if molecule_bins_file is not None
        else directory / "molecule_bins.parquet"
    )
    if molecule_bins_file is not None and not cosine_source.is_absolute():
        cosine_source = directory / cosine_source
    summary_destination = base.parent / f"{output_stem}_cosine_quality.csv"
    report_destination = base.parent / f"{output_stem}_dependence_report.txt"
    cumulative_destinations = (
        _plan_cumulative_destinations(
            base.parent,
            output_stem,
            selected_splits,
            selected_format,
            destinations,
        )
        if cumulative_requested
        else []
    )
    cumulative_summary_destination = base.parent / f"{output_stem}_cumulative_scores.csv"
    if not cosine_source.exists() and molecule_bins_file is None:
        raise FileNotFoundError(
            f"Required molecule-bin cosine artifact does not exist: {cosine_source}; "
            "the dependence report and arbitrary-bin validation require molecule-level cosine values."
        )
    if not cosine_source.exists():
        if molecule_bins_file is None:
            raise FileNotFoundError(
                f"Required molecule-bin cosine artifact does not exist: {cosine_source}; "
                "the dependence report and arbitrary-bin validation require molecule-level cosine values."
            )
        raise FileNotFoundError(
            f"Requested molecule-bin cosine artifact does not exist: {cosine_source}; "
            "cannot create the requested cosine-quality summary."
        )
    cosine_frame = read_cosine_bins(cosine_source)
    if models is not None:
        cosine_frame = cosine_frame.filter(pl.col("model").is_in(list(models)))
    cosine_frame = cosine_frame.filter(pl.col("split").is_in(selected_splits))
    if seeds is not None:
        cosine_frame = cosine_frame.filter(pl.col("seed").is_in(list(seeds)))
    if cosine_frame.is_empty():
        raise ValueError(
            f"Cosine artifact {cosine_source} has no rows matching selected plot filters: "
            f"models={models!r}, splits={selected_splits!r}, seeds={seeds!r}."
        )
    _validate_matching_groups(frame, cosine_frame)
    _validate_num_bins(frame, cosine_frame, num_bins)
    cosine_summary = summarize_cosine_quality(cosine_frame)
    cumulative_frame: pl.DataFrame | None = None
    if cumulative_requested:
        prediction_source = Path(prediction_rows_file).expanduser() if prediction_rows_file is not None else directory / "prediction_rows.parquet"
        if prediction_rows_file is not None and not prediction_source.is_absolute():
            prediction_source = directory / prediction_source
        prediction_frame = read_prediction_rows(prediction_source, models=models, splits=selected_splits, seeds=seeds, comparisons=_COMPARISONS)
        cumulative_frame = cumulative_scores(
            prediction_frame,
            cosine_frame,
            lower_bound=cumulative_lower_bound,
            upper_bound=cumulative_upper_bound,
            threshold_count=cumulative_threshold_count,
            metric=metric,
        )
        _validate_cumulative_baselines(
            cumulative_frame, metric, aggregate_seeds=aggregate_seeds,
        )

    # Preflight every destination so a multi-file run cannot partially write or
    # overwrite an earlier figure after discovering a later collision.
    report = dependence_report(
        frame, cosine_frame, num_bins=num_bins,
        cumulative_lower_bound=cumulative_lower_bound if cumulative_requested else None,
        cumulative_upper_bound=cumulative_upper_bound if cumulative_requested else None,
        cumulative_threshold_count=cumulative_threshold_count if cumulative_requested else None,
    )
    planned_destinations = destinations + [summary_destination, report_destination]
    if cumulative_requested:
        planned_destinations += cumulative_destinations + [cumulative_summary_destination]
    _validate_planned_output_paths(planned_destinations, force=force)
    outputs = [
        plot_metrics(
            frame, destination, split=split, metric=metric,
            aggregate_seeds=aggregate_seeds, output_format=selected_format,
            dpi=dpi, num_bins=num_bins, cosine_quality=cosine_summary, force=force,
        )
        for split, destination in zip(selected_splits, destinations)
    ]
    if cumulative_frame is not None:
        cumulative_outputs = [
            plot_cumulative_scores(
                cumulative_frame, destination, split=split, metric=metric,
                aggregate_seeds=aggregate_seeds, output_format=selected_format,
                dpi=dpi, force=force,
            )
            for split, destination in zip(selected_splits, cumulative_destinations)
        ]
        _atomic_csv(cumulative_summary_destination, cumulative_frame, force=force)
        del cumulative_outputs
    if cosine_summary is not None:
        _atomic_csv(summary_destination, cosine_summary, force=force)
    _atomic_text(report_destination, report, force=force)
    return outputs[0] if len(outputs) == 1 else outputs
