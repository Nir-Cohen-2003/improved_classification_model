"""Publish class-macro global F-beta/AP reports from normalized predictions."""
from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from src.analysis.classwise_fbeta import (
    BETA_REPORT_FIELDS,
    apply_classwise_fbeta,
    classwise_rates,
    validate_beta,
)
from src.analysis.summary_utils import aggregate_summary, publish_summary_json, publish_summary_parquet

SPLITS = ("validation", "test")
REQUIRED_COLUMNS = ("seed", "method", "split", "class", "score", "label", "valid")


def _validate_data(frame: pl.DataFrame, source: Path, seed: int, root: Path) -> pl.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Normalized prediction file {source} lacks required columns {missing!r}; actual columns={frame.columns!r}.")
    if frame.is_empty():
        raise ValueError(f"Normalized prediction file {source} contains no rows for seed directory seed_{seed}.")
    if frame.get_column("seed").null_count() or frame.filter(pl.col("seed") != seed).height:
        values = frame.get_column("seed").unique().to_list()
        raise ValueError(f"Normalized prediction file {source} has seed values {values!r}; expected only directory seed={seed}.")
    for column in ("method", "split", "class", "valid"):
        if frame.get_column(column).null_count():
            raise ValueError(f"Normalized prediction file {source} contains null {column!r} grouping/validity values.")
    if frame.schema["valid"] != pl.Boolean:
        raise ValueError(f"Normalized prediction file {source} has valid dtype {frame.schema['valid']!r}; expected Boolean.")
    evaluation = frame.filter(pl.col("split").is_in(("val", "validation", "test")) & pl.col("valid"))
    labels = evaluation.get_column("label").cast(pl.Float64, strict=False)
    scores = evaluation.get_column("score").cast(pl.Float64, strict=False)
    diagnostics = evaluation.with_columns(labels.alias("_numeric_label"), scores.alias("_numeric_score"))
    bad_labels = pl.col("_numeric_label").is_null() | ~pl.col("_numeric_label").is_finite() | ~pl.col("_numeric_label").is_in((0.0, 1.0))
    bad_label_rows = diagnostics.filter(bad_labels)
    if bad_label_rows.height:
        samples = bad_label_rows.select("seed", "method", "split", "class", "label", "score").head(5).to_dicts()
        raise ValueError(
            f"Normalized prediction file {source}, analyzed root={root} has {bad_label_rows.height} valid evaluation cells "
            f"with labels outside finite {{0, 1}}; offending seed/method/split/class/original label/score samples "
            f"(up to 5)={samples!r}."
        )
    bad_score_rows = diagnostics.filter(
        pl.col("_numeric_score").is_null() | ~pl.col("_numeric_score").is_finite()
        | (pl.col("_numeric_score") < 0) | (pl.col("_numeric_score") > 1)
    )
    if bad_score_rows.height:
        samples = bad_score_rows.select("seed", "method", "split", "class", "label", "score").head(5).to_dicts()
        raise ValueError(
            f"Normalized prediction file {source}, analyzed root={root} has {bad_score_rows.height} valid evaluation cells "
            f"with scores outside finite [0, 1]; offending seed/method/split/class/original label/score samples "
            f"(up to 5)={samples!r}."
        )
    return frame.with_columns(
        pl.col("label").cast(pl.Float64, strict=False),
        pl.col("score").cast(pl.Float64, strict=False),
    )


def load_normalized(analysis_root: str | Path) -> tuple[list[tuple[int, Path, pl.DataFrame]], set[Path]]:
    """Load and validate the normalized prediction snapshot at an analysis root."""
    analysis_root = Path(analysis_root).expanduser().resolve()
    normalized = analysis_root / "analysis" / "normalized"
    candidates = sorted(normalized.glob("seed_*/predictions.parquet"))
    expected = normalized / "seed_*/predictions.parquet"
    if not normalized.is_dir() or not candidates:
        raise FileNotFoundError(
            f"No normalized predictions found below analysis root {analysis_root}; expected {expected}. "
            "A completed analysis snapshot is required; use a new or deliberately cleared output for fresh analysis."
        )
    result = []
    seen_seeds: set[int] = set()
    for source in candidates:
        match = re.fullmatch(r"seed_(\d+)", source.parent.name)
        if match is None:
            raise ValueError(f"Normalized prediction path {source} must be under a seed_<nonnegative integer> directory.")
        seed = int(match.group(1))
        if seed in seen_seeds:
            raise ValueError(f"Analyzed root {analysis_root} has multiple normalized prediction files for seed={seed}, including {source}.")
        seen_seeds.add(seed)
        schema = pl.read_parquet_schema(source)
        missing = sorted(set(REQUIRED_COLUMNS) - set(schema))
        if missing:
            raise ValueError(f"Normalized prediction file {source} lacks required columns {missing!r}; actual columns={list(schema)!r}.")
        frame = pl.read_parquet(source, columns=list(REQUIRED_COLUMNS))
        frame = _validate_data(frame, source, seed, analysis_root)
        result.append((seed, source.resolve(), frame.select(REQUIRED_COLUMNS)))
    return result, {source for _, source, _ in result}


def _beta_token(beta: float) -> str:
    return repr(float(beta)).replace(".", "p").replace("+", "plus").replace("-", "minus")


def publish_for_analysis(analysis_root: str | Path, *, beta: float,
                         loaded: list[tuple[int, Path, pl.DataFrame]]) -> tuple[Path, Path]:
    """Publish per-class summaries and class-macro global F-beta/AP for beta."""
    beta = validate_beta(beta)
    analysis_root = Path(analysis_root).expanduser().resolve()
    consumed = {source.resolve() for _, source, _ in loaded}
    report_fields = (*BETA_REPORT_FIELDS, "pr_auc")
    per_seed: list[dict[str, object]] = []
    global_per_seed: list[dict[str, object]] = []
    for seed, source, frame in loaded:
        frame = frame.with_columns(pl.when(pl.col("split") == "val").then(pl.lit("validation")).otherwise(pl.col("split")).alias("split"))
        methods = sorted(str(value) for value in frame.get_column("method").unique().to_list())
        for method in methods:
            model_rows = frame.filter(pl.col("method") == method)
            observed_splits = set(model_rows.get_column("split").to_list())
            if not set(SPLITS).issubset(observed_splits):
                raise ValueError(f"Normalized file {source}, seed={seed}, method={method!r} has splits {sorted(observed_splits)!r}; required={list(SPLITS)!r}.")
            evaluated, _ = apply_classwise_fbeta(model_rows, seed=seed, method=method, betas={"fbeta": beta})
            classes = evaluated.get_column("class").unique(maintain_order=True).to_list()
            for split in SPLITS:
                split_rows = evaluated.filter(pl.col("split") == split)
                class_rates = []
                for class_name in classes:
                    class_rows = split_rows.filter(pl.col("class") == class_name)
                    rates = classwise_rates(class_rows, betas={"fbeta": beta}, precision_metric="fbeta")
                    class_rates.append(rates)
                    per_seed.append({"seed": seed, "method": method, "split": split, "class": class_name, **{key: rates[key] for key in report_fields}})
                pooled = classwise_rates(split_rows, betas={"fbeta": beta}, precision_metric="fbeta")
                global_per_seed.append({
                    "seed": seed, "method": method, "split": split,
                    "precision": pooled["precision"], "recall": pooled["recall"],
                    "fbeta": _defined_class_mean(class_rates, "fbeta"),
                    "pr_auc": _defined_class_mean(class_rates, "pr_auc"),
                })

    per_class_frame = aggregate_summary(
        pl.DataFrame(per_seed, schema_overrides={metric: pl.Float64 for metric in report_fields}), ["method", "split", "class"], report_fields
    ).sort(["split", "method", "class"])
    global_frame = aggregate_summary(
        pl.DataFrame(global_per_seed, schema_overrides={metric: pl.Float64 for metric in report_fields}), ["method", "split"], report_fields
    ).sort(["split", "method"])

    output_dir = analysis_root / "analysis" / "summary"
    token = _beta_token(beta)
    per_class_path = output_dir / f"per_class_summary_beta_{token}.json"
    global_path = output_dir / f"global_summary_beta_{token}.json"
    per_class_parquet_path = output_dir / f"per_class_summary_beta_{token}.parquet"
    metadata_path = output_dir / f"summary_metadata_beta_{token}.json"
    pairwise_fbeta_path = output_dir / f"pairwise_fbeta_differences_beta_{token}.txt"
    pairwise_pr_auc_path = output_dir / "pairwise_pr_auc_differences.txt"
    from src.analysis.multiple_seeds import _atomic_text, _pairwise_metric_report

    global_per_seed_frame = pl.DataFrame(
        global_per_seed, schema_overrides={metric: pl.Float64 for metric in report_fields}
    )
    _atomic_text(pairwise_fbeta_path, _pairwise_metric_report(global_per_seed_frame, "fbeta", "F-beta"))
    _atomic_text(pairwise_pr_auc_path, _pairwise_metric_report(global_per_seed_frame, "pr_auc", "PR-AUC"))
    publish_summary_json(per_class_path, per_class_frame.to_dicts(), protected_paths=consumed)
    publish_summary_json(global_path, global_frame.to_dicts(), protected_paths=consumed)
    publish_summary_parquet(per_class_parquet_path, per_class_frame, protected_paths=consumed)
    publish_summary_json(metadata_path, {
        "schema_version": 1,
        "beta": beta,
        "artifacts": {
            "per_class_json": per_class_path.name,
            "global_json": global_path.name,
            "per_class_parquet": per_class_parquet_path.name,
            "metadata_json": metadata_path.name,
            "pairwise_fbeta_txt": pairwise_fbeta_path.name,
            "pairwise_pr_auc_txt": pairwise_pr_auc_path.name,
        },
        "splits": list(SPLITS),
        "calibration": "requested-beta per-class threshold calibrated on valid validation cells using the fixed 0.001 probability grid from 0 to 1 inclusive, choosing the largest threshold on ties; frozen on test",
        "global_fbeta": "arithmetic mean of defined per-class requested-beta F-beta values within each seed/method/split",
        "global_pr_auc": "arithmetic mean of defined per-class sklearn average_precision_score values from continuous scores within each seed/method/split",
        "global_precision_recall": "pooled valid class cells within each seed/method/split",
        "seed_aggregation": "mean and sample SD (ddof=1) across defined seed values; metric-specific seed counts; null SD for fewer than two defined seeds",
        "pairwise_comparisons": "methods are paired within the same seed and split using per-seed global class-macro F-beta at the requested beta and class-macro PR-AUC; reports include mean delta (method_a minus method_b), sample SD, wins, losses, ties, and matched seed count",
        "undefined_values": "No-positive or no-valid-cell classes have undefined AP and are excluded from the class AP mean; null class F-beta values are excluded, defined zero F-beta values are included; a seed macro is null when all class values for that metric are undefined.",
        "per_class_aggregation": "each observed class is aggregated across seeds; classes are observed classes, not an injected full label universe",
    }, protected_paths=consumed)

    obsolete = (
        "global_summary.json", "global_summary.parquet", "per_class_summary.json", "per_class_summary.parquet",
        "pairwise_f1_differences.txt", "metadata.json",
    )
    for name in obsolete:
        (output_dir / name).unlink(missing_ok=True)
    legacy_suffixes = (
        "_summary.parquet", "_summary.json", "_correlations.parquet", "_correlations.json",
        "_plot_source.parquet", "_plot_source.json", "_report.md", ".png",
    )
    for prefix in ("class_size_f1", "class_size_pr_auc"):
        for suffix in legacy_suffixes:
            (output_dir / f"{prefix}{suffix}").unlink(missing_ok=True)
    return per_class_path, global_path


def _defined_class_mean(rows: list[dict[str, float | int | None]], metric: str) -> float | None:
    values = [float(row[metric]) for row in rows if row[metric] is not None]
    return sum(values) / len(values) if values else None

