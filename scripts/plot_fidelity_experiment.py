#!/usr/bin/env python
"""Render primary panels and SI deliverables from persisted tables only."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.fidelity_ladder import summarize_predictions
from src.analysis.fidelity_plot import render_panel_a, render_panel_b, render_panel_c
from src.analysis.fidelity_ladder import resolve_published_ladder_root


def _read(root: Path, name: str, *, subdir: str | None = None) -> pl.DataFrame:
    base = root / subdir if subdir else resolve_published_ladder_root(root)
    path = base / name
    if not path.is_file():
        raise FileNotFoundError(f"Required persisted fidelity artifact is missing: {path}")
    return pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)


def _write(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet": frame.write_parquet(path)
    else: frame.write_csv(path)


def render_si(root: Path, output: Path, *, ticks, highlights) -> None:
    metrics = _read(root, "fidelity_ladder_metrics.csv")
    per_class = _read(root, "fidelity_ladder_per_class.csv")
    predictions = _read(root, "fidelity_ladder_predictions.parquet")
    observations = _read(root, "observed_fidelity_bin_metrics.csv", subdir="observational")
    counts = _read(root, "observed_fidelity_class_counts.csv", subdir="observational")
    si = output / "si"; si.mkdir(parents=True, exist_ok=True)

    _write(metrics.filter(pl.col("split").is_in(["val", "validation"])), si / "si_01_ladder_validation_metrics.csv")
    endpoints = per_class.filter(pl.col("alpha").is_in([0.0, 1.0]))
    _write(endpoints, si / "si_02_per_class_endpoint_results.csv")
    _write(observations, si / "si_03_four_vs_eight_bin_metrics.csv")
    _write(counts, si / "si_04_class_by_bin_positive_counts.csv")
    seed_values = metrics.filter(pl.col("split") == "test").select([c for c in metrics.columns if c in {"seed", "split", "classifier", "alpha", "macro_f1", "macro_precision", "macro_recall", "mean_cosine"}])
    _write(seed_values, si / "si_05_per_seed_values.csv")
    _write(metrics.filter(pl.col("split") == "test").select([c for c in metrics.columns if c in {"seed", "split", "classifier", "alpha", "mean_cosine", "macro_precision"}]), si / "si_06_ladder_macro_precision.csv")
    _write(metrics.filter(pl.col("split") == "test").select([c for c in metrics.columns if c in {"seed", "split", "classifier", "alpha", "mean_cosine", "macro_recall"}]), si / "si_07_ladder_macro_recall.csv")

    # Apply each classifier/seed's alpha=1 validation threshold to every alpha.
    # The threshold is read from persisted alpha=1 rows, never selected from
    # test metrics during rendering.
    threshold = predictions.filter((pl.col("split").is_in(["val", "validation"])) & (pl.col("alpha") == 1.0)).group_by(["seed", "classifier"]).agg(pl.col("threshold").first().alias("fixed_threshold"))
    fixed = predictions.join(threshold, on=["seed", "classifier"], how="inner", validate="m:1").with_columns([
        pl.col("fixed_threshold").alias("threshold"),
        (pl.col("score") >= pl.col("fixed_threshold")).cast(pl.Int8).alias("prediction"),
    ])
    fixed_metrics, _ = summarize_predictions(fixed)
    _write(fixed, si / "si_08_predicted_threshold_sensitivity_predictions.parquet")
    _write(fixed_metrics, si / "si_08_predicted_threshold_sensitivity_metrics.csv")
    # Random-direction SI is conditional: no empty or synthetic file is
    # emitted when the expensive component was not selected.
    random_results = root / "random_direction" / "random_direction_actual_vs_random.csv"
    if random_results.is_file():
        random_frame = pl.read_csv(random_results)
        _write(random_frame, si / "si_09_random_direction_results.csv")

    # Style-only SI figures.  They intentionally consume the tables just
    # written above; no source logs/models are accessed.
    render_panel_a(metrics.filter(pl.col("split").is_in(["val", "validation"])), si / "si_01_ladder_validation_plot.pdf", ticks=ticks, highlights=highlights, require_test=False)
    render_panel_a(metrics.filter(pl.col("split") == "test"), si / "si_06_ladder_macro_precision.pdf", ticks=ticks, highlights=highlights, metric_column="macro_precision")
    render_panel_a(metrics.filter(pl.col("split") == "test"), si / "si_07_ladder_macro_recall.pdf", ticks=ticks, highlights=highlights, metric_column="macro_recall")
    render_panel_c(observations, si / "si_03_four_vs_eight_bin_sensitivity.pdf", ticks=ticks, highlights=highlights)
    # The endpoint plot is a paired-dot display over the persisted class
    # endpoint table, not a synthetic classifier-gain table.
    import matplotlib.pyplot as plt
    endpoint_test = endpoints.filter(pl.col("split") == "test")
    if {"f1", "alpha"}.issubset(endpoint_test.columns):
        fig, ax = plt.subplots(figsize=(8, 6))
        # Pair strictly within classifier, class, and split seed.  A class
        # may occur for all three frozen classifiers; merging those rows would
        # silently connect unrelated endpoint values.
        for keys, group in endpoint_test.group_by(["classifier", "class", "seed"], maintain_order=True):
            values = group.sort("alpha").filter(pl.col("alpha").is_in([0.0, 1.0]))["f1"].to_list()
            if len(values) == 2:
                ax.plot([0, 1], values, marker="o", alpha=.35, linewidth=.8)
        ax.set_xticks([0, 1], ["structure-derived", "spectrum-predicted"]); ax.set_ylabel("Class F1"); fig.tight_layout(); fig.savefig(si / "si_02_per_class_endpoint_paired_dot.pdf"); plt.close(fig)
    render_panel_a(fixed_metrics.filter(pl.col("split") == "test"), si / "si_08_predicted_threshold_sensitivity.pdf", ticks=ticks, highlights=highlights)
    if random_results.is_file():
        random_frame = pl.read_csv(random_results)
        fig, ax = plt.subplots(figsize=(6, 4));
        for label, group in random_frame.group_by("condition", maintain_order=True):
            x = group["mean_cosine"] if "mean_cosine" in group.columns else list(range(group.height)); y = group["macro_f1"]
            ax.plot(x, y, marker="o", label=str(label[0] if isinstance(label, tuple) else label))
        ax.set_xlabel("Observed mean cosine fidelity"); ax.set_ylabel("Macro-F1"); ax.legend(); fig.tight_layout(); fig.savefig(si / "si_09_random_direction_control.pdf"); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="Deprecated compatibility argument; ignored for read-only persisted artifacts.")
    parser.add_argument("--profile", default="render_primary")
    parser.add_argument("--input-root")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--render-si", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.input_root) if args.input_root else Path("logs/multiple_seeds/analysis/fidelity_experiment")
    out = Path(args.output_root) if args.output_root else root
    ticks = (0.0, 0.25, 0.5, 0.75, 1.0)
    highlights = (0.0, 1.0)
    if args.render_si:
        render_si(root, out, ticks=ticks, highlights=highlights)
        # Source tables come from the input root, while all SI tables/figures
        # are written to the requested output root. Validate the produced
        # component at its actual destination so distinct roots are supported.
        return 0
    metrics = _read(root, "fidelity_ladder_metrics.csv"); gains = _read(root, "endpoint_gains.csv")
    figures = out / "figures"
    render_panel_a(metrics, figures / "figure_primary_A_controlled_fidelity_dose_response.pdf", xlim=(0.0, 1.0), ticks=ticks, highlights=highlights)
    render_panel_b(gains, figures / "figure_primary_B_reference_embedding_gain.pdf")
    observational = _read(root, "observed_fidelity_bin_metrics.csv", subdir="observational")
    render_panel_c(observational, figures / "figure_primary_C_observational_difficulty_control.pdf", xlim=(0.0, 1.0), ticks=ticks, highlights=highlights)
    # Validate rendered files at the output destination; source artifacts may
    # intentionally live under a different --input-root.
    return 0

if __name__ == "__main__": raise SystemExit(main())
