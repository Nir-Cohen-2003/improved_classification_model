"""Artifact-only publication renderers for fidelity experiment panels."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import polars as pl


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _test(frame: pl.DataFrame, *, required: bool = True) -> pl.DataFrame:
    if "split" not in frame.columns:
        raise ValueError(f"Renderer requires split-labelled persisted rows; columns={frame.columns!r}.")
    result = frame.filter(pl.col("split") == "test")
    if required and result.is_empty():
        raise ValueError("Renderer received no test rows; plots must never use validation rows.")
    return result if required else frame


def _style_axis(ax, *, xlim: tuple[float, float], ticks: Sequence[float], highlights: Sequence[float]) -> None:
    ax.set_xlim(*xlim)
    ax.set_xticks(list(ticks))
    for value in highlights:
        if xlim[0] <= value <= xlim[1]:
            ax.axvline(value, color="0.75", linewidth=0.6, linestyle=":", zorder=0)


def render_panel_a(metrics: pl.DataFrame, path: str | Path, *, xlim=(0.9, 1.0), ticks=(0.9, 0.95, 0.99, 1.0), highlights=(0.95, 0.99), metric_column: str = "macro_f1", require_test: bool = True) -> Path:
    metrics = _test(metrics, required=require_test)
    if metric_column not in metrics.columns:
        raise ValueError(f"Panel A data is missing metric_column={metric_column!r}; columns={metrics.columns!r}.")
    plt = _plt(); output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    classifiers = metrics["classifier"].unique(maintain_order=True).to_list()
    for ax, classifier in zip(axes, classifiers):
        group = metrics.filter(pl.col("classifier") == classifier)
        for seed, seed_group in group.group_by("seed", maintain_order=True):
            seed_group = seed_group.sort("mean_cosine")
            ax.plot(seed_group["mean_cosine"].to_list(), seed_group[metric_column].to_list(), alpha=.35, label=f"seed {seed[0] if isinstance(seed, tuple) else seed}")
        mean = group.group_by("alpha").agg([
            pl.col("mean_cosine").mean().alias("x_mean"),
            pl.col(metric_column).mean().alias("y_mean"),
            pl.col(metric_column).std().alias("y_std"),
        ]).sort("x_mean")
        ax.errorbar(mean["x_mean"].to_list(), mean["y_mean"].to_list(), yerr=mean["y_std"].fill_null(0).to_list(), color="black", marker="o", linewidth=2)
        ax.set_title(str(classifier)); ax.set_xlabel("Observed mean cosine fidelity"); _style_axis(ax, xlim=xlim, ticks=ticks, highlights=highlights)
    axes[0].set_ylabel(f"Molecule-level {metric_column}"); fig.tight_layout(); fig.savefig(output); plt.close(fig); return output


def render_panel_b(gains: pl.DataFrame, path: str | Path) -> Path:
    gains = _test(gains) if "split" in gains.columns else gains
    plt = _plt(); output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4)); classifiers = gains["classifier"].unique(maintain_order=True).to_list()
    for index, classifier in enumerate(classifiers):
        group = gains.filter(pl.col("classifier") == classifier)
        ax.scatter([index] * group.height, group["reference_gain"].to_list(), color="tab:blue")
        ax.scatter([index], [group["reference_gain"].mean()], color="black", s=70)
    ax.axhline(0, color="black", linewidth=.8); ax.set_xticks(range(len(classifiers)), classifiers); ax.set_ylabel("Reference embedding gain (macro-F1)"); fig.tight_layout(); fig.savefig(output); plt.close(fig); return output


def render_panel_c(metrics: pl.DataFrame, path: str | Path, *, xlim=(0.9, 1.0), ticks=(0.9, 0.95, 0.99, 1.0), highlights=(0.95, 0.99)) -> Path:
    metrics = _test(metrics)
    plt = _plt(); output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, group in metrics.group_by("classifier", maintain_order=True):
        style = "--" if bool(group["end_to_end"][0]) else "-"
        means = group.group_by("bin").agg([pl.col("mean_cosine").mean(), pl.col("macro_f1").mean()]).sort("mean_cosine")
        ax.plot(means["mean_cosine"].to_list(), means["macro_f1"].to_list(), linestyle=style, marker="o", label=str(model[0] if isinstance(model, tuple) else model))
    _style_axis(ax, xlim=xlim, ticks=ticks, highlights=highlights); ax.set_xlabel("Observed mean cosine fidelity"); ax.set_ylabel("Molecule-level macro-F1"); ax.legend(); fig.tight_layout(); fig.savefig(output); plt.close(fig); return output
