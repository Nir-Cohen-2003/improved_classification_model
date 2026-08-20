"""Plots reconstructed from persisted embedding-fidelity report data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


_CLASSIFIER_STYLES = {
    "mlp": {"color": "tab:blue", "marker": "o"},
    "tabpfn": {"color": "tab:orange", "marker": "s"},
    "xgboost": {"color": "tab:green", "marker": "^"},
}


def plot_fidelity_metric(
    reconstruction: Mapping[str, Any], metric: str, output_path: str | Path
) -> Path:
    """Render one figure from the report's reconstruction payload.

    The payload contains the exact means and sample standard deviations used by
    the renderer; no persisted prediction artifact is reread here.
    """
    if metric not in {"f1", "pr_auc"}:
        raise ValueError(f"Unsupported fidelity metric={metric!r}; expected 'f1' or 'pr_auc'.")
    points = reconstruction.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError(f"Figure reconstruction payload must contain non-empty points; observed={points!r}.")
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for point in points:
        if not isinstance(point, Mapping):
            raise ValueError(f"Figure point must be a mapping; observed={point!r}.")
        classifier = point.get("classifier")
        summary = point.get("summary")
        if classifier not in _CLASSIFIER_STYLES or not isinstance(summary, Mapping) or not isinstance(summary.get(metric), Mapping):
            raise ValueError(f"Figure point is missing classifier/summary for metric={metric!r}: point={point!r}.")
        grouped.setdefault(str(classifier), []).append(point)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for classifier in ("mlp", "tabpfn", "xgboost"):
        values = sorted(grouped.get(classifier, []), key=lambda item: float(item["fidelity"]))
        if not values:
            continue
        style = _CLASSIFIER_STYLES[classifier]
        x = [float(item["fidelity"]) for item in values]
        y = [float(item["summary"][metric]["mean"]) for item in values]
        errors = [float(item["summary"][metric]["sample_sd"]) for item in values]
        ax.errorbar(x, y, yerr=errors, label=classifier, capsize=3, linewidth=1.5, **style)
    ax.set_xlabel("Ground-truth embedding fraction (fidelity)")
    ax.set_ylabel("Test F1" if metric == "f1" else "Test PR AUC")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_fidelity_metrics(metrics_path: str | Path, output_path: str | Path) -> Path:
    """Backward-compatible F1 plot helper for an existing metrics parquet."""
    import polars as pl

    metrics = pl.read_parquet(metrics_path)
    required = {"fraction", "f1", "classifier", "split", "seed"}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Fidelity metrics artifact is missing columns={missing!r}; columns={metrics.columns!r}.")
    points: list[dict[str, Any]] = []
    test = metrics.filter(pl.col("split") == "test")
    for (classifier, fraction), frame in test.group_by(["classifier", "fraction"], maintain_order=True):
        values = [float(value) for value in frame["f1"].drop_null().to_list()]
        mean = sum(values) / len(values)
        sd = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
        points.append({"classifier": classifier, "fidelity": float(fraction), "summary": {"f1": {"mean": mean, "sample_sd": sd}}})
    return plot_fidelity_metric({"points": points}, "f1", output_path)
