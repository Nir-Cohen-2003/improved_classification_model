"""Plots for persisted embedding-fidelity metric artifacts."""
from __future__ import annotations

from pathlib import Path
import polars as pl


def plot_fidelity_metrics(metrics_path: str | Path, output_path: str | Path) -> Path:
    import matplotlib.pyplot as plt
    metrics = pl.read_parquet(metrics_path)
    required = {"fraction", "f1", "classifier", "split", "seed"}
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"Fidelity metrics artifact is missing columns={missing!r}; columns={metrics.columns!r}.")
    fig, ax = plt.subplots(figsize=(8, 5))
    test_metrics = metrics.filter(pl.col("split") == "test")
    for (classifier, seed), frame in test_metrics.group_by(["classifier", "seed"], maintain_order=True):
        values = frame.sort("fraction")
        ax.plot(
            values["fraction"].to_list(),
            values["f1"].to_list(),
            marker="o",
            label=f"{classifier} (seed {seed})",
        )
    ax.set_xlabel("Ground-truth embedding fraction")
    ax.set_ylabel("Test F1")
    ax.legend()
    output_path = Path(output_path); output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return output_path
