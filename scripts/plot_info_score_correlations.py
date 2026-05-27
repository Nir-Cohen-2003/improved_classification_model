import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import umap
from scipy.stats import pearsonr, spearmanr

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def compute_per_molecule_stats(df: pl.DataFrame, min_spectra: int = 4):
    """
    Compute per-molecule correlations and loss statistics.

    Returns a dict with keys:
      - mol_label, split, n_spectra,
        corr_pearson, corr_spearman,
        avg_loss, loss_at_max_info, info_score_at_max
    """
    rows = []
    for split in df["split"].unique().to_list():
        df_split = df.filter(pl.col("split") == split)
        grouped = df_split.group_by("mol_label").agg(
            [
                pl.col("recomputed_info_score"),
                pl.col("prediction_error"),
                pl.len().alias("n_spectra"),
            ]
        )
        for row in grouped.iter_rows(named=True):
            n = row["n_spectra"]
            if n < min_spectra:
                continue
            x = np.array(row["recomputed_info_score"], dtype=float)
            y = np.array(row["prediction_error"], dtype=float)
            if len(x) < min_spectra or len(x) != len(y):
                continue
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                continue

            pr, _ = pearsonr(x, y)
            sr, _ = spearmanr(x, y)
            if np.isnan(pr) or np.isnan(sr):
                continue

            avg_loss = float(np.mean(y))
            max_idx = int(np.argmax(x))
            loss_at_max_info = float(y[max_idx])
            info_at_max = float(x[max_idx])

            rows.append(
                {
                    "mol_label": row["mol_label"],
                    "split": split,
                    "n_spectra": n,
                    "corr_pearson": float(pr),
                    "corr_spearman": float(sr),
                    "avg_loss": avg_loss,
                    "loss_at_max_info": loss_at_max_info,
                    "info_score_at_max": info_at_max,
                }
            )
    return pl.DataFrame(rows)


def plot_correlation_distribution(
    df_stats: pl.DataFrame,
    corr_type: str,
    plot_kind: str,
    out_path: Path,
):
    """Plot per-molecule correlation distribution across splits."""
    splits = ["train", "val", "test"]
    corr_col = f"corr_{corr_type}"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    fig.suptitle(f"Per-Molecule {corr_type.capitalize()} Correlation Distribution", fontsize=14)

    for ax, split in zip(axes, splits):
        df_split = df_stats.filter(pl.col("split") == split)
        if len(df_split) == 0:
            ax.set_title(f"{split.capitalize()} (no data)")
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue

        corrs = df_split[corr_col].to_numpy()
        n_mols = len(corrs)
        mean_corr = float(np.mean(corrs))
        std_corr = float(np.std(corrs))

        if plot_kind == "histogram":
            ax.hist(corrs, bins=40, color="steelblue", edgecolor="white", alpha=0.8, density=True)
            ax.axvline(mean_corr, color="red", linestyle="--", linewidth=1.5, label=f"mean={mean_corr:.3f}")
            ax.set_xlabel(f"{corr_type.capitalize()} correlation")
            ax.set_ylabel("Density")
            ax.legend(fontsize=8)
        else:  # density
            sns.kdeplot(corrs, ax=ax, fill=True, bw_adjust=0.5)
            ax.axvline(mean_corr, color="red", linestyle="--", label=f"mean={mean_corr:.3f}")
            ax.set_xlabel(f"{corr_type.capitalize()} correlation")
            ax.set_ylabel("Density")
            ax.legend()

        ax.set_title(
            f"{split.capitalize()}\n(n={n_mols}, μ={mean_corr:.3f}, σ={std_corr:.3f})"
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved correlation plot to {out_path}")


def plot_loss_comparison_histogram(
    df_stats: pl.DataFrame,
    out_path: Path,
    bin_size: float = 0.001,
    xlim: tuple[float, float] = (-0.1, 0.1),
):
    """
    Histogram of (loss at max info score) - (average loss per molecule).
    One subplot per split.
    """
    splits = ["train", "val", "test"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    fig.suptitle(
        "Distribution of (Loss at Max Info Score) − (Average Loss per Molecule)",
        fontsize=13,
    )

    bins = np.arange(xlim[0], xlim[1] + bin_size, bin_size)

    for ax, split in zip(axes, splits):
        df_split = df_stats.filter(pl.col("split") == split)
        if len(df_split) == 0:
            ax.set_title(f"{split.capitalize()} (no data)")
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            continue

        diff = (
            df_split["loss_at_max_info"] - df_split["avg_loss"]
        ).to_numpy()
        mean_diff = float(np.mean(diff))
        var_diff = float(np.var(diff))
        n_mols = len(diff)

        ax.hist(diff, bins=bins, color="steelblue", edgecolor="white", alpha=0.8, density=True)
        ax.axvline(0, color="black", linestyle="--", linewidth=1.2, label="zero")
        ax.axvline(mean_diff, color="red", linestyle="-", linewidth=1.5, label=f"mean={mean_diff:.4f}")
        ax.set_xlabel("Loss(max info) − Loss(average)")
        ax.set_ylabel("Density")
        ax.set_title(
            f"{split.capitalize()}\n(n={n_mols}, μ={mean_diff:.4f}, var={var_diff:.4f})"
        )
        ax.legend(fontsize=8)
        ax.set_xlim(xlim)

        logger.info(
            f"[{split}] Loss(max info) − Loss(avg): mean={mean_diff:.6f}, var={var_diff:.6f}, n={n_mols}"
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved loss comparison histogram to {out_path}")


def plot_umap_by_correlation(
    df_stats: pl.DataFrame,
    df_targets: pl.DataFrame,
    corr_type: str,
    out_path: Path,
):
    """UMAP of molecule embeddings colored by per-molecule correlation. 3 subplots for train/val/test."""
    splits = ["train", "val", "test"]
    corr_col = f"corr_{corr_type}"

    # Join stats with targets
    df_joined = df_stats.join(df_targets, on=["mol_label", "split"], how="inner")
    if len(df_joined) == 0:
        logger.warning("No molecules could be joined with targets for UMAP plot.")
        return

    # Collect all unique targets to fit UMAP globally
    all_targets = []
    split_indices = {}
    for split in splits:
        df_split = df_joined.filter(pl.col("split") == split)
        if len(df_split) == 0:
            continue
        targets = np.array(df_split["target"].to_list())
        split_indices[split] = (len(all_targets), len(all_targets) + len(targets))
        all_targets.append(targets)

    if len(all_targets) == 0:
        logger.warning("No target data available for UMAP.")
        return

    all_targets_arr = np.vstack(all_targets)

    # Fit UMAP on all data
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    umap_embedding = reducer.fit_transform(all_targets_arr)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        f"UMAP of Molecule Targets Colored by {corr_type.capitalize()} Correlation",
        fontsize=14,
    )

    for ax, split in zip(axes, splits):
        if split not in split_indices:
            ax.set_title(f"{split.capitalize()} (no data)")
            ax.text(
                0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center"
            )
            continue

        start, end = split_indices[split]
        df_split = df_joined.filter(pl.col("split") == split)
        corrs = df_split[corr_col].to_numpy()

        emb = umap_embedding[start:end]

        scatter = ax.scatter(
            emb[:, 0],
            emb[:, 1],
            c=corrs,
            cmap="RdBu_r",
            s=15,
            alpha=0.7,
            vmin=-1,
            vmax=1,
        )
        ax.set_title(f"{split.capitalize()}\n(n={len(corrs)})")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        plt.colorbar(scatter, ax=ax, label=f"{corr_type.capitalize()} correlation")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved UMAP plot to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot per-molecule info-score vs loss correlations and loss comparisons."
    )
    parser.add_argument(
        "--results-parquet",
        type=Path,
        required=True,
        help="Path to info_score_prediction_errors.parquet from analyze_info_score_correlation.py",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis_results/plots"),
        help="Directory to save plots",
    )
    parser.add_argument(
        "--corr-type",
        type=str,
        choices=["pearson", "spearman"],
        default="pearson",
        help="Correlation metric to plot (default: pearson)",
    )
    parser.add_argument(
        "--plot-kind",
        type=str,
        choices=["histogram", "density"],
        default="histogram",
        help="Plot kind for correlation distribution: histogram or density (KDE)",
    )
    parser.add_argument(
        "--min-spectra",
        type=int,
        default=4,
        help="Minimum spectra per molecule to include (default: 4)",
    )
    parser.add_argument(
        "--loss-bin-size",
        type=float,
        default=0.001,
        help="Bin size for the loss comparison histogram (default: 0.001)",
    )
    parser.add_argument(
        "--loss-xlim",
        type=float,
        nargs=2,
        default=[-0.1, 0.1],
        help="X-axis limits for the loss comparison histogram (default: -0.1 0.1)",
    )
    parser.add_argument(
        "--targets-parquet",
        type=Path,
        default=None,
        help="Path to molecule_targets.parquet from analyze_info_score_correlation.py. "
        "If not provided, inferred from --results-parquet parent dir.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.results_parquet.exists():
        raise FileNotFoundError(f"Results parquet not found: {args.results_parquet}")

    df = pl.read_parquet(args.results_parquet)
    required = {"spectrum_id", "prediction_error", "mol_label", "split", "recomputed_info_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Results parquet missing required columns: {missing}. Available: {df.columns}"
        )

    # Filter out rows without mol_label or missing values
    df = df.filter(
        (pl.col("mol_label") != -1)
        & pl.col("recomputed_info_score").is_not_null()
        & pl.col("prediction_error").is_not_null()
    )

    if len(df) == 0:
        raise ValueError("No valid data after filtering out missing mol_labels or nulls.")

    logger.info(f"Loaded {len(df)} rows from {args.results_parquet}")

    logger.info(
        f"Computing per-molecule stats (min_spectra={args.min_spectra})..."
    )
    df_stats = compute_per_molecule_stats(df, min_spectra=args.min_spectra)
    logger.info(f"Computed stats for {len(df_stats)} molecules.")

    if len(df_stats) == 0:
        raise ValueError(
            "No molecules met the min_spectra threshold. Cannot generate plots."
        )

    # 1. Correlation distribution plot
    corr_plot_path = args.out_dir / f"correlation_distribution_{args.corr_type}_{args.plot_kind}.png"
    plot_correlation_distribution(
        df_stats,
        corr_type=args.corr_type,
        plot_kind=args.plot_kind,
        out_path=corr_plot_path,
    )

    # 2. Loss comparison histogram
    hist_path = args.out_dir / "loss_max_info_vs_average_histogram.png"
    plot_loss_comparison_histogram(
        df_stats,
        out_path=hist_path,
        bin_size=args.loss_bin_size,
        xlim=tuple(args.loss_xlim),
    )

    # 3. UMAP of molecule targets colored by correlation
    targets_parquet = (
        args.targets_parquet
        if args.targets_parquet
        else args.results_parquet.parent / "molecule_targets.parquet"
    )
    if targets_parquet.exists():
        df_targets = pl.read_parquet(targets_parquet)
        umap_path = args.out_dir / f"umap_correlation_{args.corr_type}.png"
        plot_umap_by_correlation(
            df_stats,
            df_targets,
            corr_type=args.corr_type,
            out_path=umap_path,
        )
    else:
        logger.warning(
            f"Targets parquet not found at {targets_parquet}, skipping UMAP plot."
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
