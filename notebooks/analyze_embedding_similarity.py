import marimo

__generated_with = "0.23.5"
app = marimo.App(width="full")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    import marimo as mo

    return Path, mo, np, plt


@app.cell
def _():
    # Set this to the stem of your saved distribution files.
    # Example: "similarity_distributions" if you have
    # similarity_distributions_all_pairs_cosine.txt etc.
    DISTRIBUTION_STEM = "similarity_distributions"
    return (DISTRIBUTION_STEM,)


@app.cell
def _(DISTRIBUTION_STEM, Path, np):
    def load_distribution(path: Path) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(f"Distribution file not found: {path}")
        text = path.read_text()
        if text.strip() == "(no pairs sampled)":
            return np.array([])
        return np.loadtxt(path)

    stem = Path(DISTRIBUTION_STEM)
    dist_dir = stem.parent
    dist_name = stem.name

    all_cos = load_distribution(dist_dir / f"{dist_name}_all_pairs_cosine.txt")
    all_mse = load_distribution(dist_dir / f"{dist_name}_all_pairs_mse.txt")
    same_cos = load_distribution(
        dist_dir / f"{dist_name}_same_formula_cosine.txt"
    )
    same_mse = load_distribution(
        dist_dir / f"{dist_name}_same_formula_mse.txt"
    )
    return all_cos, all_mse, same_cos, same_mse


@app.cell(hide_code=True)
def _(np):
    def print_stats(name: str, arr: np.ndarray) -> str:
        if len(arr) == 0:
            return f"\n{name}: (no pairs sampled)"
        lines = [
            f"\n{name}:",
            f"  count : {len(arr)}",
            f"  mean  : {np.mean(arr):.6f}",
            f"  std   : {np.std(arr):.6f}",
            f"  min   : {np.min(arr):.6f}",
            f"  25%   : {np.percentile(arr, 25):.6f}",
            f"  50%   : {np.percentile(arr, 50):.6f}",
            f"  75%   : {np.percentile(arr, 75):.6f}",
            f"  max   : {np.max(arr):.6f}",
        ]
        return "\n".join(lines)

    return (print_stats,)


@app.cell
def _(all_cos, all_mse, print_stats, same_cos, same_mse):
    stats_text = ""
    stats_text += print_stats("All pairs - Cosine Similarity", all_cos) + "\n"
    stats_text += print_stats("All pairs - MSE", all_mse) + "\n"
    stats_text += print_stats("Same Formula - Cosine Similarity", same_cos) + "\n"
    stats_text += print_stats("Same Formula - MSE", same_mse) + "\n"
    print(stats_text)
    return


@app.cell(hide_code=True)
def _(mo):
    cos_min = mo.ui.number(start=-1.0, stop=1.0, step=0.01, value=-1.0, label="Cosine min")
    cos_max = mo.ui.number(start=-1.0, stop=1.0, step=0.01, value=1.0, label="Cosine max")
    mse_min = mo.ui.number(start=0.0, stop=1.0, step=0.0001, value=0.0, label="MSE min")
    mse_max = mo.ui.number(start=0.0, stop=1.0, step=0.0001, value=1.0, label="MSE max")
    return cos_max, cos_min, mse_max, mse_min


@app.cell(hide_code=True)
def _(cos_max, cos_min, mo, mse_max, mse_min):
    mo.hstack([
        mo.vstack([cos_min, cos_max]),
        mo.vstack([mse_min, mse_max]),
    ])
    return


@app.cell(hide_code=True)
def _(
    all_cos,
    all_mse,
    cos_max,
    cos_min,
    mse_max,
    mse_min,
    np,
    plt,
    same_cos,
    same_mse,
):
    def empirical_cdf(arr: np.ndarray):
        s = np.sort(arr)
        frac = np.arange(1, len(s) + 1) / len(s)
        return s, frac

    def empirical_survival(arr: np.ndarray):
        s = np.sort(arr)
        frac = 1.0 - (np.arange(len(s)) / len(s))
        return s, frac

    cmin = float(cos_min.value)
    cmax = float(cos_max.value)
    mmin = float(mse_min.value)
    mmax = float(mse_max.value)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Histograms (zoom only via xlim; full data used for density)
    axes[0, 0].hist(all_cos, bins=100, alpha=0.6, label="All pairs", density=True)
    if len(same_cos) > 0:
        axes[0, 0].hist(same_cos, bins=100, alpha=0.6, label="Same formula", density=True)
    axes[0, 0].set_xlim(cmin, cmax)
    axes[0, 0].set_xlabel("Cosine Similarity")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_title("Cosine Similarity Distribution")
    axes[0, 0].legend()

    axes[0, 1].hist(all_mse, bins=100, alpha=0.6, label="All pairs", density=True)
    if len(same_mse) > 0:
        axes[0, 1].hist(same_mse, bins=100, alpha=0.6, label="Same formula", density=True)
    axes[0, 1].set_xlim(mmin, mmax)
    axes[0, 1].set_xlabel("MSE")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("MSE Distribution")
    axes[0, 1].legend()

    # Survival 1-CDF for cosine: fraction >= x (full curve, zoom via xlim)
    if len(all_cos) > 0:
        x, y = empirical_survival(all_cos)
        axes[1, 0].plot(x, y, label="All pairs")
    if len(same_cos) > 0:
        x, y = empirical_survival(same_cos)
        axes[1, 0].plot(x, y, label="Same formula")
    axes[1, 0].set_xlim(cmin, cmax)
    axes[1, 0].set_xlabel("Cosine Similarity")
    axes[1, 0].set_ylabel("Fraction >= x")
    axes[1, 0].set_title("Cosine Similarity Survival (1-CDF)")
    axes[1, 0].legend()
    axes[1, 0].set_ylim(0, 1)

    # CDF for MSE: fraction <= x (full curve, zoom via xlim)
    if len(all_mse) > 0:
        x, y = empirical_cdf(all_mse)
        axes[1, 1].plot(x, y, label="All pairs")
    if len(same_mse) > 0:
        x, y = empirical_cdf(same_mse)
        axes[1, 1].plot(x, y, label="Same formula")
    axes[1, 1].set_xlim(mmin, mmax)
    axes[1, 1].set_xlabel("MSE")
    axes[1, 1].set_ylabel("Fraction <= x")
    axes[1, 1].set_title("MSE CDF")
    axes[1, 1].legend()
    axes[1, 1].set_ylim(0, 1)

    plt.tight_layout()
    plt.gcf()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
