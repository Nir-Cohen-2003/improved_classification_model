import marimo

__generated_with = "0.23.1"
app = marimo.App(width="full")


@app.cell
def _():
    import polars as pl
    import json
    from pathlib import Path

    return Path, json, pl


@app.cell
def _():
    # Set this to your exploration directory
    # Example: "logs/loss_exploration_2026_04_16"
    EXPLORATION_DIR = "logs/loss_exploration_2026_04_20"
    return (EXPLORATION_DIR,)


@app.cell(hide_code=True)
def _(Path, json, pl):
    def parse_run_results(exploration_dir: str) -> pl.DataFrame:
        """Parse all run results from an exploration directory."""
        base_path = Path(exploration_dir)

        if not base_path.exists():
            raise FileNotFoundError(f"Directory not found: {base_path}")

        results = []

        for run_dir in sorted(base_path.iterdir()):
            if not run_dir.is_dir():
                continue

            run_name = run_dir.name
            test_metrics_path = run_dir / "final_test_metrics.json"
            config_path = run_dir / "configs_used.json"

            # Skip if required files don't exist
            if not test_metrics_path.exists() or not config_path.exists():
                continue

            # Load test metrics
            with open(test_metrics_path) as f:
                test_metrics = json.load(f)

            # Load config to get hyperparameters
            with open(config_path) as f:
                config = json.load(f)

            training_config = config.get("training_config", {})

            # Determine loss type and extract relevant params
            use_asl = training_config.get("use_asl", False)

            if use_asl:
                loss_type = "ASL"
                gamma_pos = training_config.get("asl_gamma_pos", None)
                gamma_neg = training_config.get("asl_gamma_neg", None)
            else:
                loss_type = "BCE"
                gamma_pos = None
                gamma_neg = None

            fn_penalty = training_config.get("false_negative_penalty_factor", None)

            # Build result row
            row = {
                "run_name": run_name,
                "loss_type": loss_type,
                "lr": training_config.get("lr"),
                "gamma_pos": gamma_pos,
                "gamma_neg": gamma_neg,
                "fn_penalty": fn_penalty,
                "fbeta_alpha": training_config.get("fbeta_loss_alpha"),
                "best_epoch": test_metrics.get("epoch"),
                "test_precision": test_metrics.get("test", {}).get("precision"),
                "test_recall": test_metrics.get("test", {}).get("recall"),
                "test_auroc": test_metrics.get("test", {}).get("auroc"),
                "test_fpr": test_metrics.get("test", {}).get("fpr"),
                "test_f1": test_metrics.get("test", {}).get("f1"),
                "test_fbeta_4": test_metrics.get("test", {}).get("fbeta_4.0"),
            }
            results.append(row)

        if not results:
            raise ValueError(f"No valid run results found in {exploration_dir}")

        return pl.DataFrame(results)

    def parse_per_class_results(exploration_dir: str) -> pl.DataFrame:
        """Parse per-class test metrics from all runs in an exploration directory."""
        base_path = Path(exploration_dir)

        if not base_path.exists():
            raise FileNotFoundError(f"Directory not found: {base_path}")

        results = []

        for run_dir in sorted(base_path.iterdir()):
            if not run_dir.is_dir():
                continue

            run_name = run_dir.name
            per_class_dir = run_dir / "per_class_metrics"

            if not per_class_dir.exists():
                continue

            # Find all final_test_metrics_*.json files
            for metrics_file in sorted(per_class_dir.glob("final_test_metrics_*.json")):
                # Extract class name from filename
                # Format: final_test_metrics_<class_name>.json
                class_name = metrics_file.stem.replace("final_test_metrics_", "")

                with open(metrics_file) as f:
                    metrics = json.load(f)

                test_metrics = metrics.get("test", {})

                row = {
                    "run_name": run_name,
                    "class_name": class_name,
                    "best_epoch": metrics.get("epoch"),
                    "precision": test_metrics.get("precision"),
                    "recall": test_metrics.get("recall"),
                    "fpr": test_metrics.get("fpr"),
                    "f1": test_metrics.get("f1"),
                    "fbeta_4": test_metrics.get("fbeta_4.0"),
                }
                results.append(row)

        if not results:
            raise ValueError(f"No per-class results found in {exploration_dir}")

        return pl.DataFrame(results)


    return parse_per_class_results, parse_run_results


@app.cell
def _(EXPLORATION_DIR, parse_per_class_results, parse_run_results, pl):
    # Display full results table

    # Parse results
    results_df = parse_run_results(EXPLORATION_DIR)
    per_class_df = parse_per_class_results(EXPLORATION_DIR)
    results_df = results_df.rename({"test_f1":"f1"}).with_columns(
        f2=(pl.col("test_recall")*pl.col("test_precision")*5)/(pl.col("test_recall")+4*pl.col("test_precision")),
        f3=(pl.col("test_recall")*pl.col("test_precision")*10)/(pl.col("test_recall")+9*pl.col("test_precision")),
        f4=(pl.col("test_recall")*pl.col("test_precision")*17)/(pl.col("test_recall")+16*pl.col("test_precision")),
    ).select(["run_name", "best_epoch", "test_precision", "test_recall", "f1", "f2", "f3","f4","gamma_pos"])
    per_class_df = per_class_df.with_columns(
        f2=(pl.col("recall")*pl.col("precision")*5)/(pl.col("recall")+4*pl.col("precision")),
        f3=(pl.col("recall")*pl.col("precision")*10)/(pl.col("recall")+9*pl.col("precision")),
        f4=(pl.col("recall")*pl.col("precision")*17)/(pl.col("recall")+16*pl.col("precision")),
    ).select(["run_name", "class_name", "precision", "recall", "f1", "f2", "f3", "f4"])
    return per_class_df, results_df


@app.cell
def _(results_df):
    # Sort by test_fbeta_4 (descending) to see best performing configs
    results_df.sort("f4", descending=True)
    return


@app.cell
def _(per_class_df):
    # Sort per-class results by fbeta_4 (descending) to see best per-class performers
    per_class_df.sort(["class_name","f4"],descending=[False,True]).select(["run_name", "class_name", "precision", "recall", "f1","f2","f3", "f4"])
    return


@app.cell
def _(per_class_df, pl):
    per_class_df.filter(pl.col("run_name")=="asl_lr0.0005_gpos0.0_gneg4.0_fnpen1.0_alpha0.0")
    return


@app.cell
def _(per_class_df, pl):
    per_class_df.filter(pl.col("run_name")=="asl_lr0.0005_gpos0.0_gneg6.0_fnpen2.0_alpha0.0")
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    based on 2026_04_16:
    It seems that gamma_pos=1 is not better, and sometimes slightly worse than gamma_pos=0.
    gamma_neg and negative have similar effects, maybe simply keep the negative penalty at and just vary gamma_pos. still, it did show a beneficial effect to increase the negative penalty from 1 to 2 with gamma_pos=6, but we need to consider gamma_pos=8 etc.
    alpha>0 seems detrimental; we can keep it at 0.
    based on 2026_04_20:
    using gamma_neg of 10 and 15 was worse for f4 than 6, so 4-6 is a good range, probably, maybe 8 as maximum.
    Increasing the false negative penalty improved f4 without hurting f1 too much, and thus is probably better as a knob than the gamma_neg.
    gamma_pox of 2 did little compared to 0- it hurt f1 a bit, improved f4 a bit, leave it at 0.
    conclusions:
    - gamma_pos: 0
    - gamma_neg: 4-6
    - false_negative_penalty_factor: a good control knob, between 1 and 5
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
