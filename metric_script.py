from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import polars as pl


BASE_DIR = Path("/home/analytit_admin/dev/tidy_amphetamines/logs/gnn_run")
VERSIONS = list(range(120, 129))  # inclusive 119..128
CSV_NAME = "metrics.csv"


def read_metrics_csv(path: Path) -> pl.DataFrame:
    # Empty cells should be null so downstream selection logic can find "last non-null" reliably.
    if not path.exists():
        raise FileNotFoundError(f"Required metrics file not found: {path}")
    return pl.read_csv(path, null_values=[""]).with_columns(
        pl.col("epoch").cast(pl.Int64, strict=False),
        pl.col("step").cast(pl.Int64, strict=False),
    )


def columns_by_set(df: pl.DataFrame) -> Dict[str, List[str]]:
    # Group by logical set so extraction per set is deterministic and robust to column order.
    return {
        "test": [c for c in df.columns if c.startswith("test/")],
        "val": [c for c in df.columns if c.startswith("val/")],
        "train": [c for c in df.columns if c.startswith("train/")],
    }


def last_epoch_values(df: pl.DataFrame, cols: List[str]) -> Dict[str, float]:
    # Prioritized list of metrics to determine "best" epoch
    # (metric_name, mode)
    monitor_candidates = [
        ("val/fbeta_3.0", "max"),
        ("val/fbeta_1.0", "max"),
        ("val/loss_fp", "min"),
        ("val/loss", "min"),
    ]

    # Filter rows that have some metrics
    df_set = df.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in cols]))
    if df_set.height == 0:
        raise ValueError("No rows contain any of the expected columns for this set.")

    best_epoch = None

    # Try to find the best epoch based on candidates
    for monitor, mode in monitor_candidates:
        if monitor in df.columns:
            # Find the epoch with best value for this monitor
            monitor_df = df.filter(pl.col(monitor).is_not_null())
            if monitor_df.height > 0:
                if mode == "max":
                    best_row = monitor_df.sort(monitor, descending=True).limit(1)
                else:
                    best_row = monitor_df.sort(monitor, descending=False).limit(1)
                best_epoch = best_row.select("epoch").item()
                break

    if best_epoch is None:
        # Fallback to last epoch if no monitor found or no rows with monitor
        last_epoch = df_set.select(pl.max("epoch")).item()
        best_epoch = last_epoch

    if best_epoch is None:
        raise ValueError("Could not determine best or last epoch; 'epoch' is missing.")

    # Take the last non-null per column within the chosen epoch to avoid mixed row layouts.
    df_epoch = (
        df_set.filter(pl.col("epoch") == best_epoch)
        .with_row_count()  # preserve row order for forward-fill
        .sort("row_nr")
    )
    out = (
        df_epoch.select([pl.col(c).forward_fill().tail(1).alias(c) for c in cols])
        .to_dicts()[0]
    )
    return out


def latest_test_values(df: pl.DataFrame, cols: List[str]) -> Dict[str, float]:
    # Test is typically logged once at the end; picking the final by step avoids mid-run tests.
    df_set = df.filter(pl.any_horizontal([pl.col(c).is_not_null() for c in cols])).with_row_count()
    if df_set.height == 0:
        raise ValueError("No rows contain any test/* metrics.")
    sort_keys = ["row_nr"]
    if "step" in df_set.columns:
        sort_keys = [pl.col("step").cast(pl.Int64, strict=False), "row_nr"]
    row = df_set.sort(sort_keys).tail(1)
    return row.select([pl.col(c).alias(c) for c in cols]).to_dicts()[0]


def extract_per_version(path: Path) -> Dict[str, Dict[str, float]]:
    df = read_metrics_csv(path)
    sets = columns_by_set(df)

    # Fail fast if any expected set has no columns; downstream aggregates would silently be wrong.
    for s in ("test", "val", "train"):
        if len(sets[s]) == 0:
            raise ValueError(f"{path}: missing expected columns for '{s}' set.")

    return {
        "test": latest_test_values(df, sets["test"]),
        "val": last_epoch_values(df, sets["val"]),
        "train": last_epoch_values(df, sets["train"]),
    }


def main() -> None:
    records: List[Dict[str, object]] = []
    for v in VERSIONS:
        file_path = BASE_DIR / f"version_{v}" / CSV_NAME
        per_set = extract_per_version(file_path)
        for set_name, metrics in per_set.items():
            for metric, value in metrics.items():
                if value is None:
                    continue
                records.append(
                    {
                        "version": v,
                        "set": set_name,
                        "metric": metric,
                        "value": float(value),
                    }
                )

    if not records:
        raise RuntimeError("No metrics collected; cannot compute aggregates.")

    df = pl.DataFrame(records)

    # Filter out NaNs to keep aggregates meaningful; propagating NaNs would hide real signal.
    df = df.filter(pl.col("value").is_not_nan())

    summary = (
        df.group_by(["set", "metric"])
        .agg(
            n=pl.len(),
            mean=pl.col("value").mean(),
            std=pl.col("value").std(ddof=1),
        )
        .sort(["set", "metric"])
    )

    # Print a concise summary and also write to CSV next to the runs for reproducibility.
    print(summary)

    out_path = BASE_DIR / f"summary_version_{VERSIONS[0]}_{VERSIONS[-1]}.csv"
    summary.write_csv(out_path)
    print(f"\nWrote: {out_path}")


if __name__ == "__main__":
    main()