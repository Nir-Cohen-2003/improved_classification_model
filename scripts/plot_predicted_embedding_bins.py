#!/usr/bin/env python
"""Plot persisted predicted-embedding bin metrics without recomputing analysis."""
from __future__ import annotations

import argparse

from src.analysis.predicted_embedding_bins_plot import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", default="logs/multiple_seeds/analysis/predicted_embedding_bins")
    parser.add_argument("--metrics-file")
    parser.add_argument("--metric", choices=("f1", "precision", "recall"), default="f1")
    parser.add_argument("--comparison", dest="comparisons", action="append", choices=("normal", "reverse", "oracle"), help="Comparison to plot (reverse is presented as Oracle); repeat for both (default: both).")
    parser.add_argument("--model", dest="models", action="append", help="Model filter; repeatable.")
    parser.add_argument("--split", dest="splits", action="append", help="Split filter; repeatable.")
    parser.add_argument("--seed", dest="seeds", action="append", type=int, help="Seed filter; repeatable.")
    parser.add_argument("--no-seed-aggregation", action="store_true", help="Draw one line per persisted seed instead of mean/error bars.")
    parser.add_argument("--num-bins", type=int, default=4, help="Number of equal-count cosine bins represented by the persisted artifacts (default: 4).")
    parser.add_argument("--cumulative-lower-bound", type=float, required=True, help="Inclusive cumulative cosine threshold lower bound in [-1, 1].")
    parser.add_argument("--cumulative-upper-bound", type=float, required=True, help="Inclusive cumulative cosine threshold upper bound in [-1, 1].")
    parser.add_argument("--cumulative-threshold-count", type=int, required=True, help="Number of linearly spaced cumulative cosine thresholds (at least 2).")
    parser.add_argument("--prediction-rows-file", help="Optional provenance-backed prediction_rows.parquet source.")
    parser.add_argument("--molecule-bins-file", help="Optional molecule_bins.parquet source for the companion cosine-quality CSV; a supplied missing path fails clearly.")
    parser.add_argument("--output", help="Output base/prefix. One file is written per split (for example, *_test.png and *_validation.png), plus *_cosine_quality.csv when molecule_bins.parquet exists.")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--format", dest="output_format", choices=("png", "pdf", "svg"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run(
        args.analysis_dir,
        metrics_file=args.metrics_file,
        metric=args.metric,
        models=args.models,
        splits=args.splits,
        seeds=args.seeds,
        comparisons=(tuple("reverse" if value == "oracle" else value for value in args.comparisons) if args.comparisons else ("normal", "reverse")),
        molecule_bins_file=args.molecule_bins_file,
        aggregate_seeds=not args.no_seed_aggregation,
        output=args.output,
        dpi=args.dpi,
        output_format=args.output_format,
        force=args.force,
        num_bins=args.num_bins,
        cumulative_lower_bound=args.cumulative_lower_bound,
        cumulative_upper_bound=args.cumulative_upper_bound,
        cumulative_threshold_count=args.cumulative_threshold_count,
        prediction_rows_file=args.prediction_rows_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
