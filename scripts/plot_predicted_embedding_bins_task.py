#!/usr/bin/env python
"""Ensure bin-specific analysis artifacts exist, then render the plots.

The plotting module intentionally remains read-only: aggregated F1 values cannot
be re-binned after the analysis has been produced.  This task-level wrapper
regenerates the configured analysis artifacts when their persisted bin count is
missing or differs from the requested count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.predicted_embedding_bins import main as analyze_main
from scripts.plot_predicted_embedding_bins import main as plot_main


_REQUIRED_ARTIFACTS = (
    "molecule_bins.parquet",
    "metrics_by_bin.parquet",
    "prediction_rows.parquet",
    "metadata.json",
)


def _is_output_option(argument: str) -> bool:
    """Return whether *argument* is an argparse abbreviation of ``--output``.

    The renderer uses argparse's default abbreviation support.  Its only long
    option beginning with ``--o`` is ``--output``, so every prefix from
    ``--o`` through ``--output`` is accepted, including ``--prefix=value``.
    Keep the wrapper's overwrite decision in sync with that behavior.
    """
    option = argument.split("=", 1)[0]
    return option.startswith("--o") and "--output".startswith(option)


def _persisted_bins(analysis_dir: Path) -> int | None:
    metadata_path = analysis_dir / "metadata.json"
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
        bins = metadata["bins"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"Cannot inspect persisted predicted-embedding metadata at {metadata_path}: {error}."
        ) from error
    if not isinstance(bins, int) or bins < 1:
        raise ValueError(
            f"Persisted metadata at {metadata_path} has invalid bins={bins!r}; expected a positive integer."
        )
    if any(not (analysis_dir / artifact).exists() for artifact in _REQUIRED_ARTIFACTS):
        return None
    return bins


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-config",
        default="configs/multiple_seeds/predicted_embedding_bins.yaml",
        help="Producer configuration used when artifacts need regeneration.",
    )
    parser.add_argument(
        "--analysis-dir",
        default="logs/multiple_seeds/analysis/predicted_embedding_bins",
    )
    parser.add_argument("--num-bins", type=int, default=4)
    parser.add_argument("--cumulative-lower-bound", type=float, default=-1.0)
    parser.add_argument("--cumulative-upper-bound", type=float, default=1.0)
    parser.add_argument("--cumulative-threshold-count", type=int, default=101)
    args, plot_args = parser.parse_known_args(argv)
    if args.num_bins < 1:
        parser.error(f"--num-bins must be positive, got {args.num_bins}.")

    analysis_dir = Path(args.analysis_dir).expanduser()
    persisted_bins = _persisted_bins(analysis_dir)
    if persisted_bins != args.num_bins:
        analyze_main(
            [
                "--config",
                args.analysis_config,
                "--bins",
                str(args.num_bins),
                "--force",
            ]
        )

    # Standard task outputs are generated artifacts, so repeating the task is
    # intentionally idempotent and refreshes them.  An explicit output remains
    # protected by the renderer's normal no-overwrite contract unless the
    # caller explicitly supplies --force.
    explicit_output = any(_is_output_option(argument) for argument in plot_args)
    if not explicit_output and "--force" not in plot_args:
        plot_args = [*plot_args, "--force"]
    # The wrapper consumes orchestration arguments and explicitly forwards the
    # effective values to the read-only renderer.
    return plot_main(
        [
            "--analysis-dir",
            str(analysis_dir),
            "--num-bins",
            str(args.num_bins),
            "--cumulative-lower-bound",
            str(args.cumulative_lower_bound),
            "--cumulative-upper-bound",
            str(args.cumulative_upper_bound),
            "--cumulative-threshold-count",
            str(args.cumulative_threshold_count),
            *plot_args,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
