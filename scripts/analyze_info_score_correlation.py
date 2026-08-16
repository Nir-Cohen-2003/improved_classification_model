"""Run the config-driven information-score/cosine analysis."""
from __future__ import annotations

import argparse

from src.analysis.info_score_correlation import run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the analysis YAML configuration.")
    parser.add_argument("--force", action="store_true", help="Allow replacing existing analysis artifacts.")
    args = parser.parse_args(argv)
    run(args.config, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
