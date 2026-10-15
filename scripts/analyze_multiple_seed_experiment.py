#!/usr/bin/env python
"""Run generic multi-seed analysis and publish embedding class accuracy."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.multiple_seed_embedding_accuracy import run as run_embedding_accuracy
from src.analysis.multiple_seeds import analyze


_DEFAULT_EMBEDDING_ACCURACY_CONFIG = Path("configs/multiple_seeds/predicted_embedding_class_accuracy.yaml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze all valid immediate child runs in an aggregate root.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--subdirs", nargs="+")
    parser.add_argument("--output")
    parser.add_argument("--beta", type=float, nargs="+", default=[1.0], help="Analysis-only validation-calibrated F-beta values; each writes separate summary files (default: 1.0).")
    args = parser.parse_args(argv)
    analysis_root = analyze(args.root, args.subdirs, args.output, beta=args.beta)
    config = _DEFAULT_EMBEDDING_ACCURACY_CONFIG.resolve()
    run_embedding_accuracy(config, analysis_root=analysis_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
