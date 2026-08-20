#!/usr/bin/env python
from __future__ import annotations

import argparse
from src.analysis.embedding_fidelity import run_configured_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze configured embedding-fidelity attempt artifacts without fitting classifiers.")
    parser.add_argument("--config", required=True, help="Strict fidelity analysis YAML configuration.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace existing report artifacts.")
    args = parser.parse_args()
    paths = run_configured_analysis(args.config, overwrite_override=True if args.overwrite else None)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
