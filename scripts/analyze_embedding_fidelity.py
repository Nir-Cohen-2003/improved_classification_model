#!/usr/bin/env python
from __future__ import annotations

import argparse
from src.analysis.embedding_fidelity import run_artifact_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze ordinary embedding-fidelity attempt artifacts without fitting classifiers.")
    parser.add_argument("--manifest", default="logs/multiple_seeds/experiment_manifest.json")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    paths = run_artifact_analysis(args.manifest, args.output_root)
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
