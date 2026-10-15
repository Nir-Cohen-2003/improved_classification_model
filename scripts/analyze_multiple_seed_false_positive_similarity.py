"""Publish a standalone multi-seed test false-positive similarity report."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.analysis.classwise_fbeta import validate_beta
from src.analysis.multiple_seed_false_positive_similarity import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Raw multiple-seed artifact root.")
    parser.add_argument("--beta", required=True, nargs="+", type=float, help="One or more classwise validation calibration F-beta values; each writes separate beta-named files.")
    parser.add_argument("--models", required=True, nargs="+", help="Existing model IDs, or the sole selector 'all'.")
    parser.add_argument("--output", type=Path, help="Output directory (must be outside the raw root).")
    parser.add_argument("--radius", type=int, default=3, help="Morgan fingerprint radius (default: 3).")
    parser.add_argument("--query-batch-size", type=int, default=256, help="Outer query block size (default: 256).")
    parser.add_argument("--reference-batch-size", type=int, default=4096, help="Outer reference block size (default: 4096).")
    args = parser.parse_args(argv)
    betas = [validate_beta(beta) for beta in args.beta]
    if len(set(betas)) != len(betas):
        parser.error(f"--beta values must be unique; got {args.beta!r}.")
    output = args.output
    if output is None:
        root = args.root.expanduser().resolve()
        output = root.parent / f"{root.name}_false_positive_similarity"
    paths = []
    for beta in betas:
        beta_paths = run(args.root, beta, args.models, output, args.radius, args.query_batch_size, args.reference_batch_size)
        paths.append(beta_paths)
        print(f"Wrote {beta_paths[0]} and {beta_paths[1]}")
    return tuple(paths) if len(paths) > 1 else paths[0]


if __name__ == "__main__":
    main()
