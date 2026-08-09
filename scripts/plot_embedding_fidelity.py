#!/usr/bin/env python
from __future__ import annotations

import argparse
from src.analysis.embedding_fidelity_plot import plot_fidelity_metrics

parser = argparse.ArgumentParser(description="Plot persisted embedding-fidelity metrics.")
parser.add_argument("--metrics", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
print(plot_fidelity_metrics(args.metrics, args.output))
