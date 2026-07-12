#!/usr/bin/env python3
"""
Post-hoc OOD scoring script.

Reads test predictions (output of GNNLitModule.on_test_epoch_end) and OOD
metadata (written during bitbirch_ood splitting), then computes per-pair OOD
generalization metrics: how often the model predicts OOD test class `b` as its
paired trainval class `a`.

Output: ood_metrics.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import polars as pl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score OOD predictions for bitbirch_ood splits."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to test_predictions.parquet (from GNNLitModule output).",
    )
    parser.add_argument(
        "--ood-meta",
        type=Path,
        required=True,
        help="Path to ood_meta.json (written during bitbirch_ood splitting).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ood_metrics.json"),
        help="Path to write ood_metrics.json (default: ood_metrics.json).",
    )
    return parser.parse_args()


def score_ood(predictions_path: Path, ood_meta_path: Path) -> Dict[str, Any]:
    """Compute OOD metrics for all pairs."""
    # Load inputs
    preds = pl.read_parquet(predictions_path)
    with open(ood_meta_path) as f:
        meta = json.load(f)

    pairs = meta.get("pairs", [])
    if not pairs:
        raise ValueError(
            f"No 'pairs' found in OOD metadata at {ood_meta_path}. "
            f"Keys present: {sorted(meta.keys())}"
        )

    results: List[Dict[str, Any]] = []

    for pair_info in pairs:
        a_name = pair_info["a_class"]
        b_name = pair_info["b_class"]
        pair = pair_info["pair"]

        target_a_col = f"target_{a_name}"
        target_b_col = f"target_{b_name}"
        pred_a_col = f"pred_{a_name}"
        prob_a_col = f"prob_{a_name}"

        # Verify required columns exist
        missing_a = [c for c in [target_a_col, pred_a_col, prob_a_col] if c not in preds.columns]
        missing_b = [c for c in [target_b_col] if c not in preds.columns]
        if missing_a:
            raise ValueError(
                f"Missing columns for class {a_name!r}: {missing_a}. "
                f"Available: {sorted(preds.columns)}"
            )
        if missing_b:
            raise ValueError(
                f"Missing columns for class {b_name!r}: {missing_b}. "
                f"Available: {sorted(preds.columns)}"
            )

        # Pure OOD samples: positive for b, negative for a
        # These are the true OOD test samples — class b was never seen in training.
        ood_mask = (
            (preds[target_b_col] == 1) & (preds[target_a_col] == 0)
        )
        ood_samples = preds.filter(ood_mask)
        n_ood = ood_samples.height

        # Multi-positive samples: positive for both a and b
        # These were reassigned to test during splitting (leaked from trainval).
        multi_mask = (
            (preds[target_b_col] == 1) & (preds[target_a_col] == 1)
        )
        multi_samples = preds.filter(multi_mask)
        n_multi = multi_samples.height

        # Compute pure OOD metrics
        if n_ood > 0:
            n_correct = ood_samples.filter(ood_samples[pred_a_col] == 1).height
            success_rate = n_correct / n_ood
            mean_prob = ood_samples[prob_a_col].mean()
            median_prob = ood_samples[prob_a_col].median()
        else:
            n_correct = 0
            success_rate = None  # NaN in JSON
            mean_prob = None
            median_prob = None

        # Compute multi-positive metrics
        if n_multi > 0:
            n_multi_correct = multi_samples.filter(multi_samples[pred_a_col] == 1).height
            multi_rate = n_multi_correct / n_multi
        else:
            n_multi_correct = 0
            multi_rate = None

        entry = {
            "pair": pair,
            "a_class": a_name,
            "b_class": b_name,
            "n_ood_samples": n_ood,
            "n_ood_correct": n_correct,
            "ood_success_rate": success_rate,
            "mean_prob_a": mean_prob,
            "median_prob_a": median_prob,
            "n_multipositive": n_multi,
            "n_multipositive_pred_a": n_multi_correct,
            "multipositive_pred_a_rate": multi_rate,
        }
        results.append(entry)

        # Print per-pair summary
        s_rate_str = f"{success_rate:.4f}" if success_rate is not None else "N/A"
        print(
            f"[{a_name} ← {b_name}] "
            f"ood_success_rate={s_rate_str} "
            f"(n_ood={n_ood}, n_correct={n_correct}, "
            f"n_multi={n_multi})"
        )

    # Aggregate
    valid_rates = [r["ood_success_rate"] for r in results if r["ood_success_rate"] is not None]
    macro_rate = sum(valid_rates) / len(valid_rates) if valid_rates else None

    return {
        "ood_pairs": results,
        "aggregate": {
            "n_pairs": len(pairs),
            "total_ood_samples": sum(r["n_ood_samples"] for r in results),
            "total_ood_correct": sum(r["n_ood_correct"] for r in results),
            "macro_ood_success_rate": macro_rate,
        },
    }


def main() -> None:
    args = parse_args()

    if not args.predictions.exists():
        print(f"Error: predictions file not found: {args.predictions}", file=sys.stderr)
        print(f"(Available files in directory: {sorted(Path(args.predictions).parent.glob('*.parquet')) if args.predictions.parent.exists() else 'dir does not exist'})", file=sys.stderr)
        sys.exit(1)

    if not args.ood_meta.exists():
        print(f"Error: OOD metadata file not found: {args.ood_meta}", file=sys.stderr)
        sys.exit(1)

    metrics = score_ood(args.predictions, args.ood_meta)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nOOD metrics written to {args.output}")


if __name__ == "__main__":
    main()
