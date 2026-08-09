"""Observed-fidelity bin assignments and metrics.

Assignments are made once from the canonical molecule fidelity table and then
joined into every model's saved molecule-level predictions.  The four/eight
resolution dimension is explicit in every output row; it is never represented
by an ambiguous ``bin`` column whose meaning depends on the caller.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

from src.analysis.predicted_embedding_bins import equal_count_bins
from src.analysis.fidelity_ladder import binary_counts


def shared_fidelity_assignments(
    frame: pl.DataFrame, *, molecule_column: str = "molecule_id",
    score_column: str = "cosine_fidelity", bin_counts: Sequence[int] = (4, 8),
) -> pl.DataFrame:
    required = {molecule_column, score_column, "seed", "split"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Observed fidelity assignments missing columns={missing!r}; columns={frame.columns!r}.")
    duplicates = frame.group_by(["seed", "split", molecule_column]).len().filter(pl.col("len") != 1)
    if not duplicates.is_empty():
        raise ValueError(f"Observed fidelity input must contain one row per seed/split/molecule; examples={duplicates.head(3).to_dicts()!r}.")
    result: pl.DataFrame | None = None
    for bins in bin_counts:
        if not isinstance(bins, int) or bins < 1:
            raise ValueError(f"Bin resolution must be a positive integer, got {bins!r}.")
        pieces: list[pl.DataFrame] = []
        for keys, group in frame.group_by(["seed", "split"], maintain_order=True):
            mapped = equal_count_bins(
                group.select([molecule_column, score_column]), bins=bins,
                score_column=score_column, molecule_column=molecule_column,
            ).select([molecule_column, "bin", "bin_lower", "bin_upper", "bin_count"])
            mapped = mapped.rename({
                "bin": f"bin_{bins}", "bin_lower": f"bin_{bins}_lower",
                "bin_upper": f"bin_{bins}_upper", "bin_count": f"bin_{bins}_count",
            }).with_columns([pl.lit(keys[0]).alias("seed"), pl.lit(keys[1]).alias("split")])
            pieces.append(mapped)
        current = pl.concat(pieces, how="vertical_relaxed")
        result = current if result is None else result.join(current, on=["seed", "split", molecule_column], how="inner", validate="1:1")
    if result is None:
        raise ValueError("At least one bin resolution is required.")
    return result.join(frame, on=["seed", "split", molecule_column], how="inner", validate="1:1")


def assign_four_and_eight_bins(frame: pl.DataFrame, *, molecule_column: str = "molecule_id", score_column: str = "cosine_fidelity") -> pl.DataFrame:
    return shared_fidelity_assignments(frame, molecule_column=molecule_column, score_column=score_column, bin_counts=(4, 8))


def observational_bin_metrics(
    predictions: pl.DataFrame, assignments: pl.DataFrame, *, resolutions: Sequence[int] = (4, 8),
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return reproducible bin-level and class-support tables.

    ``predictions`` must be molecule/class rows and include scores and masks;
    all joins retain seed and split, preventing cross-split endpoint leakage.
    """
    required = {"seed", "split", "molecule_id", "classifier", "class", "true_label", "score", "threshold", "formula_eligible"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Observational predictions missing columns={missing!r}; columns={predictions.columns!r}.")
    key = ["seed", "split", "molecule_id"]
    joined = predictions.join(assignments, on=key, how="inner", validate="m:1")
    if joined.height != predictions.height:
        raise ValueError(f"Observational assignment join changed prediction rows: predictions={predictions.height}, joined={joined.height}.")
    metric_rows: list[dict] = []
    support_rows: list[dict] = []
    for resolution in resolutions:
        column = f"bin_{resolution}"
        if column not in joined.columns:
            raise ValueError(f"Assignments missing requested resolution column={column!r}; columns={assignments.columns!r}.")
        for keys, group in joined.group_by(["seed", "split", "classifier", column], maintain_order=True):
            seed, split, classifier, bin_number = keys
            # Every class is included, including zero-positive classes, by
            # computing one binary confusion record per class.
            classes = group["class"].unique(maintain_order=True).to_list()
            per = []
            for cls in classes:
                cg = group.filter(pl.col("class") == cls)
                counts = binary_counts(cg["true_label"].to_numpy(), cg["score"].to_numpy(), cg["formula_eligible"].to_numpy(), float(cg["threshold"][0]))
                per.append(counts)
                support_rows.append({"seed": seed, "split": split, "classifier": classifier, "bin_resolution": resolution, "bin": int(bin_number), "class": cls, "positive_support": counts["support_positive"], "negative_support": counts["support_negative"], "n_excluded": int(cg.height - counts["n_valid"])})
            cosine = group["cosine_fidelity"].to_numpy()
            positive_classes = sum(1 for item in per if int(item["support_positive"] or 0) > 0)
            metric_rows.append({"seed": seed, "split": split, "classifier": classifier, "bin_resolution": resolution, "bin": int(bin_number), "mean_cosine": float(np.mean(cosine)), "n_molecules": int(group["molecule_id"].n_unique()), "n_classes": len(per), "n_classes_positive": int(positive_classes), "macro_f1": float(np.mean([float(x["f1"] or 0.0) for x in per])), "macro_precision": float(np.mean([float(x["precision"] or 0.0) for x in per])), "macro_recall": float(np.mean([float(x["recall"] or 0.0) for x in per]))})
    return pl.DataFrame(metric_rows), pl.DataFrame(support_rows)
