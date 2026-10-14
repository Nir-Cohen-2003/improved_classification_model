"""Probability aggregation for explicitly selected plasma classifier artifacts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl


def aggregate_probability_frames(
    frames: Sequence[pl.DataFrame],
    classes: Sequence[str],
) -> pl.DataFrame:
    """Align candidate scores by identity and exact class name, then average.

    Every member is required to produce each requested score for exactly the
    same candidate identities. This keeps the ensemble denominator fixed.
    """
    if len(frames) < 2:
        raise ValueError(f"An artifact ensemble requires at least two members, got {len(frames)}.")
    requested = list(classes)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError(f"Ensemble classes must be nonempty and unique, got {requested!r}.")

    reference_ids: list[int] | None = None
    sums = {name: None for name in requested}
    valid = {name: None for name in requested}
    for member_index, frame in enumerate(frames):
        if "spectrum_id" not in frame.columns:
            raise ValueError(f"Ensemble member {member_index} is missing spectrum_id.")
        ids = frame["spectrum_id"].to_list()
        if len(ids) != len(set(ids)):
            raise ValueError(f"Ensemble member {member_index} has duplicate spectrum_id values.")
        if reference_ids is None:
            reference_ids = ids
        elif set(ids) != set(reference_ids):
            raise ValueError(
                f"Ensemble candidate identities differ: member={member_index}, "
                f"expected={reference_ids[:20]!r}, observed={ids[:20]!r}."
            )
        absent = [name for name in requested if f"score_{name}" not in frame.columns]
        if absent:
            raise ValueError(f"Ensemble member {member_index} lacks requested class scores: {absent!r}.")
        indexed = frame.select("spectrum_id", *(f"score_{name}" for name in requested))
        if reference_ids != ids:
            indexed = pl.DataFrame({"spectrum_id": reference_ids}).join(
                indexed, on="spectrum_id", how="left"
            )
        for name in requested:
            values = indexed[f"score_{name}"].to_numpy().astype(np.float64)
            present = np.isfinite(values)
            if np.any((values[present] < 0) | (values[present] > 1)):
                raise ValueError(
                    f"Ensemble member {member_index} produced out-of-range probabilities "
                    f"for class={name!r}, values={values[present][:10].tolist()!r}."
                )
            member_valid = np.isfinite(values)
            sums[name] = np.where(member_valid, values, 0.0) if sums[name] is None else sums[name] + np.where(member_valid, values, 0.0)
            valid[name] = member_valid if valid[name] is None else valid[name] & member_valid

    assert reference_ids is not None
    result = pl.DataFrame({"spectrum_id": reference_ids})
    for name in requested:
        averaged = sums[name] / len(frames)
        output = [float(value) if is_valid else None for value, is_valid in zip(averaged, valid[name])]
        result = result.with_columns(
            pl.Series(f"score_{name}", output, dtype=pl.Float32)
        )
    return result


def intersect_bounds(frames: Sequence[pl.DataFrame], classes: Sequence[str]) -> pl.DataFrame:
    """Return per-candidate conjunction of each member's class bounds."""
    if not frames:
        raise ValueError("Cannot intersect bounds from an empty artifact ensemble.")
    ids = frames[0]["spectrum_id"].to_list()
    if len(ids) != len(set(ids)):
        raise ValueError("First ensemble bounds frame has duplicate spectrum_id values.")
    out = pl.DataFrame({"spectrum_id": ids})
    for member_index, frame in enumerate(frames):
        member_ids = frame["spectrum_id"].to_list()
        if set(member_ids) != set(ids) or len(member_ids) != len(set(member_ids)):
            raise ValueError(f"Ensemble bounds candidate identities differ at member={member_index}.")
        aligned = frame if member_ids == ids else pl.DataFrame({"spectrum_id": ids}).join(frame, on="spectrum_id", how="left")
        for name in classes:
            column = f"pass_bounds_{name}"
            if column in aligned.columns:
                values = aligned[column].fill_null(False)
                if column in out.columns:
                    out = out.with_columns((pl.col(column) & values).alias(column))
                else:
                    out = out.with_columns(values.alias(column))
            elif column not in out.columns:
                out = out.with_columns(pl.lit(True).alias(column))
    return out
