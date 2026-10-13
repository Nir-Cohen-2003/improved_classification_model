#!/usr/bin/env python
"""Quantify within-class molecular dispersion from a prepared base dataset.

The primary quantities are within-class pairwise distances.  Morgan uses
Tanimoto distance (1 - Tanimoto similarity); ChemBERTa-v3 uses cosine
distance after L2-normalizing non-zero embeddings.  Values from different
representations are not on a common scale and must not be compared as if they
were calibrated measurements.

Nearest-neighbor distances are also reported for each class. For Morgan, the
requested class rows use positives against the complement of the full unique
input population. Positive-only silhouette and biased empirical Tanimoto MMD²
and its square root are exact, unsampled, float32-score/float64-reduction
summaries. Bounded native blocks limit memory, not O(N²) work; each block
regenerates fingerprints from SMILES. Legacy --max-pairs sampling affects only
legacy pairwise-distribution summaries.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl
from parallel_rdkit import cross_similarity
from parallel_rdkit.fingerprint import FingerprintParams
from parallel_rdkit.mol import sanitize_smiles_parallel

from src.data.mol_annotation import (
    FLAT_CLASSES,
    get_embedding_polars,
    get_fingerprint_polars,
)

REQUIRED_COLUMNS = ("smiles", "base_inchikey", "universal_all_classes")
DEFAULT_MORGAN_BITS = 2048
DEFAULT_MAX_PAIRS = 100_000
PAIR_BATCH_SIZE = 16_384
DEFAULT_TANIMOTO_BLOCK_SIZE = 4096
DEFAULT_TANIMOTO_TILE_SIZE = 256
NEW_MORGAN_FIELDS = (
    "n_positive_molecules",
    "n_negative_molecules",
    "n_positive_molecules_with_nn_separation",
    "nn_positive_win_fraction",
    "nn_normalized_margin_mean",
    "nn_normalized_margin_median",
    "silhouette_positive_mean",
    "mmd2_biased_tanimoto",
    "mmd_biased_tanimoto",
)


def _pair_count(n: int) -> int:
    return n * (n - 1) // 2


def _as_class_vector(value: Any, *, row_number: int) -> tuple[int, ...]:
    """Validate and normalize one fixed-width membership vector."""
    if isinstance(value, np.ndarray):
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(
            f"Malformed universal_all_classes at input row {row_number}: expected "
            f"a list/array of {len(FLAT_CLASSES)} numeric 0/1 values, got "
            f"{type(value).__name__} with value {value!r}."
        )
    if len(values) != len(FLAT_CLASSES):
        raise ValueError(
            f"Malformed universal_all_classes at input row {row_number}: expected "
            f"width {len(FLAT_CLASSES)} matching FLAT_CLASSES, got width {len(values)}; "
            f"class order is {list(FLAT_CLASSES)!r}."
        )
    normalized: list[int] = []
    for index, item in enumerate(values):
        if isinstance(item, (bool, np.bool_)):
            number = int(item)
        elif isinstance(item, (int, float, np.integer, np.floating)):
            numeric_value = float(item)
            if not np.isfinite(numeric_value) or numeric_value not in (0.0, 1.0):
                raise ValueError(
                    f"Malformed universal_all_classes at input row {row_number}, "
                    f"position {index} ({FLAT_CLASSES[index]!r}): expected 0 or 1, "
                    f"got non-integral/non-finite value {item!r}."
                )
            number = int(numeric_value)
        else:
            raise ValueError(
                f"Malformed universal_all_classes at input row {row_number}, "
                f"position {index} ({FLAT_CLASSES[index]!r}): expected numeric 0 or 1, "
                f"got {type(item).__name__} value {item!r}."
            )
        if number not in (0, 1):
            raise ValueError(
                f"Malformed universal_all_classes at input row {row_number}, position "
                f"{index} ({FLAT_CLASSES[index]!r}): expected 0 or 1, got {item!r}."
            )
        normalized.append(number)
    return tuple(normalized)


def _load_unique_molecules(path: Path) -> tuple[pl.DataFrame, int]:
    try:
        frame = pl.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read input parquet {path}: {exc}") from exc
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Input {path} is not a prepared base_dataset parquet: missing required "
            f"columns {missing!r}; available columns are {frame.columns!r}."
        )

    identities: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for row_number, row in enumerate(
        frame.select(REQUIRED_COLUMNS).iter_rows(named=True), start=1
    ):
        identity = row["base_inchikey"]
        smiles = row["smiles"]
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(
                f"Invalid base_inchikey at input row {row_number}: expected a non-empty "
                f"string, got {identity!r}."
            )
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError(
                f"Invalid smiles at input row {row_number} for base_inchikey {identity!r}: "
                f"expected a non-empty string, got {smiles!r}."
            )
        class_vector = _as_class_vector(
            row["universal_all_classes"], row_number=row_number
        )
        previous = identities.get(identity)
        if previous is None:
            identities[identity] = (smiles, class_vector, row_number)
            continue
        previous_smiles, previous_classes, previous_row = previous
        if class_vector != previous_classes:
            raise ValueError(
                f"Conflicting duplicate class membership for base_inchikey {identity!r}: "
                f"row {previous_row} has universal_all_classes={previous_classes!r} "
                f"(smiles={previous_smiles!r}); row {row_number} has "
                f"universal_all_classes={class_vector!r} (smiles={smiles!r}). All rows "
                f"for one base_inchikey must have identical class membership."
            )

    rows = [
        {"base_inchikey": key, "smiles": values[0], "universal_all_classes": list(values[1])}
        for key, values in identities.items()
    ]
    unique = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.String,
            "smiles": pl.String,
            "universal_all_classes": pl.List(pl.Int8),
        },
    )
    return unique, frame.height


def _sample_pair_indices(
    n: int, max_pairs: int, seed: int
) -> tuple[np.ndarray | None, int, int]:
    total = _pair_count(n)
    evaluated = min(total, max_pairs)
    if evaluated == total:
        return None, evaluated, total
    rng = np.random.default_rng(seed)
    # Pair rank r enumerates rows as (0,1..n-1), (1,2..n-1), ... .  This uses
    # O(max_pairs) memory and never materializes the O(n²) pair collection.
    ranks = rng.choice(total, size=evaluated, replace=False)
    return np.asarray(ranks, dtype=np.int64), evaluated, total


def _rank_to_pairs(ranks: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Map lexicographic unordered-pair ranks without an O(n) lookup table."""
    if ranks.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    # The first row of pairs for molecule i starts at
    #   start(i) = i*n - i*(i+1)//2.
    # Solving start(i) <= rank for i gives the smaller root below.  Correct
    # the at-most-one-row floating-point boundary error with local arithmetic;
    # all arrays here are proportional to this rank batch, never to n.
    ranks = np.asarray(ranks, dtype=np.int64)
    discriminant = np.float64(2 * n - 1) ** 2 - 8.0 * ranks.astype(np.float64)
    first = np.floor(
        (np.float64(2 * n - 1) - np.sqrt(discriminant)) / 2.0
    ).astype(np.int64)
    first = np.clip(first, 0, n - 2)

    starts = first * n - first * (first + 1) // 2
    while np.any(starts > ranks):
        too_high = starts > ranks
        first[too_high] -= 1
        starts[too_high] = first[too_high] * n - first[too_high] * (first[too_high] + 1) // 2
    next_starts = (first + 1) * n - (first + 1) * (first + 2) // 2
    while np.any((first < n - 2) & (next_starts <= ranks)):
        too_low = (first < n - 2) & (next_starts <= ranks)
        first[too_low] += 1
        starts[too_low] = first[too_low] * n - first[too_low] * (first[too_low] + 1) // 2
        next_starts[too_low] = (first[too_low] + 1) * n - (first[too_low] + 1) * (first[too_low] + 2) // 2

    second = first + 1 + (ranks - starts)
    return first, second


def _validate_morgan_smiles(unique: pl.DataFrame) -> None:
    """Reject malformed SMILES before fingerprinting can turn them into zeros."""
    sanitized = sanitize_smiles_parallel(unique["smiles"].to_list())
    for row, sanitized_smiles in zip(unique.iter_rows(named=True), sanitized):
        if not sanitized_smiles:
            raise ValueError(
                "Invalid SMILES for Morgan representation: "
                f"base_inchikey={row['base_inchikey']!r}, smiles={row['smiles']!r}."
            )


def _iter_all_pairs(
    n: int, batch_size: int = PAIR_BATCH_SIZE
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Yield every unordered pair in bounded batches, without a pair matrix."""
    for first in range(n - 1):
        seconds = np.arange(first + 1, n, dtype=np.int64)
        for start in range(0, len(seconds), batch_size):
            yield (
                np.full(min(batch_size, len(seconds) - start), first, dtype=np.int64),
                seconds[start : start + batch_size],
            )


def _iter_similarity_blocks(
    left: np.ndarray, right: np.ndarray, block_size: int
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    for left_start in range(0, len(left), block_size):
        for right_start in range(0, len(right), block_size):
            yield left[left_start : left_start + block_size], right[right_start : right_start + block_size]


def _iter_upper_similarity_blocks(
    indices: np.ndarray, block_size: int
) -> Iterable[tuple[np.ndarray, np.ndarray, bool]]:
    for left_start in range(0, len(indices), block_size):
        left = indices[left_start : left_start + block_size]
        for right_start in range(left_start, len(indices), block_size):
            right = indices[right_start : right_start + block_size]
            yield left, right, left_start == right_start


def _similarity_block(
    smiles: list[str], left: np.ndarray, right: np.ndarray,
    params: FingerprintParams, block_size: int, tile_size: int,
    zero_fingerprints: np.ndarray,
) -> np.ndarray:
    result = cross_similarity(
        [smiles[int(i)] for i in left], [smiles[int(i)] for i in right],
        threshold=None, fp_params=params, assume_sanitized=False,
        output_path=None, overwrite=False, batch_size=block_size, tile_size=tile_size,
    )
    expected_shape = (len(left), len(right))
    if tuple(result.shape) != expected_shape:
        raise ValueError(f"parallel_rdkit.cross_similarity returned shape {result.shape}, expected {expected_shape} for positions {left.tolist()} x {right.tolist()}.")
    for side, mask, positions in (("left", result.left_valid, left), ("right", result.right_valid, right)):
        invalid = np.flatnonzero(~np.asarray(mask, dtype=bool))
        if invalid.size:
            offset = int(invalid[0])
            position = int(positions[offset])
            raise ValueError(f"parallel_rdkit.cross_similarity rejected validated {side} SMILES at full-population position {position}: {smiles[position]!r}; observed validity=False, expected True.")
    scores = result.dense
    if scores.dtype != np.float32 or scores.shape != expected_shape:
        raise ValueError(f"parallel_rdkit.cross_similarity dense payload must be float32 with shape {expected_shape}, got dtype={scores.dtype}, shape={scores.shape}.")
    left_zero = np.flatnonzero(zero_fingerprints[left])
    right_zero = np.flatnonzero(zero_fingerprints[right])
    if left_zero.size and right_zero.size:
        scores[np.ix_(left_zero, right_zero)] = np.float32(1.0)
    return scores


def _global_kernel_sum(
    smiles: list[str], params: FingerprintParams, zero_fingerprints: np.ndarray,
    block_size: int, tile_size: int,
) -> tuple[float, int]:
    indices = np.arange(len(smiles), dtype=np.int64)
    total = 0.0
    compensation = 0.0
    scored = 0
    for left, right, diagonal in _iter_upper_similarity_blocks(indices, block_size):
        scores = _similarity_block(smiles, left, right, params, block_size, tile_size, zero_fingerprints)
        value = float(np.sum(scores, dtype=np.float64)) * (1 if diagonal else 2)
        adjusted = value - compensation
        updated = total + adjusted
        compensation = (updated - total) - adjusted
        total = updated
        scored += scores.size
        del scores
    return total, scored


def _within_kernel_rows(
    smiles: list[str], indices: np.ndarray, params: FingerprintParams,
    zero_fingerprints: np.ndarray, block_size: int, tile_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    row_sums = np.zeros(len(indices), dtype=np.float64)
    maxima = np.full(len(indices), -np.inf, dtype=np.float32)
    local = {int(index): offset for offset, index in enumerate(indices)}
    scored = 0
    for left, right, diagonal in _iter_upper_similarity_blocks(indices, block_size):
        scores = _similarity_block(smiles, left, right, params, block_size, tile_size, zero_fingerprints)
        li = np.fromiter((local[int(x)] for x in left), dtype=np.int64)
        ri = np.fromiter((local[int(x)] for x in right), dtype=np.int64)
        row_sums[li] += np.sum(scores, axis=1, dtype=np.float64)
        if diagonal:
            for r, global_i in enumerate(left):
                neighbor_scores = np.concatenate((scores[r, :r], scores[r, r + 1 :]))
                offset = local[int(global_i)]
                maxima[offset] = max(maxima[offset], np.max(neighbor_scores, initial=-np.inf))
        else:
            row_sums[ri] += np.sum(scores, axis=0, dtype=np.float64)
            maxima[li] = np.maximum(maxima[li], np.max(scores, axis=1))
            maxima[ri] = np.maximum(maxima[ri], np.max(scores, axis=0))
        scored += scores.size
        del scores
    return row_sums, maxima, scored


def _negative_within_sum(
    smiles: list[str], indices: np.ndarray, params: FingerprintParams,
    zero_fingerprints: np.ndarray, block_size: int, tile_size: int,
) -> tuple[float, int]:
    total = 0.0
    compensation = 0.0
    scored = 0
    for left, right, diagonal in _iter_upper_similarity_blocks(indices, block_size):
        scores = _similarity_block(smiles, left, right, params, block_size, tile_size, zero_fingerprints)
        value = float(np.sum(scores, dtype=np.float64)) * (1 if diagonal else 2)
        adjusted = value - compensation
        updated = total + adjusted
        compensation = (updated - total) - adjusted
        total = updated
        scored += scores.size
        del scores
    return total, scored


def _iter_pairs(
    n: int, max_pairs: int, seed: int, batch_size: int = PAIR_BATCH_SIZE
) -> tuple[Iterable[tuple[np.ndarray, np.ndarray]], int, int]:
    ranks, evaluated, total = _sample_pair_indices(n, max_pairs, seed)
    if ranks is not None:
        def sampled() -> Iterable[tuple[np.ndarray, np.ndarray]]:
            for start in range(0, len(ranks), batch_size):
                yield _rank_to_pairs(ranks[start : start + batch_size], n)
        return sampled(), evaluated, total

    return _iter_all_pairs(n, batch_size), evaluated, total


def _quantiles(values: list[np.ndarray]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    combined = np.concatenate(values)
    return (
        float(np.mean(combined)),
        float(np.median(combined)),
        float(np.quantile(combined, 0.90)),
    )


def _nearest_neighbor_metrics(distances: np.ndarray) -> dict[str, Any]:
    """Summarize one exact per-molecule nearest-neighbor distance per molecule."""
    return {
        "n_molecules_with_nearest_neighbor": int(len(distances)),
        "mean_nearest_neighbor_distance": float(np.mean(distances)),
        "median_nearest_neighbor_distance": float(np.median(distances)),
        "p10_nearest_neighbor_distance": float(np.quantile(distances, 0.10)),
        "p90_nearest_neighbor_distance": float(np.quantile(distances, 0.90)),
        "max_nearest_neighbor_distance": float(np.max(distances)),
    }


def _null_nearest_neighbor_metrics() -> dict[str, Any]:
    return {
        "n_molecules_with_nearest_neighbor": None,
        "mean_nearest_neighbor_distance": None,
        "median_nearest_neighbor_distance": None,
        "p10_nearest_neighbor_distance": None,
        "p90_nearest_neighbor_distance": None,
        "max_nearest_neighbor_distance": None,
    }


def _morgan_stats(
    vectors: np.ndarray, indices: np.ndarray, max_pairs: int, seed: int
) -> dict[str, Any]:
    n = len(indices)
    result: dict[str, Any] = {
        "n_molecules": n,
        "n_vectors_used_for_pairs": n,
        "n_pairs_evaluated": 0,
        "n_pairs_total": _pair_count(n),
        "mean_pairwise_similarity": None,
        "median_pairwise_similarity": None,
        "p10_pairwise_similarity": None,
        "mean_pairwise_distance": None,
        "median_pairwise_distance": None,
        "p90_pairwise_distance": None,
        "mean_centroid_distance": None,
        **_null_nearest_neighbor_metrics(),
    }
    if n < 2:
        return result

    nearest = np.full(n, np.inf, dtype=np.float64)
    for first, second in _iter_all_pairs(n):
        left = vectors[indices[first]].astype(bool, copy=False)
        right = vectors[indices[second]].astype(bool, copy=False)
        intersection = np.logical_and(left, right).sum(axis=1)
        union = np.logical_or(left, right).sum(axis=1)
        similarity = np.divide(
            intersection,
            union,
            out=np.ones_like(intersection, dtype=np.float64),
            where=union != 0,
        )
        distances = 1.0 - similarity
        np.minimum.at(nearest, first, distances)
        np.minimum.at(nearest, second, distances)
    result.update(_nearest_neighbor_metrics(nearest))

    similarities: list[np.ndarray] = []
    pair_iter, evaluated, total = _iter_pairs(n, max_pairs, seed)
    for first, second in pair_iter:
        left = vectors[indices[first]].astype(bool, copy=False)
        right = vectors[indices[second]].astype(bool, copy=False)
        intersection = np.logical_and(left, right).sum(axis=1)
        union = np.logical_or(left, right).sum(axis=1)
        similarities.append(
            np.divide(
                intersection,
                union,
                out=np.ones_like(intersection, dtype=np.float64),
                where=union != 0,
            )
        )
    result["n_pairs_evaluated"] = evaluated
    result["n_pairs_total"] = total
    similarity = np.concatenate(similarities)
    result["mean_pairwise_similarity"] = float(np.mean(similarity))
    result["median_pairwise_similarity"] = float(np.median(similarity))
    result["p10_pairwise_similarity"] = float(np.quantile(similarity, 0.10))
    distance = 1.0 - similarity
    result["mean_pairwise_distance"] = float(np.mean(distance))
    result["median_pairwise_distance"] = float(np.median(distance))
    result["p90_pairwise_distance"] = float(np.quantile(distance, 0.90))

    centroid = np.mean(vectors[indices].astype(np.float32), axis=0) >= 0.5
    centroid_intersection = np.logical_and(vectors[indices].astype(bool), centroid).sum(axis=1)
    centroid_union = np.logical_or(vectors[indices].astype(bool), centroid).sum(axis=1)
    centroid_similarity = np.divide(
        centroid_intersection,
        centroid_union,
        out=np.ones(n, dtype=np.float64),
        where=centroid_union != 0,
    )
    result["mean_centroid_distance"] = float(np.mean(1.0 - centroid_similarity))
    return result


def _chemberta_stats(
    vectors: np.ndarray, indices: np.ndarray, max_pairs: int, seed: int
) -> dict[str, Any]:
    n = len(indices)
    selected = vectors[indices].astype(np.float32, copy=False)
    norms = np.linalg.norm(selected, axis=1)
    nonzero = norms > 0
    normalized = np.zeros_like(selected)
    normalized[nonzero] = selected[nonzero] / norms[nonzero, None]
    valid_indices = np.flatnonzero(nonzero)
    n_valid = len(valid_indices)
    result: dict[str, Any] = {
        "n_molecules": n,
        "n_vectors_used_for_pairs": n_valid,
        "n_pairs_evaluated": 0,
        "n_pairs_total": _pair_count(n_valid),
        "mean_pairwise_similarity": None,
        "median_pairwise_similarity": None,
        "p10_pairwise_similarity": None,
        "mean_pairwise_distance": None,
        "median_pairwise_distance": None,
        "p90_pairwise_distance": None,
        "mean_centroid_distance": None,
        **_null_nearest_neighbor_metrics(),
    }
    if n_valid < 2:
        return result

    normalized = normalized[valid_indices]
    nearest = np.full(n_valid, np.inf, dtype=np.float64)
    for first, second in _iter_all_pairs(n_valid):
        cosine = np.sum(normalized[first] * normalized[second], axis=1)
        distances = 1.0 - np.clip(cosine, -1.0, 1.0)
        np.minimum.at(nearest, first, distances)
        np.minimum.at(nearest, second, distances)
    result.update(_nearest_neighbor_metrics(nearest))

    distances: list[np.ndarray] = []
    pair_iter, evaluated, total = _iter_pairs(n_valid, max_pairs, seed)
    for first, second in pair_iter:
        cosine = np.sum(normalized[first] * normalized[second], axis=1)
        distances.append(1.0 - np.clip(cosine, -1.0, 1.0))
    result["n_pairs_evaluated"] = evaluated
    result["n_pairs_total"] = total
    mean, median, p90 = _quantiles(distances)
    result["mean_pairwise_distance"] = mean
    result["median_pairwise_distance"] = median
    result["p90_pairwise_distance"] = p90

    centroid = np.mean(normalized, axis=0)
    centroid_norm = np.linalg.norm(centroid)
    if centroid_norm > 0:
        centroid /= centroid_norm
        result["mean_centroid_distance"] = float(
            np.mean(1.0 - np.clip(np.sum(normalized * centroid, axis=1), -1.0, 1.0))
        )
    return result


def _morgan_separation_metrics(
    positive_count: int, negative_count: int, positive_row_sums: np.ndarray | None,
    positive_nn: np.ndarray | None, negative_nn: np.ndarray | None,
    cross_row_sums: np.ndarray | None, positive_kernel_sum: float | None,
    negative_kernel_sum: float | None, cross_kernel_sum: float | None,
    universe_size: int, class_name: str, corrections: list[dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = dict.fromkeys(NEW_MORGAN_FIELDS)
    result["n_positive_molecules"] = positive_count
    result["n_negative_molecules"] = negative_count
    usable = positive_count >= 2 and negative_count >= 1
    result["n_positive_molecules_with_nn_separation"] = positive_count if usable else 0
    if usable:
        d_pos = 1.0 - positive_nn.astype(np.float64)
        d_neg = 1.0 - negative_nn.astype(np.float64)
        margins = np.divide(d_neg - d_pos, np.maximum(d_neg, d_pos), out=np.zeros_like(d_neg), where=np.maximum(d_neg, d_pos) != 0)
        result["nn_positive_win_fraction"] = float(np.mean(d_pos < d_neg))
        result["nn_normalized_margin_mean"] = float(np.mean(margins, dtype=np.float64))
        result["nn_normalized_margin_median"] = float(np.median(margins))
    if positive_count and negative_count and (positive_count + negative_count >= 3):
        if positive_count == 1:
            silhouette = np.zeros(1, dtype=np.float64)
        else:
            a = (positive_count - positive_row_sums) / (positive_count - 1)
            b = 1.0 - cross_row_sums / negative_count
            denom = np.maximum(a, b)
            silhouette = np.divide(b - a, denom, out=np.zeros_like(b), where=denom != 0)
        result["silhouette_positive_mean"] = float(np.mean(silhouette, dtype=np.float64))
    if positive_count and negative_count:
        a = positive_kernel_sum / positive_count**2
        b = negative_kernel_sum / negative_count**2
        c = cross_kernel_sum / (positive_count * negative_count)
        raw = a + b - 2.0 * c
        tolerance = 2 * np.finfo(np.float32).eps + 8 * np.finfo(np.float64).eps * max(1, universe_size) * max(1.0, abs(a) + abs(b) + 2 * abs(c))
        if raw < 0:
            if raw < -tolerance:
                raise ValueError(f"Negative biased Tanimoto MMD² for class {class_name!r}: P={positive_count}, Q={negative_count}, S_PP={positive_kernel_sum}, S_QQ={negative_kernel_sum}, S_PQ={cross_kernel_sum}, terms=({a}, {b}, {c}), observed={raw}, allowed tolerance={tolerance}.")
            corrections.append({"class_name": class_name, "raw_mmd2": raw, "tolerance": tolerance})
            raw = 0.0
        result["mmd2_biased_tanimoto"] = float(raw)
        result["mmd_biased_tanimoto"] = float(np.sqrt(raw))
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute within-class dispersion plus exact full-population Morgan separation. "
            "Morgan --classes selects output rows only: each class's negative group is "
            "the full unique-molecule complement. Positive-only silhouette and biased "
            "Tanimoto MMD² plus its square root are reported. The new enumerations are "
            "unsampled O(N²) work; block controls bound memory, not runtime. Native "
            "Tanimoto scores are float32 and reductions are float64."
        ),
        epilog=(
            "The --input file must be the prepared base_dataset parquet after mass "
            "filtering, with smiles, base_inchikey, and universal_all_classes columns. "
            "Rows are reduced to unique base_inchikey identities only after duplicate "
            "rows are checked for identical class membership; multiple SMILES spellings "
            "for one base_inchikey are permitted."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Prepared base_dataset parquet after mass filtering (required).",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output tidy CSV path.")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Optional class identifiers to emit; Morgan comparisons still use the full unique-molecule universe (default: all FLAT_CLASSES).",
    )
    parser.add_argument(
        "--representation",
        choices=("morgan", "chemberta-v3", "both"),
        default="both",
        help="Representation to analyze (default: both).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device passed to ChemBERTa-v3 embedding generation (default: cuda).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="ChemBERTa-v3 embedding batch size (default: 32).",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=DEFAULT_MAX_PAIRS,
        help=(
            "Maximum unordered pairs evaluated per class for pairwise-distribution "
            "summaries only; if fewer pairs exist, all are evaluated. Larger classes "
            "use deterministic sampling. Exact nearest-neighbor metrics always "
            f"evaluate all pairs (default: {DEFAULT_MAX_PAIRS})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for deterministic pair sampling (default: 0).",
    )
    parser.add_argument(
        "--morgan-bits",
        type=int,
        default=DEFAULT_MORGAN_BITS,
        help=f"Morgan fingerprint width (documented default: {DEFAULT_MORGAN_BITS}).",
    )
    parser.add_argument("--tanimoto-block-size", type=int, default=DEFAULT_TANIMOTO_BLOCK_SIZE,
                        help=f"Maximum molecules on each external native similarity-block side; bounds dense block memory but not O(N²) work (default: {DEFAULT_TANIMOTO_BLOCK_SIZE}).")
    parser.add_argument("--tanimoto-tile-size", type=int, default=DEFAULT_TANIMOTO_TILE_SIZE,
                        help=f"Native score tile size (default: {DEFAULT_TANIMOTO_TILE_SIZE}).")
    parser.add_argument(
        "--embedding-cache-dir",
        type=Path,
        default=None,
        help="Optional cache directory passed to get_embedding_polars.",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}.")
    if args.max_pairs < 1:
        raise ValueError(f"--max-pairs must be >= 1, got {args.max_pairs}.")
    if args.morgan_bits < 1:
        raise ValueError(f"--morgan-bits must be >= 1, got {args.morgan_bits}.")
    if args.tanimoto_block_size < 1:
        raise ValueError(f"--tanimoto-block-size must be >= 1, got {args.tanimoto_block_size}.")
    if args.tanimoto_tile_size < 1:
        raise ValueError(f"--tanimoto-tile-size must be >= 1, got {args.tanimoto_tile_size}.")

    supplied_classes = args.classes
    unknown_classes = sorted(set(supplied_classes or ()) - set(FLAT_CLASSES))
    if unknown_classes:
        raise ValueError(
            f"Unknown --classes identifiers {unknown_classes!r}; supplied={supplied_classes!r}; "
            f"allowed identifiers are {list(FLAT_CLASSES)!r}."
        )
    selected_class_names = (
        list(FLAT_CLASSES)
        if supplied_classes is None
        else [name for name in FLAT_CLASSES if name in set(supplied_classes)]
    )
    selected_class_indices = [
        index for index, name in enumerate(FLAT_CLASSES) if name in selected_class_names
    ]

    unique, input_rows = _load_unique_molecules(args.input)
    full_unique_count = unique.height
    print(f"Validated {full_unique_count:,} unique molecules; exact global unordered-pair count is {_pair_count(full_unique_count):,}. Morgan --classes affects output rows only; full complements and block controls do not reduce quadratic runtime.")
    full_class_vectors = np.asarray(
        unique["universal_all_classes"].to_list(), dtype=np.int8
    )
    if full_class_vectors.shape != (full_unique_count, len(FLAT_CLASSES)):
        raise ValueError(
            f"Internal class-vector shape mismatch after input validation: expected "
            f"({full_unique_count}, {len(FLAT_CLASSES)}) using FLAT_CLASSES, got "
            f"{full_class_vectors.shape}."
        )
    selected_union_rows = np.flatnonzero(np.any(full_class_vectors[:, selected_class_indices] == 1, axis=1)) if supplied_classes is not None else np.arange(full_unique_count)
    print("Morgan selected-class work estimates: " + ", ".join(
        f"{FLAT_CLASSES[i]} P={int(np.count_nonzero(full_class_vectors[:, i]))} "
        f"Q={full_unique_count - int(np.count_nonzero(full_class_vectors[:, i]))} "
        f"P×Q={int(np.count_nonzero(full_class_vectors[:, i])) * (full_unique_count - int(np.count_nonzero(full_class_vectors[:, i]))):,} "
        f"within-positive unordered pairs={_pair_count(int(np.count_nonzero(full_class_vectors[:, i]))):,}"
        for i in selected_class_indices
    ))
    smiles = unique["smiles"].to_list()
    selected_smiles = [smiles[int(i)] for i in selected_union_rows]
    selected_class_vectors = full_class_vectors[selected_union_rows]
    requested = ("morgan", "chemberta-v3") if args.representation == "both" else (args.representation,)
    representations: dict[str, np.ndarray] = {}
    params = FingerprintParams(fp_type="morgan", fpSize=args.morgan_bits)
    zero_fingerprints = np.zeros(full_unique_count, dtype=bool)
    if "morgan" in requested:
        if full_unique_count:
            _validate_morgan_smiles(unique)
            vectors = np.asarray(get_fingerprint_polars(unique["smiles"], params).to_list(), dtype=np.int8)
        else:
            vectors = np.empty((0, args.morgan_bits), dtype=np.int8)
        if vectors.shape != (full_unique_count, args.morgan_bits):
            raise ValueError(f"Morgan representation shape mismatch: expected ({full_unique_count}, {args.morgan_bits}), got {vectors.shape}.")
        representations["morgan"] = vectors
        zero_fingerprints = np.count_nonzero(vectors, axis=1) == 0
    if "chemberta-v3" in requested:
        if len(selected_union_rows) == 0:
            representations["chemberta-v3"] = np.empty((0, 384), dtype=np.float32)
        else:
            embedding_series = get_embedding_polars(
                pl.Series(selected_smiles), model_name="chemberta-v3",
                cache_dir=str(args.embedding_cache_dir) if args.embedding_cache_dir else None,
                batch_size=args.batch_size, device=args.device,
            )
            representations["chemberta-v3"] = np.asarray(embedding_series.to_list(), dtype=np.float32)
        if representations["chemberta-v3"].shape != (len(selected_union_rows), 384):
            raise ValueError(f"ChemBERTa-v3 representation shape mismatch: expected ({len(selected_union_rows)}, 384), got {representations['chemberta-v3'].shape}.")

    class_support = {FLAT_CLASSES[i]: {"positive": int(np.count_nonzero(full_class_vectors[:, i])), "negative": int(full_unique_count - np.count_nonzero(full_class_vectors[:, i]))} for i in selected_class_indices}
    corrections: list[dict[str, Any]] = []
    global_sum = None
    actual_scored_entries = 0
    if "morgan" in requested and any(0 < counts["positive"] < full_unique_count for counts in class_support.values()):
        print(f"Starting exact global Morgan kernel pass: N={full_unique_count}, unordered off-diagonal pairs={_pair_count(full_unique_count):,}.")
        global_sum, global_scored = _global_kernel_sum(smiles, params, zero_fingerprints, args.tanimoto_block_size, args.tanimoto_tile_size)
        actual_scored_entries += global_scored
        print(f"Finished global Morgan kernel pass ({global_scored:,} scored block entries).")

    records: list[dict[str, Any]] = []
    for representation, vectors in representations.items():
        for class_index in selected_class_indices:
            class_name = FLAT_CLASSES[class_index]
            if representation == "morgan":
                indices = np.flatnonzero(full_class_vectors[:, class_index] == 1)
                print(f"Starting Morgan class metrics for {class_name}.")
                metrics = _morgan_stats(vectors, indices, args.max_pairs, args.seed)
                positive_count, negative_count = len(indices), full_unique_count - len(indices)
                negative_indices = np.setdiff1d(np.arange(full_unique_count, dtype=np.int64), indices, assume_unique=True)
                positive_rows, positive_nn, scored = _within_kernel_rows(smiles, indices, params, zero_fingerprints, args.tanimoto_block_size, args.tanimoto_tile_size) if positive_count else (np.empty(0), np.empty(0), 0)
                actual_scored_entries += scored
                cross_rows = np.zeros(positive_count, dtype=np.float64)
                negative_nn = np.full(positive_count, -np.inf, dtype=np.float32)
                for left, right in _iter_similarity_blocks(indices, negative_indices, args.tanimoto_block_size):
                    scores = _similarity_block(smiles, left, right, params, args.tanimoto_block_size, args.tanimoto_tile_size, zero_fingerprints)
                    offsets = np.searchsorted(indices, left)
                    cross_rows[offsets] += np.sum(scores, axis=1, dtype=np.float64)
                    negative_nn[offsets] = np.maximum(negative_nn[offsets], np.max(scores, axis=1))
                    actual_scored_entries += scores.size
                    del scores
                cross_sum = math.fsum(float(value) for value in cross_rows)
                positive_sum = float(np.sum(positive_rows, dtype=np.float64))
                if positive_count and negative_count:
                    if negative_count >= positive_count:
                        negative_sum = float(global_sum - positive_sum - 2.0 * cross_sum)
                    else:
                        negative_sum, scored = _negative_within_sum(smiles, negative_indices, params, zero_fingerprints, args.tanimoto_block_size, args.tanimoto_tile_size)
                        actual_scored_entries += scored
                else:
                    negative_sum = 0.0
                metrics.update(_morgan_separation_metrics(
                    positive_count, negative_count, positive_rows, positive_nn, negative_nn,
                    cross_rows, positive_sum, negative_sum, cross_sum, full_unique_count,
                    class_name, corrections,
                ))
                print(f"Finished Morgan class metrics for {class_name} ({positive_count} positive, {negative_count} negative).")
                pairwise_metric = "tanimoto_distance"
            else:
                indices = np.flatnonzero(selected_class_vectors[:, class_index] == 1)
                metrics = _chemberta_stats(vectors, indices, args.max_pairs, args.seed)
                metrics.update(dict.fromkeys(NEW_MORGAN_FIELDS))
                pairwise_metric = "cosine_distance"
            records.append({"representation": representation, "class_name": class_name,
                            "pairwise_metric": pairwise_metric, **metrics})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_frame = pl.DataFrame(records)
    if records and "morgan" not in requested:
        integer_fields = {"n_positive_molecules", "n_negative_molecules", "n_positive_molecules_with_nn_separation"}
        output_frame = output_frame.with_columns([
            pl.col(name).cast(pl.Int64 if name in integer_fields else pl.Float64)
            for name in NEW_MORGAN_FIELDS
        ])
    output_frame.write_csv(args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata = {
        "input": str(args.input),
        "output_csv": str(args.output),
        "arguments": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "input_rows": input_rows,
        "unique_molecules": full_unique_count,
        "selected_classes": selected_class_names,
        "selected_molecules": len(selected_union_rows),
        "fingerprinted_molecules": full_unique_count if "morgan" in requested else 0,
        "embedded_molecules": len(selected_union_rows) if "chemberta-v3" in requested else 0,
        "selection": (
            "Without --classes, selected_molecules is all unique input molecules, including molecules with no positive class membership; with --classes, it is the union of selected-class positive molecules. This bookkeeping is not the Morgan comparison universe; Morgan P/Q always partition all unique input molecules."
        ),
        "representation_populations": {
            "morgan": {"molecules": full_unique_count if "morgan" in requested else 0, "universe": "all unique input molecules; per class P is membership=1 and Q is its full complement, including other-class positives", "per_class_support": class_support if "morgan" in requested else {}, "exact_pair_enumeration": True, "native_score_dtype": "float32", "reduction_dtype": "float64", "backend": "parallel_rdkit.cross_similarity", "fingerprint_parameters": {"fp_type": "morgan", "fpSize": args.morgan_bits}, "kernel": "binary Morgan Tanimoto; valid zero/zero scores corrected from native 0 to 1 to preserve dispersion convention", "estimator": "biased empirical V-statistic MMD² including self-kernel terms; report its square root separately", "silhouette": "positive-only sample silhouette; singleton positive coefficient 0 when partition has >=3 samples; null for absent group or two singleton groups", "nearest_neighbor": "strict positive win iff d_pos < d_neg; ties are not wins; margin=(d_neg-d_pos)/max(d_neg,d_pos), double-zero maps to 0", "block_size": args.tanimoto_block_size, "tile_size": args.tanimoto_tile_size, "scored_block_entries": actual_scored_entries, "mmd2_negative_corrections": corrections, "mmd2_negative_tolerance": "tau=2*eps_float32 + 8*eps_float64*max(1,N)*max(1,abs(A)+abs(B)+2*abs(C)); only raw values in [-tau,0) are corrected to zero; more-negative values raise."},
            "chemberta-v3": {
                "molecules": len(selected_union_rows) if "chemberta-v3" in requested else 0,
                "universe": (
                    "all unique input molecules, including molecules with no positive class membership"
                    if supplied_classes is None
                    else "union of selected-class positive molecules"
                ),
            }
        },
        "quadratic_cost": {"global_unordered_off_diagonal_pairs": _pair_count(full_unique_count) if global_sum is not None else 0, "note": "Exact enumeration remains O(N²); external blocks bound returned dense memory, and each native block regenerates fingerprints from SMILES. --max-pairs, --seed, and --classes do not sample/cap new Morgan metrics."},
        "class_vector_column": "universal_all_classes",
        "class_vector_labels": list(FLAT_CLASSES),
        "metrics": {
            "primary": "within-class unordered pairwise distance",
            "morgan": "Tanimoto distance = 1 - Tanimoto similarity on Morgan bit vectors; centroid is the bitwise majority vector",
            "chemberta-v3": "cosine distance = 1 - cosine similarity after L2 normalization; zero-norm vectors are excluded from pair and centroid calculations",
            "morgan_similarity_lower_tail": "p10_pairwise_similarity",
            "distance_upper_tail": "p90_pairwise_distance",
            "centroid": "mean distance to the representation-specific class centroid",
            "nearest_neighbor": "For each usable molecule, distance to its closest other usable molecule; summary fields are exact because all unordered pairs are exhaustively processed in bounded batches.",
            "small_classes": "Legacy within-class metrics are null for fewer than two usable molecules. New NN metrics are null unless P>=2 and Q>=1; positive-only silhouette is null for absent groups or P=Q=1 and uses zero for singleton clusters otherwise; biased MMD fields are null only for absent groups.",
            "morgan_separation": {"nn_positive_win_fraction": "mean(d_pos < d_neg); strict ties are not wins", "nn_normalized_margin": "(d_neg-d_pos)/max(d_neg,d_pos), with double-zero denominator contributing zero", "silhouette_positive_mean": "mean positive binary silhouette using Tanimoto distance", "mmd2_biased_tanimoto": "S_PP/|P|² + S_QQ/|Q|² - 2*S_PQ/(|P||Q|), ordered within sums include diagonals", "mmd_biased_tanimoto": "sqrt of the nonnegative biased MMD²", "sampling": "No sampling; float32 native scores reduced in float64."},
            "comparability": "Absolute metrics are representation-specific and are not directly comparable across Morgan and ChemBERTa-v3.",
        },
        "pair_sampling": {
            "max_pairs_per_class": args.max_pairs,
            "seed": args.seed,
            "without_replacement": True,
            "note": "This sampling applies only to legacy pairwise-distribution summaries. Legacy within-class nearest-neighbor metrics and all new Morgan separation/MMD/silhouette metrics are exhaustive and unaffected by max_pairs_per_class; n_pairs_total reports the legacy full within-class pair count.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {args.output} ({len(records)} class/representation rows) and {metadata_path}.")


if __name__ == "__main__":
    main()
