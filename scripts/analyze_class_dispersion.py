#!/usr/bin/env python
"""Quantify within-class molecular dispersion from a prepared base dataset.

The primary quantities are within-class pairwise distances.  Morgan uses
Tanimoto distance (1 - Tanimoto similarity); ChemBERTa-v3 uses cosine
distance after L2-normalizing non-zero embeddings.  Values from different
representations are not on a common scale and must not be compared as if they
were calibrated measurements.

Nearest-neighbor distances are also reported for each class.  For every usable
molecule, the distance to its closest other molecule is computed by exhaustive
batched pair processing (without materializing a full pairwise matrix).  These
nearest-neighbor metrics are exact and are not affected by --max-pairs;
--max-pairs controls only the sampled pairwise-distribution summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import polars as pl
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute within-drug-class molecular dispersion. Pairwise Tanimoto "
            "distance is used for Morgan fingerprints; pairwise cosine distance "
            "is used for L2-normalized ChemBERTa-v3 embeddings. Exact within-class "
            "nearest-neighbor distances are summarized separately; metrics from the "
            "two representations are not directly comparable."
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

    unique, input_rows = _load_unique_molecules(args.input)
    smiles = unique["smiles"]
    class_vectors = np.asarray(unique["universal_all_classes"].to_list(), dtype=np.int8)
    if class_vectors.shape != (unique.height, len(FLAT_CLASSES)):
        raise ValueError(
            f"Internal class-vector shape mismatch after input validation: expected "
            f"({unique.height}, {len(FLAT_CLASSES)}) using FLAT_CLASSES, got "
            f"{class_vectors.shape}."
        )

    representations: dict[str, np.ndarray] = {}
    requested = ("morgan", "chemberta-v3") if args.representation == "both" else (args.representation,)
    if "morgan" in requested:
        _validate_morgan_smiles(unique)
        params = FingerprintParams(fp_type="morgan", fpSize=args.morgan_bits)
        fingerprint_series = get_fingerprint_polars(smiles, params)
        representations["morgan"] = np.asarray(fingerprint_series.to_list(), dtype=np.int8)
        if representations["morgan"].shape != (unique.height, args.morgan_bits):
            raise ValueError(
                f"Morgan representation shape mismatch: expected ({unique.height}, "
                f"{args.morgan_bits}), got {representations['morgan'].shape}."
            )
    if "chemberta-v3" in requested:
        embedding_series = get_embedding_polars(
            smiles,
            model_name="chemberta-v3",
            cache_dir=str(args.embedding_cache_dir) if args.embedding_cache_dir else None,
            batch_size=args.batch_size,
            device=args.device,
        )
        representations["chemberta-v3"] = np.asarray(embedding_series.to_list(), dtype=np.float32)
        if representations["chemberta-v3"].shape != (unique.height, 384):
            raise ValueError(
                f"ChemBERTa-v3 representation shape mismatch: expected ({unique.height}, 384), "
                f"got {representations['chemberta-v3'].shape}."
            )

    records: list[dict[str, Any]] = []
    for representation, vectors in representations.items():
        for class_index, class_name in enumerate(FLAT_CLASSES):
            indices = np.flatnonzero(class_vectors[:, class_index] == 1)
            if representation == "morgan":
                metrics = _morgan_stats(vectors, indices, args.max_pairs, args.seed)
                pairwise_metric = "tanimoto_distance"
            else:
                metrics = _chemberta_stats(vectors, indices, args.max_pairs, args.seed)
                pairwise_metric = "cosine_distance"
            records.append(
                {
                    "representation": representation,
                    "class_name": class_name,
                    "pairwise_metric": pairwise_metric,
                    **metrics,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(records).write_csv(args.output)
    metadata_path = args.output.with_suffix(".json")
    metadata = {
        "input": str(args.input),
        "output_csv": str(args.output),
        "arguments": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "input_rows": input_rows,
        "unique_molecules": unique.height,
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
            "small_classes": "For fewer than two usable molecules, distance, pairwise, and nearest-neighbor metrics are null rather than zero.",
            "comparability": "Absolute metrics are representation-specific and are not directly comparable across Morgan and ChemBERTa-v3.",
        },
        "pair_sampling": {
            "max_pairs_per_class": args.max_pairs,
            "seed": args.seed,
            "without_replacement": True,
            "note": "Classes with more than max_pairs_per_class use deterministic uniform sampling of unordered pairs for pairwise-distribution summaries only; nearest-neighbor metrics always exhaustively evaluate all unordered pairs and are unaffected by max_pairs_per_class. n_pairs_total reports the full pair count.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {args.output} ({len(records)} class/representation rows) and {metadata_path}.")


if __name__ == "__main__":
    main()
