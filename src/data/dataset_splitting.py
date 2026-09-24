import polars as pl
import numpy as np
import random
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Optional, List, Dict

from .logging_utils import log_call, log_function

from rdkit import Chem
import bblean

from .mol_annotation import FLAT_CLASSES
from .split_manifest import (
    SCHEMA as BITBIRCH_SPLIT_SCHEMA, FALLBACK_CONTRACT, ORDERING_CONTRACT,
    assignment_digest, class_order_digest, publish as publish_split_manifest,
)
from .cv_split_manifest import (
    CVExclusionAudit,
    CVSplitManifest,
    CVSplitResult,
    load_cv_exclusion_keys,
    split_by_list_exclude_cv,
    validate_cv_split_manifest,
    write_cv_split_manifest,
)


MOLECULE_KEY = "base_inchikey"

# =============================================================================
# BitBirch stratified splitting helpers
# =============================================================================


_VALID_BITBIRCH_FP_KINDS = {"rdkit", "ecfp4", "ecfp6", "topological", "ap"}


def _group_primary_class(annotations) -> Optional[int]:
    """
    Determine the primary class index for a group of spectra.

    ORs all class vectors in the group (a molecule belongs to a class if
    any spectrum is positive for it), then returns the first positive bit
    index in FLAT_CLASSES order, or None if no bit is positive.

    A molecule belonging to 2+ classes is assigned to the first one in
    bit order (deterministic, reproducible).
    """
    group_bits = None
    for ann in annotations:
        if ann is None:
            continue
        arr = np.array(ann, dtype=np.float32)
        if group_bits is None:
            group_bits = np.zeros_like(arr)
        group_bits = np.maximum(group_bits, arr)
    if group_bits is None:
        return None  # all annotations were None
    positive_indices = np.where(group_bits > 0.5)[0]
    if len(positive_indices) == 0:
        return None
    return int(positive_indices[0])


def _ordered_cluster_indices(cluster_inverse: np.ndarray, cluster_weights: np.ndarray, total_weight: int, random_seed: int) -> list[int]:
    """Return the shared primary-class-v2 large-first, seeded-small order."""
    large = [ci for ci, weight in enumerate(cluster_weights) if 100 * int(weight) > 3 * total_weight]
    small = [ci for ci, weight in enumerate(cluster_weights) if 100 * int(weight) <= 3 * total_weight]
    large.sort(key=lambda ci: (-int(cluster_weights[ci]), ci))
    rng = np.random.default_rng(random_seed % (2**64))
    small = rng.permutation(np.asarray(small, dtype=np.int64)).tolist() if small else []
    return large + small


def _assign_clusters_to_splits(
    cluster_ids: np.ndarray,
    item_weights: np.ndarray,
    test_fraction: float,
    validate_fraction: float,
    *,
    random_seed: Optional[int] = 0,
    ordering_contract: str = "primary-class-v2",
) -> np.ndarray:
    """Assign indivisible clusters under the primary-class-v2 contract."""
    if ordering_contract != "primary-class-v2":
        raise ValueError(
            f"Unsupported BitBirch cluster ordering contract {ordering_contract!r}; "
            "only 'primary-class-v2' is supported."
        )
    if random_seed is None:
        raise ValueError("primary-class-v2 cluster ordering requires a local random seed.")
    M = len(cluster_ids)
    if len(item_weights) != M:
        raise ValueError(
            f"Cluster allocation requires one weight per item: got {len(item_weights)} "
            f"weights for {M} cluster IDs."
        )
    has_val = validate_fraction > 0
    _, cluster_inverse = np.unique(cluster_ids, return_inverse=True)
    cluster_weights = np.bincount(cluster_inverse, weights=item_weights)
    # Exactly 3% remains in the seeded-small group.
    total_weight = int(item_weights.sum())
    sorted_order = _ordered_cluster_indices(cluster_inverse, cluster_weights, total_weight, random_seed)
    total_weight = item_weights.sum()
    targets = np.array([
        total_weight * (1.0 - test_fraction - validate_fraction),
        total_weight * validate_fraction,
        total_weight * test_fraction,
    ])
    counts = np.zeros(3)
    assignment = np.zeros(M, dtype=np.int32)
    for ci in sorted_order:
        item_mask = cluster_inverse == ci
        cluster_size = item_weights[item_mask].sum()
        deficits = targets - counts
        if not has_val:
            deficits[1] = -np.inf
        best = int(np.argmax(deficits))
        assignment[item_mask] = best
        counts[best] += cluster_size
    return assignment


def _multilabel_overflow_cost(
    sid: int, label_histogram: np.ndarray, committed: np.ndarray,
    label_totals: np.ndarray, label_targets: np.ndarray,
) -> float:
    positive = label_histogram > 0
    if not positive.any():
        return 0.0
    before = np.maximum(0.0, committed[sid, positive] - label_targets[sid, positive])
    after = np.maximum(0.0, committed[sid, positive] + label_histogram[positive] - label_targets[sid, positive])
    return float(np.sum((after - before) / label_totals[positive]))


def _assign_multilabel_clusters_to_splits(
    cluster_ids: np.ndarray, labels: np.ndarray, fractions: np.ndarray,
    committed: np.ndarray, label_totals: np.ndarray, random_seed: int,
) -> np.ndarray:
    """Greedily place whole clusters by global normalized label overflow."""
    count = len(cluster_ids)
    if labels.ndim != 2 or labels.shape[0] != count:
        raise ValueError(f"Expected one multilabel row per cluster item; ids={cluster_ids.shape}, labels={labels.shape}.")
    active = [sid for sid, fraction in enumerate(fractions) if fraction > 0]
    if not active:
        raise ValueError(f"No enabled split for fractions={fractions.tolist()}.")
    inverse = np.unique(cluster_ids, return_inverse=True)[1]
    cluster_sizes = np.bincount(inverse)
    order = _ordered_cluster_indices(inverse, cluster_sizes, count, random_seed)
    targets = fractions[:, None] * label_totals[None, :]
    local_counts = np.zeros(3, dtype=np.int64)
    stratum_targets = count * fractions
    assignment = np.empty(count, dtype=np.int32)
    trial = committed.copy()
    for cluster_index in order:
        mask = inverse == cluster_index
        members = np.flatnonzero(mask)
        size = len(members)
        histogram = labels[members].sum(axis=0, dtype=np.int64)
        best = min(active, key=lambda sid: (
            _multilabel_overflow_cost(sid, histogram, trial, label_totals, targets),
            -(stratum_targets[sid] - local_counts[sid]), sid,
        ))
        assignment[mask] = best
        local_counts[best] += size
        trial[best] += histogram
    return assignment


def _random_assign(
    M: int,
    test_fraction: float,
    validate_fraction: float,
    rnd: random.Random,
) -> np.ndarray:
    """
    Randomly assign M molecules to splits proportional to fractions.
    Used when M <= 2 (Butina not meaningful).
    """
    has_val = validate_fraction > 0
    train_thresh = 1.0 - test_fraction - validate_fraction
    val_thresh = train_thresh + validate_fraction if has_val else 1.0

    assignment = np.zeros(M, dtype=np.int32)
    for i in range(M):
        r = rnd.random()
        if r < train_thresh:
            assignment[i] = 0  # train
        elif has_val and r < val_thresh:
            assignment[i] = 1  # val
        else:
            assignment[i] = 2  # test
    return assignment


def _validate_bitbirch_params(
    threshold: float,
    fp_kind: str,
    fp_size: int,
    branching_factor: int,
    tolerance: float,
) -> None:
    """Validate bitbirch splitting parameters, raising verbose errors on failure."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"bitbirch_threshold must be in [0, 1], got {threshold}. "
            f"(Jaccard-Tanimoto similarity threshold; 0.3 is recommended for ECFP4.)"
        )
    if fp_kind not in _VALID_BITBIRCH_FP_KINDS:
        raise ValueError(
            f"bitbirch_fp_kind must be one of {sorted(_VALID_BITBIRCH_FP_KINDS)}, "
            f"got {fp_kind!r}. (bblean fps_from_smiles constraint.)"
        )
    if fp_size <= 0:
        raise ValueError(
            f"bitbirch_fp_size must be a positive integer, got {fp_size}."
        )
    if branching_factor <= 0:
        raise ValueError(
            f"bitbirch_branching_factor must be a positive integer, "
            f"got {branching_factor}."
        )
    if not (0.0 <= tolerance <= 1.0):
        raise ValueError(
            f"bitbirch_tolerance must be in [0, 1], got {tolerance}. "
            f"(Slack for the tolerance-diameter merge criterion.)"
        )


def _safe_concat(pieces: list) -> pl.DataFrame:
    """Concatenate non-empty DataFrames, returning empty DataFrame if all empty."""
    non_empty = [p for p in pieces if p is not None and p.height > 0]
    return pl.concat(non_empty) if non_empty else pl.DataFrame()


def _validate_split_fractions(
    test_fraction: float,
    validate_fraction: float,
) -> float:
    """Validate split fractions and return the residual train fraction."""
    for name, fraction in (
        ("test_fraction", test_fraction),
        ("validate_fraction", validate_fraction),
    ):
        if not isinstance(fraction, Real) or not math.isfinite(fraction) or fraction < 0:
            raise ValueError(
                f"{name} must be a finite non-negative number, got {fraction!r}."
            )

    train_fraction = 1.0 - float(test_fraction) - float(validate_fraction)
    if not math.isfinite(train_fraction) or train_fraction < 0:
        raise ValueError(
            f"Train fraction must be non-negative after subtracting requested "
            f"fractions: 1 - test_fraction({test_fraction}) - "
            f"validate_fraction({validate_fraction}) = {train_fraction}."
        )
    return train_fraction


def _positive_group_quotas(M: int, test_fraction: float, validate_fraction: float) -> np.ndarray:
    train_fraction = _validate_split_fractions(test_fraction, validate_fraction)
    if M < 0:
        raise ValueError(f"Positive stratum group count must be non-negative, got {M}.")
    fractions = np.array([train_fraction, float(validate_fraction), float(test_fraction)], dtype=float)
    active = [sid for sid, fraction in enumerate(fractions) if fraction > 0]
    quotas = np.zeros(3, dtype=np.int64)
    priority = (2, 0, 1)
    for sid in priority:
        if sid in active and int(quotas.sum()) < M:
            quotas[sid] += 1
    target_counts = M * fractions
    priority_rank = {sid: rank for rank, sid in enumerate(priority)}
    while int(quotas.sum()) < M:
        best_sid = max(active, key=lambda sid: (target_counts[sid] - quotas[sid], -priority_rank[sid]))
        quotas[best_sid] += 1
    return quotas


def _assign_multilabel_fallback(
    labels: np.ndarray, test_fraction: float, validate_fraction: float,
    committed: np.ndarray, label_totals: np.ndarray, random_seed: int,
) -> np.ndarray:
    """Assign molecules in seeded order while honoring reserved integer quotas."""
    count = len(labels)
    quotas = _positive_group_quotas(count, test_fraction, validate_fraction)
    fractions = np.array([1.0-test_fraction-validate_fraction, validate_fraction, test_fraction])
    targets = fractions[:, None] * label_totals[None, :]
    trial = committed.copy()
    remaining = quotas.copy()
    assignment = np.empty(count, dtype=np.int32)
    order = np.random.default_rng(random_seed % (2**64)).permutation(count)
    for molecule in order:
        eligible = np.flatnonzero(remaining > 0).tolist()
        sid = min(eligible, key=lambda fold: (
            _multilabel_overflow_cost(fold, labels[molecule].astype(np.int64), trial, label_totals, targets),
            -remaining[fold], fold,
        ))
        assignment[molecule] = sid
        remaining[sid] -= 1
        trial[sid] += labels[molecule]
    return assignment


def _allocate_positive_groups(
    M: int,
    test_fraction: float,
    validate_fraction: float,
    rnd: random.Random,
) -> np.ndarray:
    """Allocate positive primary-class molecule groups to split quotas.

    Every active split receives one group before target-proportional seats are
    allocated. Scarce strata use the explicit priority test, train, validation.
    The resulting split labels are shuffled across groups with the supplied
    class-specific RNG, preserving both deterministic randomness and quotas.
    """
    quotas = _positive_group_quotas(M, test_fraction, validate_fraction)

    split_labels = [sid for sid, quota in enumerate(quotas) for _ in range(int(quota))]
    rnd.shuffle(split_labels)
    assignment = np.empty(M, dtype=np.int32)
    group_order = list(range(M))
    rnd.shuffle(group_order)
    for group_index, sid in zip(group_order, split_labels):
        assignment[group_index] = sid
    return assignment


@dataclass(frozen=True)
class BitBirchSplitSinkResult:
    """Paths and counts produced by the global BitBirch split sink."""

    train_base_path: Path
    validation_base_path: Path
    test_base_path: Path
    train_spectrum_rows: int
    validation_spectrum_rows: int
    test_spectrum_rows: int
    train_molecule_count: int
    validation_molecule_count: int
    test_molecule_count: int
    source_spectrum_rows: int
    source_molecule_count: int

    @property
    def val_base_path(self) -> Path:
        return self.validation_base_path

    @property
    def validation_path(self) -> Path:
        return self.validation_base_path

    @property
    def val_path(self) -> Path:
        return self.validation_base_path

    @property
    def validation_base_parquet(self) -> Path:
        return self.validation_base_path

    @property
    def train_base_parquet(self) -> Path:
        return self.train_base_path

    @property
    def val_base_parquet(self) -> Path:
        return self.validation_base_path

    @property
    def test_base_parquet(self) -> Path:
        return self.test_base_path

    @property
    def train_rows(self) -> int:
        return self.train_spectrum_rows

    @property
    def val_rows(self) -> int:
        return self.validation_spectrum_rows

    @property
    def test_rows(self) -> int:
        return self.test_spectrum_rows

    @property
    def val_spectrum_rows(self) -> int:
        return self.validation_spectrum_rows

    @property
    def val_molecule_count(self) -> int:
        return self.validation_molecule_count


def _validate_cluster_partition(clusters, molecule_count: int) -> list[list[int]]:
    """Validate BitBirch's returned clusters as an exact index partition."""
    seen: set[int] = set()
    validated: list[list[int]] = []
    for cluster_index, cluster in enumerate(clusters):
        values = list(cluster)
        clean: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(
                    f"BitBirch cluster {cluster_index} contains non-integer index "
                    f"{value!r}; expected integer indices in [0, {molecule_count})."
                )
            value = int(value)
            if value < 0 or value >= molecule_count:
                raise ValueError(
                    f"BitBirch cluster {cluster_index} contains out-of-range index "
                    f"{value}; expected [0, {molecule_count}) from {molecule_count} molecules."
                )
            if value in seen:
                raise ValueError(
                    f"BitBirch clusters contain duplicate molecule index {value}; "
                    f"cluster {cluster_index} is corrupt."
                )
            seen.add(value)
            clean.append(value)
        validated.append(clean)
    expected = set(range(molecule_count))
    if seen != expected:
        raise ValueError(
            f"BitBirch clusters do not form an exact partition: covered={sorted(seen)}, "
            f"expected={sorted(expected)}."
        )
    return validated


def _is_harmless_directory_structure(
    path: Path,
    *,
    allowed_files: set[str] | None = None,
) -> bool:
    """Return whether ``path`` has no files that publication could overwrite.

    The run-directory manager can leave an empty split directory and empty
    target subdirectories behind. Only those empty scaffolding directories are
    harmless: a nested cache file (even one with an allowed basename) is
    rejected because publication must never overwrite stale target artifacts.
    Symlinks and every other file are treated as cache artifacts.
    """
    if not path.is_dir() or path.is_symlink():
        return False
    allowed = set() if allowed_files is None else allowed_files
    for entry in path.iterdir():
        if entry.is_symlink():
            return False
        if entry.is_dir():
            # Allowed published files apply only at the target root. Nested
            # directories may be retained as empty engine scaffolding, but no
            # nested directory may contain a cache artifact.
            if not _is_harmless_directory_structure(entry, allowed_files=set()):
                return False
        elif entry.is_file():
            if entry.name not in allowed or entry.parent != path:
                return False
        else:
            return False
    return True


def _empty_or_invalid_annotation_error(controls: pl.DataFrame, positive_column: str) -> None:
    if controls.height == 0:
        raise ValueError(
            f"No molecules were projected from the source; positive column={positive_column!r}, "
            f"control schema={controls.schema}."
        )


def _stable_subset_seed(random_seed: int, subset_key: object) -> int:
    """Derive a process-independent seed for one molecule stratum."""
    import hashlib
    digest = hashlib.sha256(f"{int(random_seed)}\\0{str(subset_key)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _bitbirch_subset_assignment(
    keys: list,
    smiles: list[str],
    random_seed: int,
    subset_key: object,
    test_fraction: float,
    validate_fraction: float,
    threshold: float,
    fp_kind: str,
    fp_size: int,
    branching_factor: int,
    tolerance: float,
    *,
    positive: bool,
    labels: Optional[np.ndarray] = None,
    committed: Optional[np.ndarray] = None,
    label_totals: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Cluster one stratum by molecule and apply the positive-only quality gate."""
    molecule_count = len(keys)
    if molecule_count == 0:
        raise ValueError(f"Cannot split empty BitBirch stratum {subset_key!r}.")
    local_seed = _stable_subset_seed(random_seed, subset_key)
    # Every stratum is clustered, including tiny negative strata. This keeps
    # BitBirch failures visible and preserves the whole-cluster contract.
    fps = bblean.fps_from_smiles(smiles, kind=fp_kind, n_features=fp_size, pack=True)
    expected_shape = (molecule_count, (fp_size + 7) // 8)
    if not isinstance(fps, np.ndarray) or fps.shape != expected_shape or fps.dtype != np.uint8:
        raise ValueError(f"BitBirch fingerprint output for stratum {subset_key!r} is invalid: type={type(fps).__name__}, shape={getattr(fps, 'shape', None)}, dtype={getattr(fps, 'dtype', None)}, expected_shape={expected_shape}, expected_dtype=uint8.")
    tree = bblean.BitBirch(threshold=threshold, branching_factor=branching_factor, merge_criterion="tolerance-diameter", tolerance=tolerance)
    tree.fit(fps, input_is_packed=True, n_features=fp_size)
    clusters = _validate_cluster_partition(tree.get_cluster_mol_ids(sort=True), molecule_count)
    cluster_ids = np.empty(molecule_count, dtype=np.int32)
    for cid, indices in enumerate(clusters):
        cluster_ids[indices] = cid
    molecule_weights = np.ones(molecule_count, dtype=np.int64)
    fractions = np.array([1.0-test_fraction-validate_fraction, validate_fraction, test_fraction])
    if labels is None:
        # OOD uses the unchanged primary-class-v2 size-only negative allocator.
        assignment = _assign_clusters_to_splits(
            cluster_ids, molecule_weights, test_fraction, validate_fraction,
            random_seed=local_seed, ordering_contract="primary-class-v2",
        )
    else:
        assignment = _assign_multilabel_clusters_to_splits(
            cluster_ids, labels, fractions, committed, label_totals, local_seed,
        )
    fractions = np.array([1.0 - test_fraction - validate_fraction, validate_fraction, test_fraction])
    actual = np.bincount(assignment, minlength=3).astype(int)
    errors = {}
    for fold, fraction in enumerate(fractions):
        target = molecule_count * fraction
        if target > 0:
            errors[str(fold)] = abs(int(actual[fold]) - target) / target
    bitbirch_counts = actual.tolist()
    fallback = bool(positive and any(error > 0.50 for error in errors.values()))
    if fallback:
        if labels is None:
            assignment = _allocate_positive_groups(molecule_count, test_fraction, validate_fraction, random.Random(local_seed))
            outcome = "random_fallback_gt_50_percent"
        else:
            assignment = _assign_multilabel_fallback(
                labels, test_fraction, validate_fraction, committed, label_totals, local_seed,
            )
            outcome = "label_aware_fallback_gt_50_percent"
    else:
        outcome = "bitbirch"
    final_counts = np.bincount(assignment, minlength=3).astype(int).tolist()
    cluster_sizes = np.asarray([len(cluster) for cluster in clusters], dtype=np.int64)
    large_mask = (100 * cluster_sizes) > (3 * molecule_count)
    return assignment, {
        "outcome": outcome,
        "molecule_count": molecule_count,
        "cluster_count": len(clusters),
        "fold_counts": final_counts,
        "bitbirch_fold_counts": bitbirch_counts,
        "fold_relative_errors": errors,
        "local_seed": local_seed,
        "large_cluster_count": int(large_mask.sum()),
        "small_cluster_count": int((~large_mask).sum()),
        "large_cluster_molecules": int(cluster_sizes[large_mask].sum()),
        "small_cluster_molecules": int(cluster_sizes[~large_mask].sum()),
    }


def _primary_class_bitbirch_assignment(
    controls: pl.DataFrame, labels: np.ndarray, test_fraction: float, validate_fraction: float, random_seed: int,
    bitbirch_threshold: float, bitbirch_fp_kind: str, bitbirch_fp_size: int,
    bitbirch_branching_factor: int, bitbirch_tolerance: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Split each primary-positive class and the negative stratum independently."""
    assignments = np.empty(controls.height, dtype=np.int32)
    outcomes: dict[str, object] = {}
    label_totals = labels.sum(axis=0, dtype=np.int64)
    committed = np.zeros((3, labels.shape[1]), dtype=np.int64)
    for subset in sorted(controls["primary_class"].unique().to_list(), key=lambda value: (-1 if value is None else int(value))):
        mask = controls["primary_class"].is_null() if subset is None else (controls["primary_class"] == subset)
        indices = np.flatnonzero(mask.to_numpy())
        keys = controls[indices][MOLECULE_KEY].to_list()
        smiles = controls[indices]["representative_smiles"].to_list()
        result, outcome = _bitbirch_subset_assignment(
            keys, smiles, random_seed, "negative" if subset is None else f"class:{int(subset)}",
            test_fraction, validate_fraction, bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
            bitbirch_branching_factor, bitbirch_tolerance, positive=subset is not None,
            labels=labels[indices], committed=committed.copy(), label_totals=label_totals,
        )
        assignments[indices] = result
        for sid in range(3):
            committed[sid] += labels[indices[result == sid]].sum(axis=0, dtype=np.int64)
        outcomes["negative" if subset is None else str(int(subset))] = outcome
    return assignments, outcomes


@log_function
def split_by_bitbirch_stratified(
    base_dataset_path: Path,
    split_dir: Path,
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = "universal_all_classes",
    random_seed: int = 42,
    bitbirch_threshold: float = 0.3,
    bitbirch_fp_kind: str = "ecfp4",
    bitbirch_fp_size: int = 2048,
    bitbirch_branching_factor: int = 50,
    bitbirch_tolerance: float = 0.8,
) -> BitBirchSplitSinkResult:
    """Create the active primary-class, molecule-weighted BitBirch split sinks."""
    base_dataset_path = Path(base_dataset_path)
    split_dir = Path(split_dir)
    if not base_dataset_path.is_file():
        raise FileNotFoundError(f"BitBirch source parquet does not exist: {base_dataset_path}")
    _validate_split_fractions(test_fraction, validate_fraction)
    _validate_bitbirch_params(
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance,
    )

    source = pl.scan_parquet(base_dataset_path)
    source_schema = source.collect_schema()
    required = {MOLECULE_KEY, positive_column, "smiles"}
    missing = sorted(required - set(source_schema.names()))
    if missing:
        raise ValueError(
            f"BitBirch source {base_dataset_path} is missing columns {missing}; "
            f"schema={source_schema}."
        )
    key_nulls = source.filter(pl.col(MOLECULE_KEY).is_null()).select(MOLECULE_KEY).head(5).collect()
    if key_nulls.height:
        raise ValueError(
            f"BitBirch source has null molecule keys in {MOLECULE_KEY!r}; "
            f"sample={key_nulls.to_dicts()}, schema={source_schema}."
        )
    ann_dtype = source_schema[positive_column]
    if not isinstance(ann_dtype, pl.Array):
        raise ValueError(
            f"BitBirch class annotations must use a fixed-size array schema; "
            f"column={positive_column!r}, dtype={ann_dtype}, schema={source_schema}."
        )
    class_width = ann_dtype.shape[0]
    if class_width != len(FLAT_CLASSES):
        raise ValueError(
            f"BitBirch class annotation width must equal len(FLAT_CLASSES): "
            f"column={positive_column!r}, width={class_width}, expected={len(FLAT_CLASSES)}, "
            f"dtype={ann_dtype}."
        )

    # Array aggregation is lazy; each bit is reduced across all spectra of a
    # molecule and the single collected table is the complete control plane.
    array_exprs = []
    for bit in range(class_width):
        bit_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).max()
        ).list.get(0)
        null_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).is_null().any()
        ).list.get(0)
        min_values = pl.col(positive_column).implode().list.eval(
            pl.element().arr.get(bit).min()
        ).list.get(0)
        array_exprs.extend([
            bit_values.alias(f"_class_bit_{bit}"),
            min_values.alias(f"_class_min_{bit}"),
            null_values.alias(f"_class_null_{bit}"),
        ])
    control_lf = source.select([MOLECULE_KEY, "smiles", positive_column]).group_by(MOLECULE_KEY).agg(
        [pl.len().alias("spectrum_count"),
         pl.col("smiles").drop_nulls().sort().first().alias("representative_smiles"),
         *array_exprs]
    )
    controls = control_lf.collect()
    _empty_or_invalid_annotation_error(controls, positive_column)
    if controls[MOLECULE_KEY].n_unique() != controls.height:
        raise ValueError(
            f"Projected molecule keys are not unique: rows={controls.height}, "
            f"unique={controls[MOLECULE_KEY].n_unique()}, sample={controls.head(5).to_dicts()}."
        )
    controls = controls.sort(MOLECULE_KEY)

    bit_columns = [f"_class_bit_{i}" for i in range(class_width)]
    min_columns = [f"_class_min_{i}" for i in range(class_width)]
    null_columns = [f"_class_null_{i}" for i in range(class_width)]
    invalid_nulls = controls.filter(pl.any_horizontal([pl.col(c) for c in null_columns]))
    if invalid_nulls.height:
        raise ValueError(
            f"BitBirch class annotations contain null values; sample="
            f"{invalid_nulls.select([MOLECULE_KEY, *null_columns]).head(5).to_dicts()}, "
            f"schema={source_schema}."
        )
    if controls["representative_smiles"].null_count():
        sample = controls.filter(pl.col("representative_smiles").is_null()).head(5)
        raise ValueError(
            f"BitBirch molecules have no non-null representative SMILES; "
            f"sample={sample.to_dicts()}, schema={source_schema}."
        )
    bit_values = controls.select(bit_columns).to_numpy()
    min_values = controls.select(min_columns).to_numpy()
    if (not np.isfinite(bit_values).all() or not np.isfinite(min_values).all()
            or (min_values < 0).any() or (bit_values < 0).any() or (bit_values > 1).any()):
        raise ValueError(
            f"BitBirch class annotations contain invalid values; expected finite values "
            f"in [0, 1], sample={controls.select([MOLECULE_KEY, *bit_columns, *min_columns]).head(5).to_dicts()}."
        )
    primary = []
    for row in bit_values:
        positive = np.flatnonzero(row > 0.5)
        primary.append(int(positive[0]) if positive.size else None)
    for key, smiles in zip(controls[MOLECULE_KEY].to_list(), controls["representative_smiles"].to_list()):
        if Chem.MolFromSmiles(smiles) is None:
            raise ValueError(
                f"Invalid representative SMILES {smiles!r} for molecule {key!r}; "
                f"source={base_dataset_path}."
            )
    controls = controls.with_columns(pl.Series("primary_class", primary))

    molecule_labels = bit_values > 0.5
    assignments, subset_outcomes = _primary_class_bitbirch_assignment(
        controls, molecule_labels, test_fraction, validate_fraction, random_seed,
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance,
    )
    if np.any((assignments < 0) | (assignments > 2)):
        raise RuntimeError(f"BitBirch produced invalid split IDs: {assignments.tolist()}")
    if validate_fraction == 0 and np.any(assignments == 1):
        raise RuntimeError(f"Validation fraction is zero but assignments contain validation IDs: {assignments.tolist()}")
    if test_fraction == 0 and np.any(assignments == 2):
        raise RuntimeError(f"Test fraction is zero but assignments contain test IDs: {assignments.tolist()}")
    controls = controls.with_columns(pl.Series("split_id", assignments))
    expected = controls.select([MOLECULE_KEY, "split_id", "spectrum_count"])
    if expected[MOLECULE_KEY].n_unique() != controls.height:
        raise RuntimeError(f"Assignment relation has duplicate molecule keys: {expected.head(5).to_dicts()}")

    split_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{split_dir.name}.staging-", dir=str(split_dir.parent)))
    paths = {
        0: stage_dir / "train_base.parquet",
        1: stage_dir / "val_base.parquet",
        2: stage_dir / "test_base.parquet",
    }
    for sid in (0, 1, 2):
        selected = expected.filter(pl.col("split_id") == sid)
        if selected.height == 0:
            # Polars 1.42 cannot sink an empty lazy join containing Array
            # array columns (it panics while concatenating zero arrays). Materialize
            # the source schema explicitly; this remains a schemaful parquet
            # sink and avoids silently omitting an intentional empty split.
            empty = pl.DataFrame({
                name: pl.Series(name, [], dtype=dtype)
                for name, dtype in source_schema.items()
            })
            empty.write_parquet(paths[sid])
            continue
        output = source.join(
            selected.lazy().select([MOLECULE_KEY, "split_id"]),
            on=MOLECULE_KEY, how="inner", validate="m:1", nulls_equal=True,
            maintain_order="left",
        ).select(source_schema.names())
        output.sink_parquet(paths[sid])

    # One combined lazy output validation collection. The expected relation is
    # already in memory; no source rewrite, sorting, or merge join is involved.
    combined = pl.concat([
        pl.scan_parquet(paths[sid]).select([MOLECULE_KEY]).with_columns(pl.lit(sid).alias("output_split"))
        for sid in (0, 1, 2)
    ], how="vertical_relaxed")
    joined = combined.join(expected.lazy(), on=MOLECULE_KEY, how="left", validate="m:1", nulls_equal=True)
    metrics = joined.group_by([MOLECULE_KEY, "output_split"]).agg(
        [pl.len().alias("output_rows"), pl.col("split_id").first().alias("expected_split"),
         pl.col("spectrum_count").first().alias("expected_rows")]
    ).collect()
    if metrics.height == 0 and controls.height:
        raise RuntimeError("BitBirch sinks produced no output rows for a non-empty source.")
    output_rows = int(metrics["output_rows"].sum()) if metrics.height else 0
    unknown = metrics.filter(pl.col("expected_split").is_null()).height if metrics.height else 0
    expected_molecules = controls.height
    output_molecules = metrics.filter(pl.col("expected_split").is_not_null())[MOLECULE_KEY].n_unique() if metrics.height else 0
    duplicate_molecules = metrics.filter(pl.col("expected_split").is_not_null()).group_by(MOLECULE_KEY).len().filter(pl.col("len") > 1).height if metrics.height else 0
    mismatched = metrics.filter(
        pl.col("expected_split").is_not_null() & (pl.col("expected_split") != pl.col("output_split"))
    ).height if metrics.height else 0
    if metrics.height:
        output_counts = metrics.group_by(MOLECULE_KEY).agg(
            pl.col("output_rows").sum().alias("output_rows")
        )
        per_molecule_counts = (
            expected.select([
                MOLECULE_KEY,
                pl.col("spectrum_count").alias("expected_rows"),
            ])
            .join(output_counts, on=MOLECULE_KEY, how="left")
            .with_columns(pl.col("output_rows").fill_null(0))
        )
        count_mismatches = per_molecule_counts.filter(
            pl.col("output_rows") != pl.col("expected_rows")
        )
    else:
        count_mismatches = expected.select([
            MOLECULE_KEY,
            pl.col("spectrum_count").alias("expected_rows"),
            pl.lit(0).alias("output_rows"),
        ])
    if (output_rows != int(controls["spectrum_count"].sum()) or unknown or
            output_molecules != expected_molecules or duplicate_molecules or mismatched or
            count_mismatches.height):
        mismatch_sample = count_mismatches.head(5).to_dicts()
        raise RuntimeError(
            f"BitBirch sink validation failed: output_rows={output_rows}, "
            f"expected_rows={int(controls['spectrum_count'].sum())}, unknown={unknown}, "
            f"output_molecules={output_molecules}, expected_molecules={expected_molecules}, "
            f"duplicate_molecules={duplicate_molecules}, mismatched={mismatched}, "
            f"spectrum_count_mismatches={count_mismatches.height}, "
            f"spectrum_count_mismatch_sample={mismatch_sample}."
        )
    row_counts = [
        int(metrics.filter(pl.col("output_split") == sid)["output_rows"].sum())
        if metrics.height else 0 for sid in (0, 1, 2)
    ]
    molecule_counts = [
        int(expected.filter(pl.col("split_id") == sid).height) for sid in (0, 1, 2)
    ]
    assignment_map = {
        str(key): int(fold)
        for key, fold in zip(expected[MOLECULE_KEY].to_list(), expected["split_id"].to_list())
    }
    subset_counts: dict[str, dict[str, object]] = {}
    for subset in sorted(controls["primary_class"].unique().to_list(), key=lambda value: (-1 if value is None else int(value))):
        subset_name = "negative" if subset is None else str(int(subset))
        subset_rows = controls.filter(
            pl.col("primary_class").is_null() if subset is None else pl.col("primary_class") == subset
        )
        subset_fold_molecules = [
            int(subset_rows.filter(pl.col("split_id") == sid).height) for sid in (0, 1, 2)
        ]
        subset_fold_spectra = [
            int(subset_rows.filter(pl.col("split_id") == sid)["spectrum_count"].sum())
            for sid in (0, 1, 2)
        ]
        subset_counts[subset_name] = {
            "molecules": int(subset_rows.height),
            "spectra": int(subset_rows["spectrum_count"].sum()),
            "fold_molecules": subset_fold_molecules,
            "fold_spectra": subset_fold_spectra,
        }
    payload = {
        "schema": BITBIRCH_SPLIT_SCHEMA,
        "molecule_key": MOLECULE_KEY,
        "splitting_config": {
            "seed": int(random_seed), "test_fraction": float(test_fraction),
            "validate_fraction": float(validate_fraction),
            "bitbirch_threshold": float(bitbirch_threshold),
            "bitbirch_fp_kind": bitbirch_fp_kind, "bitbirch_fp_size": int(bitbirch_fp_size),
            "bitbirch_branching_factor": int(bitbirch_branching_factor),
            "bitbirch_tolerance": float(bitbirch_tolerance),
        },
        "flat_classes": list(FLAT_CLASSES),
        "class_order_digest": class_order_digest(list(FLAT_CLASSES)),
        "annotation_width": len(FLAT_CLASSES),
        "primary_class_rule": "OR spectra vectors per molecule; lowest positive FLAT_CLASSES index",
        "fallback_contract": FALLBACK_CONTRACT,
        "ordering_contract": ORDERING_CONTRACT,
        "subset_outcomes": subset_outcomes,
        "subset_counts": subset_counts,
        "totals": {
            "molecules": controls.height, "spectra": int(controls["spectrum_count"].sum()),
            "fold_molecules": molecule_counts, "fold_spectra": row_counts,
        },
        "assignment_digest": assignment_digest(assignment_map),
    }
    # Publication is exclusive: track only artifacts linked by this invocation
    # so a validation/fault-injection failure cannot delete another writer's
    # cache. TokenDataEngine may have created harmless empty scaffolding first.
    from .split_manifest import read_and_validate as validate_staged_manifest
    published_parquets: list[Path] = []
    manifest_published = False
    split_dir_created = False
    try:
        if split_dir.exists() and not _is_harmless_directory_structure(split_dir):
            raise FileExistsError(
                f"Refusing to publish BitBirch split {split_dir}: existing cache artifacts "
                "must be reused only after manifest validation or removed explicitly."
            )
        publish_split_manifest(payload, stage_dir)
        validate_staged_manifest(stage_dir, expected_config=payload["splitting_config"])
        (stage_dir / "split_manifest.json").unlink()
        try:
            split_dir.mkdir(parents=True, exist_ok=False)
            split_dir_created = True
        except FileExistsError:
            # The directory may be harmless scaffolding created by the data
            # engine. Recheck immediately before linking staged files so a
            # concurrent writer cannot turn it into an overwrite target.
            if not _is_harmless_directory_structure(split_dir):
                raise FileExistsError(
                    f"Concurrent writer created cache artifacts in BitBirch split {split_dir}; "
                    "refusing to overwrite them."
                )
        for sid in (0, 1, 2):
            # Hard-link then unlink, rather than os.replace: this publishes each
            # parquet without ever overwriting a file created concurrently.
            destination = split_dir / paths[sid].name
            try:
                os.link(stage_dir / paths[sid].name, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Concurrent writer created {destination}; refusing to overwrite it."
                ) from exc
            published_parquets.append(destination)
            (stage_dir / paths[sid].name).unlink()
        # Recheck the publication lock before the manifest becomes visible.
        if (
            sorted(path.name for path in split_dir.glob("*_base.parquet"))
            != ["test_base.parquet", "train_base.parquet", "val_base.parquet"]
            or (split_dir / "split_manifest.json").exists()
            or not _is_harmless_directory_structure(
                split_dir,
                allowed_files={"train_base.parquet", "val_base.parquet", "test_base.parquet"},
            )
        ):
            raise FileExistsError(
                f"BitBirch split publication changed concurrently at {split_dir}; manifest was not published."
            )
        publish_split_manifest(payload, split_dir)
        manifest_published = True
        validate_staged_manifest(split_dir, expected_config=payload["splitting_config"])
    except BaseException:
        # The manifest is published last. If its validation fails, remove only
        # the manifest and parquet links made above by this invocation.
        if manifest_published:
            try:
                (split_dir / "split_manifest.json").unlink()
            except FileNotFoundError:
                pass
        for artifact in published_parquets:
            try:
                artifact.unlink()
            except FileNotFoundError:
                pass
        if split_dir_created:
            try:
                split_dir.rmdir()
            except OSError:
                # A concurrent writer may have populated this directory; never
                # recursively remove it as part of our cleanup.
                pass
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return BitBirchSplitSinkResult(
        split_dir / "train_base.parquet", split_dir / "val_base.parquet", split_dir / "test_base.parquet", row_counts[0], row_counts[1], row_counts[2],
        molecule_counts[0], molecule_counts[1], molecule_counts[2],
        int(controls["spectrum_count"].sum()), controls.height,
    )


def _resolve_ood_pairs(
    ood_class_pairs: list,
) -> tuple[list[int], list[int], list[tuple]]:
    """
    Resolve OOD class pairs from config (class names) to class indices.

    Same-role repetition is allowed (a class may appear as A in any number of
    pairs, and likewise for B).  Cross-role membership — the same class as both
    A and B, including ``A == B`` within a single pair — is rejected.

    Args:
        ood_class_pairs: List of [trainval_class_name, test_class_name] pairs.

    Returns:
        ood_trainval_indices: sorted *unique* class indices for `a` classes.
        ood_test_indices: sorted *unique* class indices for `b` classes.
        ood_pair_specs: list of (a_idx, b_idx, a_name, b_name) tuples,
          preserving every configured pair occurrence in exact input order
          (may contain repeated entries for duplicate directed pairs).

    Raises:
        ValueError: on invalid class names, cross-role membership,
          or same-pair A == B.
    """
    ood_trainval_indices: list[int] = []
    ood_test_indices: list[int] = []
    ood_pair_specs: list[tuple] = []
    # Maps from class name to first pair index where it was seen in each role.
    seen_a: dict[str, int] = {}
    seen_b: dict[str, int] = {}

    for i, pair in enumerate(ood_class_pairs):
        if len(pair) != 2:
            raise ValueError(
                f"ood_class_pairs[{i}]: expected [trainval_class, test_class] "
                f"pair of length 2, got {pair!r} (length {len(pair)})."
            )
        a_name, b_name = pair

        for j, name in enumerate((a_name, b_name)):
            if name not in FLAT_CLASSES:
                raise ValueError(
                    f"ood_class_pairs: class name {name!r} at pair index {i} "
                    f"position {j} is not in FLAT_CLASSES "
                    f"({len(FLAT_CLASSES)} classes). "
                    f"Valid names: {FLAT_CLASSES}."
                )

        # Reject A == B in the same pair
        if a_name == b_name:
            raise ValueError(
                f"ood_class_pairs[{i}]: class {a_name!r} appears as both "
                f"trainval and test in the same pair {pair!r}. "
                f"A class cannot be in both roles."
            )

        # Reject cross-role: a_name was previously a B class
        if a_name in seen_b:
            prev_idx = seen_b[a_name]
            raise ValueError(
                f"ood_class_pairs: class {a_name!r} at pair index {i} "
                f"position 0 (A) was previously used as a B class "
                f"at pair index {prev_idx}. "
                f"A class cannot be in both roles. Current pair: {pair!r}."
            )

        # Reject cross-role: b_name was previously an A class
        if b_name in seen_a:
            prev_idx = seen_a[b_name]
            raise ValueError(
                f"ood_class_pairs: class {b_name!r} at pair index {i} "
                f"position 1 (B) was previously used as an A class "
                f"at pair index {prev_idx}. "
                f"A class cannot be in both roles. Current pair: {pair!r}."
            )

        # Track role membership (allow same-role repetition)
        if a_name not in seen_a:
            seen_a[a_name] = i
        if b_name not in seen_b:
            seen_b[b_name] = i

        a_idx = FLAT_CLASSES.index(a_name)
        b_idx = FLAT_CLASSES.index(b_name)
        ood_trainval_indices.append(a_idx)
        ood_test_indices.append(b_idx)
        ood_pair_specs.append((a_idx, b_idx, a_name, b_name))

    return sorted(set(ood_trainval_indices)), sorted(set(ood_test_indices)), ood_pair_specs


@log_function
def split_by_bitbirch_ood(
    frame: pl.DataFrame,
    test_fraction: float = 0.1,
    validate_fraction: float = 0.1,
    positive_column: str = "universal_all_classes",
    random_seed: int = 42,
    bitbirch_threshold: float = 0.3,
    bitbirch_fp_kind: str = "ecfp4",
    bitbirch_fp_size: int = 2048,
    bitbirch_branching_factor: int = 50,
    bitbirch_tolerance: float = 0.8,
    ood_class_pairs: Optional[List[List[str]]] = None,
) -> tuple[pl.DataFrame, Optional[pl.DataFrame], pl.DataFrame]:
    """
    OOD (Out-of-Distribution) split with random positive-class assignment
    and BitBirch clustering for negatives.

    Splits molecules so that entire chemical classes are held out as test
    (OOD) sets while training on the remaining classes.  Each element of
    *ood_class_pairs* is a pair ``[trainval_class, test_class]`` — molecules
    whose primary class is *trainval_class* go to train/val, while molecules
    whose primary class is *test_class* go entirely to test.

    Molecules whose primary class is *trainval_class* but also contain a
    substructure from the paired *test_class* are **reassigned** to the test
    split (multi-positive guarding).

    Remaining positive classes are assigned randomly, while the negative
    class is split with BitBirch, using the global *test_fraction* and
    *validate_fraction*.

    .. note::
       The holdout is based on each molecule's **primary class** (first
       positive bit in FLAT_CLASSES order).  A molecule whose *primary*
       class is a configured ``B`` class is guaranteed to be in test.
       A molecule whose primary class is a configured ``A`` class is
       guaranteed to be in train/validation (unless it is also positive
       for any ``B`` class — see multi-positive reassignment above).
       A molecule whose primary class is unrelated to any OOD pair is
       **not** guaranteed to be held out of train/validation even if a
       non-primary label bit is positive for a ``B`` class; it follows
       the remaining-class split (random for positives, BitBirch for
       negatives).

    Parameters
    ----------
    frame :
        Input DataFrame.  Must contain *MOLECULE_KEY*, *positive_column*, and
        ``smiles``.
    MOLECULE_KEY :
        Grouping key (defaults to ``base_inchikey``).
    test_fraction, validate_fraction :
        Target fractions for the "remaining" subset.
    positive_column :
        Column of binary class vectors (e.g. ``universal_all_classes``).
    random_seed :
        Random seed.
    bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size :
        BitBirch fingerprint parameters.
    bitbirch_branching_factor, bitbirch_tolerance :
        BitBirch tree parameters.
    ood_class_pairs :
        List of [trainval_class_name, test_class_name] pairs.  Class names
        must be in ``FLAT_CLASSES``.

    Returns
    -------
    (train_df, val_df_or_None, test_df)
    """
    # -------------------------------------------------------------------------
    # Phase A — Validation & OOD pair resolution
    # -------------------------------------------------------------------------
    required = {MOLECULE_KEY, positive_column, "smiles"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"split_by_bitbirch_ood: required molecule key(s) {missing} "
            f"missing from input. Available: {sorted(frame.columns)}"
        )
    null_keys = frame.filter(pl.col(MOLECULE_KEY).is_null()).select(MOLECULE_KEY).head(5)
    if null_keys.height:
        raise ValueError(
            f"split_by_bitbirch_ood: null molecule keys are not allowed in "
            f"{MOLECULE_KEY!r}; sample={null_keys.to_dicts()}, rows={frame.height}."
        )

    if frame.height == 0:
        if validate_fraction <= 0:
            return pl.DataFrame(), None, pl.DataFrame()
        return pl.DataFrame(), pl.DataFrame(), pl.DataFrame()

    _validate_bitbirch_params(
        bitbirch_threshold, bitbirch_fp_kind, bitbirch_fp_size,
        bitbirch_branching_factor, bitbirch_tolerance,
    )

    if ood_class_pairs is None or len(ood_class_pairs) == 0:
        raise ValueError(
            f"split_by_bitbirch_ood: ood_class_pairs must be a non-empty "
            f"list of [trainval_class, test_class] pairs, "
            f"got {ood_class_pairs!r}."
        )

    ood_trainval_indices, ood_test_indices, ood_pair_specs = (
        _resolve_ood_pairs(ood_class_pairs)
    )

    pl.set_random_seed(random_seed)
    rnd = random.Random(random_seed)

    # -------------------------------------------------------------------------
    # Phase B — Group & classify (same logic as split_by_bitbirch_stratified)
    # -------------------------------------------------------------------------
    groups_raw = list(frame.group_by(MOLECULE_KEY).__iter__())
    groups_raw.sort(key=lambda x: str(x[0]))

    # subset_key: int (class index) or None (negative)
    subsets: Dict[object, List[tuple]] = {}
    group_smiles: Dict[object, str] = {}

    for key, grp in groups_raw:
        scalar_key = key[0] if isinstance(key, tuple) else key
        primary_class = _group_primary_class(grp[positive_column])
        subsets.setdefault(primary_class, []).append((scalar_key, grp))

        # All subsets validate a representative SMILES before assignment;
        # only negatives subsequently use it to generate fingerprints.
        smiles_list = [s for s in grp["smiles"].to_list() if s is not None]
        if not smiles_list:
            raise ValueError(
                f"split_by_bitbirch_ood: group {scalar_key!r} has no "
                f"non-null SMILES. Cannot validate the split input."
            )
        group_smiles[scalar_key] = sorted(smiles_list)[0]

    print(f"[split_by_bitbirch_ood] {len(groups_raw)} groups in "
          f"{len(subsets)} subsets (classes + negatives).")

    # -------------------------------------------------------------------------
    # Phase C — Classify subsets into roles
    # -------------------------------------------------------------------------
    # C.1 — Initial role assignment
    subset_roles: Dict[object, str] = {}  # subset_key -> role string
    ood_trainval_keys: set = set(ood_trainval_indices)
    ood_test_keys: set = set(ood_test_indices)

    for subset_key in subsets:
        if subset_key is not None and subset_key in ood_test_keys:
            subset_roles[subset_key] = "ood_test"
        elif subset_key is not None and subset_key in ood_trainval_keys:
            subset_roles[subset_key] = "ood_trainval"
        else:
            subset_roles[subset_key] = "remaining"

    # C.2 — Multi-positive reassignment: if a molecule is positive for
    #       both class A (train+val) and class B (test), put the overlap
    #       with class B (test).  This ensures no B-positive molecule leaks
    #       into training, keeping the OOD experiment clean.  These
    #       molecules are excluded from OOD scoring (ood_is_pure=False)
    #       because they're trivially positive for A.
    reassigned_count = 0
    for a_idx in ood_trainval_indices:
        if a_idx not in subsets:
            continue
        group_list = subsets[a_idx]
        kept_groups = []
        for key, grp_df in group_list:
            # OR all class vectors in this group
            # Determine vector length from the first non-null annotation
            # (using FLAT_CLASSES length would fail when data uses a subset)
            vec_len = None
            for ann in grp_df[positive_column]:
                if ann is not None:
                    vec_len = len(np.array(ann, dtype=np.float32))
                    break
            if vec_len is None:
                raise ValueError(
                    f"split_by_bitbirch_ood: group {key!r} has no non-null "
                    f"annotations in column {positive_column!r}."
                )
            or_vector = np.zeros(vec_len, dtype=np.float32)
            for ann in grp_df[positive_column]:
                if ann is not None:
                    arr = np.array(ann, dtype=np.float32)
                    or_vector = np.maximum(or_vector, arr)

            # Check if any ood_test bit is positive
            matched_b_idx = None
            for b_idx in ood_test_indices:
                if or_vector[b_idx] > 0.5:
                    matched_b_idx = b_idx
                    break

            if matched_b_idx is not None:
                # Move group to the corresponding ood_test subset
                subsets.setdefault(matched_b_idx, []).append((key, grp_df))
                subset_roles[matched_b_idx] = "ood_test"
                reassigned_count += 1
            else:
                kept_groups.append((key, grp_df))

        if kept_groups:
            subsets[a_idx] = kept_groups
        else:
            del subsets[a_idx]
            del subset_roles[a_idx]

    if reassigned_count > 0:
        print(f"[split_by_bitbirch_ood] Reassigned {reassigned_count} "
              f"multi-positive groups from ood_trainval to ood_test.")

    # VALIDATION: each OOD class must have a non-empty subset
    for a_idx in ood_trainval_indices:
        if a_idx not in subsets:
            a_name = FLAT_CLASSES[a_idx]
            raise ValueError(
                f"split_by_bitbirch_ood: OOD trainval class {a_name!r} "
                f"(index {a_idx}) has no molecules after multi-positive "
                f"reassignment."
            )
    for b_idx in ood_test_indices:
        if b_idx not in subsets:
            b_name = FLAT_CLASSES[b_idx]
            raise ValueError(
                f"split_by_bitbirch_ood: OOD test class {b_name!r} "
                f"(index {b_idx}) has no molecules. "
                f"Check that ood_class_pairs references valid classes "
                f"present in the data."
            )

    # Warn if any OOD-trainval class has very few molecules
    for a_idx in ood_trainval_indices:
        if a_idx in subsets:
            total_mols = len(subsets[a_idx])
            if total_mols <= 5:
                a_name = FLAT_CLASSES[a_idx]
                print(f"[split_by_bitbirch_ood] WARNING: OOD trainval class "
                      f"{a_name!r} (index {a_idx}) only has {total_mols} "
                      f"molecules — split quality may be poor.")

    # Build a mapping from ood_test index to class name for logging
    ood_test_names = {b_idx: b_name for (_, b_idx, _, b_name) in ood_pair_specs}
    ood_trainval_names = {a_idx: a_name for (a_idx, _, a_name, _) in ood_pair_specs}

    # -------------------------------------------------------------------------
    # Phase D — Process each subset by role
    # -------------------------------------------------------------------------
    train_pieces, val_pieces, test_pieces = [], [], []

    for subset_key, group_list in subsets.items():
        role = subset_roles[subset_key]
        label = f"class_{subset_key}" if subset_key is not None else "negative"

        spectra_counts = np.array(
            [g.height for _, g in group_list], dtype=np.int64
        )
        M = len(group_list)

        if role == "ood_test":
            # All molecules go to test — no random or BitBirch split needed.
            b_name = ood_test_names.get(
                subset_key,
                (subset_key if subset_key is not None else "?")
            )
            split_ids = np.full(M, 2, dtype=np.int32)  # all test
            n_spectra = int(spectra_counts.sum())
            print(f"  [ood_test:{b_name}] M={M} molecules "
                  f"\u2192 all test ({n_spectra} spectra)")

        elif role == "ood_trainval":
            a_name = ood_trainval_names.get(
                subset_key,
                (subset_key if subset_key is not None else "?")
            )
            # A-primary molecules are eligible only for train/validation after
            # the global any-B guard above; positives remain molecule-exclusive.
            split_ids = _random_assign(M, 0.0, validate_fraction, rnd)
            n_train = int(sum(spectra_counts[i] for i in range(M)
                              if split_ids[i] == 0))
            n_val = int(sum(spectra_counts[i] for i in range(M)
                            if split_ids[i] == 1))
            print(f"  [ood_trainval:{a_name}] M={M} molecules, "
                  f"train={n_train} val={n_val} test=0 spectra")

        else:  # remaining positives are random; the global negatives use BitBirch.
            if subset_key is None:
                keys = sorted((key for key, _ in group_list), key=str)
                smiles = [group_smiles[key] for key in keys]
                negative_assignments, _ = _bitbirch_subset_assignment(
                    keys, smiles, random_seed, "negative", test_fraction,
                    validate_fraction, bitbirch_threshold, bitbirch_fp_kind,
                    bitbirch_fp_size, bitbirch_branching_factor,
                    bitbirch_tolerance, positive=False,
                )
                split_ids_by_key = dict(zip(keys, negative_assignments.tolist()))
                split_ids = np.asarray(
                    [split_ids_by_key[key] for key, _ in group_list], dtype=np.int32
                )
            else:
                split_ids = _random_assign(M, test_fraction, validate_fraction, rnd)
            n_train = int(sum(spectra_counts[i] for i in range(M)
                              if split_ids[i] == 0))
            n_val = int(sum(spectra_counts[i] for i in range(M)
                            if split_ids[i] == 1))
            n_test = int(sum(spectra_counts[i] for i in range(M)
                             if split_ids[i] == 2))
            print(f"  [remaining:{label}] M={M} molecules, "
                  f"train={n_train} val={n_val} test={n_test} spectra")

        # Map split assignment back to group DataFrames
        for (k, grp_df), sid in zip(group_list, split_ids):
            if sid == 0:
                train_pieces.append(grp_df)
            elif sid == 1:
                val_pieces.append(grp_df)
            else:
                test_pieces.append(grp_df)

    # -------------------------------------------------------------------------
    # Phase E — Concatenate
    # -------------------------------------------------------------------------
    train_df = _safe_concat(train_pieces)
    test_df = _safe_concat(test_pieces)

    if validate_fraction > 0 and val_pieces:
        val_df = _safe_concat(val_pieces)
    else:
        val_df = None

    # --- Final summary ---
    val_rows = val_df.height if val_df is not None else 0
    print(f"[split_by_bitbirch_ood] Final: train={train_df.height}, "
          f"val={val_rows}, test={test_df.height} "
          f"(input={frame.height}, "
          f"output={train_df.height + val_rows + test_df.height})")

    return train_df, val_df, test_df
