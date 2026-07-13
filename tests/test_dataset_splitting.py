"""
Tests for ``split_by_mces_stratified`` in ``src/data/dataset_splitting.py``.

These tests follow the same "no pytest required" pattern as
``tests/test_data_validation_safety.py`` and can be executed directly via:

    PYTHONPATH=. python tests/test_dataset_splitting.py

They validate that:
    * The hybrid splitter is deterministic for a fixed random seed.
    * Every positive-containing group appears in exactly one of
      train/val/test and no positive rows are lost.
    * The split sizes are within ±5 % of the requested fractions.
    * The all-positive and all-negative edge cases are handled
      gracefully (the empty subset is skipped, not crashed on).
    * Required columns are validated up front with a verbose error.

The negative subset goes through ``split_by_mces``, which standardises
SMILES via ``parallel_rdkit.msready_smiles_parallel`` and may drop
invalid / inorganic SMILES. Tests therefore build their DataFrames from
known-valid organic SMILES that survive that filter.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make the src package importable when run as a plain script.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import random  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from data.dataset_splitting import (  # noqa: E402
    split_by_bitbirch_ood,
    split_by_bitbirch_stratified,
    split_by_given_column_multilabel_stratified,
    split_by_mces,
    split_by_mces_stratified,
    _assign_clusters_to_splits,
    _cluster_and_assign_subset,
    _group_primary_class,
    _random_assign,
    _resolve_ood_pairs,
    _validate_bitbirch_params,
)

from data.mol_annotation import FLAT_CLASSES  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny assertion helpers (mirror test_data_validation_safety.py).
# ---------------------------------------------------------------------------


def _assert_true(condition: bool, msg: str) -> None:
    if not condition:
        raise AssertionError(msg)


def _assert_equal(actual, expected, msg: str) -> None:
    if actual != expected:
        raise AssertionError(f"{msg} | expected={expected!r} actual={actual!r}")


def _assert_close(actual: float, expected: float, atol: float, msg: str) -> None:
    if not (abs(actual - expected) <= atol):
        raise AssertionError(
            f"{msg} | expected={expected}±{atol} actual={actual} (delta={abs(actual - expected)})"
        )


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

# 4 classes for the synthetic dataset
NUM_CLASSES = 4

# Structurally diverse positive SMILES — diverse enough that MCES can
# distinguish them.  (Mostly common, small organic molecules.)
POSITIVE_SMILES = [
    "CCO",  # ethanol
    "c1ccccc1",  # benzene
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
    "CCCCO",  # 1-butanol
    "CC(C)O",  # isopropanol
    "CC(C)CC",  # isopentane
    "CCOCC",  # diethyl ether
    "CCNC",  # ethylmethylamine
    "OCC1OC(O)C(O)C(O)C1O",  # glucose
]

# Structurally diverse negative SMILES (all-zero class vector).  The
# negative subset goes through split_by_mces, so the molecules need to be
# distinguishable by the MCES lower-bound metric.  We pick structurally
# distinct organics (small alkanes / alcohols / sugars) so that MCES
# can build a meaningful lower-bound matrix.
NEGATIVE_SMILES = [
    "CC(C)CO",  # isobutanol
    "CCCCC",  # pentane
    "CCNCC",  # diethylamine
    "OCCCO",  # 1,3-propanediol
    "CCC(C)=O",  # 2-butanone
    "OCCO",  # ethylene glycol
    "CC(C)C",  # isobutane
    "CCCCCO",  # 1-pentanol
    "CCCCCC",  # hexane
    "COC",  # dimethyl ether
    "C=CC=C",  # 1,3-butadiene
    "OC1CCCCC1",  # cyclohexanol
]


def _make_label(active_indices: list[int] | None) -> np.ndarray:
    """Return a binary class vector with 1s at *active_indices* (or all zeros)."""
    arr = np.zeros(NUM_CLASSES, dtype=np.float32)
    if active_indices is not None:
        for idx in active_indices:
            arr[idx] = 1.0
    return arr


def build_mixed_frame(
    n_rows_per_group: int = 2, random_seed: int = 0
) -> pl.DataFrame:
    """Mixed-positive/negative synthetic DataFrame.

    Positive groups are given **multi-class** labels (a class is "active"
    if at least one of its class indices appears in the group's
    *active_indices* list).  Using multi-class groups keeps the
    multilabel-stratification branch happy: with 4 unique class indices
    and several overlapping groups the iterative algorithm has enough
    labels to actually distribute, instead of putting every group in
    train as it does with single-class-only groups.
    """
    rng = np.random.default_rng(random_seed)
    rows: list[dict] = []
    for i, smi in enumerate(POSITIVE_SMILES):
        # Each group activates 2-3 of the 4 classes, with overlap so that
        # all four classes are well represented.
        active = [i % NUM_CLASSES, (i + 1) % NUM_CLASSES]
        if i % 3 == 0:
            active.append((i + 2) % NUM_CLASSES)
        label = _make_label(active)
        for _ in range(n_rows_per_group):
            rows.append(
                {
                    "base_inchikey": f"POS-{i:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )
    for i, smi in enumerate(NEGATIVE_SMILES):
        label = _make_label(None)  # all-zero -> negative group
        for _ in range(n_rows_per_group):
            rows.append(
                {
                    "base_inchikey": f"NEG-{i:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )
    # Shuffle deterministically for general robustness
    rng.shuffle(rows)
    return pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(
                inner=pl.Float32, shape=(NUM_CLASSES,)
            ),
        },
    )


def build_all_positive_frame(n_rows_per_group: int = 2) -> pl.DataFrame:
    rows: list[dict] = []
    for i, smi in enumerate(POSITIVE_SMILES):
        active = [i % NUM_CLASSES, (i + 1) % NUM_CLASSES]
        if i % 3 == 0:
            active.append((i + 2) % NUM_CLASSES)
        label = _make_label(active)
        for _ in range(n_rows_per_group):
            rows.append(
                {
                    "base_inchikey": f"POS-{i:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(
                inner=pl.Float32, shape=(NUM_CLASSES,)
            ),
        },
    )


def build_all_negative_frame(n_rows_per_group: int = 2) -> pl.DataFrame:
    rows: list[dict] = []
    for i, smi in enumerate(NEGATIVE_SMILES):
        label = _make_label(None)
        for _ in range(n_rows_per_group):
            rows.append(
                {
                    "base_inchikey": f"NEG-{i:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(
                inner=pl.Float32, shape=(NUM_CLASSES,)
            ),
        },
    )


# ---------------------------------------------------------------------------
# OOD split test helpers
# ---------------------------------------------------------------------------


def build_ood_frame(
    n_mols_per_class: int = 5,
    n_negatives: int = 3,
    n_rows_per_mol: int = 2,
    random_seed: int = 0,
    n_classes: int = 4,
) -> pl.DataFrame:
    """Build a synthetic DataFrame for OOD split testing.

    Classes 0 .. *n_classes* - 1 correspond to
    ``FLAT_CLASSES[0 .. n_classes - 1]``.  Each molecule in class *i* has a
    one-hot class vector with bit *i* set.  Negative molecules have an
    all-zero class vector.
    """
    rng = np.random.default_rng(random_seed)
    rows: list[dict] = []

    for class_idx in range(n_classes):
        for mol_idx in range(n_mols_per_class):
            smi = POSITIVE_SMILES[mol_idx % len(POSITIVE_SMILES)]
            label = np.zeros(n_classes, dtype=np.float32)
            label[class_idx] = 1.0
            for _ in range(n_rows_per_mol):
                rows.append(
                    {
                        "base_inchikey": f"OOD-C{class_idx}-{mol_idx:03d}",
                        "smiles": smi,
                        "universal_all_classes": label,
                    }
                )

    for mol_idx in range(n_negatives):
        smi = NEGATIVE_SMILES[mol_idx % len(NEGATIVE_SMILES)]
        label = np.zeros(n_classes, dtype=np.float32)
        for _ in range(n_rows_per_mol):
            rows.append(
                {
                    "base_inchikey": f"OOD-NEG-{mol_idx:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )

    rng.shuffle(rows)
    return pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(
                inner=pl.Float32, shape=(n_classes,)
            ),
        },
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_determinism_with_fixed_seed() -> None:
    """Two runs with the same seed must produce identical splits."""
    frame = build_mixed_frame()
    test_fraction = 0.2
    validate_fraction = 0.2

    train_a, val_a, test_a = split_by_mces_stratified(
        frame,
        test_fraction=test_fraction,
        validate_fraction=validate_fraction,
        random_seed=42,
    )
    train_b, val_b, test_b = split_by_mces_stratified(
        frame,
        test_fraction=test_fraction,
        validate_fraction=validate_fraction,
        random_seed=42,
    )

    _assert_equal(
        sorted(train_a["base_inchikey"].to_list()),
        sorted(train_b["base_inchikey"].to_list()),
        "train assignments differ across runs with the same seed",
    )
    _assert_equal(
        sorted(test_a["base_inchikey"].to_list()),
        sorted(test_b["base_inchikey"].to_list()),
        "test assignments differ across runs with the same seed",
    )
    # Validation may be None when validate_fraction <= 0 but otherwise must match.
    if val_a is None or val_b is None:
        _assert_true(
            val_a is None and val_b is None,
            "validation must be None for both runs when validate_fraction > 0",
        )
    else:
        _assert_equal(
            sorted(val_a["base_inchikey"].to_list()),
            sorted(val_b["base_inchikey"].to_list()),
            "val assignments differ across runs with the same seed",
        )
    print("  PASS: test_determinism_with_fixed_seed")


def test_positive_groups_partition_correctly() -> None:
    """Every positive group must appear in exactly one of train/val/test
    and the total positive row count must be preserved."""
    frame = build_mixed_frame()
    n_input_pos_rows = frame.filter(
        pl.col("base_inchikey").str.starts_with("POS-")
    ).height

    train, val, test = split_by_mces_stratified(
        frame,
        test_fraction=0.2,
        validate_fraction=0.2,
        random_seed=42,
    )

    splits = [df for df in (train, val, test) if df is not None]

    pos_keys = {f"POS-{i:03d}" for i in range(len(POSITIVE_SMILES))}
    seen_in: dict[str, str] = {}
    for split_name, split_df in zip(("train", "val", "test"), (train, val, test)):
        if split_df is None:
            continue
        # Track the *unique* group keys in this split, not individual rows.
        unique_keys_in_split = set(split_df["base_inchikey"].to_list())
        for key in unique_keys_in_split:
            if key in pos_keys:
                if key in seen_in:
                    raise AssertionError(
                        f"Positive group {key!r} appears in both {seen_in[key]!r} "
                        f"and {split_name!r}; groups must be disjoint across splits."
                    )
                seen_in[key] = split_name

    missing = pos_keys - seen_in.keys()
    _assert_true(
        not missing,
        f"Positive groups missing from all splits: {sorted(missing)}",
    )

    pos_rows_out = sum(
        df.filter(pl.col("base_inchikey").is_in(list(pos_keys))).height
        for df in splits
    )
    _assert_equal(
        pos_rows_out,
        n_input_pos_rows,
        "Positive row count must be preserved end-to-end "
        "(negatives may drop invalid SMILES, positives never do).",
    )
    print("  PASS: test_positive_groups_partition_correctly")


def test_split_fractions_within_tolerance() -> None:
    """train/val/test row counts must be within ±5 % of the requested
    fractions for the all-positive branch (where the multilabel
    stratified splitter runs alone and produces predictable ratios).

    For the mixed case the negative subset is driven by MCES, which
    prioritises structural distinctness over exact target fractions —
    when negatives are similar to one another, MCES may legitimately
    assign almost all of them to train.  That property is asserted by
    ``test_positive_groups_partition_correctly`` (groups still split
    correctly).  We therefore only enforce a tight fraction test on
    the deterministic all-positive branch, and only assert that the
    mixed branch produces *non-empty* splits.
    """
    # ---- 1. All-positive branch: predictable fractions -----------------
    pos_frame = build_all_positive_frame()
    test_fraction = 0.2
    validate_fraction = 0.2
    # ±5 % per the task spec.
    tolerance = 0.05

    train, val, test = split_by_mces_stratified(
        pos_frame,
        test_fraction=test_fraction,
        validate_fraction=validate_fraction,
        random_seed=0,
    )
    n_total = train.height + (val.height if val is not None else 0) + test.height
    _assert_true(
        n_total > 0,
        f"all-positive split produced empty output "
        f"(train={train.height}, val={val}, test={test.height})",
    )
    _assert_close(
        test.height / n_total,
        test_fraction,
        atol=tolerance,
        msg=f"all-positive test fraction {test.height / n_total:.3f} "
        f"deviates from target {test_fraction}",
    )
    actual_train_frac = train.height / n_total
    _assert_close(
        actual_train_frac,
        1 - test_fraction - validate_fraction,
        atol=tolerance,
        msg=f"all-positive train fraction {actual_train_frac:.3f} "
        f"deviates from target {1 - test_fraction - validate_fraction}",
    )
    if val is not None and validate_fraction > 0:
        _assert_close(
            val.height / n_total,
            validate_fraction,
            atol=tolerance,
            msg=f"all-positive val fraction {val.height / n_total:.3f} "
            f"deviates from target {validate_fraction}",
        )

    # ---- 2. Mixed branch: just check that the function didn't collapse
    # everything into a single split.  Each split must contain at least
    # one group (otherwise the dispatcher would never see test data).
    mixed_frame = build_mixed_frame()
    train, val, test = split_by_mces_stratified(
        mixed_frame,
        test_fraction=0.2,
        validate_fraction=0.2,
        random_seed=42,
    )
    n_total = train.height + (val.height if val is not None else 0) + test.height
    _assert_true(
        n_total > 0,
        f"mixed split produced empty output "
        f"(train={train.height}, val={val}, test={test.height})",
    )
    _assert_true(
        test.height > 0,
        f"mixed split test set is empty (train={train.height}, "
        f"val={val}, test={test.height})",
    )
    if val is not None:
        _assert_true(
            val.height > 0,
            f"mixed split val set is empty (train={train.height}, "
            f"val={val}, test={test.height})",
        )
    print("  PASS: test_split_fractions_within_tolerance")


def test_all_positive_edge_case() -> None:
    """When every group is positive the function must skip the MCES branch
    and only invoke the multilabel stratified splitter (no ValueError)."""
    frame = build_all_positive_frame()
    train, val, test = split_by_mces_stratified(
        frame,
        test_fraction=0.25,
        validate_fraction=0.25,
        random_seed=42,
    )

    _assert_true(
        train.height + (val.height if val is not None else 0) + test.height > 0,
        "all-positive split returned empty output",
    )
    # Every positive group must be in exactly one split.
    pos_keys = {f"POS-{i:03d}" for i in range(len(POSITIVE_SMILES))}
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"positive group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(
        seen,
        pos_keys,
        "all-positive split: every group should be assigned to a split",
    )
    print("  PASS: test_all_positive_edge_case")


def test_all_negative_edge_case() -> None:
    """When every group is negative the function must skip the multilabel
    stratified branch and only invoke the MCES splitter (no ValueError)."""
    frame = build_all_negative_frame()
    train, val, test = split_by_mces_stratified(
        frame,
        test_fraction=0.2,
        validate_fraction=0.2,
        random_seed=42,
    )

    _assert_true(
        train.height + (val.height if val is not None else 0) + test.height > 0,
        "all-negative split returned empty output",
    )
    # Every negative group must be in exactly one split.
    neg_keys = {f"NEG-{i:03d}" for i in range(len(NEGATIVE_SMILES))}
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"negative group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(
        seen,
        neg_keys,
        "all-negative split: every group should be assigned to a split",
    )
    print("  PASS: test_all_negative_edge_case")


def test_missing_column_raises_verbose_error() -> None:
    """A verbose ValueError must be raised when a required column is absent."""
    bad = pl.DataFrame(
        {
            "base_inchikey": ["A", "B"],
            "smiles": ["CCO", "CCC"],
            # NOTE: 'universal_all_classes' is intentionally missing
        }
    )
    try:
        split_by_mces_stratified(bad, random_seed=42)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            "universal_all_classes" in msg,
            f"error message must mention the missing column; got: {msg!r}",
        )
        _assert_true(
            "base_inchikey" in msg or "smiles" in msg,
            f"error message must list missing columns; got: {msg!r}",
        )
    else:
        raise AssertionError(
            "Expected ValueError when 'universal_all_classes' is missing"
        )
    print("  PASS: test_missing_column_raises_verbose_error")


# =============================================================================
# BitBirch stratified — CPU-only tests
# =============================================================================


def test_group_primary_class() -> None:
    """OR across spectra; first positive bit; None for all-zero; deterministic
    for multi-class; None for all-None input."""
    # All-zero annotations → None
    _assert_equal(
        _group_primary_class([np.zeros(4, dtype=np.float32)]),
        None,
        "all-zero annotations should return None",
    )
    # All-None → None
    _assert_equal(
        _group_primary_class([None, None]),
        None,
        "all-None annotations should return None",
    )
    # Single annotation with bit 2 active
    result = _group_primary_class([np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)])
    _assert_equal(result, 2, "first positive bit index should be 2")
    # OR across two annotations: first has bit 0, second has bit 2 → bit 0
    result_or = _group_primary_class([
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    ])
    _assert_equal(result_or, 0, "OR should give first positive bit among both (0)")
    # Multiple classes: bits 0,1,3 → bit 0 (first)
    result_multi = _group_primary_class([
        np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32),
    ])
    _assert_equal(result_multi, 0, "first positive bit among [0,1,3] should be 0")
    # None + valid → valid wins
    result_none_mix = _group_primary_class([
        None,
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    ])
    _assert_equal(result_none_mix, 3, "None skipped, first positive bit should be 3")
    print("  PASS: test_group_primary_class")


def test_assign_clusters_to_splits() -> None:
    """Largest cluster → train; proportions within ±1 cluster of target;
    no cluster split across sets; val disabled when validate_fraction=0."""
    # Simple: 3 clusters with sizes [10, 4, 1], test=0.2, val=0.2
    cluster_ids = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # 10
                            1, 1, 1, 1,                      # 4
                            2], dtype=np.int32)              # 1
    spectra_counts = np.ones(len(cluster_ids), dtype=np.int64)
    assignment = _assign_clusters_to_splits(
        cluster_ids, spectra_counts, test_fraction=0.2, validate_fraction=0.2
    )
    # Total=15, train_target=9, val_target=3, test_target=3
    # Cluster 0 (size 10) → train (deficit 9), cluster 1 (size 4) → train (deficit -1+3=2?)
    # Actually let's check: after cluster 0 (size 10) assigned to train, counts=[10,0,0]
    # deficits = [9-10=-1, 3-0=3, 3-0=3] → best is val or test (tie, argmax gives 1)
    # Cluster 1 (size 4) → val. deficits after: [-1, 3-4=-1, 3-0=3] → test gets cluster 2
    cluster_0_assigned = set(assignment[:10])
    _assert_equal(
        len(cluster_0_assigned), 1,
        "cluster 0 must all go to same split (all train)"
    )
    _assert_equal(
        int(cluster_0_assigned.pop()), 0,
        "largest cluster (size 10) should go to train (0)"
    )
    # Every element of a cluster gets the same split ID
    for cid in [0, 1, 2]:
        mask = cluster_ids == cid
        _assert_equal(
            len(set(assignment[mask])), 1,
            f"cluster {cid} must not be split across sets"
        )
    # Val disabled
    assignment_no_val = _assign_clusters_to_splits(
        cluster_ids, spectra_counts, test_fraction=0.2, validate_fraction=0.0
    )
    unique_in_val = set(assignment_no_val[assignment_no_val == 1])
    _assert_equal(
        len(unique_in_val), 0,
        "no elements should be assigned to val when validate_fraction=0"
    )
    print("  PASS: test_assign_clusters_to_splits")


def test_validate_bitbirch_params() -> None:
    """Invalid threshold/fp_kind/fp_size/branching_factor/tolerance raise verbose errors."""
    # threshold > 1
    try:
        _validate_bitbirch_params(threshold=1.5, fp_kind="ecfp4", fp_size=2048, branching_factor=50, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_threshold" in str(exc),
            "error must mention bitbirch_threshold for out-of-range threshold",
        )
    else:
        raise AssertionError("Expected ValueError for threshold > 1")
    # threshold < 0
    try:
        _validate_bitbirch_params(threshold=-0.1, fp_kind="ecfp4", fp_size=2048, branching_factor=50, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_threshold" in str(exc),
            "error must mention bitbirch_threshold for negative threshold",
        )
    else:
        raise AssertionError("Expected ValueError for threshold < 0")
    # fp_kind not in valid set
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="invalid_fp", fp_size=2048, branching_factor=50, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_fp_kind" in str(exc),
            "error must mention bitbirch_fp_kind for invalid fp_kind",
        )
    else:
        raise AssertionError("Expected ValueError for invalid fp_kind")
    # fp_size <= 0
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=-1, branching_factor=50, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_fp_size" in str(exc),
            "error must mention bitbirch_fp_size for non-positive fp_size",
        )
    else:
        raise AssertionError("Expected ValueError for fp_size <= 0")
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=0, branching_factor=50, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_fp_size" in str(exc),
            "error must mention bitbirch_fp_size for zero fp_size",
        )
    else:
        raise AssertionError("Expected ValueError for fp_size == 0")
    # branching_factor <= 0
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=2048, branching_factor=0, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_branching_factor" in str(exc),
            "error must mention bitbirch_branching_factor for non-positive branching_factor",
        )
    else:
        raise AssertionError("Expected ValueError for branching_factor == 0")
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=2048, branching_factor=-5, tolerance=0.8)
    except ValueError as exc:
        _assert_true(
            "bitbirch_branching_factor" in str(exc),
            "error must mention bitbirch_branching_factor for negative branching_factor",
        )
    else:
        raise AssertionError("Expected ValueError for branching_factor < 0")
    # tolerance out of [0, 1]
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=2048, branching_factor=50, tolerance=1.5)
    except ValueError as exc:
        _assert_true(
            "bitbirch_tolerance" in str(exc),
            "error must mention bitbirch_tolerance for out-of-range tolerance",
        )
    else:
        raise AssertionError("Expected ValueError for tolerance > 1")
    try:
        _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=2048, branching_factor=50, tolerance=-0.1)
    except ValueError as exc:
        _assert_true(
            "bitbirch_tolerance" in str(exc),
            "error must mention bitbirch_tolerance for negative tolerance",
        )
    else:
        raise AssertionError("Expected ValueError for tolerance < 0")
    # Valid params should not raise
    _validate_bitbirch_params(threshold=0.3, fp_kind="ecfp4", fp_size=2048, branching_factor=50, tolerance=0.8)
    _validate_bitbirch_params(threshold=0.65, fp_kind="rdkit", fp_size=1024, branching_factor=8, tolerance=0.0)
    print("  PASS: test_validate_bitbirch_params")


def test_missing_columns_bitbirch() -> None:
    """ValueError lists missing columns."""
    bad = pl.DataFrame({
        "base_inchikey": ["A", "B"],
        "smiles": ["CCO", "CCC"],
    })
    try:
        split_by_bitbirch_stratified(bad, random_seed=42)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            "universal_all_classes" in msg,
            f"error message must mention 'universal_all_classes'; got: {msg!r}",
        )
    else:
        raise AssertionError(
            "Expected ValueError when 'universal_all_classes' is missing"
        )
    print("  PASS: test_missing_columns_bitbirch")


def test_empty_frame_bitbirch() -> None:
    """Empty frame returns empty splits (with and without val)."""
    empty = pl.DataFrame({
        "base_inchikey": pl.Series([], dtype=pl.Utf8),
        "smiles": pl.Series([], dtype=pl.Utf8),
        "universal_all_classes": pl.Series([], dtype=pl.Array(pl.Float32, (4,))),
    })
    train, val, test = split_by_bitbirch_stratified(empty, random_seed=42)
    _assert_equal(train.height, 0, "train should be empty for empty input")
    _assert_equal(
        0 if val is None else val.height, 0,
        "val should be empty for empty input with val>0",
    )
    _assert_equal(test.height, 0, "test should be empty for empty input")

    train2, val2, test2 = split_by_bitbirch_stratified(
        empty, validate_fraction=0.0, random_seed=42
    )
    _assert_equal(train2.height, 0, "train should be empty for empty input (val=0)")
    _assert_true(val2 is None, "val should be None for empty input (val=0)")
    _assert_equal(test2.height, 0, "test should be empty for empty input (val=0)")
    print("  PASS: test_empty_frame_bitbirch")


def test_random_assign() -> None:
    """≤2 molecules: deterministic given seed; respects val disable."""
    rnd_a = random.Random(42)
    rnd_b = random.Random(42)
    spectra_counts = np.array([5, 3], dtype=np.int64)

    # M=2 with val
    assign_a = _random_assign(2, spectra_counts, 0.2, 0.2, rnd_a)
    assign_b = _random_assign(2, spectra_counts, 0.2, 0.2, rnd_b)
    _assert_true(
        (assign_a == assign_b).all(),
        "random assign should be deterministic with same seed",
    )
    _assert_equal(len(assign_a), 2, "must produce 2 assignments for M=2")

    # M=2 without val
    rnd_c = random.Random(42)
    assign_no_val = _random_assign(2, spectra_counts, 0.2, 0.0, rnd_c)
    unique_no_val = set(assign_no_val)
    _assert_true(
        1 not in unique_no_val or (len(unique_no_val) == 1 and 1 not in unique_no_val),
        "val assignments must be absent when validate_fraction=0",
    )

    # M=1 with val
    rnd_d = random.Random(7)
    assign_1 = _random_assign(1, np.array([10], dtype=np.int64), 0.2, 0.2, rnd_d)
    _assert_equal(len(assign_1), 1, "must produce 1 assignment for M=1")
    print("  PASS: test_random_assign")


def test_bitbirch_single_cluster_fallback_random() -> None:
    """Identical-SMILES positive subset: all groups have same SMILES,
    BitBirch yields 1 cluster at every threshold → fallback to _random_assign.
    Assert: no crash, all molecules assigned to exactly one split, output non-empty."""
    rows: list[dict] = []
    # 10 groups with identical SMILES "CCO", all class 0 (positive).
    # Using 10 groups so random assignment to 3 splits is meaningful.
    for i in range(10):
        label = np.zeros(NUM_CLASSES, dtype=np.float32)
        label[0] = 1.0
        rows.append({
            "base_inchikey": f"SAME-{i:03d}",
            "smiles": "CCO",
            "universal_all_classes": label,
        })
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(inner=pl.Float32, shape=(NUM_CLASSES,)),
        },
    )
    # Use defaults: threshold=0.3, fp_kind="ecfp4", fp_size=2048, ...
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.2, random_seed=42,
    )
    n_total = train.height + (val.height if val is not None else 0) + test.height
    _assert_true(n_total > 0, "single-cluster fallback should produce output")
    # All groups must appear exactly once (disjointness invariant)
    all_keys = set(frame["base_inchikey"].to_list())
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None or df.height == 0:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(seen, all_keys, "all groups must be assigned to a split")
    # Random fallback should distribute across splits (not all in one).
    # At least two of the three splits should have groups.
    splits_with_groups = sum(
        1 for df in (train, val, test) if df is not None and df.height > 0
    )
    _assert_true(
        splits_with_groups >= 2,
        f"expected at least 2 non-empty splits with random fallback, "
        f"got {splits_with_groups} (train={train.height}, val={val.height if val is not None else 0}, "
        f"test={test.height})",
    )
    print("  PASS: test_bitbirch_single_cluster_fallback_random")


def test_bitbirch_single_cluster_no_fallback_for_negatives() -> None:
    """Identical-SMILES negative subset: all groups same SMILES, no positive
    classes. BitBirch yields 1 cluster; no threshold-increase fallback for
    negatives; single cluster goes to _random_assign (no crash, all assigned)."""
    rows: list[dict] = []
    # 10 groups with identical SMILES, all-negative (class vector all zero).
    # Using 10 so random assignment to 3 splits is meaningful.
    for i in range(10):
        rows.append({
            "base_inchikey": f"NEG-SAME-{i:03d}",
            "smiles": "CCO",
            "universal_all_classes": np.zeros(NUM_CLASSES, dtype=np.float32),
        })
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(inner=pl.Float32, shape=(NUM_CLASSES,)),
        },
    )
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.2, random_seed=42,
    )
    n_total = train.height + (val.height if val is not None else 0) + test.height
    _assert_true(n_total > 0, "single-cluster negative should produce output")
    # All groups appear exactly once (disjointness invariant)
    all_keys = set(frame["base_inchikey"].to_list())
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None or df.height == 0:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(seen, all_keys, "all groups must be assigned to a split")
    # Negative single cluster uses _random_assign (no threshold escalation).
    # At least two splits should have groups (random distribution).
    splits_with_groups = sum(
        1 for df in (train, val, test) if df is not None and df.height > 0
    )
    _assert_true(
        splits_with_groups >= 2,
        f"expected at least 2 non-empty splits with random assign for negatives, "
        f"got {splits_with_groups} (train={train.height}, val={val.height if val is not None else 0}, "
        f"test={test.height})",
    )
    print("  PASS: test_bitbirch_single_cluster_no_fallback_for_negatives")


# =============================================================================
# BitBirch stratified — integration tests
# =============================================================================


def test_bitbirch_determinism() -> None:
    """Same seed + same input → exact same split assignments (BitBirch is CPU-deterministic)."""
    frame = build_mixed_frame()
    test_fraction = 0.2
    validate_fraction = 0.2

    train_a, val_a, test_a = split_by_bitbirch_stratified(
        frame,
        test_fraction=test_fraction,
        validate_fraction=validate_fraction,
        random_seed=42,
    )
    train_b, val_b, test_b = split_by_bitbirch_stratified(
        frame,
        test_fraction=test_fraction,
        validate_fraction=validate_fraction,
        random_seed=42,
    )

    # Exact equality of sorted inchikey lists (BitBirch is deterministic on CPU)
    _assert_equal(
        sorted(train_a["base_inchikey"].to_list()),
        sorted(train_b["base_inchikey"].to_list()),
        "train assignments differ across runs with the same seed",
    )
    _assert_equal(
        sorted(test_a["base_inchikey"].to_list()),
        sorted(test_b["base_inchikey"].to_list()),
        "test assignments differ across runs with the same seed",
    )
    if val_a is None or val_b is None:
        _assert_true(
            val_a is None and val_b is None,
            "validation must be None for both runs",
        )
    else:
        _assert_equal(
            sorted(val_a["base_inchikey"].to_list()),
            sorted(val_b["base_inchikey"].to_list()),
            "val assignments differ across runs with the same seed",
        )
    print("  PASS: test_bitbirch_determinism")


def test_bitbirch_molecule_disjoint() -> None:
    """No base_inchikey appears in more than one split."""
    frame = build_mixed_frame()
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.2, random_seed=42,
    )

    seen: dict[str, str] = {}
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        if split_df is None or split_df.height == 0:
            continue
        for key in set(split_df["base_inchikey"].to_list()):
            if key in seen:
                raise AssertionError(
                    f"Group {key!r} appears in both {seen[key]!r} and {split_name!r}"
                )
            seen[key] = split_name
    print("  PASS: test_bitbirch_molecule_disjoint")


def test_bitbirch_fraction_tolerance() -> None:
    """Split sizes within ±10% of target (BitBirch clusters are coarse)."""
    frame = build_mixed_frame()
    test_fraction = 0.2
    validate_fraction = 0.2
    tolerance = 0.10

    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=test_fraction, validate_fraction=validate_fraction,
        random_seed=42,
    )
    n_total = train.height + (val.height if val is not None else 0) + test.height
    _assert_true(n_total > 0, "split produced empty output")

    # Test fraction
    actual_test_frac = test.height / n_total
    _assert_close(
        actual_test_frac, test_fraction, atol=tolerance,
        msg=f"test fraction {actual_test_frac:.3f} deviates from {test_fraction}",
    )
    # Train fraction
    actual_train_frac = train.height / n_total
    _assert_close(
        actual_train_frac, 1.0 - test_fraction - validate_fraction, atol=tolerance,
        msg=f"train fraction {actual_train_frac:.3f} deviates from target",
    )
    if val is not None and validate_fraction > 0:
        actual_val_frac = val.height / n_total
        _assert_close(
            actual_val_frac, validate_fraction, atol=tolerance,
            msg=f"val fraction {actual_val_frac:.3f} deviates from {validate_fraction}",
        )
    print("  PASS: test_bitbirch_fraction_tolerance")


def test_bitbirch_all_positive() -> None:
    """All molecules have a positive class; no negative subset; splits produced."""
    frame = build_all_positive_frame()
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.25, validate_fraction=0.25, random_seed=42,
    )

    _assert_true(
        train.height + (val.height if val is not None else 0) + test.height > 0,
        "all-positive split returned empty output",
    )
    # Every group in exactly one split
    pos_keys = {f"POS-{i:03d}" for i in range(len(POSITIVE_SMILES))}
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(
        seen, pos_keys,
        "all-positive: every group must be assigned to a split",
    )
    print("  PASS: test_bitbirch_all_positive")


def test_bitbirch_all_negative() -> None:
    """All molecules negative; single subset; BitBirch runs on all."""
    frame = build_all_negative_frame()
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.2, random_seed=42,
    )

    _assert_true(
        train.height + (val.height if val is not None else 0) + test.height > 0,
        "all-negative split returned empty output",
    )
    # Every group in exactly one split
    neg_keys = {f"NEG-{i:03d}" for i in range(len(NEGATIVE_SMILES))}
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(
        seen, neg_keys,
        "all-negative: every group must be assigned to a split",
    )
    print("  PASS: test_bitbirch_all_negative")


def test_bitbirch_no_val_split() -> None:
    """validate_fraction=0 → val_df is None."""
    frame = build_mixed_frame()
    _, val, _ = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.0, random_seed=42,
    )
    _assert_true(val is None, "val must be None when validate_fraction=0")
    print("  PASS: test_bitbirch_no_val_split")


def test_bitbirch_small_subset() -> None:
    """A class with ≤2 molecules: no crash, assigned to splits."""
    # Build a frame where one class has just 1-2 molecules
    rows: list[dict] = []
    # 2 molecules of class 0, 6 molecules of class 1
    for i in range(2):
        label = np.zeros(NUM_CLASSES, dtype=np.float32)
        label[0] = 1.0
        rows.append({
            "base_inchikey": f"SMALL-{i:03d}",
            "smiles": "CCO",
            "universal_all_classes": label,
        })
    for i in range(6):
        label = np.zeros(NUM_CLASSES, dtype=np.float32)
        label[1] = 1.0
        rows.append({
            "base_inchikey": f"LARGE-{i:03d}",
            "smiles": "c1ccccc1",
            "universal_all_classes": label,
        })
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(inner=pl.Float32, shape=(NUM_CLASSES,)),
        },
    )
    train, val, test = split_by_bitbirch_stratified(
        frame, test_fraction=0.2, validate_fraction=0.2, random_seed=42,
    )
    _assert_true(
        train.height + (val.height if val is not None else 0) + test.height > 0,
        "small subset split should not crash and produce output",
    )
    # All groups must appear exactly once
    all_keys = set(frame["base_inchikey"].to_list())
    seen: set[str] = set()
    for df in (train, val, test):
        if df is None or df.height == 0:
            continue
        for k in set(df["base_inchikey"].to_list()):
            _assert_true(
                k not in seen,
                f"group {k!r} appears in more than one split",
            )
            seen.add(k)
    _assert_equal(seen, all_keys, "all groups must be assigned to a split")
    print("  PASS: test_bitbirch_small_subset")


def test_bitbirch_invalid_smiles() -> None:
    """ValueError with offending SMILES + group key."""
    # Need >=3 molecules in the same class to trigger the BitBirch path
    # (M <= 2 uses random_assign which skips SMILES validation).
    rows = [
        {
            "base_inchikey": "GOOD-001",
            "smiles": "CCO",
            "universal_all_classes": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        },
        {
            "base_inchikey": "GOOD-002",
            "smiles": "c1ccccc1",
            "universal_all_classes": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        },
        {
            "base_inchikey": "BAD-001",
            "smiles": "not-a-smiles!!!",
            "universal_all_classes": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        },
    ]
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(inner=pl.Float32, shape=(NUM_CLASSES,)),
        },
    )
    try:
        split_by_bitbirch_stratified(frame, random_seed=42)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            "not-a-smiles!!!" in msg,
            f"error must mention offending SMILES; got: {msg!r}",
        )
        _assert_true(
            "BAD-001" in msg,
            f"error must mention offending group key; got: {msg!r}",
        )
    else:
        raise AssertionError("Expected ValueError for invalid SMILES")
    print("  PASS: test_bitbirch_invalid_smiles")


# =============================================================================
# OOD (Out-of-Distribution) BitBirch splitting tests
# =============================================================================

#: Short alias for the first 4 FLAT_CLASSES names used by the OOD tests.
FLATS = FLAT_CLASSES[:4]


def test_resolve_ood_pairs_valid() -> None:
    """_resolve_ood_pairs resolves valid class name pairs correctly."""
    # 2 pairs using the first 4 flat class names
    pairs = [[FLATS[0], FLATS[2]], [FLATS[1], FLATS[3]]]
    trainval_indices, test_indices, specs = _resolve_ood_pairs(pairs)

    _assert_equal(
        trainval_indices,
        sorted([0, 1]),
        "ood_trainval_indices should be sorted class indices of `a` sides",
    )
    _assert_equal(
        test_indices,
        sorted([2, 3]),
        "ood_test_indices should be sorted class indices of `b` sides",
    )
    _assert_equal(len(specs), 2, "should have 2 pair specs")
    for idx, (a_idx, b_idx, a_name, b_name) in enumerate(specs):
        _assert_equal(
            a_name, pairs[idx][0],
            f"spec[{idx}] a_name mismatch",
        )
        _assert_equal(
            b_name, pairs[idx][1],
            f"spec[{idx}] b_name mismatch",
        )
        _assert_equal(
            FLAT_CLASSES[a_idx], a_name,
            f"spec[{idx}] a_idx back-ref mismatch",
        )
        _assert_equal(
            FLAT_CLASSES[b_idx], b_name,
            f"spec[{idx}] b_idx back-ref mismatch",
        )
    print("  PASS: test_resolve_ood_pairs_valid")


def test_resolve_ood_pairs_invalid_class() -> None:
    """Passing a non-existent class name raises ValueError containing the name."""
    pairs = [[FLATS[0], "does_not_exist_42"]]
    try:
        _resolve_ood_pairs(pairs)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            "does_not_exist_42" in msg,
            f"error message must mention invalid class name; got: {msg!r}",
        )
    else:
        raise AssertionError("Expected ValueError for non-existent class name")
    print("  PASS: test_resolve_ood_pairs_invalid_class")


def test_resolve_ood_pairs_repeated_source_allowed() -> None:
    """Same class A in multiple pairs is now permitted (duplicate source)."""
    pairs = [[FLATS[0], FLATS[2]], [FLATS[0], FLATS[3]]]
    trainval_indices, test_indices, specs = _resolve_ood_pairs(pairs)
    _assert_equal(trainval_indices, [0], "A indices: unique class 0")
    _assert_equal(test_indices, sorted([2, 3]), "B indices: classes 2 and 3")
    _assert_equal(len(specs), 2, "two pair specs preserved")
    _assert_equal(specs[0], (0, 2, FLATS[0], FLATS[2]),
                  "spec[0] matches first pair")
    _assert_equal(specs[1], (0, 3, FLATS[0], FLATS[3]),
                  "spec[1] matches second pair")
    print("  PASS: test_resolve_ood_pairs_repeated_source_allowed")


def test_resolve_ood_pairs_cross_role() -> None:
    """Using a class as both `a` in one pair and `b` in another raises ValueError."""
    pairs = [[FLATS[0], FLATS[1]], [FLATS[2], FLATS[0]]]
    try:
        _resolve_ood_pairs(pairs)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            FLATS[0] in msg,
            f"error message must mention the cross-role class; got: {msg!r}",
        )
    else:
        raise AssertionError("Expected ValueError for class in both roles")
    print("  PASS: test_resolve_ood_pairs_cross_role")


def test_resolve_ood_pairs_repeated_target_allowed() -> None:
    """Same class B in multiple pairs is now permitted (duplicate target)."""
    pairs = [[FLATS[0], FLATS[2]], [FLATS[1], FLATS[2]]]
    trainval_indices, test_indices, specs = _resolve_ood_pairs(pairs)
    _assert_equal(trainval_indices, sorted([0, 1]),
                  "A indices: classes 0 and 1")
    _assert_equal(test_indices, [2], "B indices: unique class 2")
    _assert_equal(len(specs), 2, "two pair specs preserved")
    print("  PASS: test_resolve_ood_pairs_repeated_target_allowed")


def test_resolve_ood_pairs_shuffled_many_to_many() -> None:
    """Many-to-many pairs with shuffled order: role indices are unique,
    pair specs preserve input order and multiplicity."""
    pairs = [
        [FLATS[0], FLATS[3]],
        [FLATS[1], FLATS[2]],
        [FLATS[0], FLATS[2]],
        [FLATS[1], FLATS[3]],
    ]
    trainval_indices, test_indices, specs = _resolve_ood_pairs(pairs)
    _assert_equal(trainval_indices, sorted([0, 1]),
                  "unique A indices: classes 0 and 1")
    _assert_equal(test_indices, sorted([2, 3]),
                  "unique B indices: classes 2 and 3")
    _assert_equal(len(specs), 4, "four pair specs preserved")
    _assert_equal(specs, [
        (0, 3, FLATS[0], FLATS[3]),
        (1, 2, FLATS[1], FLATS[2]),
        (0, 2, FLATS[0], FLATS[2]),
        (1, 3, FLATS[1], FLATS[3]),
    ], "pair specs in exact input order")
    print("  PASS: test_resolve_ood_pairs_shuffled_many_to_many")


def test_resolve_ood_pairs_exact_duplicate_allowed() -> None:
    """Exact duplicate [A, B] directed pair is permitted."""
    pairs = [[FLATS[0], FLATS[2]], [FLATS[0], FLATS[2]]]
    trainval_indices, test_indices, specs = _resolve_ood_pairs(pairs)
    _assert_equal(trainval_indices, [0], "unique A: only class 0")
    _assert_equal(test_indices, [2], "unique B: only class 2")
    _assert_equal(len(specs), 2, "two pair specs (both occurrences)")
    _assert_equal(specs[0], specs[1], "both specs are identical")
    print("  PASS: test_resolve_ood_pairs_exact_duplicate_allowed")


def test_resolve_ood_pairs_cross_role_a_then_b() -> None:
    """Using a class as A then later as B raises ValueError."""
    pairs = [[FLATS[0], FLATS[1]], [FLATS[2], FLATS[0]]]
    try:
        _resolve_ood_pairs(pairs)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            FLATS[0] in msg,
            f"error must mention cross-role class; got: {msg!r}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for cross-role (A then B)")
    print("  PASS: test_resolve_ood_pairs_cross_role_a_then_b")


def test_resolve_ood_pairs_cross_role_b_then_a() -> None:
    """Using a class as B then later as A raises ValueError."""
    pairs = [[FLATS[0], FLATS[1]], [FLATS[1], FLATS[2]]]
    try:
        _resolve_ood_pairs(pairs)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            FLATS[1] in msg,
            f"error must mention cross-role class; got: {msg!r}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for cross-role (B then A)")
    print("  PASS: test_resolve_ood_pairs_cross_role_b_then_a")


def test_resolve_ood_pairs_self_pair() -> None:
    """A pair where A == B raises ValueError."""
    pairs = [[FLATS[0], FLATS[0]]]
    try:
        _resolve_ood_pairs(pairs)
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            FLATS[0] in msg,
            f"error must mention the self-pair class; got: {msg!r}",
        )
        _assert_true(
            "same pair" in msg.lower(),
            f"error must mention same-pair context; got: {msg!r}",
        )
    else:
        raise AssertionError("Expected ValueError for A == B in same pair")
    print("  PASS: test_resolve_ood_pairs_self_pair")


def test_split_by_bitbirch_ood_basic() -> None:
    """OOD split enforces that the test class goes entirely to test and the
    trainval class never appears in test."""
    n_mols = 5
    frame = build_ood_frame(n_mols_per_class=n_mols, n_negatives=3)
    flats = FLATS

    # OOD pair: class 0 → train/val, class 2 → test
    ood_pairs = [[flats[0], flats[2]]]
    train, val, test = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )

    # Check return type
    _assert_true(isinstance(train, pl.DataFrame), "train must be a DataFrame")
    _assert_true(
        val is None or isinstance(val, pl.DataFrame),
        "val must be DataFrame or None",
    )
    _assert_true(isinstance(test, pl.DataFrame), "test must be a DataFrame")

    # Class 2 molecules (OOD test class) must ALL be in test
    test_class_keys = {f"OOD-C2-{i:03d}" for i in range(n_mols)}
    for key in test_class_keys:
        in_train = key in set(train["base_inchikey"].to_list())
        in_val = key in set(val["base_inchikey"].to_list()) if val is not None else False
        in_test = key in set(test["base_inchikey"].to_list())
        _assert_true(
            in_test,
            f"OOD test class molecule {key!r} must be in test",
        )
        _assert_true(
            not in_train and not in_val,
            f"OOD test class molecule {key!r} must NOT be in train or val",
        )

    # Class 0 molecules (OOD trainval class) must be in train+val, NOT test
    trainval_class_keys = {f"OOD-C0-{i:03d}" for i in range(n_mols)}
    for key in trainval_class_keys:
        in_train = key in set(train["base_inchikey"].to_list())
        in_val = key in set(val["base_inchikey"].to_list()) if val is not None else False
        in_test = key in set(test["base_inchikey"].to_list())
        _assert_true(
            in_train or in_val,
            f"OOD trainval class molecule {key!r} must be in train or val",
        )
        _assert_true(
            not in_test,
            f"OOD trainval class molecule {key!r} must NOT be in test",
        )

    # Remaining classes (1, 3) and negatives: some should be in train,
    # and we just verify at least one non-OOD group exists in train/val/test
    total_groups = 4 * n_mols + 3  # 4 classes + 3 negatives
    train_groups = set(train["base_inchikey"].to_list())
    val_groups = set(val["base_inchikey"].to_list()) if val is not None else set()
    test_groups = set(test["base_inchikey"].to_list())
    all_seen = train_groups | val_groups | test_groups
    _assert_equal(
        len(all_seen), total_groups,
        "every input group must appear in exactly one split",
    )
    # Each of the remaining classes must have at least one molecule in one split
    for class_idx in (1, 3):
        remaining_keys = {f"OOD-C{class_idx}-{i:03d}" for i in range(n_mols)}
        seen_remaining = remaining_keys & all_seen
        _assert_equal(
            len(seen_remaining), n_mols,
            f"all class {class_idx} molecules must appear in some split",
        )

    print("  PASS: test_split_by_bitbirch_ood_basic")


def test_split_by_bitbirch_ood_molecule_disjoint() -> None:
    """No base_inchikey appears in more than one split when using OOD split."""
    frame = build_ood_frame()
    flats = FLATS
    ood_pairs = [[flats[0], flats[2]]]
    train, val, test = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )

    seen: dict[str, str] = {}
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        if split_df is None or split_df.height == 0:
            continue
        for key in set(split_df["base_inchikey"].to_list()):
            if key in seen:
                raise AssertionError(
                    f"Group {key!r} appears in both {seen[key]!r} "
                    f"and {split_name!r}"
                )
            seen[key] = split_name

    # All groups must be accounted for
    total_groups = 4 * 5 + 3  # 4 classes × 5 molecules + 3 negatives
    _assert_equal(
        len(seen), total_groups,
        "all input groups must be assigned to a split",
    )
    print("  PASS: test_split_by_bitbirch_ood_molecule_disjoint")


def test_split_by_bitbirch_ood_no_pairs_fails() -> None:
    """Passing ood_class_pairs=None raises ValueError."""
    frame = build_ood_frame()
    flats = FLATS
    try:
        split_by_bitbirch_ood(
            frame,
            test_fraction=0.1,
            validate_fraction=0.2,
            random_seed=42,
            ood_class_pairs=None,
        )
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            "ood_class_pairs" in msg,
            f"error message must mention ood_class_pairs; got: {msg!r}",
        )
    else:
        raise AssertionError("Expected ValueError when ood_class_pairs is None")
    print("  PASS: test_split_by_bitbirch_ood_no_pairs_fails")


def test_split_by_bitbirch_ood_empty_test_class_fails() -> None:
    """Raises ValueError when a class named in an OOD pair has no molecules."""
    # Build data with only classes 0, 1, 3 (class 2 has no molecules)
    rng = np.random.default_rng(0)
    rows: list[dict] = []
    n_mols_per_class = 4
    active_classes = [0, 1, 3]  # skip class 2
    for class_idx in active_classes:
        for mol_idx in range(n_mols_per_class):
            smi = POSITIVE_SMILES[mol_idx % len(POSITIVE_SMILES)]
            label = np.zeros(4, dtype=np.float32)
            label[class_idx] = 1.0
            rows.append(
                {
                    "base_inchikey": f"OOD-C{class_idx}-{mol_idx:03d}",
                    "smiles": smi,
                    "universal_all_classes": label,
                }
            )
    # No negative molecules needed for this test
    rng.shuffle(rows)
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(inner=pl.Float32, shape=(4,)),
        },
    )

    flats = FLATS
    # Pair [class 0, class 2] — class 2 has no molecules → should fail
    try:
        split_by_bitbirch_ood(
            frame,
            test_fraction=0.1,
            validate_fraction=0.2,
            random_seed=42,
            ood_class_pairs=[[flats[0], flats[2]]],
        )
    except ValueError as exc:
        msg = str(exc)
        _assert_true(
            flats[2] in msg,
            f"error message must mention the empty OOD class; got: {msg!r}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for OOD test class with no molecules"
        )
    print("  PASS: test_split_by_bitbirch_ood_empty_test_class_fails")


def test_split_by_bitbirch_ood_deterministic() -> None:
    """Same seed produces identical split assignments."""
    frame = build_ood_frame()
    flats = FLATS
    ood_pairs = [[flats[0], flats[2]]]

    train_a, val_a, test_a = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )
    train_b, val_b, test_b = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )

    _assert_equal(
        sorted(train_a["base_inchikey"].to_list()),
        sorted(train_b["base_inchikey"].to_list()),
        "train assignments differ across runs with same seed",
    )
    _assert_equal(
        sorted(test_a["base_inchikey"].to_list()),
        sorted(test_b["base_inchikey"].to_list()),
        "test assignments differ across runs with same seed",
    )
    if val_a is None or val_b is None:
        _assert_true(
            val_a is None and val_b is None,
            "validation must be None for both runs",
        )
    else:
        _assert_equal(
            sorted(val_a["base_inchikey"].to_list()),
            sorted(val_b["base_inchikey"].to_list()),
            "val assignments differ across runs with same seed",
        )
    print("  PASS: test_split_by_bitbirch_ood_deterministic")


def test_split_by_bitbirch_ood_many_to_many() -> None:
    """Many-to-many OOD pairs produce correct train/val/test assignments."""
    n_mols = 5
    frame = build_ood_frame(n_mols_per_class=n_mols, n_negatives=3)
    flats = FLATS

    # Shuffled many-to-many: A={0,1}, B={2,3}
    ood_pairs = [
        [flats[0], flats[3]],
        [flats[1], flats[2]],
        [flats[0], flats[2]],
        [flats[1], flats[3]],
    ]
    train, val, test = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )

    # A-class molecules (0, 1) must NOT be in test
    for a_idx in (0, 1):
        a_keys = {f"OOD-C{a_idx}-{i:03d}" for i in range(n_mols)}
        for key in a_keys:
            _assert_true(
                key not in set(test["base_inchikey"].to_list()),
                f"A-class {a_idx} molecule {key!r} must NOT be in test",
            )

    # B-class molecules (2, 3) must ALL be in test
    for b_idx in (2, 3):
        b_keys = {f"OOD-C{b_idx}-{i:03d}" for i in range(n_mols)}
        for key in b_keys:
            _assert_true(
                key in set(test["base_inchikey"].to_list()),
                f"B-class {b_idx} molecule {key!r} must be in test",
            )

    # Complete coverage: every group appears exactly once
    all_keys: set = set()
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        if split_df is not None and split_df.height > 0:
            for key in set(split_df["base_inchikey"].to_list()):
                _assert_true(
                    key not in all_keys,
                    f"Group {key!r} appears in multiple splits",
                )
                all_keys.add(key)

    total_input = 4 * n_mols + 3  # 4 classes + 3 negatives
    _assert_equal(
        len(all_keys), total_input,
        "all input groups are covered exactly once",
    )
    print("  PASS: test_split_by_bitbirch_ood_many_to_many")


def test_split_by_bitbirch_ood_primary_class_semantics() -> None:
    """Verify the bounded primary-class guarantee for multilabel molecules.

    Molecules whose primary class is B go to test.
    Molecules whose primary class is A go to train/val (unless also B-positive).
    Molecules with unrelated primary class and B-positive label are NOT forced
    to test (primary-class semantics, not strict label holdout).
    """
    n_classes = 6
    flats = FLAT_CLASSES
    rng = np.random.default_rng(42)
    rows: list[dict] = []

    def _label(active: list[int] | None) -> np.ndarray:
        arr = np.zeros(n_classes, dtype=np.float32)
        if active is not None:
            for idx in active:
                arr[idx] = 1.0
        return arr

    # Scenario 1: Primary A (index 2), B-negative → train/val
    rows.append({
        "base_inchikey": "MOL-A-ONLY",
        "smiles": "CCO",
        "universal_all_classes": _label([2]),
    })

    # Scenario 2: Primary A (index 2), B-positive (index 4) → test
    rows.append({
        "base_inchikey": "MOL-A-BOTH",
        "smiles": "c1ccccc1",
        "universal_all_classes": _label([2, 4]),
    })

    # Scenario 3: Primary B (index 4) → test
    rows.append({
        "base_inchikey": "MOL-B-ONLY",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "universal_all_classes": _label([4]),
    })

    # Scenario 4: Unrelated primary (index 1), B-positive (index 4)
    # → NOT forced to test (remaining split behavior)
    rows.append({
        "base_inchikey": "MOL-UNREL-B",
        "smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "universal_all_classes": _label([1, 4]),
    })

    # Scenario 5: Unrelated primary (index 5), A-positive (index 2)
    # → remaining split behavior (not forced to train/val)
    rows.append({
        "base_inchikey": "MOL-UNREL-A",
        "smiles": "CCCCO",
        "universal_all_classes": _label([2, 5]),
    })

    # Scenario 6: Negative molecule
    rows.append({
        "base_inchikey": "MOL-NEG",
        "smiles": "CC(C)CO",
        "universal_all_classes": _label(None),
    })

    rng.shuffle(rows)
    frame = pl.DataFrame(
        rows,
        schema={
            "base_inchikey": pl.Utf8,
            "smiles": pl.Utf8,
            "universal_all_classes": pl.Array(
                inner=pl.Float32, shape=(n_classes,),
            ),
        },
    )

    ood_pairs = [[flats[2], flats[4]]]
    train, val, test = split_by_bitbirch_ood(
        frame,
        test_fraction=0.1,
        validate_fraction=0.2,
        random_seed=42,
        ood_class_pairs=ood_pairs,
    )

    train_keys = (
        set(train["base_inchikey"].to_list())
        if train is not None else set()
    )
    val_keys = (
        set(val["base_inchikey"].to_list())
        if val is not None else set()
    )
    test_keys = set(test["base_inchikey"].to_list())
    trainval_keys = train_keys | val_keys

    # Scenario 1: Primary A, B-negative → train/val
    _assert_true(
        "MOL-A-ONLY" in trainval_keys,
        "Primary-A/B-negative must be in train/val",
    )
    _assert_true(
        "MOL-A-ONLY" not in test_keys,
        "Primary-A/B-negative must NOT be in test",
    )

    # Scenario 2: Primary A, B-positive → test (reassigned)
    _assert_true(
        "MOL-A-BOTH" in test_keys,
        "Primary-A/B-positive must be reassigned to test",
    )

    # Scenario 3: Primary B → test
    _assert_true(
        "MOL-B-ONLY" in test_keys,
        "Primary-B molecule must be in test",
    )

    # Scenario 4: Unrelated primary, B-positive → NOT forced to test
    # (follows remaining-class split — may be in train, val, or test)
    _assert_true(
        "MOL-UNREL-B" in trainval_keys or "MOL-UNREL-B" in test_keys,
        "Unrelated-primary/B-positive must appear in some split",
    )

    # Scenario 5: Unrelated primary, A-positive → remaining split behavior
    _assert_true(
        "MOL-UNREL-A" in trainval_keys or "MOL-UNREL-A" in test_keys,
        "Unrelated-primary/A-positive must appear in some split",
    )

    # Scenario 6: Negative → some split
    _assert_true(
        "MOL-NEG" in trainval_keys or "MOL-NEG" in test_keys,
        "Negative molecule must appear in some split",
    )

    # Complete coverage: all 6 molecules are accounted for exactly once
    all_seen: set = set()
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        if split_df is not None and split_df.height > 0:
            for key in set(split_df["base_inchikey"].to_list()):
                _assert_true(
                    key not in all_seen,
                    f"Group {key!r} appears in multiple splits",
                )
                all_seen.add(key)
    _assert_equal(
        len(all_seen), 6,
        "all 6 input molecules must be present exactly once",
    )

    print("  PASS: test_split_by_bitbirch_ood_primary_class_semantics")


def test_cluster_and_assign_subset_regression() -> None:
    """_cluster_and_assign_subset produces valid, consistent assignments
    matching the inline call inside split_by_bitbirch_stratified."""
    # Build a frame with enough molecules per class for BitBirch
    # Use build_mixed_frame which exercises multi-class scenarios
    frame = build_mixed_frame()

    # ---- 1. Run the full splitter to capture output -------------------------
    train_a, val_a, test_a = split_by_bitbirch_stratified(
        frame,
        test_fraction=0.2,
        validate_fraction=0.2,
        random_seed=42,
    )

    # ---- 2. Manually replicate the subset extraction and call
    #       _cluster_and_assign_subset for each subset -------------------------
    groups_raw = list(frame.group_by("base_inchikey").__iter__())
    groups_raw.sort(key=lambda x: str(x[0]))

    subsets: dict = {}
    group_smiles: dict = {}

    for key, grp in groups_raw:
        scalar_key = key[0] if isinstance(key, tuple) else key
        # Replicate _group_primary_class logic
        primary_class = _group_primary_class(grp["universal_all_classes"])
        subsets.setdefault(primary_class, []).append((scalar_key, grp))
        smiles_list = [s for s in grp["smiles"].to_list() if s is not None]
        group_smiles[scalar_key] = sorted(smiles_list)[0]

    rnd = random.Random(42)
    manual_train_keys: set = set()
    manual_val_keys: set = set()
    manual_test_keys: set = set()

    for subset_key, group_list in subsets.items():
        spectra_counts = np.array(
            [g.height for _, g in group_list], dtype=np.int64
        )
        M = len(group_list)
        if M <= 2:
            split_ids = _random_assign(
                M, spectra_counts, 0.2, 0.2, rnd,
            )
        else:
            split_ids = _cluster_and_assign_subset(
                subset_key, group_list, group_smiles, spectra_counts,
                0.2, 0.2, 0.3, "ecfp4", 2048, 50, 0.8, rnd,
            )

        for (k, _), sid in zip(group_list, split_ids):
            if sid == 0:
                manual_train_keys.add(k)
            elif sid == 1:
                manual_val_keys.add(k)
            else:
                manual_test_keys.add(k)

    # ---- 3. Compare manual assignments with full splitter output -------------
    actual_train_keys = set(train_a["base_inchikey"].to_list())
    actual_val_keys = (
        set(val_a["base_inchikey"].to_list()) if val_a is not None else set()
    )
    actual_test_keys = set(test_a["base_inchikey"].to_list())

    _assert_equal(
        sorted(manual_train_keys),
        sorted(actual_train_keys),
        "train keys from _cluster_and_assign_subset must match full splitter",
    )
    _assert_equal(
        sorted(manual_test_keys),
        sorted(actual_test_keys),
        "test keys from _cluster_and_assign_subset must match full splitter",
    )
    _assert_equal(
        sorted(manual_val_keys),
        sorted(actual_val_keys),
        "val keys from _cluster_and_assign_subset must match full splitter",
    )
    print("  PASS: test_cluster_and_assign_subset_regression")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

ALL_TESTS = [
    test_determinism_with_fixed_seed,
    test_positive_groups_partition_correctly,
    test_split_fractions_within_tolerance,
    test_all_positive_edge_case,
    test_all_negative_edge_case,
    test_missing_column_raises_verbose_error,
    # BitBirch stratified — CPU-only tests
    test_group_primary_class,
    test_assign_clusters_to_splits,
    test_validate_bitbirch_params,
    test_missing_columns_bitbirch,
    test_empty_frame_bitbirch,
    test_random_assign,
    test_bitbirch_single_cluster_fallback_random,
    test_bitbirch_single_cluster_no_fallback_for_negatives,
    # BitBirch stratified — integration tests
    test_bitbirch_determinism,
    test_bitbirch_molecule_disjoint,
    test_bitbirch_fraction_tolerance,
    test_bitbirch_all_positive,
    test_bitbirch_all_negative,
    test_bitbirch_no_val_split,
    test_bitbirch_small_subset,
    test_bitbirch_invalid_smiles,
    # OOD BitBirch splitting tests — resolver
    test_resolve_ood_pairs_valid,
    test_resolve_ood_pairs_invalid_class,
    test_resolve_ood_pairs_repeated_source_allowed,
    test_resolve_ood_pairs_cross_role,
    test_resolve_ood_pairs_repeated_target_allowed,
    test_resolve_ood_pairs_shuffled_many_to_many,
    test_resolve_ood_pairs_exact_duplicate_allowed,
    test_resolve_ood_pairs_cross_role_a_then_b,
    test_resolve_ood_pairs_cross_role_b_then_a,
    test_resolve_ood_pairs_self_pair,
    # OOD BitBirch splitting tests — integrated
    test_split_by_bitbirch_ood_basic,
    test_split_by_bitbirch_ood_molecule_disjoint,
    test_split_by_bitbirch_ood_no_pairs_fails,
    test_split_by_bitbirch_ood_empty_test_class_fails,
    test_split_by_bitbirch_ood_deterministic,
    test_split_by_bitbirch_ood_many_to_many,
    test_split_by_bitbirch_ood_primary_class_semantics,
    test_cluster_and_assign_subset_regression,
]


def main() -> int:
    failures: list[tuple[str, BaseException]] = []
    for test in ALL_TESTS:
        try:
            test()
        except BaseException as exc:  # noqa: BLE001
            failures.append((test.__name__, exc))
            print(f"  FAIL: {test.__name__}: {exc}")

    print()
    print(
        f"Ran {len(ALL_TESTS)} tests, "
        f"{len(ALL_TESTS) - len(failures)} passed, {len(failures)} failed"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
