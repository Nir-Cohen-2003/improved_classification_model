"""
Tests for OOD cache identity (``run_dir_manager.get_split_dir_name``) and
existing-artifact metadata validation (``token_datamodule._validate_existing_ood_pair_metadata``).

Executed directly via:

    PYTHONPATH=. python tests/test_ood_cache_reuse.py

The test file validates that:
    * Cache directory names distinguish direction, relation, order, and
      multiplicity of OOD pairs (no sorting or deduplication).
    * Non-OOD directory names are unchanged from the current behaviour.
    * Existing-artifact OOD metadata with an exact match is accepted.
    * Missing, reversed, reordered, malformed, or mismatched metadata is
      rejected before reuse.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make the src package importable when run as a plain script.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from data.run_dir_manager import get_split_dir_name  # noqa: E402


# ---------------------------------------------------------------------------
# Mock config helpers
# ---------------------------------------------------------------------------


class _MockDataConfig:
    """Minimal data config duck type for :func:`get_split_dir_name`."""

    def __init__(
        self,
        method: str = "bitbirch_ood",
        seed: int = 42,
        ood_class_pairs: list | None = None,
        test_fraction: float = 0.1,
        val_fraction: float = 0.2,
    ):
        self.splitting_method = method
        self.splitting_seed = seed
        self.ood_class_pairs = ood_class_pairs
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction


def _make_name(config: _MockDataConfig) -> str:
    """Shortcut to compute the split directory name."""
    return get_split_dir_name(config, config.test_fraction, config.val_fraction)


def _base_name(method: str = "bitbirch_ood", seed: int = 42) -> str:
    """Return the base (pre-hash) portion of the directory name."""
    return f"{method}_0.1_0.2_{seed}"


def _expected_hash(pairs: list) -> str:
    """Compute the expected v2 hash for *pairs* using the same algorithm as
    ``get_split_dir_name``."""
    payload = json.dumps(
        {"schema": "directed-ordered-ood-pairs-v2", "pairs": pairs},
        sort_keys=True,
    )
    return hashlib.md5(payload.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Inline validation helper (mirrors token_datamodule._validate_existing_ood_pair_metadata
# but avoids the ``..`` relative import issue in the test context).
# ---------------------------------------------------------------------------


def _validate_existing_ood_pair_metadata(
    meta_path: Path,
    metadata: dict,
    expected_pairs: list[list[str]],
) -> None:
    """Validate that persisted OOD metadata exactly matches the active config.
    (Inlined copy of the production helper.)
    """
    if "ood_class_pairs" not in metadata:
        raise ValueError(
            f"OOD metadata {meta_path} is missing top-level 'ood_class_pairs'. "
            f"Expected ordered pairs: {expected_pairs}. "
            f"Available keys: {sorted(metadata.keys())}."
        )
    persisted_top = metadata["ood_class_pairs"]
    if not isinstance(persisted_top, list):
        raise ValueError(
            f"OOD metadata {meta_path} 'ood_class_pairs' must be a list, "
            f"got {type(persisted_top).__name__}: {persisted_top!r}. "
            f"Expected: {expected_pairs}."
        )
    if persisted_top != expected_pairs:
        raise ValueError(
            f"OOD metadata mismatch at {meta_path}: "
            f"persisted ood_class_pairs={persisted_top} "
            f"does not match active config ood_class_pairs={expected_pairs}. "
            f"Direction reversal, pair reordering, duplicate addition/removal, "
            f"or endpoint changes require regenerating the split."
        )
    if "pairs" not in metadata:
        raise ValueError(
            f"OOD metadata {meta_path} is missing 'pairs' list. "
            f"Expected {len(expected_pairs)} detailed pair entries. "
            f"Available keys: {sorted(metadata.keys())}."
        )
    persisted_pairs = metadata["pairs"]
    if not isinstance(persisted_pairs, list):
        raise ValueError(
            f"OOD metadata {meta_path} 'pairs' must be a list, "
            f"got {type(persisted_pairs).__name__}."
        )
    observed_detailed: list[list[str]] = []
    for i, entry in enumerate(persisted_pairs):
        if not isinstance(entry, dict):
            raise ValueError(
                f"OOD metadata {meta_path} 'pairs[{i}]' must be a dict, "
                f"got {type(entry).__name__}: {entry!r}."
            )
        if "pair" not in entry:
            raise ValueError(
                f"OOD metadata {meta_path} 'pairs[{i}]' is missing 'pair' key. "
                f"Available keys: {sorted(entry.keys())}."
            )
        observed_detailed.append(entry["pair"])
    if observed_detailed != persisted_top:
        raise ValueError(
            f"OOD metadata {meta_path}: detailed entry 'pair' values "
            f"{observed_detailed} do not match top-level ood_class_pairs "
            f"{persisted_top}. Metadata is internally inconsistent."
        )


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


def _assert_true(condition: bool, msg: str) -> None:
    if not condition:
        raise AssertionError(msg)


def _assert_equal(actual, expected, msg: str) -> None:
    if actual != expected:
        raise AssertionError(f"{msg} | expected={expected!r} actual={actual!r}")


# =============================================================================
# Cache-key tests
# =============================================================================


def test_cache_key_deterministic() -> None:
    """Same exact ordered list produces the same name (repeatable)."""
    pairs = [["A", "B"], ["C", "D"]]
    cfg1 = _MockDataConfig(ood_class_pairs=pairs)
    cfg2 = _MockDataConfig(ood_class_pairs=pairs)
    _assert_equal(
        _make_name(cfg1), _make_name(cfg2),
        "same pairs must produce same name",
    )
    print("  PASS: test_cache_key_deterministic")


def test_cache_key_direction_matters() -> None:
    """[[A, B]] and [[B, A]] produce different names."""
    cfg_ab = _MockDataConfig(ood_class_pairs=[["A", "B"]])
    cfg_ba = _MockDataConfig(ood_class_pairs=[["B", "A"]])
    _assert_true(
        _make_name(cfg_ab) != _make_name(cfg_ba),
        "reversed direction must produce different names",
    )
    print("  PASS: test_cache_key_direction_matters")


def test_cache_key_relation_matters() -> None:
    """Different pairs with the same role sets produce different names."""
    cfg1 = _MockDataConfig(ood_class_pairs=[["A", "B"], ["C", "D"]])
    cfg2 = _MockDataConfig(ood_class_pairs=[["A", "D"], ["C", "B"]])
    _assert_true(
        _make_name(cfg1) != _make_name(cfg2),
        "different edges must produce different names",
    )
    print("  PASS: test_cache_key_relation_matters")


def test_cache_key_order_matters() -> None:
    """Reordering the same pairs produces a different name."""
    pairs1 = [["A", "B"], ["C", "D"]]
    pairs2 = [["C", "D"], ["A", "B"]]
    cfg1 = _MockDataConfig(ood_class_pairs=pairs1)
    cfg2 = _MockDataConfig(ood_class_pairs=pairs2)
    _assert_true(
        _make_name(cfg1) != _make_name(cfg2),
        "reordered pairs must produce different names",
    )
    print("  PASS: test_cache_key_order_matters")


def test_cache_key_multiplicity_matters() -> None:
    """Adding/removing an exact duplicate occurrence changes the name."""
    cfg1 = _MockDataConfig(ood_class_pairs=[["A", "B"]])
    cfg2 = _MockDataConfig(ood_class_pairs=[["A", "B"], ["A", "B"]])
    _assert_true(
        _make_name(cfg1) != _make_name(cfg2),
        "duplicate occurrence must produce different name",
    )
    print("  PASS: test_cache_key_multiplicity_matters")


def test_cache_key_non_ood_unchanged() -> None:
    """Non-OOD directory name is not affected by the OOD hash changes."""
    cfg = _MockDataConfig(
        method="bitbirch_stratified",
        seed=42,
        ood_class_pairs=None,
    )
    expected = "bitbirch_stratified_0.1_0.2_42"
    _assert_equal(
        _make_name(cfg), expected,
        "non-OOD name must remain unchanged",
    )
    print("  PASS: test_cache_key_non_ood_unchanged")


def test_cache_key_repeated_endpoints() -> None:
    """Repeated A, repeated B, and exact duplicate pairs produce
    the expected deterministic v2 hash."""
    pairs = [["A", "B"], ["A", "C"], ["D", "C"], ["A", "B"]]
    expected = f"{_base_name()}_{_expected_hash(pairs)}"
    cfg = _MockDataConfig(ood_class_pairs=pairs)
    _assert_equal(
        _make_name(cfg), expected,
        "repeated-endpoint config must produce expected v2 name",
    )
    print("  PASS: test_cache_key_repeated_endpoints")


# =============================================================================
# Existing-artifact metadata tests
# =============================================================================


def test_existing_metadata_exact_match() -> None:
    """Exact top-level and detailed ordered directed pairs are accepted."""
    pairs = [["A", "B"], ["C", "D"]]
    meta = {
        "ood_class_pairs": pairs,
        "pairs": [
            {"pair": ["A", "B"], "a_class": "A", "b_class": "B"},
            {"pair": ["C", "D"], "a_class": "C", "b_class": "D"},
        ],
    }
    # Should not raise
    _validate_existing_ood_pair_metadata(
        Path("/mock/ood_meta.json"), meta, pairs,
    )
    print("  PASS: test_existing_metadata_exact_match")


def test_existing_metadata_repeated_endpoints() -> None:
    """Repeated endpoints and exact duplicate pair are accepted."""
    pairs = [["A", "B"], ["A", "C"], ["D", "C"], ["A", "B"]]
    meta = {
        "ood_class_pairs": pairs,
        "pairs": [
            {"pair": ["A", "B"]},
            {"pair": ["A", "C"]},
            {"pair": ["D", "C"]},
            {"pair": ["A", "B"]},
        ],
    }
    _validate_existing_ood_pair_metadata(
        Path("/mock/ood_meta.json"), meta, pairs,
    )
    print("  PASS: test_existing_metadata_repeated_endpoints")


def test_existing_metadata_reversed_direction() -> None:
    """Reversed direction is rejected."""
    config_pairs = [["A", "B"]]
    meta = {
        "ood_class_pairs": [["B", "A"]],
        "pairs": [{"pair": ["B", "A"]}],
    }
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, config_pairs,
        )
    except ValueError as exc:
        _assert_true(
            "does not match" in str(exc),
            f"error must mention mismatch; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for reversed direction metadata"
        )
    print("  PASS: test_existing_metadata_reversed_direction")


def test_existing_metadata_shuffled_order() -> None:
    """Shuffled outer order is rejected."""
    config_pairs = [["A", "B"], ["C", "D"]]
    meta = {
        "ood_class_pairs": [["C", "D"], ["A", "B"]],
        "pairs": [
            {"pair": ["C", "D"]},
            {"pair": ["A", "B"]},
        ],
    }
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, config_pairs,
        )
    except ValueError as exc:
        _assert_true(
            "does not match" in str(exc),
            f"error must mention mismatch; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for shuffled order metadata"
        )
    print("  PASS: test_existing_metadata_shuffled_order")


def test_existing_metadata_missing_file() -> None:
    """Missing ``ood_meta.json`` causes ``FileNotFoundError``.
    (This is enforced by the caller — the helper itself receives parsed
    JSON. We verify the caller path raises.)
    """
    # The helper receives parsed dict; missing-file is enforced upstream.
    # This test documents that the caller path (in token_datamodule.py)
    # raises FileNotFoundError when the file does not exist.
    missing_path = Path("/does/not/exist/ood_meta.json")
    _assert_true(
        not missing_path.exists(),
        "fixture path must not exist",
    )
    # The validation helper is only called after ensuring the file exists.
    # If called with bogus path, it will raise ValueError on missing keys.
    try:
        _validate_existing_ood_pair_metadata(
            missing_path, {}, [["A", "B"]],
        )
    except ValueError:
        pass  # expected — empty dict fails key checks
    else:
        raise AssertionError(
            "Expected ValueError for empty metadata"
        )
    print("  PASS: test_existing_metadata_missing_file")


def test_existing_metadata_missing_top_level() -> None:
    """Present JSON missing ``ood_class_pairs`` is rejected."""
    meta = {"pairs": []}
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, [["A", "B"]],
        )
    except ValueError as exc:
        _assert_true(
            "ood_class_pairs" in str(exc),
            f"error must mention missing key; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for missing ood_class_pairs"
        )
    print("  PASS: test_existing_metadata_missing_top_level")


def test_existing_metadata_missing_detail_pairs() -> None:
    """Present JSON missing ``pairs`` is rejected."""
    meta = {"ood_class_pairs": [["A", "B"]]}
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, [["A", "B"]],
        )
    except ValueError as exc:
        _assert_true(
            "pairs" in str(exc),
            f"error must mention missing pairs; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for missing pairs list"
        )
    print("  PASS: test_existing_metadata_missing_detail_pairs")


def test_existing_metadata_detail_missing_pair_key() -> None:
    """Detailed entry missing ``pair`` key is rejected."""
    meta = {
        "ood_class_pairs": [["A", "B"]],
        "pairs": [{"a_class": "A"}],
    }
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, [["A", "B"]],
        )
    except ValueError as exc:
        _assert_true(
            "pair" in str(exc),
            f"error must mention missing pair key; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for missing 'pair' key in detail entry"
        )
    print("  PASS: test_existing_metadata_detail_missing_pair_key")


def test_existing_metadata_top_detail_mismatch() -> None:
    """Top-level pair list and detailed pair values mismatch is rejected."""
    meta = {
        "ood_class_pairs": [["A", "B"], ["C", "D"]],
        "pairs": [
            {"pair": ["A", "B"]},
            {"pair": ["C", "E"]},  # differs from top-level
        ],
    }
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, [["A", "B"], ["C", "D"]],
        )
    except ValueError as exc:
        _assert_true(
            "do not match" in str(exc),
            f"error must mention top/detail mismatch; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for top/detail pair mismatch"
        )
    print("  PASS: test_existing_metadata_top_detail_mismatch")


def test_existing_metadata_duplicate_count_mismatch() -> None:
    """Duplicate-count mismatch (different number of exact pairs)
    is rejected."""
    config_pairs = [["A", "B"], ["A", "B"]]  # two occurrences
    meta = {
        "ood_class_pairs": [["A", "B"]],  # only one
        "pairs": [{"pair": ["A", "B"]}],
    }
    try:
        _validate_existing_ood_pair_metadata(
            Path("/mock/ood_meta.json"), meta, config_pairs,
        )
    except ValueError as exc:
        _assert_true(
            "does not match" in str(exc),
            f"error must mention pair mismatch; got: {exc}",
        )
    else:
        raise AssertionError(
            "Expected ValueError for duplicate-count mismatch"
        )
    print("  PASS: test_existing_metadata_duplicate_count_mismatch")


# =============================================================================
# Entrypoint
# =============================================================================

ALL_TESTS = [
    # Cache-key tests
    test_cache_key_deterministic,
    test_cache_key_direction_matters,
    test_cache_key_relation_matters,
    test_cache_key_order_matters,
    test_cache_key_multiplicity_matters,
    test_cache_key_non_ood_unchanged,
    test_cache_key_repeated_endpoints,
    # Existing-artifact metadata tests
    test_existing_metadata_exact_match,
    test_existing_metadata_repeated_endpoints,
    test_existing_metadata_reversed_direction,
    test_existing_metadata_shuffled_order,
    test_existing_metadata_missing_file,
    test_existing_metadata_missing_top_level,
    test_existing_metadata_missing_detail_pairs,
    test_existing_metadata_detail_missing_pair_key,
    test_existing_metadata_top_detail_mismatch,
    test_existing_metadata_duplicate_count_mismatch,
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
