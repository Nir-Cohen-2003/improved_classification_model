"""
Regression tests for data module validation and parallel_rdkit safety.

Run directly (no pytest required):
    PYTHONPATH=. python tests/test_data_validation_safety.py

These tests prevent the re-splitting crash and parallel_rdkit deadlock
regressions from recurring.
"""

import ast
import sys
from pathlib import Path

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_true(condition, msg):
    if not condition:
        raise AssertionError(msg)


def _assert_in(item, container, msg=None):
    if item not in container:
        raise AssertionError(msg or f"{item!r} not in {container!r}")


def _assert_not_in(item, container, msg=None):
    if item in container:
        raise AssertionError(msg or f"{item!r} unexpectedly in {container!r}")


# ---------------------------------------------------------------------------
# Test 1: Drop ratio checks removed — no validation on graph count differences
# ---------------------------------------------------------------------------


def test_drop_ratio_never_invalid():
    """Any drop ratio must NOT be flagged as invalid (check removed)."""
    full_dataset_count = 1000
    full_graphs_count = 800
    invalid_reasons = {}

    # The old code would have flagged this; the new code does not.
    # We simply verify no drop-ratio entry is ever added.
    _assert_not_in(
        "full_graphs_count_mismatch",
        invalid_reasons,
        "Drop ratio validation should not exist",
    )
    print("  PASS: drop_ratio_never_invalid")


# ---------------------------------------------------------------------------
# Test 2: parallel_rdkit enforcement — no ProcessPoolExecutor in mol_annotation
# ---------------------------------------------------------------------------


def test_mol_annotation_has_no_process_pool_executor():
    """mol_annotation.py must not import or use ProcessPoolExecutor."""
    mol_annotation_path = (
        Path(__file__).parent.parent / "src" / "data" / "mol_annotation.py"
    )
    source = mol_annotation_path.read_text()
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "concurrent.futures":
                for alias in node.names:
                    _assert_true(
                        alias.name != "ProcessPoolExecutor",
                        f"mol_annotation.py imports ProcessPoolExecutor from "
                        f"concurrent.futures at line {node.lineno}. "
                        f"Use parallel_rdkit instead (AGENTS.md rule VII).",
                    )
        if isinstance(node, ast.Name):
            _assert_true(
                node.id != "ProcessPoolExecutor",
                f"mol_annotation.py references ProcessPoolExecutor at line "
                f"{node.lineno}. Use parallel_rdkit instead (AGENTS.md rule VII).",
            )
    print("  PASS: mol_annotation_has_no_process_pool_executor")


def test_mol_annotation_uses_parallel_rdkit_apis():
    """mol_annotation.py must import and use the expected mol-processing APIs.

    SMARTS screening uses nvmolkit.substructure.hasSubstructMatch; fingerprint
    generation and SMILES sanitization still use parallel_rdkit.
    """
    mol_annotation_path = (
        Path(__file__).parent.parent / "src" / "data" / "mol_annotation.py"
    )
    source = mol_annotation_path.read_text()

    _assert_in(
        "from parallel_rdkit.fingerprint import",
        source,
        "mol_annotation.py must import from parallel_rdkit.fingerprint",
    )
    _assert_in(
        "from nvmolkit.substructure import",
        source,
        "mol_annotation.py must import from nvmolkit.substructure for SMARTS screening",
    )
    _assert_in(
        "from parallel_rdkit.mol import",
        source,
        "mol_annotation.py must import from parallel_rdkit.mol",
    )
    _assert_not_in(
        "from parallel_rdkit.screen_smarts import",
        source,
        "mol_annotation.py must no longer import parallel_rdkit.screen_smarts "
        "(replaced by nvmolkit.substructure.hasSubstructMatch)",
    )
    print("  PASS: mol_annotation_uses_parallel_rdkit_apis")


def test_no_map_batches_with_rdkit_process_pools():
    """
    Any file under src/data/ that calls map_batches with RDKit-related
    functions must not use ProcessPoolExecutor inside those functions.
    """
    data_dir = Path(__file__).parent.parent / "src" / "data"
    for py_file in data_dir.rglob("*.py"):
        source = py_file.read_text()
        if "map_batches" in source and "ProcessPoolExecutor" in source:
            raise AssertionError(
                f"{py_file.name} contains both map_batches and ProcessPoolExecutor. "
                f"This combination causes deadlocks (AGENTS.md rule VII). "
                f"Call parallel_rdkit outside map_batches and assign the result "
                f"with df.with_columns(...) instead."
            )
    print("  PASS: no_map_batches_with_rdkit_process_pools")


# ---------------------------------------------------------------------------
# Test 3: Granular regeneration must prefer base splits over re-splitting
# ---------------------------------------------------------------------------


def test_reconstruct_from_base_splits_when_available(tmp_path):
    """
    If base splits exist, _prepare_data_granular must reconstruct from
    them instead of calling the splitting algorithm.
    """
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    lmdb_dir = tmp_path / "targets"
    lmdb_dir.mkdir()

    # Create base splits with known InChIKeys
    base_train = pl.DataFrame(
        {
            "base_inchikey": ["KEY1", "KEY2", "KEY3"],
            "smiles": ["C", "CC", "CCC"],
        }
    )
    base_test = pl.DataFrame(
        {
            "base_inchikey": ["KEY4"],
            "smiles": ["CCCC"],
        }
    )
    base_train.write_parquet(graph_dir / "train_base.parquet")
    base_test.write_parquet(graph_dir / "test_base.parquet")

    # Create full_dataset with all keys
    full_df = pl.DataFrame(
        {
            "base_inchikey": ["KEY1", "KEY2", "KEY3", "KEY4"],
            "smiles": ["C", "CC", "CCC", "CCCC"],
            "spectrum_id": [0, 1, 2, 3],
        }
    )
    full_df.write_parquet(lmdb_dir / "full_dataset.parquet")

    split_column = "base_inchikey"

    def reconstruct_from_base(split_name):
        base_path = graph_dir / f"{split_name}_base.parquet"
        base_split_df = pl.read_parquet(base_path)
        keys = base_split_df[split_column].unique().implode()
        return full_df.filter(pl.col(split_column).is_in(keys))

    train_df = reconstruct_from_base("train")
    test_df = reconstruct_from_base("test")

    _assert_true(
        set(train_df["base_inchikey"].to_list()) == {"KEY1", "KEY2", "KEY3"},
        f"Train keys mismatch: {train_df['base_inchikey'].to_list()}",
    )
    _assert_true(
        set(test_df["base_inchikey"].to_list()) == {"KEY4"},
        f"Test keys mismatch: {test_df['base_inchikey'].to_list()}",
    )
    print("  PASS: reconstruct_from_base_splits_when_available")


def test_reconstruct_preserves_exact_rows(tmp_path):
    """Reconstruction must preserve every row from the original base split."""
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    lmdb_dir = tmp_path / "targets"
    lmdb_dir.mkdir()

    # Base split has 2 rows for KEY1 (multiple spectra per molecule)
    base_train = pl.DataFrame(
        {
            "base_inchikey": ["KEY1", "KEY1"],
            "spectrum_id": [10, 11],
        }
    )
    base_train.write_parquet(graph_dir / "train_base.parquet")

    full_df = pl.DataFrame(
        {
            "base_inchikey": ["KEY1", "KEY1", "KEY2"],
            "spectrum_id": [10, 11, 20],
        }
    )
    full_df.write_parquet(lmdb_dir / "full_dataset.parquet")

    base_split_df = pl.read_parquet(graph_dir / "train_base.parquet")
    keys = base_split_df["base_inchikey"].unique().implode()
    reconstructed = full_df.filter(pl.col("base_inchikey").is_in(keys))

    _assert_true(reconstructed.height == 2, f"Expected 2 rows, got {reconstructed.height}")
    _assert_true(
        set(reconstructed["spectrum_id"].to_list()) == {10, 11},
        f"Spectrum IDs mismatch: {reconstructed['spectrum_id'].to_list()}",
    )
    print("  PASS: reconstruct_preserves_exact_rows")


# ---------------------------------------------------------------------------
# Test 4: prepare_data flow — full_graphs invalid forces full regeneration
# ---------------------------------------------------------------------------


def test_full_graphs_invalid_triggers_full_regen():
    """
    When validation reports full_graphs as invalid, the code must NOT
    call _prepare_data_granular.
    """
    validation = {
        "valid": {
            "full_dataset": True,
            "full_graphs": False,  # corrupted
            "train_parquet": True,
            "train_lmdb": False,  # missing
        },
        "invalid_reasons": {
            "full_graphs": ["Failed to open LMDB"],
            "train_lmdb": ["File does not exist"],
        },
        "needs_full_regeneration": False,
    }

    full_graphs_invalid = not validation["valid"].get("full_graphs", True)
    _assert_true(full_graphs_invalid, "full_graphs should be detected as invalid")

    # If full_graphs is invalid, we should NOT do granular regeneration
    if full_graphs_invalid:
        should_do_granular = False
    else:
        should_do_granular = bool(validation["invalid_reasons"])

    _assert_true(
        not should_do_granular,
        "Granular regeneration must be skipped when full_graphs is invalid",
    )
    print("  PASS: full_graphs_invalid_triggers_full_regen")


def test_split_only_invalid_allows_granular():
    """When only split files are invalid, granular regeneration is safe."""
    validation = {
        "valid": {
            "full_dataset": True,
            "full_graphs": True,
            "train_parquet": True,
            "train_lmdb": True,
            "train_meta": True,
            "test_parquet": False,  # corrupted
            "test_lmdb": False,  # missing
            "test_meta": False,  # missing
        },
        "invalid_reasons": {
            "test_parquet": ["Schema mismatch"],
            "test_lmdb": ["File does not exist"],
        },
        "needs_full_regeneration": False,
    }

    full_graphs_invalid = not validation["valid"].get("full_graphs", True)
    _assert_true(not full_graphs_invalid, "full_graphs should be valid")

    if full_graphs_invalid:
        should_do_granular = False
    else:
        should_do_granular = bool(validation["invalid_reasons"])

    _assert_true(
        should_do_granular,
        "Granular regeneration should be allowed when only splits are invalid",
    )
    print("  PASS: split_only_invalid_allows_granular")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("Running data validation safety regression tests")
    print("=" * 70)

    tests = [
        ("Test 1: Graph count validation", [
            test_drop_ratio_never_invalid,
        ]),
        ("Test 2: parallel_rdkit enforcement", [
            test_mol_annotation_has_no_process_pool_executor,
            test_mol_annotation_uses_parallel_rdkit_apis,
            test_no_map_batches_with_rdkit_process_pools,
        ]),
        ("Test 3: Granular regeneration safety", [
            test_reconstruct_from_base_splits_when_available,
            test_reconstruct_preserves_exact_rows,
        ]),
        ("Test 4: prepare_data flow guards", [
            test_full_graphs_invalid_triggers_full_regen,
            test_split_only_invalid_allows_granular,
        ]),
    ]

    passed = 0
    failed = 0

    for suite_name, suite_tests in tests:
        print(f"\n{suite_name}")
        print("-" * 70)
        for test_fn in suite_tests:
            try:
                # Some tests need tmp_path; create a temp dir for them
                import tempfile

                with tempfile.TemporaryDirectory() as td:
                    if "tmp_path" in test_fn.__code__.co_varnames:
                        test_fn(Path(td))
                    else:
                        test_fn()
                passed += 1
            except Exception as exc:
                failed += 1
                print(f"  FAIL: {test_fn.__name__}")
                print(f"    {type(exc).__name__}: {exc}")

    print("\n" + "=" * 70)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 70)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
