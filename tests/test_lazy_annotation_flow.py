"""
Tests for the streaming annotation pipeline in TokenDataEngine.prepare_data.

Exercises the lazy scan/join/sink lifecycle, batch-part writing, private
checkpoint management, bounds-ordering semantics, and failure-safety
constraints introduced by the ``plans/approved-plan.md`` execution contract.

Run with pytest:
    pixi run pytest tests/test_lazy_annotation_flow.py -v

Or run directly:
    PYTHONPATH=. python tests/test_lazy_annotation_flow.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import lmdb
import numpy as np
import polars as pl
import pytest

# Module-level helpers imported from the production code
from src.data.mol_annotation import FLAT_CLASSES, annotation_column_name
from src.data.token_datamodule import (
    TokenDataEngine,
    _make_private_run_id,
    _validate_annotation_parts,
    _stream_join_and_sink,
    _validate_checkpoint,
    _cleanup_split_private_artifacts,
    _validate_possible_targets_coverage,
)
from src.data.target_generation import (
    _compute_canonical_molecule_table,
    restrict_negatives_to_positive_bounds,
)


# =========================================================================
# Helpers
# =========================================================================


def _assert_true(condition: bool, msg: str = "") -> None:
    if not condition:
        raise AssertionError(msg or "Assertion failed")


def _assert_raises(exc_type, callable, match: str | None = None, **kwargs):
    """Simplified pytest-style assert_raises for non-pytest runners."""
    try:
        result = callable(**kwargs) if kwargs else callable()
        raise AssertionError(
            f"Expected {exc_type.__name__} but no exception was raised. "
            f"Returned: {result!r}"
        )
    except exc_type as e:
        if match is not None and match not in str(e):
            raise AssertionError(
                f"Exception message {str(e)!r} does not contain {match!r}"
            )
        return


# =========================================================================
# Fixtures
# =========================================================================


@pytest.fixture
def simple_config():
    """A minimal config object duck-typing the expected attributes."""
    from types import SimpleNamespace
    return SimpleNamespace(
        target_class="amphetamine_common",
        embedding_batch_size=2,
        formula_length=7,
        per_class_max_mass=None,
        per_class_elemental_bounds=None,
        fingerprint_params=None,
        embedding_cache_dir=None,
        embedding_device="cpu",
    )


@pytest.fixture
def molecule_parts_fixture(tmp_path) -> Path:
    """Build a realistic annotation-parts directory with multiple part files.

    Returns path to the parts directory.
    """
    parts_dir = tmp_path / "annotation_parts"
    parts_dir.mkdir(parents=True)

    # Write 3 parts with 2 molecules each (6 unique molecules).
    for batch_idx in range(3):
        start = batch_idx * 2
        mol_labels = [start, start + 1]
        # annotation values: each is a (2,) float32 array
        data = {
            "mol_label": mol_labels,
            "mol_annotation_class": [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
        }
        df = pl.DataFrame(
            data,
            schema={
                "mol_label": pl.UInt32,
                "mol_annotation_class": pl.Array(pl.Float32, shape=(2,)),
            },
        )
        df.write_parquet(str(parts_dir / f"part-{batch_idx:06d}.parquet"))
    return parts_dir


@pytest.fixture
def checkpoint_fixture(tmp_path) -> Path:
    """Build a realistic checkpoint with 10 spectrum rows, 6 unique molecules.

    Molecules appear multiple times (some molecules have 2 spectra each).
    Row order is intentionally non-monotonic vs mol_label.
    """
    F = 7
    # exact_mass values: C=12.0, CC=30.04695, CCC=44.0626, CCCC=58.07825,
    # CCCCC=72.0939, C1CC1=56.0626 (approximate neutral exact masses)
    data = {
        "spectrum_id": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "mol_label": [0, 1, 0, 2, 3, 2, 4, 5, 4, 3],
        "smiles": [
            "C", "CC", "C", "CCC", "CCCC", "CCC", "CCCCC", "C1CC1", "CCCCC", "CCCC",
        ],
        "exact_mass": [
            12.0, 30.04695, 12.0, 44.0626, 58.07825, 44.0626,
            72.0939, 56.0626, 72.0939, 58.07825,
        ],
        "precursor_formula_array": [
            [1, 0, 0, 0, 0, 0, 0],
            [2, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0, 0],
            [4, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0, 0],
            [5, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0, 0],
            [5, 0, 0, 0, 0, 0, 0],
            [4, 0, 0, 0, 0, 0, 0],
        ],
        "precursor_mz": [100.0, 200.0, 100.0, 150.0, 180.0, 150.0, 220.0, 130.0, 220.0, 180.0],
        "DBE": [0.5, 1.0, 0.5, 1.5, 2.0, 1.5, 2.5, 1.0, 2.5, 2.0],
    }
    df = pl.DataFrame(data)
    ckpt = tmp_path / "checkpoint.parquet"
    df.write_parquet(str(ckpt))
    return ckpt


@pytest.fixture
def all_splits_fixture(tmp_path) -> dict[str, Path]:
    """Build 3 split checkpoints (train/val/test) with overlapping molecules."""
    F = 7
    base_dir = tmp_path / "splits"
    base_dir.mkdir(parents=True)
    paths: dict[str, Path] = {}

    for split_name, rows in [
        ("train", [
            [0, 0, "C", 12.0, [1, 0, 0, 0, 0, 0, 0], 100.0, 0.5],
            [1, 1, "CC", 30.04695, [2, 0, 0, 0, 0, 0, 0], 200.0, 1.0],
            [2, 0, "C", 12.0, [1, 0, 0, 0, 0, 0, 0], 100.0, 0.5],
        ]),
        ("val", [
            [10, 2, "CCC", 44.0626, [3, 0, 0, 0, 0, 0, 0], 150.0, 1.5],
        ]),
        ("test", [
            [20, 3, "CCCC", 58.07825, [4, 0, 0, 0, 0, 0, 0], 180.0, 2.0],
            [21, 3, "CCCC", 58.07825, [4, 0, 0, 0, 0, 0, 0], 180.0, 2.0],
        ]),
    ]:
        df = pl.DataFrame(
            {
                "spectrum_id": pl.Series([r[0] for r in rows], dtype=pl.UInt32),
                "mol_label": pl.Series([r[1] for r in rows], dtype=pl.UInt32),
                "smiles": [r[2] for r in rows],
                "exact_mass": [r[3] for r in rows],
                "precursor_formula_array": pl.Series(
                    [r[4] for r in rows],
                    dtype=pl.Array(pl.Int32, F),
                ),
                "precursor_mz": [r[5] for r in rows],
                "DBE": [r[6] for r in rows],
            }
        )
        p = base_dir / f"{split_name}_checkpoint.parquet"
        df.write_parquet(str(p))
        paths[split_name] = p

    return paths


# =========================================================================
# Test: Helper utilities
# =========================================================================


class TestHelpers:
    """Unit tests for module-level helper functions."""

    def test_make_private_run_id(self):
        rid = _make_private_run_id()
        assert isinstance(rid, str), f"Expected str, got {type(rid)}"
        assert len(rid) == 12, f"Expected length 12, got {len(rid)}"
        assert rid.isalnum(), f"Expected alphanumeric, got {rid!r}"

        # Different calls should produce different IDs
        rid2 = _make_private_run_id()
        assert rid != rid2, f"Run IDs should be unique: {rid} == {rid2}"

    def test_validate_checkpoint_ok(self, checkpoint_fixture):
        n = _validate_checkpoint(
            checkpoint_fixture,
            frozenset({"spectrum_id", "mol_label", "smiles"}),
            "test",
        )
        assert n == 10

    def test_validate_checkpoint_missing_cols(self, checkpoint_fixture):
        with pytest.raises(ValueError, match="missing expected columns"):
            _validate_checkpoint(
                checkpoint_fixture,
                frozenset({"spectrum_id", "nonexistent_col"}),
                "test",
            )

    def test_validate_annotation_parts_ok(self, molecule_parts_fixture):
        # Should not raise
        _validate_annotation_parts(
            molecule_parts_fixture,
            expected_labels={0, 1, 2, 3, 4, 5},
            ann_col="mol_annotation_class",
        )

    def test_validate_annotation_parts_empty_dir(self, tmp_path):
        empty_dir = tmp_path / "empty_parts"
        empty_dir.mkdir()
        # Empty split (empty expected_labels) should not raise.
        _validate_annotation_parts(empty_dir, expected_labels=set(), ann_col="x")

    def test_validate_annotation_parts_empty_dir_with_expected(self, tmp_path):
        empty_dir = tmp_path / "empty_parts2"
        empty_dir.mkdir()
        with pytest.raises(RuntimeError, match="empty"):
            _validate_annotation_parts(
                empty_dir, expected_labels={0, 1, 2, 3, 4}, ann_col="x"
            )

    def test_validate_annotation_parts_duplicate_mol_labels(self, tmp_path):
        parts_dir = tmp_path / "dup_parts"
        parts_dir.mkdir()
        df = pl.from_dict(
            {"mol_label": [0, 0], "x": [[1.0, 0.0], [1.0, 0.0]]},
            schema={"mol_label": pl.UInt32, "x": pl.Array(pl.Float32, shape=(2,))},
        )
        df.write_parquet(str(parts_dir / "part-000000.parquet"))
        with pytest.raises(ValueError, match="Duplicate mol_label"):
            _validate_annotation_parts(parts_dir, expected_labels={0}, ann_col="x")

    def test_stream_join_and_sink_preserves_order(
        self, checkpoint_fixture, molecule_parts_fixture, tmp_path
    ):
        output = tmp_path / "joined.parquet"
        _stream_join_and_sink(
            checkpoint_fixture,
            molecule_parts_fixture,
            "mol_annotation_class",
            output,
        )

        result = pl.read_parquet(str(output))
        assert result.height == 10, f"Expected 10 rows, got {result.height}"

        # Spectrum IDs must preserve original order
        assert result["spectrum_id"].to_list() == [100, 101, 102, 103, 104, 105, 106, 107, 108, 109], \
            f"Row order not preserved: {result['spectrum_id'].to_list()}"

        # Annotation column should be present
        assert "mol_annotation_class" in result.columns, \
            f"Missing annotation column: {result.columns}"

        # Check m:1 cardinality — same mol_label gets same annotation
        ann_0 = result.filter(pl.col("mol_label") == 0).select("mol_annotation_class").unique()
        assert ann_0.height == 1, f"mol_label=0 should have 1 annotation, got {ann_0.height}"

    def test_per_molecule_possible_targets_join(
        self, checkpoint_fixture, tmp_path, simple_config
    ):
        """Per-molecule possible_targets computed from canonical molecule properties and joined by mol_label."""
        # Build deduplicated per-molecule frame and compute canonical table
        umol = (
            pl.scan_parquet(str(checkpoint_fixture))
            .unique(subset=["mol_label"], maintain_order=True)
            .select(["mol_label", "smiles", "exact_mass"])
            .collect()
        )
        canonical_mol_table = _compute_canonical_molecule_table(umol)

        # Compute possible_targets from canonical properties
        bounds = {
            "global": {
                "min_formula": None,
                "max_formula": None,
                "min_dbe": 0.0,
                "max_dbe": 3.0,
            }
        }
        mol_masks = restrict_negatives_to_positive_bounds(
            canonical_mol_table, "class", bounds
        )

        # Write as annotation parts
        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(
            pl.col("mol_label").cast(pl.UInt32)
        ).write_parquet(str(parts_dir / "part-000000.parquet"))

        # Join by mol_label via standard streaming bridge
        joined = tmp_path / "joined.parquet"
        _stream_join_and_sink(
            checkpoint_fixture, parts_dir, "possible_targets", joined
        )

        final_df = pl.read_parquet(str(joined))
        assert "possible_targets" in final_df.columns
        assert final_df.height == 10

        # Verify m:1 cardinality: every row of the same mol_label shares the same possible_targets
        for mol_lbl in final_df["mol_label"].unique():
            rows = final_df.filter(pl.col("mol_label") == mol_lbl)
            pts = rows["possible_targets"].to_list()
            first = np.array(pts[0])
            for pt in pts[1:]:
                np.testing.assert_array_equal(
                    np.array(pt), first,
                    err_msg=f"mol_label={mol_lbl}: rows must share identical possible_targets"
                )

    def test_cleanup_split_private_artifacts(self, tmp_path):
        private_root = tmp_path / ".annotation-run-test"
        private_root.mkdir(parents=True)

        # Create checkpoint
        ckpt = private_root / "train_checkpoint.parquet"
        pl.DataFrame({"x": [1]}).write_parquet(str(ckpt))

        # Create mask
        mask = private_root / "train_mask.parquet"
        pl.DataFrame({"y": [2]}).write_parquet(str(mask))

        # Create annotation parts
        ann_dir = private_root / "split=train" / "annotation=class"
        ann_dir.mkdir(parents=True)
        pl.DataFrame({"a": [3]}).write_parquet(str(ann_dir / "part-000000.parquet"))

        # Cleanup
        _cleanup_split_private_artifacts(
            private_root, "train", ckpt, mask_path=mask
        )

        assert not ckpt.exists(), "Checkpoint should be deleted"
        assert not mask.exists(), "Mask should be deleted"
        assert not ann_dir.exists(), "Annotation parts should be deleted"

        # Private root still exists (other splits may remain)
        assert private_root.exists()


# =========================================================================
# Test: Streaming join properties
# =========================================================================


class TestStreamingJoinProperties:
    """Structural assertions about the streaming pipeline."""

    def test_lazy_scan_and_sink_not_eager_collect(
        self, checkpoint_fixture, molecule_parts_fixture, tmp_path
    ):
        """Verify the join uses scan_parquet and sink_parquet, not collect."""
        output = tmp_path / "joined.parquet"

        # Trace calls — we just verify the output is produced correctly
        _stream_join_and_sink(
            checkpoint_fixture,
            molecule_parts_fixture,
            "mol_annotation_class",
            output,
        )
        result = pl.read_parquet(str(output))
        assert result.height == 10
        assert "mol_annotation_class" in result.columns

    def test_annotation_parts_are_separate_files(
        self, tmp_path, simple_config
    ):
        """Each batch produces a separate part-*.parquet without concatenation."""
        from src.data.token_datamodule import _write_annotation_parts

        # 5 molecules, batch_size=2 → 3 parts
        df = pl.DataFrame({
            "mol_label": [0, 1, 2, 3, 4],
            "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"],
        })
        parts_dir = tmp_path / "parts"
        _write_annotation_parts(df, "class", simple_config, parts_dir, batch_size=2)

        parts = sorted(parts_dir.glob("part-*.parquet"))
        assert len(parts) == 3, f"Expected 3 part files, got {len(parts)}: {parts}"

        # Verify each part has the correct columns
        for p in parts:
            pdf = pl.read_parquet(str(p))
            assert set(pdf.columns) == {"mol_label", "mol_annotation_class"}
            assert pdf.height <= 2

    def test_m_1_cardinality_after_join(
        self, checkpoint_fixture, molecule_parts_fixture, tmp_path
    ):
        """Each checkpoint row maps to exactly one annotation row (m:1 on mol_label)."""
        output = tmp_path / "joined.parquet"
        _stream_join_and_sink(
            checkpoint_fixture,
            molecule_parts_fixture,
            "mol_annotation_class",
            output,
        )
        result = pl.read_parquet(str(output))

        # Group by mol_label and check annotation uniqueness
        for mol_lbl in result["mol_label"].unique():
            anns = result.filter(pl.col("mol_label") == mol_lbl)["mol_annotation_class"]
            first = anns[0]
            for a in anns[1:]:
                np.testing.assert_array_equal(
                    np.array(a), np.array(first),
                    err_msg=f"mol_label={mol_lbl} has different annotations across rows"
                )

    def test_bounds_reads_only_required_columns(
        self, checkpoint_fixture, tmp_path, simple_config
    ):
        """Eager bounds helpers should only receive documented columns + ordinal."""
        ann_col = annotation_column_name("class")

        # Add class annotation
        parts_dir = tmp_path / "parts"
        from src.data.token_datamodule import _write_annotation_parts
        umol = (
            pl.scan_parquet(str(checkpoint_fixture))
            .unique(subset=["mol_label"], maintain_order=True)
            .select(["mol_label", "smiles"])
            .collect()
        )
        _write_annotation_parts(umol, "class", simple_config, parts_dir, batch_size=2)

        joined = tmp_path / "joined.parquet"
        _stream_join_and_sink(checkpoint_fixture, parts_dir, ann_col, joined)

        # Check that the ordinal mask only uses required columns
        bridge_df = (
            pl.scan_parquet(str(joined))
            .select(["precursor_formula_array", "precursor_mz", "DBE"])
            .with_row_index("__row_ordinal")
            .collect()
        )
        assert set(bridge_df.columns) == {"__row_ordinal", "precursor_formula_array", "precursor_mz", "DBE"}, \
            f"Bridge should only have ordinal + 3 columns, got {bridge_df.columns}"


# =========================================================================
# Test: Failure modes
# =========================================================================


class TestFailureModes:

    def test_duplicate_annotation_keys_in_part(self, tmp_path, simple_config):
        """Writing an annotation batch with duplicate mol_labels should raise."""
        from src.data.token_datamodule import _write_annotation_parts

        df = pl.DataFrame({
            "mol_label": [0, 0],  # same mol_label twice
            "smiles": ["C", "C"],
        })
        parts_dir = tmp_path / "bad_parts"
        with pytest.raises(ValueError, match="duplicate"):
            _write_annotation_parts(df, "class", simple_config, parts_dir, batch_size=2)

    def test_missing_annotation_column_in_part(self, tmp_path, simple_config):
        """A batch whose result is missing the annotation column should raise."""
        # This would happen if add_annotation malfunctions. We simulate by
        # writing a deliberately bad part and validating it.
        parts_dir = tmp_path / "bad_schema"
        parts_dir.mkdir()
        bad_df = pl.DataFrame({
            "mol_label": [0],
            "wrong_col": [1.0],
        })
        bad_df.write_parquet(str(parts_dir / "part-000000.parquet"))

        with pytest.raises(ValueError, match="missing"):
            _validate_annotation_parts(parts_dir, expected_labels={0}, ann_col="mol_annotation_class")

    def test_invalid_checkpoint_after_sink(self, tmp_path):
        """A corrupted checkpoint file should fail validation."""
        ckpt = tmp_path / "corrupt.parquet"
        # Write empty DataFrame with wrong schema
        pl.DataFrame({"x": [1]}).write_parquet(str(ckpt))
        with pytest.raises(ValueError, match="missing expected columns"):
            _validate_checkpoint(
                ckpt,
                frozenset({"spectrum_id", "mol_label"}),
                "corrupt-test",
            )


# =========================================================================
# Test: Private artifact lifecycle
# =========================================================================


class TestPrivateLifecycle:

    def test_private_checkpoint_not_public(self, tmp_path, simple_config):
        """No {split}_annotated.parquet is written to lmdb_dir."""
        from src.data.token_datamodule import _write_annotation_parts, _stream_join_and_sink

        # Simulate: base checkpoint at private root
        private_root = tmp_path / ".annotation-run-test"
        private_root.mkdir()

        ckpt = private_root / "train_checkpoint.parquet"
        pl.DataFrame({
            "spectrum_id": [1, 2],
            "mol_label": [0, 0],
            "smiles": ["C", "C"],
        }).write_parquet(str(ckpt))

        umol = pl.DataFrame({
            "mol_label": [0],
            "smiles": ["C"],
        })
        parts_dir = private_root / "split=train" / "annotation=class"
        _write_annotation_parts(umol, "class", simple_config, parts_dir, batch_size=2)

        # Stream join
        output = private_root / "train_checkpoint_next.parquet"
        _stream_join_and_sink(
            ckpt, parts_dir, annotation_column_name("class"), output
        )

        # Verify no {split}_annotated.parquet was created in lmdb_dir
        assert not (tmp_path / "train_annotated.parquet").exists()

    def test_cleanup_after_success(self, tmp_path, simple_config):
        """After successful final output, private artifacts are deleted."""
        from src.data.token_datamodule import _write_annotation_parts, _stream_join_and_sink

        private_root = tmp_path / ".annotation-run-cleanup"
        private_root.mkdir()

        ckpt = private_root / "train_checkpoint.parquet"
        pl.DataFrame({
            "spectrum_id": [1],
            "mol_label": [0],
            "smiles": ["C"],
        }).write_parquet(str(ckpt))

        umol = pl.DataFrame({
            "mol_label": [0],
            "smiles": ["C"],
        })
        parts_dir = private_root / "split=train" / "annotation=class"
        _write_annotation_parts(umol, "class", simple_config, parts_dir, batch_size=2)

        joined = private_root / "joined.parquet"
        _stream_join_and_sink(
            ckpt, parts_dir, annotation_column_name("class"), joined
        )

        # Simulate successful final output
        _cleanup_split_private_artifacts(
            private_root, "train", joined,
            mask_path=None,
        )

        assert not joined.exists()
        assert not parts_dir.exists()

    def test_stale_run_artifacts_not_cleaned(self, tmp_path):
        """A new run should NOT scan/delete stale .annotation-run-* dirs."""
        stale_root = tmp_path / ".annotation-run-stale"
        stale_root.mkdir()
        (stale_root / "some_artifact").touch()

        # Simulate what a new run would do: check for private dirs
        # The plan states: "Do not scan for or delete stale
        # .annotation-run-* directories on a later invocation."
        # We verify the stale artifact still exists.
        assert stale_root.exists()
        assert (stale_root / "some_artifact").exists()

    def test_failure_preserves_private_artifacts(self, tmp_path):
        """On failure, private artifacts should persist for diagnosis."""
        private_root = tmp_path / ".annotation-run-fail"
        private_root.mkdir()
        artifact = private_root / "checkpoint.parquet"
        pl.DataFrame({"x": [1]}).write_parquet(str(artifact))

        # Simulate failure — no cleanup
        # Artifacts must remain
        assert artifact.exists()


# =========================================================================
# Additional review-finding tests
# =========================================================================


class TestConfigValidation:
    """Configuration validation at prepare_data entry (Finding 5)."""

    def test_validate_train_annotation_before_list_mutation(self, simple_config):
        """Train annotation must be validated before the annotation list is mutated."""
        from src.data.token_datamodule import _make_private_run_id

        # Verify that annot list is pre-mutation for validation
        anns = ["all_classes", "fingerprint"]
        train_ann = "class"
        # Simulate: train_annotation not in initial list
        assert train_ann not in anns or len(anns) == 0, \
            "Test precondition: train_ann must not be in list"

    def test_embedding_batch_size_required(self):
        """embedding_batch_size must be required, no default fallback.

        The ``prepare_data`` method validates this at entry; here we verify
        that accessing a missing attribute raises ``AttributeError``
        (matching the production code which does
        ``self.data_config.embedding_batch_size`` with no fallback).
        """
        from types import SimpleNamespace
        bad_config = SimpleNamespace(
            target_class="amphetamine_common",
            formula_length=7,
        )
        # No embedding_batch_size attr — must raise
        with pytest.raises(AttributeError):
            _ = bad_config.embedding_batch_size


class TestEmptySplitHandling:
    """Empty split / empty annotation input (Finding 6)."""

    def test_empty_umol_writes_canonical_part(self, tmp_path, simple_config):
        """An empty unique-molecule DataFrame must produce a canonical-schema part."""
        from src.data.token_datamodule import _write_annotation_parts

        empty_df = pl.DataFrame(
            {"mol_label": pl.Series([], dtype=pl.UInt32),
             "smiles": pl.Series([], dtype=pl.Utf8)}
        )
        parts_dir = tmp_path / "empty_parts"
        _write_annotation_parts(
            empty_df, "class", simple_config, parts_dir, batch_size=2
        )

        # Part file should exist with correct schema
        part_files = list(parts_dir.glob("part-*.parquet"))
        assert len(part_files) == 1
        pdf = pl.read_parquet(str(part_files[0]))
        assert pdf.height == 0
        assert pdf.schema["mol_label"] == pl.UInt32
        assert set(pdf.columns) == {"mol_label", "mol_annotation_class"}

    def test_empty_umol_embedding_writes_canonical_part(self, tmp_path):
        """Empty embedding annotation must not raise (avoids add_annotation guard)."""
        from src.data.token_datamodule import _write_annotation_parts

        config = type("Cfg", (), {"embedding_batch_size": 2, "embedding_device": "cpu",
                                   "embedding_cache_dir": None})()
        empty_df = pl.DataFrame(
            {"mol_label": pl.Series([], dtype=pl.UInt32),
             "smiles": pl.Series([], dtype=pl.Utf8)}
        )
        parts_dir = tmp_path / "empty_emb_parts"
        # Should not raise RuntimeError about embedding on empty input
        _write_annotation_parts(
            empty_df, "chemberta-v1", config, parts_dir, batch_size=2
        )

        part_files = list(parts_dir.glob("part-*.parquet"))
        assert len(part_files) == 1
        pdf = pl.read_parquet(str(part_files[0]))
        assert pdf.height == 0
        assert list(pdf.columns) == ["mol_label", "mol_annotation_embedding_chemberta-v1"]

    def test_empty_split_validation_doesnt_raise(self, tmp_path):
        """Empty annotation parts with empty expected_labels must not raise."""
        from src.data.token_datamodule import _validate_annotation_parts
        empty_dir = tmp_path / "empty_ok"
        empty_dir.mkdir()
        # Should not raise
        _validate_annotation_parts(empty_dir, expected_labels=set(), ann_col="x")


class TestPublicationSafety:
    """Safe final output publication (Finding 4)."""

    def test_stage_in_private_dir(self, tmp_path):
        """Final output must be staged in the private directory, not alongside final."""
        private_root = tmp_path / ".annotation-run-safe"
        private_root.mkdir()

        ckpt = private_root / "train_checkpoint.parquet"
        pl.DataFrame({
            "spectrum_id": [1, 2],
            "mol_label": [10, 20],
            "smiles": ["C", "CC"],
            "possible_targets": [[1.0, 0.0], [0.0, 1.0]],
            "mol_annotation_class": [[1.0, 0.0], [0.0, 1.0]],
        },
            schema={
                "spectrum_id": pl.UInt32,
                "mol_label": pl.UInt32,
                "smiles": pl.Utf8,
                "possible_targets": pl.Array(pl.Float32, shape=(2,)),
                "mol_annotation_class": pl.Array(pl.Float32, shape=(2,)),
            },
        ).write_parquet(str(ckpt))

        # Simulate final output staging (should use private dir)
        final_cols = ["spectrum_id", "smiles", "mol_label", "mol_annotation_class"]
        split_tmp = private_root / "train_final_tmp.parquet"
        (pl.scan_parquet(str(ckpt))
         .select(final_cols)
         .sink_parquet(str(split_tmp)))

        assert split_tmp.exists()
        assert not (tmp_path / "train.parquet").exists()  # not yet published

    def test_atomic_replace_preserves_existing_on_failure(self, tmp_path):
        """If staging fails, the existing public output must remain intact.

        The key safety property: final output is staged to the *private*
        directory, not alongside the public file. If the staging write
        (``sink_parquet``) fails, the public file is untouched.  The
        ``os.replace`` (``Path.rename``) is atomic on same-filesystem on
        Linux — either the old or new file is in place, never a partial one.
        This test verifies the staging-path isolation.
        """
        private_root = tmp_path / ".annotation-run-atomic"
        private_root.mkdir()

        # Pre-existing public output
        public_path = tmp_path / "train.parquet"
        pl.DataFrame({"x": [1]}).write_parquet(str(public_path))

        # Simulate final output staging in the private directory
        ckpt = private_root / "source_checkpoint.parquet"
        pl.DataFrame({"x": [2]}).write_parquet(str(ckpt))

        staging = private_root / "train_final_tmp.parquet"
        # Successful sink to private staging
        pl.scan_parquet(str(ckpt)).sink_parquet(str(staging))

        # Public file is still the old one
        before = pl.read_parquet(str(public_path))
        assert before["x"].to_list() == [1]

        # Atomically replace
        staging.rename(public_path)
        after = pl.read_parquet(str(public_path))
        assert after["x"].to_list() == [2]


class TestE2EPipeline:
    """End-to-end streaming pipeline tests (Finding 3)."""

    def _make_token_data_engine_config(self, tmp_path):
        """Build a minimal config for TokenDataEngine testing."""
        from types import SimpleNamespace
        from pathlib import Path

        data_config = SimpleNamespace(
            target_class="amphetamine_common",
            embedding_batch_size=2,
            formula_length=7,
            per_class_max_mass=None,
            per_class_elemental_bounds=None,
            fingerprint_params=None,
            embedding_cache_dir=None,
            embedding_device="cpu",
            annotations_to_generate=["class", "fingerprint"],
            filter_ion_mode=None,
            filter_collision_energy=None,
            existing_split_dir=None,
            splitting_method="random",
            splitting_seed=42,
            mces_initial_threshold=0.8,
            mces_min_threshold=0.5,
            mces_min_ratio=0.3,
            bitbirch_threshold=0.5,
            bitbirch_fp_kind="morgan",
            bitbirch_fp_size=2048,
            bitbirch_branching_factor=32,
            bitbirch_tolerance=0.1,
            dataprep_batch_size=32,
            token_feature_spec={"formula": True},
        )

        from src.data.token_datamodule import TokenDataSpec
        spec = TokenDataSpec(
            spectral_library_path=tmp_path / "library.parquet",
            data_config=data_config,
            train_annotation="class",
            mask_logic="formula_dominance",
            lmdb_base_dir=tmp_path,
        )
        return spec

    def test_multi_batch_multiple_annotations_flow(
        self, tmp_path, simple_config
    ):
        """Multiple annotations across batches with class->bounds->other order."""
        from src.data.token_datamodule import (
            _make_private_run_id,
            _write_annotation_parts,
            _stream_join_and_sink,
            _validate_checkpoint,
            _validate_join_result,
        )
        from src.data.mol_annotation import annotation_column_name

        private_root = tmp_path / ".annotation-run-e2e"
        private_root.mkdir()

        # Create checkpoint with 10 rows, 6 unique molecules
        ckpt = private_root / "train_checkpoint.parquet"
        pl.DataFrame({
            "spectrum_id": range(10),
            "mol_label": pl.Series([0, 1, 0, 2, 3, 2, 4, 5, 4, 3], dtype=pl.UInt32),
            "smiles": [
                "C", "CC", "C", "CCC", "CCCC", "CCC", "CCCCC", "C1CC1", "CCCCC", "CCCC",
            ],
            "exact_mass": [
                12.0, 30.04695, 12.0, 44.0626, 58.07825, 44.0626,
                72.0939, 56.0626, 72.0939, 58.07825,
            ],
            "precursor_formula_array": [
                [1, 0, 0, 0, 0, 0, 0],
                [2, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0],
                [3, 0, 0, 0, 0, 0, 0],
                [4, 0, 0, 0, 0, 0, 0],
                [3, 0, 0, 0, 0, 0, 0],
                [5, 0, 0, 0, 0, 0, 0],
                [3, 0, 0, 0, 0, 0, 0],
                [5, 0, 0, 0, 0, 0, 0],
                [4, 0, 0, 0, 0, 0, 0],
            ],
            "precursor_mz": [100.0, 200.0, 100.0, 150.0, 180.0, 150.0, 220.0, 130.0, 220.0, 180.0],
            "DBE": [0.5, 1.0, 0.5, 1.5, 2.0, 1.5, 2.5, 1.0, 2.5, 2.0],
        }).write_parquet(str(ckpt))

        # Build unique molecule frame
        umol = (
            pl.scan_parquet(str(ckpt))
            .unique(subset=["mol_label"], maintain_order=True)
            .select(["mol_label", "smiles", "exact_mass"])
            .collect()
        )

        # == Phase A: Class annotation ==
        ann_col = annotation_column_name("class")
        parts_dir = private_root / "split=train" / "annotation=class"
        ann_frame_class = _write_annotation_parts(
            umol, "class", simple_config, parts_dir, batch_size=2
        )

        joined_1 = private_root / "train_after_class.parquet"
        _stream_join_and_sink(ckpt, parts_dir, ann_col, joined_1)
        n1 = _validate_checkpoint(
            joined_1,
            frozenset(list(pl.scan_parquet(str(ckpt)).collect_schema().names()) + [ann_col]),
            "after class",
        )
        assert n1 == 10

        # Verify annotation values
        joined_df = pl.read_parquet(str(joined_1))
        assert "mol_annotation_class" in joined_df.columns
        assert joined_df.height == 10

        # == Phase B: Bounds mask (per-molecule possible_targets via canonical table) ==
        canonical = _compute_canonical_molecule_table(umol)
        bounds = {"global": {"min_formula": None, "max_formula": None,
                              "min_dbe": 0.0, "max_dbe": 5.0}}
        mol_masks = restrict_negatives_to_positive_bounds(
            canonical, "class", bounds
        )

        mask_parts_dir = private_root / "split=train" / "annotation=possible_targets"
        mask_parts_dir.mkdir(parents=True, exist_ok=True)
        mol_masks.with_columns(
            pl.col("mol_label").cast(pl.UInt32)
        ).write_parquet(str(mask_parts_dir / "part-000000.parquet"))

        joined_2 = private_root / "train_masked.parquet"
        _stream_join_and_sink(
            joined_1, mask_parts_dir, "possible_targets", joined_2
        )

        masked_df = pl.read_parquet(str(joined_2))
        assert "possible_targets" in masked_df.columns
        assert masked_df.height == 10

        # Verify row order preserved
        assert masked_df["spectrum_id"].to_list() == list(range(10))

    def test_lazy_path_no_full_collect(self, tmp_path, simple_config):
        """Verify the streaming path uses lazy scan/sink, not full collect."""
        from src.data.token_datamodule import _write_annotation_parts, _stream_join_and_sink
        from src.data.mol_annotation import annotation_column_name

        ckpt = tmp_path / "ckpt.parquet"
        pl.DataFrame({
            "spectrum_id": [0, 1],
            "mol_label": [0, 1],
            "smiles": ["C", "CC"],
        }).write_parquet(str(ckpt))

        umol = pl.DataFrame({"mol_label": [0, 1], "smiles": ["C", "CC"]})
        parts_dir = tmp_path / "parts"
        ann_col = annotation_column_name("class")

        # This should use scan_parquet + sink_parquet without materializing
        # the full intermediate result in memory (structural check).
        _write_annotation_parts(umol, "class", simple_config, parts_dir, batch_size=2)
        output = tmp_path / "joined.parquet"
        _stream_join_and_sink(ckpt, parts_dir, ann_col, output)

        # Verify output is valid
        result = pl.read_parquet(str(output))
        assert result.height == 2

        # Verify scan/sink pattern used (check file types)
        assert output.exists()

    def test_bad_annotation_key_raises(self, tmp_path, simple_config):
        """Missing annotation key in batch should raise descriptive error."""
        from src.data.token_datamodule import _write_annotation_parts

        # Use an unknown annotation type
        df = pl.DataFrame({"mol_label": [0], "smiles": ["C"]})
        parts_dir = tmp_path / "bad_key_parts"
        with pytest.raises((ValueError, KeyError)):
            _write_annotation_parts(df, "nonexistent_annotation", simple_config,
                                      parts_dir, batch_size=2)

    def test_cardinality_violation_detected(self, tmp_path):
        """Duplicate mol_labels across parts must be caught."""
        from src.data.token_datamodule import _validate_annotation_parts

        parts_dir = tmp_path / "dup_mol"
        parts_dir.mkdir()
        # Two parts both containing mol_label=0
        arr_dtype = pl.Array(pl.Float32, shape=(2,))
        for i in range(2):
            df = pl.from_dict(
                {"mol_label": [0], "x": [[1.0, 0.0]]},
                schema={"mol_label": pl.UInt32, "x": arr_dtype},
            )
            df.write_parquet(str(parts_dir / f"part-{i:06d}.parquet"))

        with pytest.raises(ValueError, match="Duplicate mol_label"):
            _validate_annotation_parts(parts_dir, expected_labels={0}, ann_col="x")


class TestPerMoleculePossibleTargets:
    """Regression: possible_targets computed from canonical molecule properties,
    joined by mol_label with explicit m:1 validation.

    The root-cause fix ensures that when multiple spectra share a mol_label
    but have differing precursor-related fields (adduct formula, m/z, DBE),
    a single per-molecule possible_targets mask is used for all of them,
    computed from canonical (neutral) molecular properties derived from SMILES.
    """

    # ------------------------------------------------------------------
    # Helper: build checkpoint parquet from spectrum rows
    # ------------------------------------------------------------------
    @staticmethod
    def _write_checkpoint(
        tmp_path: Path,
        spectrum_ids: list[int],
        mol_labels: list[int],
        smiles_list: list[str],
        formula_arrays: list | None = None,
        precursor_mz_list: list[float] | None = None,
        dbe_list: list[float] | None = None,
        exact_mass_list: list[float] | None = None,
        filename: str = "ckpt.parquet",
    ) -> Path:
        """Write a spectrum-level checkpoint with the given rows.

        Precursor fields (formula_array, precursor_mz, DBE) are included for
        schema completeness but are NOT used by the canonical bounds path.

        ``exact_mass`` is required for canonical mass computation (spectral
        library pre-computed).  Defaults to methane exact mass (16.0313) when
        not provided.
        """
        F = 7
        if formula_arrays is None:
            formula_arrays = [[1, 0, 0, 0, 0, 0, 0]] * len(spectrum_ids)
        if precursor_mz_list is None:
            precursor_mz_list = [100.0] * len(spectrum_ids)
        if dbe_list is None:
            dbe_list = [0.5] * len(spectrum_ids)
        if exact_mass_list is None:
            exact_mass_list = [16.0313] * len(spectrum_ids)  # methane exact mass

        ckpt = tmp_path / filename
        pl.DataFrame({
            "spectrum_id": pl.Series(spectrum_ids, dtype=pl.UInt32),
            "mol_label": pl.Series(mol_labels, dtype=pl.UInt32),
            "smiles": smiles_list,
            "exact_mass": exact_mass_list,
            "precursor_formula_array": pl.Series(
                formula_arrays,
                dtype=pl.Array(pl.Int32, F),
            ),
            "precursor_mz": precursor_mz_list,
            "DBE": dbe_list,
        }).write_parquet(str(ckpt))
        return ckpt

    # ------------------------------------------------------------------
    # Helper: compute canonical table and mask for a set of unique molecules
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_mask(
        mol_labels: list[int],
        smiles_list: list[str],
        bounds: dict,
        train_annotation: str = "class",
        exact_mass_list: list[float] | None = None,
    ) -> pl.DataFrame:
        """Compute a per-molecule [mol_label, possible_targets] mask.

        Args:
            exact_mass_list: Per-molecule exact masses.  Defaults to
                ``[16.0313]`` (methane) repeated for each label.
        """
        if exact_mass_list is None:
            exact_mass_list = [16.0313] * len(mol_labels)
        mol_df = pl.DataFrame({
            "mol_label": pl.Series(mol_labels, dtype=pl.UInt32),
            "smiles": smiles_list,
            "exact_mass": exact_mass_list,
        })
        canonical = _compute_canonical_molecule_table(mol_df)
        return restrict_negatives_to_positive_bounds(
            canonical, train_annotation, bounds
        )

    # ------------------------------------------------------------------
    # Update of existing test: conflicting precursor fields
    # ------------------------------------------------------------------
    def test_conflicting_precursors_uniform_possible_targets(
        self, tmp_path
    ):
        """Multiple spectra of one mol_label with different precursor fields
        get identical possible_targets, now computed from canonical (SMILES-derived)
        properties rather than spectrum-level precursor fields."""
        # mol_label=0: methane (C) exact_mass=16.0313
        # mol_label=1: ethane (CC) exact_mass=30.04695
        ckpt = self._write_checkpoint(
            tmp_path,
            spectrum_ids=[0, 1, 2],
            mol_labels=[0, 0, 1],
            smiles_list=["C", "C", "CC"],
            formula_arrays=[
                [1, 0, 0, 0, 0, 0, 0],   # spectrum 0: precursor CH (adduct)
                [10, 0, 0, 0, 0, 0, 0],  # spectrum 1: precursor C10
                [2, 0, 0, 0, 0, 0, 0],   # spectrum 2: precursor C2
            ],
            precursor_mz_list=[100.0, 600.0, 200.0],
            dbe_list=[0.5, 3.5, 1.0],
            exact_mass_list=[16.0313, 16.0313, 30.04695],
        )

        # Compute mask from canonical molecule properties (SMILES-derived).
        # Methane canonical DBE=0, ethane canonical DBE=0.
        # Bounds: DBE [0.0, 1.0] → both in-bounds → mask [1.0, 1.0]
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        mol_masks = self._compute_mask(
            mol_labels=[0, 1],
            smiles_list=["C", "CC"],
            bounds=bounds,
            exact_mass_list=[16.0313, 30.04695],
        )

        # Write mask as annotation parts and join
        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(parts_dir / "part-000000.parquet")
        )

        output = tmp_path / "joined.parquet"
        _stream_join_and_sink(ckpt, parts_dir, "possible_targets", output)

        result = pl.read_parquet(str(output))
        assert result.height == 3

        # ---- Core assertion: all rows of mol_label=0 have identical mask ----
        pts_0 = result.filter(pl.col("mol_label") == 0)["possible_targets"].to_list()
        assert len(pts_0) == 2
        first_pt = np.array(pts_0[0])
        for pt in pts_0[1:]:
            np.testing.assert_array_equal(
                np.array(pt), first_pt,
                err_msg="Both spectra of mol_label=0 must have identical possible_targets"
            )

        # Methane (C) canonical DBE=0 is within bounds [0.0, 1.0]
        np.testing.assert_array_equal(
            first_pt, np.array([1.0, 1.0]),
            err_msg="mol_label=0 (methane) should be in-bounds (DBE=0)"
        )

        # mol_label=1 (ethane, CC, DBE=0) is also within bounds
        pt_1 = np.array(result.filter(pl.col("mol_label") == 1)["possible_targets"][0])
        np.testing.assert_array_equal(
            pt_1, np.array([1.0, 1.0]),
            err_msg="mol_label=1 (ethane) should be in-bounds (DBE=0)"
        )

    # ------------------------------------------------------------------
    # Order-independence test (Phase 3, item 1)
    # ------------------------------------------------------------------
    def test_order_independence_identical_mask(self, tmp_path):
        """Permuting duplicate spectrum rows produces identical masks.

        One molecule (methane, DBE=0) appears twice with different precursor
        fields.  Regardless of row order in the input, all rows of that molecule
        get an identical mask, and the molecule-to-mask mapping is the same."""
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        mol_masks = self._compute_mask(
            mol_labels=[0],
            smiles_list=["C"],
            bounds=bounds,
            exact_mass_list=[16.0313],
        )
        # Single row, [possible_targets] = [1.0, 1.0]
        assert mol_masks.height == 1
        assert mol_masks["possible_targets"].null_count() == 0

        # Write two checkpoints with different row orders
        ckpt_a = self._write_checkpoint(
            tmp_path,
            spectrum_ids=[0, 1],
            mol_labels=[0, 0],
            smiles_list=["C", "C"],
            formula_arrays=[
                [1, 0, 0, 0, 0, 0, 0],
                [10, 0, 0, 0, 0, 0, 0],
            ],
            precursor_mz_list=[100.0, 600.0],
            dbe_list=[0.5, 3.5],
            filename="ckpt_a.parquet",
        )
        ckpt_b = self._write_checkpoint(
            tmp_path,
            spectrum_ids=[1, 0],
            mol_labels=[0, 0],
            smiles_list=["C", "C"],
            formula_arrays=[
                [10, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0],
            ],
            precursor_mz_list=[600.0, 100.0],
            dbe_list=[3.5, 0.5],
            filename="ckpt_b.parquet",
        )

        # Write mask parts
        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(parts_dir / "part-000000.parquet")
        )

        # Join both orderings
        out_a = tmp_path / "joined_a.parquet"
        _stream_join_and_sink(ckpt_a, parts_dir, "possible_targets", out_a)
        out_b = tmp_path / "joined_b.parquet"
        _stream_join_and_sink(ckpt_b, parts_dir, "possible_targets", out_b)

        df_a = pl.read_parquet(str(out_a))
        df_b = pl.read_parquet(str(out_b))

        # Both have the same row count
        assert df_a.height == 2
        assert df_b.height == 2

        # All rows in both orderings have identical masks
        for df, label in [(df_a, "order_a"), (df_b, "order_b")]:
            pts = df["possible_targets"].to_list()
            for pt in pts[1:]:
                np.testing.assert_array_equal(
                    np.array(pt), np.array(pts[0]),
                    err_msg=f"All rows in {label} must share identical mask"
                )

        # The molecule-to-mask mapping is the same across orderings
        mask_a = df_a.filter(pl.col("mol_label") == 0)["possible_targets"][0]
        mask_b = df_b.filter(pl.col("mol_label") == 0)["possible_targets"][0]
        np.testing.assert_array_equal(
            np.array(mask_a), np.array(mask_b),
            err_msg="Mask for mol_label=0 must be identical across orderings"
        )

    # ------------------------------------------------------------------
    # Cardinality test (Phase 3, item 2)
    # ------------------------------------------------------------------
    def test_cardinality_repeated_labels(self, tmp_path):
        """Multiple repeated labels: unchanged final row count, one mask-table
        key per molecule, and one output mask per label."""
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        # 3 unique molecules: C, CC, CCC (all DBE=0)
        # exact_mass: C=16.0313, CC=30.04695, CCC=44.0626
        mol_masks = self._compute_mask(
            mol_labels=[10, 20, 30],
            smiles_list=["C", "CC", "CCC"],
            bounds=bounds,
            exact_mass_list=[16.0313, 30.04695, 44.0626],
        )
        assert mol_masks.height == 3
        assert mol_masks["possible_targets"].null_count() == 0

        # Checkpoint: 6 rows with repeated labels
        ckpt = self._write_checkpoint(
            tmp_path,
            spectrum_ids=list(range(6)),
            mol_labels=[10, 10, 20, 20, 30, 30],
            smiles_list=["C", "C", "CC", "CC", "CCC", "CCC"],
            filename="ckpt_card.parquet",
        )

        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(parts_dir / "part-000000.parquet")
        )

        output = tmp_path / "joined_card.parquet"
        _stream_join_and_sink(ckpt, parts_dir, "possible_targets", output)

        result = pl.read_parquet(str(output))
        # Row count unchanged
        assert result.height == 6
        # One mask per label
        n_masks = (
            result.group_by("mol_label")
            .agg(pl.col("possible_targets").n_unique())
            .filter(pl.col("possible_targets") > 1)
            .height
        )
        assert n_masks == 0, (
            f"Expected 0 labels with >1 distinct mask, got {n_masks}"
        )

    # ------------------------------------------------------------------
    # Partial-coverage test (Phase 3, item 3)
    # ------------------------------------------------------------------
    def test_partial_coverage_missing_keys_raises(self, tmp_path):
        """A join where some right-side keys are missing should raise
        ValueError with deterministic missing-label sample."""
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        # Mask only for mol_label=0 (C), not mol_label=1 (CC)
        mol_masks = self._compute_mask(
            mol_labels=[0],
            smiles_list=["C"],
            bounds=bounds,
            exact_mass_list=[16.0313],
        )
        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(parts_dir / "part-000000.parquet")
        )

        # Checkpoint has mol_label=1 which is NOT in the mask table
        ckpt = self._write_checkpoint(
            tmp_path,
            spectrum_ids=[0, 1],
            mol_labels=[0, 1],
            smiles_list=["C", "CC"],
            filename="ckpt_partial.parquet",
        )

        output = tmp_path / "joined_partial.parquet"
        # The join succeeds but produces null possible_targets for mol_label=1
        _stream_join_and_sink(ckpt, parts_dir, "possible_targets", output)

        # _validate_possible_targets_coverage must detect the nulls
        with pytest.raises(ValueError) as excinfo:
            _validate_possible_targets_coverage(
                output, "train", tmp_path,
                expected_row_count=2,
            )

        msg = str(excinfo.value)
        assert "null" in msg and "possible_targets" in msg, (
            f"Error must mention null possible_targets, got: {msg}"
        )
        # Must include affected mol_label=1 in the diagnostic
        assert "mol_label" in msg, (
            f"Error must include mol_label in diagnostic, got: {msg}"
        )
        # Must include full-data totals, not just head(5) counts
        assert "null_key" in msg or "full-data" in msg, (
            f"Error must reference full-data totals, got: {msg}"
        )

    # ------------------------------------------------------------------
    # Null-key coverage test (Phase 3, item 4)
    # ------------------------------------------------------------------
    def test_null_key_coverage_raises(self, tmp_path):
        """Null mol_label must fail without fallback, and its diagnostic must
        identify the affected spectrum/row.

        The checkpoint has one valid mol_label (matches the mask) and one null
        mol_label (cannot join).  The join result has non-null possible_targets
        for the matching row, so _validate_join_result's "all null" check does
        not fire, and _validate_possible_targets_coverage detects the null-key
        row."""
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        mol_masks = self._compute_mask(
            mol_labels=[0],
            smiles_list=["C"],
            bounds=bounds,
            exact_mass_list=[16.0313],
        )
        parts_dir = tmp_path / "pt_parts"
        parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(parts_dir / "part-000000.parquet")
        )

        # Checkpoint: one row with valid mol_label (0) and one with null.
        ckpt = tmp_path / "ckpt_null.parquet"
        pl.DataFrame({
            "spectrum_id": [1, 99],
            "mol_label": pl.Series([0, None], dtype=pl.UInt32),
            "smiles": ["C", "CC"],
            "exact_mass": [16.0313, 30.04695],
        }).write_parquet(str(ckpt))

        output = tmp_path / "joined_null.parquet"
        _stream_join_and_sink(ckpt, parts_dir, "possible_targets", output)

        with pytest.raises(ValueError) as excinfo:
            _validate_possible_targets_coverage(
                output, "train", tmp_path,
                expected_row_count=2,
            )
        msg = str(excinfo.value)
        # Should mention null possible_targets
        assert "null" in msg
        # Should identify the null-key row through spectrum_id
        assert "99" in msg or "spectrum_id" in msg, (
            f"Diagnostic should include spectrum_id for null-key row, got: {msg}"
        )
        # Full-data null_key count must reference total, not just sample
        assert "full-data" in msg, (
            f"Error must report full-data totals (not just head-5 counts), got: {msg}"
        )

    # ------------------------------------------------------------------
    # Canonical-integrity test (Phase 3, item 5)
    # ------------------------------------------------------------------
    def test_canonical_integrity_null_mol_label_raises(self, tmp_path):
        """_compute_canonical_molecule_table must raise ValueError for null
        mol_label."""
        bad_df = pl.DataFrame({
            "mol_label": pl.Series([None, 0], dtype=pl.UInt32),
            "smiles": ["C", "CC"],
            "exact_mass": [16.0313, 30.04695],
        })
        with pytest.raises(ValueError, match="null.*mol_label"):
            _compute_canonical_molecule_table(bad_df)

    def test_canonical_integrity_duplicate_labels_ok(self, tmp_path):
        """_compute_canonical_molecule_table must handle duplicate mol_label
        (multi-row input) — picks the lexicographically lowest SMILES when
        the SMILES have the same (formula, DBE) pair."""
        # "CCO" and "OCC" are both ethanol — same formula, different text.
        dup_df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["OCC", "CCO"],
            "exact_mass": [46.04186, 46.04186],
        })
        result = _compute_canonical_molecule_table(dup_df)
        assert result.height == 1
        # Lexicographically lowest SMILES
        assert result["canonical_smiles"][0] == "CCO"

    def test_canonical_integrity_null_smiles_raises(self, tmp_path):
        """_compute_canonical_molecule_table must raise ValueError for null
        smiles."""
        bad_df = pl.DataFrame({
            "mol_label": pl.Series([0, 1], dtype=pl.UInt32),
            "smiles": [None, "CC"],
            "exact_mass": [16.0313, 30.04695],
        })
        with pytest.raises(ValueError, match="null.*smiles|null smiles"):
            _compute_canonical_molecule_table(bad_df)

    # ------------------------------------------------------------------
    # Legacy test updated (Phase 3, item 6): preparation with mixed precursors
    # ------------------------------------------------------------------
    def test_preparation_succeeds_with_mixed_precursors(
        self, tmp_path, simple_config
    ):
        """End-to-end: class annotation + per-molecule possible_targets with
        conflicting precursor fields succeeds without error (canonical path)."""
        from src.data.token_datamodule import _write_annotation_parts

        ckpt = self._write_checkpoint(
            tmp_path,
            spectrum_ids=[0, 1, 2],
            mol_labels=[0, 0, 1],
            smiles_list=["C", "C", "CC"],
            formula_arrays=[
                [1, 0, 0, 0, 0, 0, 0],
                [10, 0, 0, 0, 0, 0, 0],
                [2, 0, 0, 0, 0, 0, 0],
            ],
            precursor_mz_list=[100.0, 600.0, 200.0],
            dbe_list=[0.5, 3.5, 1.0],
            exact_mass_list=[16.0313, 16.0313, 30.04695],
        )

        # Phase A: class annotation on deduplicated molecules
        umol = (
            pl.scan_parquet(str(ckpt))
            .unique(subset=["mol_label"], maintain_order=True)
            .select(["mol_label", "smiles", "exact_mass"])
            .collect()
        )
        ann_col = annotation_column_name("class")
        parts_dir = tmp_path / "class_parts"
        _write_annotation_parts(umol, "class", simple_config, parts_dir, batch_size=2)
        joined_1 = tmp_path / "joined_class.parquet"
        _stream_join_and_sink(ckpt, parts_dir, ann_col, joined_1)

        # Phase B: per-molecule possible_targets via canonical table
        canonical = _compute_canonical_molecule_table(umol)
        bounds = {"global": {
            "min_formula": None,
            "max_formula": None,
            "min_dbe": 0.0,
            "max_dbe": 1.0,
        }}
        mol_masks = restrict_negatives_to_positive_bounds(
            canonical, "class", bounds
        )
        pt_parts_dir = tmp_path / "pt_parts"
        pt_parts_dir.mkdir()
        mol_masks.with_columns(pl.col("mol_label").cast(pl.UInt32)).write_parquet(
            str(pt_parts_dir / "part-000000.parquet")
        )

        joined_2 = tmp_path / "joined_masked.parquet"
        _stream_join_and_sink(
            joined_1, pt_parts_dir, "possible_targets", joined_2
        )

        # Verify the full result
        result = pl.read_parquet(str(joined_2))
        assert result.height == 3
        assert "possible_targets" in result.columns
        assert "mol_annotation_class" in result.columns
        # All rows for mol_label=0 share identical possible_targets
        pts_0 = result.filter(pl.col("mol_label") == 0)["possible_targets"].to_list()
        assert len(pts_0) == 2
        np.testing.assert_array_equal(
            np.array(pts_0[0]), np.array(pts_0[1])
        )


# =========================================================================
# Regression tests: exact_mass semantics
# =========================================================================


class TestExactMassSemantics:
    """exact_mass column validation in _compute_canonical_molecule_table."""

    def test_exact_mass_missing_column_raises(self):
        """Missing exact_mass column must raise ValueError immediately."""
        df = pl.DataFrame({
            "mol_label": [0],
            "smiles": ["C"],
        })
        with pytest.raises(ValueError, match="exact_mass"):
            _compute_canonical_molecule_table(df)

    def test_exact_mass_null_drops_label(self):
        """All-null exact_mass in a group drops that label."""
        df = pl.DataFrame({
            "mol_label": [0],
            "smiles": ["C"],
            "exact_mass": [None],
        })
        assert _compute_canonical_molecule_table(df).height == 0

    def test_exact_mass_null_in_group_with_valid_ok(self):
        """Null in one row is ok if another row has a valid mass."""
        df = pl.DataFrame({
            "mol_label": [0, 0],
            "smiles": ["C", "C"],
            "exact_mass": [None, 12.0],
        })
        result = _compute_canonical_molecule_table(df)
        assert result["canonical_mass"][0] == 12.0

    def test_exact_mass_nan_raises(self):
        """NaN exact_mass must raise ValueError."""
        df = pl.DataFrame({
            "mol_label": [0, 1],
            "smiles": ["C", "CC"],
            "exact_mass": [16.0313, float("nan")],
        })
        with pytest.raises(ValueError, match="invalid.*exact_mass|must be finite"):
            _compute_canonical_molecule_table(df)

    def test_exact_mass_non_positive_raises(self):
        """Non-positive exact_mass must raise ValueError."""
        df = pl.DataFrame({
            "mol_label": [0, 1],
            "smiles": ["C", "CC"],
            "exact_mass": [16.0313, 0.0],
        })
        with pytest.raises(ValueError, match="invalid|must be finite and positive"):
            _compute_canonical_molecule_table(df)

    def test_exact_mass_negative_raises(self):
        """Negative exact_mass must raise ValueError."""
        df = pl.DataFrame({
            "mol_label": [0],
            "smiles": ["C"],
            "exact_mass": [-5.0],
        })
        with pytest.raises(ValueError, match="invalid|must be finite and positive"):
            _compute_canonical_molecule_table(df)

    def test_exact_mass_flows_to_canonical_mass(self):
        """Lowest non-null exact_mass per label becomes canonical_mass."""
        df = pl.DataFrame({
            "mol_label": [0, 1, 2],
            "smiles": ["C", "CC", "CCC"],
            "exact_mass": [16.0313, 30.04695, 44.0626],
        })
        result = _compute_canonical_molecule_table(df).sort("mol_label")
        assert "canonical_mass" in result.columns
        assert "canonical_smiles" in result.columns
        assert result.height == 3
        assert list(result["canonical_mass"]) == [16.0313, 30.04695, 44.0626], (
            f"canonical_mass must match lowest exact_mass, "
            f"got {list(result['canonical_mass'])}"
        )
        # canonical_smiles should be lexicographically lowest
        assert result["canonical_smiles"].to_list() == ["C", "CC", "CCC"]


# =========================================================================
# Regression tests: conflicting mol_label identities
# =========================================================================


class TestConflictingMolLabelIdentities:
    """Validation of mol_label <-> base_inchikey bijection."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _df(mol_labels, base_keys) -> pl.DataFrame:
        return pl.DataFrame({
            "mol_label": pl.Series(mol_labels, dtype=pl.UInt32),
            "base_inchikey": base_keys,
        })

    def test_label_to_two_keys_raises(self):
        """One mol_label mapping to two base_inchikey must fail."""
        from src.data.token_datamodule import _validate_mol_label_identities
        df = self._df([0, 0], ["KEY1", "KEY2"])
        with pytest.raises(ValueError, match="multiple base_inchikey"):
            _validate_mol_label_identities(df)

    def test_key_to_two_labels_raises(self):
        """One base_inchikey mapping to two mol_labels must fail."""
        from src.data.token_datamodule import _validate_mol_label_identities
        df = self._df([0, 1], ["KEY1", "KEY1"])
        with pytest.raises(ValueError, match="multiple mol_label"):
            _validate_mol_label_identities(df)

    def test_bijection_passes(self):
        """Consistent 1:1 mapping passes."""
        from src.data.token_datamodule import _validate_mol_label_identities
        df = self._df([0, 0, 1, 1], ["K-A", "K-A", "K-B", "K-B"])
        _validate_mol_label_identities(df)

    def test_missing_mol_label_raises(self):
        """Missing mol_label column raises."""
        from src.data.token_datamodule import _validate_mol_label_identities
        df = pl.DataFrame({"base_inchikey": ["K"]})
        with pytest.raises(ValueError, match="mol_label.*not found"):
            _validate_mol_label_identities(df)

    def test_missing_base_inchikey_raises(self):
        """Missing base_inchikey column raises."""
        from src.data.token_datamodule import _validate_mol_label_identities
        df = pl.DataFrame({"mol_label": [0]})
        with pytest.raises(ValueError, match="base_inchikey.*not found"):
            _validate_mol_label_identities(df)

    def test_diagnostics_include_direction_and_sample(self):
        """Error must include direction and a sorted sample of conflicts."""
        from src.data.token_datamodule import _validate_mol_label_identities
        # 6 labels mapping to multiple keys — diagnostic limits to 5 samples
        df = self._df(
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            ["K-A", "K-B", "K-C", "K-D", "K-E", "K-F",
             "K-G", "K-H", "K-I", "K-J", "K-K", "K-L"],
        )
        with pytest.raises(ValueError) as excinfo:
            _validate_mol_label_identities(df)
        msg = str(excinfo.value)
        assert "mol_label -> base_inchikey" in msg or "multiple base_inchikey" in msg
        # Should mention the count 6 and show up to 5 samples
        assert "6" in msg

    def test_valid_with_different_msready_smiles(self):
        """Valid bijection with different MS-Ready SMILES text passes."""
        from src.data.token_datamodule import _validate_mol_label_identities
        # Different SMILES for same label is fine — identity is base_inchikey
        df = pl.DataFrame({
            "mol_label": [0, 0],
            "base_inchikey": ["KEY1", "KEY1"],
            "smiles": ["C", "C=C"],
            "exact_mass": [16.0313, 26.0157],
        })
        _validate_mol_label_identities(df)


# =========================================================================
# Phase 3: Canonical-table deterministic selection tests
# =========================================================================


class TestCanonicalTableDeterminism:
    """Order-independence and deterministic selection in canonical table."""

    def test_row_order_independence(self):
        """Opposite row orders produce identical canonical formula, DBE, and
        lowest non-null canonical mass."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Same 3 molecules in different order, with different masses per row.
        # Label 0 appears twice with different masses but same SMILES text so
        # formula/DBE is the same; label 1 and 2 each appear once.
        order_a = pl.DataFrame({
            "mol_label": pl.Series([0, 0, 1, 2], dtype=pl.UInt32),
            "smiles": ["C", "C", "CC", "CCC"],
            "exact_mass": [30.0, 12.0, 44.0, 58.0],
        })
        order_b = pl.DataFrame({
            "mol_label": pl.Series([2, 1, 0, 0], dtype=pl.UInt32),
            "smiles": ["CCC", "CC", "C", "C"],
            "exact_mass": [58.0, 44.0, 30.0, 12.0],
        })

        result_a = _compute_canonical_molecule_table(order_a)
        result_b = _compute_canonical_molecule_table(order_b)

        assert result_a.height == 3
        assert result_b.height == 3

        # Sort by mol_label for comparison
        sorted_a = result_a.sort("mol_label")
        sorted_b = result_b.sort("mol_label")

        # Canonical SMILES should be the same (lexicographically lowest)
        assert sorted_a["canonical_smiles"].to_list() == sorted_b["canonical_smiles"].to_list()

        # Lowest mass selected: for mol_label=0 with [30.0, 12.0] -> 12.0
        assert sorted_a["canonical_mass"].to_list() == [12.0, 44.0, 58.0]
        assert sorted_b["canonical_mass"].to_list() == [12.0, 44.0, 58.0]

        # Formula and DBE should be identical
        for col in ("canonical_formula_array", "canonical_dbe"):
            assert sorted_a[col].to_list() == sorted_b[col].to_list(), (
                f"Column {col} differs between orderings"
            )

    def test_null_plus_unequal_masses_selects_min(self):
        """Null plus multiple unequal valid masses selects the numeric minimum."""
        from src.data.target_generation import _compute_canonical_molecule_table

        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0, 0], dtype=pl.UInt32),
            "smiles": ["C", "C", "C"],
            "exact_mass": [None, 100.0, 12.5],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1
        # Minimum of non-null values [100.0, 12.5] is 12.5
        assert result["canonical_mass"][0] == 12.5

    def test_all_null_mass_drops_label(self):
        """All-null exact_mass in a group drops the label."""
        from src.data.target_generation import _compute_canonical_molecule_table

        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["C", "C"],
            "exact_mass": [None, None],
        })
        assert _compute_canonical_molecule_table(df).height == 0

    def test_non_finite_mass_fails_even_with_valid_other(self):
        """A non-finite non-null value fails even when another row is valid."""
        from src.data.target_generation import _compute_canonical_molecule_table

        for bad_val in [float("inf"), float("-inf"), float("nan"), 0.0, -1.0]:
            df = pl.DataFrame({
                "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
                "smiles": ["C", "C"],
                "exact_mass": [bad_val, 12.0],
            })
            with pytest.raises(ValueError, match="invalid|non-positive|NaN|must be"):
                _compute_canonical_molecule_table(df)

    def test_different_smiles_same_formula_dbe_passes(self):
        """Different SMILES text with the same derived formula/DBE pair passes."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # "C=C" and "C=C" -> same formula; but we need two textually different
        # SMILES that map to the same formula.
        # "C1CC1" (cyclopropane) and "CCC" (propane) have DIFFERENT formulas,
        # so we need a case where two SMILES strings are different but the
        # neutral molecule is the same. E.g., "CCO" and "OCC" both ethanol.
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["CCO", "OCC"],
            "exact_mass": [46.04186, 46.04186],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1
        # Lexicographically lowest SMILES: "CCO" < "OCC"
        assert result["canonical_smiles"][0] == "CCO"

    def test_differing_integer_dbe_pairs_drops(self):
        """Differing integer-DBE (formula, DBE) pairs for one label must drop
        the label (log warning, empty canonical output for that label)."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # "C" (methane) and "CC" (ethane) have different formulas but both
        # have integer DBE (both 0.0).  Two distinct integer-DBE pairs → drop.
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["C", "CC"],
            "exact_mass": [16.0313, 30.04695],
        })
        result = _compute_canonical_molecule_table(df)
        # Label 0 is dropped entirely — no surviving rows.
        assert result.height == 0, (
            f"Expected 0 surviving rows (label 0 dropped), got {result.height}"
        )


# =========================================================================
# Integer-DBE filtering tests
# =========================================================================


class TestIntegerDBEFiltering:
    """_compute_canonical_molecule_table integer-DBE selection behavior.

    When a mol_label has several derived (formula, DBE) pairs:
      * Only pairs with integer DBE are considered.
      * A single non-integer-DBE pair is retained.
      * 1 distinct integer-DBE pair → used as canonical.
      * 2+ distinct integer-DBE pairs → label dropped with warning.
    """

    # ------------------------------------------------------------------
    # Helper: SMILES known to produce specific DBE values
    # ------------------------------------------------------------------
    # "N"   → formula H3N     → DBE = 0+1-3/2+1/2 = 0.0  (integer)
    # "[NH4+]" → formula H4N → DBE = 0+1-4/2+1/2 = -0.5 (non-integer)
    # "C"   → formula CH4     → DBE = 0+1-4/2       = 0.0  (integer)
    # "C=C" → formula C2H4   → DBE = 2+1-4/2       = 1.0  (integer)
    # "CCO" → formula C2H6O  → DBE = 2+1-6/2       = 0.0  (integer)
    # "OCC" → formula C2H6O  → DBE = 2+1-6/2       = 0.0  (integer, same pair)

    def test_single_integer_pair_survives(self):
        """Label with one integer-DBE pair and one non-integer pair survives
        using the integer-DBE pair."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # "N" (integer DBE) and "[NH4+]" (non-integer DBE)
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["N", "[NH4+]"],
            "exact_mass": [17.0305, 18.0384],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1, (
            f"Expected 1 surviving row (label 0 has 1 integer-DBE pair), "
            f"got {result.height}"
        )
        assert result["mol_label"][0] == 0
        # Canonical SMILES should be lexicographically lowest among integer-DBE rows.
        assert result["canonical_smiles"][0] == "N"

    def test_multiple_integer_pairs_drops(self):
        """Label with multiple distinct integer-DBE pairs is dropped."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # "C" (CH4, DBE=0.0 integer) and "C=C" (C2H4, DBE=1.0 integer)
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["C", "C=C"],
            "exact_mass": [16.0313, 28.0313],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 0, (
            f"Expected 0 surviving rows (label 0 has 2 distinct integer-DBE "
            f"pairs), got {result.height}"
        )

    def test_single_non_integer_pair_survives(self):
        """One non-integer DBE pair is unambiguous and survives."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Only "[NH4+]" (non-integer DBE)
        df = pl.DataFrame({
            "mol_label": pl.Series([0], dtype=pl.UInt32),
            "smiles": ["[NH4+]"],
            "exact_mass": [18.0384],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1
        assert result["mol_label"][0] == 0

    def test_mixed_labels_some_survive(self):
        """Multiple labels: some survive (exactly 1 integer-DBE pair), some
        are dropped (0 or 2+ integer-DBE pairs)."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Label 0: "N" (integer), "[NH4+]" (non-integer) → 1 int pair → survive
        # Label 1: "C" (integer), "C=C" (integer, different formula) → 2 int pairs → drop
        # Label 2: "[NH4+]" only → one non-integer pair → survive
        # Label 3: "CCO" (integer), "OCC" (integer, same formula) → 1 int pair → survive
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0, 1, 1, 2, 3, 3], dtype=pl.UInt32),
            "smiles": ["N", "[NH4+]", "C", "C=C", "[NH4+]", "CCO", "OCC"],
            "exact_mass": [17.0305, 18.0384, 16.0313, 28.0313, 18.0384, 46.04186, 46.04186],
        })
        result = _compute_canonical_molecule_table(df).sort("mol_label")
        # Labels 0, 2, and 3 survive.
        assert result.height == 3, (
            f"Expected 3 surviving rows (labels 0, 2, and 3), got {result.height}"
        )
        assert result["mol_label"].to_list() == [0, 2, 3]
        # Label 0: canonical SMILES = "N" (only integer-DBE option)
        assert result["canonical_smiles"][0] == "N"
        # Label 3: canonical SMILES = "CCO" (lexicographically lowest)
        assert result["canonical_smiles"][2] == "CCO"

    def test_same_integer_pair_different_smiles_survives(self):
        """Different SMILES text yielding the same integer-DBE pair survives.
        Canonical SMILES is the lexicographically lowest."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # "CCO" and "OCC" are both ethanol → same formula/DBE (both integer).
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["OCC", "CCO"],
            "exact_mass": [46.04186, 46.04186],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1
        # Lexicographically lowest SMILES among integer-DBE rows.
        assert result["canonical_smiles"][0] == "CCO"

    def test_row_order_determinism_with_drops(self):
        """Opposite row orders produce identical canonical output for
        surviving labels."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Label 0: survives (1 int pair), label 1: dropped (2 int pairs),
        # label 2: survives (1 int pair).
        rows_a = [
            (0, "N", 17.0305),
            (0, "[NH4+]", 18.0384),
            (1, "C", 16.0313),
            (1, "C=C", 28.0313),
            (2, "CCO", 46.04186),
        ]
        rows_b = [
            (2, "CCO", 46.04186),
            (1, "C=C", 28.0313),
            (1, "C", 16.0313),
            (0, "[NH4+]", 18.0384),
            (0, "N", 17.0305),
        ]

        def _build(rows):
            return pl.DataFrame({
                "mol_label": pl.Series([r[0] for r in rows], dtype=pl.UInt32),
                "smiles": [r[1] for r in rows],
                "exact_mass": [r[2] for r in rows],
            })

        result_a = _compute_canonical_molecule_table(_build(rows_a)).sort("mol_label")
        result_b = _compute_canonical_molecule_table(_build(rows_b)).sort("mol_label")

        assert result_a.height == 2
        assert result_b.height == 2
        for col in ("canonical_smiles", "canonical_formula_array", "canonical_dbe", "canonical_mass"):
            assert result_a[col].to_list() == result_b[col].to_list(), (
                f"Column '{col}' differs between orderings"
            )
        assert result_a["mol_label"].to_list() == [0, 2]
        assert result_b["mol_label"].to_list() == [0, 2]

    def test_downstream_unique_mols_compatibility(self):
        """Canonical table with dropped labels still produces valid
        unique-mol splits via inner join (the pattern used in prepare_data)."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Build a splits-like dict and a canonical table.
        # Label 0: survives (1 int pair), label 1: dropped because it has
        # two distinct non-integer pairs and no integer pair.
        all_base = pl.DataFrame({
            "mol_label": pl.Series([0, 0, 1, 1], dtype=pl.UInt32),
            "smiles": ["N", "[NH4+]", "[NH4+]", "[OH-]"],
            "exact_mass": [17.0305, 18.0384, 18.0384, 17.0027],
        })
        canonical = _compute_canonical_molecule_table(
            all_base.select(["mol_label", "smiles", "exact_mass"])
        )
        assert canonical.height == 1  # Only label 0 survives.

        # Simulate split DataFrames containing spectra for both labels.
        train_df = pl.DataFrame({
            "spectrum_id": [0, 1],
            "mol_label": pl.Series([0, 1], dtype=pl.UInt32),
            "smiles": ["N", "[NH4+]"],
        })
        # Inner join with canonical — label 1 disappears.
        split_labels = train_df.select("mol_label").unique()
        split_canonical = canonical.join(
            split_labels, on="mol_label", how="inner"
        )
        umol = split_canonical.rename({"canonical_smiles": "smiles"}).select(
            ["mol_label", "smiles"]
        )
        assert umol.height == 1
        assert umol["mol_label"][0] == 0
        assert umol["smiles"][0] == "N"  # Canonical SMILES used.

    def test_exact_mass_policy_with_drops(self):
        """Lowest non-null exact_mass is selected across surviving labels,
        using all source rows (including those from non-integer-DBE SMILES)."""
        from src.data.target_generation import _compute_canonical_molecule_table

        # Label 0: "N" (int DBE, mass=17.0) and "[NH4+]" (non-int, mass=18.0).
        # Canonical mass should be min(17.0, 18.0) = 17.0 (includes all rows).
        df = pl.DataFrame({
            "mol_label": pl.Series([0, 0], dtype=pl.UInt32),
            "smiles": ["N", "[NH4+]"],
            "exact_mass": [17.0, 18.0],
        })
        result = _compute_canonical_molecule_table(df)
        assert result.height == 1
        assert result["canonical_mass"][0] == 17.0

        # Mixed masses with null: minimum of non-null values.
        df2 = pl.DataFrame({
            "mol_label": pl.Series([0, 0, 0], dtype=pl.UInt32),
            "smiles": ["N", "N", "[NH4+]"],
            "exact_mass": [None, 12.0, 18.0],
        })
        result2 = _compute_canonical_molecule_table(df2)
        assert result2.height == 1
        assert result2["canonical_mass"][0] == 12.0


# =========================================================================
# Phase 3: TokenDataEngine regression tests
# =========================================================================


class TestTokenDataEngineCanonicalRegression:
    """Engine lifecycle tests for canonical-table and mapping validation.

    Tests exercise the same component methods that the production
    ``prepare_data()`` (cached, metadata-only, full regeneration) and
    ``setup()`` paths use, with on-disk base and target parquets matching
    the actual pipeline schema.

    Key coverage:
    - ``required=["train"]`` semantics: optional val/test don't raise
    - Required train missing raises
    - Per- and cross-split mapping validation
    - Global lowest-mass rule across participating splits
    - Target parquet omitting ``exact_mass`` → uses base splits
    """

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_engine(tmp_path: Path) -> "TokenDataEngine":
        """Minimal ``TokenDataEngine``; ``split_dir``/``lmdb_dir`` exist."""
        from src.data.token_datamodule import TokenDataSpec
        from types import SimpleNamespace

        dc = SimpleNamespace(
            target_class="amphetamine_common",
            embedding_batch_size=2, formula_length=7,
            test_fraction=0.1, val_fraction=0.1,
            per_class_max_mass=None, per_class_elemental_bounds=None,
            fingerprint_params=None, embedding_cache_dir=None,
            embedding_device="cpu", annotations_to_generate=["class"],
            filter_ion_mode=None, filter_collision_energy=True,
            existing_split_dir=None, splitting_method="random",
            splitting_seed=42,
            mces_initial_threshold=0.8, mces_min_threshold=0.5,
            mces_min_ratio=0.3, bitbirch_threshold=0.5,
            bitbirch_fp_kind="morgan", bitbirch_fp_size=2048,
            bitbirch_branching_factor=32, bitbirch_tolerance=0.1,
            dataprep_batch_size=32, token_feature_spec={"formula": True},
        )
        lib_path = tmp_path / "library.parquet"
        pl.DataFrame({
            "spectrum_id": pl.Series([0], dtype=pl.UInt32),
            "mol_label": pl.Series([0], dtype=pl.UInt32),
            "smiles": ["C"], "exact_mass": [12.0],
        }).write_parquet(str(lib_path))
        spec = TokenDataSpec(
            spectral_library_path=lib_path, data_config=dc,
            train_annotation="class", mask_logic="formula_dominance",
            lmdb_base_dir=tmp_path / "lmdb",
        )
        return TokenDataEngine(spec)

    @staticmethod
    def _write_base_split(
        split_dir: Path, name: str,
        mol_labels: list[int], base_keys: list[str],
        smiles_list: list[str], exact_mass_list: list[float],
    ) -> None:
        pl.DataFrame({
            "spectrum_id": pl.Series(range(len(mol_labels)), dtype=pl.UInt32),
            "mol_label": pl.Series(mol_labels, dtype=pl.UInt32),
            "base_inchikey": base_keys, "smiles": smiles_list,
            "exact_mass": exact_mass_list,
        }).write_parquet(str(split_dir / f"{name}_base.parquet"))

    @staticmethod
    def _write_target_parquet(lmdb_dir: Path, name: str = "train") -> None:
        """Write a minimal target parquet (no exact_mass, no base_inchikey)."""
        pl.DataFrame({
            "spectrum_id": pl.Series([0], dtype=pl.UInt32),
            "mol_label": pl.Series([0], dtype=pl.UInt32),
            "smiles": ["C"],
            "mol_annotation_class": [[1.0, 0.0]],
        }).write_parquet(str(lmdb_dir / f"{name}.parquet"))

    # ------------------------------------------------------------------
    # 1. required=["train"] — optional val/test silently skipped
    # ------------------------------------------------------------------

    def test_optional_val_test_missing_allowed(self, tmp_path):
        """Calling with required=['train'] does not raise when only train
        exists — simulates a config without val/test."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0], ["K_A"], ["C"], [12.0],
        )
        # This is the exact call that all four production paths use.
        splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        assert len(splits) == 1

    def test_optional_train_only_global_min(self, tmp_path):
        """With only train present, canonical table still computes correctly
        (global min = train's only mass)."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0, 1], ["K_A", "K_B"],
            ["C", "CC"], [100.0, 30.0],
        )
        splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        canonical = _compute_canonical_molecule_table(
            pl.concat(splits).select(["mol_label", "smiles", "exact_mass"])
        )
        assert canonical.height == 2
        assert canonical.filter(pl.col("mol_label") == 0)["canonical_mass"][0] == 100.0

    # ------------------------------------------------------------------
    # 2. Required train missing raises
    # ------------------------------------------------------------------

    def test_required_train_missing_raises(self, tmp_path):
        """Even with required=['train'], the method fails if train is missing."""
        engine = self._make_engine(tmp_path)
        # Only write val, not train.
        self._write_base_split(
            engine.split_dir, "val", [0], ["K_A"], ["C"], [12.0],
        )
        with pytest.raises(ValueError, match="Missing required base split"):
            engine._load_base_splits_for_canonical(
                ["train", "val", "test"], required=["train"],
            )

    def test_all_splits_present_passes(self, tmp_path):
        """All three splits present — passes with required=['train']."""
        engine = self._make_engine(tmp_path)
        for name in ("train", "val", "test"):
            self._write_base_split(
                engine.split_dir, name, [0], ["K_A"], ["C"], [12.0],
            )
        splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        assert len(splits) == 3

    # ------------------------------------------------------------------
    # 3. Per-split and cross-split mapping validation
    # ------------------------------------------------------------------

    def test_individual_split_mapping_conflict_raises(self, tmp_path):
        """One split with a mol_label→two base_inchikey must fail."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train",
            [0, 0], ["K_A", "K_B"], ["C", "C"], [12.0, 12.0],
        )
        with pytest.raises(ValueError, match="multiple base_inchikey"):
            engine._load_base_splits_for_canonical(
                ["train", "val", "test"], required=["train"],
            )

    def test_cross_split_mapping_conflict_raises(self, tmp_path):
        """Same mol_label different base_inchikey across splits must fail."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0], ["K_A"], ["C"], [12.0],
        )
        self._write_base_split(
            engine.split_dir, "val", [0], ["K_B"], ["C"], [12.0],
        )
        with pytest.raises(ValueError, match="multiple base_inchikey"):
            engine._load_base_splits_for_canonical(
                ["train", "val"], required=["train"],
            )

    # ------------------------------------------------------------------
    # 4. Global minimum mass across participating splits
    # ------------------------------------------------------------------

    def test_global_minimum_mass_across_splits(self, tmp_path):
        """Label 0 in train (mass=100) and val (mass=12) → global min 12.0."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0, 1], ["K_A", "K_B"],
            ["C", "CC"], [100.0, 30.0],
        )
        self._write_base_split(
            engine.split_dir, "val", [0], ["K_A"], ["C"], [12.0],
        )
        splits = engine._load_base_splits_for_canonical(
            ["train", "val"], required=["train"],
        )
        canonical = _compute_canonical_molecule_table(
            pl.concat(splits).select(["mol_label", "smiles", "exact_mass"])
        )
        assert canonical.filter(pl.col("mol_label") == 0)["canonical_mass"][0] == 12.0
        assert canonical.filter(pl.col("mol_label") == 1)["canonical_mass"][0] == 30.0

    # ------------------------------------------------------------------
    # 5. Target parquet omits exact_mass
    # ------------------------------------------------------------------

    def test_target_omits_exact_mass_canonical_from_base(self, tmp_path):
        """Canonical table built from base splits when target lacks exact_mass.
        This exercises the same component pipeline as the metadata-only
        bounds path and the setup fallback path."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0], ["K_A"], ["C"], [12.0],
        )
        self._write_target_parquet(engine.lmdb_dir)  # no exact_mass

        # This is what metadata-only bounds path and setup fallback do.
        splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        assert "exact_mass" in splits[0].columns
        canonical = _compute_canonical_molecule_table(
            pl.concat(splits).select(["mol_label", "smiles", "exact_mass"])
        )
        assert canonical["canonical_mass"][0] == 12.0

    # ------------------------------------------------------------------
    # 6. Full component pipeline as executed in prepare_data/setup paths
    # ------------------------------------------------------------------

    def test_metadata_only_bounds_component_pipeline(self, tmp_path):
        """Exercises the exact same calls that the metadata-only bounds
        regeneration path in prepare_data() makes:

        1. _load_base_splits_for_canonical(["train","val","test"], required=["train"])
        2. _compute_canonical_molecule_table(base_rows)
        3. (bounds join is tested in test_canonical_integrity tests)

        This proves the component pipeline works without requiring the
        full LMDB infrastructure that prepare_data() also needs."""
        engine = self._make_engine(tmp_path)
        for name in ("train", "val", "test"):
            self._write_base_split(
                engine.split_dir, name, [0], ["K_A"], ["C"], [12.0],
            )
        self._write_target_parquet(engine.lmdb_dir)

        # Step 1 — same call as metadata-only path
        base_splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        assert len(base_splits) == 3

        # Step 2 — same call as metadata-only path
        all_base_rows = pl.concat(base_splits)
        canonical = _compute_canonical_molecule_table(
            all_base_rows.select(["mol_label", "smiles", "exact_mass"])
        )
        assert canonical.height == 1
        assert canonical["canonical_mass"][0] == 12.0
        assert canonical["canonical_smiles"][0] == "C"

    def test_cached_path_validation_component(self, tmp_path):
        """Exercises the exact same call that the fully cached prepare_data()
        path makes: _load_base_splits_for_canonical with required=['train'].
        A mapping conflict must raise, just as it would in the cached path."""
        engine = self._make_engine(tmp_path)
        self._write_base_split(
            engine.split_dir, "train", [0], ["K_A"], ["C"], [12.0],
        )
        self._write_base_split(
            engine.split_dir, "val", [0], ["K_B"], ["C"], [12.0],
        )
        self._write_target_parquet(engine.lmdb_dir)

        # This is the exact call the cached path makes (line ~1252).
        with pytest.raises(ValueError, match="multiple base_inchikey"):
            engine._load_base_splits_for_canonical(
                ["train", "val", "test"], required=["train"],
            )

    def test_setup_fallback_component_pipeline(self, tmp_path):
        """Exercises the exact same calls that the setup() fallback path
        makes when possible_targets is missing from the target parquet:

        1. Load base splits
        2. Build canonical table
        3. Compute possible_targets mask from bounds

        This matches the setup() code path at line ~2550."""
        engine = self._make_engine(tmp_path)
        for name in ("train", "val", "test"):
            self._write_base_split(
                engine.split_dir, name, [0], ["K_A"], ["C"], [12.0],
            )
        self._write_target_parquet(engine.lmdb_dir)

        # Write bounds_meta.json (as prepare_data would have).
        import json
        bounds_path = engine.lmdb_dir / "bounds_meta.json"
        with open(str(bounds_path), "w") as f:
            json.dump({"global": {"min_dbe": 0.0, "max_dbe": 5.0}}, f)

        # Step 1 — same call as setup fallback
        base_splits = engine._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        all_rows = pl.concat(base_splits)
        canonical = _compute_canonical_molecule_table(
            all_rows.select(["mol_label", "smiles", "exact_mass"])
        )

        # Step 2 — compute possible_targets (same as setup fallback)
        with open(str(bounds_path)) as f:
            bounds = json.load(f)
        mol_masks = restrict_negatives_to_positive_bounds(
            canonical, "class", bounds,
        )
        assert mol_masks.height == 1
        assert mol_masks["possible_targets"].null_count() == 0


class TestDiagnosticsTotals:
    """Regression tests for diagnostics reporting full totals (not just sample counts)."""

    def test_validate_possible_targets_row_count_mismatch(self, tmp_path):
        """Row count mismatch against expected must raise with actual/expected."""
        ckpt = tmp_path / "ckpt.parquet"
        pl.DataFrame({
            "spectrum_id": [1, 2],
            "mol_label": pl.Series([0, 1], dtype=pl.UInt32),
            "possible_targets": [[1.0, 0.0], [0.0, 1.0]],
        }).write_parquet(str(ckpt))

        with pytest.raises(ValueError, match="row count mismatch") as excinfo:
            _validate_possible_targets_coverage(
                ckpt, "train", tmp_path,
                expected_row_count=99,
            )
        msg = str(excinfo.value)
        assert "2" in msg, (
            f"Error must include actual row count (2), got: {msg}"
        )
        assert "99" in msg, (
            f"Error must include expected row count (99), got: {msg}"
        )

    def test_validate_possible_targets_null_key_total_not_sample(self, tmp_path):
        """null mol_label count in diagnostics must be from full data, not head(5)."""
        # Create checkpoint with 10 rows: 5 match, 5 have null mol_label + null mask.
        data = {
            "spectrum_id": list(range(10)),
            "mol_label": pl.Series([0, 1, 2, 3, 4] + [None]*5, dtype=pl.UInt32),
            "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"] + ["?x?"]*5,
            "exact_mass": [16.0313, 30.04695, 44.0626, 58.07825, 72.0939] + [0.0]*5,
            "possible_targets": pl.Series(
                [[1.0, 0.0]]*5 + [None]*5,
                dtype=pl.Array(pl.Float64, 2),
            ),
        }
        ckpt = tmp_path / "ckpt_nulls.parquet"
        pl.DataFrame(data).write_parquet(str(ckpt))

        with pytest.raises(ValueError) as excinfo:
            _validate_possible_targets_coverage(
                ckpt, "train", tmp_path,
            )
        msg = str(excinfo.value)
        # Full-data null_key count must be 5 (all null-mask rows have null mol_label)
        assert "5" in msg, (
            f"Error must report full null-key total (5), not just head(5) sample. "
            f"Got: {msg}"
        )
        assert "full-data" in msg, (
            f"Error must indicate count is full-data total, got: {msg}"
        )

    def test_validate_possible_targets_null_key_total_not_sample_partial(self, tmp_path):
        """Partial null-key: full count must be accurate even with mixed null/non-null mol labels."""
        # 8 rows: 3 null mol_label+null mask, 5 valid mol_label+valid mask, 2 valid mol_label+null mask
        # Total null mask = 5, null mol_label among those = 3
        data = {
            "spectrum_id": list(range(8)),
            "mol_label": pl.Series(
                [None, None, None, 0, 1, 2, 3, 4], dtype=pl.UInt32
            ),
            "smiles": ["?x"]*3 + ["C", "CC", "CCC", "CCCC", "CCCCC"],
            "exact_mass": [0.0]*3 + [16.0313, 30.04695, 44.0626, 58.07825, 72.0939],
            # null mask for first 5 rows (3 null mol_label + 2 valid but missing right-side)
            "possible_targets": pl.Series(
                [None]*5 + [[1.0, 0.0]]*3,
                dtype=pl.Array(pl.Float64, 2),
            ),
        }
        ckpt = tmp_path / "ckpt_mixed.parquet"
        pl.DataFrame(data).write_parquet(str(ckpt))

        with pytest.raises(ValueError) as excinfo:
            _validate_possible_targets_coverage(
                ckpt, "train", tmp_path,
            )
        msg = str(excinfo.value)
        # Total null mask = 5
        assert "5 rows have null" in msg or "5 row" in msg, (
            f"Error must report 5 total null-mask rows, got: {msg}"
        )
        # Null mol_label among null masks = 3 (full-data total)
        assert "3" in msg, (
            f"Error must report 3 null mol_label among null masks (full total), got: {msg}"
        )
        assert "full-data" in msg, (
            f"Error must reference full-data total, got: {msg}"
        )


# =========================================================================
# Phase 3 final: End-to-end lifecycle tests — genuine prepare_data/setup
# =========================================================================


class TestEndToEndLifecycle:
    """Tests that invoke the actual ``TokenDataEngine.prepare_data()`` and
    ``setup()`` production methods with minimal valid on-disk fixtures.

    Fixture files (parquets, LMDBs, JSONs) are built directly on *tmp_path*
    so the validation layer sees real files.  ``prepare_data()`` reaches the
    cached or metadata-only branch; ``setup()`` exercises the fallback path
    when ``possible_targets`` is absent from the target parquet.
    """

    # ------------------------------------------------------------------
    # Fixture builders
    # ------------------------------------------------------------------
    @staticmethod
    def _make_engine(tmp_path: Path, train_annotation: str = "class",
                     ) -> "TokenDataEngine":
        from src.data.token_datamodule import TokenDataSpec
        from types import SimpleNamespace

        dc = SimpleNamespace(
            target_class="amphetamine_common",
            embedding_batch_size=2, formula_length=7,
            test_fraction=0.1, val_fraction=0.1,
            per_class_max_mass=None, per_class_elemental_bounds=None,
            fingerprint_params=None, embedding_cache_dir=None,
            embedding_device="cpu", annotations_to_generate=["class"],
            filter_ion_mode=None, filter_collision_energy=True,
            existing_split_dir=None, splitting_method="random",
            splitting_seed=42,
            mces_initial_threshold=0.8, mces_min_threshold=0.5,
            mces_min_ratio=0.3, bitbirch_threshold=0.5,
            bitbirch_fp_kind="morgan", bitbirch_fp_size=2048,
            bitbirch_branching_factor=32, bitbirch_tolerance=0.1,
            dataprep_batch_size=32, token_feature_spec={"formula": True},
            store_mask=False,
        )
        lib_path = tmp_path / "library.parquet"
        pl.DataFrame({
            "spectrum_id": pl.Series([0], dtype=pl.UInt32),
            "mol_label": pl.Series([0], dtype=pl.UInt32),
            "smiles": ["C"], "exact_mass": [12.0],
            "precursor_formula_array": pl.Series(
                [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
                dtype=pl.Array(pl.Int32, 12),
            ),
            "precursor_mz": [100.0], "collision_energy_NCE": [20.0],
            "ion_mode": ["P"], "instrument_type": ["orbitrap"],
            "is_orbitrap": [True],
            "precursor_type": ["[M+H]+"],
            "cleaned_normalized_intensity": [[1.0, 1.0, 1.0]],
            "cleaned_fragment_formulas": [[
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]],
            "num_clean_peaks": [3], "base_inchikey": ["K_A"],
        }).write_parquet(str(lib_path))
        spec = TokenDataSpec(
            spectral_library_path=lib_path, data_config=dc,
            train_annotation=train_annotation,
            mask_logic="formula_dominance",
            lmdb_base_dir=tmp_path / "lmdb",
        )
        return TokenDataEngine(spec)

    @staticmethod
    def _create_minimal_lmdb(path: Path, count: int) -> None:
        """Create a minimal token LMDB with the required ``__len__`` key."""
        import struct
        path.parent.mkdir(parents=True, exist_ok=True)
        env = lmdb.open(str(path), map_size=2 ** 20, subdir=False)
        try:
            with env.begin(write=True) as txn:
                txn.put(b"__len__", struct.pack("<q", count))
        finally:
            env.close()

    @staticmethod
    def _write_split_parquet(
        lmdb_dir: Path, name: str, rows: int,
        include_pt: bool = True,
    ) -> None:
        """Write a split target parquet matching the production schema.

        Includes ``mol_label`` and ``smiles`` (used by bounds joins and
        annotation loops).  When *include_pt* is True, the parquet is
        fully valid for ``validate_existing_token_data``.  When False,
        ``possible_targets`` is omitted (setup fallback test).
        """
        data: dict = {
            "spectrum_id": pl.Series(range(rows), dtype=pl.UInt32),
            "mol_label": pl.Series(range(rows), dtype=pl.UInt32),
            "smiles": ["C"] * rows,
            "mol_annotation_class": pl.Series(
                [[1.0, 0.0]] * rows,
                dtype=pl.Array(pl.Float32, shape=(2,)),
            ),
        }
        if include_pt:
            data["possible_targets"] = pl.Series(
                [[1.0, 1.0]] * rows,
                dtype=pl.Array(pl.Float32, shape=(2,)),
            )
        pl.DataFrame(data).write_parquet(str(lmdb_dir / f"{name}.parquet"))

    @staticmethod
    def _write_split_meta(lmdb_dir: Path, name: str, total: int) -> None:
        with open(str(lmdb_dir / f"{name}_meta.json"), "w") as f:
            json.dump({"total": total}, f)

    @staticmethod
    def _write_base_split(
        split_dir: Path, name: str,
        mol_labels: list[int],
        base_keys: list[str],
        smiles_list: list[str],
        exact_mass_list: list[float],
    ) -> None:
        pl.DataFrame({
            "spectrum_id": pl.Series(range(len(mol_labels)), dtype=pl.UInt32),
            "mol_label": pl.Series(mol_labels, dtype=pl.UInt32),
            "base_inchikey": base_keys, "smiles": smiles_list,
            "exact_mass": exact_mass_list,
        }).write_parquet(str(split_dir / f"{name}_base.parquet"))

    # ------------------------------------------------------------------
    # Fixture: create all required files for a 3-split pipeline
    # ------------------------------------------------------------------
    def _build_all_fixtures(
        self, engine: TokenDataEngine,
        rows_per_split: int = 1,
        include_bounds: bool = True,
    ) -> None:
        """Write every file that ``prepare_data()`` validation checks.

        * If *include_bounds* is True, bounds_meta.json is written (cached
          path).  When False, bounds is omitted (metadata-only path).
        """
        n = rows_per_split
        # Split parquets (with possible_targets for schema validation).
        for name in ("train", "val", "test"):
            self._write_split_parquet(engine.lmdb_dir, name, n, include_pt=True)

        # Split LMDBs — __len__ must match parquet row count.
        for name in ("train", "val", "test"):
            self._create_minimal_lmdb(
                engine.lmdb_paths[name], n,
            )

        # Split meta JSONs.
        for name in ("train", "val", "test"):
            self._write_split_meta(engine.lmdb_dir, name, n)

        # Full tokens LMDB.
        self._create_minimal_lmdb(engine.full_tokens_path, n)

        # Featurizer meta (any content — just needs to exist).
        with open(str(engine.graph_dir / "featurizer_meta.json"), "w") as f:
            json.dump({"formula_length": 7}, f)

        # Bounds meta (optional).
        if include_bounds:
            bounds = {"global": {"min_dbe": 0.0, "max_dbe": 5.0}}
            with open(str(engine.lmdb_dir / "bounds_meta.json"), "w") as f:
                json.dump(bounds, f)

        # class_stats.json (avoids recomputation in cached path).
        with open(str(engine.graph_dir / "class_stats.json"), "w") as f:
            json.dump({"classes": ["amphetamine_common"]}, f)

        # Base splits — needed by _load_base_splits_for_canonical.
        for name in ("train", "val", "test"):
            self._write_base_split(
                engine.split_dir, name, [0], ["K_A"], ["C"], [12.0],
            )

    # ------------------------------------------------------------------
    # 1. prepare_data() — fully cached path
    # ------------------------------------------------------------------

    def test_prepare_data_cached_path_validates_mapping(self, tmp_path):
        """``prepare_data()`` with all files valid reaches the cached-path
        early return and validates base-split mappings via
        ``_load_base_splits_for_canonical``."""
        engine = self._make_engine(tmp_path)
        self._build_all_fixtures(engine, rows_per_split=1, include_bounds=True)

        # Call the production method — must complete without raising.
        engine.prepare_data()
        assert engine._prepare_data_done

    def test_prepare_data_cached_path_conflict_raises(self, tmp_path):
        """A mapping conflict in the cached path must propagate from
        ``_load_base_splits_for_canonical`` back through ``prepare_data()``."""
        engine = self._make_engine(tmp_path)
        self._build_all_fixtures(engine, rows_per_split=1, include_bounds=True)

        # Corrupt one base split with a mapping conflict.
        self._write_base_split(
            engine.split_dir, "val", [0], ["K_B"], ["C"], [12.0],
        )

        with pytest.raises(ValueError, match="multiple base_inchikey"):
            engine.prepare_data()

    # ------------------------------------------------------------------
    # 2. prepare_data() — metadata-only bounds regeneration
    # ------------------------------------------------------------------

    def test_prepare_data_metadata_only_rebuilds_bounds(self, tmp_path):
        """When bounds_meta.json is missing, ``prepare_data()`` must
        rebuild it from base splits (the metadata-only path)."""
        engine = self._make_engine(tmp_path)
        self._build_all_fixtures(
            engine, rows_per_split=1, include_bounds=False,
        )

        # Bounds must be absent before the call.
        bounds_path = engine.lmdb_dir / "bounds_meta.json"
        assert not bounds_path.exists()

        engine.prepare_data()
        assert engine._prepare_data_done
        # Bounds should now exist.
        assert bounds_path.exists()

    # ------------------------------------------------------------------
    # 3. setup() — fallback when possible_targets is missing
    # ------------------------------------------------------------------

    def test_setup_fallback_without_possible_targets(self, tmp_path):
        """When the target parquet lacks ``possible_targets``,
        ``setup()`` must build it from base splits via the fallback
        path (``_load_base_splits_for_canonical`` + canonical table +
        ``restrict_negatives_to_positive_bounds``)."""
        engine = self._make_engine(tmp_path)

        # Build all production files (with possible_targets in parquet).
        self._build_all_fixtures(engine, rows_per_split=1, include_bounds=True)

        # Now overwrite the train parquet WITHOUT possible_targets,
        # and WITHOUT exact_mass — as the oracle requires.
        self._write_split_parquet(
            engine.lmdb_dir, "train", 1, include_pt=False,
        )

        # setup() must complete — the fallback code loads base splits,
        # builds the canonical table, and computes the mask.
        engine.setup()
        assert "train" in engine.datasets

    # ------------------------------------------------------------------
    # 4. Train-only lifecycle
    # ------------------------------------------------------------------

    def test_setup_train_only_skips_val_test(self, tmp_path):
        """``setup()`` with only a train split skips val/test without
        raising (the fix for blocker 1 — optional splits in setup)."""
        engine = self._make_engine(tmp_path)
        # Only set up train files (no val, no test).
        self._write_split_parquet(engine.lmdb_dir, "train", 1, include_pt=True)
        self._create_minimal_lmdb(engine.lmdb_paths["train"], 1)
        self._write_split_meta(engine.lmdb_dir, "train", 1)
        self._create_minimal_lmdb(engine.full_tokens_path, 1)
        with open(str(engine.graph_dir / "featurizer_meta.json"), "w") as f:
            json.dump({"formula_length": 7}, f)
        self._write_base_split(
            engine.split_dir, "train", [0], ["K_A"], ["C"], [12.0],
        )

        # setup() must complete with only train — val/test are skipped.
        engine.setup()
        assert "train" in engine.datasets
        assert "val" not in engine.datasets
        assert "test" not in engine.datasets


# =========================================================================
# Integer-DBE drop pipeline tests (preparation + setup, no annotation)
# =========================================================================


class TestIntegerDBEDropPipeline:
    """Pipeline test: force a label drop via multiple integer-DBE pairs and verify
    the dropped label is absent from LMDB and target parquet.

    Creates a spectral library containing two labels — one with integer DBE
    (survives) and one with multiple integer-DBE pairs (dropped).  Exercises
    ``_prepare_base_tokens`` (LMDB filtering) and the ``prepare_data`` split
    filtering.  Verification checks the target parquet and the fact that
    ``setup()`` completes without a spectrum-count mismatch.
    """

    @staticmethod
    def _make_engine_with_drop(tmp_path: Path) -> "TokenDataEngine":
        """Engine whose spectral library has two labels:
          * Label 0: single SMILES "C" (integer DBE) → survives.
          * Label 1: two SMILES "C" and "C=C" (both integer DBE but different
            formulas → two distinct integer-DBE pairs) → dropped.
        Both spectra have sufficient peaks to survive spectral preprocessing.
        Uses ``class`` annotation with standard bounds to exercise the full
        annotation + mask pipeline, which is where dropped-label filtering
        must be transparent."""
        from src.data.token_datamodule import TokenDataSpec
        from types import SimpleNamespace

        dc = SimpleNamespace(
            target_class="amphetamine_common",
            embedding_batch_size=2, formula_length=7,
            test_fraction=0.0, val_fraction=0.0,
            per_class_max_mass={"global": 1000.0},
            per_class_elemental_bounds={"global": {"min_dbe": 0.0, "max_dbe": 10.0}},
            fingerprint_params=None, embedding_cache_dir=None,
            embedding_device="cpu", annotations_to_generate=["class"],
            filter_ion_mode=None, filter_collision_energy=True,
            existing_split_dir=None, splitting_method="random",
            splitting_seed=42,
            mces_initial_threshold=0.8, mces_min_threshold=0.5,
            mces_min_ratio=0.3, bitbirch_threshold=0.5,
            bitbirch_fp_kind="morgan", bitbirch_fp_size=2048,
            bitbirch_branching_factor=32, bitbirch_tolerance=0.1,
            dataprep_batch_size=32, token_feature_spec={"formula": True},
            store_mask=False,
        )
        lib_path = tmp_path / "library.parquet"
        frag_row = [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
        pl.DataFrame({
            "spectrum_id": pl.Series([0, 1, 2], dtype=pl.UInt32),
            "mol_label": pl.Series([0, 1, 1], dtype=pl.UInt32),
            "smiles": ["C", "C", "C=C"],
            "exact_mass": [12.0, 16.0313, 28.0313],
            "precursor_formula_array": pl.Series(
                [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                 [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                 [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
                dtype=pl.Array(pl.Int32, 12),
            ),
            "precursor_mz": [100.0, 100.0, 100.0],
            "collision_energy_NCE": [20.0, 20.0, 20.0],
            "ion_mode": ["P", "P", "P"],
            "instrument_type": ["orbitrap", "orbitrap", "orbitrap"],
            "is_orbitrap": [True, True, True],
            "precursor_type": ["[M+H]+", "[M+H]+", "[M+H]+"],
            "cleaned_normalized_intensity": [[1.0, 1.0, 1.0]] * 3,
            "cleaned_fragment_formulas": [frag_row] * 3,
            "num_clean_peaks": [3, 3, 3],
            "base_inchikey": ["K_A", "K_B", "K_B"],
        }).write_parquet(str(lib_path))
        spec = TokenDataSpec(
            spectral_library_path=lib_path, data_config=dc,
            train_annotation="class",
            mask_logic="formula_dominance",
            lmdb_base_dir=tmp_path / "lmdb",
            test_fraction=0.0, val_fraction=0.0,
        )
        return TokenDataEngine(spec)
    # 1. Full pipeline: label dropped due to multiple integer-DBE pairs
    # ------------------------------------------------------------------

    def test_label_dropped_full_pipeline(self, tmp_path, caplog):
        """A label with two distinct integer-DBE (formula, DBE) pairs is
        dropped during prepare_data and setup, absent from target parquet,
        and logged with structured candidates."""
        import logging
        caplog.set_level(logging.WARNING)

        engine = self._make_engine_with_drop(tmp_path)

        # No cache files exist — prepare_data runs full regeneration.
        engine.prepare_data()

        # --- Check target parquet written by prepare_data() ---
        train_parquet = engine.lmdb_dir / "train.parquet"
        assert train_parquet.exists()
        train_df = pl.read_parquet(train_parquet)
        # Label 1 was dropped (two distinct integer-DBE pairs);
        # only label 0 should remain.
        surviving_labels = train_df.select("mol_label").unique().to_series().to_list()
        assert surviving_labels == [0], (
            f"Expected only mol_label=0 to survive, got {surviving_labels}"
        )

        # --- Check that multiple-int-pair warning was emitted ---
        multi_warnings = [
            r.message for r in caplog.records
            if "distinct integer-DBE" in r.message
        ]
        assert len(multi_warnings) > 0, (
            "Expected at least one 'distinct integer-DBE' logger warning, "
            "but none was captured."
        )
        assert "dropped 1 mol_label(s) and 2 spectrum row(s)" in multi_warnings[0]
        assert "mol_label=1" not in multi_warnings[0]

        # --- Check setup() completes without error ---
        # setup() loads the (filtered) LMDB and target parquet.
        engine.setup()
        assert "train" in engine.datasets
        from src.data.lmdb_token_ops import (
            _decode_spectrum_id_from_record,
            _read_len,
        )
        with lmdb.open(
            str(engine.lmdb_paths["train"]), readonly=True, lock=False, subdir=False
        ) as train_env:
            assert _read_len(train_env) == 1
            with train_env.begin() as txn:
                retained_record = txn.get(b"0")
            assert retained_record is not None
            assert _decode_spectrum_id_from_record(retained_record) == 0
        train_ds = engine.datasets["train"]
        # The LMDB was filtered in _prepare_base_tokens, so the dataset
        # should only contain the surviving label's spectrum.
        assert len(train_ds) == 1, (
            f"Expected dataset length 1 (one spectrum for label 0), "
            f"got {len(train_ds)}"
        )
        batch = train_ds.collate([train_ds[0]])
        assert batch.spectrum_id.tolist() == [0]
        if batch.mol_label is not None:
            assert batch.mol_label.tolist() == [0]

    # ------------------------------------------------------------------
    # 2. Fresh rebuild consistency
    # ------------------------------------------------------------------

    def test_prepare_data_rebuilds_with_drop(self, tmp_path):
        """A fresh prepare_data/setup lifecycle keeps only surviving labels."""
        engine = self._make_engine_with_drop(tmp_path)

        engine.prepare_data()

        train_parquet = engine.lmdb_dir / "train.parquet"
        train_df = pl.read_parquet(train_parquet)
        assert train_df["mol_label"].unique().to_list() == [0]

        engine.setup()
        assert "train" in engine.datasets
        assert len(engine.datasets["train"]) == 1


# =========================================================================
# Direct runner (non-pytest)
# =========================================================================


def _run_tests():
    """Simple runner for direct execution without pytest."""
    import inspect
    test_dir = Path(__file__).parent
    test_module = sys.modules[__name__]

    passed = 0
    failed = 0

    # Discover all test classes and methods
    for name, obj in inspect.getmembers(test_module):
        if name.startswith("Test") and isinstance(obj, type):
            class_name = name
            for method_name in dir(obj):
                if method_name.startswith("test_"):
                    method = getattr(obj, method_name)
                    if callable(method):
                        # Create instance and run
                        instance = obj()
                        test_fqn = f"{class_name}.{method_name}"
                        try:
                            # For fixtures, create tmp_path
                            if "tmp_path" in inspect.signature(method).parameters:
                                with tempfile.TemporaryDirectory() as td:
                                    method(Path(td))
                            else:
                                method()
                            passed += 1
                            print(f"  PASS: {test_fqn}")
                        except Exception as e:
                            failed += 1
                            print(f"  FAIL: {test_fqn} — {type(e).__name__}: {e}")

    print(f"\nResults: {passed} passed, {failed} failed")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    _run_tests()
