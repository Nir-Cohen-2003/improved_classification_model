from pathlib import Path
import json

import numpy as np
import polars as pl
import pytest

from src.data import dataset_splitting as splitting
from src.data.mol_annotation import FLAT_CLASSES
from src.data.split_manifest import read_and_validate


def _annotation(index: int | None = None) -> list[int]:
    values = [0] * len(FLAT_CLASSES)
    if index is not None:
        values[index] = 1
    return values


def _write_source(path: Path, rows: list[dict] | None = None) -> None:
    rows = rows or [
        {"base_inchikey": f"K{i}", "smiles": "CC", "universal_all_classes": _annotation(0 if i == 0 else None)}
        for i in range(5)
    ]
    pl.DataFrame(rows, schema={
        "base_inchikey": pl.String,
        "smiles": pl.String,
        "universal_all_classes": pl.Array(pl.Int64, len(FLAT_CLASSES)),
    }).write_parquet(path)


def _mock_clusters(monkeypatch, clusters):
    monkeypatch.setattr(
        splitting.bblean,
        "fps_from_smiles",
        lambda smiles, **kwargs: np.zeros((len(smiles), (kwargs["n_features"] + 7) // 8), dtype=np.uint8),
    )

    class MockBitBirch:
        def fit(self, fps, **kwargs):
            self.count = fps.shape[0]

        def get_cluster_mol_ids(self, sort=True):
            return clusters(self.count) if callable(clusters) else clusters

    monkeypatch.setattr(splitting.bblean, "BitBirch", lambda **kwargs: MockBitBirch())


def test_ood_allocator_zero_test_fraction_does_not_emit_test_ids():
    assignment = splitting._assign_clusters_to_splits(
        np.arange(4, dtype=np.int32), np.ones(4, dtype=np.int64), 0.0, 0.5
    )
    assert 2 not in assignment


def test_random_assign_retains_ood_small_stratum_semantics():
    """The shared OOD fallback keeps its historical random threshold behavior."""
    class MaxRandom:
        def random(self):
            return 1.0

    assignment = splitting._random_assign(1, test_fraction=0.0, validate_fraction=0.5, rnd=MaxRandom())
    assert assignment.tolist() == [2]


def test_positive_fallback_uses_disabled_fold_aware_quota_helper():
    assignment = splitting._allocate_positive_groups(
        8, test_fraction=0.0, validate_fraction=0.5, rnd=splitting.random.Random(42)
    )
    assert 2 not in assignment


def test_multilabel_cluster_allocator_avoids_secondary_overflow_and_keeps_clusters():
    # At a 10% test target of 10, test already has 20 positives; the
    # three-positive cluster should go to a fold with no added overflow.
    labels = np.zeros((6, 2), dtype=bool)
    labels[:3, 0] = True
    labels[3:, 1] = True
    cluster_ids = np.array([0, 0, 0, 1, 2, 3])
    totals = np.array([100, 6])
    committed = np.zeros((3, 2), dtype=np.int64)
    committed[2, 0] = 20
    result = splitting._assign_multilabel_clusters_to_splits(
        cluster_ids, labels, np.array([.8, .1, .1]), committed, totals, 7,
    )
    assert len(set(result[:3])) == 1
    assert result[0] != 2
    assert set(result.tolist()) <= {0, 1, 2}


def test_multilabel_balancing_improves_secondary_label_deviation_when_feasible():
    labels = np.zeros((20, 1), dtype=bool)
    labels[:6, 0] = True
    cluster_ids = np.arange(20)
    fractions = np.array([.6, .2, .2])
    totals = labels.sum(axis=0)
    size_only = splitting._assign_clusters_to_splits(
        cluster_ids, np.ones(20, dtype=np.int64), .2, .2, random_seed=0,
    )
    balanced = splitting._assign_multilabel_clusters_to_splits(
        cluster_ids, labels, fractions, np.zeros((3, 1), dtype=np.int64), totals, 0,
    )
    target = fractions * totals[0]
    old_counts = np.bincount(size_only[labels[:, 0]], minlength=3)
    new_counts = np.bincount(balanced[labels[:, 0]], minlength=3)
    assert np.abs(new_counts - target).sum() < np.abs(old_counts - target).sum()


def test_multilabel_overflow_cost_uses_full_cluster_histogram():
    committed = np.zeros((3, 3), dtype=np.int64)
    targets = np.array([[8., 8., 8.], [1., 1., 1.], [1., 1., 1.]])
    totals = np.array([10, 10, 10])
    hist = np.array([2, 1, 0])
    assert splitting._multilabel_overflow_cost(0, hist, committed, totals, targets) == 0
    committed[2] = [1, 1, 0]
    assert splitting._multilabel_overflow_cost(2, hist, committed, totals, targets) == pytest.approx(.3)

def test_later_positive_stratum_balances_secondary_labels_against_prior_stratum(monkeypatch):
    labels = np.zeros((14, len(FLAT_CLASSES)), dtype=bool)
    labels[:6, :2] = True  # primary class 0, with secondary label 1
    labels[6:, 1] = True   # primary class 1
    controls = pl.DataFrame({
        "base_inchikey": [f"K{i}" for i in range(14)],
        "representative_smiles": ["CC"] * 14,
        "primary_class": [0] * 6 + [1] * 8,
    })
    _mock_clusters(monkeypatch, lambda n: [[index] for index in range(n)])

    assignments, outcomes = splitting._primary_class_bitbirch_assignment(
        controls, labels, test_fraction=.2, validate_fraction=.2, random_seed=42,
        bitbirch_threshold=.3, bitbirch_fp_kind="ecfp4", bitbirch_fp_size=8,
        bitbirch_branching_factor=50, bitbirch_tolerance=.8,
    )

    prior_secondary_counts = np.bincount(assignments[:6], minlength=3)
    later_secondary_counts = np.bincount(assignments[6:], minlength=3)
    assert outcomes["0"]["outcome"] == outcomes["1"]["outcome"] == "bitbirch"
    assert prior_secondary_counts.tolist() == [4, 1, 1]
    # The later class-1 stratum fills the globally short validation/test folds.
    assert later_secondary_counts.tolist() == [4, 2, 2]

    # Resetting global counts for class 1 would instead place its labels as
    # [5, 2, 1], so this is explicitly sensitive to the earlier commitment.
    reset_assignment = splitting._assign_multilabel_clusters_to_splits(
        np.arange(8), labels[6:], np.array([.6, .2, .2]),
        np.zeros((3, len(FLAT_CLASSES)), dtype=np.int64), labels.sum(axis=0),
        splitting._stable_subset_seed(42, "class:1"),
    )
    assert np.bincount(reset_assignment, minlength=3).tolist() == [5, 2, 1]


def test_multilabel_fallback_honors_integer_quotas_and_disabled_folds():
    labels = np.array([[1, 0]] * 8, dtype=bool)
    committed = np.zeros((3, 2), dtype=np.int64)
    assignment = splitting._assign_multilabel_fallback(
        labels, 0., .5, committed, labels.sum(axis=0), 11,
    )
    assert np.bincount(assignment, minlength=3).tolist() == [4, 4, 0]

def test_primary_strata_and_manifest_are_molecule_based(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    rows = [
        {"base_inchikey": "A", "smiles": "CC", "universal_all_classes": _annotation(1)},
        {"base_inchikey": "A", "smiles": "CC", "universal_all_classes": _annotation(0)},
        {"base_inchikey": "B", "smiles": "CCC", "universal_all_classes": _annotation(0)},
        {"base_inchikey": "F", "smiles": "CCN", "universal_all_classes": _annotation(1)},
        {"base_inchikey": "C", "smiles": "CCCC", "universal_all_classes": _annotation()},
        {"base_inchikey": "D", "smiles": "CCCCC", "universal_all_classes": _annotation()},
        {"base_inchikey": "E", "smiles": "CCCCCC", "universal_all_classes": _annotation()},
    ]
    _write_source(source, rows)
    _mock_clusters(monkeypatch, lambda n: [[index] for index in range(n)])
    split_dir = tmp_path / "bitbirch"
    result = splitting.split_by_bitbirch_stratified(
        source, split_dir, test_fraction=0.2, validate_fraction=0.2, bitbirch_fp_size=8,
    )
    assert result.source_molecule_count == 6
    manifest = read_and_validate(split_dir, expected_config={
        "seed": 42, "test_fraction": 0.2, "validate_fraction": 0.2,
        "bitbirch_threshold": 0.3, "bitbirch_fp_kind": "ecfp4",
        "bitbirch_fp_size": 8, "bitbirch_branching_factor": 50,
        "bitbirch_tolerance": 0.8,
    })
    assert manifest["schema"] == "primary-class-bitbirch-molecule-allocation-v3"
    assert manifest["flat_classes"] == list(FLAT_CLASSES)
    assert manifest["annotation_width"] == len(FLAT_CLASSES)
    assert manifest["subset_outcomes"]["0"]["outcome"] == "label_aware_fallback_gt_50_percent"
    assigned = {
        key: fold
        for fold, name in enumerate(("train", "val", "test"))
        for key in pl.read_parquet(split_dir / f"{name}_base.parquet")["base_inchikey"].unique().to_list()
    }
    assert set(assigned) == {"A", "B", "C", "D", "E", "F"}
    assert len(assigned) == 6
    assert manifest["publication_id"]


def _write_stratified_source(path: Path, positive_count: int, negative_count: int) -> None:
    rows = []
    for index in range(positive_count):
        rows.append({
            "base_inchikey": f"P{index}", "smiles": "CC",
            "universal_all_classes": _annotation(0),
        })
    for index in range(negative_count):
        rows.append({
            "base_inchikey": f"N{index}", "smiles": "CCC",
            "universal_all_classes": _annotation(),
        })
    _write_source(path, rows)


def _assignment_by_molecule(split_dir: Path) -> dict[str, int]:
    return {
        molecule: fold
        for fold, name in enumerate(("train", "val", "test"))
        for molecule in pl.read_parquet(split_dir / f"{name}_base.parquet")["base_inchikey"].unique().to_list()
    }


def test_positive_bitbirch_within_threshold_keeps_clusters(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=10, negative_count=0)
    calls = []

    def clusters(n):
        calls.append(n)
        # The 3/1/1/1/1/1/1/1 cluster sizes hit the 6/2/2 molecule targets.
        return [[0, 1, 2]] + [[index] for index in range(3, n)]

    _mock_clusters(monkeypatch, clusters)
    monkeypatch.setattr(
        splitting, "_allocate_positive_groups",
        lambda *args, **kwargs: pytest.fail("positive fallback was unexpectedly invoked"),
    )
    split_dir = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(
        source, split_dir, test_fraction=.2, validate_fraction=.2, bitbirch_fp_size=8,
    )
    manifest = read_and_validate(split_dir)
    outcome = manifest["subset_outcomes"]["0"]
    assert outcome["outcome"] == "bitbirch"
    assert outcome["cluster_count"] == 8
    assert outcome["fold_counts"] == [6, 2, 2]
    assert calls == [10]
    assignment = _assignment_by_molecule(split_dir)
    assert {assignment[f"P{i}"] for i in (0, 1, 2)} == {assignment["P0"]}


def test_unequal_small_clusters_are_seeded_and_reproducible(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=100, negative_count=0)
    # Every singleton is <=3% of this stratum, so unequal small-cluster
    # ordering (not an equal-size tie) must consume the local seed.
    _mock_clusters(monkeypatch, lambda n: [[index] for index in range(n)])

    first = tmp_path / "first"
    second = tmp_path / "second"
    different = tmp_path / "different"
    for destination, seed in ((first, 19), (second, 19), (different, 20)):
        splitting.split_by_bitbirch_stratified(
            source, destination, random_seed=seed, test_fraction=.2,
            validate_fraction=.2, bitbirch_fp_size=8,
        )
    first_assignment = _assignment_by_molecule(first)
    assert first_assignment == _assignment_by_molecule(second)
    assert first_assignment != _assignment_by_molecule(different)
    outcome = read_and_validate(first)["subset_outcomes"]["0"]
    assert outcome["outcome"] == "bitbirch"
    assert outcome["fold_counts"] == [60, 20, 20]
    assert outcome["large_cluster_count"] == 0
    assert outcome["small_cluster_count"] == 100


def test_three_percent_cluster_boundary_is_small(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=100, negative_count=0)
    # 3 molecules is exactly 3% of 100 and must be seed-permuted.
    _mock_clusters(monkeypatch, lambda n: [[0, 1, 2]] + [[index] for index in range(3, n)])
    splitting.split_by_bitbirch_stratified(
        source, tmp_path / "split", test_fraction=.2, validate_fraction=.2,
        bitbirch_fp_size=8,
    )
    outcome = read_and_validate(tmp_path / "split")["subset_outcomes"]["0"]
    assert outcome["large_cluster_count"] == 0
    assert outcome["small_cluster_count"] == 98
    assert outcome["small_cluster_molecules"] == 100


def test_large_cluster_order_is_seed_independent(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=100, negative_count=0)
    # The first cluster is 4%, hence large and must be processed first. The
    # remaining singleton order may vary, but this large cluster's assignment
    # is fixed by greedy largest-deficit selection.
    _mock_clusters(monkeypatch, lambda n: [[0, 1, 2, 3]] + [[index] for index in range(4, n)])
    first = tmp_path / "first"
    second = tmp_path / "second"
    for destination, seed in ((first, 19), (second, 20)):
        splitting.split_by_bitbirch_stratified(
            source, destination, random_seed=seed, test_fraction=.2,
            validate_fraction=.2, bitbirch_fp_size=8,
        )
    a = _assignment_by_molecule(first)
    b = _assignment_by_molecule(second)
    large_cluster_keys = ("P0", "P1", "P10", "P11")
    assert len({a[key] for key in large_cluster_keys}) == 1
    assert len({b[key] for key in large_cluster_keys}) == 1
    assert a["P0"] == b["P0"] == 0
    outcome = read_and_validate(first)["subset_outcomes"]["0"]
    assert outcome["large_cluster_count"] == 1
    assert outcome["large_cluster_molecules"] == 4


def test_positive_exactly_fifty_percent_relative_error_keeps_bitbirch(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=10, negative_count=0)
    # The 8-molecule cluster goes to train; the two singleton clusters go to
    # validation/test, yielding one molecule in each target fold (50% error).
    _mock_clusters(monkeypatch, lambda n: [list(range(8)), [8], [9]])
    split = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(
        source, split, test_fraction=.2, validate_fraction=.2, bitbirch_fp_size=8,
    )
    outcome = read_and_validate(split)["subset_outcomes"]["0"]
    assert outcome["outcome"] == "bitbirch"
    assert outcome["bitbirch_fold_counts"] == [8, 1, 1]
    assert outcome["fold_relative_errors"]["1"] == pytest.approx(.5)
    assert outcome["fold_relative_errors"]["2"] == pytest.approx(.5)


def test_negative_bitbirch_is_independent_of_positive_fallback(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=10, negative_count=5)

    def clusters(n):
        # Positive strata receive target-compatible clusters; negatives are one
        # indivisible cluster, whose fold errors exceed 50% but must not fallback.
        return ([[0, 1, 2]] + [[index] for index in range(3, n)]) if n == 10 else [list(range(n))]

    calls = []
    original = splitting.bblean.BitBirch
    def recording_factory(**kwargs):
        tree = original(**kwargs) if False else None
        class MockTree:
            def fit(self, fps, **fit_kwargs):
                self.count = fps.shape[0]
                calls.append(self.count)
            def get_cluster_mol_ids(self, sort=True):
                return clusters(self.count)
        return MockTree()
    monkeypatch.setattr(splitting.bblean, "fps_from_smiles", lambda smiles, **kwargs: np.zeros((len(smiles), 1), dtype=np.uint8))
    monkeypatch.setattr(splitting.bblean, "BitBirch", recording_factory)
    split_dir = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(
        source, split_dir, test_fraction=.2, validate_fraction=.2, bitbirch_fp_size=8,
    )
    manifest = read_and_validate(split_dir)
    assert sorted(calls) == [5, 10]
    assert manifest["subset_outcomes"]["0"]["outcome"] == "bitbirch"
    negative = manifest["subset_outcomes"]["negative"]
    assert negative["outcome"] == "bitbirch"
    assert negative["cluster_count"] == 1
    assert any(error > .5 for error in negative["fold_relative_errors"].values())
    assert negative["fold_counts"] in ([5, 0, 0], [0, 5, 0], [0, 0, 5])


def test_manifest_validation_failure_cleans_only_this_invocation(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_stratified_source(source, positive_count=4, negative_count=0)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split_dir = tmp_path / "split"
    import src.data.split_manifest as manifest_module
    real_validate = manifest_module.read_and_validate
    calls = []

    def fail_final(path, **kwargs):
        result = real_validate(path, **kwargs)
        if Path(path) == split_dir:
            (split_dir / "other_writer_artifact").write_text("preserve")
            calls.append(path)
            raise RuntimeError("injected final manifest validation failure")
        return result

    monkeypatch.setattr(manifest_module, "read_and_validate", fail_final)
    with pytest.raises(RuntimeError, match="injected final"):
        splitting.split_by_bitbirch_stratified(source, split_dir, bitbirch_fp_size=8)
    assert calls
    assert not (split_dir / "split_manifest.json").exists()
    assert not list(split_dir.glob("*_base.parquet"))
    assert (split_dir / "other_writer_artifact").read_text() == "preserve"


def test_negative_sole_cluster_remains_whole(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source, [
        {"base_inchikey": f"N{i}", "smiles": "CC", "universal_all_classes": _annotation()}
        for i in range(4)
    ])
    _mock_clusters(monkeypatch, lambda n: [list(range(n))])
    result = splitting.split_by_bitbirch_stratified(source, tmp_path / "split", test_fraction=.25, validate_fraction=.25)
    folds = []
    for sid, name in enumerate(("train", "val", "test")):
        folds.extend([sid] * pl.read_parquet(result.train_base_path.parent / f"{name}_base.parquet").height)
    assert len(set(folds)) == 1


def test_precreated_empty_split_directory_can_publish(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split = tmp_path / "split"
    # TokenDataEngine may create this empty target scaffolding before the
    # splitter publishes the base parquets.
    (split / "all_classes").mkdir(parents=True)

    result = splitting.split_by_bitbirch_stratified(source, split)

    assert result.train_base_path.exists()
    assert (split / "all_classes").is_dir()
    assert read_and_validate(split)["publication_id"]


def test_nested_cache_artifact_is_not_harmless_scaffolding(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split = tmp_path / "split"
    (split / "all_classes").mkdir(parents=True)
    # A target parquet nested under the pre-created directory is stale cache,
    # not harmless scaffolding, even though its basename is publishable.
    (split / "all_classes" / "train_base.parquet").write_bytes(b"stale")

    with pytest.raises(FileExistsError, match="existing cache"):
        splitting.split_by_bitbirch_stratified(source, split)


def test_existing_cache_and_unmanifested_outputs_are_never_overwritten(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(source, split)
    with pytest.raises(FileExistsError, match="existing cache"):
        splitting.split_by_bitbirch_stratified(source, split)
    unmanifested = tmp_path / "unmanifested"
    unmanifested.mkdir()
    (unmanifested / "train_base.parquet").write_bytes(b"do not overwrite")
    with pytest.raises(FileExistsError, match="existing cache"):
        splitting.split_by_bitbirch_stratified(source, unmanifested)


def test_manifest_rejects_extra_fields_and_assignment_config_tampering(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(source, split)
    manifest_path = split / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["unexpected"] = True
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="extra"):
        read_and_validate(split)


def test_manifest_rejects_assignment_config_tampering(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    _write_source(source)
    _mock_clusters(monkeypatch, lambda n: [[i] for i in range(n)])
    split = tmp_path / "split"
    splitting.split_by_bitbirch_stratified(source, split)
    manifest_path = split / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["splitting_config"]["bitbirch_threshold"] = 0.9
    # Keep the old integrity field to verify tampering is reported, not silently accepted.
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="invalid manifest_id"):
        read_and_validate(split)


def test_annotation_width_must_match_flat_classes(tmp_path):
    source = tmp_path / "bad.parquet"
    pl.DataFrame({
        "base_inchikey": ["K"], "smiles": ["CC"],
        "universal_all_classes": [[1.0, 0.0]],
    }).write_parquet(source)
    with pytest.raises(ValueError, match="fixed-size array|annotation width.*expected"):
        splitting.split_by_bitbirch_stratified(source, tmp_path / "splits")
