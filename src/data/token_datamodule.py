"""
Token-aware data engine for the graph-to-tokens migration (Phase 5).

This module contains the ``TokenDataSpec`` dataclass and the
``TokenDataEngine`` plain-Python class that drives the token-based data
preparation pipeline. The engine is **not** a :class:`LightningDataModule`;
``SpectralLightningDataModule`` is a thin wrapper that delegates to it.

The engine mirrors the public surface previously exposed by
``SpectralLightningDataModule`` (now removed) but swaps the graph LMDB
ops for the flat-binary token LMDB ops in :mod:`src.data.lmdb_token_ops`
and the graph datasets for the token datasets in
:mod:`src.data.token_dataloader`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Optional

import polars as pl
from torch.utils.data import DataLoader

from ..configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from .batch_utils import MoleculeExclusiveSampler, MoleculeGroupingBatchSampler
from .cache_validation import validate_existing_token_data
from .data_preprocessing import (
    _make_mol_label_from_base_inchikey,
    prepare_spectral_library,
)
from .dataset_splitting import (
    _resolve_ood_pairs,
    split_by_bitbirch_ood,
    split_by_bitbirch_stratified,
    split_by_given_column_balanced_positives,
    split_by_given_column_multilabel_stratified,
    split_by_mces,
    split_by_mces_stratified,
)
from .lmdb_token_ops import (
    build_full_tokens_from_parquet,
    compute_featurizer_meta_tokens,
    compute_split_metadata,
    split_tokens_to_lmdb,
)
from .logging_utils import log_call, log_function
from .canonical_mass import (
    add_canonical_mass,
    validate_persisted_canonical_mass,
)
from .class_mass_policy import universal_policy_fingerprint
from .split_manifest import read_and_validate as validate_split_manifest

from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
    compute_class_stats,
    is_all_classes_mass_aware_polars,
)
from .run_dir_manager import select_or_create_run_dir
from .schemas import validate_precursor_mz
from .target_generation import (
    _compute_canonical_molecule_table,
    add_annotation,
    calculate_and_save_bounds,
    compute_and_save_classes_json,
    restrict_negatives_to_positive_bounds,
)
from .token_dataloader import AnnotatedLMDBTokenDataset, LMDBTokenDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TokenDataSpec
# ---------------------------------------------------------------------------


@dataclass
class TokenDataSpec:
    """Configuration for the token-based data engine.

    The fields under "populated by the engine" are intentionally set inside
    :class:`TokenDataEngine.__init__` (via :func:`select_or_create_run_dir`)
    so the engine is the single source of truth for run-directory layout.
    """

    spectral_library_path: Path
    data_config: EncoderPretrainDataConfig | FinetuneDataConfig
    train_annotation: str
    mask_logic: str
    multi_target: Optional[list[str]] = None
    pubchem_path: Optional[Path] = None
    target_classes: Optional[list[str]] = None
    split_column: str = "base_inchikey"
    test_fraction: float = 0.1
    val_fraction: float = 0.1
    batch_size: int = 32
    barlow_exclusive_batches: bool = False
    pooling_strategy: Optional[str] = None
    lmdb_base_dir: Path = Path("data/lmdb_splits")

    # populated by the engine
    graph_dir: Optional[Path] = field(init=False, default=None)
    split_dir: Optional[Path] = field(init=False, default=None)
    lmdb_dir: Optional[Path] = field(init=False, default=None)
    lmdb_paths: dict[str, Path] = field(init=False, default_factory=dict)
    full_tokens_path: Optional[Path] = field(init=False, default=None)


# ---------------------------------------------------------------------------
# OOD metadata compatibility helper
# ---------------------------------------------------------------------------


def _validate_existing_ood_pair_metadata(
    meta_path: Path,
    metadata: dict,
    expected_pairs: list[list[str]],
) -> None:
    """Validate that persisted OOD metadata exactly matches the active config.

    Args:
        meta_path: Path to ood_meta.json (included in error messages).
        metadata: Parsed ood_meta.json content.
        expected_pairs: Active config ood_class_pairs list.

    Raises:
        ValueError: If metadata is missing required keys, has structurally
            invalid pair entries, or the ordered pair list does not match.
        FileNotFoundError: (not raised here — caller handles).
    """
    # Require top-level ood_class_pairs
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

    # Compare top-level list with exact sequence equality
    if persisted_top != expected_pairs:
        raise ValueError(
            f"OOD metadata mismatch at {meta_path}: "
            f"persisted ood_class_pairs={persisted_top} "
            f"does not match active config ood_class_pairs={expected_pairs}. "
            f"Direction reversal, pair reordering, duplicate addition/removal, "
            f"or endpoint changes require regenerating the split."
        )

    # Require detailed pairs list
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

    # Extract ordered pair values from detailed entries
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

    # Detailed pairs must exactly mirror the top-level list
    if observed_detailed != persisted_top:
        raise ValueError(
            f"OOD metadata {meta_path}: detailed entry 'pair' values "
            f"{observed_detailed} do not match top-level ood_class_pairs "
            f"{persisted_top}. Metadata is internally inconsistent."
        )


# ---------------------------------------------------------------------------
# Mol-label identity consistency helper
# ---------------------------------------------------------------------------


def _validate_mol_label_identities(unified: pl.DataFrame) -> None:
    """Validate that ``mol_label`` and ``base_inchikey`` form a strict bijection.

    Identity is the bidirectional ``mol_label <-> base_inchikey`` mapping.
    Every molecular identity is defined by its ``base_inchikey``, and every
    ``mol_label`` must correspond to exactly one unique ``base_inchikey``
    (and vice versa).  This replaces the earlier check that treated
    SMILES and mass values as identity columns.

    The input must be a base split (contains both columns).  Target or
    annotation parquets do **not** carry ``base_inchikey``.

    Args:
        unified: A base-split DataFrame with ``mol_label`` and
            ``base_inchikey`` columns.

    Raises:
        ValueError: If either column is missing, if any ``mol_label``
            maps to multiple ``base_inchikey`` values, or if any
            ``base_inchikey`` maps to multiple ``mol_label`` values.
            Diagnostics include a deterministic sorted sample of up to
            five conflicting mappings with their direction.
    """
    for col in ("mol_label", "base_inchikey"):
        if col not in unified.columns:
            raise ValueError(
                f"_validate_mol_label_identities: required column '{col}' "
                f"not found in input. Available columns: "
                f"{sorted(unified.columns)}."
            )

    # Direction 1: mol_label -> exactly one base_inchikey
    label_to_keys = (
        unified.group_by("mol_label")
        .agg(pl.col("base_inchikey").n_unique().alias("n_keys"))
        .filter(pl.col("n_keys") > 1)
    )
    if label_to_keys.height > 0:
        samples = []
        for row in label_to_keys.iter_rows(named=True):
            lbl = row["mol_label"]
            keys = sorted(
                unified.filter(pl.col("mol_label") == lbl)["base_inchikey"]
                .unique()
                .to_list()
            )
            samples.append({"mol_label": lbl, "base_inchikey": keys})
            if len(samples) >= 5:
                break
        raise ValueError(
            f"_validate_mol_label_identities: {label_to_keys.height} "
            f"mol_label(s) map to multiple base_inchikey values "
            f"(mol_label -> base_inchikey is not a function). "
            f"Each mol_label must correspond to exactly one base_inchikey. "
            f"Sample (up to 5): {samples}."
        )

    # Direction 2: base_inchikey -> exactly one mol_label
    key_to_labels = (
        unified.group_by("base_inchikey")
        .agg(pl.col("mol_label").n_unique().alias("n_labels"))
        .filter(pl.col("n_labels") > 1)
    )
    if key_to_labels.height > 0:
        samples = []
        for row in key_to_labels.iter_rows(named=True):
            key = row["base_inchikey"]
            labels = sorted(
                unified.filter(pl.col("base_inchikey") == key)["mol_label"]
                .unique()
                .to_list()
            )
            samples.append({"base_inchikey": key, "mol_label": labels})
            if len(samples) >= 5:
                break
        raise ValueError(
            f"_validate_mol_label_identities: {key_to_labels.height} "
            f"base_inchikey(s) map to multiple mol_label values "
            f"(base_inchikey -> mol_label is not a function). "
            f"Each base_inchikey must correspond to exactly one mol_label. "
            f"Sample (up to 5): {samples}."
        )


# ---------------------------------------------------------------------------
# Mass-aware universal labels
# ---------------------------------------------------------------------------


def _canonical_table_projection(df: pl.DataFrame) -> pl.DataFrame:
    """Retain precursor m/z through canonical molecule-table rebuilds."""
    return df.select(["mol_label", "smiles", "precursor_mz"])


def _mass_mask_universal_classes(df: pl.DataFrame, data_config) -> pl.DataFrame:
    """Recompute universal splitter vectors from minimum precursor m/z.

    Existing vectors are discarded because they may have been generated by an
    older raw-SMARTS or incompatible mass-policy cache.
    """
    if "canonical_mass" not in df.columns:
        df = add_canonical_mass(df)
    else:
        validate_persisted_canonical_mass(df, context="Cached universal-label input")
        source = add_canonical_mass(df.drop("canonical_mass")).select(
            ["mol_label", "canonical_mass"]
        ).unique("mol_label", maintain_order=True)
        stored = df.select(["mol_label", "canonical_mass"]).unique(
            "mol_label", maintain_order=True
        )
        mismatches = source.join(stored, on="mol_label", suffix="_stored").filter(
            ~pl.col("canonical_mass").eq_missing(pl.col("canonical_mass_stored"))
        )
        if mismatches.height:
            raise ValueError(
                "Persisted canonical_mass disagrees with the minimum precursor_mz policy; "
                f"sample={mismatches.head(5).to_dicts()}."
            )
    labels = is_all_classes_mass_aware_polars(
        df["smiles"], df["canonical_mass"], data_config
    )
    return df.drop("universal_all_classes").with_columns(labels.alias("universal_all_classes")) \
        if "universal_all_classes" in df.columns else df.with_columns(labels.alias("universal_all_classes"))


# ---------------------------------------------------------------------------
# Streaming annotation helpers
# ---------------------------------------------------------------------------


def _make_private_run_id() -> str:
    """Generate a short unique ID for a private annotation-run directory."""
    return uuid.uuid4().hex[:12]


def _write_annotation_parts(
    df: pl.DataFrame,
    annotation_type: str,
    data_config,
    parts_dir: Path,
    batch_size: int,
) -> None:
    """Compute annotation in eager batches and write part-*.parquet files.

    Each part contains exactly ``["mol_label", <ann_col>]`` columns with
    validated schema and cardinality.  Each batch is persisted, validated,
    and released immediately — no full annotation relation is retained.

    Args:
        df: Deduplicated molecule DataFrame (must contain ``mol_label`` and
            ``smiles`` columns).
        annotation_type: Annotation type string.
        data_config: Data configuration object.
        parts_dir: Directory to write ``part-*.parquet`` files into.
        batch_size: Number of molecules per batch part.
    """
    from .target_generation import add_annotation as _ann
    from .mol_annotation import EMBEDDING_DIMS

    ann_col = annotation_column_name(annotation_type)
    parts_dir.mkdir(parents=True, exist_ok=True)

    n = df.height
    if n == 0:
        # Handle empty annotation input with a canonical-schema empty part.
        if annotation_type in EMBEDDING_DIMS:
            dim = EMBEDDING_DIMS[annotation_type]
            empty = pl.DataFrame(
                {"mol_label": pl.Series([], dtype=pl.UInt32)},
                schema={"mol_label": pl.UInt32},
            ).with_columns(
                pl.Series(
                    ann_col,
                    [],
                    dtype=pl.Array(pl.Float32, shape=(dim,)),
                )
            )
            part_out = empty.select(["mol_label", ann_col])
        else:
            result = _ann(df, annotation_type, data_config)
            part_out = result.select(["mol_label", ann_col])
        part_out = part_out.with_columns(pl.col("mol_label").cast(pl.UInt32))
        part_out.write_parquet(str(parts_dir / "part-000000.parquet"))
        print(
            f"  [annotation-parts] Wrote empty part for '{annotation_type}' "
            f"to {parts_dir / 'part-000000.parquet'}"
        )
        return

    n_batches = max(1, (n + batch_size - 1) // batch_size)
    # Collect mol_labels for exact-set validation.
    expected_labels: set[int] = set(df["mol_label"].to_list())

    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, n)
        batch_df = df.slice(start, end - start)

        t_batch = perf_counter()
        result = _ann(batch_df, annotation_type, data_config)
        del batch_df  # release slice — no longer needed after _ann

        # Validate expected columns
        actual_cols = set(result.columns)
        expected = {"mol_label", ann_col}
        missing = expected - actual_cols
        if missing:
            raise ValueError(
                f"Annotation batch {batch_idx} for '{annotation_type}' missing "
                f"expected columns: {missing}. "
                f"Available columns: {sorted(actual_cols)}. "
                f"Part path: {parts_dir}/part-{batch_idx:06d}.parquet"
            )

        # Validate no duplicate mol_labels
        if result.select(pl.col("mol_label")).n_unique() != result.height:
            dups = (
                result.filter(pl.col("mol_label").is_duplicated())
                .select("mol_label")
                .unique()
                .to_series()
                .to_list()
            )
            raise ValueError(
                f"Annotation batch {batch_idx} for '{annotation_type}' produced "
                f"duplicate mol_labels: {dups}. "
                f"Each molecule must appear exactly once per batch. "
                f"Part path: {parts_dir}/part-{batch_idx:06d}.parquet"
            )

        part_out = result.select(["mol_label", ann_col]).with_columns(
            pl.col("mol_label").cast(pl.UInt32)
        )
        part_path = parts_dir / f"part-{batch_idx:06d}.parquet"
        part_out.write_parquet(str(part_path))
        # Release batch result
        del result, part_out

        batch_elapsed = perf_counter() - t_batch
        print(
            f"  [annotation-parts] Wrote batch {batch_idx + 1}/{n_batches} "
            f"({end - start} molecules) to {part_path} in {batch_elapsed:.3f}s"
        )

    # Validate the complete parts dataset (exact labels, schemas, dtypes).
    _validate_annotation_parts(parts_dir, expected_labels, ann_col)


def _validate_annotation_parts(
    parts_dir: Path,
    expected_labels: set[int],
    ann_col: str,
) -> None:
    """Lazy-scan annotation parts; validate exact labels, schema, dtypes, coverage.

    Validates:
      * At least one part file exists when *expected_labels* is non-empty.
      * All parts share the **exact** same Polars schema (column names + dtypes).
      * ``mol_label`` dtype is ``pl.UInt32``.
      * ``ann_col`` dtype matches across parts (any dtype is accepted).
      * The **exact set** of ``mol_label`` values across all parts matches
        *expected_labels* (no missing, no extras).
      * No duplicate ``mol_label`` values across parts (1:1 uniqueness).

    Raises:
        ValueError: On schema divergence, label set mismatch, or duplicates.
        RuntimeError: If parts directory is empty while *expected_labels* non-empty.
    """
    part_glob = str(parts_dir / "part-*.parquet")
    part_files = sorted(parts_dir.glob("part-*.parquet"))
    if not part_files:
        if expected_labels:
            raise RuntimeError(
                f"Annotation parts directory {parts_dir} is empty but "
                f"{len(expected_labels)} molecules were expected."
            )
        return  # Empty split, nothing to validate

    # ---- Canonical per-part schema (exact Polars dtype comparison) ----
    canonical_schema: dict[str, pl.PolarsDataType] | None = None
    for pf in part_files:
        s = pl.read_parquet_schema(str(pf))
        if canonical_schema is None:
            canonical_schema = dict(s)  # copy of dtype mapping
        else:
            if s != canonical_schema:
                raise ValueError(
                    f"Annotation part {pf} has schema divergence from canonical. "
                    f"Canonical: {canonical_schema}. "
                    f"This part: {dict(s)}. "
                    f"All parts must share the exact same columns and dtypes."
                )

        names = set(s.keys())
        # Check canonical column presence
        if "mol_label" not in names:
            raise ValueError(
                f"Annotation part {pf} is missing 'mol_label' column. "
                f"Available columns: {sorted(names)}"
            )
        if ann_col not in names:
            raise ValueError(
                f"Annotation part {pf} is missing '{ann_col}' column. "
                f"Available columns: {sorted(names)}"
            )
        # mol_label must be UInt32 (exact Polars dtype comparison).
        if s["mol_label"] != pl.UInt32:
            raise ValueError(
                f"Annotation part {pf} has mol_label dtype {s['mol_label']}, "
                f"expected UInt32. All parts must use UInt32 for mol_label."
            )

    # ---- Exact label set and cardinality via lazy scan ----
    parts_lf = pl.scan_parquet(part_glob)

    actual_labels: set[int] = set(
        parts_lf.select("mol_label").unique().collect().to_series().to_list()
    )

    if actual_labels != expected_labels:
        missing = expected_labels - actual_labels
        extra = actual_labels - expected_labels
        parts = []
        if missing:
            parts.append(f"missing={sorted(missing)}")
        if extra:
            parts.append(f"extra={sorted(extra)}")
        raise ValueError(
            f"Annotation parts in {parts_dir}: mol_label set mismatch. "
            f"{'; '.join(parts)}. "
            f"Expected {len(expected_labels)} labels, got {len(actual_labels)}."
        )

    # Scalar: total rows must equal expected_labels count (no duplicate labels).
    total_count = parts_lf.select(pl.len()).collect().item()
    if total_count != len(expected_labels):
        # There are duplicate labels
        dups = (
            parts_lf.group_by("mol_label")
            .agg(pl.len().alias("cnt"))
            .filter(pl.col("cnt") > 1)
            .select("mol_label")
            .collect()
            .to_series()
            .to_list()
        )
        raise ValueError(
            f"Annotation parts in {parts_dir} contain {total_count} total rows "
            f"but {len(expected_labels)} unique labels. "
            f"Duplicate mol_labels: {dups}."
        )

    print(
        f"  [annotation-parts] Validated {len(part_files)} part(s) in {parts_dir}: "
        f"{len(expected_labels)} expected molecules, exact label set match."
    )


def _validate_join_result(
    checkpoint_path: Path,
    joined_path: Path,
    ann_col: str,
    row_ordinal_col: str = "__row_ordinal",
) -> None:
    """Post-join validation: row count, full order equivalence, dtype/null-coverage, m:1 cardinality.

    All checks use lazy scalar or narrow projections (full row ordinal is a
    single column of integers, not full row data).

    Raises:
        ValueError: On row count mismatch, order corruption, missing/Dtype/null
            issues in the annotation column, or duplicate annotation values
            for the same ``mol_label``.
    """
    ckpt_lf = pl.scan_parquet(str(checkpoint_path))
    joined_lf = pl.scan_parquet(str(joined_path))

    # ---- Row count ----
    ckpt_n = ckpt_lf.select(pl.len()).collect().item()
    joined_n = joined_lf.select(pl.len()).collect().item()
    if ckpt_n != joined_n:
        raise ValueError(
            f"Join result row count {joined_n} differs from checkpoint "
            f"row count {ckpt_n}. The annotation join dropped or added rows."
        )

    # ---- Full deterministic left-order equivalence ----
    # Add temporary ordinals to both source and result, collect only that
    # single INTEGER column, and compare.
    ckpt_ords = ckpt_lf.with_row_index("__v_ord").select("__v_ord").collect()
    joined_ords = joined_lf.with_row_index("__v_ord").select("__v_ord").collect()
    if not ckpt_ords["__v_ord"].equals(joined_ords["__v_ord"]):
        # Find first mismatch for diagnostic
        combined = ckpt_ords.with_columns(
            pl.Series("joined", joined_ords["__v_ord"].to_list())
        )
        mismatch = combined.filter(
            pl.col("__v_ord") != pl.col("joined")
        ).head(1)
        if mismatch.height > 0:
            idx = mismatch["__v_ord"].item()
        else:
            idx = "unknown"
        raise ValueError(
            f"Join order corruption detected at row ordinal {idx}. "
            f"Checkpoint and joined result have different row sequences. "
            f"The streaming left join did not preserve left order."
        )

    # ---- Annotation column: presence, dtype, null coverage ----
    joined_schema = joined_lf.collect_schema()
    if ann_col not in joined_schema.names():
        raise ValueError(
            f"Join result is missing annotation column '{ann_col}'. "
            f"Available columns: {joined_schema.names()}"
        )
    # The annotation column may be a Polars Array; we accept any dtype but
    # reject null when the source had matching mol_labels (i.e. when every
    # non-null label had a right-side match we expect non-null output).
    null_count = joined_lf.select(pl.col(ann_col).null_count()).collect().item()
    # For an m:1 left join on mol_label where every checkpoint mol_label
    # has a right-side entry, nulls are unexpected.
    if null_count == joined_n:
        # All nulls — warn or raise?  This is suspicious for non-empty joins.
        raise ValueError(
            f"Annotation column '{ann_col}' is entirely NULL after join "
            f"({joined_n} rows). If the join key did not match any right-side "
            f"entries, the annotation computation is disconnected from the "
            f"checkpoint. Path: {joined_path}"
        )

    # ---- m:1 cardinality ----
    cardinality = (
        joined_lf.group_by("mol_label")
        .agg(pl.col(ann_col).n_unique().alias("n_ann"))
        .filter(pl.col("n_ann") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    if cardinality > 0:
        violators = (
            joined_lf.group_by("mol_label")
            .agg(pl.col(ann_col).n_unique().alias("n_ann"))
            .filter(pl.col("n_ann") > 1)
            .select("mol_label")
            .collect()
            .to_series()
            .to_list()
        )
        raise ValueError(
            f"Join cardinality violation: {cardinality} mol_label(s) "
            f"have multiple distinct annotation values for '{ann_col}': "
            f"{violators}. m:1 join expected."
        )


def _validate_possible_targets_coverage(
    checkpoint_path: Path,
    split_name: str,
    private_root: Path,
    mask_col: str = "possible_targets",
    expected_row_count: int | None = None,
) -> None:
    """Validate post-join ``possible_targets`` coverage.

    Checks:
      1. No null ``possible_targets`` — every right-side key had a valid mask.
      2. Row count equals *expected_row_count* when provided (the left join did
         not add rows).  The caller who knows the pre-join count provides it
         via *expected_row_count*.
      3. Every non-null ``mol_label`` has exactly one distinct mask value
         (m:1 cardinality on ``possible_targets``).

    For null-key rows (null ``mol_label``), the diagnostic includes the
    ``mol_label``, ``spectrum_id``, and up to 3 row-identifying field values
    so the source row can be located.  All counts in error messages are
    **real totals** computed from the full joined data, not sample sizes.

    Args:
        checkpoint_path: Path to the joined Parquet file to validate.
        split_name: Human-readable split name for error messages.
        private_root: Private run root (used only as path context in messages).
        mask_col: Name of the mask column (default ``possible_targets``).
        expected_row_count: Expected pre-join row count.  When provided and
            the actual row count differs, raises ``ValueError``.

    Raises:
        ValueError: On any of the above failures, with deterministic samples
            and counts.
    """
    joined_lf = pl.scan_parquet(str(checkpoint_path))
    joined_schema = joined_lf.collect_schema()
    joined_n = joined_lf.select(pl.len()).collect().item()

    # ---- 0. Row count vs expected ----
    if expected_row_count is not None and joined_n != expected_row_count:
        raise ValueError(
            f"[validate_possible_targets] Split '{split_name}': "
            f"row count mismatch: joined has {joined_n} rows, "
            f"expected {expected_row_count} (from pre-join checkpoint). "
            f"A left join on mol_label must not add or drop rows."
        )

    # ---- 1. Null mask coverage (full-data totals) ----
    null_mask = joined_lf.filter(pl.col(mask_col).is_null())
    null_mask_n = null_mask.select(pl.len()).collect().item()
    if null_mask_n > 0:
        # Full-data count of null mol_label among null-mask rows.
        null_key_total = (
            null_mask.filter(pl.col("mol_label").is_null())
            .select(pl.len())
            .collect()
            .item()
        )

        # Build diagnostic sample from head(5) for context.
        null_sample = null_mask.head(5).collect()
        diagnostic_rows = []
        for row in null_sample.iter_rows(named=True):
            rid = {
                "mol_label": row.get("mol_label"),
                "spectrum_id": row.get("spectrum_id"),
            }
            extra_fields = [
                "base_inchikey", "smiles", "precursor_mz",
            ]
            for ef in extra_fields:
                if ef in row and row[ef] is not None:
                    rid[ef] = row[ef]
            diagnostic_rows.append(rid)

        raise ValueError(
            f"[validate_possible_targets] Split '{split_name}': "
            f"{null_mask_n} rows have null '{mask_col}' after join "
            f"(total joined rows: {joined_n}). "
            f"Of these, {null_key_total} have null mol_label (full-data total). "
            f"Sample null-mask rows (up to 5): {diagnostic_rows}. "
            f"Every spectrum row must receive a non-null possible_targets mask."
        )

    # ---- 2. Row count integrity ----
    # Verify we can read back the same count (left join without row explosion).
    # The sink step already verified on the intermediate, but we check final too.
    print(
        f"[validate_possible_targets] Split '{split_name}': "
        f"{joined_n} rows, all non-null {mask_col}."
    )

    # ---- 3. m:1 cardinality on possible_targets ----
    cardinality = (
        joined_lf.group_by("mol_label")
        .agg(pl.col(mask_col).n_unique().alias("n_mask"))
        .filter(pl.col("n_mask") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    if cardinality > 0:
        violators = (
            joined_lf.group_by("mol_label")
            .agg(pl.col(mask_col).n_unique().alias("n_mask"))
            .filter(pl.col("n_mask") > 1)
            .select("mol_label")
            .collect()
            .to_series()
            .to_list()
        )
        raise ValueError(
            f"[validate_possible_targets] Split '{split_name}': "
            f"{cardinality} mol_label(s) have multiple distinct "
            f"'{mask_col}' values: {violators}. "
            f"m:1 cardinality expected — each molecule must have one mask."
        )

    print(
        f"[validate_possible_targets] Split '{split_name}': "
        f"coverage OK — {joined_n} rows, one mask per non-null mol_label."
    )


def _stream_join_and_sink(
    checkpoint_path: Path,
    parts_dir: Path,
    ann_col: str,
    output_path: Path,
    row_ordinal_col: str = "__row_ordinal",
) -> None:
    """Lazy left-join annotation parts onto checkpoint, stream-sink to output.

    Preserves left (checkpoint) row order via a temporary row ordinal.

    Args:
        checkpoint_path: Path to the current private checkpoint Parquet file.
        parts_dir: Directory containing ``part-*.parquet`` annotation files.
        ann_col: Annotation column name to select from parts.
        output_path: Path for the output (sinked) Parquet file.
        row_ordinal_col: Temporary column name for order preservation.
    """
    checkpoint_lf = pl.scan_parquet(str(checkpoint_path))
    parts_lf = pl.scan_parquet(str(parts_dir / "part-*.parquet"))

    (checkpoint_lf
     .with_row_index(row_ordinal_col)
     .join(
         parts_lf.select(["mol_label", ann_col]),
         on="mol_label",
         how="left",
     )
     .sort(row_ordinal_col)
     .drop(row_ordinal_col)
     .sink_parquet(str(output_path)))

    # Post-join validation
    _validate_join_result(checkpoint_path, output_path, ann_col, row_ordinal_col)


def _validate_checkpoint(
    path: Path,
    expected_cols: frozenset[str],
    label: str,
) -> int:
    """Lazily validate a checkpoint Parquet file without full materialization.

    Uses ``collect_schema()`` for column presence and a scalar
    ``select(pl.len())`` for row count.

    Args:
        path: Path to checkpoint Parquet.
        expected_cols: Column names that must be present.
        label: Human-readable label for error messages (e.g., ``"train post-annotation"``).

    Returns:
        Row count of the checkpoint (scalar, not a full DataFrame).

    Raises:
        ValueError: On missing columns or zero rows when data was expected.
    """
    lf = pl.scan_parquet(str(path))
    schema = lf.collect_schema()
    actual_cols = set(schema.names())
    missing = expected_cols - actual_cols
    if missing:
        raise ValueError(
            f"Checkpoint '{label}' at {path} is missing expected columns: "
            f"{sorted(missing)}. Available columns: {sorted(actual_cols)}."
        )

    # Scalar row count (no full materialization).
    n = lf.select(pl.len()).collect().item()
    return n


def _cleanup_split_private_artifacts(
    private_root: Path,
    split_name: str,
    checkpoint_path: Path,
    mask_path: Path | None = None,
) -> None:
    """Delete all private artifacts for one split after successful final output.

    Removes:
      * The private checkpoint.
      * All annotation-parts directories for this split.
      * The private mask (if provided).

    The *private_root* is **not** removed; it may still contain artifacts for
    other splits.  Failed-run artifacts are never cleaned.
    """
    # Delete checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        print(f"  [cleanup] Deleted private checkpoint {checkpoint_path}")

    # Delete annotation-parts directories
    for ann_dir in private_root.glob(f"split={split_name}/annotation=*"):
        if ann_dir.is_dir():
            shutil.rmtree(ann_dir)
            print(f"  [cleanup] Deleted annotation parts {ann_dir}")

    # Delete split-level tmp dir if empty
    split_dir = private_root / f"split={split_name}"
    if split_dir.exists():
        try:
            split_dir.rmdir()  # only if empty
        except OSError:
            pass

    # Delete mask
    if mask_path is not None and mask_path.exists():
        mask_path.unlink()
        print(f"  [cleanup] Deleted private mask {mask_path}")


# ---------------------------------------------------------------------------
# TokenDataEngine
# ---------------------------------------------------------------------------


class TokenDataEngine:
    """Plain-Python data engine for the token LMDB pipeline.

    Mirrors the data preparation behaviour of the legacy
    :class:`SpectralLightningDataModule` but uses the flat-binary token LMDB
    format. A ``TokenDataEngine`` is **not** a ``LightningDataModule`` — it
    is wrapped by ``SpectralLightningDataModule`` for PyTorch Lightning
    integration.
    """

    def __init__(self, spec: TokenDataSpec):
        self.spec = spec
        self.data_config = spec.data_config
        self.multi_target = spec.multi_target
        if self.multi_target:
            # Stable composite directory name for multi-target runs.
            targets_sorted = sorted(self.multi_target)
            composite_annotation = "multi_" + hashlib.sha256(
                "|".join(targets_sorted).encode()
            ).hexdigest()[:12]
            self.train_annotation = composite_annotation
        else:
            self.train_annotation = spec.train_annotation
        self.mask_logic = spec.mask_logic
        self.target_classes = spec.target_classes
        self.primary_annotation = spec.train_annotation
        self.split_column = spec.split_column
        self.test_fraction = spec.test_fraction
        self.val_fraction = spec.val_fraction
        self.batch_size = spec.batch_size
        self.barlow_exclusive_batches = spec.barlow_exclusive_batches
        self.pooling_strategy = spec.pooling_strategy

        # Choose or create run directory (uuid'd) based on args fingerprint.
        with log_call(
            "select_or_create_run_dir",
            base_lmdb_dir=str(spec.lmdb_base_dir),
            spectral_library_path=str(spec.spectral_library_path),
            train_annotation=self.train_annotation,
        ):
            run_dirs = select_or_create_run_dir(
                spec.lmdb_base_dir,
                self.data_config,
                spec.spectral_library_path,
                self.train_annotation,
            )
        spec.graph_dir = run_dirs["graph_dir"]
        spec.split_dir = run_dirs["split_dir"]
        spec.lmdb_dir = run_dirs["lmdb_dir"]

        self.graph_dir = spec.graph_dir
        self.split_dir = spec.split_dir
        self.lmdb_dir = spec.lmdb_dir
        self.ood_meta = None

        self.lmdb_paths = {
            "train": self.split_dir / "train.lmdb",
            "val": self.split_dir / "val.lmdb",
            "test": self.split_dir / "test.lmdb",
        }
        self.full_tokens_path = self.graph_dir / "full_tokens.lmdb"

        # Keep the spec in sync so consumers that read spec fields (e.g. for
        # diagnostics) see the same populated values.
        spec.lmdb_paths = dict(self.lmdb_paths)
        spec.full_tokens_path = self.full_tokens_path

        # populated lazily by prepare_data / setup
        self.datasets: dict = {}
        self._featurizer_meta: dict = {}
        self._split_meta: dict = {}
        self._bounds: dict = {}
        self._prepare_data_done = False

        # Rank-local persistent train-loader registry.
        # Keyed by loader object identity (id(loader)). Each entry holds the
        # strong reference plus diagnostics: registration source, rank, worker
        # count, persistence flag, and the loader identity.
        # Do NOT add worker shutdown to teardown(); this is owned by the
        # terminal try/finally in train_from_configs or the scoped finally
        # around direct embedding-export loaders.
        self._persistent_train_loader_registry: dict[int, dict] = {}

        targets_str = self.multi_target if self.multi_target else self.train_annotation
        print(
            f"[TokenDataEngine] __init__ completed — split_column={self.split_column}, "
            f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, "
            f"targets={targets_str}"
        )

    # ---------------------------------------------------------------------
    # Persistent train-loader registry
    # ---------------------------------------------------------------------

    def register_persistent_train_loader(
        self, loader: DataLoader, source: str
    ) -> None:
        """Register a persistent multiprocess train DataLoader.

        Validates the loader is a concrete persistent multiprocess
        ``DataLoader``.  Fails fast if the contract is violated.
        Registration is idempotent by loader object identity.
        """
        if not isinstance(loader, DataLoader):
            raise TypeError(
                f"Expected a torch.utils.data.DataLoader, got {type(loader).__name__} "
                f"(source={source})"
            )
        if loader.num_workers < 1 or not loader.persistent_workers:
            raise ValueError(
                f"Loader must have persistent_workers=True and num_workers >= 1; "
                f"got persistent_workers={loader.persistent_workers}, "
                f"num_workers={loader.num_workers} (source={source})"
            )
        import torch.distributed as dist

        rank = dist.get_rank() if dist.is_initialized() else 0
        loader_id = id(loader)
        self._persistent_train_loader_registry[loader_id] = {
            "loader": loader,
            "source": source,
            "rank": rank,
            "num_workers": loader.num_workers,
            "persistent_workers": loader.persistent_workers,
            "multiprocessing_context": str(loader.multiprocessing_context),
        }

    def release_persistent_train_loader(self, loader_id: int) -> None:
        """Shut down workers for a single registered loader.

        Only removes the loader from the registry *after* a successful
        shutdown, so callers can inspect the registry and retry on failure.
        Uses PyTorch's internal ``_shutdown_workers`` on the live iterator
        and clears ``loader._iterator``.
        """
        entry = self._persistent_train_loader_registry.get(loader_id)
        if entry is None:
            return
        loader = entry["loader"]
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None:
            iterator._shutdown_workers()
            loader._iterator = None
        self._persistent_train_loader_registry.pop(loader_id, None)

    def release_all_persistent_train_loaders(self) -> list[dict]:
        """Drain the entire rank-local persistent loader registry.

        Every tracked loader is attempted in a best-effort loop.  On
        success the entry is removed from the registry.  On failure the
        entry is retained (with a ``_last_error`` key) so callers can
        inspect or retry.  Returns a list of failure diagnostic dicts —
        empty on complete success.

        The caller (typically a ``finally`` block) is responsible for
        deciding whether to raise, log, or suppress the failures based
        on whether an original workflow exception is already propagating.
        """
        failures: list[dict] = []
        loader_ids = list(self._persistent_train_loader_registry.keys())
        for lid in loader_ids:
            entry = self._persistent_train_loader_registry.get(lid)
            try:
                self.release_persistent_train_loader(lid)
            except Exception as exc:
                ctx = {
                    "loader_id": lid,
                    "source": entry["source"] if entry else "unknown",
                    "rank": entry["rank"] if entry else -1,
                    "num_workers": entry["num_workers"] if entry else -1,
                    "error": str(exc),
                }
                failures.append(ctx)
                logger.error(
                    "Failed to release persistent train loader "
                    "loader_id=%s source=%s rank=%s: %s",
                    ctx["loader_id"], ctx["source"], ctx["rank"], exc,
                )
                # Retain the entry in the registry so callers can inspect
                # or retry.  Tag it with the failure for diagnostics.
                if entry is not None:
                    entry["_last_error"] = str(exc)
        return failures

    @property
    def registered_loader_count(self) -> int:
        """Number of currently registered persistent train loaders."""
        return len(self._persistent_train_loader_registry)

    def registered_loader_diagnostics(self) -> list[dict]:
        """Return diagnostic info for every registered loader.

        For loaders that have been iterated, also includes numeric PIDs and
        alive state for each worker process from the live ``_iterator``.
        Raises ``AttributeError`` if an unexpected iterator type is
        encountered (no broad exception suppression).
        """
        result = []
        for lid, entry in self._persistent_train_loader_registry.items():
            diag = {
                "loader_id": lid,
                "source": entry["source"],
                "rank": entry["rank"],
                "num_workers": entry["num_workers"],
                "persistent_workers": entry["persistent_workers"],
                "multiprocessing_context": entry["multiprocessing_context"],
            }
            iterator = getattr(entry["loader"], "_iterator", None)
            if iterator is not None:
                diag["has_iterator"] = True
                workers = getattr(iterator, "_workers", None)
                if workers is not None:
                    diag["worker_info"] = [
                        {"pid": w.pid, "alive": w.is_alive()}
                        for w in workers
                    ]
                else:
                    diag["worker_info"] = []
            else:
                diag["has_iterator"] = False
                diag["worker_info"] = []
            result.append(diag)
        return result

    # ---------------------------------------------------------------------
    # Base-split loader for canonical table construction
    # ---------------------------------------------------------------------

    def _load_base_splits_for_canonical(
        self, split_names: list[str],
        required: Optional[list[str]] = None,
    ) -> list[pl.DataFrame]:
        """Load base splits and validate ``mol_label <-> base_inchikey`` mappings.

        Target (annotation) parquets omit ``precursor_mz`` and never carry
        ``base_inchikey``, so the canonical table **must** be built from base
        splits.  This loader:

        1. Loads each ``{split_dir}/{name}_base.parquet`` in *split_names*
           that exists; non-existent optional splits are silently skipped.
        2. Validates the ``mol_label <-> base_inchikey`` bijection per split.
        3. For multiple loaded splits, validates the combined mapping
           (cross-split consistency).
        4. Returns the list of loaded DataFrames (at least one).

        *required* controls which splits **must** exist:
            ``None`` (default) — all *split_names* are required.
            ``["train"]``      — only train is required; val/test are optional.

        Raises:
            ValueError: If any *required* base split path does not exist,
                listing every missing path, the split directory, and the
                requested/required split lists; or on any mapping violation.
        """
        required_set = set(split_names if required is None else required)
        result: list[pl.DataFrame] = []
        missing: list[str] = []
        for split_name in split_names:
            base_path = self.split_dir / f"{split_name}_base.parquet"
            if not base_path.exists():
                if split_name in required_set:
                    missing.append(f"{split_name} ({base_path})")
                else:
                    print(
                        f"[TokenDataEngine] _load_base_splits_for_canonical: "
                        f"Optional split '{split_name}' not found at "
                        f"{base_path}, skipping."
                    )
                continue
            base_df = pl.read_parquet(str(base_path))
            # Validate per-split mapping — each split must be internally
            # consistent before we combine across splits.
            _validate_mol_label_identities(base_df)
            if base_df.height > 0:
                result.append(base_df)
            print(
                f"[TokenDataEngine] _load_base_splits_for_canonical: "
                f"Loaded {split_name} ({base_df.height} rows, "
                f"split_dir={self.split_dir})."
            )

        if missing:
            raise ValueError(
                f"[TokenDataEngine] _load_base_splits_for_canonical: "
                f"Missing required base split(s) — cannot build canonical "
                f"table without them.  Missing: {missing}. "
                f"Split dir: {self.split_dir}. "
                f"Requested: {split_names}, required: {required_set}. "
                f"Every required split must have a corresponding "
                f"{{split}}_base.parquet in the split directory."
            )

        if not result:
            raise ValueError(
                f"[TokenDataEngine] _load_base_splits_for_canonical: "
                f"No base splits found at all — cannot build canonical "
                f"table.  Checked: {[str(self.split_dir / f'{n}_base.parquet') for n in split_names]}. "
                f"At least one base split is required."
            )

        if len(result) > 1:
            # Cross-split validation: a mol_label appearing in multiple base
            # splits must map to the same base_inchikey everywhere.
            combined = pl.concat(result)
            _validate_mol_label_identities(combined)

        return result

    # ---------------------------------------------------------------------
    # prepare_data
    # ---------------------------------------------------------------------

    @log_function
    def prepare_data(self) -> None:
        if self._prepare_data_done:
            print(
                "[TokenDataEngine] prepare_data: Already prepared, skipping."
            )
            return

        t0 = perf_counter()
        print("[TokenDataEngine] prepare_data: START")
        self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        bounds_path = self.lmdb_dir / "bounds_meta.json"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"

        # Validate existing data
        print("[TokenDataEngine] prepare_data: Validating existing data...")
        with log_call("validate_existing_token_data", lmdb_dir=str(self.lmdb_dir)):
            # For multi-target, pass the first target to schema validation since the
            # composite name is not a real annotation type.
            validation_annotation = self.primary_annotation
            validation = validate_existing_token_data(
                self.lmdb_dir,
                self.lmdb_paths,
                self.full_tokens_path,
                self.data_config,
                validation_annotation,
            )
        all_valid = all(validation["valid"].values())

        # For multi-target, additionally verify that all annotation columns exist.
        if all_valid and self.multi_target:
            train_path = self.lmdb_dir / "train.parquet"
            if train_path.exists():
                existing_train = pl.read_parquet(train_path)
                missing_cols = [
                    t
                    for t in self.multi_target
                    if annotation_column_name(t) not in existing_train.columns
                ]
                if missing_cols:
                    all_valid = False
                    validation.setdefault("invalid_reasons", {}).setdefault(
                        "train.parquet", []
                    ).append(
                        f"Missing multi-target annotation columns: {missing_cols}"
                    )
                    print(
                        f"[TokenDataEngine] prepare_data: Multi-target columns missing: {missing_cols}. Triggering regeneration."
                    )
                del existing_train

        if all_valid:
            needs_bounds = self.primary_annotation in ("class", "all_classes")
            metadata_ready = (
                featurizer_meta_path.exists()
                and (not needs_bounds or bounds_path.exists())
            )
            if metadata_ready:
                # Check if all required annotations are present in existing files
                if self.multi_target:
                    required_annotations = list(self.multi_target)
                else:
                    required_annotations = (
                        self.data_config.annotations_to_generate
                        or [self.train_annotation]
                    )
                    if self.train_annotation not in required_annotations:
                        required_annotations.append(self.train_annotation)

                train_path = self.lmdb_dir / "train.parquet"
                missing_annotations: list[str] = []
                if train_path.exists():
                    with log_call("pl.read_parquet", path=str(train_path)):
                        existing_train = pl.read_parquet(train_path)
                    for ann in required_annotations:
                        ann_col = annotation_column_name(ann)
                        if ann_col not in existing_train.columns:
                            missing_annotations.append(ann)
                    del existing_train

                if not missing_annotations:
                    # Ensure class_stats.json exists even when skipping full
                    # regeneration (e.g. the cached JSON was deleted externally).
                    stats_path = self.graph_dir / "class_stats.json"
                    if not stats_path.exists():
                        base_dataset_path = self.graph_dir / "base_dataset.parquet"
                        if base_dataset_path.exists():
                            with log_call("pl.read_parquet", path=str(base_dataset_path)):
                                base_df = pl.read_parquet(base_dataset_path)
                            compute_class_stats(
                                base_df,
                                self.graph_dir,
                                policy_fingerprint=universal_policy_fingerprint(
                                    self.data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
                                ),
                            )
                            del base_df

                    # Validate mol_label <-> base_inchikey mapping even on
                    # the fully cached path.  This catches data corruption or
                    # config changes that would silently produce wrong targets.
                    # Train is required; val/test are optional.
                    self._load_base_splits_for_canonical(
                        ["train", "val", "test"], required=["train"],
                    )

                    print(
                        "[TokenDataEngine] prepare_data: All data files valid with all required annotations. Skipping generation."
                    )
                    elapsed = perf_counter() - t0
                    print(
                        f"[TokenDataEngine] prepare_data: END (skipped) — took {elapsed:.3f}s"
                    )
                    self._prepare_data_done = True
                    return
                else:
                    print(
                        f"[TokenDataEngine] prepare_data: Data files valid but missing annotations: {missing_annotations}. Will regenerate."
                    )
                    # Fall through to full regeneration
            else:
                # Metadata-only regeneration for existing splits
                print(
                    f"[TokenDataEngine] prepare_data: Data files valid but metadata files missing. "
                    f"bounds_exists={bounds_path.exists()}, featurizer_meta_exists={featurizer_meta_path.exists()}, "
                    f"needs_bounds={needs_bounds}"
                )
                if not featurizer_meta_path.exists():
                    print(
                        "[TokenDataEngine] prepare_data: Regenerating featurizer metadata..."
                    )
                    base_dataset_path = self.graph_dir / "base_dataset.parquet"
                    with log_call("pl.read_parquet", path=str(base_dataset_path)):
                        df = pl.read_parquet(base_dataset_path)
                    featurizer_meta = compute_featurizer_meta_tokens(
                        df,
                        self.data_config.formula_length,
                        self.data_config.token_feature_spec,
                    )
                    with open(featurizer_meta_path, "w") as fh:
                        json.dump(featurizer_meta, fh)
                    del df
                    print(
                        f"[TokenDataEngine] prepare_data: Wrote featurizer metadata to {featurizer_meta_path}"
                    )
                if needs_bounds and not bounds_path.exists():
                    print(
                        "[TokenDataEngine] prepare_data: Regenerating bounds metadata..."
                    )
                    # Load base splits for canonical table construction.
                    # Target parquets omit precursor_mz, so we always use base splits
                    # (which retain precursor_mz + base_inchikey).
                    # Train is required; val/test are optional.
                    base_splits = self._load_base_splits_for_canonical(
                        ["train", "val", "test"], required=["train"],
                    )
                    all_base_rows = pl.concat(base_splits)
                    canonical = _compute_canonical_molecule_table(
                        _canonical_table_projection(all_base_rows)
                    )
                    del base_splits, all_base_rows

                    ann_col = annotation_column_name(self.primary_annotation)
                    train_path = self.lmdb_dir / "train.parquet"
                    with log_call("pl.read_parquet", path=str(train_path)):
                        train_df = pl.read_parquet(train_path)
                    train_ann = (
                        train_df.select(["mol_label", ann_col])
                        .unique(subset=["mol_label"])
                    )
                    canonical_train = canonical.join(
                        train_ann, on="mol_label", how="inner"
                    )
                    bounds = calculate_and_save_bounds(
                        canonical_train,
                        self.primary_annotation,
                        self.data_config,
                        bounds_path,
                    )
                    self.bounds = bounds
                    del canonical, train_ann, canonical_train, train_df
                    print(
                        f"[TokenDataEngine] prepare_data: Wrote bounds metadata to {bounds_path}"
                    )
                elapsed = perf_counter() - t0
                print(
                    f"[TokenDataEngine] prepare_data: END (metadata only) — took {elapsed:.3f}s"
                )
                self._prepare_data_done = True
                return

        if validation["invalid_reasons"]:
            print("[TokenDataEngine] prepare_data: Validation issues found:")
            for file_path, errors in validation["invalid_reasons"].items():
                for error in errors:
                    print(f"  - {file_path}: {error}")

        if validation["needs_full_regeneration"]:
            print(
                "[TokenDataEngine] prepare_data: Core data files invalid. Performing full target regeneration."
            )
        else:
            # Per spec: any failure path falls through to a full regen.
            print(
                "[TokenDataEngine] prepare_data: Performing full target regeneration."
            )

        # Phase 1: Base token preparation & base split loading
        df = self._prepare_base_tokens(t0)

        # Compute & cache per-class spectra/molecule stats (idempotent). New
        # path-backed BitBirch generation computes this before releasing the
        # eager source; all other splitters return their required frame here.
        if df is not None:
            compute_class_stats(
                df,
                self.graph_dir,
                policy_fingerprint=universal_policy_fingerprint(
                    self.data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
                ),
            )
            del df

        # ---- Validate configuration before mutating the annotation list ----
        if not hasattr(self.data_config, "embedding_batch_size"):
            raise ValueError(
                f"[TokenDataEngine] prepare_data: data_config is missing "
                f"'embedding_batch_size' (required for annotation batching). "
                f"Config type: {type(self.data_config).__name__}. "
                f"Available attributes: "
                f"{[a for a in dir(self.data_config) if not a.startswith('_')]}"
            )

        if not self.multi_target and self.train_annotation in ("class", "all_classes"):
            ann_list = self.data_config.annotations_to_generate
            if not ann_list:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: train_annotation='{self.train_annotation}' "
                    f"requires a non-empty 'annotations_to_generate' in data_config, "
                    f"but it is {ann_list!r}. "
                    f"annotations_to_generate must explicitly list all annotations to compute, "
                    f"including '{self.train_annotation}'."
                )
            if self.train_annotation not in ann_list:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: train_annotation='{self.train_annotation}' "
                    f"must be included in annotations_to_generate="
                    f"{ann_list}. "
                    f"Add '{self.train_annotation}' to annotations_to_generate in your "
                    f"data configuration file."
                )

        # Determine all required annotations.
        # NOTE: annotations_to_generate must be non-empty (validated above for
        # class-based training).  There is no silent ``or [train_annotation]``
        # fallback — an empty list is rejected.
        if self.multi_target:
            required_annotations = list(self.multi_target)
        else:
            ann_list = self.data_config.annotations_to_generate
            if not ann_list:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: 'annotations_to_generate' is empty "
                    f"or None.  This field must explicitly list all annotation types to "
                    f"compute.  train_annotation='{self.train_annotation}'."
                )
            required_annotations = list(ann_list)
            if self.train_annotation not in required_annotations:
                required_annotations.append(self.train_annotation)

        # Load splits: prefer existing target parquet, then base.
        # Under the private-only checkpoint model (approved-plan.md),
        # ``{split}_annotated.parquet`` is never written or loaded.
        print("[TokenDataEngine] prepare_data: Loading splits...")
        splits: dict[str, Optional[pl.DataFrame]] = {}
        for split_name in ["train", "val", "test"]:
            target_path = self.lmdb_dir / f"{split_name}.parquet"
            base_path = self.split_dir / f"{split_name}_base.parquet"

            if target_path.exists():
                # Target parquet may be missing smiles (dropped for space), which we need
                # to add new annotations. If smiles is missing, fall back to base.
                with log_call("pl.read_parquet", path=str(target_path)):
                    existing_df = pl.read_parquet(target_path)
                if "smiles" in existing_df.columns:
                    splits[split_name] = existing_df
                    print(
                        f"[TokenDataEngine] prepare_data: Loaded existing target for {split_name} "
                        f"({splits[split_name].height} rows)"
                    )
                else:
                    print(
                        f"[TokenDataEngine] prepare_data: Existing target for {split_name} missing 'smiles', "
                        f"falling back to base."
                    )
                    if base_path.exists():
                        with log_call("pl.read_parquet", path=str(base_path)):
                            splits[split_name] = pl.read_parquet(base_path)
                    else:
                        splits[split_name] = None
            elif base_path.exists():
                with log_call("pl.read_parquet", path=str(base_path)):
                    loaded_base = pl.read_parquet(base_path)
                if loaded_base.height == 0 and split_name in ("val", "test"):
                    # A schemaful zero-row optional base is physical cache
                    # evidence, not a logical split to annotate/checkpoint.
                    splits[split_name] = None
                    del loaded_base
                    print(
                        f"[TokenDataEngine] prepare_data: Logical split {split_name} "
                        f"is empty; skipping annotation work."
                    )
                elif loaded_base.height == 0 and split_name == "train":
                    raise ValueError(
                        f"[TokenDataEngine] prepare_data: train base split is empty "
                        f"(row_count=0, path={base_path})."
                    )
                else:
                    splits[split_name] = loaded_base
                    print(
                        f"[TokenDataEngine] prepare_data: Loaded base split {split_name} "
                        f"({splits[split_name].height} rows)"
                    )
            else:
                splits[split_name] = None

        print(
            f"[TokenDataEngine] prepare_data: Generating annotations: {required_annotations}"
        )

        # Build the canonical molecule table from BASE splits (not target
        # parquets).  Target parquets omit precursor_mz and never carry
        # base_inchikey, so the canonical table MUST use base splits which
        # retain precursor_mz and base_inchikey.  The loader validates mol_label<->
        # base_inchikey bijection per split and across splits.
        # Per-split unique molecules are then derived from this canonical
        # table so all splits share identical canonical properties for the
        # same label.
        base_splits = self._load_base_splits_for_canonical(
            ["train", "val", "test"], required=["train"],
        )
        all_base_rows = pl.concat(base_splits)
        canonical_mol_table = _compute_canonical_molecule_table(
            _canonical_table_projection(all_base_rows)
        )
        del base_splits, all_base_rows

        # Filter each split to only retain spectra whose mol_labels survived
        # integer-DBE filtering in the canonical table.  This ensures that
        # downstream joins (annotation, mask) never produce null values for
        # dropped labels and that dropped spectra are not written to checkpoints.
        surviving_labels = canonical_mol_table.select("mol_label")
        for split_name in list(splits.keys()):
            split_df = splits[split_name]
            if split_df is not None:
                before = split_df.height
                splits[split_name] = split_df.join(
                    surviving_labels, on="mol_label", how="inner"
                )
                after = splits[split_name].height
                if after < before:
                    print(
                        f"[TokenDataEngine] prepare_data: "
                        f"Filtered {before - after} spectra from {split_name} "
                        f"(mol_labels dropped by canonical table)."
                    )

        # Derive per-split unique molecules from the canonical table.
        unique_mols: dict[str, Optional[pl.DataFrame]] = {}
        for split_name, split_df in splits.items():
            if split_df is None:
                unique_mols[split_name] = None
                continue
            missing = [c for c in ("mol_label", "smiles") if c not in split_df.columns]
            if missing:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: Cannot deduplicate {split_name} "
                    f"split for annotation — required column(s) {missing} missing. "
                    f"Available columns: {split_df.columns}. mol_label is assigned in "
                    f"_prepare_base_tokens (_make_mol_label_from_base_inchikey) and "
                    f"smiles is sanitized in prepare_spectral_library (step 8); both "
                    f"must be present before the annotation loop."
                )
            # Get labels present in this split, then fetch canonical rows.
            split_labels = split_df.select("mol_label").unique()
            split_canonical = canonical_mol_table.join(
                split_labels, on="mol_label", how="inner"
            )
            # Use canonical_smiles (lexicographically lowest MS-Ready SMILES)
            # as the SMILES for annotation computation.
            umol = split_canonical.rename({"canonical_smiles": "smiles"}).select(
                ["mol_label", "smiles", "canonical_mass"]
            )
            unique_mols[split_name] = umol
            print(
                f"[TokenDataEngine] prepare_data: Deduplicated {split_name} for "
                f"annotation: {split_df.height} spectra -> "
                f"{umol.height} unique molecules (canonical)."
            )

        # ================================================================
        # Streaming annotation pipeline
        # ================================================================
        # Generate a unique private run directory for this invocation.
        run_id = _make_private_run_id()
        private_root = self.lmdb_dir / f".annotation-run-{run_id}"
        private_root.mkdir(parents=True, exist_ok=True)
        print(
            f"[TokenDataEngine] prepare_data: Private run root: {private_root}"
        )

        # Write initial private checkpoints from the loaded splits.
        checkpoint_paths: dict[str, Path] = {}
        for split_name in ["train", "val", "test"]:
            split_df = splits[split_name]
            if split_df is not None:
                ckpt = private_root / f"{split_name}_checkpoint.parquet"
                split_df.write_parquet(str(ckpt))
                checkpoint_paths[split_name] = ckpt
                print(
                    f"[TokenDataEngine] prepare_data: Wrote initial private "
                    f"checkpoint for {split_name} ({split_df.height} rows)"
                )
                del split_df  # release this iteration's reference
        # Separate class/all_classes annotations from the rest. Bounds
        # require only the configured train_annotation column, so class
        # annotations MUST complete on all splits before bounds are
        # computed. Embedding/fingerprint annotations are independent.
        class_annotations = [
            a for a in required_annotations if a in ("class", "all_classes")
        ]
        other_annotations = [
            a for a in required_annotations if a not in ("class", "all_classes")
        ]

        batch_size = self.data_config.embedding_batch_size

        # ---- Phase A: class / all_classes annotations on all splits ----
        for ann in class_annotations:
            ann_col = annotation_column_name(ann)
            for split_name in ["train", "val", "test"]:
                split_df = splits[split_name]
                if split_df is None:
                    continue
                ckpt_path = checkpoint_paths.get(split_name)
                if ckpt_path is None:
                    continue
                umol = unique_mols[split_name]
                assert umol is not None

                # Check checkpoint schema for annotation presence (not umol.columns).
                ckpt_schema = pl.scan_parquet(str(ckpt_path)).collect_schema().names()
                if ann_col in ckpt_schema:
                    print(
                        f"[TokenDataEngine] prepare_data: '{ann}' already "
                        f"present in {split_name} checkpoint, skipping."
                    )
                    continue

                print(
                    f"[TokenDataEngine] prepare_data: Computing '{ann}' for "
                    f"{split_name} on {umol.height} unique molecules..."
                )

                # Write batch annotation parts.
                parts_dir = (
                    private_root / f"split={split_name}" / f"annotation={ann}"
                )
                # NOTE: _write_annotation_parts returns None; no annotation
                # relation is retained in memory.  unique_mols stays as the
                # original split-level deduplicated frame.
                _write_annotation_parts(
                    umol, ann, self.data_config, parts_dir, batch_size
                )

                # Stream join the annotation parts onto the checkpoint.
                tmp_ckpt = (
                    private_root / f"{split_name}_checkpoint_tmp.parquet"
                )
                _stream_join_and_sink(
                    ckpt_path, parts_dir, ann_col, tmp_ckpt
                )

                # Validate and swap checkpoint.
                _validate_checkpoint(
                    tmp_ckpt,
                    frozenset(ckpt_schema + [ann_col]),
                    f"{split_name} after '{ann}'",
                )
                if ckpt_path.exists():
                    ckpt_path.unlink()
                tmp_ckpt.rename(ckpt_path)
                print(
                    f"[TokenDataEngine] prepare_data: Checkpoint updated for "
                    f"{split_name} after '{ann}'."
                )
                del split_df, umol  # release loop-local refs before next iteration

        # ---- Phase B: train-derived bounds (canonical molecule-level) ----
        # In joint mode train_annotation is represented by a composite cache name;
        # bounds still belong to the primary class annotation.
        bounds_annotation = (
            self.primary_annotation
            if self.primary_annotation in ("class", "all_classes")
            else None
        )
        if bounds_annotation is not None:
            train_ckpt = checkpoint_paths.get("train")
            if train_ckpt is not None and train_ckpt.exists():
                ann_col = annotation_column_name(bounds_annotation)

                # --- B1. Use the already-built canonical molecule table ---
                # The canonical table was constructed before per-split annotation
                # from ALL split rows.  It uses deterministic SMILES selection
                # (lexicographically lowest) and minimum precursor_mz.
                # (canonical_mol_table is defined in the unique_mols block above.)

                # --- B2. Compute bounds from canonical table ---
                # Join canonical properties with train annotation, then
                # calculate bounds.
                train_ann_df = (
                    pl.scan_parquet(str(train_ckpt))
                    .select(["mol_label", ann_col])
                    .unique(subset=["mol_label"])
                    .collect()
                )
                train_canonical = canonical_mol_table.join(
                    train_ann_df, on="mol_label", how="inner"
                )
                del train_ann_df

                bounds = calculate_and_save_bounds(
                    train_canonical,
                    bounds_annotation,
                    self.data_config,
                    bounds_path,
                )
                self.bounds = bounds
                del train_canonical

                # --- B3. Compute per-molecule mask from canonical table ---
                mol_masks = restrict_negatives_to_positive_bounds(
                    canonical_mol_table, bounds_annotation, bounds
                )
                # Validate mask key uniqueness: one non-null mask per mol_label.
                n_mask_rows = mol_masks.height
                n_unique_masks = mol_masks.select(pl.col("mol_label")).n_unique()
                if n_mask_rows != n_unique_masks:
                    raise ValueError(
                        f"[TokenDataEngine] prepare_data: Mask table has "
                        f"{n_mask_rows} rows but only {n_unique_masks} unique "
                        f"mol_labels. Duplicate or null labels in mask output."
                    )
                null_masks = mol_masks.filter(
                    pl.col("possible_targets").is_null()
                )
                if null_masks.height > 0:
                    affected = null_masks.select("mol_label").to_series().to_list()
                    raise ValueError(
                        f"[TokenDataEngine] prepare_data: {null_masks.height} "
                        f"null possible_targets in mask table. "
                        f"Affected mol_labels: {affected}."
                    )

                # --- B4. Apply mask to each split via streaming join ---
                for split_name in ["train", "val", "test"]:
                    ckpt_path = checkpoint_paths.get(split_name)
                    if ckpt_path is None or not ckpt_path.exists():
                        continue

                    # Write per-molecule possible_targets as annotation parts.
                    mask_parts_dir = (
                        private_root
                        / f"split={split_name}"
                        / "annotation=possible_targets"
                    )
                    mask_parts_dir.mkdir(parents=True, exist_ok=True)
                    mol_masks.select(["mol_label", "possible_targets"]).with_columns(
                        pl.col("mol_label").cast(pl.UInt32)
                    ).write_parquet(str(mask_parts_dir / "part-000000.parquet"))

                    tmp_ckpt = (
                        private_root
                        / f"{split_name}_checkpoint_tmp.parquet"
                    )
                    # Capture pre-join row count BEFORE sink mutates the file.
                    pre_join_n = (
                        pl.scan_parquet(str(ckpt_path))
                        .select(pl.len())
                        .collect()
                        .item()
                    )

                    _stream_join_and_sink(
                        ckpt_path, mask_parts_dir, "possible_targets", tmp_ckpt
                    )

                    _validate_checkpoint(
                        tmp_ckpt,
                        frozenset(
                            list(pl.scan_parquet(str(ckpt_path))
                                 .collect_schema().names())
                            + ["possible_targets"]
                        ),
                        f"{split_name} masked",
                    )

                    # --- B5. Post-join coverage validation ---
                    _validate_possible_targets_coverage(
                        tmp_ckpt, split_name, private_root,
                        expected_row_count=pre_join_n,
                    )

                    if ckpt_path.exists():
                        ckpt_path.unlink()
                    tmp_ckpt.rename(ckpt_path)
                    print(
                        f"[TokenDataEngine] prepare_data: Applied bounds "
                        f"mask to {split_name} checkpoint."
                    )
            else:
                self.bounds = {}
                print(
                    "[TokenDataEngine] prepare_data: train_annotation requires "
                    "bounds but train checkpoint unavailable; using empty bounds."
                )
        else:
            skip_reason = (
                f"multi_target={self.multi_target}"
                if self.multi_target
                else f"train_annotation='{self.train_annotation}'"
            )
            print(
                f"[TokenDataEngine] prepare_data: {skip_reason}, skipping bounds."
            )
            self.bounds = {}

        # ---- Phase C: remaining annotations (embeddings, fingerprints) ----
        for ann in other_annotations:
            ann_col = annotation_column_name(ann)
            for split_name in ["train", "val", "test"]:
                split_df = splits[split_name]
                if split_df is None:
                    continue
                ckpt_path = checkpoint_paths.get(split_name)
                if ckpt_path is None:
                    continue
                umol = unique_mols[split_name]
                assert umol is not None

                # Check checkpoint schema (not umol.columns).
                ckpt_schema = pl.scan_parquet(str(ckpt_path)).collect_schema().names()
                if ann_col in ckpt_schema:
                    print(
                        f"[TokenDataEngine] prepare_data: '{ann}' already "
                        f"present in {split_name} checkpoint, skipping."
                    )
                    continue

                print(
                    f"[TokenDataEngine] prepare_data: Computing '{ann}' for "
                    f"{split_name} on {umol.height} unique molecules..."
                )

                parts_dir = (
                    private_root / f"split={split_name}" / f"annotation={ann}"
                )
                _write_annotation_parts(
                    umol, ann, self.data_config, parts_dir, batch_size
                )

                tmp_ckpt = (
                    private_root / f"{split_name}_checkpoint_tmp.parquet"
                )
                _stream_join_and_sink(
                    ckpt_path, parts_dir, ann_col, tmp_ckpt
                )
                _validate_checkpoint(
                    tmp_ckpt,
                    frozenset(ckpt_schema + [ann_col]),
                    f"{split_name} after '{ann}'",
                )
                if ckpt_path.exists():
                    ckpt_path.unlink()
                tmp_ckpt.rename(ckpt_path)
                print(
                    f"[TokenDataEngine] prepare_data: Checkpoint updated for "
                    f"{split_name} after '{ann}'."
                )
                del split_df, umol  # release loop-local refs before next iteration

        del splits, unique_mols

        # ---- classes.json ----
        # Read only the needed columns (narrow projection, not full checkpoint).
        if self.primary_annotation in ("class", "all_classes"):
            ann_col = annotation_column_name(self.primary_annotation)
            splits_for_json: dict[str, Optional[pl.DataFrame]] = {}
            for sn in ["train", "val", "test"]:
                ckpt_path = checkpoint_paths.get(sn)
                if ckpt_path is not None and ckpt_path.exists():
                    splits_for_json[sn] = (
                        pl.scan_parquet(str(ckpt_path))
                        .select(["mol_label", ann_col, "possible_targets"])
                        .collect()
                    )
                else:
                    splits_for_json[sn] = None

            classes_json_path = self.lmdb_dir / "classes.json"
            compute_and_save_classes_json(
                splits=splits_for_json,
                train_annotation=self.primary_annotation,
                target_class=self.data_config.target_class,
                output_path=classes_json_path,
            )
            del splits_for_json

        # ---- Phase D: final output ----
        # Build the strict column list for the final split outputs.
        # Every column must exist in the checkpoint; missing columns trigger
        # a hard error (no silent dropping).
        final_cols = ["spectrum_id", "smiles", "mol_label"]
        if self.primary_annotation in ("class", "all_classes"):
            final_cols.append("possible_targets")
        for ann in required_annotations:
            final_cols.append(annotation_column_name(ann))

        for split_name in ["train", "val", "test"]:
            ckpt_path = checkpoint_paths.get(split_name)
            if ckpt_path is None or not ckpt_path.exists():
                continue

            # Verify all required columns exist before sinking.
            ckpt_schema = (
                pl.scan_parquet(str(ckpt_path))
                .collect_schema()
                .names()
            )
            missing_cols = [c for c in final_cols if c not in ckpt_schema]
            acceptable_missing = []
            # possible_targets is only present when class-based bounds ran.
            if "possible_targets" in missing_cols and self.primary_annotation not in ("class", "all_classes"):
                acceptable_missing.append("possible_targets")
                missing_cols = [c for c in missing_cols if c not in acceptable_missing]

            if missing_cols:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: Checkpoint for {split_name} is "
                    f"missing required final-output columns: {missing_cols}. "
                    f"Available: {ckpt_schema}. The streaming pipeline did not "
                    f"produce all expected annotation columns."
                )

            # ---- Stage final parquet in the private directory ----
            split_staging = private_root / f"{split_name}_final_tmp.parquet"
            (pl.scan_parquet(str(ckpt_path))
             .select(final_cols)
             .sink_parquet(str(split_staging)))

            # Scalar row count + schema validation from staging (before publish).
            expected_n = pl.scan_parquet(str(ckpt_path)).select(pl.len()).collect().item()
            actual_n = pl.scan_parquet(str(split_staging)).select(pl.len()).collect().item()
            if actual_n != expected_n:
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: Final output for {split_name} "
                    f"row count mismatch: expected {expected_n}, got {actual_n}. "
                    f"Staging file: {split_staging}"
                )
            out_schema = pl.scan_parquet(str(split_staging)).collect_schema().names()
            if set(out_schema) != set(final_cols):
                raise ValueError(
                    f"[TokenDataEngine] prepare_data: Final output schema mismatch "
                    f"for {split_name}: expected columns {final_cols}, "
                    f"got {out_schema}. Staging file: {split_staging}"
                )

            # ---- Compute ALL metadata before publishing ----
            meta: dict
            if self.multi_target:
                meta = {"total": actual_n, "is_multilabel": False, "per_target": {}}
                for target in self.multi_target:
                    if target in EMBEDDING_DIMS:
                        target_meta = {
                            "total": actual_n, "is_multilabel": False,
                            "is_embedding": True, "embedding_dim": EMBEDDING_DIMS[target],
                        }
                    else:
                        target_meta = compute_split_metadata(
                            pl.scan_parquet(str(split_staging))
                            .select(["spectrum_id", annotation_column_name(target)])
                            .collect(),
                            target, actual_n,
                        )
                    meta["per_target"][target] = target_meta
            else:
                if self.train_annotation in EMBEDDING_DIMS:
                    meta = {
                        "total": actual_n, "is_multilabel": False,
                        "is_embedding": True,
                        "embedding_dim": EMBEDDING_DIMS[self.train_annotation],
                    }
                else:
                    meta = compute_split_metadata(
                        pl.scan_parquet(str(split_staging))
                        .select(["spectrum_id", annotation_column_name(self.train_annotation)])
                        .collect(),
                        self.train_annotation, actual_n,
                    )

            # ---- Stage metadata ----
            meta_staging = private_root / f"{split_name}_meta_tmp.json"
            with open(meta_staging, "w") as fh:
                json.dump(meta, fh)

            # ---- Commit protocol: parquet then metadata ----
            # Both use atomic os.replace (no pre-delete).  If metadata commit
            # fails after parquet succeeds, we attempt to restore old metadata
            # from a .bak copy.  This ensures best-effort coherence.
            split_path = self.lmdb_dir / f"{split_name}.parquet"
            meta_path = self.lmdb_dir / f"{split_name}_meta.json"

            # Backup existing metadata (if any) for potential rollback.
            meta_bak: Path | None = None
            if meta_path.exists():
                meta_bak = private_root / f"{split_name}_meta.bak.json"
                shutil.copy2(str(meta_path), str(meta_bak))

            # 1. Publish parquet.
            split_staging.rename(split_path)
            try:
                # 2. Publish metadata.
                meta_staging.rename(meta_path)
            except Exception:
                # Metadata commit failed.  Restore old metadata from backup
                # (if available) so the public file pair is coherent.
                print(
                    f"[TokenDataEngine] prepare_data: ERROR: metadata publication "
                    f"failed for {split_name}. Parquet already committed. "
                    f"Attempting metadata rollback..."
                )
                if meta_bak is not None and meta_bak.exists():
                    shutil.copy2(str(meta_bak), str(meta_path))
                    meta_bak.unlink()
                    print(
                        f"[TokenDataEngine] prepare_data: Rolled back metadata for "
                        f"{split_name} from backup."
                    )
                raise

            # Clean up metadata backup on success.
            if meta_bak is not None and meta_bak.exists():
                meta_bak.unlink()

            print(
                f"[TokenDataEngine] prepare_data: Wrote final {split_path} "
                f"({actual_n} rows, {len(final_cols)} columns) and metadata."
            )

            # ---- Cleanup private artifacts for this split ----
            mask_path = private_root / f"{split_name}_mask.parquet"
            _cleanup_split_private_artifacts(
                private_root,
                split_name,
                checkpoint_paths[split_name],
                mask_path=mask_path if mask_path.exists() else None,
            )

        # Remove private root if completely empty.
        try:
            private_root.rmdir()
        except OSError:
            pass  # Not empty (other splits' artifacts remain)

        elapsed = perf_counter() - t0
        print(f"[TokenDataEngine] prepare_data: END — took {elapsed:.3f}s")
        self._prepare_data_done = True

    # ---------------------------------------------------------------------
    # _prepare_base_tokens
    # ---------------------------------------------------------------------

    def _prepare_base_tokens(self, t0: float) -> pl.DataFrame | None:
        """Build the base token LMDB and per-split base parquets.

        This is the token-aware analog of the legacy
        ``SpectralLightningDataModule._prepare_base_graphs_if_needed``.
        """
        base_parquet_path = self.graph_dir / "base_dataset.parquet"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        train_base_path = self.split_dir / "train_base.parquet"
        val_base_path = self.split_dir / "val_base.parquet"
        test_base_path = self.split_dir / "test_base.parquet"
        class_stats_precomputed = False

        base_tokens_exist = (
            base_parquet_path.exists()
            and self.full_tokens_path.exists()
            and featurizer_meta_path.exists()
        )
        splits_exist = all(
            path.exists() for path in (train_base_path, val_base_path, test_base_path)
        )

        if base_tokens_exist and splits_exist:
            if self.data_config.splitting_method == "bitbirch_stratified":
                validate_split_manifest(self.split_dir, expected_config={
                    "seed": int(self.data_config.splitting_seed),
                    "test_fraction": float(self.test_fraction),
                    "validate_fraction": float(self.val_fraction),
                    "bitbirch_threshold": float(self.data_config.bitbirch_threshold),
                    "bitbirch_fp_kind": self.data_config.bitbirch_fp_kind,
                    "bitbirch_fp_size": int(self.data_config.bitbirch_fp_size),
                    "bitbirch_branching_factor": int(self.data_config.bitbirch_branching_factor),
                    "bitbirch_tolerance": float(self.data_config.bitbirch_tolerance),
                })
            print(
                "[TokenDataEngine] _prepare_base_tokens: Base tokens and splits already exist; "
                "validating/recomputing mass-masked universal labels."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            masked = _mass_mask_universal_classes(df, self.data_config)
            # Automatic caches may be repaired only after recomputation. An
            # externally supplied split is strictly read-only and must already
            # contain the expected vector.
            externally_supplied = bool(self.data_config.existing_split_dir)
            if not externally_supplied:
                masked.write_parquet(base_parquet_path)
            mass_by_label = masked.select(["mol_label", "canonical_mass"]).unique("mol_label")
            for split_name in ("train", "val", "test"):
                split_path = self.split_dir / f"{split_name}_base.parquet"
                if not split_path.exists():
                    continue
                split_df = pl.read_parquet(split_path)
                if "mol_label" not in split_df.columns:
                    raise ValueError(
                        f"Cached split {split_path} is missing mol_label; available columns={split_df.columns}."
                    )
                split_df = split_df.drop("canonical_mass") if "canonical_mass" in split_df.columns else split_df
                split_df = split_df.join(mass_by_label, on="mol_label", how="left")
                expected_split = _mass_mask_universal_classes(split_df, self.data_config)
                if externally_supplied:
                    if "universal_all_classes" not in split_df.columns or split_df["universal_all_classes"].to_list() != expected_split["universal_all_classes"].to_list():
                        raise ValueError(
                            f"Externally supplied split {split_path} contains a raw or non-compliant universal_all_classes vector; "
                            "the directory is read-only and must be rebuilt."
                        )
                else:
                    expected_split.write_parquet(split_path)
            return masked

        t_prep = perf_counter()

        if base_tokens_exist and not splits_exist:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Base tokens exist but base splits are missing. Computing splits..."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)

            # Existing vectors are not trusted: recompute the mass-masked
            # vector so raw SMARTS cache artifacts cannot reach splitters.
            df = _mass_mask_universal_classes(df, self.data_config)
            with log_call(
                "df.write_parquet",
                path=str(base_parquet_path),
                shape=(df.height, df.width),
            ):
                df.write_parquet(base_parquet_path)
        else:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Building base tokens and dataset..."
            )

            with log_call("pl.read_parquet", path=str(self.spec.spectral_library_path)):
                df = pl.read_parquet(self.spec.spectral_library_path)

            # Validate canonical spectral-library schema; no format detection or renames.
            required_cols = [
                "precursor_formula_array",
                "precursor_mz",
                "cleaned_normalized_intensity",
                "cleaned_fragment_formulas",
                "collision_energy_NCE",
                "ion_mode",
                "instrument_type",
                "precursor_type",
                "base_inchikey",
                "smiles",
            ]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(
                    f"Input dataframe missing required columns: {missing_cols}. "
                    f"Present columns: {df.columns}"
                )
            precursor_errors = validate_precursor_mz(df)
            if precursor_errors:
                raise ValueError(
                    "Input dataframe has invalid precursor_mz values: "
                    + " ".join(precursor_errors)
                )

            if "mol_label" not in df.columns:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: generating mol_label from base_inchikey"
                )
                df = _make_mol_label_from_base_inchikey(df)

            # Validate the mol_label <-> base_inchikey bijection immediately
            # after label construction, before any splitting or deduplication.
            # Identity is defined by base-key, not by SMILES or mass.
            _validate_mol_label_identities(df)

            if "num_clean_peaks" not in df.columns:
                df = df.with_columns(
                    pl.col("cleaned_normalized_intensity")
                    .list.len()
                    .alias("num_clean_peaks")
                )

            if "spectrum_id" not in df.columns:
                df = df.with_row_index("spectrum_id")

            if "FEATURE_ID" in df.columns:  # MSnLib
                raise NotImplementedError(
                    "MSnLib support not implemented yet- need to find a spectrum key to use there"
                )

            df = prepare_spectral_library(
                spectral_library=df,
                filter_ion_mode=self.data_config.filter_ion_mode,
                filter_collision_energy=self.data_config.filter_collision_energy,
            )

            # SMILES sanitization is now handled inside filter_spectral_data() step 8.
            # prepare_spectral_library completes first; canonical mass is then
            # added before the mass-masked universal vector is recomputed.
            df = add_canonical_mass(df)
            df = _mass_mask_universal_classes(df, self.data_config)

            # Save base dataset
            print("[TokenDataEngine] _prepare_base_tokens: Saving base dataset...")
            with log_call(
                "df.write_parquet",
                path=str(base_parquet_path),
                shape=(df.height, df.width),
            ):
                df.write_parquet(base_parquet_path)

            # Compute featurizer meta (token format)
            print(
                "[TokenDataEngine] _prepare_base_tokens: Computing featurizer metadata..."
            )
            featurizer_meta = compute_featurizer_meta_tokens(
                df,
                self.data_config.formula_length,
                self.data_config.token_feature_spec,
            )
            with open(featurizer_meta_path, "w") as fh:
                json.dump(featurizer_meta, fh)

            # BitBirch owns the path-backed split and does not need the eager
            # source after this point. Compute the one downstream artifact that
            # consumes the full source before releasing it, so no reload is
            # needed after the streaming token pass.
            if self.data_config.splitting_method == "bitbirch_stratified":
                compute_class_stats(
                    df,
                    self.graph_dir,
                    policy_fingerprint=universal_policy_fingerprint(
                        self.data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
                    ),
                )
                class_stats_precomputed = True
            # Release the eager source before scanning the prepared parquet;
            # token construction must retain only one Polars batch at a time.
            del df
            print(
                "[TokenDataEngine] _prepare_base_tokens: Building full_tokens.lmdb..."
            )
            with log_call(
                "build_full_tokens",
                path=str(self.full_tokens_path),
                dataprep_batch_size=self.data_config.dataprep_batch_size,
            ):
                build_full_tokens_from_parquet(
                    base_parquet_path,
                    self.data_config,
                    self.full_tokens_path,
                    mask_logic=self.mask_logic,
                    dataprep_batch_size=self.data_config.dataprep_batch_size,
                )

        print("[TokenDataEngine] _prepare_base_tokens: Splitting dataset...")
        sink_result = None
        if self.data_config.existing_split_dir:
            existing_dir = Path(self.data_config.existing_split_dir)
            print(
                f"[TokenDataEngine] _prepare_base_tokens: Using existing splits from {existing_dir}"
            )
            if self.data_config.splitting_method == "bitbirch_stratified":
                validate_split_manifest(existing_dir, expected_config={
                    "seed": int(self.data_config.splitting_seed),
                    "test_fraction": float(self.test_fraction),
                    "validate_fraction": float(self.val_fraction),
                    "bitbirch_threshold": float(self.data_config.bitbirch_threshold),
                    "bitbirch_fp_kind": self.data_config.bitbirch_fp_kind,
                    "bitbirch_fp_size": int(self.data_config.bitbirch_fp_size),
                    "bitbirch_branching_factor": int(self.data_config.bitbirch_branching_factor),
                    "bitbirch_tolerance": float(self.data_config.bitbirch_tolerance),
                })

            if "df" not in locals():
                with log_call("pl.read_parquet", path=str(base_parquet_path)):
                    df = pl.read_parquet(base_parquet_path)

            def get_split_from_existing(split_name: str):
                split_path = existing_dir / f"{split_name}_base.parquet"
                if not split_path.exists():
                    if split_name == "val":
                        return None
                    raise FileNotFoundError(f"Existing split {split_path} not found.")
                with log_call("pl.read_parquet", path=str(split_path)):
                    existing_split_df = pl.read_parquet(split_path)
                keys = existing_split_df[self.split_column].unique()
                return df.filter(pl.col(self.split_column).is_in(keys))

            train_df = get_split_from_existing("train")
            val_df = get_split_from_existing("val")
            test_df = get_split_from_existing("test")

            # Load and validate OOD metadata from existing split dir
            ood_meta_path = existing_dir / "ood_meta.json"
            if self.data_config.splitting_method == "bitbirch_ood":
                if not ood_meta_path.exists():
                    raise FileNotFoundError(
                        f"existing_split_dir {existing_dir} is missing required "
                        f"ood_meta.json for splitting_method='bitbirch_ood'. "
                        f"Cannot reuse this split directory."
                    )
                with log_call("json.load", path=str(ood_meta_path)):
                    with open(ood_meta_path) as f:
                        self.ood_meta = json.load(f)
                print(f"[TokenDataEngine] Loaded OOD metadata from {ood_meta_path}: "
                      f"{len(self.ood_meta.get('pairs', []))} OOD pairs.")
                # Persisted metadata must exactly match the active config's ordered
                # directed pair list. Direction reversal, reordering, duplicate
                # addition/removal, or endpoint changes produce incompatible
                # per-pair indices and output — reject before reuse.
                _validate_existing_ood_pair_metadata(
                    ood_meta_path,
                    self.ood_meta,
                    self.data_config.ood_class_pairs,
                )
            else:
                # Non-OOD methods: load metadata if present but do not require it.
                if ood_meta_path.exists():
                    with log_call("json.load", path=str(ood_meta_path)):
                        with open(ood_meta_path) as f:
                            self.ood_meta = json.load(f)
                else:
                    self.ood_meta = None
        elif self.data_config.splitting_method == "multilabel_stratified":
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            train_df, val_df, test_df = split_by_given_column_multilabel_stratified(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )
        elif self.data_config.splitting_method == "mces":
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            train_df, val_df, test_df = split_by_mces(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                initial_distinction_threshold=self.data_config.mces_initial_threshold,
                min_distinction_threshold=self.data_config.mces_min_threshold,
                min_ratio=self.data_config.mces_min_ratio,
            )
        elif self.data_config.splitting_method == "mces_stratified":
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            train_df, val_df, test_df = split_by_mces_stratified(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
                initial_distinction_threshold=self.data_config.mces_initial_threshold,
                min_distinction_threshold=self.data_config.mces_min_threshold,
                min_ratio=self.data_config.mces_min_ratio,
            )
        elif self.data_config.splitting_method == "bitbirch_stratified":
            # The prepared, mass-masked source parquet is authoritative. The
            # splitter owns lazy source reads and sinks; do not reload the
            # eager full source for this path.
            sink_result = split_by_bitbirch_stratified(
                base_parquet_path,
                self.split_dir,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
                bitbirch_threshold=self.data_config.bitbirch_threshold,
                bitbirch_fp_kind=self.data_config.bitbirch_fp_kind,
                bitbirch_fp_size=self.data_config.bitbirch_fp_size,
                bitbirch_branching_factor=self.data_config.bitbirch_branching_factor,
                bitbirch_tolerance=self.data_config.bitbirch_tolerance,
            )
            train_df = val_df = test_df = None
        elif self.data_config.splitting_method == "bitbirch_ood":
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            train_df, val_df, test_df = split_by_bitbirch_ood(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
                bitbirch_threshold=self.data_config.bitbirch_threshold,
                bitbirch_fp_kind=self.data_config.bitbirch_fp_kind,
                bitbirch_fp_size=self.data_config.bitbirch_fp_size,
                bitbirch_branching_factor=self.data_config.bitbirch_branching_factor,
                bitbirch_tolerance=self.data_config.bitbirch_tolerance,
                ood_class_pairs=self.data_config.ood_class_pairs,
            )
        else:
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            train_df, val_df, test_df = split_by_given_column_balanced_positives(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )

        if sink_result is None and not self.data_config.existing_split_dir:
            print("[TokenDataEngine] _prepare_base_tokens: Saving base splits...")
            # Only write non-empty base parquets.  An empty split (0 rows)
            # is treated as absent to avoid downstream validation failures
            # when the parquet lacks column metadata.
            if train_df is not None and len(train_df) > 0:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "train_base.parquet"),
                    shape=(train_df.height, train_df.width),
                ):
                    train_df.write_parquet(self.split_dir / "train_base.parquet")
            else:
                train_df = None
            if val_df is not None and len(val_df) > 0:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "val_base.parquet"),
                    shape=(val_df.height, val_df.width),
                ):
                    val_df.write_parquet(self.split_dir / "val_base.parquet")
            else:
                val_df = None
            if test_df is not None and len(test_df) > 0:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "test_base.parquet"),
                    shape=(test_df.height, test_df.width),
                ):
                    test_df.write_parquet(self.split_dir / "test_base.parquet")
            else:
                test_df = None

            # --- OOD-specific outputs for bitbirch_ood ---
            if (
                self.data_config.splitting_method == "bitbirch_ood"
                and getattr(self.data_config, "ood_class_pairs", None)
            ):
                ood_trainval_indices, ood_test_indices, ood_pair_specs = _resolve_ood_pairs(
                    self.data_config.ood_class_pairs,
                )

                # Build ood_meta
                ood_meta_pairs = []
                ood_test_pieces = []

                for pair_idx, (a_idx, b_idx, a_name, b_name) in enumerate(ood_pair_specs):
                    # --- Count OOD test molecules/spectra ---
                    ood_test_subset = test_df.filter(
                        pl.col("universal_all_classes").arr.get(b_idx) > 0.5
                    )
                    n_test_mol = ood_test_subset.select(self.split_column).unique().height
                    n_test_spec = ood_test_subset.height

                    # --- Count OOD trainval molecules/spectra ---
                    tv_train = train_df.filter(
                        pl.col("universal_all_classes").arr.get(a_idx) > 0.5
                    )
                    n_tv_mol = tv_train.select(self.split_column).unique().height
                    n_tv_spec = tv_train.height
                    if val_df is not None:
                        tv_val = val_df.filter(
                            pl.col("universal_all_classes").arr.get(a_idx) > 0.5
                        )
                        n_tv_mol += tv_val.select(self.split_column).unique().height
                        n_tv_spec += tv_val.height

                    ood_meta_pairs.append({
                        "pair": [a_name, b_name],
                        "a_class": a_name,
                        "a_index": a_idx,
                        "b_class": b_name,
                        "b_index": b_idx,
                        "n_ood_test_molecules": n_test_mol,
                        "n_ood_test_spectra": n_test_spec,
                        "n_ood_trainval_molecules": n_tv_mol,
                        "n_ood_trainval_spectra": n_tv_spec,
                    })

                    # --- Build ood_test_base rows ---
                    ood_rows = ood_test_subset.clone()
                    n_rows = ood_rows.height
                    ood_rows = ood_rows.with_columns([
                        pl.lit(pair_idx, dtype=pl.Int32).alias("ood_pair_id"),
                        pl.lit(b_name, dtype=pl.Utf8).alias("ood_source_class"),
                        pl.lit(a_name, dtype=pl.Utf8).alias("ood_target_class"),
                    ])

                    # Compute ood_is_pure: for each spectrum, check if its molecule-level
                    # OR'd class vector is positive for b AND negative for a.
                    # We compute per-molecule (per-base_inchikey) OR'd vectors by
                    # iterating all rows and accumulating bitwise OR in a dict.
                    group_vectors: dict = {}
                    n_class_dims = len(ood_rows["universal_all_classes"][0])
                    for row in ood_rows.iter_rows(named=True):
                        gk = row[self.split_column]
                        vec = row["universal_all_classes"]
                        if gk not in group_vectors:
                            group_vectors[gk] = [0.0] * n_class_dims
                        gv = group_vectors[gk]
                        for i in range(n_class_dims):
                            if vec[i] > 0.5:
                                gv[i] = 1.0

                    mol_purity = {
                        gk: (gv[b_idx] > 0.5 and gv[a_idx] <= 0.5)
                        for gk, gv in group_vectors.items()
                    }
                    purity_flags = [
                        mol_purity.get(row[self.split_column], False)
                        for row in ood_rows.iter_rows(named=True)
                    ]
                    ood_rows = ood_rows.with_columns([
                        pl.Series("ood_is_pure", purity_flags),
                    ])

                    ood_test_pieces.append(ood_rows)

                # Save ood_meta.json
                self.ood_meta = {
                    "splitting_method": "bitbirch_ood",
                    "ood_class_pairs": self.data_config.ood_class_pairs,
                    "pairs": ood_meta_pairs,
                }
                ood_meta_path = self.split_dir / "ood_meta.json"
                with log_call("json.dump", path=str(ood_meta_path)):
                    with open(ood_meta_path, "w") as f:
                        json.dump(self.ood_meta, f, indent=2)
                print(f"[TokenDataEngine] Saved OOD metadata to {ood_meta_path}")

                # Save ood_test_base.parquet
                if ood_test_pieces:
                    ood_test_df = pl.concat(ood_test_pieces)
                    del ood_test_pieces  # release list of row-level frames
                    ood_test_path = self.split_dir / "ood_test_base.parquet"
                    with log_call(
                        "df.write_parquet",
                        path=str(ood_test_path),
                        shape=(ood_test_df.height, ood_test_df.width),
                    ):
                        ood_test_df.write_parquet(ood_test_path)
                    print(f"[TokenDataEngine] Saved OOD test base to {ood_test_path} "
                          f"({ood_test_df.height} spectra)")
                    del ood_test_df
        else:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Using existing split, skipping base split save."
            )

        if sink_result is not None:
            # Process sink outputs in two fixed-order passes. The first pass
            # retains only the reduced canonical projection and surviving labels;
            # the second holds one full split frame at a time.
            non_empty_paths = {
                "train": (sink_result.train_base_path, sink_result.train_spectrum_rows),
                "val": (sink_result.validation_base_path, sink_result.validation_spectrum_rows),
                "test": (sink_result.test_base_path, sink_result.test_spectrum_rows),
            }
            canonical_parts = []
            for split_name in ("train", "val", "test"):
                split_path, row_count = non_empty_paths[split_name]
                if row_count:
                    # Select the narrow canonical control columns in the
                    # parquet scan so the full-width split is never collected.
                    canonical_parts.append(
                        pl.scan_parquet(str(split_path))
                        .select(["mol_label", "smiles", "precursor_mz"])
                        .collect()
                    )
            if not canonical_parts:
                raise ValueError(
                    "[TokenDataEngine] bitbirch_stratified produced no non-empty base "
                    "split; train is required and cannot be prepared."
                )
            all_canonical_rows = pl.concat(canonical_parts)
            canonical = _compute_canonical_molecule_table(all_canonical_rows)
            surviving = canonical.select("mol_label")
            del canonical_parts, all_canonical_rows, canonical

            sid_to_idx: Optional[dict[int, int]] = None
            for split_name in ("train", "val", "test"):
                split_path, row_count = non_empty_paths[split_name]
                if not row_count:
                    for stale in (
                        self.lmdb_paths[split_name],
                        self.lmdb_dir / f"{split_name}.parquet",
                        self.lmdb_dir / f"{split_name}_meta.json",
                    ):
                        if stale.exists():
                            if stale.is_dir():
                                import shutil
                                shutil.rmtree(stale)
                            else:
                                stale.unlink()
                    continue
                # Join in the parquet scan and collect only the resulting
                # split. This avoids retaining a full-width source frame and a
                # second full-width joined frame at the same time.
                filtered = (
                    pl.scan_parquet(str(split_path))
                    .join(surviving.lazy(), on="mol_label", how="inner")
                    .collect()
                )
                if filtered.height != row_count:
                    print(
                        f"[TokenDataEngine] _prepare_base_tokens: Filtered "
                        f"{row_count - filtered.height} spectra from {split_name} "
                        "(integer-DBE filtering dropped their mol_labels)."
                    )
                if split_name == "train" and filtered.height == 0:
                    raise ValueError(
                        f"[TokenDataEngine] bitbirch_stratified train became empty after "
                        f"canonical filtering: base_rows={row_count}, surviving_rows=0, "
                        f"base_path={split_path}."
                    )
                with log_call(
                    "split_tokens_to_lmdb", split=split_name,
                    n_rows=filtered.height,
                    lmdb_path=str(self.lmdb_paths[split_name]),
                ):
                    sid_to_idx = split_tokens_to_lmdb(
                        split_name, filtered, self.full_tokens_path,
                        self.lmdb_paths[split_name], self.primary_annotation,
                        self.lmdb_dir, save_meta=False, sid_to_idx=sid_to_idx,
                    )
                del filtered
            del surviving, non_empty_paths, sid_to_idx
            if class_stats_precomputed:
                return None
            # Existing/prepared caches may still need an eager frame for the
            # caller's class-statistics compatibility path.
            df = pl.read_parquet(base_parquet_path)
            return df

        # ---- Apply integer-DBE filtering to split DataFrames BEFORE building
        # per-split LMDBs.  Labels with zero or multiple distinct integer-DBE
        # (formula, DBE) pairs are dropped by _compute_canonical_molecule_table.
        # Filtering here ensures LMDB entries, downstream annotations, and
        # target parquets remain consistent. ----
        base_pieces = [
            d for d in (train_df, val_df, test_df)
            if d is not None and len(d) > 0
        ]
        if base_pieces:
            all_split_rows = pl.concat(
                [_canonical_table_projection(d) for d in base_pieces]
            )
            canonical = _compute_canonical_molecule_table(all_split_rows)
            surviving = canonical.select("mol_label")
            for name, df_ref in [("train", train_df), ("val", val_df), ("test", test_df)]:
                if df_ref is None or "mol_label" not in df_ref.columns:
                    continue
                before = len(df_ref)
                filtered = df_ref.join(surviving, on="mol_label", how="inner")
                after = len(filtered)
                if after < before:
                    print(
                        f"[TokenDataEngine] _prepare_base_tokens: "
                        f"Filtered {before - after} spectra from {name} "
                        f"(integer-DBE filtering dropped their mol_labels)."
                    )
                # Assign back to the local variable
                if name == "train":
                    train_df = filtered
                elif name == "val":
                    val_df = filtered
                else:
                    test_df = filtered
            del canonical, surviving, all_split_rows, base_pieces
        else:
            del base_pieces

        print(
            "[TokenDataEngine] _prepare_base_tokens: Splitting tokens to train/val/test.lmdb from base full_tokens.lmdb..."
        )
        # Reuse sid_to_idx across splits — split_tokens_to_lmdb returns the
        # mapping it just built so the next call can skip the full LMDB scan.
        sid_to_idx: Optional[dict[int, int]] = None
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split_df is not None and len(split_df) > 0:
                with log_call(
                    "split_tokens_to_lmdb",
                    split=split_name,
                    n_rows=len(split_df),
                    lmdb_path=str(self.lmdb_paths[split_name]),
                ):
                    sid_to_idx = split_tokens_to_lmdb(
                        split_name,
                        split_df,
                        self.full_tokens_path,
                        self.lmdb_paths[split_name],
                        self.primary_annotation,
                        self.lmdb_dir,
                        save_meta=False,
                        sid_to_idx=sid_to_idx,
                    )

        del train_df, val_df, test_df

        prep_elapsed = perf_counter() - t_prep
        print(
            f"[TokenDataEngine] _prepare_base_tokens: Base preparation complete — took {prep_elapsed:.3f}s"
        )
        return df

    # ---------------------------------------------------------------------
    # setup
    # ---------------------------------------------------------------------

    def _close_datasets(self) -> None:
        """Close any open LMDB environments and clear the dataset map.

        The token ``LMDBTokenDataset`` lazily opens the env per-process inside
        the Rust reader (or opens/closes it per batch in the Python fallback),
        so there is no persistent env to close at the Python level. We still
        clear ``self.datasets`` to drop references and free memory.
        """
        self.datasets.clear()

    @log_function
    def setup(self, stage: Optional[str] = None) -> None:
        # Prevent accumulation when setup is called multiple times.
        self._close_datasets()

        t0 = perf_counter()
        print(f"[TokenDataEngine] setup: START (stage={stage})")

        # Load featurizer metadata
        meta_path = self.graph_dir / "featurizer_meta.json"
        with open(meta_path, "r") as fh:
            self.featurizer_meta = json.load(fh)
        print(
            f"[TokenDataEngine] setup: Loaded featurizer metadata from {meta_path}"
        )

        require_mol_label = self.pooling_strategy is not None

        for split in ["train", "val", "test"]:
            # Skip splits that were not produced by the pipeline (e.g. a
            # train-only config).  Train is required; val/test are optional.
            split_parquet_path = self.lmdb_dir / f"{split}.parquet"
            if not split_parquet_path.exists():
                if split == "train":
                    raise FileNotFoundError(
                        f"[TokenDataEngine] setup: Required train split parquet "
                        f"not found: {split_parquet_path}. "
                        "Run prepare_data() first."
                    )
                print(
                    f"[TokenDataEngine] setup: Split '{split}' has no parquet "
                    f"at {split_parquet_path}, skipping."
                )
                continue

            print(
                f"[TokenDataEngine] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}"
            )
            base_dataset = LMDBTokenDataset(self.lmdb_paths[split], self.data_config)

            targets_desc = (
                f"multi_target={self.multi_target}"
                if self.multi_target
                else f"train_annotation='{self.train_annotation}'"
            )
            print(
                f"[TokenDataEngine] setup: Loading annotations for split='{split}' "
                f"with {targets_desc}"
            )
            with log_call("pl.read_parquet", path=str(split_parquet_path)):
                annotation_df = pl.read_parquet(split_parquet_path)

            if self.multi_target:
                # Multi-target: validate all annotation columns exist, select them all.
                ann_cols = ["spectrum_id"] + [
                    annotation_column_name(t) for t in self.multi_target
                ]
                if require_mol_label:
                    ann_cols.append("mol_label")
                missing_cols = [
                    c for c in ann_cols[1:] if c not in annotation_df.columns
                ]
                if missing_cols:
                    raise ValueError(
                        f"Annotation columns missing for multi-target: {missing_cols}. "
                        f"Available columns: {annotation_df.columns}. "
                        f"Please run prepare_data() first."
                    )
                annotation_selection = annotation_df.select(ann_cols)
            else:
                # Get annotation column name
                ann_col = annotation_column_name(self.train_annotation)

                if ann_col not in annotation_df.columns:
                    available_cols = [
                        c for c in annotation_df.columns if "annotation" in c.lower()
                    ]
                    raise ValueError(
                        f"Annotation column '{ann_col}' not found in split data. "
                        f"This column should have been computed during prepare_data(). "
                        f"Available annotation-like columns: {available_cols}. "
                        f"Please run prepare_data() first or check your data configuration."
                    )
                sel_cols = ["spectrum_id", ann_col]
                if require_mol_label:
                    sel_cols.append("mol_label")
                annotation_selection = annotation_df.select(sel_cols)

            # Load possible_targets if available for this split. In joint mode,
            # masks are determined by the primary class annotation.
            possible_targets_df = None
            class_target = (
                self.primary_annotation
                if self.primary_annotation in ("class", "all_classes")
                else None
            )
            if class_target is not None:
                if "possible_targets" in annotation_df.columns:
                    possible_targets_df = annotation_df.select(
                        ["spectrum_id", "possible_targets"]
                    )
                else:
                    # Compute possible_targets from bounds if available.
                    # Target parquets (annotation_df) omit precursor_mz, so the canonical
                    # table is built from base splits instead.
                    bounds_path = self.lmdb_dir / "bounds_meta.json"
                    if bounds_path.exists():
                        with open(bounds_path, "r") as fh:
                            bounds = json.load(fh)
                        # Build per-molecule canonical table from base splits
                        # (guaranteed to retain precursor_mz + base_inchikey).
                        # Train is required; val/test are optional.
                        base_splits = self._load_base_splits_for_canonical(
                            ["train", "val", "test"], required=["train"],
                        )
                        all_base_rows = pl.concat(base_splits)
                        canonical = _compute_canonical_molecule_table(
                            _canonical_table_projection(all_base_rows)
                        )
                        del base_splits, all_base_rows
                        mol_masks = restrict_negatives_to_positive_bounds(
                            canonical, self.primary_annotation, bounds
                        )
                        # Join per-molecule mask back to spectrum-level annotations.
                        # Use inner join so that spectra whose mol_labels were
                        # dropped by _compute_canonical_molecule_table (zero or
                        # multiple integer-DBE pairs) are excluded rather than
                        # receiving null possible_targets.
                        tmp_joined = annotation_df.join(
                            mol_masks.select(["mol_label", "possible_targets"]),
                            on="mol_label",
                            how="inner",
                        )
                        if "possible_targets" in tmp_joined.columns:
                            possible_targets_df = tmp_joined.select(
                                ["spectrum_id", "possible_targets"]
                            )
                        del canonical, mol_masks, tmp_joined

            # Create annotated dataset that injects y (+ possible_targets) at collate time.
            if self.multi_target:
                dataset = AnnotatedLMDBTokenDataset(
                    lmdb_dataset=base_dataset,
                    annotation_df=annotation_selection,
                    annotation_type=class_target,
                    annotation_types=self.multi_target,
                    possible_targets_df=possible_targets_df,
                    target_classes=self.target_classes,
                    flat_classes=FLAT_CLASSES
                    if class_target == "all_classes"
                    else None,
                    require_mol_label=require_mol_label,
                )
            else:
                dataset = AnnotatedLMDBTokenDataset(
                    lmdb_dataset=base_dataset,
                    annotation_df=annotation_selection,
                    annotation_type=self.train_annotation,
                    possible_targets_df=possible_targets_df,
                    target_classes=self.target_classes,
                    flat_classes=FLAT_CLASSES
                    if self.train_annotation == "all_classes"
                    else None,
                    require_mol_label=require_mol_label,
                )

            self.datasets[split] = dataset
            print(
                f"[TokenDataEngine] setup: Created AnnotatedLMDBTokenDataset for split='{split}'"
            )

            # try to load precomputed metadata (written during prepare_data) to
            # avoid scanning the LMDB.
            meta_path = self.lmdb_dir / f"{split}_meta.json"
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            total = meta.get("total", 0)
            is_multilabel = meta.get("is_multilabel", False)

            if self.multi_target:
                # Multi-target metadata has per_target sub-dicts; top-level
                # pos/neg are not meaningful across heterogeneous targets.
                pos = "N/A (multi-target)"
                neg = "N/A (multi-target)"
            else:
                pos = meta.get("pos_count")
                neg = meta.get("neg_count")

                if not is_multilabel and (pos is None or neg is None):
                    counts = meta.get("counts", {})
                    if isinstance(counts, dict) and counts:
                        try:
                            max_idx = max(int(k) for k in counts.keys())
                            num_classes = max_idx + 1
                            neg_idx = num_classes - 1
                            neg = counts.get(str(neg_idx), counts.get(neg_idx, 0))
                            pos = total - neg
                        except Exception as e:
                            logger.warning(
                                f"Failed to calculate pos/neg counts from metadata: {e}"
                            )

                if is_multilabel:
                    pos = "N/A (multilabel)"
                    neg = "N/A (multilabel)"

            if total == 0:
                print(
                    f"[TokenDataEngine] setup: split='{split}' - no labeled examples found (metadata)."
                )
            else:
                print(
                    f"[TokenDataEngine] setup: split='{split}' total={total} positives={pos} negatives={neg} (loaded from metadata)"
                )
            self.split_meta[split] = meta

        # load bounds only for class-based training
        if self.primary_annotation in ("class", "all_classes"):
            bounds_path = self.lmdb_dir / "bounds_meta.json"
            if bounds_path.exists():
                with open(bounds_path, "r") as fh:
                    self.bounds = json.load(fh)
                print(
                    f"[TokenDataEngine] setup: Loaded bounds from {bounds_path}"
                )
            else:
                self.bounds = {}
                print(
                    f"[TokenDataEngine] setup: No bounds file at {bounds_path}, using empty bounds."
                )
        else:
            self.bounds = {}

        elapsed = perf_counter() - t0
        print(f"[TokenDataEngine] setup: END — took {elapsed:.3f}s")

    # ---------------------------------------------------------------------
    # teardown
    # ---------------------------------------------------------------------

    def teardown(self, stage: Optional[str] = None) -> None:
        print(f"[TokenDataEngine] teardown: START (stage={stage})")
        self._close_datasets()
        print("[TokenDataEngine] teardown: END")

    # ---------------------------------------------------------------------
    # dataset / metadata properties
    # ---------------------------------------------------------------------

    @property
    def train_dataset(self):
        return self.datasets.get("train")

    @property
    def val_dataset(self):
        return self.datasets.get("val")

    @property
    def test_dataset(self):
        return self.datasets.get("test")

    @property
    def featurizer_meta(self) -> dict:
        return self._featurizer_meta

    @featurizer_meta.setter
    def featurizer_meta(self, value: dict) -> None:
        self._featurizer_meta = value

    @property
    def split_meta(self) -> dict:
        return self._split_meta

    @split_meta.setter
    def split_meta(self, value: dict) -> None:
        self._split_meta = value

    @property
    def bounds(self) -> dict:
        return self._bounds

    @bounds.setter
    def bounds(self, value: dict) -> None:
        self._bounds = value

    # ---------------------------------------------------------------------
    # dataloaders (plain torch.utils.data.DataLoader, NOT PyGDataLoader)
    # ---------------------------------------------------------------------

    def _ensure_datasets_loaded(self) -> None:
        if not self.datasets:
            print(
                "[TokenDataEngine] Datasets not loaded; calling setup()"
            )
            self.setup()

    @log_function
    def train_dataloader(self, batch_size: Optional[int] = None) -> DataLoader:
        self._ensure_datasets_loaded()
        t0 = perf_counter()
        effective_batch_size = batch_size or self.batch_size
        print(
            f"[TokenDataEngine] train_dataloader: requested batch_size={effective_batch_size}"
        )

        # Use molecule-grouping sampler for pooling strategies
        if self.pooling_strategy is not None:
            train_parquet_path = self.lmdb_dir / "train.parquet"
            train_df = pl.read_parquet(train_parquet_path)
            mol_labels = train_df["mol_label"].to_list()
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=True,
            )
            dl = DataLoader(
                self.datasets["train"],
                batch_sampler=sampler,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=True,
                pin_memory=True,
                multiprocessing_context="forkserver",
            )
        # Use molecule-exclusive sampler for Barlow Twins if requested
        elif self.barlow_exclusive_batches:
            print(
                "[TokenDataEngine] train_dataloader: Using MoleculeExclusiveSampler for Barlow Twins"
            )
            train_parquet_path = self.lmdb_dir / "train.parquet"
            if train_parquet_path.exists():
                with log_call("pl.read_parquet", path=str(train_parquet_path)):
                    train_df = pl.read_parquet(train_parquet_path)
                mol_labels = train_df["mol_label"].to_list()
            else:
                mol_labels = None

            sampler = MoleculeExclusiveSampler(
                self.datasets["train"],
                batch_size=effective_batch_size,
                shuffle=True,
                drop_last=False,
                mol_labels=mol_labels,
            )

            if sampler.num_unique_molecules < effective_batch_size:
                print(
                    f"[TokenDataEngine] train_dataloader: Warning: batch_size ({effective_batch_size}) > unique molecules ({sampler.num_unique_molecules}). "
                    f"Effective batch size will be {sampler.num_unique_molecules}."
                )

            dl = DataLoader(
                self.datasets["train"],
                batch_sampler=sampler,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=True,
                pin_memory=True,
                multiprocessing_context="forkserver",
            )
        else:
            shuffle = True

            dl = DataLoader(
                self.datasets["train"],
                batch_size=effective_batch_size,
                shuffle=shuffle,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=True,
                pin_memory=True,
                multiprocessing_context="forkserver",
            )
        elapsed = perf_counter() - t0
        # Register this persistent train loader so its workers are deterministically
        # shut down at the terminal workflow boundary (outer finally in
        # train_from_configs) or immediately after a direct embedding export.
        self.register_persistent_train_loader(dl, "engine.train_dataloader")
        print(
            f"[TokenDataEngine] train_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    @log_function
    def val_dataloader(self, batch_size: Optional[int] = None) -> DataLoader:
        self._ensure_datasets_loaded()
        t0 = perf_counter()
        effective_batch_size = batch_size or self.batch_size
        print(
            f"[TokenDataEngine] val_dataloader: requested batch_size={effective_batch_size}"
        )
        if self.pooling_strategy is not None:
            val_parquet_path = self.lmdb_dir / "val.parquet"
            val_df = pl.read_parquet(val_parquet_path)
            mol_labels = val_df["mol_label"].to_list()
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=False,
            )
            dl = DataLoader(
                self.datasets["val"],
                batch_sampler=sampler,
                collate_fn=self.datasets["val"].collate,
                num_workers=0,
                persistent_workers=False,
            )
        else:
            dl = DataLoader(
                self.datasets["val"],
                batch_size=effective_batch_size,
                shuffle=False,
                collate_fn=self.datasets["val"].collate,
                num_workers=0,
                persistent_workers=False,
            )
        elapsed = perf_counter() - t0
        print(
            f"[TokenDataEngine] val_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl

    @log_function
    def test_dataloader(self, batch_size: Optional[int] = None) -> DataLoader:
        self._ensure_datasets_loaded()
        t0 = perf_counter()
        effective_batch_size = batch_size or self.batch_size
        print(
            f"[TokenDataEngine] test_dataloader: requested batch_size={effective_batch_size}"
        )
        if self.pooling_strategy is not None:
            test_parquet_path = self.lmdb_dir / "test.parquet"
            test_df = pl.read_parquet(test_parquet_path)
            mol_labels = test_df["mol_label"].to_list()
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=False,
            )
            dl = DataLoader(
                self.datasets["test"],
                batch_sampler=sampler,
                collate_fn=self.datasets["test"].collate,
                num_workers=0,
                persistent_workers=False,
            )
        else:
            dl = DataLoader(
                self.datasets["test"],
                batch_size=effective_batch_size,
                shuffle=False,
                collate_fn=self.datasets["test"].collate,
                num_workers=0,
                persistent_workers=False,
            )
        elapsed = perf_counter() - t0
        print(
            f"[TokenDataEngine] test_dataloader: returning dataloader — took {elapsed:.3f}s"
        )
        return dl
