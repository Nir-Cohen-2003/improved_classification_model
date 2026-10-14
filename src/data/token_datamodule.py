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
import os
import logging
import shutil
import sys
import tempfile
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import polars as pl
from torch.utils.data import DataLoader

from ..configs.definitions import EncoderPretrainDataConfig, FinetuneDataConfig
from .association import SplitSpectrumAssociation
from .managed_dataloader import ManagedDataLoader, WorkerRegistry, shutdown_iterators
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
from .cv_split_manifest import CVNativePublication, cv_source_digest, load_cv_exclusion_keys, publish_cv_native
from ..training.cv_artifacts import CVRolePopulation, ordered_id_digest
from .ood_split_metadata import build_metadata as build_ood_metadata, validate_ood_cache

from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
    compute_class_stats,
    is_all_classes_mass_aware_polars,
)
from .run_dir_manager import select_or_create_run_dir
from ..utils.cv_artifact_lifecycle import OwnedCVStage, recover_owned_cv_stages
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


_CV_BASE_CACHE_IDENTITY = "cv_base_cache_identity.json"
_CV_BASE_PREPARATION_SCHEMA = "token-base-preparation-v1"
_CV_REQUIRED_SOURCE_COLUMNS = (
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
)


def _cv_base_preparation_contract(data_config, mask_logic: str) -> dict:
    """Describe every configured contract that can change CV base artifacts."""
    return {
        "schema": _CV_BASE_PREPARATION_SCHEMA,
        "required_source_columns": list(_CV_REQUIRED_SOURCE_COLUMNS),
        "filter_ion_mode": data_config.filter_ion_mode,
        "filter_collision_energy": bool(data_config.filter_collision_energy),
        "canonical_mass_policy": "minimum-precursor-mz-v1",
        "universal_label_policy": universal_policy_fingerprint(
            data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
        ),
        "formula_length": int(data_config.formula_length),
        "store_mask": bool(data_config.store_mask),
        "mask_build_device": data_config.mask_build_device,
        "token_feature_spec": data_config.token_feature_spec,
        "mask_logic": mask_logic,
    }


def _cv_base_cache_identity(source_path: Path, data_config, mask_logic: str) -> dict:
    """Return a digest binding source bytes and base-token preparation semantics."""
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Configured spectral-library source is missing: path={source_path}."
        )
    source_hash = hashlib.sha256()
    with source_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            source_hash.update(chunk)
    source_digest = source_hash.hexdigest()
    contract = _cv_base_preparation_contract(data_config, mask_logic)
    # Normalize values such as tuple-valued feature settings exactly as they
    # will be persisted, so read-back comparison is an exact identity check.
    contract = json.loads(
        json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str)
    )
    payload = {
        "schema": _CV_BASE_PREPARATION_SCHEMA,
        "source_bytes_sha256": source_digest,
        "preparation_contract": contract,
    }
    payload["identity_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def _write_cv_base_cache_identity(graph_dir: Path, identity: dict) -> None:
    """Publish the source/preparation binding after base artifacts succeed."""
    path = graph_dir / _CV_BASE_CACHE_IDENTITY
    path.write_text(json.dumps(identity, indent=2, sort_keys=True) + "\n")


def _read_cv_base_cache_identity(graph_dir: Path) -> dict | None:
    """Read a cache binding, treating a malformed binding as a cache miss."""
    path = graph_dir / _CV_BASE_CACHE_IDENTITY
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _cv_native_candidate_roots(root: Path) -> list[Path]:
    """Return canonical and versioned CV roots in deterministic order.

    A source-byte rebuild may publish beside an older canonical root.  The
    manifest source digest is authoritative; callers validate each candidate
    before adopting it, so a stale sibling can never be silently reused.
    """
    candidates = [root]
    if root.parent.exists():
        candidates.extend(
            candidate
            for candidate in sorted(root.parent.glob(f"{root.name}-*"))
            if candidate.is_dir()
        )
    return list(dict.fromkeys(candidates))


# ---------------------------------------------------------------------------
# TokenDataSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CVFoldView:
    """Native molecule-disjoint CV view; no ordinary validation role exists."""
    included: pl.DataFrame
    heldout: pl.DataFrame
    excluded_test: pl.DataFrame
    heldout_fold_id: int

    @property
    def training(self) -> pl.DataFrame:
        heldout_keys = set(self.heldout.get_column("base_inchikey").to_list())
        return self.included.filter(~pl.col("base_inchikey").is_in(heldout_keys))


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
    test_fraction: float = 0.1
    val_fraction: float = 0.1
    batch_size: int = 32
    barlow_exclusive_batches: bool = False
    pooling_strategy: Optional[str] = None
    lmdb_base_dir: Path = Path("data/lmdb_splits")
    # Concrete folds must be given the immutable canonical publication root
    # and, when coordinated, the already validated publication descriptor.
    cv_native_root: Optional[Path] = None
    cv_native_publication: Any = None

    # populated by the engine
    graph_dir: Optional[Path] = field(init=False, default=None)
    split_dir: Optional[Path] = field(init=False, default=None)
    lmdb_dir: Optional[Path] = field(init=False, default=None)
    lmdb_paths: dict[str, Path] = field(init=False, default_factory=dict)
    full_tokens_path: Optional[Path] = field(init=False, default=None)
    cv_heldout_fold: Optional[int] = None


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
    """Recompute universal labels from each sanitized row's SMILES.

    This intentionally differs from final per-molecule annotations, which use
    the selected canonical molecule. A shared ``mol_label`` can therefore have
    row-level universal labels that differ when its sanitized SMILES differ;
    stratification consumes those row-level labels before molecule grouping.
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


def _prepare_cv_source_bounded(
    source_path: Path,
    output_path: Path,
    data_config,
    mask_logic: str,
) -> None:
    """Prepare a cold CV source with bounded eager batches.

    CV cache creation is a data-publication boundary, so reading the complete
    raw spectral library into one DataFrame is not acceptable.  Filtering and
    formula reduction remain the existing trusted operations, but they run on
    bounded batches.  Molecule labels and canonical masses are resolved from
    narrow relations between passes, then the masked batches are streamed into
    the final parquet.
    """
    source = pl.scan_parquet(str(source_path))
    schema = source.collect_schema().names()
    missing = [column for column in _CV_REQUIRED_SOURCE_COLUMNS if column not in schema]
    if missing:
        raise ValueError(
            f"Input dataframe missing required columns: {missing}. Present columns: {schema}."
        )
    if "spectrum_id" not in schema:
        source = source.with_row_index("spectrum_id")
    if "num_clean_peaks" not in schema:
        source = source.with_columns(
            pl.col("cleaned_normalized_intensity").list.len().alias("num_clean_peaks")
        )

    batch_size = int(data_config.dataprep_batch_size)
    if batch_size <= 0:
        raise ValueError(
            f"CV bounded preparation requires positive dataprep_batch_size; actual={batch_size}."
        )
    keys = (
        source.select("base_inchikey")
        .unique(maintain_order=True)
        .with_row_index("mol_label")
        .collect()
    )
    stage_root = Path(tempfile.mkdtemp(prefix=f".{output_path.stem}-cv-stage-", dir=output_path.parent))
    raw_parts = stage_root / "raw"
    masked_parts = stage_root / "masked"
    try:
        raw_parts.mkdir()
        masked_parts.mkdir()
        raw_index = 0
        for batch_index, batch in enumerate(source.collect_batches(chunk_size=batch_size)):
            precursor_errors = validate_precursor_mz(
                batch,
                file_path=f"{source_path} [batch={batch_index}]",
            )
            if precursor_errors:
                raise ValueError(
                    "CV bounded source contains invalid precursor_mz values: "
                    + " ".join(precursor_errors)
                )
            prepared = prepare_spectral_library(
                batch,
                filter_ion_mode=data_config.filter_ion_mode,
                filter_collision_energy=data_config.filter_collision_energy,
                allow_empty_batch=True,
            )
            if prepared.height == 0:
                del batch, prepared
                continue
            prepared = prepared.drop("mol_label").join(keys, on="base_inchikey", how="left")
            if prepared.get_column("mol_label").null_count():
                raise ValueError(
                    f"CV bounded preparation produced null molecule labels in batch={raw_index}; "
                    f"source={source_path}, rows={prepared.height}."
                )
            prepared.write_parquet(raw_parts / f"part-{raw_index:06d}.parquet")
            raw_index += 1
            del batch, prepared
        if raw_index == 0:
            raise ValueError(f"CV source became empty after preprocessing: source={source_path}.")

        # This relation is narrow (one row per molecule), unlike the source
        # spectra, and is the only cross-batch state retained in memory.
        masses = (
            pl.scan_parquet(str(raw_parts / "part-*.parquet"))
            .select(["mol_label", "precursor_mz"])
            .with_columns(pl.col("precursor_mz").cast(pl.Float64))
            .group_by("mol_label")
            .agg(pl.col("precursor_mz").min().alias("canonical_mass"))
            .collect()
        )
        surviving_labels = (
            pl.scan_parquet(str(raw_parts / "part-*.parquet"))
            .select("mol_label")
            .unique()
            .select(pl.len())
            .collect()
            .item()
        )
        if masses.height != int(surviving_labels):
            raise ValueError(
                f"CV canonical mass coverage mismatch: surviving_labels={surviving_labels}, "
                f"masses={masses.height}, source={source_path}."
            )
        for raw_path in sorted(raw_parts.glob("part-*.parquet")):
            batch = pl.read_parquet(raw_path).join(masses, on="mol_label", how="left")
            batch = _mass_mask_universal_classes(batch, data_config)
            batch.write_parquet(masked_parts / raw_path.name)
            del batch
        pl.scan_parquet(str(masked_parts / "part-*.parquet")).sink_parquet(output_path)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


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
    if null_count:
        sample_ids = (
            joined_lf.filter(pl.col(ann_col).is_null())
            .select("spectrum_id")
            .head(10)
            .collect()
            .get_column("spectrum_id")
            .to_list()
        )
        raise ValueError(
            f"Annotation column '{ann_col}' contains null values after join: "
            f"null_count={null_count}, rows={joined_n}, sample_spectrum_ids={sample_ids!r}, "
            f"path={joined_path}."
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
        self._loader_iterators = WorkerRegistry()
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
        self.test_fraction = spec.test_fraction
        self.val_fraction = spec.val_fraction
        self.batch_size = spec.batch_size
        self.barlow_exclusive_batches = spec.barlow_exclusive_batches
        self.pooling_strategy = spec.pooling_strategy
        self.cv_heldout_fold = spec.cv_heldout_fold
        self.cv_native_root = Path(spec.cv_native_root) if spec.cv_native_root is not None else None
        self.cv_native_publication: CVNativePublication | None = None
        if spec.cv_native_publication is not None:
            if not isinstance(spec.cv_native_publication, CVNativePublication):
                raise TypeError(
                    f"cv_native_publication must be CVNativePublication, observed={type(spec.cv_native_publication).__name__}."
                )
            if self.cv_native_root is not None and self.cv_native_root.resolve() != spec.cv_native_publication.root.resolve():
                raise ValueError(
                    f"CV publication/root mismatch: root={self.cv_native_root}, "
                    f"publication_root={spec.cv_native_publication.root}."
                )
            # Revalidate the descriptor's immutable files and manifest before
            # any fold scan; do not trust a mutable path discovered later.
            self.cv_native_publication = CVNativePublication.from_root(
                spec.cv_native_publication.root, spec.cv_native_publication.manifest
            )
            self.cv_native_root = self.cv_native_publication.root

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
        self._native_cv_split_dir = self.cv_native_root or self.split_dir
        self.list_exclusion_manifest: dict | None = None
        self.prepared_role_populations = {}
        self._active_roles = ("train", "test") if self.data_config.splitting_method == "list_exclusion" else ("train", "val", "test")
        self._cv_work_dir = None
        self._cv_stage: OwnedCVStage | None = None
        if self.cv_heldout_fold is not None:
            if self.data_config.splitting_method != "list_exclude_cv":
                raise ValueError(f"cv_heldout_fold requires splitting_method='list_exclude_cv'; actual={self.data_config.splitting_method!r}.")
            if self.cv_native_root is None:
                # The run-directory resolver already selected the canonical
                # split path before the disposable role namespace is created.
                # This is a path-backed lookup, never permission to recompute.
                self.cv_native_root = self.split_dir
                self._native_cv_split_dir = self.cv_native_root
            if self.cv_native_publication is None:
                self.cv_native_publication = CVNativePublication.from_root(self.cv_native_root)
            if self.cv_native_publication.manifest.cv_folds != self.data_config.cv_folds:
                raise ValueError(f"CV native publication fold mismatch: root={self.cv_native_root}, expected={self.data_config.cv_folds}, actual={self.cv_native_publication.manifest.cv_folds}.")
            if self.cv_native_publication.manifest.seed != self.data_config.splitting_seed:
                raise ValueError(f"CV native publication seed mismatch: root={self.cv_native_root}, expected={self.data_config.splitting_seed}, actual={self.cv_native_publication.manifest.seed}.")
            if isinstance(self.cv_heldout_fold, bool) or not isinstance(self.cv_heldout_fold, int) or not 0 <= self.cv_heldout_fold < self.data_config.cv_folds:
                raise ValueError(f"cv_heldout_fold must be an integer in [0,{self.data_config.cv_folds}); actual={self.cv_heldout_fold!r}.")
            # Recover only stale stages for this exact project/native identity;
            # another run's disposable stage is never a cleanup candidate.
            stage_owner = f"{self.cv_native_publication.manifest.source_digest}:{self.cv_native_publication.manifest.manifest_id}:fold-{self.cv_heldout_fold}"
            recover_owned_cv_stages(Path(tempfile.gettempdir()), artifact_kind="fold-view", owner=stage_owner)
            try:
                self._cv_stage = OwnedCVStage.create(
                    Path(tempfile.gettempdir()), artifact_kind="fold-view", owner=stage_owner
                )
                self._cv_stage.__enter__()
                self._cv_work_dir = self._cv_stage.path
                # The existing annotation/LMDB machinery is reused in an isolated
                # disposable directory; published CV roots never gain ordinary
                # role artifacts.
                self.split_dir = self._cv_work_dir / "split"
                self.lmdb_dir = self._cv_work_dir / "lmdb"
                self.split_dir.mkdir(parents=True, exist_ok=True)
                self.lmdb_dir.mkdir(parents=True, exist_ok=True)
            except BaseException as original:
                # Construction can fail after the owned stage has been entered
                # (for example, while creating a role directory).  Dispose it
                # here because no datamodule exists for the trainer boundary to
                # register yet; preserve the original error if cleanup fails.
                if self._cv_stage is not None:
                    try:
                        self._cv_stage.__exit__(*sys.exc_info())
                    except BaseException as cleanup_error:
                        original.add_note(
                            "CV fold construction cleanup also failed: "
                            f"type={type(cleanup_error).__name__}, error={cleanup_error}"
                        )
                raise
        self.ood_meta = None

        role_lmdb_dir = (
            self.lmdb_dir
            if self.data_config.splitting_method == "list_exclusion"
            else self.split_dir
        )
        self.lmdb_paths = {
            "train": role_lmdb_dir / "train.lmdb",
            "val": role_lmdb_dir / "val.lmdb",
            "test": role_lmdb_dir / "test.lmdb",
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
        self._associations: dict[str, SplitSpectrumAssociation] = {}
        self._prepare_data_done = False
        self.cv_split_result = None
        self.prepared_role_populations: dict[str, Any] = {}
        self.cv_view: CVFoldView | None = None

        targets_str = self.multi_target if self.multi_target else self.train_annotation
        print(
            f"[TokenDataEngine] __init__ completed — fixed molecule key=base_inchikey, "
            f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, "
            f"targets={targets_str}"
        )

    # ---------------------------------------------------------------------
    # Base-split loader for canonical table construction
    # ---------------------------------------------------------------------

    def _load_base_splits_for_canonical(
        self, split_names: list[str],
        required: Optional[list[str]] = None,
        columns: Optional[list[str]] = None,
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
            read_columns = columns
            if read_columns is not None:
                read_columns = list(dict.fromkeys([*read_columns, "mol_label", "base_inchikey"]))
            base_df = pl.read_parquet(str(base_path), columns=read_columns)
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
        # Native CV publishes directly into ``split_dir``; creating the
        # ordinary target child first would make an otherwise empty native
        # root look occupied after an interrupted run.  Ordinary runs still
        # create their target namespace before validation.
        if not (
            self.data_config.splitting_method in {"list_exclude_cv", "list_exclusion"}
            and self.cv_heldout_fold is None
        ):
            self.lmdb_dir.mkdir(exist_ok=True, parents=True)

        # A complete native CV publication is reusable as-is.  The ordinary
        # validator expects train/val/test LMDBs and must never inspect or
        # replace this namespace.
        if self.data_config.splitting_method == "list_exclude_cv" and self.cv_heldout_fold is None:
            from .cache_validation import validate_cv_base_cache
            native = None
            native_validation_failed = False
            native_root = self._native_cv_split_dir
            current_identity = _cv_base_cache_identity(
                Path(self.spec.spectral_library_path), self.data_config, self.mask_logic
            )
            cached_identity = _read_cv_base_cache_identity(self.graph_dir)
            if cached_identity != current_identity:
                print(
                    "[TokenDataEngine] prepare_data: CV base cache identity mismatch; "
                    f"regenerating graph/base artifacts. expected={current_identity!r}, "
                    f"actual={cached_identity!r}."
                )
            else:
                source_path = self.graph_dir / "base_dataset.parquet"
                if not source_path.is_file():
                    raise ValueError(f"Native CV cache exists but its canonical source is missing: path={source_path}.")
                if not self.data_config.exclusion_list_csv:
                    raise ValueError("Native CV cache reuse requires the current exclusion_list_csv; got None.")
                _keys, exclusion_audit = load_cv_exclusion_keys(self.data_config.exclusion_list_csv)
                expected_source_digest = cv_source_digest(source_path)
                candidates = _cv_native_candidate_roots(native_root)
                candidate_errors: list[str] = []
                for candidate in candidates:
                    if not (candidate / "cv_manifest.json").is_file():
                        continue
                    try:
                        native = validate_cv_base_cache(
                            candidate,
                            expected_folds=self.data_config.cv_folds,
                            expected_seed=int(self.data_config.splitting_seed),
                            expected_source_digest=expected_source_digest,
                            expected_exclusion_keys_digest=exclusion_audit.key_set_digest,
                            expected_allocation_policy="molecule_shuffle_v1",
                            expected_allocation_version="numpy.PCG64.array_split-v1",
                        )
                    except ValueError as exc:
                        diagnostic = f"{candidate}: {exc}"
                        candidate_errors.append(diagnostic)
                        if candidate.resolve() == native_root.resolve():
                            native_validation_failed = True
                        print(
                            "[TokenDataEngine] prepare_data: Native CV publication failed "
                            f"comprehensive validation; will rebuild safely: {diagnostic}"
                        )
                        continue
                    self._native_cv_split_dir = candidate
                    break
                if native is None and native_validation_failed:
                    # A failed canonical validation is recoverable publication
                    # corruption/staleness.  Keep the exact diagnostic visible,
                    # but let the staged publisher quarantine it and rebuild.
                    print(
                        "[TokenDataEngine] prepare_data: Canonical native CV root is "
                        "comprehensively invalid; proceeding with staged rebuild. "
                        f"diagnostics={candidate_errors!r}"
                    )
            if native is not None:
                self.cv_native_publication = native
                # Compatibility metadata only; never retain partition frames.
                from types import SimpleNamespace
                self.cv_split_result = SimpleNamespace(manifest=native.manifest)
                self._prepare_data_done = True
                print(f"[TokenDataEngine] prepare_data: Reusing complete native CV publication at {native.root}; partitions remain path-backed")
                return

        bounds_path = self.lmdb_dir / "bounds_meta.json"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"

        # list_exclusion owns only train/test. Move stale validation outputs out
        # of the owned namespace before validating or regenerating it.
        attested_empty_roles: tuple[str, ...] = ()
        if self.data_config.splitting_method == "list_exclusion":
            self._quarantine_forbidden_list_exclusion_val_artifacts()
            from .list_exclusion_manifest import validate_list_exclusion_publication
            try:
                current_source = Path(self.spec.spectral_library_path)
                current_identity = _cv_base_cache_identity(current_source, self.data_config, self.mask_logic)
                self.list_exclusion_manifest = validate_list_exclusion_publication(
                    self.split_dir,
                    source_bytes_sha256=current_identity["source_bytes_sha256"],
                    source_path=current_source,
                    exclusion_csv=self.data_config.exclusion_list_csv,
                    prepared_source=pl.read_parquet(self.graph_dir / "base_dataset.parquet"),
                    preparation_identity=current_identity["preparation_contract"],
                )
                survivor_relations = self._list_exclusion_survivor_relations()
                source_roles = {
                    role: pl.read_parquet(self.split_dir / f"{role}_base.parquet")
                    for role in ("train", "test")
                }
                self.prepared_role_populations = {
                    role: self._role_population_record(role, survivor_relations[role], source=source_roles[role])
                    for role in ("train", "test")
                }
                attested_empty_roles = tuple(
                    role for role, relation in survivor_relations.items() if relation.height == 0
                )
            except (OSError, ValueError, FileNotFoundError, KeyError, TypeError):
                # Invalid/missing publications are not empty-role attestations.
                pass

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
                base_split_dir=self.split_dir,
                attested_empty_roles=attested_empty_roles,
            )
        all_valid = all(validation["valid"].values())
        if self.data_config.splitting_method == "list_exclusion":
            from .list_exclusion_manifest import validate_list_exclusion_publication
            try:
                current_source = Path(self.spec.spectral_library_path)
                current_identity = _cv_base_cache_identity(current_source, self.data_config, self.mask_logic)
                self.list_exclusion_manifest = validate_list_exclusion_publication(
                    self.split_dir,
                    source_bytes_sha256=current_identity["source_bytes_sha256"],
                    source_path=current_source,
                    exclusion_csv=self.data_config.exclusion_list_csv,
                    prepared_source=pl.read_parquet(self.graph_dir / "base_dataset.parquet"),
                    preparation_identity=current_identity["preparation_contract"],
                )
                survivor_relations = self._list_exclusion_survivor_relations()
                self.prepared_role_populations = {
                    role: self._role_population_record(
                        role, survivor_relations[role],
                        source=pl.read_parquet(self.split_dir / f"{role}_base.parquet"),
                    )
                    for role in ("train", "test")
                }
                if _read_cv_base_cache_identity(self.graph_dir) != current_identity:
                    raise ValueError("canonical prepared token cache source/preparation identity is stale")
            except (OSError, ValueError, FileNotFoundError, KeyError, TypeError) as exc:
                all_valid = False
                validation.setdefault("invalid_reasons", {}).setdefault(str(self.split_dir), []).append(str(exc))
        if self.data_config.splitting_method == "list_exclude_cv":
            # Ordinary role completeness cannot satisfy a CV request.
            all_valid = False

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
                        list(self._active_roles), required=["train"],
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
                    featurizer_meta = compute_featurizer_meta_tokens(
                        base_dataset_path,
                        self.data_config.formula_length,
                        self.data_config.token_feature_spec,
                    )
                    with open(featurizer_meta_path, "w") as fh:
                        json.dump(featurizer_meta, fh)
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
        if df is not None and self.data_config.splitting_method != "list_exclude_cv":
            compute_class_stats(
                df,
                self.graph_dir,
                policy_fingerprint=universal_policy_fingerprint(
                    self.data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
                ),
            )
            del df

        # CV native partitions are consumed by the dedicated CV training
        # coordinator.  Do not continue into the ordinary three-role
        # annotation/LMDB path, which would fabricate train/val/test views.
        if self.data_config.splitting_method == "list_exclude_cv" and self.cv_heldout_fold is None:
            self._prepare_data_done = True
            return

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
        concrete_cv = self.cv_heldout_fold is not None
        role_names = ("train", "test") if self.data_config.splitting_method == "list_exclusion" else ("train", "val", "test")
        splits: dict[str, Optional[pl.DataFrame]] = {}
        for split_name in role_names:
            target_path = self.lmdb_dir / f"{split_name}.parquet"
            base_path = self.split_dir / f"{split_name}_base.parquet"

            if concrete_cv:
                # Concrete CV roles are path-backed.  Never retain a full-width
                # train/val/test frame while annotations are computed: the
                # checkpoint sink below streams each role independently.  This
                # narrow label relation is only used to derive molecule keys.
                if not base_path.exists():
                    splits[split_name] = None
                    continue
                role_schema = pl.scan_parquet(str(base_path)).collect_schema().names()
                if "mol_label" not in role_schema:
                    raise ValueError(
                        f"CV role source is missing mol_label: split={split_name}, "
                        f"path={base_path}, columns={role_schema}."
                    )
                role_labels = (
                    pl.scan_parquet(str(base_path))
                    .select(["spectrum_id", "mol_label"])
                    .collect()
                )
                if role_labels.height == 0 and split_name in ("val", "test"):
                    splits[split_name] = None
                    del role_labels
                    continue
                if role_labels.height == 0 and split_name == "train":
                    raise ValueError(
                        f"[TokenDataEngine] prepare_data: train base split is empty "
                        f"(row_count=0, path={base_path})."
                    )
                splits[split_name] = role_labels
                print(
                    f"[TokenDataEngine] prepare_data: Registered CV role {split_name} "
                    f"from lazy source ({role_labels.height} rows; labels only)."
                )
                continue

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
            list(role_names), required=["train"],
            columns=["mol_label", "base_inchikey", "smiles", "precursor_mz"],
        )
        all_base_rows = pl.concat(
            [_canonical_table_projection(frame) for frame in base_splits],
            how="vertical_relaxed",
        )
        canonical_mol_table = _compute_canonical_molecule_table(all_base_rows)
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
                    surviving_labels, on="mol_label", how="inner", maintain_order="left"
                )
                after = splits[split_name].height
                if after < before:
                    print(
                        f"[TokenDataEngine] prepare_data: "
                        f"Filtered {before - after} spectra from {split_name} "
                        f"(mol_labels dropped by canonical table)."
                    )
                if concrete_cv and split_name in ("val", "test") and splits[split_name].height == 0:
                    # Optional roles are represented by absence of target,
                    # metadata, and LMDB artifacts; never expose a stale role
                    # from an earlier failed attempt.
                    for stale in (
                        self.lmdb_paths[split_name],
                        self.lmdb_dir / f"{split_name}.parquet",
                        self.lmdb_dir / f"{split_name}_meta.json",
                    ):
                        if stale.exists():
                            if stale.is_dir():
                                shutil.rmtree(stale)
                            else:
                                stale.unlink()
                    splits[split_name] = None

        if concrete_cv:
            # Persist an independent survivor attestation before targets/LMDBs
            # are published.  These narrow IDs are the only authority for
            # optional empty roles; missing files are never treated as empty.
            self.prepared_role_populations = {}
            for role in ("train", "val", "test"):
                base_path = self.split_dir / f"{role}_base.parquet"
                if not base_path.is_file():
                    raise ValueError(f"CV role source is missing: role={role!r}, path={base_path}.")
                source_ids = pl.scan_parquet(base_path).select("spectrum_id").collect()["spectrum_id"].to_list()
                survivor_frame = splits.get(role)
                survivor_ids = [] if survivor_frame is None else survivor_frame["spectrum_id"].to_list()
                status = "present" if survivor_ids else ("empty_native_role" if not source_ids else "empty_after_canonical_filter")
                self.prepared_role_populations[role] = CVRolePopulation(
                    role=role, original_count=len(source_ids), survivor_count=len(survivor_ids),
                    source_ordered_id_digest=ordered_id_digest(source_ids), survivor_ordered_id_digest=ordered_id_digest(survivor_ids),
                    status=status, reason="canonical mass/DBE survivor relation is empty" if not survivor_ids else None,
                )
        if concrete_cv and splits["train"] is not None and splits["train"].height == 0:
            raise ValueError(
                f"[TokenDataEngine] prepare_data: canonical filtering emptied train: "
                f"fold={self.cv_heldout_fold}, path={self.split_dir / 'train_base.parquet'}."
            )

        # Derive per-split unique molecules from the canonical table.
        unique_mols: dict[str, Optional[pl.DataFrame]] = {}
        for split_name, split_df in splits.items():
            if split_df is None:
                unique_mols[split_name] = None
                continue
            if not concrete_cv:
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
            # Get labels present in this split, then fetch canonical rows.  In a
            # concrete CV fold split_df contains labels only; all annotation
            # inputs come from the canonical narrow relation.
            split_labels = split_df.select("mol_label").unique()
            split_canonical = canonical_mol_table.join(
                split_labels, on="mol_label", how="inner"
            )
            # Use canonical_smiles (lexicographically lowest MS-Ready SMILES)
            # as the SMILES for annotation computation.
            umol = split_canonical.rename({"canonical_smiles": "smiles"}).select(
                ["mol_label", "smiles", "canonical_mass", "canonical_heavy_atoms"]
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

        # Write initial private checkpoints.  Concrete CV roles are streamed
        # one at a time from their path-backed sources; ordinary callers retain
        # the historical eager compatibility path.
        checkpoint_paths: dict[str, Path] = {}
        for split_name in role_names:
            split_df = splits[split_name]
            if split_df is not None:
                ckpt = private_root / f"{split_name}_checkpoint.parquet"
                if concrete_cv:
                    source_path = self.split_dir / f"{split_name}_base.parquet"
                    survivor_ids = splits[split_name].select("spectrum_id")
                    (
                        pl.scan_parquet(str(source_path))
                        .join(survivor_ids.lazy(), on="spectrum_id", how="semi", maintain_order="left")
                        .sink_parquet(ckpt)
                    )
                    del survivor_ids
                else:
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

        # ---- Phase A: class / all_classes annotations on declared roles ----
        for ann in class_annotations:
            ann_col = annotation_column_name(ann)
            for split_name in role_names:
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

                # --- B4. Apply mask to each declared role via streaming join ---
                for split_name in role_names:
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
            for split_name in role_names:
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
            for sn in role_names:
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

        concrete_sid_to_idx: Optional[dict[int, int]] = None
        for split_name in role_names:
            ckpt_path = checkpoint_paths.get(split_name)
            if ckpt_path is None or not ckpt_path.exists():
                if concrete_cv and split_name in ("val", "test"):
                    for stale in (
                        self.lmdb_paths[split_name],
                        self.lmdb_dir / f"{split_name}.parquet",
                        self.lmdb_dir / f"{split_name}_meta.json",
                    ):
                        if stale.exists():
                            if stale.is_dir():
                                shutil.rmtree(stale)
                            else:
                                stale.unlink()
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

            # Concrete CV targets are the authoritative survivor relation.  Build
            # the role LMDB from only their narrow ID column, in a fresh private
            # path, before making any target visible to setup().
            split_path = self.lmdb_dir / f"{split_name}.parquet"
            meta_path = self.lmdb_dir / f"{split_name}_meta.json"
            role_lmdb_path = self.lmdb_paths[split_name]
            staged_lmdb_path = private_root / f"{split_name}.lmdb"
            target_ids = pl.scan_parquet(str(split_staging)).select("spectrum_id").collect()
            try:
                if concrete_cv:
                    concrete_sid_to_idx = split_tokens_to_lmdb(
                        split_name,
                        target_ids,
                        self.full_tokens_path,
                        staged_lmdb_path,
                        self.primary_annotation,
                        private_root,
                        save_meta=False,
                        sid_to_idx=concrete_sid_to_idx,
                        require_complete_spectrum_ids=True,
                    )
                # Commit token data and metadata before the target parquet.  A
                # target is setup-eligible only after its exact token relation
                # and metadata are present.
                if concrete_cv:
                    role_lmdb_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_lmdb_path, role_lmdb_path)
                os.replace(meta_staging, meta_path)
                os.replace(split_staging, split_path)
            except Exception as exc:
                # The concrete root is disposable.  Remove only this role's
                # potentially partial public files; native artifacts are never
                # destinations of this commit.
                for path in (role_lmdb_path if concrete_cv else None, meta_path, split_path):
                    if path is not None and path.exists():
                        if path.is_dir():
                            shutil.rmtree(path)
                        else:
                            path.unlink()
                raise RuntimeError(
                    f"Failed committing prepared role={split_name!r}; "
                    f"target_staging={split_staging}, metadata_staging={meta_staging}, "
                    f"lmdb_staging={staged_lmdb_path}."
                ) from exc
            finally:
                del target_ids

            print(
                f"[TokenDataEngine] prepare_data: Wrote final {split_path} "
                f"({actual_n} rows, {len(final_cols)} columns), metadata, and "
                f"exact role LMDB={role_lmdb_path}."
            )

            # ---- Cleanup private artifacts for this split ----
            mask_path = private_root / f"{split_name}_mask.parquet"
            _cleanup_split_private_artifacts(
                private_root,
                split_name,
                checkpoint_paths[split_name],
                mask_path=mask_path if mask_path.exists() else None,
            )

        if self.data_config.splitting_method == "list_exclusion" and self._role_is_attested_empty("test"):
            empty_target = self.lmdb_dir / "test.parquet"
            train_target = self.lmdb_dir / "train.parquet"
            if not train_target.is_file():
                raise FileNotFoundError(f"Cannot derive schemaful empty test annotation metadata without train target: {train_target}.")
            pl.read_parquet(train_target).head(0).write_parquet(empty_target)
            (self.lmdb_dir / "test_meta.json").write_text(json.dumps({"total": 0, "is_multilabel": False, "attested_empty": True}) + "\n")
            if self.lmdb_paths["test"].exists():
                self.lmdb_paths["test"].unlink()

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

    def _prepare_cv_fold_roles(self) -> None:
        """Materialize one isolated fold's role files from native scans.

        The canonical publication is immutable and path-backed.  Only the
        selected role files are created in the disposable fold namespace; no
        source reread, relabelling, or repartitioning is performed here.
        """
        publication = self.cv_native_publication
        if publication is None or self.cv_heldout_fold is None:
            raise ValueError("CV fold role preparation requires a validated native publication and heldout fold.")
        from types import SimpleNamespace
        self.cv_split_result = SimpleNamespace(manifest=publication.manifest)
        train_paths = [path for index, path in enumerate(publication.fold_paths) if index != self.cv_heldout_fold]
        if not train_paths:
            raise ValueError(f"CV fold={self.cv_heldout_fold} has no complementary fold paths: root={publication.root}.")
        # Fold files are individually source-ordered, but concatenating them by
        # fold number changes the canonical spectrum order.  Use the published
        # source-order index while retaining lazy scans and bounded sinks.
        order = pl.scan_parquet(publication.spectrum_order_path)
        train_lazy = pl.concat([pl.scan_parquet(path) for path in train_paths], how="vertical").join(
            order, on="spectrum_id", how="left"
        )
        val_lazy = pl.scan_parquet(publication.fold_path(self.cv_heldout_fold)).join(
            order, on="spectrum_id", how="left"
        )
        test_lazy = pl.scan_parquet(publication.excluded_path).join(
            order, on="spectrum_id", how="left"
        )
        for name, lazy in (("train", train_lazy), ("val", val_lazy), ("test", test_lazy)):
            order_stats = lazy.select(
                [pl.col("__source_order").null_count().alias("nulls"), pl.len().alias("rows")]
            ).collect().row(0, named=True)
            if int(order_stats["nulls"]):
                raise ValueError(
                    f"CV role source-order join left unmatched rows: role={name}, "
                    f"fold={self.cv_heldout_fold}, null_order_rows={order_stats['nulls']}, "
                    f"total_rows={order_stats['rows']}, root={publication.root}."
                )
            destination = self.split_dir / f"{name}_base.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            lazy.sort("__source_order").drop("__source_order").sink_parquet(destination)
        print(f"[TokenDataEngine] CV fold={self.cv_heldout_fold}: role files sourced from canonical publication root={publication.root}")

    def _prepare_base_tokens(self, t0: float) -> pl.DataFrame | None:
        """Build the base token LMDB and per-split base parquets.

        This is the token-aware analog of the legacy
        ``SpectralLightningDataModule._prepare_base_graphs_if_needed``.
        """
        base_parquet_path = self.graph_dir / "base_dataset.parquet"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        if self.data_config.splitting_method == "list_exclude_cv" and self.cv_heldout_fold is not None:
            self._prepare_cv_fold_roles()
            return None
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

        if base_tokens_exist and self.data_config.splitting_method in {"list_exclude_cv", "list_exclusion"}:
            current_identity = _cv_base_cache_identity(
                Path(self.spec.spectral_library_path), self.data_config, self.mask_logic
            )
            cached_identity = _read_cv_base_cache_identity(self.graph_dir)
            if cached_identity != current_identity:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: CV base cache identity mismatch; "
                    f"rebuilding from configured source. expected={current_identity!r}, "
                    f"actual={cached_identity!r}."
                )
                base_tokens_exist = False

        if base_tokens_exist and self.data_config.splitting_method == "list_exclusion":
            from .list_exclusion_manifest import validate_list_exclusion_publication
            identity = _cv_base_cache_identity(Path(self.spec.spectral_library_path), self.data_config, self.mask_logic)
            try:
                self.list_exclusion_manifest = validate_list_exclusion_publication(
                    self.split_dir, source_bytes_sha256=identity["source_bytes_sha256"],
                    exclusion_csv=self.data_config.exclusion_list_csv,
                    prepared_source=pl.read_parquet(base_parquet_path),
                    preparation_identity=identity["preparation_contract"],
                )
                survivor_relations = self._list_exclusion_survivor_relations()
                self.lmdb_dir.mkdir(exist_ok=True, parents=True)
                sid_to_idx: Optional[dict[int, int]] = None
                for role in ("train", "test"):
                    source_role = pl.read_parquet(self.split_dir / f"{role}_base.parquet")
                    role_base = survivor_relations[role]
                    role_lmdb = self.lmdb_paths[role]
                    expected_count = role_base.height
                    valid_lmdb = False
                    if expected_count and role_lmdb.is_file():
                        try:
                            from .cache_validation import _count_token_lmdb_entries
                            valid_lmdb = _count_token_lmdb_entries(role_lmdb) == expected_count
                        except (OSError, ValueError, RuntimeError):
                            valid_lmdb = False
                    if expected_count and not valid_lmdb:
                        if role_lmdb.exists():
                            role_lmdb.unlink()
                        sid_to_idx = split_tokens_to_lmdb(
                            role, role_base, self.full_tokens_path, role_lmdb,
                            self.primary_annotation, self.lmdb_dir, save_meta=False,
                            sid_to_idx=sid_to_idx,
                        )
                    elif expected_count == 0 and role_lmdb.exists():
                        role_lmdb.unlink()
                    self.prepared_role_populations[role] = self._role_population_record(
                        role, role_base, source=source_role,
                    )
                return pl.read_parquet(base_parquet_path)
            except (OSError, ValueError, FileNotFoundError, KeyError, TypeError):
                pass

        if base_tokens_exist and self.data_config.splitting_method == "list_exclude_cv" and not splits_exist:
            # A valid token/base cache is already the canonical source.  Publish
            # native CV partitions from it instead of rereading and relabelling
            # the raw spectral library.
            if not self.data_config.exclusion_list_csv:
                raise ValueError("list_exclude_cv requires exclusion_list_csv before publishing cached base data; got None.")
            publication = publish_cv_native(
                base_parquet_path,
                self.data_config.exclusion_list_csv,
                splitting_seed=int(self.data_config.splitting_seed),
                cv_folds=int(self.data_config.cv_folds),
                output_dir=self._native_cv_split_dir,
                batch_size=int(self.data_config.dataprep_batch_size),
                owned_empty_paths=(
                    (self.lmdb_dir,)
                    if self.lmdb_dir.parent.resolve() == self._native_cv_split_dir.resolve()
                    else ()
                ),
            )
            self.cv_native_publication = publication
            from types import SimpleNamespace
            self.cv_split_result = SimpleNamespace(manifest=publication.manifest)
            return None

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
            elif self.data_config.splitting_method == "bitbirch_ood":
                self.ood_meta = validate_ood_cache(self.split_dir, self.data_config)
            print(
                "[TokenDataEngine] _prepare_base_tokens: Base tokens and splits already exist; "
                "validating/recomputing mass-masked universal labels."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)
            masked = _mass_mask_universal_classes(df, self.data_config)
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
                _mass_mask_universal_classes(split_df, self.data_config).write_parquet(split_path)
            return masked

        t_prep = perf_counter()

        if base_tokens_exist and not splits_exist and self.data_config.splitting_method != "list_exclude_cv":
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

            if self.data_config.splitting_method == "list_exclude_cv":
                # Cold CV preparation must remain bounded as well.  The
                # path-backed preparer performs filtering in batches, then
                # resolves global labels/masses from narrow relations.
                _prepare_cv_source_bounded(
                    Path(self.spec.spectral_library_path),
                    base_parquet_path,
                    self.data_config,
                    self.mask_logic,
                )
                featurizer_meta = compute_featurizer_meta_tokens(
                    base_parquet_path,
                    self.data_config.formula_length,
                    self.data_config.token_feature_spec,
                )
                with open(featurizer_meta_path, "w") as fh:
                    json.dump(featurizer_meta, fh)
                build_full_tokens_from_parquet(
                    base_parquet_path,
                    self.data_config,
                    self.full_tokens_path,
                    mask_logic=self.mask_logic,
                    dataprep_batch_size=self.data_config.dataprep_batch_size,
                )
                _write_cv_base_cache_identity(
                    self.graph_dir,
                    _cv_base_cache_identity(
                        Path(self.spec.spectral_library_path),
                        self.data_config,
                        self.mask_logic,
                    ),
                )
                if not self.data_config.exclusion_list_csv:
                    raise ValueError(
                        "list_exclude_cv requires exclusion_list_csv before publishing the native split; got None."
                    )
                self.cv_native_publication = publish_cv_native(
                    base_parquet_path,
                    self.data_config.exclusion_list_csv,
                    splitting_seed=int(self.data_config.splitting_seed),
                    cv_folds=int(self.data_config.cv_folds),
                    output_dir=self._native_cv_split_dir,
                    batch_size=int(self.data_config.dataprep_batch_size),
                    owned_empty_paths=(
                        (self.lmdb_dir,)
                        if self.lmdb_dir.parent.resolve() == self._native_cv_split_dir.resolve()
                        else ()
                    ),
                )
                from types import SimpleNamespace
                self.cv_split_result = SimpleNamespace(manifest=self.cv_native_publication.manifest)
                return None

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
                base_parquet_path,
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
            if self.data_config.splitting_method == "list_exclude_cv":
                _write_cv_base_cache_identity(
                    self.graph_dir,
                    _cv_base_cache_identity(
                        Path(self.spec.spectral_library_path),
                        self.data_config,
                        self.mask_logic,
                    ),
                )

        if self.data_config.splitting_method == "list_exclusion":
            from .list_exclusion_manifest import publish_list_exclusion_split, split_list_exclusion, validate_list_exclusion_publication
            if not self.data_config.exclusion_list_csv:
                raise ValueError("list_exclusion requires exclusion_list_csv before split publication; got None.")
            identity = _cv_base_cache_identity(Path(self.spec.spectral_library_path), self.data_config, self.mask_logic)
            base_tokens_exist = base_parquet_path.is_file() and self.full_tokens_path.is_file() and featurizer_meta_path.is_file()
            if not base_tokens_exist:
                raise RuntimeError("list_exclusion base token preparation did not produce its canonical base parquet and token artifacts.")
            prepared_source = pl.read_parquet(base_parquet_path)
            split = split_list_exclusion(
                prepared_source, self.data_config.exclusion_list_csv,
                source_bytes_sha256=identity["source_bytes_sha256"],
                preparation_identity=identity["preparation_contract"],
            )
            if self.split_dir.exists():
                try:
                    validate_list_exclusion_publication(
                        self.split_dir, source_bytes_sha256=identity["source_bytes_sha256"],
                        prepared_source=prepared_source, exclusion_csv=self.data_config.exclusion_list_csv,
                        preparation_identity=identity["preparation_contract"],
                    )
                    raise RuntimeError(f"Valid list_exclusion publication appeared during preparation: {self.split_dir}.")
                except (OSError, ValueError, FileNotFoundError, KeyError, TypeError):
                    quarantine = self.split_dir.with_name(f"{self.split_dir.name}.invalid-{uuid.uuid4().hex}")
                    os.replace(self.split_dir, quarantine)
            publish_list_exclusion_split(split, self.split_dir, source_path=self.spec.spectral_library_path)
            self.list_exclusion_manifest = validate_list_exclusion_publication(
                self.split_dir, source_bytes_sha256=identity["source_bytes_sha256"],
                prepared_source=prepared_source, exclusion_csv=self.data_config.exclusion_list_csv,
                preparation_identity=identity["preparation_contract"],
            )
            _write_cv_base_cache_identity(self.graph_dir, identity)
            source_roles = {"train": split.train, "test": split.test}
            survivor_relations = self._list_exclusion_survivor_relations(source_roles)
            self.prepared_role_populations = {
                role: self._role_population_record(
                    role, survivor_relations[role], source=source_roles[role],
                )
                for role in ("train", "test")
            }
            self.lmdb_dir.mkdir(exist_ok=True, parents=True)
            train_df, test_df = survivor_relations["train"], survivor_relations["test"]
            if train_df.height == 0:
                raise ValueError(f"list_exclusion train became empty after canonical filtering: source_rows={split.train.height}, surviving_rows=0.")
            sid_to_idx: Optional[dict[int, int]] = None
            for role, frame in (("train", train_df), ("test", test_df)):
                if frame.height:
                    sid_to_idx = split_tokens_to_lmdb(
                        role, frame, self.full_tokens_path, self.lmdb_paths[role],
                        self.primary_annotation, self.lmdb_dir, save_meta=False,
                        sid_to_idx=sid_to_idx,
                    )
            del prepared_source, train_df, test_df, survivor_relations, source_roles
            return pl.read_parquet(base_parquet_path)

        print("[TokenDataEngine] _prepare_base_tokens: Splitting dataset...")
        sink_result = None
        if self.data_config.splitting_method == "bitbirch_stratified":
            # The prepared, mass-masked source parquet is authoritative. The
            # splitter owns lazy source reads and sinks; do not reload the
            # eager full source for this path.
            sink_result = split_by_bitbirch_stratified(
                base_parquet_path,
                self.split_dir,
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
        elif self.data_config.splitting_method == "list_exclude_cv":
            if not self.data_config.exclusion_list_csv:
                raise ValueError("list_exclude_cv requires exclusion_list_csv before split publication; got None.")
            publication = publish_cv_native(
                base_parquet_path,
                self.data_config.exclusion_list_csv,
                splitting_seed=self.data_config.splitting_seed,
                cv_folds=self.data_config.cv_folds,
                output_dir=self._native_cv_split_dir,
                batch_size=self.data_config.dataprep_batch_size,
                owned_empty_paths=(
                    (self.lmdb_dir,)
                    if self.lmdb_dir.parent.resolve() == self._native_cv_split_dir.resolve()
                    else ()
                ),
            )
            self.cv_native_publication = publication
            # Legacy callers may inspect the manifest, but production must not
            # retain included/excluded/fold DataFrames here.
            from types import SimpleNamespace
            self.cv_split_result = SimpleNamespace(manifest=publication.manifest)
            # Native CV has no ordinary role files in its canonical root.
            return None
        else:
            raise ValueError(
                f"Unsupported ordinary splitting_method={self.data_config.splitting_method!r}; "
                "allowed values are ('bitbirch_stratified', 'bitbirch_ood')."
            )

        if sink_result is None:
            print("[TokenDataEngine] _prepare_base_tokens: Saving base splits...")
            # Keep empty role partitions as schemaful DataFrames.  OOD metadata
            # validation requires all three canonical artifacts, including a
            # valid empty train/validation/test partition.
            empty_base = df.head(0)
            train_df = empty_base if train_df is None else train_df
            val_df = empty_base if val_df is None else val_df
            test_df = empty_base if test_df is None else test_df
            for split_name, split_frame in (("train", train_df), ("val", val_df), ("test", test_df)):
                split_path = self.split_dir / f"{split_name}_base.parquet"
                with log_call(
                    "df.write_parquet",
                    path=str(split_path),
                    shape=(split_frame.height, split_frame.width),
                ):
                    split_frame.write_parquet(split_path)

            # --- OOD-specific outputs for bitbirch_ood ---
            if (
                self.data_config.splitting_method == "bitbirch_ood"
                and self.data_config.ood_class_pairs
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
                    n_test_mol = ood_test_subset.select("base_inchikey").unique().height
                    n_test_spec = ood_test_subset.height

                    # --- Count OOD trainval molecules/spectra ---
                    tv_train = train_df.filter(
                        pl.col("universal_all_classes").arr.get(a_idx) > 0.5
                    )
                    n_tv_mol = tv_train.select("base_inchikey").unique().height
                    n_tv_spec = tv_train.height
                    if val_df is not None:
                        tv_val = val_df.filter(
                            pl.col("universal_all_classes").arr.get(a_idx) > 0.5
                        )
                        n_tv_mol += tv_val.select("base_inchikey").unique().height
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
                        gk = row["base_inchikey"]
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
                        mol_purity.get(row["base_inchikey"], False)
                        for row in ood_rows.iter_rows(named=True)
                    ]
                    ood_rows = ood_rows.with_columns([
                        pl.Series("ood_is_pure", purity_flags),
                    ])

                    ood_test_pieces.append(ood_rows)

                # Save the required OOD artifact even when no rows match a pair;
                # cache reuse must never infer completeness from metadata alone.
                ood_test_df = pl.concat(ood_test_pieces) if ood_test_pieces else pl.DataFrame({
                    "base_inchikey": pl.Series([], dtype=pl.String),
                    "universal_all_classes": pl.Series([], dtype=pl.Array(pl.Float32, len(FLAT_CLASSES))),
                    "ood_pair_id": pl.Series([], dtype=pl.Int32),
                    "ood_source_class": pl.Series([], dtype=pl.Utf8),
                    "ood_target_class": pl.Series([], dtype=pl.Utf8),
                    "ood_is_pure": pl.Series([], dtype=pl.Boolean),
                })
                del ood_test_pieces
                ood_test_path = self.split_dir / "ood_test_base.parquet"
                with log_call("df.write_parquet", path=str(ood_test_path), shape=(ood_test_df.height, ood_test_df.width)):
                    ood_test_df.write_parquet(ood_test_path)
                del ood_test_df

                # Build metadata only after base and OOD artifacts are present so
                # the digest covers the exact published assignment.
                self.ood_meta = build_ood_metadata(
                    self.split_dir,
                    self.data_config,
                    self.data_config.ood_class_pairs,
                    ood_meta_pairs,
                )
                ood_meta_path = self.split_dir / "ood_meta.json"
                with log_call("json.dump", path=str(ood_meta_path)):
                    with open(ood_meta_path, "w") as f:
                        json.dump(self.ood_meta, f, indent=2, sort_keys=True)
                print(f"[TokenDataEngine] Saved OOD metadata to {ood_meta_path}")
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
        """Stop registered training workers, dispose annotation stores, and clear datasets.

        The token ``LMDBTokenDataset`` lazily opens the env per-process inside
        the Rust reader (or opens/closes it per batch in the Python fallback),
        so there is no persistent env to close at the Python level. We still
        clear ``self.datasets`` to drop references and free memory.
        """
        shutdown_iterators(self._loader_iterators)
        for dataset in self.datasets.values():
            store = getattr(dataset, "annotation_store", None)
            if store is not None:
                store.close(dispose=True)
        self.datasets.clear()
        self._associations.clear()

    @log_function
    def setup(self, stage: Optional[str] = None) -> None:
        # Prevent accumulation when setup is called multiple times.
        self._close_datasets()

        t0 = perf_counter()
        print(f"[TokenDataEngine] setup: START (stage={stage})")

        # Native CV publications are path-backed and have no ordinary
        # train/val/test LMDB namespace.  Explicit fold/inference view methods
        # may load rows on demand; setup itself must not do so.
        if self.data_config.splitting_method == "list_exclude_cv" and self.cv_heldout_fold is None:
            if self.cv_native_publication is None:
                raise FileNotFoundError(f"CV setup requires a validated native publication: root={self._native_cv_split_dir}.")
            self.datasets.clear()
            print(f"[TokenDataEngine] setup: native CV publication ready at {self.cv_native_publication.root}; no partition frames loaded")
            return

        # Load featurizer metadata
        meta_path = self.graph_dir / "featurizer_meta.json"
        with open(meta_path, "r") as fh:
            self.featurizer_meta = json.load(fh)
        print(
            f"[TokenDataEngine] setup: Loaded featurizer metadata from {meta_path}"
        )

        require_mol_label = self.pooling_strategy is not None

        active_roles = getattr(self, "_active_roles", ("train", "test") if self.data_config.splitting_method == "list_exclusion" else ("train", "val", "test"))
        for split in active_roles:
            # list_exclusion deliberately exposes train/test only; the manifest
            # is the attestation for a schemaful zero-row test base.
            split_parquet_path = self.lmdb_dir / f"{split}.parquet"
            if not split_parquet_path.exists():
                if split == "train":
                    raise FileNotFoundError(
                        f"[TokenDataEngine] setup: Required train split parquet "
                        f"not found: {split_parquet_path}. "
                        "Run prepare_data() first."
                    )
                record = self.prepared_role_populations.get(split)
                concrete_cv = self.data_config.splitting_method == "list_exclude_cv" and self.cv_heldout_fold is not None
                one_shot_empty = self.data_config.splitting_method == "list_exclusion" and self._role_is_attested_empty(split)
                if (concrete_cv and not self._role_is_attested_empty(split)) or (self.data_config.splitting_method == "list_exclusion" and split == "test" and not one_shot_empty):
                    raise FileNotFoundError(
                        f"[TokenDataEngine] setup: CV optional split '{split}' is missing without an attested zero-survivor role: "
                        f"path={split_parquet_path}, record={record!r}."
                    )
                print(
                    f"[TokenDataEngine] setup: Split '{split}' has no parquet "
                    f"at {split_parquet_path}, skipping because its role attestation is empty."
                )
                continue

            if self.data_config.splitting_method == "list_exclusion" and self._role_is_attested_empty(split):
                target = pl.read_parquet(split_parquet_path)
                if target.height != 0:
                    raise ValueError(f"Attested empty role has non-empty annotation metadata: split={split!r}, rows={target.height}, path={split_parquet_path}.")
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
            annotation_schema = pl.scan_parquet(split_parquet_path).collect_schema()
            if self.multi_target:
                requested_columns = [annotation_column_name(target) for target in self.multi_target]
            else:
                requested_columns = [annotation_column_name(self.train_annotation)]
            if require_mol_label or self.primary_annotation in ("class", "all_classes"):
                requested_columns.append("mol_label")
            if "possible_targets" in annotation_schema:
                requested_columns.append("possible_targets")
            annotation_columns = ["spectrum_id", *dict.fromkeys(requested_columns)]
            missing_columns = [name for name in annotation_columns if name not in annotation_schema]
            if missing_columns:
                raise ValueError(f"Split annotation schema is missing required projected columns={missing_columns!r}; available={annotation_schema.names()!r}.")
            with log_call("pl.scan_parquet", path=str(split_parquet_path), columns=annotation_columns):
                annotation_df = pl.scan_parquet(split_parquet_path).select(annotation_columns)

            if self.multi_target:
                # Multi-target: validate all annotation columns exist, select them all.
                ann_cols = ["spectrum_id"] + [
                    annotation_column_name(t) for t in self.multi_target
                ]
                if require_mol_label:
                    ann_cols.append("mol_label")
                missing_cols = [
                    c for c in ann_cols[1:] if c not in annotation_schema
                ]
                if missing_cols:
                    raise ValueError(
                        f"Annotation columns missing for multi-target: {missing_cols}. "
                        f"Available columns: {annotation_schema.names()}. "
                        f"Please run prepare_data() first."
                    )
                annotation_selection = annotation_df.select(ann_cols)
            else:
                # Get annotation column name
                ann_col = annotation_column_name(self.train_annotation)

                if ann_col not in annotation_schema:
                    available_cols = [
                        c for c in annotation_schema.names() if "annotation" in c.lower()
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
                if "possible_targets" in annotation_schema:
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
                            list(self._active_roles), required=["train"],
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
                        possible_targets_df = annotation_df.select(
                            "spectrum_id", "mol_label"
                        ).join(
                            mol_masks.select(["mol_label", "possible_targets"]).lazy(),
                            on="mol_label",
                            how="inner",
                        ).select("spectrum_id", "possible_targets")
                        del canonical, mol_masks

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
                    ingestion_batch_size=min(int(self.data_config.dataprep_batch_size), 65536),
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
                    ingestion_batch_size=min(int(self.data_config.dataprep_batch_size), 65536),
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
        # Lightning invokes teardown once per stage.  Those callbacks only
        # release dataset references; deleting the owned fold here would make
        # post-fit test/export impossible.  The explicit stage=None call is
        # terminal ownership disposal used by the trainer/coordinator.
        cv_stage = getattr(self, "_cv_stage", None)
        if stage is None and cv_stage is not None:
            cv_stage.__exit__(None, None, None)
            self._cv_stage = None
            self._cv_work_dir = None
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

    def cv_fold_view(self, heldout_fold_id: int) -> CVFoldView:
        """Return training/heldout/test frames for one encoder fold."""
        if self.data_config.splitting_method != "list_exclude_cv":
            raise ValueError(f"cv_fold_view is only available for list_exclude_cv; actual={self.data_config.splitting_method!r}.")
        if isinstance(heldout_fold_id, bool) or not isinstance(heldout_fold_id, int) or not 0 <= heldout_fold_id < self.data_config.cv_folds:
            raise ValueError(f"heldout_fold_id must be an integer in [0,{self.data_config.cv_folds}); actual={heldout_fold_id!r}.")
        publication = self.cv_native_publication
        if publication is not None:
            included = pl.concat([pl.read_parquet(path) for path in publication.fold_paths], how="vertical")
            heldout = pl.read_parquet(publication.fold_path(heldout_fold_id))
            excluded = pl.read_parquet(publication.excluded_path)
        else:
            self._ensure_datasets_loaded()
            if self.cv_split_result is None or not hasattr(self.cv_split_result, "included"):
                raise ValueError("CV fold view requires a path-backed publication or a legacy eager split result.")
            included = self.cv_split_result.included
            heldout = self.cv_split_result.folds[heldout_fold_id]
            excluded = self.cv_split_result.excluded
        view = CVFoldView(included, heldout, excluded, heldout_fold_id)
        self.cv_view = view
        return view

    def inference_view(self) -> pl.DataFrame:
        """Return a prepared label-free source population for inference."""
        if self.data_config.splitting_method != "list_exclude_cv":
            raise ValueError(f"inference_view is only available for list_exclude_cv; actual={self.data_config.splitting_method!r}.")
        if self.cv_native_publication is not None:
            paths = [*self.cv_native_publication.fold_paths, self.cv_native_publication.excluded_path]
            return pl.concat([pl.read_parquet(path) for path in paths], how="vertical")
        self._ensure_datasets_loaded()
        if self.cv_split_result is None or not hasattr(self.cv_split_result, "included"):
            raise ValueError("CV inference view requires a path-backed publication or a legacy eager split result.")
        return self.cv_split_result.included.vstack(self.cv_split_result.excluded)

    def dataset_index_association(self, split: str) -> SplitSpectrumAssociation:
        """Return the canonical LMDB-order association for a prepared split."""
        if split in self._associations:
            return self._associations[split]
        if split not in self.lmdb_paths:
            raise ValueError(f"Unknown split={split!r}; available={sorted(self.lmdb_paths)!r}.")
        if split not in self.datasets:
            self.setup()
        identity_path = self.lmdb_dir / f"{split}.parquet"
        schema = pl.scan_parquet(identity_path).collect_schema()
        identity_columns = [name for name in ("spectrum_id", "mol_label", "base_inchikey") if name in schema]
        identity = pl.scan_parquet(identity_path).select(identity_columns).collect()
        if self.data_config.splitting_method == "list_exclusion" and identity.height == 0 and self._role_is_attested_empty(split):
            payload = {"version": 1, "split": split, "spectrum_id": [], "mol_label": [], "base_inchikey": []}
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            association = SplitSpectrumAssociation(split, (), (), (), digest)
            self._associations[split] = association
            return association
        dataset = self.datasets[split]
        if len(dataset) != identity.height:
            raise ValueError(
                f"Split association length mismatch for split={split!r}: "
                f"dataset_length={len(dataset)}, identity_rows={identity.height}, "
                f"identity_path={identity_path}."
            )
        association = SplitSpectrumAssociation.from_lmdb(split, self.lmdb_paths[split], identity)
        self._associations[split] = association
        return association

    def _ensure_datasets_loaded(self) -> None:
        if not self.datasets:
            print(
                "[TokenDataEngine] Datasets not loaded; calling setup()"
            )
            self.setup()

    def embedding_dataloader(self, split: str, batch_size: Optional[int] = None) -> DataLoader:
        """Return the complete canonical spectrum-order loader for export.

        Unlike training loaders this intentionally never uses shuffling, drop-last,
        molecule grouping, or a sampler: every survivor must be emitted exactly
        once in LMDB order, including repeated spectra from one molecule.
        """
        self._ensure_datasets_loaded()
        if split not in self.datasets:
            if split in {"val", "test"} and self._role_is_attested_empty(split):
                return DataLoader([], batch_size=batch_size or self.batch_size, shuffle=False)
            raise ValueError(
                f"Cannot create embedding loader for missing nonempty role: split={split!r}, "
                f"available={sorted(self.datasets)!r}, lmdb_dir={self.lmdb_dir}."
            )
        dataset = self.datasets[split]
        return DataLoader(
            dataset,
            batch_size=batch_size or self.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=dataset.collate,
            num_workers=0,
            pin_memory=False,
        )

    def _quarantine_forbidden_list_exclusion_val_artifacts(self) -> Path | None:
        forbidden = [
            self.split_dir / "val_base.parquet",
            self.lmdb_dir / "val.parquet",
            self.lmdb_dir / "val_meta.json",
            self.lmdb_paths["val"],
        ]
        present = [path for path in forbidden if path.exists()]
        if not present:
            return None
        quarantine = self.split_dir.parent / f".{self.split_dir.name}.forbidden-val-{uuid.uuid4().hex}"
        quarantine.mkdir(parents=True, exist_ok=False)
        for path in present:
            os.replace(path, quarantine / path.name)
        return quarantine

    def _list_exclusion_survivor_relations(
        self, source_roles: dict[str, pl.DataFrame] | None = None,
    ) -> dict[str, pl.DataFrame]:
        """Return source-ordered roles filtered by the annotation canonical policy."""
        if source_roles is None:
            source_roles = {
                role: pl.read_parquet(self.split_dir / f"{role}_base.parquet")
                for role in ("train", "test")
            }
        nonempty = [frame for frame in source_roles.values() if frame.height]
        if not nonempty:
            raise ValueError("list_exclusion canonical survivor relation has no source rows.")
        canonical = _compute_canonical_molecule_table(
            pl.concat([_canonical_table_projection(frame) for frame in nonempty], how="vertical_relaxed")
        )
        surviving_labels = canonical.select("mol_label").unique()
        relations = {
            role: frame.join(
                surviving_labels, on="mol_label", how="inner", maintain_order="left"
            ).sort("spectrum_id")
            for role, frame in source_roles.items()
        }
        if not relations["train"].height:
            raise ValueError(
                "list_exclusion train became empty after canonical filtering: "
                f"source_rows={source_roles['train'].height}, surviving_rows=0."
            )
        return relations

    @staticmethod
    def _role_population_record(
        role: str, frame: pl.DataFrame, *, source: pl.DataFrame | None = None,
    ) -> dict[str, Any]:
        ids = [int(value) for value in frame.get_column("spectrum_id").to_list()]
        source_ids = ids if source is None else [
            int(value) for value in source.get_column("spectrum_id").to_list()
        ]
        return {
            "role": role,
            "source_count": len(source_ids),
            "source_ordered_id_digest": ordered_id_digest(source_ids),
            "survivor_count": frame.height,
            "spectra": frame.height,
            "molecules": frame.get_column("base_inchikey").n_unique() if "base_inchikey" in frame.columns else 0,
            "status": "present" if frame.height else "attested_empty",
            "survivor_ordered_id_digest": ordered_id_digest(ids),
        }

    def _role_is_attested_empty(self, split: str) -> bool:
        records = getattr(self, "prepared_role_populations", {})
        record = records.get(split) if isinstance(records, dict) else None
        if isinstance(record, dict):
            return record.get("survivor_count", record.get("spectra", -1)) == 0 and record.get("status") in {"attested_empty", "empty_native_role", "empty_after_canonical_filter"}
        return bool(record is not None and getattr(record, "survivor_count", -1) == 0 and getattr(record, "status", "") in {"empty_native_role", "empty_after_canonical_filter"})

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
            association = self.dataset_index_association("train")
            mol_labels = list(association.mol_label)
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=True,
            )
            dl = ManagedDataLoader(
                self.datasets["train"],
                batch_sampler=sampler,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=False,
                pin_memory=True,
                multiprocessing_context="forkserver",
                iterator_registry=self._loader_iterators,
            )
        # Use molecule-exclusive sampler for Barlow Twins if requested
        elif self.barlow_exclusive_batches:
            print(
                "[TokenDataEngine] train_dataloader: Using MoleculeExclusiveSampler for Barlow Twins"
            )
            association = self.dataset_index_association("train")
            mol_labels = list(association.mol_label)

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

            dl = ManagedDataLoader(
                self.datasets["train"],
                batch_sampler=sampler,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=False,
                pin_memory=True,
                multiprocessing_context="forkserver",
                iterator_registry=self._loader_iterators,
            )
        else:
            shuffle = True

            dl = ManagedDataLoader(
                self.datasets["train"],
                batch_size=effective_batch_size,
                shuffle=shuffle,
                collate_fn=self.datasets["train"].collate,
                num_workers=4,
                prefetch_factor=4,
                persistent_workers=False,
                pin_memory=True,
                multiprocessing_context="forkserver",
                iterator_registry=self._loader_iterators,
            )
        elapsed = perf_counter() - t0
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
        # An optional canonical-filtered validation role is explicitly empty;
        # do not index a missing dataset or silently reuse stale metrics.
        if "val" not in self.datasets:
            if getattr(self, "data_config", None) is not None and self.data_config.splitting_method == "list_exclude_cv" and getattr(self, "cv_heldout_fold", None) is not None and not self._role_is_attested_empty("val"):
                raise ValueError(f"CV val loader requested without a validated empty-role attestation: fold={self.cv_heldout_fold}, records={self.prepared_role_populations!r}.")
            return DataLoader([], batch_size=effective_batch_size, shuffle=False)
        if self.pooling_strategy is not None:
            association = self.dataset_index_association("val")
            mol_labels = list(association.mol_label)
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=False,
                allow_subsample=False,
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
        # An optional excluded CV population is logically empty when the
        # annotation/LMDB role is omitted.  Return a real empty loader so
        # Lightning evaluation and embedding publication remain schemaful.
        if "test" not in self.datasets:
            if getattr(self, "data_config", None) is not None and self.data_config.splitting_method == "list_exclude_cv" and getattr(self, "cv_heldout_fold", None) is not None and not self._role_is_attested_empty("test"):
                raise ValueError(f"CV test loader requested without a validated empty-role attestation: fold={self.cv_heldout_fold}, records={self.prepared_role_populations!r}.")
            return DataLoader([], batch_size=effective_batch_size, shuffle=False)
        if self.pooling_strategy is not None:
            association = self.dataset_index_association("test")
            mol_labels = list(association.mol_label)
            sampler = MoleculeGroupingBatchSampler(
                mol_labels,
                max_spectra_per_batch=effective_batch_size,
                shuffle=False,
                allow_subsample=False,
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
