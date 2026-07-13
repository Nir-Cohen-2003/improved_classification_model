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
    build_full_tokens,
    compute_featurizer_meta_tokens,
    compute_split_metadata,
    split_tokens_to_lmdb,
)
from .logging_utils import log_call, log_function
from parallel_rdkit.mol import sanitize_smiles_parallel

from .mol_annotation import (
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
    compute_class_stats,
    is_all_classes_polars,
)
from .run_dir_manager import select_or_create_run_dir
from .target_generation import (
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

        targets_str = self.multi_target if self.multi_target else self.train_annotation
        print(
            f"[TokenDataEngine] __init__ completed — split_column={self.split_column}, "
            f"batch_size={self.batch_size}, lmdb_dir={self.lmdb_dir}, "
            f"targets={targets_str}"
        )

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
            validation_annotation = (
                self.multi_target[0] if self.multi_target else self.train_annotation
            )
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

        if all_valid:
            needs_bounds = self.train_annotation in ("class", "all_classes")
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

                if not missing_annotations:
                    # Ensure class_stats.json exists even when skipping full
                    # regeneration (e.g. the cached JSON was deleted externally).
                    stats_path = self.graph_dir / "class_stats.json"
                    if not stats_path.exists():
                        base_dataset_path = self.graph_dir / "base_dataset.parquet"
                        if base_dataset_path.exists():
                            with log_call("pl.read_parquet", path=str(base_dataset_path)):
                                base_df = pl.read_parquet(base_dataset_path)
                            compute_class_stats(base_df, self.graph_dir)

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
                    print(
                        f"[TokenDataEngine] prepare_data: Wrote featurizer metadata to {featurizer_meta_path}"
                    )
                if needs_bounds and not bounds_path.exists():
                    print(
                        "[TokenDataEngine] prepare_data: Regenerating bounds metadata..."
                    )
                    train_path = self.lmdb_dir / "train.parquet"
                    with log_call("pl.read_parquet", path=str(train_path)):
                        train_df = pl.read_parquet(train_path)
                    bounds = calculate_and_save_bounds(
                        train_df,
                        self.train_annotation,
                        self.data_config,
                        bounds_path,
                    )
                    self.bounds = bounds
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

        # Compute & cache per-class spectra/molecule stats (idempotent).
        compute_class_stats(df, self.graph_dir)

        # Determine all required annotations (data_config might have annotations_to_generate)
        if self.multi_target:
            required_annotations = list(self.multi_target)
        else:
            required_annotations = (
                self.data_config.annotations_to_generate or [self.train_annotation]
            )
            if self.train_annotation not in required_annotations:
                required_annotations.append(self.train_annotation)

        # Load splits: prefer checkpoint, then existing target parquet, then base.
        # Checkpoints preserve all base columns + annotations computed so far,
        # allowing crash recovery without recomputing from scratch.
        print("[TokenDataEngine] prepare_data: Loading splits...")
        splits: dict[str, Optional[pl.DataFrame]] = {}
        for split_name in ["train", "val", "test"]:
            checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
            target_path = self.lmdb_dir / f"{split_name}.parquet"
            base_path = self.split_dir / f"{split_name}_base.parquet"

            if checkpoint_path.exists():
                with log_call("pl.read_parquet", path=str(checkpoint_path)):
                    splits[split_name] = pl.read_parquet(checkpoint_path)
                print(
                    f"[TokenDataEngine] prepare_data: Loaded checkpoint for {split_name} "
                    f"({splits[split_name].height} rows, columns={splits[split_name].columns})"
                )
            elif target_path.exists():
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
                    splits[split_name] = pl.read_parquet(base_path)
                print(
                    f"[TokenDataEngine] prepare_data: Loaded base split for {split_name} "
                    f"({splits[split_name].height} rows)"
                )
            else:
                splits[split_name] = None

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        print(
            f"[TokenDataEngine] prepare_data: Generating annotations: {required_annotations}"
        )

        # Build per-split unique-molecule DataFrames for deduplicated annotation.
        # mol_label uniquely identifies a molecule (1:1 with base_inchikey, assigned
        # in _prepare_base_tokens via _make_mol_label_from_base_inchikey). Annotations
        # are per-molecule, so we compute each once on the deduplicated frame and join
        # the result back to all spectrum rows. Dedup key is mol_label ONLY (not
        # mol_label+smiles): two SMILES variants of the same molecule must collapse to
        # one row, otherwise the join-back would explode the row count.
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
            umol = split_df.unique(
                subset=["mol_label"], maintain_order=True
            )
            unique_mols[split_name] = umol
            print(
                f"[TokenDataEngine] prepare_data: Deduplicated {split_name} for "
                f"annotation: {split_df.height} spectra -> "
                f"{umol.height} unique molecules."
            )

        for ann in required_annotations:
            ann_col = annotation_column_name(ann)
            needs_computation = False
            for split_name, split_df in splits.items():
                if split_df is None:
                    continue
                umol = unique_mols[split_name]
                assert umol is not None  # invariant: umol non-None iff split_df non-None (by construction above)
                if ann_col not in umol.columns:
                    needs_computation = True
                    print(
                        f"[TokenDataEngine] prepare_data: Computing '{ann}' for {split_name} "
                        f"on {umol.height} unique molecules (deduplicated from "
                        f"{split_df.height} spectra)..."
                    )
                    umol = add_annotation(umol, ann, self.data_config)
                    unique_mols[split_name] = umol
                    # Broadcast the per-molecule annotation back to every spectrum row.
                    # Select ONLY [mol_label, ann_col] so per-spectrum columns
                    # (notably possible_targets, added later) are never overwritten.
                    # __join_row_order guarantees split_df row order is preserved
                    # across the join regardless of Polars join ordering guarantees.
                    splits[split_name] = (
                        split_df.with_row_index("__join_row_order")
                        .join(
                            umol.select(["mol_label", ann_col]),
                            on="mol_label",
                            how="left",
                        )
                        .sort("__join_row_order")
                        .drop("__join_row_order")
                    )
                else:
                    # ann_col present in umol => present in split_df too (umol is built
                    # from split_df and columns are only ever added to both together).
                    print(
                        f"[TokenDataEngine] prepare_data: '{ann}' already present in {split_name}, skipping."
                    )

            if needs_computation:
                # Save checkpoint after each annotation so crashes don't lose progress
                for split_name, split_df in splits.items():
                    if split_df is not None:
                        checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
                        with log_call(
                            "df.write_parquet",
                            path=str(checkpoint_path),
                            shape=(split_df.height, split_df.width),
                        ):
                            split_df.write_parquet(checkpoint_path)
                print(
                    f"[TokenDataEngine] prepare_data: Checkpoint saved after '{ann}'."
                )

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # Compute bounds on TRAIN split only (if required)
        if self.train_annotation in ("class", "all_classes"):
            if train_df is not None:
                bounds = calculate_and_save_bounds(
                    train_df,
                    self.train_annotation,
                    self.data_config,
                    bounds_path,
                )
                self.bounds = bounds
            else:
                self.bounds = {}
                bounds = {}

            for split_name, split_df in splits.items():
                if split_df is not None:
                    splits[split_name] = restrict_negatives_to_positive_bounds(
                        split_df, self.train_annotation, bounds
                    )
            print(
                f"[TokenDataEngine] prepare_data: Applied bounds mask to splits."
            )
        else:
            bounds_skip_reason = (
                f"multi_target={self.multi_target}"
                if self.multi_target
                else f"train_annotation='{self.train_annotation}'"
            )
            print(
                f"[TokenDataEngine] prepare_data: {bounds_skip_reason}, skipping bounds filtering."
            )
            self.bounds = {}

        # Update references after mask
        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # --- classes.json: per-class per-split spectra/molecule/negatives_in_bounds stats ---
        if self.train_annotation in ("class", "all_classes"):
            classes_json_path = self.lmdb_dir / "classes.json"
            compute_and_save_classes_json(
                splits=splits,
                train_annotation=self.train_annotation,
                target_class=self.data_config.target_class,
                output_path=classes_json_path,
            )

        # Drop large unnecessary columns, keep only spectrum_id, smiles, mol_label,
        # possible_targets, and requested annotations.
        cols_to_keep = ["spectrum_id", "smiles", "mol_label"]
        has_pt = any(
            "possible_targets" in split_df.columns
            for split_df in splits.values()
            if split_df is not None
        )
        if has_pt:
            cols_to_keep.append("possible_targets")
        for ann in required_annotations:
            cols_to_keep.append(annotation_column_name(ann))

        for split_name, split_df in splits.items():
            if split_df is not None:
                splits[split_name] = split_df.select(
                    [c for c in cols_to_keep if c in split_df.columns]
                )

        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]

        # Write target parquets and compute metadata
        for split_name, split_df in [
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ]:
            if split_df is not None:
                split_path = self.lmdb_dir / f"{split_name}.parquet"
                with log_call(
                    "df.write_parquet",
                    path=str(split_path),
                    shape=(split_df.height, split_df.width),
                ):
                    split_df.write_parquet(split_path)
                print(f"[TokenDataEngine] prepare_data: Wrote {split_path}")

                # Compute metadata using the shared helper (re-exported from lmdb_token_ops).
                total = len(split_df)
                if self.multi_target:
                    meta = {"total": total, "is_multilabel": False, "per_target": {}}
                    for target in self.multi_target:
                        if target in EMBEDDING_DIMS:
                            target_meta = {
                                "total": total,
                                "is_multilabel": False,
                                "is_embedding": True,
                                "embedding_dim": EMBEDDING_DIMS[target],
                            }
                        else:
                            target_meta = compute_split_metadata(
                                split_df, target, total
                            )
                        meta["per_target"][target] = target_meta
                else:
                    # Embeddings produce high-dimensional vectors, not
                    # classification labels that ``compute_split_metadata``
                    # expects.  Skip the class-count logic to avoid OOM on
                    # millions of floats materialised as Python objects.
                    if self.train_annotation in EMBEDDING_DIMS:
                        meta = {
                            "total": total,
                            "is_multilabel": False,
                            "is_embedding": True,
                            "embedding_dim": EMBEDDING_DIMS[self.train_annotation],
                        }
                    else:
                        meta = compute_split_metadata(
                            split_df, self.train_annotation, total
                        )

                meta_path = self.lmdb_dir / f"{split_name}_meta.json"
                with open(meta_path, "w") as fh:
                    json.dump(meta, fh)
                print(
                    f"[TokenDataEngine] prepare_data: Wrote metadata for split='{split_name}' to {meta_path}"
                )

        # Clean up checkpoint files after successful completion to save disk space
        for split_name in ["train", "val", "test"]:
            checkpoint_path = self.lmdb_dir / f"{split_name}_annotated.parquet"
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                print(
                    f"[TokenDataEngine] prepare_data: Cleaned up checkpoint {checkpoint_path}"
                )

        elapsed = perf_counter() - t0
        print(f"[TokenDataEngine] prepare_data: END — took {elapsed:.3f}s")
        self._prepare_data_done = True

    # ---------------------------------------------------------------------
    # _prepare_base_tokens
    # ---------------------------------------------------------------------

    def _prepare_base_tokens(self, t0: float) -> pl.DataFrame:
        """Build the base token LMDB and per-split base parquets.

        This is the token-aware analog of the legacy
        ``SpectralLightningDataModule._prepare_base_graphs_if_needed``.
        """
        base_parquet_path = self.graph_dir / "base_dataset.parquet"
        featurizer_meta_path = self.graph_dir / "featurizer_meta.json"
        train_base_path = self.split_dir / "train_base.parquet"
        test_base_path = self.split_dir / "test_base.parquet"

        base_tokens_exist = (
            base_parquet_path.exists()
            and self.full_tokens_path.exists()
            and featurizer_meta_path.exists()
        )
        splits_exist = train_base_path.exists() and test_base_path.exists()

        if base_tokens_exist and splits_exist:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Base tokens and splits already exist. Loading base dataset..."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                return pl.read_parquet(base_parquet_path)

        t_prep = perf_counter()

        if base_tokens_exist and not splits_exist:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Base tokens exist but base splits are missing. Computing splits..."
            )
            with log_call("pl.read_parquet", path=str(base_parquet_path)):
                df = pl.read_parquet(base_parquet_path)

            # Compute universal_all_classes if not present
            if "universal_all_classes" not in df.columns:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: Computing universal class annotations for stratification."
                )
                df = df.with_columns(
                    is_all_classes_polars(df["smiles"]).alias("universal_all_classes")
                )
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

            if "mol_label" not in df.columns:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: generating mol_label from base_inchikey"
                )
                df = _make_mol_label_from_base_inchikey(df)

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

            if "universal_all_classes" not in df.columns:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: Computing universal class annotations for stratification."
                )
                df = df.with_columns(
                    is_all_classes_polars(df["smiles"]).alias("universal_all_classes")
                )
            else:
                print(
                    "[TokenDataEngine] _prepare_base_tokens: Reusing existing universal_all_classes column."
                )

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

            # Build full token LMDB
            print(
                "[TokenDataEngine] _prepare_base_tokens: Building full_tokens.lmdb..."
            )
            with log_call(
                "build_full_tokens",
                n_rows=len(df),
                path=str(self.full_tokens_path),
                dataprep_batch_size=self.data_config.dataprep_batch_size,
            ):
                build_full_tokens(
                    df,
                    self.data_config,
                    self.full_tokens_path,
                    mask_logic=self.mask_logic,
                    dataprep_batch_size=self.data_config.dataprep_batch_size,
                )

        print("[TokenDataEngine] _prepare_base_tokens: Splitting dataset...")
        if self.data_config.existing_split_dir:
            existing_dir = Path(self.data_config.existing_split_dir)
            print(
                f"[TokenDataEngine] _prepare_base_tokens: Using existing splits from {existing_dir}"
            )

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
            train_df, val_df, test_df = split_by_given_column_multilabel_stratified(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )
        elif self.data_config.splitting_method == "mces":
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
            train_df, val_df, test_df = split_by_bitbirch_stratified(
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
            )
        elif self.data_config.splitting_method == "bitbirch_ood":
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
            train_df, val_df, test_df = split_by_given_column_balanced_positives(
                df,
                column=self.split_column,
                test_fraction=self.test_fraction,
                validate_fraction=self.val_fraction,
                positive_column="universal_all_classes",
                random_seed=self.data_config.splitting_seed,
            )

        if not self.data_config.existing_split_dir:
            print("[TokenDataEngine] _prepare_base_tokens: Saving base splits...")
            if train_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "train_base.parquet"),
                    shape=(train_df.height, train_df.width),
                ):
                    train_df.write_parquet(self.split_dir / "train_base.parquet")
            if val_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "val_base.parquet"),
                    shape=(val_df.height, val_df.width),
                ):
                    val_df.write_parquet(self.split_dir / "val_base.parquet")
            if test_df is not None:
                with log_call(
                    "df.write_parquet",
                    path=str(self.split_dir / "test_base.parquet"),
                    shape=(test_df.height, test_df.width),
                ):
                    test_df.write_parquet(self.split_dir / "test_base.parquet")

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
                        pl.col("universal_all_classes").list.get(b_idx) > 0.5
                    )
                    n_test_mol = ood_test_subset.select(self.split_column).unique().height
                    n_test_spec = ood_test_subset.height

                    # --- Count OOD trainval molecules/spectra ---
                    tv_train = train_df.filter(
                        pl.col("universal_all_classes").list.get(a_idx) > 0.5
                    )
                    n_tv_mol = tv_train.select(self.split_column).unique().height
                    n_tv_spec = tv_train.height
                    if val_df is not None:
                        tv_val = val_df.filter(
                            pl.col("universal_all_classes").list.get(a_idx) > 0.5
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
                    ood_test_path = self.split_dir / "ood_test_base.parquet"
                    with log_call(
                        "df.write_parquet",
                        path=str(ood_test_path),
                        shape=(ood_test_df.height, ood_test_df.width),
                    ):
                        ood_test_df.write_parquet(ood_test_path)
                    print(f"[TokenDataEngine] Saved OOD test base to {ood_test_path} "
                          f"({ood_test_df.height} spectra)")
        else:
            print(
                "[TokenDataEngine] _prepare_base_tokens: Using existing split, skipping base split save."
            )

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
                        self.train_annotation,
                        self.lmdb_dir,
                        save_meta=False,
                        sid_to_idx=sid_to_idx,
                    )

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
            print(
                f"[TokenDataEngine] setup: Loading LMDB dataset for split='{split}' from {self.lmdb_paths[split]}"
            )
            base_dataset = LMDBTokenDataset(self.lmdb_paths[split], self.data_config)

            # Load annotation dataframe for this split
            split_parquet_path = self.lmdb_dir / f"{split}.parquet"
            if not split_parquet_path.exists():
                raise FileNotFoundError(
                    f"Split parquet not found: {split_parquet_path}. "
                    "Run prepare_data() first."
                )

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

            # Load possible_targets if available for this split
            possible_targets_df = None
            if self.train_annotation in ("class", "all_classes"):
                if "possible_targets" in annotation_df.columns:
                    possible_targets_df = annotation_df.select(
                        ["spectrum_id", "possible_targets"]
                    )
                else:
                    # Compute possible_targets from bounds if available
                    bounds_path = self.lmdb_dir / "bounds_meta.json"
                    if bounds_path.exists():
                        with open(bounds_path, "r") as fh:
                            bounds = json.load(fh)
                        annotation_df = restrict_negatives_to_positive_bounds(
                            annotation_df, self.train_annotation, bounds
                        )
                        if "possible_targets" in annotation_df.columns:
                            possible_targets_df = annotation_df.select(
                                ["spectrum_id", "possible_targets"]
                            )

            # Create annotated dataset that injects y (+ possible_targets) at collate time.
            if self.multi_target:
                dataset = AnnotatedLMDBTokenDataset(
                    lmdb_dataset=base_dataset,
                    annotation_df=annotation_selection,
                    annotation_type=self.train_annotation,
                    annotation_types=self.multi_target,
                    possible_targets_df=possible_targets_df,
                    target_classes=self.target_classes,
                    flat_classes=FLAT_CLASSES
                    if self.train_annotation == "all_classes"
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
        if self.train_annotation in ("class", "all_classes"):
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
