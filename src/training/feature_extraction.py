"""
Feature engineering for tabular ensemble models (Stage C).

This module provides functions to extract raw metadata features from annotation
parquet files and combine them with encoder embeddings into feature matrices
suitable for tabular classifiers (TabPFN, TabICL, TabFM, XGBoost, RF, etc.).

Functions
---------
load_mlp_predictions_long
    Thin wrapper around ``load_and_transform_all_splits`` from
    ``src.training.prediction_schema``.
extract_raw_metadata
    Extract raw metadata columns from an annotation parquet aligned to sample
    IDs (spectrum_ids or mol_labels).
compute_ion_mode_metadata
    Compute one-hot ion-mode features (ion_mode_P, ion_mode_N) from the
    ``ion_mode`` string column.
build_tabular_feature_matrix
    Main orchestrator: combine encoder embeddings with raw and derived metadata
    into a single feature matrix per split.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import polars as pl

from src.configs.definitions import EnsembleFeatureConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known derived columns — computed during tokenization, NOT stored in
# annotation parquets.  They are handled by dedicated helpers.
# ---------------------------------------------------------------------------
_KNOWN_DERIVED_COLUMNS: frozenset[str] = frozenset(
    {"ion_mode_P", "ion_mode_N", "has_energy"}
)


# ===========================================================================
# 1.  MLP prediction loader  (thin wrapper)
# ===========================================================================


def load_mlp_predictions_long(
    predictions_dir: Union[str, Path],
    class_names: List[str],
    annotation_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pl.DataFrame]:
    """Load MLP predictions from all splits into long-format DataFrames.

    Thin convenience wrapper around
    :func:`src.training.prediction_schema.load_and_transform_all_splits`.

    Parameters
    ----------
    predictions_dir:
        Directory containing ``train_predictions.parquet``,
        ``val_predictions.parquet``, and ``test_predictions.parquet``.
    class_names:
        Ordered list of target class names.
    annotation_dir:
        Directory containing split annotation parquets
        (``train.parquet``, ``val.parquet``, ``test.parquet``).
        If ``None``, defaults to ``predictions_dir``.

    Returns
    -------
    dict[str, pl.DataFrame]
        Mapping ``{"train": ..., "val": ..., "test": ...}`` with long-format
        DataFrames (one row per spectrum_id × class).

    Raises
    ------
    FileNotFoundError
        If none of the three prediction files exist.
    """
    from src.training.prediction_schema import load_and_transform_all_splits as _load

    return _load(predictions_dir, class_names, annotation_dir)


# ===========================================================================
# 2.  Raw metadata extraction from annotation parquet
# ===========================================================================


def _resolve_id_column(
    ann_df: pl.DataFrame,
    sample_ids: np.ndarray,
) -> str:
    """Determine which ID column to use for aligning *sample_ids* to the annotation parquet.

    The annotation parquet typically has both ``spectrum_id`` and
    ``mol_label`` columns.  We choose the join column by checking dtype
    compatibility:

    - If ``sample_ids.dtype`` matches the Polars dtype of ``mol_label``,
      we join on ``mol_label``.
    - Otherwise we join on ``spectrum_id`` (which is the default when
      sample_ids are spectrum_ids stored as ``np.int64``).

    Parameters
    ----------
    ann_df:
        Annotation DataFrame read from a split parquet.
    sample_ids:
        1-D array of sample identifiers.

    Returns
    -------
    str
        Column name to use as the join key.

    Raises
    ------
    ValueError
        If neither ``mol_label`` nor ``spectrum_id`` exists in the parquet.
    """
    schema = ann_df.schema
    available_cols = list(schema.keys())

    has_mol_label = "mol_label" in schema
    has_spectrum_id = "spectrum_id" in schema

    if not has_mol_label and not has_spectrum_id:
        raise ValueError(
            f"Cannot determine ID column: annotation parquet has neither "
            f"'mol_label' nor 'spectrum_id'.  "
            f"Available columns: {available_cols}"
        )

    # Normalise to lowercase for comparison: Polars uses "UInt32" while
    # numpy represents the same type as "uint32".
    sample_dtype_str = str(sample_ids.dtype).lower()

    if has_mol_label:
        mol_dtype_str = str(schema["mol_label"]).lower()
        if sample_dtype_str == mol_dtype_str:
            return "mol_label"

    # Default to spectrum_id when available.
    if has_spectrum_id:
        return "spectrum_id"

    # Fallback — only mol_label exists and dtype didn't match.
    return "mol_label"


def extract_raw_metadata(
    annotation_parquet_path: Union[str, Path],
    sample_ids: np.ndarray,
    metadata_columns: Sequence[str],
) -> np.ndarray:
    """Extract raw metadata columns from an annotation parquet.

    The returned array is aligned to *sample_ids* — row *i* of the output
    corresponds to ``sample_ids[i]``.

    .. note::

       Derived columns such as ``ion_mode_P``, ``ion_mode_N``, and
       ``has_energy`` are **not** stored in annotation parquets (they are
       created during tokenization).  Use :func:`compute_ion_mode_metadata`
       for those, or provide a parquet that contains them.

    Parameters
    ----------
    annotation_parquet_path:
        Path to a split annotation parquet (e.g., ``train.parquet`` from
        ``lmdb_splits/``).
    sample_ids:
        1-D array of sample identifiers (``spectrum_id`` or ``mol_label``),
        in the same order as the embedding matrix rows.
    metadata_columns:
        Column names to extract (e.g., ``["precursor_mz",
        "collision_energy_NCE"]``).

    Returns
    -------
    np.ndarray
        Float64 array of shape ``(n_samples, len(metadata_columns))``.

    Raises
    ------
    ValueError
        If any requested column does not exist in the parquet.  The error
        message lists both the missing columns and all available columns.
    ValueError
        If the join produces nulls (sample IDs not found in the parquet).
    """
    annotation_parquet_path = Path(annotation_parquet_path)
    ann_df = pl.read_parquet(annotation_parquet_path)
    available: set[str] = set(ann_df.columns)

    # ------------------------------------------------------------------
    # Validate that all requested columns exist.
    # ------------------------------------------------------------------
    missing: list[str] = [c for c in metadata_columns if c not in available]
    if missing:
        raise ValueError(
            f"Metadata column(s) not found in annotation parquet "
            f"'{annotation_parquet_path}':\n"
            f"  Missing           : {missing}\n"
            f"  Available columns : {sorted(available)}\n\n"
            f"Note: Derived columns {sorted(_KNOWN_DERIVED_COLUMNS)} are "
            f"computed during tokenization and are NOT stored in annotation "
            f"parquets.  Use compute_ion_mode_metadata() for ion_mode_P/"
            f"ion_mode_N, or ensure the columns exist in the parquet "
            f"(e.g., by using the raw spectral library parquet)."
        )

    # ------------------------------------------------------------------
    # Determine the join column based on sample_ids dtype.
    # ------------------------------------------------------------------
    id_col = _resolve_id_column(ann_df, sample_ids)

    # ------------------------------------------------------------------
    # Align the parquet rows to the sample_ids order via a join.
    # ------------------------------------------------------------------
    # Cast sample_ids to match the Polars column's physical type so that
    # the join does not fail on dtype mismatch.
    polars_target_type = ann_df.schema[id_col]

    # Build a small DataFrame with the sample IDs and a row-index position
    # so we can restore the original order after the join.
    sample_df = pl.DataFrame(
        {
            id_col: pl.Series(sample_ids, dtype=polars_target_type),
            "_row_idx": pl.Series(np.arange(0, len(sample_ids), dtype=np.uint32)),
        }
    )

    # Keep only the columns we need from the annotation to minimise memory.
    cols_needed = [id_col] + list(metadata_columns)
    joined = sample_df.join(
        ann_df.select(cols_needed),
        on=id_col,
        how="left",
    )

    # ------------------------------------------------------------------
    # Verify no nulls were introduced (every sample_id must match exactly
    # one row in the parquet).
    # ------------------------------------------------------------------
    first_col = metadata_columns[0]
    null_count = joined.select(pl.col(first_col).is_null().sum()).item()
    if null_count > 0:
        # Count how many sample_ids failed to match.
        matched = joined.filter(pl.col(first_col).is_not_null()).height
        total = len(sample_ids)
        raise ValueError(
            f"Alignment failure for '{annotation_parquet_path}': "
            f"{null_count} of {total} sample IDs did not match any row "
            f"when joining on '{id_col}'.  "
            f"Successfully matched: {matched} / {total}.\n"
            f"  sample_ids dtype   : {sample_ids.dtype}\n"
            f"  join column        : '{id_col}' "
            f"(Polars dtype: {polars_target_type})\n"
            f"  Is pooling enabled? If yes, sample_ids may be mol_labels "
            f"instead of spectrum_ids — ensure the correct ID column is used."
        )

    # ------------------------------------------------------------------
    # Extract, sort by original row index, convert to float64 np.ndarray.
    # ------------------------------------------------------------------
    result = (
        joined.sort("_row_idx")
        .select(list(metadata_columns))
        .to_numpy()
        .astype(np.float64)
    )

    return result  # shape: (n_samples, len(metadata_columns))


# ===========================================================================
# 3.  Derived ion-mode one-hot encoding
# ===========================================================================


def compute_ion_mode_metadata(annotation_df: pl.DataFrame) -> np.ndarray:
    """Compute ``ion_mode_P`` and ``ion_mode_N`` from the ``ion_mode`` column.

    Parameters
    ----------
    annotation_df:
        Annotation DataFrame (must be **pre-aligned** to the desired sample
        order, or contain the same number of rows as the target split).

    Returns
    -------
    np.ndarray
        Float64 array of shape ``(n_rows, 2)`` with columns
        ``[ion_mode_P, ion_mode_N]``.  If the ``ion_mode`` column is
        absent, returns all zeros.
    """
    n = annotation_df.height

    if "ion_mode" not in annotation_df.columns:
        logger.debug(
            "ion_mode column not found — returning zeros for "
            "ion_mode_P / ion_mode_N (shape: (%d, 2)).",
            n,
        )
        return np.zeros((n, 2), dtype=np.float64)

    result = annotation_df.select(
        [
            pl.when(pl.col("ion_mode").str.to_lowercase() == "positive")
            .then(1.0)
            .otherwise(0.0)
            .alias("ion_mode_P"),
            pl.when(pl.col("ion_mode").str.to_lowercase() == "negative")
            .then(1.0)
            .otherwise(0.0)
            .alias("ion_mode_N"),
        ]
    ).to_numpy().astype(np.float64)

    return result  # shape: (n, 2)


# ===========================================================================
# 4.  Main orchestrator
# ===========================================================================


def build_tabular_feature_matrix(
    embedding_dict: Dict[
        str,
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]],
    ],
    annotation_paths: Dict[str, Union[str, Path]],
    feature_config: EnsembleFeatureConfig,
) -> Dict[str, np.ndarray]:
    """Build the combined feature matrix for tabular models.

    Combines encoder embeddings with raw metadata (and optionally MLP logits)
    into a single feature matrix per split, suitable for training tabular
    classifiers (TabPFN, TabICL, XGBoost, etc.).

    Parameters
    ----------
    embedding_dict:
        Dictionary mapping split name to the tuple
        ``(X, y, pt, ids, mol_labels)`` as returned by
        :func:`~src.training.trainer._extract_embeddings_for_classifier`.

        - ``X``      : embedding matrix         ``(n_samples, embed_dim)``
        - ``y``      : labels                   ``(n_samples, n_classes)``
        - ``pt``     : possible_targets         ``(n_samples, n_classes)``
        - ``ids``    : sample identifiers       ``(n_samples,)``
                       (spectrum_ids or mol_labels)
        - ``mol_labels``: molecule-level label  ``(n_samples,)`` or ``None``
    annotation_paths:
        Dictionary mapping split name to the path of the corresponding
        annotation parquet (e.g. ``{"train": "data/lmdb_splits/train.parquet"}``).
    feature_config:
        Feature configuration dataclass.  Controls which feature groups
        are included.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping ``{split_name: X_combined}`` where ``X_combined`` has shape
        ``(n_samples, embed_dim + n_metadata_features)``.

    Raises
    ------
    NotImplementedError
        If ``feature_config.include_mlp_logits`` is ``True`` (Phase 3).
    ValueError
        If any requested metadata column is neither present in the parquet
        nor a known derived column.
    """
    result: Dict[str, np.ndarray] = {}

    for split, (X, y, pt, ids, mol_labels) in embedding_dict.items():
        logger.debug(
            "Building tabular feature matrix for split '%s': "
            "X shape %s, ids len %d",
            split,
            X.shape,
            len(ids),
        )

        if split not in annotation_paths:
            raise ValueError(
                f"Split '{split}' is present in embedding_dict but has no "
                f"corresponding entry in annotation_paths.  "
                f"Available annotation_paths keys: {list(annotation_paths.keys())}"
            )

        ann_path = Path(annotation_paths[split])
        features_list: list[np.ndarray] = [X]

        # ------------------------------------------------------------------
        # Raw metadata + derived columns
        # ------------------------------------------------------------------
        if feature_config.include_raw_metadata and feature_config.metadata_columns:
            ann_df = pl.read_parquet(ann_path)
            available: set[str] = set(ann_df.columns)

            # Separate requested columns into those present in the parquet
            # ("raw") and those that need to be derived.
            raw_cols: list[str] = [
                c for c in feature_config.metadata_columns if c in available
            ]
            requested_derived: list[str] = [
                c for c in feature_config.metadata_columns if c not in available
            ]

            # -- Complain about genuinely missing columns -----------------
            unknown_missing: list[str] = [
                c for c in requested_derived if c not in _KNOWN_DERIVED_COLUMNS
            ]
            if unknown_missing:
                raise ValueError(
                    f"Metadata column(s) for split '{split}' are neither "
                    f"present in the annotation parquet '{ann_path}' nor "
                    f"recognised as derived columns:\n"
                    f"  Unknown / missing : {unknown_missing}\n"
                    f"  Available columns : {sorted(available)}\n"
                    f"  Known derived     : {sorted(_KNOWN_DERIVED_COLUMNS)}\n\n"
                    f"To resolve, either:\n"
                    f"  1. Add these columns to the annotation parquet, or\n"
                    f"  2. Remove them from feature_config.metadata_columns, or\n"
                    f"  3. Extend _KNOWN_DERIVED_COLUMNS (if appropriate)."
                )

            # -- 2a. Raw columns from parquet -----------------------------
            if raw_cols:
                raw_meta = extract_raw_metadata(ann_path, ids, raw_cols)
                features_list.append(raw_meta)
                logger.debug(
                    "  Split '%s': extracted %d raw metadata columns "
                    "(%s)",
                    split,
                    len(raw_cols),
                    raw_cols,
                )

            # -- 2b. Derived columns --------------------------------------
            if requested_derived:
                # Align annotation DataFrame to the sample_ids order so that
                # the derived helpers produce aligned output.
                id_col = _resolve_id_column(ann_df, ids)
                polars_target_type = ann_df.schema[id_col]

                sample_df = pl.DataFrame(
                    {
                        id_col: pl.Series(ids, dtype=polars_target_type),
                        "_row_idx": pl.Series(np.arange(0, len(ids), dtype=np.uint32)),
                    }
                )
                aligned_df = (
                    sample_df.join(ann_df, on=id_col, how="left")
                    .sort("_row_idx")
                )

                # ion_mode derived columns
                if {"ion_mode_P", "ion_mode_N"} & set(requested_derived):
                    ion_mode_feat = compute_ion_mode_metadata(aligned_df)
                    features_list.append(ion_mode_feat)
                    logger.debug(
                        "  Split '%s': computed ion-mode features "
                        "(shape %s)",
                        split,
                        ion_mode_feat.shape,
                    )

                # has_energy
                if "has_energy" in requested_derived:
                    if "collision_energy_NCE" in aligned_df.columns:
                        has_energy_arr = (
                            aligned_df.select(
                                pl.when(
                                    pl.col("collision_energy_NCE").is_not_null()
                                )
                                .then(1.0)
                                .otherwise(0.0)
                            )
                            .to_numpy()
                            .astype(np.float64)
                        )
                    else:
                        has_energy_arr = np.zeros((len(ids), 1), dtype=np.float64)
                        logger.debug(
                            "  Split '%s': 'collision_energy_NCE' not "
                            "available — has_energy defaulted to 0.",
                            split,
                        )
                    features_list.append(has_energy_arr)

        # ------------------------------------------------------------------
        # 3.  MLP logits  (Phase 3 — stub)
        # ------------------------------------------------------------------
        if feature_config.include_mlp_logits:
            raise NotImplementedError(
                "MLP logits integration (include_mlp_logits=True) is "
                "planned for Phase 3 and is not yet implemented."
            )

        # ------------------------------------------------------------------
        # Concatenate all feature groups into a single matrix.
        # ------------------------------------------------------------------
        result[split] = np.concatenate(features_list, axis=1)

        logger.debug(
            "  Split '%s': combined feature matrix shape %s",
            split,
            result[split].shape,
        )

    return result
