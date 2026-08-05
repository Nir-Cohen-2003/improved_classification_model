"""
Prediction identity mapping utilities for analysis outputs.

Provides the shared ``join_base_inchikey`` mapping used by analysis tools.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import polars as pl

logger = logging.getLogger(__name__)


def reduce_molecule_prediction_rows(
    frame: pl.DataFrame,
    *,
    molecule_column: str,
    source_is_molecule_level: bool,
    threshold: float,
) -> pl.DataFrame:
    """Reduce normalized prediction rows to one row per molecule/class.

    ``frame`` must contain one row per source prediction with the columns
    ``split``, ``molecule_column``, ``class``, ``score``, ``label`` and
    ``valid``.  Spectrum-level scores are averaged before thresholding;
    already molecule-level rows are checked for uniqueness so they cannot be
    accidentally pooled a second time.
    """
    required = {"split", molecule_column, "class", "score", "label", "valid"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(
            f"Prediction reducer requires columns={sorted(required)!r}; "
            f"missing={missing!r}, available={frame.columns!r}."
        )
    if frame.is_empty():
        raise ValueError("Prediction reducer cannot reduce an empty prediction frame.")
    null_keys = frame.filter(pl.col(molecule_column).is_null())
    if not null_keys.is_empty():
        raise ValueError(
            f"Prediction reducer found null molecule IDs in column={molecule_column!r}; "
            f"count={null_keys.height}, sample={null_keys.head(3).to_dicts()!r}."
        )
    null_metadata = frame.filter(pl.col("label").is_null() | pl.col("valid").is_null())
    if not null_metadata.is_empty():
        raise ValueError(
            "Prediction reducer found null labels or valid masks; "
            f"count={null_metadata.height}, sample={null_metadata.head(5).to_dicts()!r}."
        )

    grouped = frame.group_by(["split", molecule_column, "class"], maintain_order=True)
    consistency = grouped.agg(
        pl.len().alias("row_count"),
        pl.col("label").n_unique().alias("label_count"),
        pl.col("valid").n_unique().alias("valid_count"),
    )
    inconsistent = consistency.filter(
        (pl.col("label_count") != 1) | (pl.col("valid_count") != 1)
    )
    if not inconsistent.is_empty():
        offending_rows = frame.join(
            inconsistent.select(["split", molecule_column, "class"]),
            on=["split", molecule_column, "class"],
            how="inner",
        ).head(10).to_dicts()
        raise ValueError(
            "Prediction reducer found divergent labels or valid masks; "
            f"sample_groups={inconsistent.head(5).to_dicts()!r}, "
            f"sample_rows={offending_rows!r}."
        )
    if source_is_molecule_level:
        duplicates = consistency.filter(pl.col("row_count") != 1)
        if not duplicates.is_empty():
            offending_rows = frame.join(
                duplicates.select(["split", molecule_column, "class"]),
                on=["split", molecule_column, "class"],
                how="inner",
            ).head(10).to_dicts()
            raise ValueError(
                "Prediction reducer received duplicate already-molecule-level rows; "
                f"these rows must not be re-pooled: sample_groups={duplicates.head(5).to_dicts()!r}, "
                f"sample_rows={offending_rows!r}."
            )

    if source_is_molecule_level:
        reduced = frame.select(
            ["split", molecule_column, "class", "score", "label", "valid"]
        )
    else:
        reduced = grouped.agg(
            pl.col("score").mean().alias("score"),
            pl.col("label").first().alias("label"),
            pl.col("valid").first().alias("valid"),
        )
    return reduced.select(
        ["split", molecule_column, "class", "score", "label", "valid"]
    ).with_columns(
        pl.col("score").cast(pl.Float64),
        pl.col("label").cast(pl.Int64),
        pl.col("valid").cast(pl.Boolean),
        (pl.col("score") >= float(threshold)).cast(pl.Boolean).alias("prediction"),
    )


def join_base_inchikey(
    long_predictions: pl.DataFrame,
    annotation_parquet_path: Union[str, Path],
) -> pl.DataFrame:
    """Join ``base_inchikey`` from annotation files onto long-format predictions.

    **Critical finding from the explorer** (see ``explore-data-embeddings.md``):
    ``base_inchikey`` is **not** present in split annotation parquets — it
    has been replaced by ``mol_label`` (a stable integer ``UInt32`` assigned
    1:1 per unique ``base_inchikey``).  To recover ``base_inchikey`` this
    function:

    1. Checks whether the annotation file already has ``base_inchikey``
       (raw spectral library parquet or base-split parquet).
    2. Otherwise reads the ``mol_label`` → ``base_inchikey`` mapping from
       the corresponding ``_base.parquet`` file (sibling of the annotation
       parquet).
    3. Joins the mapping via ``mol_label`` (or via ``spectrum_id`` →
       ``mol_label`` → ``base_inchikey`` when the predictions table lacks
       ``mol_label``).

    Args:
        long_predictions: Prediction DataFrame containing ``spectrum_id``
            or ``mol_label``.
        annotation_parquet_path: Path to a split annotation parquet
            (e.g. ``{lmdb_dir}/train.parquet``), a base-split parquet
            (``{split_dir}/train_base.parquet``), or the raw spectral
            library parquet.

    Returns:
        ``long_predictions`` with a ``base_inchikey`` (Utf8) column added.

    Raises:
        ValueError: If ``base_inchikey`` cannot be recovered from any
            source available.
    """
    annotation_parquet_path = Path(annotation_parquet_path)
    if not annotation_parquet_path.exists():
        raise FileNotFoundError(
            f"Annotation / base parquet not found: '{annotation_parquet_path}'"
        )

    ann = pl.read_parquet(annotation_parquet_path)
    ann_available = set(ann.columns)

    # ---- Case 1: base_inchikey is available directly ----------------------
    if "base_inchikey" in ann_available:
        join_on = _resolve_join_column(ann_available, long_predictions.columns)
        if join_on is None:
            raise ValueError(
                f"Annotation file '{annotation_parquet_path}' has "
                f"'base_inchikey' but no shared join column with the "
                f"predictions table.\n"
                f"Annotation columns: {sorted(ann_available)}\n"
                f"Predictions columns: {sorted(long_predictions.columns)}"
            )
        return long_predictions.join(
            ann.select(join_on, "base_inchikey").unique(subset=[join_on]),
            on=join_on,
            how="left",
        )

    # ---- Case 2: only mol_label — recover via base split ------------------
    if "mol_label" in ann_available:
        base_path = _infer_base_parquet_path(annotation_parquet_path)
        if base_path is None or not base_path.exists():
            raise ValueError(
                f"Cannot recover 'base_inchikey'.  Annotation file "
                f"'{annotation_parquet_path}' has 'mol_label' but not "
                f"'base_inchikey', and the corresponding base split "
                f"parquet was not found at expected location:\n"
                f"  {base_path}\n\n"
                f"Provide the raw spectral library parquet path "
                f"(containing 'base_inchikey') or the base split parquet "
                f"directly."
            )

        base_df = pl.read_parquet(base_path)
        if "base_inchikey" not in base_df.columns or "mol_label" not in base_df.columns:
            raise ValueError(
                f"Base split parquet '{base_path}' is missing required columns.  "
                f"Expected 'mol_label' and 'base_inchikey'.  "
                f"Available columns: {sorted(base_df.columns)}"
            )

        # Unique mol_label -> base_inchikey mapping
        mol_to_inchikey = base_df.select("mol_label", "base_inchikey").unique()

        if "mol_label" in long_predictions.columns:
            # Direct join via mol_label
            return long_predictions.join(
                mol_to_inchikey, on="mol_label", how="left"
            )
        else:
            # Join via spectrum_id -> mol_label (from annotation), then
            # mol_label -> base_inchikey
            spectrum_to_mol = ann.select("spectrum_id", "mol_label").unique()
            result = long_predictions.join(spectrum_to_mol, on="spectrum_id", how="left")
            n_missing_mol = result.filter(pl.col("mol_label").is_null()).height
            if n_missing_mol > 0:
                logger.warning(
                    "%d rows in long_predictions have no matching spectrum_id "
                    "in the annotation file; their base_inchikey will be null.",
                    n_missing_mol,
                )
            return result.join(mol_to_inchikey, on="mol_label", how="left")

    # ---- Case 3: neither key ----------------------------------------------
    raise ValueError(
        f"Annotation file '{annotation_parquet_path}' has neither "
        f"'base_inchikey' nor 'mol_label' column.  "
        f"Available columns: {sorted(ann_available)}\n\n"
        f"Provide one of:\n"
        f"  - The raw spectral library parquet (has 'base_inchikey')\n"
        f"  - A base split parquet (*_base.parquet) with both "
        f"'mol_label' and 'base_inchikey'\n"
        f"  - A processed annotation parquet that still carries "
        f"'base_inchikey'"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_join_column(
    ann_columns: set,
    pred_columns: set,
) -> Optional[str]:
    """Return the best join column name shared between two column sets."""
    for candidate in ("spectrum_id", "mol_label"):
        if candidate in ann_columns and candidate in pred_columns:
            return candidate
    return None


def _infer_base_parquet_path(
    annotation_parquet_path: Path,
) -> Optional[Path]:
    """Derive the base-split parquet path sibling to an annotation parquet.

    If ``annotation_parquet_path`` is ``{dir}/train.parquet``, returns
    ``{dir}/train_base.parquet``.
    If the stem already ends with ``_base``, returns ``None`` (the file
    *is* the base split).
    """
    stem = annotation_parquet_path.stem  # e.g. "train" or "train_base"
    if stem.endswith("_base"):
        return None
    return annotation_parquet_path.parent / f"{stem}_base.parquet"
