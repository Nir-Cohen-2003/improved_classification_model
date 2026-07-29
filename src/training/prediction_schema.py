"""
Prediction identity mapping utilities for analysis outputs.

Provides the shared ``join_base_inchikey`` mapping used by analysis tools.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import polars as pl

logger = logging.getLogger(__name__)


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
