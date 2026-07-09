"""
Stage C schema transformation utilities for MLP predictions.

Transforms wide-format MLP predictions parquet files (one row per sample with
per-class columns like target_*, pred_*, prob_*) into long-format DataFrames
(one row per spectrum_id x class) suitable for downstream ensemble/analysis.

Provides:
- unpivot_mlp_predictions:  Wide -> long reshape
- join_base_inchikey:       Recover base_inchikey from annotation or base splits
- load_and_transform_all_splits: Load + transform all three splits at once
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import polars as pl

logger = logging.getLogger(__name__)


def unpivot_mlp_predictions(
    predictions_path: Union[str, Path],
    class_names: List[str],
) -> pl.DataFrame:
    """Transform MLP predictions from wide format to long format.

    The MLP finetune path (GNNLitModule) saves predictions in **wide format**:
    one row per sample with columns ``spectrum_id`` (or ``mol_label`` when
    pooling is enabled), ``target_{class}``, ``pred_{class}``, and
    ``prob_{class}`` for each class.

    This function transforms to **long format**: one row per
    (spectrum_id x class) with columns required for downstream ensemble work.

    Args:
        predictions_path: Path to a predictions parquet file (e.g.,
            ``train_predictions.parquet`` or ``val_predictions.parquet``).
        class_names: Ordered list of target class names.  Used to locate
            the ``prob_{c}``, ``pred_{c}``, and ``target_{c}`` columns.

    Returns:
        A DataFrame with columns:
            - ``spectrum_id`` (Int64)  — sample identifier.
            - ``class`` (Utf8)         — class name.
            - ``mlp_score`` (Float64)  — sigmoid probability from the MLP.
            - ``mlp_pred`` (Int64)     — binary prediction (0/1).
            - ``label`` (Float64)      — ground-truth label (0/1), null if
                                        ``target_{c}`` column is absent.
        If the source parquet contains a ``mol_label`` column (e.g. when
        pooling was enabled), it is included as an additional column in the
        output.

    Raises:
        ValueError: If neither ``spectrum_id`` nor ``mol_label`` is found,
            or if a ``prob_{class}`` column is missing.
    """
    predictions_path = Path(predictions_path)
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: '{predictions_path}'. "
            f"Check that the path is correct."
        )

    df = pl.read_parquet(predictions_path)
    available = set(df.columns)

    # ---- Identify the ID column -------------------------------------------
    if "spectrum_id" in available:
        id_col = "spectrum_id"
    elif "mol_label" in available:
        id_col = "mol_label"
    else:
        raise ValueError(
            f"Predictions file '{predictions_path}' has neither 'spectrum_id' "
            f"nor 'mol_label' column. Available columns: {sorted(available)}"
        )

    # Whether a separate mol_label column (distinct from the ID) should be
    # preserved in the output.  When pooling is on the ID *is* mol_label,
    # so we do not duplicate it.
    has_mol_label = "mol_label" in available and id_col != "mol_label"

    # ---- Unpivot: one frame per class, then stack -------------------------
    frames: List[pl.DataFrame] = []

    for c in class_names:
        prob_col = f"prob_{c}"
        pred_col = f"pred_{c}"
        target_col = f"target_{c}"

        if prob_col not in available:
            raise ValueError(
                f"Missing probability column '{prob_col}' for class '{c}' in "
                f"predictions file '{predictions_path}'. "
                f"Available columns: {sorted(available)}"
            )

        # Collect the columns we need for this class
        cols_to_select = [id_col, prob_col]

        if pred_col in available:
            cols_to_select.append(pred_col)
        if target_col in available:
            cols_to_select.append(target_col)
        if has_mol_label and id_col != "mol_label":
            # Include mol_label as an extra column when it exists separately
            cols_to_select.append("mol_label")

        sub = df.select(*cols_to_select)

        # Rename probability -> mlp_score
        sub = sub.rename({prob_col: "mlp_score"})

        # prediction column
        if pred_col in available:
            sub = sub.rename({pred_col: "mlp_pred"})
        else:
            sub = sub.with_columns(
                (pl.col("mlp_score") >= 0.5).cast(pl.Int64).alias("mlp_pred")
            )

        # target / label column
        if target_col in available:
            sub = sub.rename({target_col: "label"})
        else:
            sub = sub.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("label")
            )

        # class identifier
        sub = sub.with_columns(pl.lit(c, dtype=pl.Utf8).alias("class"))

        # If the source ID was mol_label, rename to spectrum_id for
        # interface consistency (the column *represents* the sample identity)
        if id_col == "mol_label":
            sub = sub.rename({"mol_label": "spectrum_id"})

        frames.append(sub)

    result = pl.concat(frames)

    # Enforce dtypes as declared in the return contract
    result = result.with_columns(
        [
            pl.col("spectrum_id").cast(pl.Int64),
            pl.col("mlp_score").cast(pl.Float64),
            pl.col("mlp_pred").cast(pl.Int64),
            pl.col("label").cast(pl.Float64),
        ]
    )

    # Maintain predictable column order
    output_cols = ["spectrum_id", "class", "mlp_score", "mlp_pred", "label"]
    if has_mol_label:
        output_cols.append("mol_label")
    result = result.select(output_cols)

    return result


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
        long_predictions: Long-format DataFrame from
            :func:`unpivot_mlp_predictions`.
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


def load_and_transform_all_splits(
    mlp_log_dir: Union[str, Path],
    class_names: List[str],
    annotation_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, pl.DataFrame]:
    """Load and transform all three split prediction files.

    Convenience wrapper that discovers ``train_predictions.parquet``,
    ``val_predictions.parquet``, and ``test_predictions.parquet`` in
    ``mlp_log_dir``, unpivots each, and joins ``base_inchikey``.

    Args:
        mlp_log_dir: Directory containing the prediction parquet files
            (typically ``<logger.log_dir>/``).
        class_names: Ordered list of target class names passed to
            :func:`unpivot_mlp_predictions`.
        annotation_dir: Directory containing split annotation parquets
            (``train.parquet``, ``val.parquet``, ``test.parquet``).
            If ``None``, attempts to infer by looking at
            ``mlp_log_dir`` itself (which may be the LMDB directory).

    Returns:
        Dictionary mapping split name (``"train"``, ``"val"``,
        ``"test"``) to its long-format DataFrame.  Splits without a
        predictions file are silently omitted (a warning is logged).

    Raises:
        FileNotFoundError: If none of the three prediction files exist.
    """
    mlp_log_dir = Path(mlp_log_dir)
    if not mlp_log_dir.is_dir():
        raise NotADirectoryError(
            f"MLP log directory does not exist or is not a directory: "
            f"'{mlp_log_dir}'"
        )

    # Infer annotation dir if not provided
    if annotation_dir is None:
        annotation_dir = mlp_log_dir
        logger.info(
            "annotation_dir not provided, using mlp_log_dir as fallback: %s",
            annotation_dir,
        )
    annotation_dir = Path(annotation_dir)

    results: Dict[str, pl.DataFrame] = {}
    found_any = False

    for split in ("train", "val", "test"):
        pred_path = mlp_log_dir / f"{split}_predictions.parquet"
        if not pred_path.exists():
            logger.warning(
                "No predictions file found for split '%s': %s",
                split, pred_path,
            )
            continue
        found_any = True

        ann_path = annotation_dir / f"{split}.parquet"
        long_df = unpivot_mlp_predictions(pred_path, class_names)
        if ann_path.exists():
            long_df = join_base_inchikey(long_df, ann_path)
        else:
            logger.warning(
                "Annotation file not found at '%s' — skipping "
                "base_inchikey join for split '%s'.",
                ann_path, split,
            )

        results[split] = long_df

    if not found_any:
        raise FileNotFoundError(
            f"No prediction parquet files found in '{mlp_log_dir}'.  "
            f"Expected at least one of: "
            f"train_predictions.parquet, val_predictions.parquet, "
            f"test_predictions.parquet."
        )

    return results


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
