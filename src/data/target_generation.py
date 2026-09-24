import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from parallel_rdkit.mol import smiles_to_formula

from ..configs.definitions import FinetuneDataConfig
from .canonical_mass import (
    add_canonical_mass,
    canonical_mass_map,
    validate_canonical_mass_column,
)
from .class_mass_policy import (resolve_all_class_max_mass, resolve_single_class_max_mass, resolve_all_class_heavy_atom_bounds, resolve_single_class_heavy_atom_bounds)
from .logging_utils import log_function
from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
    get_embedding_polars,
    get_fingerprint_polars,
    is_all_classes_mass_aware_polars,
    is_class_mass_aware_polars,
)

logger = logging.getLogger(__name__)


@log_function
def add_annotation(df: pl.DataFrame, annotation_type: str, data_config) -> pl.DataFrame:
    t0 = perf_counter()
    print(
        f"[target_generation] add_annotation: START (method={annotation_type})"
    )

    # Get the typed column name for this annotation type
    ann_col = annotation_column_name(annotation_type)

    # Class labels use the minimum precursor_mz-derived canonical mass.
    if annotation_type in ("class", "all_classes", "amphetamine"):
        if "canonical_mass" not in df.columns:
            if "precursor_mz" in df.columns:
                df = add_canonical_mass(df)
            elif df.height == 0:
                df = df.with_columns(pl.Series("canonical_mass", [], dtype=pl.Float64))
            else:
                raise ValueError(
                    f"Mass-aware annotation '{annotation_type}' requires canonical_mass "
                    f"(or precursor_mz); available columns={df.columns}."
                )
        elif "precursor_mz" in df.columns:
            validate_canonical_mass_column(df)

    # Determine annotation type
    if annotation_type == "class":
        # If mol_annotation is "class", class_name must be provided in config.
        class_name = data_config.target_class
        if class_name is None:
            raise ValueError("class annotation requires data_config.target_class")
        df = df.with_columns(
            is_class_mass_aware_polars(
                df["smiles"], class_name, df["canonical_mass"], data_config,
                heavy_atom_counts=df["canonical_heavy_atoms"] if "canonical_heavy_atoms" in df.columns else None,
            ).alias(ann_col)
        )
        print(
            f"[target_generation] add_annotation: Applied class annotation for '{class_name}' to column '{ann_col}'"
        )

    elif annotation_type == "all_classes":
        df = df.with_columns(
            is_all_classes_mass_aware_polars(
                df["smiles"], df["canonical_mass"], data_config,
                heavy_atom_counts=df["canonical_heavy_atoms"] if "canonical_heavy_atoms" in df.columns else None,
            ).alias(ann_col)
        )
        print(
            f"[target_generation] add_annotation: Applied 'all_classes' annotation for {len(FLAT_CLASSES)} classes to column '{ann_col}'"
        )
    elif annotation_type == "fingerprint":
        params = data_config.fingerprint_params
        if params is None:
            raise ValueError(
                f"train_annotation='fingerprint' requires data_config.fingerprint_params, "
                f"but it is None."
            )
        n_bits = params.fpSize

        df = df.with_columns(
            get_fingerprint_polars(df["smiles"], params).alias(ann_col)
        )
        print(
            f"[target_generation] add_annotation: Applied 'fingerprint' annotation (size={n_bits}) to column '{ann_col}'"
        )

    elif annotation_type in EMBEDDING_DIMS:
        model_name = annotation_type
        dim = EMBEDDING_DIMS[model_name]

        # SMILES are already sanitized upstream in filter_spectral_data() step 8.
        # This guard is a safety backstop: if it fires, the unified filter is buggy.
        if df.height == 0:
            raise RuntimeError(
                f"No valid SMILES remain for embedding annotation "
                f"'{annotation_type}'. Cannot generate {dim}-dimensional embeddings."
            )

        df = df.with_columns(
            get_embedding_polars(
                df["smiles"],
                model_name=model_name,
                cache_dir=data_config.embedding_cache_dir,
                batch_size=data_config.embedding_batch_size,
                device=data_config.embedding_device,
            ).alias(ann_col)
        )
        print(
            f"[target_generation] add_annotation: Applied embedding annotation "
            f"(model={model_name}, dim={dim}) to column '{ann_col}'"
        )

    else:
        # Legacy or unknown
        # If someone passed "amphetamine" directly to mol_annotation (old config style), handle it
        if annotation_type == "amphetamine":
            # use class logic with amphetamine
            df = df.with_columns(
                is_class_mass_aware_polars(
                    df["smiles"], "amphetamine", df["canonical_mass"], data_config,
                    heavy_atom_counts=df["canonical_heavy_atoms"] if "canonical_heavy_atoms" in df.columns else None,
                ).alias(ann_col)
            )
            print(
                f"[target_generation] add_annotation: Applied legacy 'amphetamine' annotation to column '{ann_col}'"
            )
        else:
            raise ValueError(f"Unknown annotation method: {annotation_type}")

    elapsed = perf_counter() - t0
    print(
        f"[target_generation] add_annotation: END — took {elapsed:.3f}s"
    )
    return df


# Element-order constants matching parallel_rdkit.mol.smiles_to_formula output:
#   ["H", "C", "N", "O", "F", "Na", "P", "S", "Cl", "K", "Br", "I"]
_SMILES_FORMULA_H = 0
_SMILES_FORMULA_C = 1
_SMILES_FORMULA_N = 2
_SMILES_FORMULA_O = 3
_SMILES_FORMULA_F = 4
_SMILES_FORMULA_NA = 5
_SMILES_FORMULA_P = 6
_SMILES_FORMULA_S = 7
_SMILES_FORMULA_CL = 8
_SMILES_FORMULA_K = 9
_SMILES_FORMULA_BR = 10
_SMILES_FORMULA_I = 11
_SMILES_HALOGEN_INDICES = (4, 8, 10, 11)


def _compute_canonical_molecule_table(df: pl.DataFrame) -> pl.DataFrame:
    """Compute canonical molecular formula, DBE, and precursor-m/z mass from SMILES.

    Accepts **all candidate rows** per ``mol_label`` (not pre-deduplicated) and
    deterministically selects one representative per label:

    * **Integer-DBE selection**: For every distinct ``(mol_label, smiles)``
      pair, derive the 12-element neutral formula via ``smiles_to_formula``,
      reduce to 7-element ``[H, C, N, O, P, S, Halogen_sum]``, and compute DBE.
      Keep only pairs with integer DBE.
      * If **zero** integer-DBE pairs → drop the label (log warning, continue).
      * If **exactly one distinct** ``(formula, DBE)`` pair has integer DBE →
        use it as canonical.
      * If **multiple distinct** integer-DBE pairs remain → drop the label
        (log warning, continue).
      Different textual SMILES yielding the same pair pass.
    * **Deterministic SMILES**: Among the surviving integer-DBE rows, sort by
      ``(mol_label, smiles)`` and select the lexicographically lowest as the
      canonical representative.  Its already-derived formula/DBE are used.
    * **Canonical mass**: The minimum finite, positive ``precursor_mz`` across
      all rows for each ``mol_label``. May have multiple rows per label.

    Returns:
        A DataFrame with one row per surviving ``mol_label`` and columns:
            ``mol_label``:               ``pl.UInt32``
            ``canonical_smiles``:        ``pl.Utf8`` (representative SMILES)
            ``canonical_formula_array``: ``pl.Array(pl.Int32, 7)``
            ``canonical_dbe``:           ``pl.Float64``
            ``canonical_mass``:          ``pl.Float64``
        Labels with zero integer-DBE pairs or multiple distinct integer-DBE
        pairs are silently dropped (with ``logger.warning`` diagnostics).

    Raises:
        ValueError:
            - Empty input DataFrame.
            - Null *mol_label* entries (includes counts and deterministic
              samples of affected rows).
            - Null SMILES for a label (includes affected labels).
            - Missing ``precursor_mz``.
            - Invalid (null) formula from SMILES (includes affected labels).
            - Null, non-finite, or non-positive ``precursor_mz`` values.
    """
    if df.height == 0:
        raise ValueError(
            "_compute_canonical_molecule_table: empty input DataFrame — "
            "at least one row with mol_label and smiles is required."
        )

    # ---- Validate mol_label ----
    null_labels = df.filter(pl.col("mol_label").is_null())
    if null_labels.height > 0:
        sample_labels = (
            null_labels.head(5).select("mol_label").to_series().to_list()
        )
        raise ValueError(
            f"_compute_canonical_molecule_table: {null_labels.height} null "
            f"mol_label entries found. Null labels: {sample_labels}. "
            f"Every molecule row requires a non-null mol_label."
        )
    # Note: duplicates are now allowed -- _compute_canonical_molecule_table
    # handles multi-row input per mol_label.  Dedup is done internally.

    # ---- Validate SMILES ----
    null_smiles = df.filter(pl.col("smiles").is_null())
    if null_smiles.height > 0:
        affected_labels = (
            null_smiles.select("mol_label").to_series().to_list()
        )
        raise ValueError(
            f"_compute_canonical_molecule_table: {null_smiles.height} rows "
            f"with null smiles. Affected mol_labels: {affected_labels}. "
            f"SMILES must be non-null for canonical property computation."
        )

    # Validate every source row and compute minimum precursor m/z before labels.
    source_canonical_masses = canonical_mass_map(df)

    # ------------------------------------------------------------------
    # Step 1: Compute 12-element neutral formula for every distinct
    #         (mol_label, smiles) pair.
    # ------------------------------------------------------------------
    distinct_smiles = df.select("mol_label", "smiles").unique()
    formula_12: pl.Series = smiles_to_formula(distinct_smiles["smiles"])
    tmp = distinct_smiles.with_columns(formula_12.alias("_f12"))

    # Null formula check (invalid SMILES return null arrays).
    null_formula_rows = tmp.filter(pl.col("_f12").is_null())
    if null_formula_rows.height > 0:
        affected = (
            null_formula_rows.select("mol_label", "smiles")
            .unique()
            .to_dict(as_series=False)
        )
        raise ValueError(
            f"_compute_canonical_molecule_table: {null_formula_rows.height} "
            f"distinct (mol_label, smiles) pair(s) produced a null formula "
            f"(invalid SMILES). Affected pairs (up to 5): "
            f"{ {str(l): s for l, s in zip(affected['mol_label'][:5], affected['smiles'][:5])} }. "
            f"Every SMILES must be valid for property computation."
        )

    # ------------------------------------------------------------------
    # Step 2: Reduce to 7-element formula and compute DBE for each pair.
    # ------------------------------------------------------------------
    def _reduce_formula(ser: pl.Series) -> pl.Series:
        return pl.Series(
            [
                [
                    row[_SMILES_FORMULA_H],
                    row[_SMILES_FORMULA_C],
                    row[_SMILES_FORMULA_N],
                    row[_SMILES_FORMULA_O],
                    row[_SMILES_FORMULA_P],
                    row[_SMILES_FORMULA_S],
                    sum(row[idx] for idx in _SMILES_HALOGEN_INDICES),
                ]
                for row in ser.to_list()
            ],
            dtype=pl.Array(pl.Int32, 7),
        )

    def _compute_dbe(ser: pl.Series) -> pl.Series:
        return pl.Series(
            [
                (
                    row[_SMILES_FORMULA_C]
                    + 1
                    - row[_SMILES_FORMULA_H] / 2
                    + row[_SMILES_FORMULA_N] / 2
                    + row[_SMILES_FORMULA_P] / 2
                    - sum(row[idx] for idx in _SMILES_HALOGEN_INDICES) / 2
                )
                for row in ser.to_list()
            ],
            dtype=pl.Float64,
        )

    tmp = tmp.with_columns(
        pl.col("_f12").map_batches(
            _reduce_formula,
            return_dtype=pl.Array(pl.Int32, 7),
            is_elementwise=True,
        ).alias("_formula_7"),
        pl.col("_f12").map_batches(
            lambda ser: pl.Series([sum(row[1:]) for row in ser.to_list()], dtype=pl.Int64),
            return_dtype=pl.Int64,
            is_elementwise=True,
        ).alias("_heavy_atoms"),
        pl.col("_f12").map_batches(
            _compute_dbe,
            return_dtype=pl.Float64,
            is_elementwise=True,
        ).alias("_dbe"),
    )

    # ------------------------------------------------------------------
    # Step 3: Resolve formula/DBE candidates. Integer DBE takes precedence
    # where present; a lone fractional-DBE pair is still unambiguous.
    # ------------------------------------------------------------------
    dbe_is_int = (pl.col("_dbe") % 1.0 == 0.0).alias("_dbe_is_int")
    tmp = tmp.with_columns(dbe_is_int)

    all_pair_stats = (
        tmp.group_by("mol_label")
        .agg(pl.struct(["_formula_7", "_dbe"]).n_unique().alias("_n_all_pairs"))
    )
    int_label_stats = (
        tmp.filter(pl.col("_dbe_is_int"))
        .group_by("mol_label")
        .agg(
            pl.struct(["_formula_7", "_dbe"])
            .n_unique()
            .alias("_n_int_pairs"),
            pl.struct(["smiles", "_formula_7", "_dbe"])
            .unique()
            .alias("_int_candidates"),
        )
    )

    int_pair_counts = {
        row["mol_label"]: row["_n_int_pairs"]
        for row in int_label_stats.iter_rows(named=True)
    }
    integer_survivors: list[int] = []
    non_integer_survivors: list[int] = []
    ambiguous_integer_labels: list[int] = []
    ambiguous_non_integer_labels: list[int] = []
    for row in all_pair_stats.iter_rows(named=True):
        label = row["mol_label"]
        integer_pair_count = int_pair_counts.get(label, 0)
        if integer_pair_count == 1:
            integer_survivors.append(label)
        elif integer_pair_count > 1:
            ambiguous_integer_labels.append(label)
        elif row["_n_all_pairs"] == 1:
            non_integer_survivors.append(label)
        else:
            ambiguous_non_integer_labels.append(label)

    def _log_drop_summary(reason: str, labels: list[int]) -> None:
        if not labels:
            return
        spectra_count = df.filter(pl.col("mol_label").is_in(labels)).height
        logger.warning(
            "_compute_canonical_molecule_table: dropped %d mol_label(s) and "
            "%d spectrum row(s): %s.",
            len(labels), spectra_count, reason,
        )

    _log_drop_summary(
        "multiple distinct integer-DBE (formula, DBE) pairs",
        ambiguous_integer_labels,
    )
    _log_drop_summary(
        "multiple distinct non-integer-DBE (formula, DBE) pairs with no integer pair",
        ambiguous_non_integer_labels,
    )
    surviving_list = integer_survivors + non_integer_survivors
    if not surviving_list and df.height > 0:
        logger.warning(
            "_compute_canonical_molecule_table: no mol_labels survived "
            "integer-DBE filtering — returning empty DataFrame."
        )

    # Keep fractional rows only for labels with one fractional candidate.
    tmp = tmp.filter(
        (pl.col("mol_label").is_in(integer_survivors) & pl.col("_dbe_is_int"))
        | pl.col("mol_label").is_in(non_integer_survivors),
    )

    # ------------------------------------------------------------------
    # Step 4: Select canonical representative (lexicographically lowest SMILES).
    # ------------------------------------------------------------------
    canonical_smiles = (
        tmp.group_by("mol_label")
        .agg(pl.col("smiles").sort().first().alias("canonical_smiles"))
    )

    # Join back to get formula/DBE for the canonical SMILES.
    # Final annotations and their heavy-atom counts use this selected canonical
    # SMILES. Pre-split universal labels intentionally remain row-SMILES based.
    canonical_props = (
        canonical_smiles.join(
            tmp.select("mol_label", "smiles", "_formula_7", "_dbe", "_heavy_atoms"),
            left_on=["mol_label", "canonical_smiles"],
            right_on=["mol_label", "smiles"],
            how="inner",
        )
        .rename({"_formula_7": "canonical_formula_array",
                 "_dbe": "canonical_dbe", "_heavy_atoms": "canonical_heavy_atoms"})
    )

    # ------------------------------------------------------------------
    # Step 5: Compute canonical mass — lowest valid precursor_mz.
    # ------------------------------------------------------------------
    # Restrict the source-derived canonical map to labels surviving the
    # formula/DBE representative selection.
    canonical_mass = source_canonical_masses.filter(
        pl.col("mol_label").is_in(surviving_list)
    )

    # ------------------------------------------------------------------
    # Step 6: Assemble final result.
    # ------------------------------------------------------------------
    result = canonical_props.join(
        canonical_mass, on="mol_label", how="inner"
    ).select(
        "mol_label",
        "canonical_smiles",
        "canonical_formula_array",
        "canonical_dbe",
        "canonical_mass",
        "canonical_heavy_atoms",
    )

    # Validate no nulls in output.
    null_check = result.with_columns(
        pl.any_horizontal(pl.all().is_null()).alias("_any_null")
    )
    null_rows = null_check.filter(pl.col("_any_null"))
    if null_rows.height > 0:
        affected = null_rows.select("mol_label").to_series().to_list()
        raise ValueError(
            f"_compute_canonical_molecule_table: {len(affected)} row(s) have "
            f"null canonical properties in output. "
            f"Affected mol_labels: {affected}. "
            f"Likely cause: empty or invalid SMILES in input."
        )

    return result


@log_function
def calculate_and_save_bounds(
    df: pl.DataFrame, train_annotation: str, data_config, bounds_path: Path
) -> dict:
    t0 = perf_counter()
    print("[target_generation] Calculating and saving bounds...")

    bounds = {}
    if train_annotation == "class":
        print(
            "[target_generation] train_annotation='class': Using positive class for bounds calculation."
        )
        ann_col = annotation_column_name(train_annotation)
        pos_class = df.filter(pl.col(ann_col).arr.get(0) == 1.0)

        # Apply the shared configured-mass precedence before calculating
        # train-derived elemental/DBE bounds.
        target_class = data_config.target_class
        if target_class is None:
            raise ValueError("class bounds require data_config.target_class")
        max_mass = resolve_single_class_max_mass(data_config, target_class)
        min_heavy, max_heavy = resolve_single_class_heavy_atom_bounds(data_config, target_class)
        if min_heavy is not None or max_heavy is not None:
            if "canonical_heavy_atoms" not in pos_class.columns:
                raise ValueError(f"Heavy-atom bounds for {target_class!r} require canonical_heavy_atoms; available columns={pos_class.columns}.")
            if min_heavy is not None:
                pos_class = pos_class.filter(pl.col("canonical_heavy_atoms") >= min_heavy)
            if max_heavy is not None:
                pos_class = pos_class.filter(pl.col("canonical_heavy_atoms") <= max_heavy)

        if max_mass is not None:
            pos_class = pos_class.filter(pl.col("canonical_mass") <= max_mass)

        if pos_class.height > 0:
            bounds["global"] = {
                "min_formula": pos_class.select(pl.col("canonical_formula_array"))
                .to_series()
                .to_numpy()
                .min(axis=0)
                .tolist(),
                "max_formula": pos_class.select(pl.col("canonical_formula_array"))
                .to_series()
                .to_numpy()
                .max(axis=0)
                .tolist(),
                "min_dbe": pos_class.select(pl.col("canonical_dbe")).min().item(),
                "max_dbe": pos_class.select(pl.col("canonical_dbe")).max().item(),
            }
        else:
            bounds["global"] = {
                "min_formula": None,
                "max_formula": None,
                "min_dbe": None,
                "max_dbe": None,
            }
    elif train_annotation == "all_classes":
        print(
            "[target_generation] train_annotation='all_classes': Calculating bounds per specific class."
        )
        ann_col = annotation_column_name(train_annotation)
        per_class_max_mass = data_config.per_class_max_mass or {}
        per_class_elemental_bounds = (
            data_config.per_class_elemental_bounds or {}
        )

        for idx, class_name in enumerate(FLAT_CLASSES):
            pos_class = df.filter(pl.col(ann_col).arr.get(idx) == 1.0)

            # Use exactly the same precedence as pre-split universal labels.
            max_mass = resolve_all_class_max_mass(
                data_config, class_name, CLASS_TO_TOPLEVEL
            )
            min_heavy, max_heavy = resolve_all_class_heavy_atom_bounds(data_config, class_name, CLASS_TO_TOPLEVEL)
            if min_heavy is not None or max_heavy is not None:
                if min_heavy is not None:
                    pos_class = pos_class.filter(pl.col("canonical_heavy_atoms") >= min_heavy)
                if max_heavy is not None:
                    pos_class = pos_class.filter(pl.col("canonical_heavy_atoms") <= max_heavy)
            if max_mass is not None:
                pos_class = pos_class.filter(pl.col("canonical_mass") <= max_mass)

            if pos_class.height > 0:
                bounds[class_name] = {
                    "min_formula": pos_class.select(pl.col("canonical_formula_array"))
                    .to_series()
                    .to_numpy()
                    .min(axis=0)
                    .tolist(),
                    "max_formula": pos_class.select(pl.col("canonical_formula_array"))
                    .to_series()
                    .to_numpy()
                    .max(axis=0)
                    .tolist(),
                    "min_dbe": pos_class.select(pl.col("canonical_dbe")).min().item(),
                    "max_dbe": pos_class.select(pl.col("canonical_dbe")).max().item(),
                }
            else:
                bounds[class_name] = {
                    "min_formula": None,
                    "max_formula": None,
                    "min_dbe": None,
                    "max_dbe": None,
                }

    # Override with manually defined bounds if any
    if data_config.per_class_elemental_bounds:
        for (
            class_name,
            custom_bounds,
        ) in data_config.per_class_elemental_bounds.items():
            # If we are training a single class, its specific custom bounds should apply to 'global'
            if train_annotation == "class" and isinstance(
                data_config, FinetuneDataConfig
            ):
                if class_name == data_config.target_class:
                    if "global" in bounds:
                        bounds["global"].update(custom_bounds)
                        print(
                            f"[target_generation] Overriding 'global' bounds with custom values for target_class '{class_name}'."
                        )
                    else:
                        bounds["global"] = custom_bounds.copy()

            # Also save the original class name so the user can inspect it
            if class_name in bounds:
                print(
                    f"[target_generation] Overriding bounds for '{class_name}' with custom values."
                )
                bounds[class_name].update(custom_bounds)
            else:
                print(
                    f"[target_generation] Adding custom bounds for '{class_name}'."
                )
                bounds[class_name] = custom_bounds.copy()

    # Persist resolved count endpoints per actual class, after custom-entry merges.
    if train_annotation == "class":
        target_class = data_config.target_class
        min_heavy, max_heavy = resolve_single_class_heavy_atom_bounds(data_config, target_class)
        if min_heavy is not None or max_heavy is not None:
            for key in ("global", target_class):
                bounds.setdefault(key, {})
                if min_heavy is not None:
                    bounds[key]["min_heavy_atoms"] = min_heavy
                if max_heavy is not None:
                    bounds[key]["max_heavy_atoms"] = max_heavy
    elif train_annotation == "all_classes":
        for class_name in FLAT_CLASSES:
            min_heavy, max_heavy = resolve_all_class_heavy_atom_bounds(data_config, class_name, CLASS_TO_TOPLEVEL)
            if min_heavy is not None or max_heavy is not None:
                bounds.setdefault(class_name, {})
                if min_heavy is not None:
                    bounds[class_name]["min_heavy_atoms"] = min_heavy
                if max_heavy is not None:
                    bounds[class_name]["max_heavy_atoms"] = max_heavy

    # Add per-class max_mass to bounds
    # per_class_max_mass has already been applied for filtering, but we need to ensure it's saved in the output.
    per_class_max_mass = data_config.per_class_max_mass
    if per_class_max_mass:
        for class_name, max_mass in per_class_max_mass.items():
            if class_name in bounds:
                # we do NOT want to overwrite if they are already in bounds[class_name] and we want them kept
                bounds[class_name]["max_mass"] = max_mass
                print(
                    f"[target_generation] Adding max_mass={max_mass} to bounds for '{class_name}'."
                )
            else:
                bounds[class_name] = {"max_mass": max_mass}
                print(
                    f"[target_generation] Creating bounds entry for '{class_name}' with max_mass={max_mass}."
                )

    with open(bounds_path, "w") as f:
        json.dump(bounds, f, indent=2)
    elapsed = perf_counter() - t0
    print(
        f"[target_generation] Saved bounds to {bounds_path} — took {elapsed:.3f}s"
    )
    return bounds


@log_function
def restrict_negatives_to_positive_bounds(
    canonical_df: pl.DataFrame, train_annotation: str, bounds: dict
) -> pl.DataFrame:
    """Compute ``possible_targets`` from canonical properties and precursor-m/z bounds.

    Evaluates each molecule once using its canonical formula, DBE, and mass,
    so that all spectra sharing a ``mol_label`` receive an identical mask.
    This is order-independent across duplicate spectra with differing precursor fields.

    Args:
        canonical_df: A DataFrame with one row per ``mol_label``, containing
            columns ``mol_label``, ``canonical_formula_array``,
            ``canonical_dbe``, and ``canonical_mass``.
        train_annotation: ``"class"``, ``"all_classes"``, or ``"fingerprint"``.
        bounds: Bounds dictionary returned by ``calculate_and_save_bounds``.

    Returns:
        A DataFrame with columns ``["mol_label", "possible_targets"]`` and one
        row per input row.  The mask is non-null for every row.

    Raises:
        ValueError: If *train_annotation* is unknown.
    """
    t0 = perf_counter()
    print(
        f"[target_generation] restrict_negatives_to_positive_bounds: START"
    )

    if train_annotation == "fingerprint":
        # No bounds for fingerprint; return a trivial mask.
        result = canonical_df.select(
            "mol_label",
            pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,)))
            .alias("possible_targets"),
        )
        elapsed = perf_counter() - t0
        print(
            f"[target_generation] restrict_negatives_to_positive_bounds: "
            f"END (fingerprint — trivial mask) — took {elapsed:.3f}s"
        )
        return result

    if train_annotation == "class":
        glob_bounds = bounds.get("global", {})
        min_formula = glob_bounds.get("min_formula")
        max_formula = glob_bounds.get("max_formula")
        min_dbe = glob_bounds.get("min_dbe")
        max_dbe = glob_bounds.get("max_dbe")
        max_mass = glob_bounds.get("max_mass")
        min_heavy, max_heavy = glob_bounds.get("min_heavy_atoms"), glob_bounds.get("max_heavy_atoms")
        if (min_heavy is not None or max_heavy is not None) and "canonical_heavy_atoms" not in canonical_df.columns:
            raise ValueError(f"Heavy-atom bounds require canonical_heavy_atoms; available columns={canonical_df.columns}.")

        if not glob_bounds:
            result = canonical_df.select(
                "mol_label",
                pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,)))
                .alias("possible_targets"),
            )
            elapsed = perf_counter() - t0
            print(
                f"[target_generation] restrict_negatives_to_positive_bounds: "
                f"END (no bounds — all positive) — took {elapsed:.3f}s"
            )
            return result

        is_in_bounds = pl.lit(True)
        if min_formula is not None and max_formula is not None:
            is_in_bounds = is_in_bounds & pl.col("canonical_formula_array").map_elements(
                lambda arr: (
                    np.all(arr >= min_formula) and np.all(arr <= max_formula)
                ),
                return_dtype=pl.Boolean,
            )
        if min_dbe is not None and max_dbe is not None:
            is_in_bounds = is_in_bounds & pl.col("canonical_dbe").is_between(min_dbe, max_dbe)

        if max_mass is not None:
            is_in_bounds = is_in_bounds & (pl.col("canonical_mass") <= max_mass)
        if min_heavy is not None:
            is_in_bounds = is_in_bounds & (pl.col("canonical_heavy_atoms") >= min_heavy)
        if max_heavy is not None:
            is_in_bounds = is_in_bounds & (pl.col("canonical_heavy_atoms") <= max_heavy)

        result = canonical_df.select(
            "mol_label",
            pl.when(is_in_bounds)
            .then(pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))))
            .otherwise(pl.lit([0.0, 0.0], dtype=pl.Array(pl.Float32, shape=(2,))))
            .alias("possible_targets"),
        )

        elapsed = perf_counter() - t0
        print(
            f"[target_generation] restrict_negatives_to_positive_bounds: "
            f"END (no rows dropped, computing mask only) — took {elapsed:.3f}s"
        )
        return result

    elif train_annotation == "all_classes":

        def get_possible_targets(arr, dbe, mass, heavy_atoms):
            pt = [0.0] * len(FLAT_CLASSES)
            for i, class_name in enumerate(FLAT_CLASSES):
                cbounds = bounds.get(class_name, {})
                if not cbounds:
                    # Fallback to top_level just in case
                    top_level = CLASS_TO_TOPLEVEL.get(class_name)
                    cbounds = bounds.get(top_level, {})

                if not cbounds:
                    pt[i] = 1.0  # If no bounds, assume possible
                else:
                    min_f = cbounds.get("min_formula")
                    max_f = cbounds.get("max_formula")
                    min_d = cbounds.get("min_dbe")
                    max_d = cbounds.get("max_dbe")
                    max_m = cbounds.get("max_mass")
                    # Count endpoints resolve independently (exact then top-level).
                    top_bounds = bounds.get(CLASS_TO_TOPLEVEL[class_name], {})
                    min_h = cbounds.get("min_heavy_atoms", top_bounds.get("min_heavy_atoms"))
                    max_h = cbounds.get("max_heavy_atoms", top_bounds.get("max_heavy_atoms"))
                    if (min_h is not None or max_h is not None) and "canonical_heavy_atoms" not in canonical_df.columns:
                        raise ValueError(f"Heavy-atom bounds for {class_name!r} require canonical_heavy_atoms; available columns={canonical_df.columns}.")

                    in_formula_bounds = True
                    if min_f is not None and max_f is not None:
                        in_formula_bounds = np.all(arr >= min_f) and np.all(
                            arr <= max_f
                        )

                    in_dbe_bounds = True
                    if min_d is not None and max_d is not None:
                        in_dbe_bounds = min_d <= dbe <= max_d

                    in_mass_bounds = True
                    if max_m is not None:
                        in_mass_bounds = mass <= max_m

                    in_heavy_bounds = (min_h is None or heavy_atoms >= min_h) and (max_h is None or heavy_atoms <= max_h)

                    if in_formula_bounds and in_dbe_bounds and in_mass_bounds and in_heavy_bounds:
                        pt[i] = 1.0
            return pt

        result = canonical_df.select(
            "mol_label",
            pl.struct(["canonical_formula_array", "canonical_dbe", "canonical_mass", "canonical_heavy_atoms"] if "canonical_heavy_atoms" in canonical_df.columns else ["canonical_formula_array", "canonical_dbe", "canonical_mass"])
            .map_batches(
                lambda x: pl.Series(
                    [
                        get_possible_targets(
                            row["canonical_formula_array"],
                            row["canonical_dbe"],
                            row["canonical_mass"],
                            row["canonical_heavy_atoms"] if "canonical_heavy_atoms" in row else None,
                        )
                        for row in x
                    ],
                    dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                ),
                return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                is_elementwise=True,
            )
            .alias("possible_targets"),
        )

        elapsed = perf_counter() - t0
        print(
            f"[target_generation] restrict_negatives_to_positive_bounds: "
            f"END (no rows dropped, computing mask only) — took {elapsed:.3f}s"
        )
        return result

    # Handle unknown annotation types
    raise ValueError(
        f"Unknown train_annotation type: {train_annotation}. "
        f"Expected one of: 'fingerprint', 'class', 'all_classes'. "
        f"This function only supports filtering for class-based annotations."
    )


@log_function
def compute_and_save_classes_json(
    splits: dict[str, pl.DataFrame | None],
    train_annotation: str,
    target_class: str | None,
    output_path: Path,
) -> dict:
    assert train_annotation in ("class", "all_classes"), (
        f"train_annotation must be 'class' or 'all_classes', got '{train_annotation}'."
    )

    # Determine class entries based on annotation mode
    if train_annotation == "all_classes":
        if target_class is not None:
            print(
                f"[target_generation] Warning: target_class='{target_class}' provided "
                f"but train_annotation='all_classes'; ignoring target_class."
            )
        class_entries = list(enumerate(FLAT_CLASSES))
    elif train_annotation == "class":
        if target_class is None:
            raise ValueError(
                f"train_annotation='class' requires a non-None target_class, "
                f"but got target_class=None."
            )
        class_entries = [(0, target_class)]

    ann_col = annotation_column_name(train_annotation)

    result: dict = {
        "train_annotation": train_annotation,
        "classes": [name for _, name in class_entries],
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        df = splits.get(split_name)
        if df is None:
            # Key not emitted for this split
            continue

        # Required-column check
        required_cols = ["mol_label", ann_col, "possible_targets"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"Split '{split_name}' is missing required columns: {missing}. "
                f"Present columns: {list(df.columns)}. "
                f"train_annotation={train_annotation}, ann_col={ann_col}."
            )

        # Empty-split guard
        if df.height == 0:
            stats = {
                name: {"spectra": 0, "molecules": 0, "negatives_in_bounds": 0}
                for _, name in class_entries
            }
            result["splits"][split_name] = stats
            continue

        # Single merged select for positive spectra and negatives_in_bounds
        pos_exprs = []
        nib_exprs = []
        for idx, _ in class_entries:
            is_pos = pl.col(ann_col).arr.get(idx) == 1.0
            is_in_bounds = pl.col("possible_targets").arr.get(idx) == 1.0
            pos_exprs.append(is_pos.cast(pl.Int64).sum().alias(f"_pos_{idx}"))
            nib_exprs.append(
                (~is_pos & is_in_bounds).cast(pl.Int64).sum().alias(f"_nib_{idx}")
            )

        row = df.select(pos_exprs + nib_exprs).row(0)
        n = len(class_entries)
        pos_row = row[:n]
        nib_row = row[n:]

        # Compute per-molecule positives via group_by("mol_label")
        wide = df.select("mol_label", ann_col).with_columns(
            [pl.col(ann_col).arr.get(idx).alias(f"cls_{idx}") for idx, _ in class_entries]
        )
        per_mol = wide.group_by("mol_label").agg(
            [pl.col(f"cls_{idx}").max() for idx, _ in class_entries]
        )
        mol_row = per_mol.select(
            [(pl.col(f"cls_{idx}") > 0.0).cast(pl.Int64).sum() for idx, _ in class_entries]
        ).row(0)

        # Assemble per-class stats
        stats = {}
        for j, (idx, name) in enumerate(class_entries):
            stats[name] = {
                "spectra": int(pos_row[j]),
                "molecules": int(mol_row[j]),
                "negatives_in_bounds": int(nib_row[j]),
            }
        result["splits"][split_name] = stats

    # Write output
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"[target_generation] Saved classes JSON to {output_path} — "
        f"{len(result['classes'])} classes, "
        f"splits: {list(result['splits'].keys())}"
    )
    return result
