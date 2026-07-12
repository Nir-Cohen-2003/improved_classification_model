import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from ..configs.definitions import FinetuneDataConfig
from .logging_utils import log_function
from .mol_annotation import (
    CLASS_TO_TOPLEVEL,
    EMBEDDING_DIMS,
    FLAT_CLASSES,
    annotation_column_name,
    get_embedding_polars,
    get_fingerprint_polars,
    is_all_classes_polars,
    is_class_polars,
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

    # Determine annotation type
    if annotation_type == "class":
        # If mol_annotation is "class", class_name must be provided in config.
        class_name = data_config.target_class
        df = df.with_columns(
            is_class_polars(df["smiles"], class_name).alias(ann_col)
        )
        print(
            f"[target_generation] add_annotation: Applied class annotation for '{class_name}' to column '{ann_col}'"
        )

    elif annotation_type == "all_classes":
        df = df.with_columns(is_all_classes_polars(df["smiles"]).alias(ann_col))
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
                is_class_polars(df["smiles"], "amphetamine").alias(ann_col)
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

        # Apply max_mass filter on positives before calculating elemental bounds
        per_class_max_mass = data_config.per_class_max_mass or {}
        per_class_elemental_bounds = (
            data_config.per_class_elemental_bounds or {}
        )
        target_class = data_config.target_class

        # Try to get max_mass for the specific class if available, else 'global'
        max_mass = per_class_max_mass.get("global")
        if max_mass is None and target_class:
            max_mass = per_class_max_mass.get(target_class)

        if max_mass is None and "global" in per_class_elemental_bounds:
            max_mass = per_class_elemental_bounds["global"].get("max_mass")
        if (
            max_mass is None
            and target_class
            and target_class in per_class_elemental_bounds
        ):
            max_mass = per_class_elemental_bounds[target_class].get("max_mass")

        if max_mass is not None:
            pos_class = pos_class.filter(pl.col("precursor_mz") <= max_mass)

        if pos_class.height > 0:
            bounds["global"] = {
                "min_formula": pos_class.select(pl.col("precursor_formula_array"))
                .to_series()
                .to_numpy()
                .min(axis=0)
                .tolist(),
                "max_formula": pos_class.select(pl.col("precursor_formula_array"))
                .to_series()
                .to_numpy()
                .max(axis=0)
                .tolist(),
                "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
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

            # Apply max_mass filter on positives before calculating elemental bounds
            max_mass = per_class_max_mass.get(class_name)
            if max_mass is None and class_name in per_class_elemental_bounds:
                max_mass = per_class_elemental_bounds[class_name].get("max_mass")

            # fallback to top_level for max_mass
            top_level = CLASS_TO_TOPLEVEL.get(class_name)
            if max_mass is None and top_level:
                max_mass = per_class_max_mass.get(top_level)
                if max_mass is None and top_level in per_class_elemental_bounds:
                    max_mass = per_class_elemental_bounds[top_level].get("max_mass")

            if max_mass is not None:
                pos_class = pos_class.filter(pl.col("precursor_mz") <= max_mass)

            if pos_class.height > 0:
                bounds[class_name] = {
                    "min_formula": pos_class.select(pl.col("precursor_formula_array"))
                    .to_series()
                    .to_numpy()
                    .min(axis=0)
                    .tolist(),
                    "max_formula": pos_class.select(pl.col("precursor_formula_array"))
                    .to_series()
                    .to_numpy()
                    .max(axis=0)
                    .tolist(),
                    "min_dbe": pos_class.select(pl.col("DBE")).min().item(),
                    "max_dbe": pos_class.select(pl.col("DBE")).max().item(),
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
    df: pl.DataFrame, train_annotation: str, bounds: dict
) -> pl.DataFrame:
    t0 = perf_counter()
    print(
        f"[target_generation] restrict_negatives_to_positive_bounds: START"
    )

    if train_annotation == "fingerprint":
        return df

    if train_annotation == "class":
        glob_bounds = bounds.get("global", {})
        min_formula = glob_bounds.get("min_formula")
        max_formula = glob_bounds.get("max_formula")
        min_dbe = glob_bounds.get("min_dbe")
        max_dbe = glob_bounds.get("max_dbe")
        max_mass = glob_bounds.get("max_mass")

        if not glob_bounds:
            df = df.with_columns(
                pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))).alias(
                    "possible_targets"
                )
            )
            return df

        ann_col = annotation_column_name(train_annotation)

        is_in_bounds = pl.lit(True)
        if min_formula is not None and max_formula is not None:
            is_in_bounds = is_in_bounds & pl.col("precursor_formula_array").map_elements(
                lambda arr: (
                    np.all(arr >= min_formula) and np.all(arr <= max_formula)
                ),
                return_dtype=pl.Boolean,
            )
        if min_dbe is not None and max_dbe is not None:
            is_in_bounds = is_in_bounds & pl.col("DBE").is_between(min_dbe, max_dbe)

        if max_mass is not None:
            is_in_bounds = is_in_bounds & (pl.col("precursor_mz") <= max_mass)

        df = df.with_columns(
            pl.when(is_in_bounds)
            .then(pl.lit([1.0, 1.0], dtype=pl.Array(pl.Float32, shape=(2,))))
            .otherwise(pl.lit([0.0, 0.0], dtype=pl.Array(pl.Float32, shape=(2,))))
            .alias("possible_targets")
        )

        filtered_df = df

        elapsed = perf_counter() - t0
        print(
            f"[target_generation] restrict_negatives_to_positive_bounds: END (no rows dropped, computing mask only) — took {elapsed:.3f}s"
        )
        return filtered_df

    elif train_annotation == "all_classes":

        def get_possible_targets(arr, dbe, mass):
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

                    if in_formula_bounds and in_dbe_bounds and in_mass_bounds:
                        pt[i] = 1.0
            return pt

        df = df.with_columns(
            pl.struct(["precursor_formula_array", "DBE", "precursor_mz"])
            .map_batches(
                lambda x: pl.Series(
                    [
                        get_possible_targets(
                            row["precursor_formula_array"], row["DBE"], row["precursor_mz"]
                        )
                        for row in x
                    ],
                    dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                ),
                return_dtype=pl.Array(inner=pl.Float32, shape=(len(FLAT_CLASSES),)),
                is_elementwise=True,
            )
            .alias("possible_targets")
        )

        ann_col = annotation_column_name(train_annotation)
        filtered_df = df

        elapsed = perf_counter() - t0
        print(
            f"[target_generation] restrict_negatives_to_positive_bounds: END (no rows dropped, computing mask only) — took {elapsed:.3f}s"
        )
        return filtered_df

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
            pos_exprs.append(is_pos.cast(pl.Int64).sum())
            nib_exprs.append((~is_pos & is_in_bounds).cast(pl.Int64).sum())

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
