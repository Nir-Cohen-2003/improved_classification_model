import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from parallel_rdkit.mol import sanitize_smiles_parallel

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

        # Embedding targets (chemeleon, cddd, mist-*) require a parseable SMILES.
        # mol_embed_service returns a zero vector for invalid/missing SMILES, which
        # makes cosine-based losses divide by zero. Drop those rows before
        # computing embeddings.
        smiles_list = df["smiles"].to_list()
        cleaned = [s if s is not None else "" for s in smiles_list]
        sanitized = sanitize_smiles_parallel(cleaned)
        valid_mask = [s != "" for s in sanitized]
        n_before = df.height
        df = df.filter(pl.Series(valid_mask))
        n_dropped = n_before - df.height
        if n_dropped > 0:
            print(
                f"[target_generation] add_annotation: Dropped {n_dropped} rows with "
                f"invalid/missing SMILES before computing '{model_name}' embeddings "
                f"(retained {df.height} rows)."
            )

        if df.height == 0:
            raise RuntimeError(
                f"No valid SMILES remain after filtering for embedding annotation "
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

        for i, class_name in enumerate(FLAT_CLASSES):
            pos_count = filtered_df.filter(pl.col(ann_col).arr.get(i) == 1.0).height
            in_bounds = filtered_df.filter(
                pl.col("possible_targets").arr.get(i) == 1.0
            ).height
            print(
                f"  Class {class_name}: {pos_count} positive, {in_bounds} in bounds"
            )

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
