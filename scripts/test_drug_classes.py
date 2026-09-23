"""Generate drug class CSVs with filtering-stage breakdown.

Counts reflect every unique molecule in the input after configured class-mass
masking. Filtered counts replicate the spectrum-level filters applied by the data-preparation pipeline
(:func:`src.data.data_preprocessing.prepare_spectral_library` + optional
ion-mode filter from :class:`~src.data.token_datamodule.TokenDataEngine`),
so you can see exactly where molecules are lost.
"""

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from src.data.mol_annotation import (
    FLAT_CLASSES,
    is_all_classes_mass_aware_polars,
    is_all_classes_polars,
)
from src.configs.definitions import FinetuneDataConfig, load_yaml_to_dataclass
from src.data.data_preprocessing import filter_spectral_data


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def print_text_histogram(df, title, file=None):
    bins = list(range(0, 1001, 50))
    header = f"\nMass distribution for {title}:"
    print(header)
    if file:
        file.write(header + "\n")

    df_valid = df.filter(pl.col("mass").is_not_null())
    if df_valid.height == 0:
        msg = "  No valid masses found."
        print(msg)
        if file:
            file.write(msg + "\n")
        return

    counts = []
    for i in range(len(bins) - 1):
        low = bins[i]
        high = bins[i + 1]
        count = df_valid.filter(
            (pl.col("mass") >= low) & (pl.col("mass") < high)
        ).height
        counts.append(count)

    max_c = max(counts) if counts else 0
    width = 30
    for i in range(len(bins) - 1):
        low = bins[i]
        high = bins[i + 1]
        c = counts[i]
        bar = "#" * int(c / max_c * width) if max_c > 0 else ""
        line = f"  [{low:4}, {high:4}): {bar:<{width}} ({c})"
        print(line)
        if file:
            file.write(line + "\n")


def _resolve_base_inchikey_col(df: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    """Ensure *df* has a ``base_inchikey`` column; return (df, col_name)."""
    if "base_inchikey" in df.columns:
        return df, "base_inchikey"

    if "inchikey" in df.columns:
        print("Using 'inchikey' (first 14 chars) as base_inchikey.")
        return (
            df.with_columns(pl.col("inchikey").str.slice(0, 14).alias("base_inchikey")),
            "base_inchikey",
        )

    # Fallback: compute from SMILES
    print("Computing base inchikey from SMILES for deduplication...")

    def get_base_inchikey(smi):
        if not smi:
            return None
        try:
            mol = Chem.MolFromSmiles(smi)
            if not mol:
                return None
            ik = Chem.MolToInchiKey(mol)
            return ik[:14] if ik else None
        except Exception:
            return None

    smi_col = _resolve_smiles_col(df)
    base_inchikeys = [get_base_inchikey(s) for s in df[smi_col]]
    df = df.with_columns(pl.Series("base_inchikey", base_inchikeys))
    df = df.drop_nulls(subset=["base_inchikey"])
    return df, "base_inchikey"


def _resolve_smiles_col(df: pl.DataFrame) -> str:
    for col in ["smiles", "SMILES", "smiles_pubchem"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find SMILES column. Available: {df.columns}")


def _resolve_name_col(df: pl.DataFrame) -> str:
    for col in ["name", "Name", "NAME"]:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find name column. Available: {df.columns}")


def _resolve_mass_col(df: pl.DataFrame) -> tuple[str, pl.DataFrame]:
    """Use the supplied precursor m/z; class bounds never compute another mass."""
    if "precursor_mz" not in df.columns:
        raise ValueError(
            f"Class-bound annotations require precursor_mz; available columns={df.columns}."
        )
    valid = (
        pl.col("precursor_mz").is_not_null()
        & pl.col("precursor_mz").cast(pl.Float64).is_finite()
        & (pl.col("precursor_mz") > 0)
    )
    invalid = df.filter(~pl.coalesce([valid, pl.lit(False)]))
    if invalid.height:
        raise ValueError(
            "Class-bound annotations require finite, positive precursor_mz; "
            f"invalid_rows={invalid.height}, sample={invalid.select(['precursor_mz']).head(5).to_dicts()}."
        )
    return "precursor_mz", df.with_columns(pl.col("precursor_mz").cast(pl.Float64).alias("mass"))


# ---------------------------------------------------------------------------
# core logic: annotate unique molecules once, then count by surviving keys
# ---------------------------------------------------------------------------


def _build_unique_mol_df(df: pl.DataFrame, data_config) -> tuple[pl.DataFrame, str, str]:
    """Deduplicate by base_inchikey, resolve name/smiles/mass, annotate classes.

    Returns ``(dedup_df, name_col, smiles_col)`` where *dedup_df* has
    one row per unique ``base_inchikey`` plus binary ``{class_name}`` columns.
    """
    df, inchikey_col = _resolve_base_inchikey_col(df)
    name_col = _resolve_name_col(df)
    smiles_col = _resolve_smiles_col(df)
    _, df = _resolve_mass_col(df)
    # A molecule may have multiple spectra/adduct rows; use its minimum m/z.
    df = df.with_columns(pl.col("mass").min().over(inchikey_col).alias("mass"))
    df = df.unique(subset=[inchikey_col], maintain_order=False)

    df = df.select(
        pl.col(name_col).alias("name"),
        pl.col(smiles_col).alias("smiles"),
        pl.col("mass"),
        pl.col(inchikey_col),
    )

    # --- class annotation ---
    print("Running molecular annotation (once for all analyses)...")
    class_series = is_all_classes_mass_aware_polars(
        df["smiles"], df["mass"], data_config
    )
    df = df.with_columns(class_series.alias("classes"))

    class_cols = [
        pl.col("classes").arr.get(i).alias(class_name)
        for i, class_name in enumerate(FLAT_CLASSES)
    ]
    df = df.with_columns(class_cols).drop("classes")
    return df, name_col, smiles_col


def _count_per_class(df: pl.DataFrame) -> dict[str, int]:
    """Return ``{class_name: n_molecules}`` for the annotated *df*."""
    return {
        cn: df.filter(pl.col(cn) == 1.0).height for cn in FLAT_CLASSES
    }


# ---------------------------------------------------------------------------
# filtering pipeline (mirrors data prep)
# ---------------------------------------------------------------------------


def _apply_filter_stage(
    spectra_df: pl.DataFrame,
    inchikey_col: str,
    stage_desc: str,
) -> pl.DataFrame:
    """Apply one filter to *spectra_df* and log the row drop."""
    before = spectra_df.height
    spectra_df = spectra_df  # no-op placeholder; caller does the actual filter
    after = spectra_df.height  # caller must have already filtered
    # (this is a utility; actual filter is applied outside)
    return spectra_df


def _surviving_inchikeys(spectra_df: pl.DataFrame, inchikey_col: str) -> set:
    """Return the set of *inchikey_col* values present in *spectra_df*."""
    return set(spectra_df[inchikey_col].unique().to_list())


# ---------------------------------------------------------------------------
# report generation
# ---------------------------------------------------------------------------


def _write_filtering_report(
    raw_counts: dict[str, int],
    stage_names: list[str],
    stage_masks: list[set[str]],
    mol_lookup: dict[str, np.ndarray],  # inchikey -> class_mask (len N_CLASSES)
    report_path: Path,
) -> None:
    """Write a per-class filtering breakdown to *report_path*.

    *stage_masks* contains the set of surviving inchikeys after each stage
    (stage 0 = raw / no filters).
    """
    lines: list[str] = []

    lines.append("=" * 90)
    lines.append("CLASS FILTERING BREAKDOWN  →  molecules surviving each stage")
    lines.append("=" * 90)
    lines.append("")
    lines.append(
        f"{'Class':<28} | "
        + " | ".join(f"{s[:12]:>12}" for s in stage_names)
        + " | {'lost':>6}"
    )
    sep = "-" * (28 + 3 + len(stage_names) * 15 + 9)
    lines.append(sep)

    total_raw = sum(raw_counts.values())
    lines.append("-- Per-class molecule counts --\n")

    for class_idx, class_name in enumerate(FLAT_CLASSES):
        row_vals: list[str] = []
        for stage_set in stage_masks:
            # count inchikeys in this stage that are positive for the class
            n = sum(
                1
                for ik in stage_set
                if ik in mol_lookup and mol_lookup[ik][class_idx] > 0
            )
            row_vals.append(f"{n:>12}")
        raw_n = sum(
            1
            for ik in stage_masks[0]
            if ik in mol_lookup and mol_lookup[ik][class_idx] > 0
        )
        final_n = sum(
            1
            for ik in stage_masks[-1]
            if ik in mol_lookup and mol_lookup[ik][class_idx] > 0
        )
        lost = raw_n - final_n
        lost_str = f"{lost:>6}" if lost > 0 else f"{'':>6}"
        lines.append(f"  {class_name:<26} | " + " | ".join(row_vals) + f" | {lost_str}")

    lines.append("")
    lines.append("-- Totals (all molecules, regardless of class) --")
    row_vals_total = [f"{len(s):>12}" for s in stage_masks]
    lines.append(
        f"  {'total_molecules':<26} | "
        + " | ".join(row_vals_total)
    )

    lines.append("")
    lines.append("Stage descriptions:")
    for i, name in enumerate(stage_names):
        n_mol = len(stage_masks[i])
        lines.append(f"  [{i}] {name}: {n_mol} molecules")
    lines.append("")
    lines.append(
        "Filters replicate the staged filter_spectral_data() pipeline from "
        "src/data/data_preprocessing.py, plus optional ion_mode filter."
    )

    with open(report_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nFiltering report written to {report_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Generate drug class CSVs + filtering breakdown.")
    parser.add_argument("--input", type=str, required=True, help="Input parquet file")
    parser.add_argument(
        "--outdir", type=str, default="drug_classes_output", help="Output directory"
    )
    parser.add_argument(
        "--data-config", type=str, required=True,
        help="Finetune data YAML containing per-class mass bounds.",
    )
    parser.add_argument(
        "--basic",
        action="store_true",
        help="Write raw, unbounded, mass-sorted per-class CSVs only; skip all other reports.",
    )
    parser.add_argument(
        "--ion-mode",
        type=str,
        default=None,
        choices=["Positive", "Negative", None],
        help="Optional ion_mode filter applied FIRST (mirrors TokenDataEngine.filter_ion_mode). "
        "None = use all spectra.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # Phase 1 — source analysis with configured mass-masked class labels
    # ==================================================================
    print(f"=== PHASE 1: Source analysis with mass-masked class labels ===")
    print(f"Reading {args.input}...")
    df_raw = pl.read_parquet(args.input)

    data_config = load_yaml_to_dataclass(
        Path(args.data_config), FinetuneDataConfig
    )

    # Build the deduplicated, mass-masked molecule annotations.
    df, name_col, smiles_col = _build_unique_mol_df(df_raw, data_config)
    raw_counts = _count_per_class(df)

    # Class CSVs define the mass bounds, so annotate their membership without
    # applying those bounds. Keep the mass-aware dataframe above for summaries,
    # overlap outputs, and filtering reports.
    raw_class_annotations = is_all_classes_polars(df["smiles"])
    df_for_class_lists = df.with_columns(
        raw_class_annotations.alias("raw_classes")
    )
    df_for_class_lists = df_for_class_lists.with_columns(
        [
            pl.col("raw_classes").arr.get(i).alias(class_name)
            for i, class_name in enumerate(FLAT_CLASSES)
        ]
    ).drop("raw_classes")

    print("Writing individual class CSVs...")
    for class_name in FLAT_CLASSES:
        df_class_list = (
            df_for_class_lists.filter(pl.col(class_name) == 1.0)
            .select(["name", "smiles", "mass"])
            .sort("mass")
        )
        out_csv = outdir / f"{class_name}.csv"
        df_class_list.write_csv(out_csv)
        print(f"  - Wrote {len(df_class_list)} molecules to {out_csv}")

    if args.basic:
        print("--basic requested; wrote raw class CSVs and skipped all other reports.")
        return

    # --- mass histogram ---
    mass_dist_path = outdir / "mass_distributions.txt"
    with open(mass_dist_path, "w") as f_mass:
        print_text_histogram(df, "Total Library (mass-masked labels)", file=f_mass)
        for class_name in FLAT_CLASSES:
            df_class_report = (
                df.filter(pl.col(class_name) == 1.0)
                .select(["name", "smiles", "mass"])
                .sort("mass")
            )
            print_text_histogram(df_class_report, class_name, file=f_mass)

    print(f"Mass distributions written to {mass_dist_path}")

    # --- summary CSV ---
    print("Writing summary CSV...")
    df_counts = pl.DataFrame(
        {"class_name": list(raw_counts.keys()), "count": list(raw_counts.values())}
    )
    df_counts = df_counts.sort("count", descending=True)
    summary_csv = outdir / "summary_counts.csv"
    df_counts.write_csv(summary_csv)
    print(f"Summary written to {summary_csv}")

    # --- overlap matrix ---
    print("Calculating overlap matrix...")
    overlap_data: dict[str, list] = {"class_name": FLAT_CLASSES}
    for col_class in FLAT_CLASSES:
        col_data = []
        for row_class in FLAT_CLASSES:
            overlap = df.filter(
                (pl.col(row_class) == 1.0) & (pl.col(col_class) == 1.0)
            ).height
            col_data.append(overlap)
        overlap_data[col_class] = col_data

    df_overlap = pl.DataFrame(overlap_data)
    overlap_csv = outdir / "overlap_matrix.csv"
    df_overlap.write_csv(overlap_csv)
    print(f"Overlap matrix written to {overlap_csv}")

    # ASCII overlap matrix
    print("Generating formatted ASCII overlap matrix...")
    txt_path = outdir / "overlap_matrix.txt"
    max_len_class = max(len(c) for c in FLAT_CLASSES)
    col_width = 5
    with open(txt_path, "w") as f:
        header = f"{'':<{max_len_class}} | " + " | ".join(
            f"{c[:col_width]:<{col_width}}" for c in FLAT_CLASSES
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for row_idx, row_class in enumerate(FLAT_CLASSES):
            row_str = f"{row_class:<{max_len_class}} | "
            for col_class in FLAT_CLASSES:
                val = overlap_data[col_class][row_idx]
                val_str = str(val) if val > 0 else "."
                row_str += f"{val_str:>{col_width}} | "
            f.write(row_str + "\n")
    print(f"ASCII matrix written to {txt_path}")

    # Overlap CSVs
    overlap_dir = outdir / "overlaps"
    overlap_dir.mkdir(exist_ok=True)
    for i, class_a in enumerate(FLAT_CLASSES):
        for j in range(i + 1, len(FLAT_CLASSES)):
            class_b = FLAT_CLASSES[j]
            if overlap_data[class_b][i] > 0:
                overlap_df = (
                    df.filter((pl.col(class_a) == 1.0) & (pl.col(class_b) == 1.0))
                    .select(["name", "smiles", "mass"])
                    .sort("mass")
                )
                out_csv = overlap_dir / f"overlap_{class_a}_AND_{class_b}.csv"
                overlap_df.write_csv(out_csv)
                print(
                    f"  - Wrote {len(overlap_df)} overlapping molecules "
                    f"({class_a} AND {class_b}) to {out_csv}"
                )

    # ==================================================================
    # Phase 2 — FILTERING BREAKDOWN (mirrors data prep)
    # ==================================================================
    print(f"\n=== PHASE 2: Filtering breakdown ===")
    print("Re-reading raw parquet for spectrum-level filtering...")
    spectra = pl.read_parquet(args.input)

    # Ensure we have base_inchikey on the spectrum-level df
    spectra, inchikey_col = _resolve_base_inchikey_col(spectra)

    # Pre-build a lookup: base_inchikey -> class_mask (1D numpy bool-ish array)
    # from the already-annotated unique-mol df.
    mol_lookup: dict[str, np.ndarray] = {}
    for row in df.iter_rows(
        named=True
    ):  # columns: name, smiles, mass, base_inchikey, amphetamine, aminoindane, ...
        ik = row[inchikey_col]
        mask = np.array(
            [row[cn] == 1.0 for cn in FLAT_CLASSES], dtype=np.float32
        )
        mol_lookup[ik] = mask

    # Build stage masks: each is a set of surviving base_inchikeys
    stage_masks: list[set[str]] = []

    # Stage 0: raw (all molecules)
    s0 = set(df[inchikey_col].to_list())
    stage_masks.append(s0)

    remaining = spectra

    # num_clean_peaks is required by filter_spectral_data but may be absent
    # from the raw parquet (it is normally computed in _prepare_base_tokens).
    if "num_clean_peaks" not in remaining.columns:
        remaining = remaining.with_columns(
            pl.col("cleaned_fragment_formulas").list.len().alias("num_clean_peaks")
        )

    # Stage 1: optional ion_mode filter
    if args.ion_mode is not None:
        before = remaining.height
        remaining = remaining.filter(pl.col("ion_mode") == args.ion_mode)
        after = remaining.height
        print(
            f"[ion_mode={args.ion_mode}] spectra: {before} → {after} "
            f"({before - after} dropped)"
        )
    stage_masks.append(_surviving_inchikeys(remaining, inchikey_col))

    # Stage 2: metadata-level filtering from the current single-source API.
    before = remaining.height
    remaining = filter_spectral_data(
        remaining,
        filter_collision_energy=True,
        min_peaks=True,
        instrument_type=False,
        precursor_type=False,
        mass_ceiling=False,
        remove_na_k=False,
        sanitize_smiles=False,
    )
    after = remaining.height
    print(
        f"[filter_spectral_data:metadata] spectra: {before} → {after} "
        f"({before - after} dropped)"
    )
    stage_masks.append(_surviving_inchikeys(remaining, inchikey_col))

    # Stage 3: instrument, precursor, mass, salt, and molecule-validity filters.
    before = remaining.height
    remaining = filter_spectral_data(
        remaining,
        filter_collision_energy=False,
        min_peaks=False,
        instrument_type=True,
        precursor_type=True,
        mass_ceiling=True,
        remove_na_k=True,
        sanitize_smiles=True,
    )
    after = remaining.height
    print(
        f"[filter_spectral_data:spectra] spectra: {before} → {after} "
        f"({before - after} dropped)"
    )
    stage_masks.append(_surviving_inchikeys(remaining, inchikey_col))

    # Build stage names
    stage_names = ["raw"]
    if args.ion_mode is not None:
        stage_names.append(f"ion_mode={args.ion_mode}")
    else:
        stage_names.append("ion_mode=all")
    stage_names.append("+filter_spectral_data:metadata")
    stage_names.append("+filter_spectral_data:spectra")

    # Write report
    report_path = outdir / "filtering_report.txt"
    _write_filtering_report(
        raw_counts=raw_counts,
        stage_names=stage_names,
        stage_masks=stage_masks,
        mol_lookup=mol_lookup,
        report_path=report_path,
    )

    # ------------------------------------------------------------------
    # Build per-class, per-stage counts for the filtered summary CSV.
    # One column per filter stage so the user can see where each class loses
    # molecules, not just the final tally.
    # ------------------------------------------------------------------
    stage_col_names = [s.replace("=", "_").replace("+", "after_") for s in stage_names]
    # Normalise names into clean column headers.
    clean_names: list[str] = []
    for s in stage_col_names:
        s = s.replace(" ", "_").replace("-", "_")
        if s.startswith("after_"):
            clean_names.append(s)
        else:
            clean_names.append(f"count_{s}")

    per_stage_counts: dict[str, dict[str, int]] = {
        cn: {} for cn in clean_names
    }

    for stage_idx, stage_set in enumerate(stage_masks):
        col = clean_names[stage_idx]
        for class_idx, class_name in enumerate(FLAT_CLASSES):
            n = sum(
                1
                for ik in stage_set
                if ik in mol_lookup and mol_lookup[ik][class_idx] > 0
            )
            per_stage_counts[col][class_name] = n

    data_cols = {"class_name": list(FLAT_CLASSES)}
    for col in clean_names:
        data_cols[col] = [per_stage_counts[col][cn] for cn in FLAT_CLASSES]

    df_filt = pl.DataFrame(data_cols)
    df_filt = df_filt.sort(
        clean_names[0], descending=True
    )
    filt_csv = outdir / "summary_filtered.csv"
    df_filt.write_csv(filt_csv)
    print(f"Filtered summary (per-stage) written to {filt_csv}")

    # ------------------------------------------------------------------
    # Save per-class spectrum-level parquets (full columns) for both RAW
    # and fully-FILTERED data.  Join class annotations from the unique-mol
    # df onto the spectrum-level dataframes so every spectrum row carries
    # its class membership.
    # ------------------------------------------------------------------
    # Class-only columns from the annotated unique-mol df (one hot per class).
    class_cols = FLAT_CLASSES
    # Build a skinny lookup: {inchikey} → {class cols}
    class_lookup = df.select([inchikey_col] + class_cols)

    # --- RAW spectra ---
    raw_parquet_dir = outdir / "raw_spectra"
    raw_parquet_dir.mkdir(parents=True, exist_ok=True)
    # Join class labels to the unfiltered spectrum-level data.
    spectra_annotated = spectra.join(class_lookup, on=inchikey_col, how="inner")

    print(f"\nSaving RAW per-class spectra to {raw_parquet_dir}/ ...")
    for class_name in FLAT_CLASSES:
        df_class = spectra_annotated.filter(pl.col(class_name) == 1.0)
        n_spectra = df_class.height
        n_mol = df_class[inchikey_col].n_unique()
        if n_spectra > 0:
            pq_path = raw_parquet_dir / f"{class_name}.parquet"
            df_class.write_parquet(pq_path)
            print(f"  - {class_name}: {n_spectra} spectra ({n_mol} mols) → {pq_path}")

    # --- FILTERED spectra ---
    filtered_parquet_dir = outdir / "filtered_spectra"
    filtered_parquet_dir.mkdir(parents=True, exist_ok=True)
    # 'remaining' is the spectrum-level df after all filters (ion mode plus
    # the staged filter_spectral_data calls).
    remaining_annotated = remaining.join(class_lookup, on=inchikey_col, how="inner")

    print(f"\nSaving FILTERED per-class spectra to {filtered_parquet_dir}/ ...")
    for class_name in FLAT_CLASSES:
        df_class = remaining_annotated.filter(pl.col(class_name) == 1.0)
        n_spectra = df_class.height
        n_mol = df_class[inchikey_col].n_unique()
        if n_spectra > 0:
            pq_path = filtered_parquet_dir / f"{class_name}.parquet"
            df_class.write_parquet(pq_path)
            print(f"  - {class_name}: {n_spectra} spectra ({n_mol} mols) → {pq_path}")

    print("\nDone.  Key outputs:")
    print(f"  {summary_csv}           — raw per-class molecule counts")
    print(f"  {filt_csv}   — per-filter-stage counts")
    print(f"  {report_path}     — stage-by-stage breakdown")
    print(f"  {raw_parquet_dir}/       — raw per-class spectra (all columns)")
    print(f"  {filtered_parquet_dir}/  — filtered per-class spectra (all columns)")


if __name__ == "__main__":
    main()
