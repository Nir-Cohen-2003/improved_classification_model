import argparse
from pathlib import Path

import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.data.mol_annotation import FLAT_CLASSES, is_all_classes_polars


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


def main():
    parser = argparse.ArgumentParser(description="Generate drug class CSVs.")
    parser.add_argument("--input", type=str, required=True, help="Input parquet file")
    parser.add_argument(
        "--outdir", type=str, default="drug_classes_output", help="Output directory"
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.input}...")
    df = pl.read_parquet(args.input)

    # Use base inchikey to do the unique
    if "base_inchikey" in df.columns:
        print("Using 'base_inchikey' to deduplicate.")
        df = df.unique(subset=["base_inchikey"], maintain_order=False)
    elif "inchikey" in df.columns:
        print("Using 'inchikey' (first 14 chars) to deduplicate.")
        df = df.with_columns(
            pl.col("inchikey").str.slice(0, 14).alias("base_inchikey")
        ).unique(subset=["base_inchikey"], maintain_order=False)
    else:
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
            except:
                return None

        # Determine smiles col first
        smi_col = (
            "smiles"
            if "smiles" in df.columns
            else "SMILES"
            if "SMILES" in df.columns
            else "smiles_pubchem"
        )
        base_inchikeys = [get_base_inchikey(s) for s in df[smi_col]]
        df = df.with_columns(pl.Series("base_inchikey", base_inchikeys))
        df = df.drop_nulls(subset=["base_inchikey"]).unique(
            subset=["base_inchikey"], maintain_order=False
        )

    # Keep only name, smiles and mass
    name_col = None
    for col in ["name", "Name", "NAME"]:
        if col in df.columns:
            name_col = col
            break

    smiles_col = None
    for col in ["smiles", "SMILES", "smiles_pubchem"]:
        if col in df.columns:
            smiles_col = col
            break

    if not name_col or not smiles_col:
        raise ValueError(
            f"Could not find name and smiles columns. Available: {df.columns}"
        )

    # Identify mass column
    mass_col_found = None
    for c in ["precursor_mass", "precursor_mz", "exact_mass", "mw", "PrecursorMZ"]:
        if c in df.columns:
            mass_col_found = c
            break

    if mass_col_found:
        print(f"Using '{mass_col_found}' as mass column.")
        df = df.with_columns(pl.col(mass_col_found).cast(pl.Float64).alias("mass"))
    else:
        print("Mass column not found. Computing exact mass from SMILES...")

        def get_mass(smi):
            if not smi:
                return None
            try:
                mol = Chem.MolFromSmiles(smi)
                return Descriptors.ExactMolWt(mol) if mol else None
            except:
                return None

        df = df.with_columns(
            pl.col(smiles_col)
            .map_elements(get_mass, return_dtype=pl.Float64)
            .alias("mass")
        )

    df = df.select(
        [
            pl.col(name_col).alias("name"),
            pl.col(smiles_col).alias("smiles"),
            pl.col("mass"),
        ]
    )

    # Run the annotation
    print("Running molecular annotation...")
    class_series = is_all_classes_polars(df["smiles"])

    # Add back to dataframe
    df = df.with_columns(class_series.alias("classes"))

    # Create the individual class columns
    class_cols = []
    for i, class_name in enumerate(FLAT_CLASSES):
        # We need to use `list.get` in polars to access array elements
        # Actually it's `arr.get` for polars array, or `list.get` for list
        # Since is_all_classes_polars returns Array dtype: dtype=pl.Array(inner=pl.Float32, shape=(n_classes,))
        col_expr = pl.col("classes").arr.get(i).alias(class_name)
        class_cols.append(col_expr)

    df = df.with_columns(class_cols)

    # Print total histogram and write to file
    mass_dist_path = outdir / "mass_distributions.txt"
    with open(mass_dist_path, "w") as f_mass:
        print_text_histogram(df, "Total Library", file=f_mass)

        # Write individual CSVs and accumulate counts
        counts = {}
        print("Writing individual class CSVs...")
        for class_name in FLAT_CLASSES:
            df_class = (
                df.filter(pl.col(class_name) == 1.0)
                .select(["name", "smiles", "mass"])
                .sort("mass")
            )
            counts[class_name] = len(df_class)

            out_csv = outdir / f"{class_name}.csv"
            df_class.write_csv(out_csv)
            print(f"  - Wrote {len(df_class)} molecules to {out_csv}")
            print_text_histogram(df_class, class_name, file=f_mass)

    print(f"Mass distributions written to {mass_dist_path}")

    # Write summary CSV
    print("Writing summary CSV...")
    df_counts = pl.DataFrame(
        {"class_name": list(counts.keys()), "count": list(counts.values())}
    )
    df_counts = df_counts.sort("count", descending=True)
    summary_csv = outdir / "summary_counts.csv"
    df_counts.write_csv(summary_csv)
    print(f"Summary written to {summary_csv}")

    # Calculate and write overlap matrix
    print("Calculating overlap matrix...")
    overlap_data = {"class_name": FLAT_CLASSES}
    for col_class in FLAT_CLASSES:
        col_data = []
        for row_class in FLAT_CLASSES:
            # Count molecules that are positive for both classes
            overlap = df.filter(
                (pl.col(row_class) == 1.0) & (pl.col(col_class) == 1.0)
            ).height
            col_data.append(overlap)
        overlap_data[col_class] = col_data

    df_overlap = pl.DataFrame(overlap_data)
    overlap_csv = outdir / "overlap_matrix.csv"
    df_overlap.write_csv(overlap_csv)
    print(f"Overlap matrix written to {overlap_csv}")

    # Create a nicely formatted ASCII table
    print("Generating formatted ASCII overlap matrix...")
    txt_path = outdir / "overlap_matrix.txt"

    # Calculate column widths
    max_len_class = max(len(c) for c in FLAT_CLASSES)
    col_width = 5

    with open(txt_path, "w") as f:
        # Header row
        header = f"{'':<{max_len_class}} | " + " | ".join(
            f"{c[:col_width]:<{col_width}}" for c in FLAT_CLASSES
        )
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")

        # Data rows
        for row_idx, row_class in enumerate(FLAT_CLASSES):
            row_str = f"{row_class:<{max_len_class}} | "
            for col_class in FLAT_CLASSES:
                val = overlap_data[col_class][row_idx]
                val_str = str(val) if val > 0 else "."
                row_str += f"{val_str:>{col_width}} | "
            f.write(row_str + "\n")

    print(f"ASCII matrix written to {txt_path}. You can view it with: cat {txt_path}")

    # Write lists of overlapping molecules
    print("Writing overlap lists to CSV...")
    overlap_dir = outdir / "overlaps"
    overlap_dir.mkdir(exist_ok=True)

    for i, class_a in enumerate(FLAT_CLASSES):
        for j in range(i + 1, len(FLAT_CLASSES)):
            class_b = FLAT_CLASSES[j]
            # check if there's overlap in our previously calculated matrix
            overlap_count = overlap_data[class_b][i]

            if overlap_count > 0:
                overlap_df = (
                    df.filter((pl.col(class_a) == 1.0) & (pl.col(class_b) == 1.0))
                    .select(["name", "smiles", "mass"])
                    .sort("mass")
                )
                out_csv = overlap_dir / f"overlap_{class_a}_AND_{class_b}.csv"
                overlap_df.write_csv(out_csv)
                print(
                    f"  - Wrote {len(overlap_df)} overlapping molecules between {class_a} and {class_b} to {out_csv}"
                )


if __name__ == "__main__":
    main()
