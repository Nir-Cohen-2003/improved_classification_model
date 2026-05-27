"""Deduplicate PubChem parquet by MS-Ready InChIKey, keeping the lowest mass > 50.

Reads a PubChem parquet lazily in batches, computes MS-Ready SMILES and InChIKey
via parallel_rdkit, filters invalid/inorganic entries and mass <= 50, then
deduplicates by InChIKey keeping the lowest monoisotopic mass per key.
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import polars as pl
from parallel_rdkit import msready_inchi_inchikey_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/pubchem_sorted.parquet"),
        help="Input PubChem parquet file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output parquet file path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1_000_000,
        help="Number of rows to process per batch (default: 1_000_000).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help="Directory for intermediate batch parquet files. Auto-created if omitted.",
    )
    parser.add_argument(
        "--smiles-col",
        type=str,
        default="SMILES",
        help="Name of the SMILES column (default: SMILES).",
    )
    parser.add_argument(
        "--mass-col",
        type=str,
        default="monoisotopic_mass",
        help="Name of the mass column (default: monoisotopic_mass).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input parquet not found: {args.input}")

    # -----------------------------------------------------------------------
    # Phase 1: lazy scan + batchwise MS-Ready / InChIKey computation
    # -----------------------------------------------------------------------
    # parallel_rdkit is internally parallel and must NOT be called inside
    # pl.col(...).map_batches(...). We stream batches eagerly instead.
    lf = pl.scan_parquet(str(args.input)).filter(
        pl.col(args.smiles_col).is_not_null() & pl.col(args.mass_col).is_not_null()
    )

    total = lf.select(pl.len()).collect().item()
    print(f"Total rows after null filter: {total:,}")

    if total == 0:
        print("No rows to process. Exiting.")
        sys.exit(0)

    temp_dir = (
        Path(tempfile.mkdtemp(prefix="pubchem_msready_"))
        if args.temp_dir is None
        else args.temp_dir
    )
    temp_dir.mkdir(parents=True, exist_ok=True)

    try:
        valid_rows = 0
        batch_idx = 0

        for start in range(0, total, args.batch_size):
            end = min(start + args.batch_size, total)
            print(f"Batch {batch_idx} | rows {start:,}-{end:,} ...")

            batch_df = lf.slice(start, args.batch_size).collect(engine="streaming")
            smiles_list = batch_df[args.smiles_col].to_list()

            msready_list, inchi_list, inchikey_list = msready_inchi_inchikey_parallel(
                smiles_list
            )

            batch_df = batch_df.with_columns(
                pl.Series("msready_smiles", msready_list),
                pl.Series("msready_inchi", inchi_list),
                pl.Series("msready_inchikey", inchikey_list),
            )

            # Keep only valid MS-Ready organic molecules with mass > 50
            batch_df = batch_df.filter(
                (pl.col("msready_smiles") != "")
                & (pl.col("msready_smiles") != "<INORGANIC>")
                & (pl.col(args.mass_col) > 50.0)
            )

            if batch_df.height > 0:
                batch_path = temp_dir / f"batch_{batch_idx:06d}.parquet"
                batch_df.write_parquet(batch_path, compression="zstd")
                valid_rows += batch_df.height
                print(f"  -> kept {batch_df.height:,} rows ({batch_path.name})")
            else:
                print(f"  -> no valid rows in batch.")

            batch_idx += 1

        print(f"\nBatch processing complete. {valid_rows:,} valid rows retained.")

        if valid_rows == 0:
            print("Nothing to deduplicate. Exiting without writing output.")
            sys.exit(0)

        # -------------------------------------------------------------------
        # Phase 2: lazy dedup by msready_inchikey, keeping lowest mass
        # -------------------------------------------------------------------
        print("Streaming deduplication by msready_inchikey ...")
        dedup_lf = pl.scan_parquet(str(temp_dir / "*.parquet"))

        # For each InChIKey group, sort by mass ascending and keep the first row.
        # sink_parquet runs entirely in streaming mode so the intermediate
        # result never has to fit in memory.
        (
            dedup_lf.group_by("msready_inchikey")
            .agg(pl.all().sort_by(args.mass_col).first())
            .sink_parquet(str(args.output), compression="zstd")
        )

        final_count = (
            pl.scan_parquet(str(args.output)).select(pl.len()).collect().item()
        )
        print(f"Done. {final_count:,} unique molecules written to {args.output}")

    finally:
        if args.temp_dir is None:
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            print(f"Intermediate batch files retained in: {temp_dir}")


if __name__ == "__main__":
    main()
