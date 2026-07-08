"""Create a 1000-spectra test dataset for the CUDAGraph smoke test.

Reads the spectral library configured in `configs/pretrain_encoder/data.yaml`,
filters rows with non-null `collision_energy_NCE` (required by the metadata
filter), samples exactly 1000 rows with a fixed seed, and writes
`test_1000.parquet` to the project root.
"""

from pathlib import Path

import polars as pl
import yaml


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_config_path = project_root / "configs" / "pretrain_encoder" / "data.yaml"

    with open(data_config_path) as fh:
        cfg = yaml.safe_load(fh)

    spectral_library_path = project_root / cfg["data_config"]["spectral_library_path"]
    output_path = project_root / "test_1000.parquet"

    print(f"[create_test_dataset_1000] Reading {spectral_library_path} ...")
    df = pl.read_parquet(spectral_library_path)
    print(f"[create_test_dataset_1000] Loaded {df.height} rows.")

    # The metadata filter rejects rows with null collision_energy_NCE.
    df = df.filter(pl.col("collision_energy_NCE").is_not_null())
    print(f"[create_test_dataset_1000] {df.height} rows after non-null NCE filter.")

    n = 1000
    if df.height > n:
        df = df.sample(n=n, seed=42, shuffle=True)

    df.write_parquet(output_path)
    print(f"[create_test_dataset_1000] Wrote {df.height} rows to {output_path}")


if __name__ == "__main__":
    main()
