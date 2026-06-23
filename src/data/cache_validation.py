import json
import logging
from pathlib import Path

import polars as pl
from parallel_rdkit.fingerprint import FingerprintParams

from .logging_utils import log_call, log_function
from .mol_annotation import FLAT_CLASSES, annotation_column_name
from .schemas import get_split_schema, validate_schema
from .graph_dataloader import LMDBGraphDataset

logger = logging.getLogger(__name__)


@log_function
def validate_existing_data(
    lmdb_dir: Path,
    lmdb_paths: dict,
    full_graphs_path: Path,
    data_config,
    train_annotation: str,
) -> dict:
    """
    Validate existing data files for consistency and schema correctness.

    Returns a dictionary with:
        - 'valid': dict mapping file types to boolean (True if valid)
        - 'invalid_reasons': dict mapping file paths to list of error messages
        - 'row_counts': dict mapping split names to row counts
        - 'needs_full_regeneration': bool (True if core graph/split files are invalid)
    """
    validation_result = {
        "valid": {},
        "invalid_reasons": {},
        "row_counts": {},
        "needs_full_regeneration": False,
    }

    formula_length = data_config.formula_length

    # Get fingerprint params for schema generation
    fp_params: FingerprintParams | None = data_config.fingerprint_params
    n_bits = fp_params.fpSize if fp_params is not None else None

    schema_kwargs = {
        "formula_length": formula_length,
        "n_classes": len(FLAT_CLASSES),
        "n_bits": n_bits,
    }

    # Validate split parquets and their corresponding LMDB files
    splits = ["train", "val", "test"]
    for split in splits:
        parquet_path = lmdb_dir / f"{split}.parquet"
        lmdb_path = lmdb_paths[split]
        meta_path = lmdb_dir / f"{split}_meta.json"

        # Validate parquet
        if parquet_path.exists():
            try:
                df = pl.read_parquet(parquet_path)
                expected_schema = get_split_schema(
                    train_annotation, **schema_kwargs
                )
                errors = validate_schema(df, expected_schema, str(parquet_path))
                if errors:
                    validation_result["valid"][f"{split}_parquet"] = False
                    validation_result["invalid_reasons"][str(parquet_path)] = errors
                else:
                    validation_result["valid"][f"{split}_parquet"] = True
                    validation_result["row_counts"][split] = len(df)
            except Exception as e:
                validation_result["valid"][f"{split}_parquet"] = False
                validation_result["invalid_reasons"][str(parquet_path)] = [
                    f"Failed to read: {e}"
                ]
        else:
            validation_result["valid"][f"{split}_parquet"] = False
            validation_result["invalid_reasons"][str(parquet_path)] = [
                "File does not exist"
            ]

        # Validate LMDB file (check if it exists and can be opened)
        if lmdb_path.exists():
            try:
                # Try to open and count entries
                with log_call(
                    "LMDBGraphDataset.open(split_lmdb)", path=str(lmdb_path)
                ):
                    temp_dataset = LMDBGraphDataset(str(lmdb_path), readonly=True)
                lmdb_count = len(temp_dataset)
                validation_result["valid"][f"{split}_lmdb"] = True
                validation_result["row_counts"][f"{split}_lmdb"] = lmdb_count
            except Exception as e:
                validation_result["valid"][f"{split}_lmdb"] = False
                validation_result["invalid_reasons"][str(lmdb_path)] = [
                    f"Failed to open LMDB: {e}"
                ]
        else:
            validation_result["valid"][f"{split}_lmdb"] = False
            validation_result["invalid_reasons"][str(lmdb_path)] = [
                "File does not exist"
            ]

        # Validate meta JSON
        if meta_path.exists():
            try:
                with open(meta_path, "r") as fh:
                    meta = json.load(fh)
                validation_result["valid"][f"{split}_meta"] = True
                validation_result["row_counts"][f"{split}_meta_total"] = meta.get(
                    "total", 0
                )
            except Exception as e:
                validation_result["valid"][f"{split}_meta"] = False
                validation_result["invalid_reasons"][str(meta_path)] = [
                    f"Failed to read meta: {e}"
                ]
        else:
            validation_result["valid"][f"{split}_meta"] = False
            validation_result["invalid_reasons"][str(meta_path)] = [
                "File does not exist"
            ]

    # Check row count consistency
    # Check parquet-LMDB count consistency for each split
    for split in ["train", "test"]:  # val is optional
        parquet_count = validation_result["row_counts"].get(split, 0)
        lmdb_count = validation_result["row_counts"].get(f"{split}_lmdb", 0)
        meta_count = validation_result["row_counts"].get(
            f"{split}_meta_total", 0
        )

        if validation_result["valid"].get(
            f"{split}_parquet", False
        ) and validation_result["valid"].get(f"{split}_lmdb", False):
            if parquet_count != lmdb_count:
                validation_result["invalid_reasons"][
                    f"{split}_count_mismatch"
                ] = [
                    f"{split}: parquet has {parquet_count} rows, LMDB has {lmdb_count} entries"
                ]
            if meta_count != lmdb_count:
                validation_result["invalid_reasons"][
                    f"{split}_meta_mismatch"
                ] = [
                    f"{split}: meta.json has total={meta_count}, LMDB has {lmdb_count} entries"
                ]

    # Validate full_graphs.lmdb (source of all graphs)
    if full_graphs_path.exists():
        try:
            with log_call(
                "LMDBGraphDataset.open(full_graphs)", path=str(full_graphs_path)
            ):
                temp_dataset = LMDBGraphDataset(
                    str(full_graphs_path), readonly=True
                )
            full_graphs_count = len(temp_dataset)
            validation_result["valid"]["full_graphs"] = True
            validation_result["row_counts"]["full_graphs"] = full_graphs_count

            # full_graphs.lmdb is the unfiltered library. We do NOT validate
            # drop ratios against the dataset — that is not a true invariant.
        except Exception as e:
            validation_result["valid"]["full_graphs"] = False
            validation_result["invalid_reasons"][str(full_graphs_path)] = [
                f"Failed to open full_graphs LMDB: {e}"
            ]
    else:
        validation_result["valid"]["full_graphs"] = False
        validation_result["invalid_reasons"][str(full_graphs_path)] = [
            "File does not exist"
        ]

    return validation_result


@log_function
def delete_split_files(
    lmdb_dir: Path, lmdb_paths: dict, split: str, delete_lmdb: bool = True
):
    """Delete files for a specific split to allow granular regeneration."""
    files_to_delete = [
        lmdb_dir / f"{split}.parquet",
        lmdb_dir / f"{split}_meta.json",
    ]
    if delete_lmdb:
        files_to_delete.append(lmdb_paths[split])

    for file_path in files_to_delete:
        if file_path.exists():
            try:
                if file_path.is_dir():
                    import shutil

                    with log_call("shutil.rmtree", path=str(file_path)):
                        shutil.rmtree(file_path)
                else:
                    file_path.unlink()
                print(f"[cache_validation] Deleted: {file_path}")
            except Exception as e:
                print(
                    f"[cache_validation] Warning: Failed to delete {file_path}: {e}"
                )
