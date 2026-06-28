import json
import logging
import struct
from pathlib import Path

import lmdb
import polars as pl
from parallel_rdkit.fingerprint import FingerprintParams

from .logging_utils import log_call, log_function
from .mol_annotation import FLAT_CLASSES, annotation_column_name
from .schemas import get_split_schema, validate_schema
from .graph_dataloader import LMDBGraphDataset

logger = logging.getLogger(__name__)


def _count_token_lmdb_entries(lmdb_path: Path) -> int:
    """Open a token LMDB read-only and read the ``__len__`` key.

    The token LMDB format writes ``__len__`` as a packed little-endian int64
    (see :mod:`src.data.lmdb_token_ops`), not pickle. The helper closes the
    env before returning, so it is safe to call repeatedly during validation.
    """
    env = lmdb.open(
        str(lmdb_path),
        map_size=2**40,
        subdir=False,
        readonly=True,
        lock=False,
    )
    try:
        with env.begin() as txn:
            raw = txn.get(b"__len__")
        if raw is None:
            raise ValueError(
                f"Token LMDB at '{lmdb_path}' is missing the __len__ key."
            )
        return int(struct.unpack("<q", raw)[0])
    finally:
        env.close()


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


@log_function
def validate_existing_token_data(
    lmdb_dir: Path,
    lmdb_paths: dict,
    full_tokens_path: Path,
    data_config,
    train_annotation: str,
) -> dict:
    """
    Validate existing token data files for consistency and schema correctness.

    Mirrors the contract of :func:`validate_existing_data` but is wired against
    the token LMDB format (``full_tokens.lmdb`` / ``{split}.lmdb``) and the
    ``full_tokens`` key in the returned ``valid`` / ``row_counts`` dicts.

    Returns a dictionary with:
        - ``valid``: ``{f"{split}_parquet": bool, f"{split}_lmdb": bool,
          f"{split}_meta": bool, "full_tokens": bool}``
        - ``invalid_reasons``: ``{path_or_key: [errors]}``
        - ``row_counts``: ``{split: int, f"{split}_lmdb": int,
          f"{split}_meta_total": int, "full_tokens": int}``
        - ``needs_full_regeneration``: bool. ``True`` if ``full_tokens`` is
          invalid or any core split LMDB/parquet is invalid.
    """
    validation_result: dict = {
        "valid": {},
        "invalid_reasons": {},
        "row_counts": {},
        "needs_full_regeneration": False,
    }

    formula_length = data_config.formula_length

    # Get fingerprint params for schema generation (mirrors validate_existing_data).
    fp_params: FingerprintParams | None = data_config.fingerprint_params
    n_bits = fp_params.fpSize if fp_params is not None else None

    schema_kwargs = {
        "formula_length": formula_length,
        "n_classes": len(FLAT_CLASSES),
        "n_bits": n_bits,
    }

    # --- per-split validation: parquet, LMDB, meta ---
    for split in ["train", "val", "test"]:
        parquet_path = lmdb_dir / f"{split}.parquet"
        lmdb_path = lmdb_paths[split]
        meta_path = lmdb_dir / f"{split}_meta.json"

        # Validate split parquet (same schema logic as validate_existing_data).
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

        # Validate split LMDB by counting entries (token format: little-endian int64).
        if lmdb_path.exists():
            try:
                with log_call("_count_token_lmdb_entries", path=str(lmdb_path)):
                    lmdb_count = _count_token_lmdb_entries(lmdb_path)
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

        # Validate split meta JSON (same shape as validate_existing_data).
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

    # --- per-split count consistency (parquet vs LMDB vs meta) ---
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

    # --- full_tokens.lmdb (source of all token records) ---
    if full_tokens_path.exists():
        try:
            with log_call(
                "_count_token_lmdb_entries(full_tokens)", path=str(full_tokens_path)
            ):
                full_tokens_count = _count_token_lmdb_entries(full_tokens_path)
            validation_result["valid"]["full_tokens"] = True
            validation_result["row_counts"]["full_tokens"] = full_tokens_count
        except Exception as e:
            validation_result["valid"]["full_tokens"] = False
            validation_result["invalid_reasons"][str(full_tokens_path)] = [
                f"Failed to open full_tokens LMDB: {e}"
            ]
    else:
        validation_result["valid"]["full_tokens"] = False
        validation_result["invalid_reasons"][str(full_tokens_path)] = [
            "File does not exist"
        ]

    # --- needs_full_regeneration: same heuristic as validate_existing_data ---
    # If the full token store or any core split LMDB/parquet is invalid, the
    # engine must rebuild from the spectral library.
    if not validation_result["valid"].get("full_tokens", True):
        validation_result["needs_full_regeneration"] = True
    else:
        for split in ["train", "val", "test"]:
            if not validation_result["valid"].get(f"{split}_parquet", True):
                validation_result["needs_full_regeneration"] = True
                break
            if not validation_result["valid"].get(f"{split}_lmdb", True):
                validation_result["needs_full_regeneration"] = True
                break

    return validation_result
