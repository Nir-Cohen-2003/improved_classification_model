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
from .cv_split_manifest import ALLOCATION_POLICY, CVNativePublication, validate_cv_native_publication

logger = logging.getLogger(__name__)


def validate_cv_base_cache(
    split_dir: Path,
    *,
    expected_folds: int | None = None,
    expected_seed: int | None = None,
    expected_source_digest: str | None = None,
    expected_exclusion_keys_digest: str | None = None,
    expected_allocation_policy: str = ALLOCATION_POLICY,
    expected_allocation_version: str = "numpy.PCG64.array_split-v1",
    digest_batch_size: int = 8192,
) -> CVNativePublication:
    """Compatibility wrapper around the single comprehensive CV validator."""
    return validate_cv_native_publication(
        split_dir,
        expected_folds=expected_folds,
        expected_seed=expected_seed,
        expected_source_digest=expected_source_digest,
        expected_exclusion_keys_digest=expected_exclusion_keys_digest,
        expected_allocation_policy=expected_allocation_policy,
        expected_allocation_version=expected_allocation_version,
        digest_batch_size=digest_batch_size,
    )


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
    *,
    base_split_dir: Path | None = None,
    attested_empty_roles: tuple[str, ...] = (),
) -> dict:
    """
    Validate existing token data files for consistency and schema correctness.

    Operates on the token LMDB format (``full_tokens.lmdb`` / ``{split}.lmdb``)
    and surfaces the ``full_tokens`` key in the returned ``valid`` /
    ``row_counts`` dicts.

    Returns a dictionary with:
        - ``valid``: ``{f"{split}_parquet": bool, f"{split}_lmdb": bool,
          f"{split}_meta": bool, "full_tokens": bool}``
        - ``invalid_reasons``: ``{path_or_key: [errors]}``
        - ``row_counts``: ``{split: int, f"{split}_lmdb": int,
          f"{split}_meta_total": int, "full_tokens": int}``
        - ``logical_empty_splits``: optional val/test splits whose readable
          schemaful base parquet has zero rows; their downstream artifacts must
          be absent and are represented as valid with zero counts.
        - ``needs_full_regeneration``: bool. ``True`` if ``full_tokens``, any
          required base artifact, or any non-empty split LMDB/parquet is invalid.
    """
    validation_result: dict = {
        "valid": {},
        "invalid_reasons": {},
        "row_counts": {},
        "needs_full_regeneration": False,
    }

    formula_length = data_config.formula_length

    # Get fingerprint params for schema generation.
    fp_params: FingerprintParams | None = data_config.fingerprint_params
    n_bits = fp_params.fpSize if fp_params is not None else None

    schema_kwargs = {
        "formula_length": formula_length,
        "n_classes": len(FLAT_CLASSES),
        "n_bits": n_bits,
    }

    # --- base-aware per-split validation: base parquet, target parquet, LMDB, meta ---
    split_dir = base_split_dir if base_split_dir is not None else lmdb_dir.parent
    validation_result["logical_empty_splits"] = []
    split_states = {}
    roles = ("train", "test") if data_config.splitting_method == "list_exclusion" else ("train", "val", "test")
    if data_config.splitting_method == "list_exclusion":
        try:
            from .list_exclusion_manifest import validate_list_exclusion_publication
            validate_list_exclusion_publication(split_dir)
            if (split_dir / "val_base.parquet").exists() or any((lmdb_dir / name).exists() for name in ("val.parquet", "val_meta.json")) or lmdb_paths["val"].exists():
                raise ValueError("validation artifacts are forbidden for list_exclusion")
            validation_result["valid"]["list_exclusion_manifest"] = True
        except (OSError, ValueError, FileNotFoundError, KeyError, TypeError) as exc:
            validation_result["valid"]["list_exclusion_manifest"] = False
            validation_result["invalid_reasons"][str(split_dir)] = [str(exc)]
    for split in roles:
        base_path = split_dir / f"{split}_base.parquet"
        parquet_path = lmdb_dir / f"{split}.parquet"
        lmdb_path = lmdb_paths[split]
        meta_path = lmdb_dir / f"{split}_meta.json"
        base_valid = True
        base_count = None
        if not base_path.is_file():
            base_valid = False
            validation_result["invalid_reasons"][str(base_path)] = [
                "Base parquet does not exist; missing is not an intentional empty split."
            ]
        else:
            try:
                base_schema = pl.scan_parquet(str(base_path)).collect_schema()
                required_base_columns = {"mol_label", "spectrum_id", "base_inchikey", "precursor_mz"}
                missing_base_columns = sorted(required_base_columns - set(base_schema.names()))
                if missing_base_columns:
                    raise ValueError(
                        f"base parquet is missing identity/schema columns {missing_base_columns}; "
                        f"available={base_schema.names()}"
                    )
                base_count = pl.scan_parquet(str(base_path)).select(pl.len()).collect().item()
                if split == "train" and base_count == 0:
                    base_valid = False
                    validation_result["invalid_reasons"][str(base_path)] = [
                        f"Train base parquet is empty (row_count={base_count}); train is required."
                    ]
            except Exception as exc:
                base_valid = False
                validation_result["invalid_reasons"][str(base_path)] = [
                    f"Failed to read base parquet/schema: {exc}"
                ]
        validation_result["valid"][f"{split}_base"] = base_valid
        if base_count is not None:
            validation_result["row_counts"][f"{split}_base"] = base_count
        split_states[split] = (base_valid, base_count)

        canonical_empty = (
            data_config.splitting_method == "list_exclusion"
            and split == "test"
            and split in attested_empty_roles
        )
        logical_empty = base_valid and (base_count == 0 or canonical_empty) and split in ("val", "test")
        if logical_empty and data_config.splitting_method == "list_exclusion" and split == "test":
            validation_result["logical_empty_splits"].append(split)
            validation_result["row_counts"][split] = 0
            validation_result["row_counts"]["test_lmdb"] = 0
            validation_result["row_counts"]["test_meta_total"] = 0
            try:
                if not parquet_path.is_file():
                    raise ValueError(f"Schemaful attested-empty test annotation parquet is missing: {parquet_path}.")
                actual = pl.scan_parquet(str(parquet_path)).collect_schema()
                required = {"spectrum_id", annotation_column_name(train_annotation)}
                if not required.issubset(set(actual.names())):
                    raise ValueError(f"Attested-empty test annotation schema missing {sorted(required-set(actual.names()))}; columns={actual.names()}.")
                if pl.scan_parquet(str(parquet_path)).select(pl.len()).collect().item() != 0:
                    raise ValueError(f"Attested-empty test annotation parquet has rows: path={parquet_path}.")
                if not meta_path.is_file() or json.loads(meta_path.read_text()).get("total") != 0:
                    raise ValueError(f"Attested-empty test metadata missing or nonzero: path={meta_path}.")
                if lmdb_path.exists():
                    raise ValueError(f"Attested-empty test must not have an LMDB: path={lmdb_path}.")
                validation_result["valid"].update({"test_parquet": True, "test_meta": True, "test_lmdb": True})
                validation_result["row_counts"]["test"] = 0
                continue
            except Exception as exc:
                validation_result["valid"].update({"test_parquet": False, "test_meta": False, "test_lmdb": not lmdb_path.exists()})
                validation_result["invalid_reasons"][str(parquet_path)] = [str(exc)]
                continue
        if logical_empty:
            validation_result["logical_empty_splits"].append(split)
            validation_result["row_counts"][split] = 0
            validation_result["row_counts"][f"{split}_lmdb"] = 0
            validation_result["row_counts"][f"{split}_meta_total"] = 0
            for artifact, path in (("parquet", parquet_path), ("lmdb", lmdb_path), ("meta", meta_path)):
                key = f"{split}_{artifact}"
                if path.exists():
                    validation_result["valid"][key] = False
                    validation_result["invalid_reasons"][str(path)] = [
                        f"Stale {artifact} exists beside intentional empty {split} base parquet."
                    ]
                else:
                    validation_result["valid"][key] = True
            continue

        # Non-empty (or invalid) splits retain normal downstream validation.
        if parquet_path.exists():
            try:
                lazy_frame = pl.scan_parquet(str(parquet_path))
                actual_schema = lazy_frame.collect_schema()
                expected_schema = get_split_schema(train_annotation, **schema_kwargs)
                # Schema validation needs only names and dtypes; never collect
                # the full target parquet merely to decide cache validity.
                schema_frame = pl.DataFrame(schema=dict(actual_schema))
                errors = validate_schema(schema_frame, expected_schema, str(parquet_path))
                if errors:
                    validation_result["valid"][f"{split}_parquet"] = False
                    validation_result["invalid_reasons"][str(parquet_path)] = errors
                else:
                    validation_result["valid"][f"{split}_parquet"] = True
                    validation_result["row_counts"][split] = lazy_frame.select(pl.len()).collect().item()
            except Exception as exc:
                validation_result["valid"][f"{split}_parquet"] = False
                validation_result["invalid_reasons"][str(parquet_path)] = [f"Failed to read: {exc}"]
        else:
            validation_result["valid"][f"{split}_parquet"] = False
            validation_result["invalid_reasons"][str(parquet_path)] = ["File does not exist"]

        if lmdb_path.exists():
            try:
                with log_call("_count_token_lmdb_entries", path=str(lmdb_path)):
                    lmdb_count = _count_token_lmdb_entries(lmdb_path)
                validation_result["valid"][f"{split}_lmdb"] = True
                validation_result["row_counts"][f"{split}_lmdb"] = lmdb_count
            except Exception as exc:
                validation_result["valid"][f"{split}_lmdb"] = False
                validation_result["invalid_reasons"][str(lmdb_path)] = [f"Failed to open LMDB: {exc}"]
        else:
            validation_result["valid"][f"{split}_lmdb"] = False
            validation_result["invalid_reasons"][str(lmdb_path)] = ["File does not exist"]

        if meta_path.exists():
            try:
                with open(meta_path, "r") as fh:
                    meta = json.load(fh)
                validation_result["valid"][f"{split}_meta"] = True
                validation_result["row_counts"][f"{split}_meta_total"] = meta.get("total", 0)
            except Exception as exc:
                validation_result["valid"][f"{split}_meta"] = False
                validation_result["invalid_reasons"][str(meta_path)] = [f"Failed to read meta: {exc}"]
        else:
            validation_result["valid"][f"{split}_meta"] = False
            validation_result["invalid_reasons"][str(meta_path)] = ["File does not exist"]

    # --- per-split count consistency (parquet vs LMDB vs meta) ---
    for split in roles:
        parquet_count = validation_result["row_counts"].get(split, 0)
        lmdb_count = validation_result["row_counts"].get(f"{split}_lmdb", 0)
        meta_count = validation_result["row_counts"].get(
            f"{split}_meta_total", 0
        )

        if validation_result["valid"].get(
            f"{split}_parquet", False
        ) and validation_result["valid"].get(f"{split}_lmdb", False):
            if parquet_count != lmdb_count:
                validation_result["valid"][f"{split}_parquet"] = False
                validation_result["valid"][f"{split}_lmdb"] = False
                validation_result["invalid_reasons"][
                    f"{split}_count_mismatch"
                ] = [
                    f"{split}: parquet has {parquet_count} rows, LMDB has {lmdb_count} entries"
                ]
            if meta_count != lmdb_count:
                validation_result["valid"][f"{split}_meta"] = False
                validation_result["valid"][f"{split}_lmdb"] = False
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

    # --- needs_full_regeneration: derive from full_tokens + per-split validity ---
    # If the full token store or any core split LMDB/parquet is invalid, the
    # engine must rebuild from the spectral library.
    if not validation_result["valid"].get("full_tokens", True):
        validation_result["needs_full_regeneration"] = True
    else:
        for split in ["train", "val", "test"]:
            if not validation_result["valid"].get(f"{split}_base", False):
                validation_result["needs_full_regeneration"] = True
                break
            if not validation_result["valid"].get(f"{split}_parquet", True):
                validation_result["needs_full_regeneration"] = True
                break
            if not validation_result["valid"].get(f"{split}_lmdb", True):
                validation_result["needs_full_regeneration"] = True
                break

    return validation_result
