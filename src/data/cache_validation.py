import json
import logging
import struct
from pathlib import Path

import lmdb
import polars as pl
from parallel_rdkit.fingerprint import FingerprintParams

from .canonical_mass import (
    CANONICAL_MASS_POLICY_VERSION,
    add_canonical_mass,
    validate_persisted_canonical_mass,
)
from .logging_utils import log_call, log_function
from .mol_annotation import FLAT_CLASSES, annotation_column_name
from .schemas import get_split_schema, validate_schema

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
    split_dir = lmdb_dir.parent
    validation_result["logical_empty_splits"] = []
    split_states = {}
    for split in ["train", "val", "test"]:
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
                base_frame = pl.read_parquet(base_path)
                required_base_columns = {"mol_label", "spectrum_id", "base_inchikey", "precursor_mz"}
                missing_base_columns = sorted(required_base_columns - set(base_frame.columns))
                if missing_base_columns:
                    raise ValueError(
                        f"base parquet is missing identity/schema columns {missing_base_columns}; "
                        f"available={base_frame.columns}"
                    )
                base_count = base_frame.height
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

        logical_empty = base_valid and base_count == 0 and split in ("val", "test")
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
                frame = pl.read_parquet(parquet_path)
                expected_schema = get_split_schema(train_annotation, **schema_kwargs)
                errors = validate_schema(frame, expected_schema, str(parquet_path))
                if errors:
                    validation_result["valid"][f"{split}_parquet"] = False
                    validation_result["invalid_reasons"][str(parquet_path)] = errors
                else:
                    validation_result["valid"][f"{split}_parquet"] = True
                    validation_result["row_counts"][split] = len(frame)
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
    for split in ["train", "val", "test"]:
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


def preflight_existing_split_dir(
    split_dir: Path,
    universal_policy_fingerprint: str,
    *,
    required_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict:
    """Read-only semantic preflight for externally supplied split artifacts."""
    split_dir = Path(split_dir).resolve()
    manifest = split_dir.parent / "universal_class_policy.json"
    if not manifest.is_file():
        raise ValueError(
            f"Existing split directory {split_dir} has no universal class policy marker "
            f"at {manifest}; legacy/unmarked caches must be rebuilt."
        )
    try:
        with manifest.open("r") as handle:
            payload = json.load(handle)
    except Exception as exc:
        raise ValueError(f"Cannot read universal policy marker {manifest}: {exc}") from exc
    if payload.get("schema") != CANONICAL_MASS_POLICY_VERSION:
        raise ValueError(
            f"Existing split policy marker {manifest} has incompatible canonical mass "
            f"schema={payload.get('schema')!r}; expected {CANONICAL_MASS_POLICY_VERSION!r}."
        )
    stored = payload.get("fingerprint")
    if stored != universal_policy_fingerprint:
        raise ValueError(
            f"Existing split policy mismatch at {manifest}: stored fingerprint={stored!r}, "
            f"active fingerprint={universal_policy_fingerprint!r}."
        )
    missing = [
        str(split_dir / f"{name}_base.parquet")
        for name in required_splits
        if not (split_dir / f"{name}_base.parquet").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Existing split directory {split_dir} is missing required base parquet files: {missing}."
        )

    # External splits are read-only. Require precursor_mz and a persisted
    # canonical value so the active policy can be independently verified.
    for split_name in required_splits:
        path = split_dir / f"{split_name}_base.parquet"
        frame = pl.read_parquet(path)
        if "precursor_mz" not in frame.columns:
            raise ValueError(
                f"Existing split {path} has no precursor_mz column; its canonical_mass "
                "is unverifiable and the read-only cache must be rebuilt."
            )
        if "canonical_mass" not in frame.columns:
            raise ValueError(
                f"Existing split {path} has precursor_mz but no persisted canonical_mass; "
                "read-only cache must be rebuilt."
            )
        if frame.height == 0:
            missing_identity = sorted({"mol_label", "smiles"} - set(frame.columns))
            if missing_identity:
                raise ValueError(
                    f"Existing empty split {path} is missing required identity columns "
                    f"{missing_identity}; schema={frame.schema}."
                )
        validate_persisted_canonical_mass(
            frame, context=f"Existing split {path} persisted canonical_mass"
        )
        if frame.height == 0:
            if split_name == "train":
                raise ValueError(
                    f"Existing split {path} is empty (row_count=0); train must be non-empty."
                )
            # Empty optional artifacts still prove policy/schema provenance;
            # there are no persisted values to compare against the policy.
            continue
        expected = (
            add_canonical_mass(frame.drop("canonical_mass"))
            .select(["mol_label", "canonical_mass"])
            .unique("mol_label", maintain_order=True)
        )
        stored_mass = frame.select(["mol_label", "canonical_mass"]).unique(
            "mol_label", maintain_order=True
        )
        mismatch = stored_mass.join(expected, on="mol_label", suffix="_expected").filter(
            ~pl.col("canonical_mass").eq_missing(pl.col("canonical_mass_expected"))
        )
        if mismatch.height:
            raise ValueError(
                f"Existing split {path} has canonical_mass inconsistent with the "
                f"minimum precursor_mz policy; sample={mismatch.head(5).to_dicts()}"
            )
    return {"split_dir": split_dir, "manifest": manifest, "fingerprint": stored}
