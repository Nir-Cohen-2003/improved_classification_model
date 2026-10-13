import hashlib
import json
import os
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path

import polars as pl

from .canonical_mass import CANONICAL_MASS_POLICY_VERSION
from .class_mass_policy import (
    target_policy_fingerprint,
    universal_policy_fingerprint,
    validate_configured_mass_values,
)
from .logging_utils import log_function
from .mol_annotation import CLASS_TO_TOPLEVEL, EMBEDDING_DIMS, FLAT_CLASSES
from .split_manifest import SCHEMA as BITBIRCH_SPLIT_SCHEMA, read_and_validate as validate_split_manifest
from .ood_split_metadata import validate_ood_cache
from .cv_split_manifest import load_cv_exclusion_keys, SCHEMA as CV_SPLIT_SCHEMA
from .exclusion_list import load_exclusion_keys
from .list_exclusion_manifest import SCHEMA as LIST_EXCLUSION_SCHEMA, sha256_file, validate_list_exclusion_publication


def get_target_dir_name(train_annotation: str, data_config) -> str:
    """Compute target identity separately from reusable graph/split identity."""
    validate_configured_mass_values(data_config)
    if train_annotation == "fingerprint":
        params = data_config.fingerprint_params
        if params is None:
            raise ValueError(
                "train_annotation='fingerprint' requires data_config.fingerprint_params"
            )
        if is_dataclass(params):
            fp_dict = asdict(params)
        else:
            fp_dict = str(params)
        fp_hash = hashlib.md5(
            json.dumps(fp_dict, sort_keys=True, default=str).encode()
        ).hexdigest()[:8]
        return f"fingerprint_{fp_hash}"
    elif train_annotation == "all_classes":
        class_hash = hashlib.md5(
            json.dumps(sorted(set(FLAT_CLASSES))).encode()
        ).hexdigest()[:8]
        policy_hash = target_policy_fingerprint(
            data_config, "all_classes", FLAT_CLASSES, CLASS_TO_TOPLEVEL
        )[:8]
        return f"all_classes_{class_hash}_{policy_hash}"
    elif train_annotation == "class":
        class_name = data_config.target_class
        if class_name is None:
            raise ValueError(
                "train_annotation='class' requires data_config.target_class"
            )
        policy_hash = target_policy_fingerprint(
            data_config, "class", FLAT_CLASSES, CLASS_TO_TOPLEVEL, class_name
        )[:8]
        return f"{class_name}_{policy_hash}"
    elif train_annotation in EMBEDDING_DIMS:
        return train_annotation
    else:
        # Legacy: direct class name or unknown annotation
        return train_annotation


def get_split_dir_name(data_config, test_fraction: float, val_fraction: float) -> str:
    """Compute the splitting subdirectory name (named, not hashed)."""
    method = data_config.splitting_method
    seed = data_config.splitting_seed
    if method == "list_exclusion":
        if not data_config.exclusion_list_csv:
            raise ValueError("list_exclusion split naming requires exclusion_list_csv; got None.")
        source = Path(data_config.spectral_library_path)
        if not source.is_file():
            raise FileNotFoundError(f"list_exclusion split naming requires readable spectral source bytes: path={source}.")
        _keys, audit = load_exclusion_keys(data_config.exclusion_list_csv, method="list_exclusion")
        source_digest = sha256_file(source)
        return f"list_exclusion_{LIST_EXCLUSION_SCHEMA}_{audit.key_set_digest[:12]}_{source_digest[:12]}"
    if method == "list_exclude_cv":
        if not data_config.exclusion_list_csv:
            raise ValueError("list_exclude_cv split naming requires exclusion_list_csv; got None.")
        _keys, audit = load_cv_exclusion_keys(data_config.exclusion_list_csv)
        if isinstance(data_config.cv_folds, bool) or not isinstance(data_config.cv_folds, int) or data_config.cv_folds < 2:
            raise ValueError(f"list_exclude_cv split naming requires cv_folds >= 2; got {data_config.cv_folds!r}.")
        return f"{method}_k{data_config.cv_folds}_seed{seed}_{CV_SPLIT_SCHEMA}_{audit.key_set_digest[:12]}"
    base = f"{method}_{test_fraction}_{val_fraction}_{seed}"
    bitbirch_payload = {
        "negative_contract": "primary-class-v2",
        "threshold": data_config.bitbirch_threshold,
        "fp_kind": data_config.bitbirch_fp_kind,
        "fp_size": data_config.bitbirch_fp_size,
        "branching_factor": data_config.bitbirch_branching_factor,
        "tolerance": data_config.bitbirch_tolerance,
    }
    bitbirch_hash = hashlib.md5(
        json.dumps(bitbirch_payload, sort_keys=True).encode()
    ).hexdigest()[:8]
    if method == "bitbirch_stratified":
        return f"{base}_{BITBIRCH_SPLIT_SCHEMA}_{bitbirch_hash}"
    if method == "bitbirch_ood" and data_config.ood_class_pairs:
        # Preserve direction, outer order, and duplicate pair occurrences.
        pairs_key = json.dumps(
            {"schema": "directed-ordered-ood-pairs-v2",
             "pairs": data_config.ood_class_pairs,
             "bitbirch": bitbirch_payload},
            sort_keys=True,
        )
        ood_hash = hashlib.md5(pairs_key.encode()).hexdigest()[:8]
        return f"{base}_{ood_hash}"
    return f"{base}_{bitbirch_hash}"


def _token_graph_dir(
    base_lmdb_dir: Path, data_config, spectral_library_path: Path
) -> Path:
    """Return the token graph directory without touching the filesystem."""
    universal_hash = universal_policy_fingerprint(
        data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
    )[:12]
    token_payload = {
        "spectral_library_path": str(spectral_library_path.resolve()),
        "formula_length": data_config.formula_length,
        "token_feature_spec": data_config.token_feature_spec,
        "ion_mode": data_config.filter_ion_mode,
        "filter_collision_energy": data_config.filter_collision_energy,
        "universal_mass_policy": universal_hash,
        "canonical_mass_policy": CANONICAL_MASS_POLICY_VERSION,
    }
    token_fingerprint = hashlib.sha256(
        json.dumps(token_payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    return base_lmdb_dir.resolve() / f"tokens_{token_fingerprint}"


def resolve_requested_split_dir(
    base_lmdb_dir: Path | str,
    data_config,
    spectral_library_path: Path | str,
) -> Path:
    """Resolve the active split path without creating or inspecting anything.

    The path is derived from the same token fingerprint and split naming used
    by :func:`select_or_create_run_dir`; arbitrary external split directories
    are intentionally unsupported.
    """
    base_lmdb = Path(base_lmdb_dir)
    spectral_path = Path(spectral_library_path)
    graph_dir = _token_graph_dir(base_lmdb, data_config, spectral_path)
    return (
        graph_dir
        / get_split_dir_name(
            data_config, data_config.test_fraction, data_config.val_fraction
        )
    ).resolve()


def _saved_split_path(data_config: dict, path_root: Path) -> Path:
    """Resolve a split path only from complete canonical provenance."""
    if "existing_split_dir" in data_config:
        raise ValueError(
            "Saved provenance contains removed data_config.existing_split_dir; "
            "external split-directory bypasses require migration to canonical BitBirch provenance."
        )

    base_value = data_config.get("lmdb_dir")
    if base_value is None:
        base_lmdb = path_root / "data" / "lmdb_splits"
    elif isinstance(base_value, str) and base_value:
        base_lmdb = Path(base_value)
        if not base_lmdb.is_absolute():
            base_lmdb = path_root / base_lmdb
    else:
        raise ValueError(
            f"Saved data_config.lmdb_dir must be a non-empty string or null; got {base_value!r}."
        )
    spectral = data_config.get("spectral_library_path")
    if not isinstance(spectral, str) or not spectral:
        raise ValueError(
            "Saved provenance is inadequate to resolve split directory: "
            f"data_config.spectral_library_path must be a non-empty string, got {spectral!r}."
        )
    spectral_path = Path(spectral)
    if not spectral_path.is_absolute():
        spectral_path = path_root / spectral_path
    from types import SimpleNamespace
    universal_hash = universal_policy_fingerprint(
        SimpleNamespace(**data_config), FLAT_CLASSES, CLASS_TO_TOPLEVEL
    )[:12]
    token_payload = {
        "spectral_library_path": str(spectral_path.resolve()),
        "formula_length": data_config.get("formula_length"),
        "token_feature_spec": data_config.get("token_feature_spec"),
        "ion_mode": data_config.get("filter_ion_mode"),
        "filter_collision_energy": data_config.get("filter_collision_energy"),
        "universal_mass_policy": universal_hash,
        "canonical_mass_policy": CANONICAL_MASS_POLICY_VERSION,
    }
    token_fingerprint = hashlib.sha256(
        json.dumps(token_payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    graph_dir = base_lmdb / f"tokens_{token_fingerprint}"
    saved_config = dict(data_config)
    saved_config["spectral_library_path"] = str(spectral_path.resolve())
    if saved_config.get("exclusion_list_csv"):
        exclusion = Path(saved_config["exclusion_list_csv"])
        if not exclusion.is_absolute():
            exclusion = path_root / exclusion
        saved_config["exclusion_list_csv"] = str(exclusion.resolve())
    return (
        graph_dir / get_split_dir_name(
            SimpleNamespace(**saved_config),
            data_config["test_fraction"],
            data_config["val_fraction"],
        )
    ).resolve()


def _bitbirch_manifest_config(data_config: dict) -> dict:
    required = (
        "splitting_seed", "test_fraction", "val_fraction", "bitbirch_threshold",
        "bitbirch_fp_kind", "bitbirch_fp_size", "bitbirch_branching_factor",
        "bitbirch_tolerance",
    )
    missing = [field for field in required if field not in data_config]
    if missing:
        raise ValueError(
            f"BitBirch split provenance is missing assignment-affecting config fields: "
            f"missing={missing}, data_config_keys={sorted(data_config)}."
        )
    return {
        "seed": int(data_config["splitting_seed"]),
        "test_fraction": float(data_config["test_fraction"]),
        "validate_fraction": float(data_config["val_fraction"]),
        "bitbirch_threshold": float(data_config["bitbirch_threshold"]),
        "bitbirch_fp_kind": data_config["bitbirch_fp_kind"],
        "bitbirch_fp_size": int(data_config["bitbirch_fp_size"]),
        "bitbirch_branching_factor": int(data_config["bitbirch_branching_factor"]),
        "bitbirch_tolerance": float(data_config["bitbirch_tolerance"]),
    }

def _complete_base_dir(path: Path) -> bool:
    """Require readable, schemaful base files with non-empty train."""
    if not path.is_dir():
        return False
    for split in ("train", "val", "test"):
        parquet_path = path / f"{split}_base.parquet"
        if not parquet_path.is_file():
            return False
        lazy_frame = None
        try:
            lazy_frame = pl.scan_parquet(str(parquet_path))
            if not lazy_frame.collect_schema().names():
                return False
            if split == "train" and lazy_frame.select(pl.len()).collect().item() <= 0:
                return False
        except Exception:
            return False
        finally:
            del lazy_frame
    return True


def _complete_list_exclusion_dir(path: Path) -> bool:
    try:
        validate_list_exclusion_publication(path)
    except (OSError, ValueError, FileNotFoundError, KeyError, TypeError):
        return False
    return True


def is_complete_base_split(path: Path, splitting_method: str | None = None) -> bool:
    """Return whether ``path`` contains a complete readable base split."""
    resolved = path.resolve()
    if splitting_method == "list_exclusion" or (resolved / "list_exclusion_manifest.json").is_file():
        return _complete_list_exclusion_dir(resolved)
    return _complete_base_dir(resolved)


def get_complete_bitbirch_split_cache_candidates(
    data_config: dict,
    training_config: dict,
    *,
    path_root: Path | None = None,
) -> tuple[Path, ...]:
    """Return only the exact active, manifest-backed BitBirch cache."""
    if not isinstance(data_config, dict) or not isinstance(training_config, dict):
        raise ValueError(
            "Saved provenance must contain object-valued data_config and training_config; "
            f"got data_config={type(data_config).__name__}, training_config={type(training_config).__name__}."
        )
    root = (path_root or Path.cwd()).resolve()
    split_dir = _saved_split_path(data_config, root)
    if data_config.get("splitting_method") == "bitbirch_ood":
        if not _complete_base_dir(split_dir):
            return ()
        try:
            validate_ood_cache(split_dir, data_config)
        except (OSError, ValueError, FileNotFoundError, KeyError, TypeError):
            return ()
        return (split_dir,)
    if data_config.get("splitting_method") != "bitbirch_stratified":
        return ()
    if not split_dir.name.endswith(f"_{BITBIRCH_SPLIT_SCHEMA}"):
        return ()
    if not _complete_base_dir(split_dir) or not (split_dir / "split_manifest.json").is_file():
        return ()
    try:
        validate_split_manifest(split_dir, expected_config=_bitbirch_manifest_config(data_config))
    except (OSError, ValueError, FileNotFoundError):
        return ()
    return (split_dir,)


def resolve_split_dir_from_saved_configs(
    data_config: dict,
    training_config: dict,
    *,
    path_root: Path | None = None,
    selected_split_dir: Path | None = None,
) -> Path:
    """Resolve a previously-created split directory without creating anything.

    This mirrors :func:`select_or_create_run_dir`'s naming inputs, but is deliberately
    read-only for evaluation of saved runs.  ``configs_used.json`` historically stores
    paths relative to the project working directory, so ``path_root`` is explicit rather
    than inferred from the prediction log directory.
    """
    if not isinstance(data_config, dict) or not isinstance(training_config, dict):
        raise ValueError(
            "Saved provenance must contain object-valued data_config and training_config; "
            f"got data_config={type(data_config).__name__}, "
            f"training_config={type(training_config).__name__}."
        )
    required_data = ("splitting_method", "splitting_seed", "test_fraction", "val_fraction")
    missing = [key for key in required_data if key not in data_config]
    if "train_annotation" not in training_config:
        missing.append("training_config.train_annotation")
    if missing:
        raise ValueError(
            "Saved provenance is inadequate to resolve its split directory; "
            f"missing fields={missing}, data_config_keys={sorted(data_config)}, "
            f"training_config_keys={sorted(training_config)}."
        )
    allowed_methods = {"bitbirch_stratified", "bitbirch_ood", "list_exclusion"}
    method = data_config["splitting_method"]
    if method not in allowed_methods:
        raise ValueError(
            f"Saved provenance has removed or unsupported ordinary splitting_method={method!r}; "
            f"allowed values are {sorted(allowed_methods)}. Migrate the saved run."
        )

    root = (path_root or Path.cwd()).resolve()
    split_dir = _saved_split_path(data_config, root)

    if selected_split_dir is not None and selected_split_dir.resolve() != split_dir:
        raise ValueError(f"Selected split {selected_split_dir.resolve()} does not exactly match canonical split {split_dir}.")
    if data_config.get("splitting_method") == "list_exclusion":
        source_path = Path(data_config["spectral_library_path"])
        if not source_path.is_absolute():
            source_path = root / source_path
        if not data_config.get("exclusion_list_csv"):
            raise ValueError("Saved list_exclusion provenance is missing exclusion_list_csv.")
        exclusion_path = Path(data_config["exclusion_list_csv"])
        if not exclusion_path.is_absolute():
            exclusion_path = root / exclusion_path
        prepared_path = split_dir.parent / "base_dataset.parquet"
        if not prepared_path.is_file():
            raise FileNotFoundError(f"Saved list_exclusion split lacks its canonical prepared source: path={prepared_path}.")
        validate_list_exclusion_publication(
            split_dir, source_path=source_path, exclusion_csv=exclusion_path,
            prepared_source=pl.read_parquet(prepared_path),
        )
    elif data_config.get("splitting_method") == "bitbirch_ood":
        validate_ood_cache(split_dir, data_config)
    elif data_config.get("splitting_method") == "bitbirch_stratified":
        schema_marker = f"_{BITBIRCH_SPLIT_SCHEMA}"
        if schema_marker not in split_dir.name:
            raise ValueError(
                f"Saved BitBirch provenance names {split_dir}, but only schema "
                f"{BITBIRCH_SPLIT_SCHEMA!r} is supported; old or unsuffixed caches cannot be selected."
            )
        if not (split_dir / "split_manifest.json").is_file():
            raise FileNotFoundError(f"Saved BitBirch split {split_dir} has no split_manifest.json; unmanifested caches cannot be selected.")
        validate_split_manifest(split_dir, expected_config=_bitbirch_manifest_config(data_config))

    # Canonical provenance is exact: never canonicalize to a parent, sibling,
    # legacy directory, or target child.
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Resolved split directory does not exist: {split_dir}. "
            "The ensemble refuses to create or guess data directories."
        )
    required_roles = ("train", "test") if data_config.get("splitting_method") == "list_exclusion" else ("train", "val", "test")
    missing_files = [
        str(split_dir / f"{split}_base.parquet")
        for split in required_roles
        if not (split_dir / f"{split}_base.parquet").is_file()
    ]
    complete = _complete_list_exclusion_dir(split_dir) if data_config.get("splitting_method") == "list_exclusion" else _complete_base_dir(split_dir)
    if missing_files or not complete:
        raise FileNotFoundError(
            f"Resolved canonical split directory {split_dir} is missing required base parquet files or has an incomplete/corrupt base parquet cache; "
            f"missing_files={missing_files}. Rebuild the exact canonical split rather than selecting a parent or sibling cache."
        )
    return split_dir


@log_function
def select_or_create_run_dir(
    base_lmdb_dir: Path,
    data_config,
    spectral_library_path: Path,
    train_annotation: str,
) -> dict:
    """
    Choose or create run directory (uuid'd) based on args fingerprint.
    Returns a dict with keys: graph_dir, split_dir, lmdb_dir.

    ``data_config.filter_ion_mode`` controls the (optional) ion-mode filter
    applied during base token preparation; it is included in the fingerprint
    only for hashing purposes.
    """
    validate_configured_mass_values(data_config)
    universal_policy_id = universal_policy_fingerprint(
        data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
    )
    universal_hash = universal_policy_id[:12]
    base_lmdb_dir.mkdir(parents=True, exist_ok=True)

    if data_config.splitting_method is None or data_config.splitting_seed is None:
        raise AttributeError(
            "data_config must define splitting_method and splitting_seed for cache hashing. "
            f"data_config={data_config}"
        )

    # 1. Token Hash — only stuff that impacts token creation
    graph_dir = _token_graph_dir(base_lmdb_dir, data_config, spectral_library_path)
    if graph_dir.is_symlink():
        raise ValueError(
            f"Refusing to use symlinked token graph directory: path={graph_dir}, "
            f"target={os.readlink(graph_dir)!r}."
        )
    graph_dir.mkdir(parents=True, exist_ok=True)
    policy_manifest = graph_dir / "universal_class_policy.json"
    if policy_manifest.is_symlink():
        raise ValueError(
            f"Refusing to inspect or replace symlinked graph policy marker: path={policy_manifest}, "
            f"target={os.readlink(policy_manifest)!r}."
        )
    manifest_payload = {
        "schema": CANONICAL_MASS_POLICY_VERSION,
        "mass_source": "minimum_precursor_mz_per_molecule",
        "fingerprint": universal_policy_fingerprint(
            data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
        ),
        "class_names": list(FLAT_CLASSES),
    }
    repair_policy_marker = not policy_manifest.exists()
    existing_manifest = None
    if policy_manifest.exists():
        try:
            with policy_manifest.open("r") as handle:
                existing_manifest = json.load(handle)
            required_marker_fields = {"schema", "mass_source", "fingerprint", "class_names"}
            repair_policy_marker = (
                not isinstance(existing_manifest, dict)
                or not required_marker_fields.issubset(existing_manifest)
            )
        except (OSError, json.JSONDecodeError, TypeError):
            # This marker is reconstructible from the active config. Preserve
            # the malformed evidence until the replacement is durable.
            repair_policy_marker = True
        if not repair_policy_marker:
            if existing_manifest != manifest_payload:
                raise ValueError(
                    f"Graph policy marker {policy_manifest} is incompatible with the active policy: "
                    f"expected={manifest_payload!r}, actual={existing_manifest!r}."
                )
            if existing_manifest["schema"] != manifest_payload["schema"]:
                raise ValueError(
                    f"Graph policy marker {policy_manifest} has incompatible canonical mass "
                    f"schema={existing_manifest['schema']!r}; expected {manifest_payload['schema']!r}. "
                    "Stale cache must be regenerated."
                )
            if existing_manifest["fingerprint"] != manifest_payload["fingerprint"]:
                raise ValueError(
                    f"Graph policy marker {policy_manifest} does not match active universal "
                    f"fingerprint={manifest_payload['fingerprint']!r}; stale cache must be regenerated."
                )
    if repair_policy_marker:
        temporary = policy_manifest.with_name(f".{policy_manifest.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w") as handle:
                json.dump(manifest_payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, policy_manifest)
            directory_fd = os.open(policy_manifest.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()

    # 2. Splitting subdir — named, not hashed
    split_dir = resolve_requested_split_dir(
        base_lmdb_dir, data_config, spectral_library_path
    )
    # Splitters publish the canonical base parquets atomically.
    split_dir.parent.mkdir(parents=True, exist_ok=True)

    # 3. Target subdir — per target, with optional hash for fingerprint/all_classes
    target_dir_name = get_target_dir_name(train_annotation, data_config)
    lmdb_dir = split_dir / target_dir_name

    print(
        f"[run_dir_manager] graph_dir={graph_dir}, "
        f"split_dir={split_dir}, target_dir={lmdb_dir}"
    )

    return {"graph_dir": graph_dir, "split_dir": split_dir, "lmdb_dir": lmdb_dir}
