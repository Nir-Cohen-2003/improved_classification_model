import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import polars as pl

from .cache_validation import preflight_existing_split_dir
from .canonical_mass import CANONICAL_MASS_POLICY_VERSION
from .class_mass_policy import (
    target_policy_fingerprint,
    universal_policy_fingerprint,
    validate_configured_mass_values,
)
from .logging_utils import log_function
from .mol_annotation import CLASS_TO_TOPLEVEL, EMBEDDING_DIMS, FLAT_CLASSES
from .split_manifest import SCHEMA as BITBIRCH_SPLIT_SCHEMA, read_and_validate as validate_split_manifest


_BITBIRCH_STRATIFIED_SPLIT_SCHEMA = "primary-class-bitbirch-molecule-allocation-v2"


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
    base = f"{method}_{test_fraction}_{val_fraction}_{seed}"
    if method == "bitbirch_stratified":
        # The v2 ordering contract changes cluster processing and invalidates
        # every prior primary-class/global/tie-mode cache identity.
        return f"{base}_{_BITBIRCH_STRATIFIED_SPLIT_SCHEMA}"
    if method == "bitbirch_ood" and getattr(data_config, "ood_class_pairs", None):
        # Hash the exact ordered directed OOD pair list to distinguish configurations.
        # The pair order determines per-pair indices and metadata/output ordering
        # even when the set of role classes is unchanged, so the hash must preserve
        # direction, outer order, and exact duplicate occurrences (no sorting or
        # deduplication). The schema version field allows deliberate breaking changes
        # to the identity definition.
        pairs_key = json.dumps(
            {"schema": "directed-ordered-ood-pairs-v2",
             "pairs": data_config.ood_class_pairs},
            sort_keys=True,
        )
        ood_hash = hashlib.md5(pairs_key.encode()).hexdigest()[:8]
        return f"{base}_{ood_hash}"
    return base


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

    This is the single canonical path calculation used by provenance gates and
    the token data engine. An explicit ``existing_split_dir`` is authoritative;
    otherwise the path is derived from the same token fingerprint and split
    naming used by :func:`select_or_create_run_dir`.
    """
    existing = data_config.existing_split_dir
    if existing is not None:
        if not isinstance(existing, str) or not existing:
            raise ValueError(
                "data_config.existing_split_dir must be a non-empty string or null; "
                f"got {existing!r}."
            )
        return Path(existing).expanduser().resolve()

    base_lmdb = Path(base_lmdb_dir)
    spectral_path = Path(spectral_library_path)
    graph_dir = _token_graph_dir(base_lmdb, data_config, spectral_path)
    return (
        graph_dir
        / get_split_dir_name(
            data_config, data_config.test_fraction, data_config.val_fraction
        )
    ).resolve()


def _saved_split_path(data_config: dict, path_root: Path) -> tuple[Path, bool]:
    """Return the path recorded or derived from saved provenance."""
    existing = data_config.get("existing_split_dir")
    existing_split_dir_requested = existing is not None
    if existing is not None:
        if not isinstance(existing, str) or not existing:
            raise ValueError(
                f"Saved data_config.existing_split_dir must be a non-empty string or null; got {existing!r}."
            )
        split_dir = Path(existing)
        if not split_dir.is_absolute():
            split_dir = path_root / split_dir
        return split_dir.resolve(), existing_split_dir_requested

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
    return (
        graph_dir / get_split_dir_name(
            SimpleNamespace(**data_config),
            data_config["test_fraction"],
            data_config["val_fraction"],
        )
    ).resolve(), existing_split_dir_requested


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


def is_complete_base_split(path: Path) -> bool:
    """Return whether ``path`` contains a complete readable base split."""
    return _complete_base_dir(path.resolve())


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
    split_dir, _ = _saved_split_path(data_config, root)
    if data_config.get("splitting_method") != "bitbirch_stratified":
        return (split_dir,) if _complete_base_dir(split_dir) else ()
    if not split_dir.name.endswith(f"_{_BITBIRCH_STRATIFIED_SPLIT_SCHEMA}"):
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

    root = (path_root or Path.cwd()).resolve()
    split_dir, existing_split_dir_requested = _saved_split_path(data_config, root)

    if data_config.get("splitting_method") == "bitbirch_stratified":
        if not split_dir.name.endswith(f"_{_BITBIRCH_STRATIFIED_SPLIT_SCHEMA}"):
            raise ValueError(
                f"Saved BitBirch provenance names {split_dir}, but only schema "
                f"{_BITBIRCH_STRATIFIED_SPLIT_SCHEMA!r} is supported; old or unsuffixed caches cannot be selected."
            )
        if selected_split_dir is not None and selected_split_dir.resolve() != split_dir:
            raise ValueError(f"Selected BitBirch split {selected_split_dir.resolve()} does not exactly match saved split {split_dir}.")
        if not (split_dir / "split_manifest.json").is_file():
            raise FileNotFoundError(f"Saved BitBirch split {split_dir} has no split_manifest.json; unmanifested caches cannot be selected.")
        validate_split_manifest(split_dir, expected_config=_bitbirch_manifest_config(data_config))

    # BitBirch provenance is exact: never canonicalize to a parent, sibling,
    # legacy directory, or target child. Other split methods retain historical
    # immediate-parent handling.
    if data_config.get("splitting_method") != "bitbirch_stratified":
        if not _complete_base_dir(split_dir) and _complete_base_dir(split_dir.parent):
            split_dir = split_dir.parent

    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Resolved split directory does not exist: {split_dir}. "
            "The ensemble refuses to create or guess data directories."
        )
    missing_files = [
        str(split_dir / f"{split}_base.parquet")
        for split in ("train", "val", "test")
        if not (split_dir / f"{split}_base.parquet").is_file()
    ]
    if missing_files or not _complete_base_dir(split_dir):
        raise FileNotFoundError(
            f"Resolved split directory {split_dir} is missing required base parquet files or has an incomplete/corrupt base parquet cache; "
            f"missing_files={missing_files}. "
            "Only its immediate parent may be used as a canonical split directory, and that parent did not contain all required files."
        )
    if existing_split_dir_requested:
        active_policy_fingerprint = universal_policy_fingerprint(
            data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
        )
        preflight_existing_split_dir(split_dir, active_policy_fingerprint)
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
    existing_split_dir = data_config.existing_split_dir
    if existing_split_dir is not None:
        existing_split_path = resolve_requested_split_dir(
            base_lmdb_dir, data_config, spectral_library_path
        )
        if not existing_split_path.exists():
            raise FileNotFoundError(
                f"existing_split_dir does not exist: {existing_split_path}"
            )
        preflight_existing_split_dir(existing_split_path, universal_policy_id)
        if data_config.splitting_method == "bitbirch_stratified":
            validate_split_manifest(existing_split_path, expected_config={
                "seed": int(data_config.splitting_seed),
                "test_fraction": float(data_config.test_fraction),
                "validate_fraction": float(data_config.val_fraction),
                "bitbirch_threshold": float(data_config.bitbirch_threshold),
                "bitbirch_fp_kind": data_config.bitbirch_fp_kind,
                "bitbirch_fp_size": int(data_config.bitbirch_fp_size),
                "bitbirch_branching_factor": int(data_config.bitbirch_branching_factor),
                "bitbirch_tolerance": float(data_config.bitbirch_tolerance),
            })
        for split_name in ("train", "test"):
            split_path = existing_split_path / f"{split_name}_base.parquet"
            if not split_path.exists():
                raise FileNotFoundError(
                    f"Existing split directory {existing_split_path} is missing required file: {split_path}"
                )
        graph_dir = existing_split_path.parent
        split_dir = existing_split_path
        lmdb_dir = split_dir / get_target_dir_name(train_annotation, data_config)
        lmdb_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[run_dir_manager] Using existing split: graph_dir={graph_dir}, "
            f"split_dir={split_dir}, target_dir={lmdb_dir}"
        )
        return {"graph_dir": graph_dir, "split_dir": split_dir, "lmdb_dir": lmdb_dir}

    base_lmdb_dir.mkdir(parents=True, exist_ok=True)

    if data_config.splitting_method is None or data_config.splitting_seed is None:
        raise AttributeError(
            "data_config must define splitting_method and splitting_seed for cache hashing. "
            f"data_config={data_config}"
        )

    # 1. Token Hash — only stuff that impacts token creation
    graph_dir = _token_graph_dir(base_lmdb_dir, data_config, spectral_library_path)
    graph_dir.mkdir(parents=True, exist_ok=True)
    policy_manifest = graph_dir / "universal_class_policy.json"
    manifest_payload = {
        "schema": CANONICAL_MASS_POLICY_VERSION,
        "mass_source": "minimum_precursor_mz_per_molecule",
        "fingerprint": universal_policy_fingerprint(
            data_config, FLAT_CLASSES, CLASS_TO_TOPLEVEL
        ),
        "class_names": list(FLAT_CLASSES),
    }
    if policy_manifest.exists():
        with policy_manifest.open("r") as handle:
            existing_manifest = json.load(handle)
        if existing_manifest.get("schema") != manifest_payload["schema"]:
            raise ValueError(
                f"Graph policy marker {policy_manifest} has incompatible canonical mass "
                f"schema={existing_manifest.get('schema')!r}; expected {manifest_payload['schema']!r}. "
                "Stale cache must be regenerated."
            )
        if existing_manifest.get("fingerprint") != manifest_payload["fingerprint"]:
            raise ValueError(
                f"Graph policy marker {policy_manifest} does not match active universal "
                f"fingerprint={manifest_payload['fingerprint']!r}; stale cache must be regenerated."
            )
    else:
        with policy_manifest.open("w") as handle:
            json.dump(manifest_payload, handle, indent=2, sort_keys=True)

    # 2. Splitting subdir — named, not hashed
    split_dir = resolve_requested_split_dir(
        base_lmdb_dir, data_config, spectral_library_path
    )
    # BitBirch publication requires the final split directory to be absent until
    # validated base parquets are ready; the splitter creates it as an atomic
    # publication lock. Other methods retain their historical eager directories.
    if data_config.splitting_method == "bitbirch_stratified":
        split_dir.parent.mkdir(parents=True, exist_ok=True)
    else:
        split_dir.mkdir(parents=True, exist_ok=True)

    # 3. Target subdir — per target, with optional hash for fingerprint/all_classes
    target_dir_name = get_target_dir_name(train_annotation, data_config)
    lmdb_dir = split_dir / target_dir_name
    if data_config.splitting_method != "bitbirch_stratified":
        lmdb_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[run_dir_manager] graph_dir={graph_dir}, "
        f"split_dir={split_dir}, target_dir={lmdb_dir}"
    )

    return {"graph_dir": graph_dir, "split_dir": split_dir, "lmdb_dir": lmdb_dir}
