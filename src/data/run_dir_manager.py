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


_BITBIRCH_STRATIFIED_SPLIT_SCHEMA = "global-bitbirch-molecule-allocation-v1"
_BITBIRCH_STRATIFIED_LEGACY_SCHEMAS = frozenset({"primary-positive-allocation-v2"})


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
        # The positive-class allocator changed from independent random draws
        # to deterministic per-class quotas. Keep legacy split caches isolated.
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


def resolve_split_dir_from_saved_configs(
    data_config: dict,
    training_config: dict,
    *,
    path_root: Path | None = None,
) -> Path:
    """Resolve a previously-created split directory without creating anything.

    This mirrors :func:`select_or_create_run_dir`'s naming inputs, but is deliberately
    read-only for evaluation of saved runs.  ``configs_used.json`` historically stores
    paths relative to the project working directory, so ``path_root`` is explicit rather
    than inferred from the prediction log directory.
    """
    from types import SimpleNamespace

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
    existing = data_config.get("existing_split_dir")
    existing_split_dir_requested = existing is not None
    if existing is not None:
        if not isinstance(existing, str) or not existing:
            raise ValueError(
                f"Saved data_config.existing_split_dir must be a non-empty string or null; got {existing!r}."
            )
        split_dir = Path(existing)
        if not split_dir.is_absolute():
            split_dir = root / split_dir
    else:
        base_value = data_config.get("lmdb_dir")
        if base_value is None:
            base_lmdb = root / "data" / "lmdb_splits"
        elif isinstance(base_value, str) and base_value:
            base_lmdb = Path(base_value)
            if not base_lmdb.is_absolute():
                base_lmdb = root / base_lmdb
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
            spectral_path = root / spectral_path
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
        split_dir = graph_dir / get_split_dir_name(
            SimpleNamespace(**data_config),
            data_config["test_fraction"],
            data_config["val_fraction"],
        )

    split_dir = split_dir.resolve()

    def complete_base_dir(path: Path) -> bool:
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
                if split == "train":
                    train_rows = lazy_frame.select(pl.len()).collect().item()
                    if train_rows <= 0:
                        return False
            except Exception:
                return False
            finally:
                del lazy_frame
        return True

    if data_config.get("splitting_method") == "bitbirch_stratified":
        # Target children do not own the authoritative base mapping. Resolve
        # their split parent before deriving the active/legacy sibling stem so
        # provenance beneath an active split cannot hide a complete sibling.
        if not complete_base_dir(split_dir) and complete_base_dir(split_dir.parent):
            split_dir = split_dir.parent

        known_suffixes = (
            f"_{_BITBIRCH_STRATIFIED_SPLIT_SCHEMA}",
            *(f"_{name}" for name in _BITBIRCH_STRATIFIED_LEGACY_SCHEMAS),
        )

        # Resolve the unsuffixed stem first so a saved active/legacy name can
        # migrate to its one complete exact sibling.  All known names are
        # candidates: if multiple caches are complete, provenance is ambiguous.
        unsuffixed_name = split_dir.name
        for suffix in known_suffixes:
            if unsuffixed_name.endswith(suffix):
                unsuffixed_name = unsuffixed_name[: -len(suffix)]
                break
        exact_candidates = []
        for candidate in (
            split_dir.with_name(unsuffixed_name),
            *[split_dir.with_name(unsuffixed_name + suffix) for suffix in known_suffixes],
        ):
            if candidate not in exact_candidates and complete_base_dir(candidate):
                exact_candidates.append(candidate)
        if len(exact_candidates) > 1:
            raise ValueError(
                "Ambiguous complete BitBirch split-cache candidates for saved "
                f"provenance {split_dir}: "
                + ", ".join(
                    f"{candidate} (schema={'active' if candidate.name.endswith(known_suffixes[0]) else 'legacy/unsuffixed'})"
                    for candidate in exact_candidates
                )
            )
        if len(exact_candidates) == 1:
            split_dir = exact_candidates[0]

    # configs_used.json may have recorded either the split parent or a target
    # child (including an obsolete target-suffixed split name).  Target children
    # do not own the authoritative base_inchikey mapping, so canonicalize only
    # one immediate parent and only when that parent is complete.  In
    # particular, do not search ancestors or create a directory here.
    if not complete_base_dir(split_dir) and complete_base_dir(split_dir.parent):
        split_dir = split_dir.parent
    elif not complete_base_dir(split_dir):
        # Historical saved provenance may name the active, known legacy, or
        # unsuffixed sibling. Resolve only that exact sibling; never search.
        schema_suffixes = (_BITBIRCH_STRATIFIED_SPLIT_SCHEMA, *_BITBIRCH_STRATIFIED_LEGACY_SCHEMAS)
        for schema_name in schema_suffixes:
            suffix = f"_{schema_name}"
            if split_dir.name.endswith(suffix):
                unsuffixed = split_dir.with_name(split_dir.name[:-len(suffix)])
                if complete_base_dir(unsuffixed):
                    split_dir = unsuffixed
                break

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
    if missing_files or not complete_base_dir(split_dir):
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
    if existing_split_dir:
        existing_split_path = Path(existing_split_dir)
        if not existing_split_path.exists():
            raise FileNotFoundError(
                f"existing_split_dir does not exist: {existing_split_path}"
            )
        preflight_existing_split_dir(existing_split_path, universal_policy_id)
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

    graph_dir = base_lmdb_dir / f"tokens_{token_fingerprint}"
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
    split_dir_name = get_split_dir_name(
        data_config,
        data_config.test_fraction,
        data_config.val_fraction,
    )
    split_dir = graph_dir / split_dir_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # 3. Target subdir — per target, with optional hash for fingerprint/all_classes
    target_dir_name = get_target_dir_name(train_annotation, data_config)
    lmdb_dir = split_dir / target_dir_name
    lmdb_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[run_dir_manager] graph_dir={graph_dir}, "
        f"split_dir={split_dir}, target_dir={lmdb_dir}"
    )

    return {"graph_dir": graph_dir, "split_dir": split_dir, "lmdb_dir": lmdb_dir}
