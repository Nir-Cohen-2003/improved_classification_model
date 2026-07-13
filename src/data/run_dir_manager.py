import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .logging_utils import log_function
from .mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES


def get_target_dir_name(train_annotation: str, data_config) -> str:
    """Compute the target subdirectory name based on train_annotation."""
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
        return f"all_classes_{class_hash}"
    elif train_annotation == "class":
        class_name = data_config.target_class
        if class_name is None:
            raise ValueError(
                "train_annotation='class' requires data_config.target_class"
            )
        return class_name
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
    base_lmdb_dir.mkdir(parents=True, exist_ok=True)

    existing_split_dir = data_config.existing_split_dir
    if existing_split_dir:
        existing_split_path = Path(existing_split_dir)
        if not existing_split_path.exists():
            raise FileNotFoundError(
                f"existing_split_dir does not exist: {existing_split_path}"
            )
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
    }
    token_fingerprint = hashlib.sha256(
        json.dumps(token_payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]

    graph_dir = base_lmdb_dir / f"tokens_{token_fingerprint}"
    graph_dir.mkdir(parents=True, exist_ok=True)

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
