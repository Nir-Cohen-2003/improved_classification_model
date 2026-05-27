import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .mol_annotation import EMBEDDING_DIMS, FLAT_CLASSES


def get_target_dir_name(train_annotation: str, data_config) -> str:
    """Compute the target subdirectory name based on train_annotation."""
    if train_annotation == "fingerprint":
        params = getattr(data_config, "fingerprint_params", None)
        if params is None:
            raise ValueError(
                "train_annotation='fingerprint' requires data_config.fingerprint_params"
            )
        if is_dataclass(params):
            fp_dict = asdict(params)
        elif hasattr(params, "__dict__"):
            fp_dict = dict(params.__dict__)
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
        class_name = getattr(data_config, "target_class", None)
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
    method = getattr(data_config, "splitting_method", "multilabel_stratified")
    seed = getattr(data_config, "splitting_seed", 42)
    return f"{method}_{test_fraction}_{val_fraction}_{seed}"


def select_or_create_run_dir(
    base_lmdb_dir: Path,
    data_config,
    spectral_library_path: Path,
    train_annotation: str,
) -> dict:
    """
    Choose or create run directory (uuid'd) based on args fingerprint.
    Returns a dict with keys: graph_dir, split_dir, lmdb_dir.
    """
    base_lmdb_dir.mkdir(parents=True, exist_ok=True)

    if not hasattr(data_config, "splitting_method") or not hasattr(
        data_config, "splitting_seed"
    ):
        raise AttributeError(
            "data_config must define splitting_method and splitting_seed for cache hashing. "
            f"data_config={data_config}"
        )

    # 1. Graph Hash — only stuff that impacts graph creation
    graph_payload = {
        "spectral_library_path": str(spectral_library_path.resolve()),
        "formula_length": data_config.formula_length,
        "graph_type": data_config.graph_type,
        "ion_mode": data_config.ion_mode,
        "positional_encoding_type": data_config.positional_encoding_type,
        "positional_encoding_dim": data_config.positional_encoding_dim,
        "num_edge_features": data_config.num_edge_features,
    }
    graph_fingerprint = hashlib.sha256(
        json.dumps(graph_payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:12]

    graph_dir = base_lmdb_dir / f"graphs_{graph_fingerprint}"
    graph_dir.mkdir(parents=True, exist_ok=True)

    # 2. Splitting subdir — named, not hashed
    split_dir_name = get_split_dir_name(
        data_config,
        getattr(data_config, "test_fraction", 0.1),
        getattr(data_config, "val_fraction", 0.1),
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
