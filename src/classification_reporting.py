"""Backend-neutral publication of keyed classifier predictions.

All classifier backends produce the same wide parquet contract through this
module.  Inputs are keyed by split and sample ID; positional concatenation is
never accepted.  Thresholds and report policy are deliberately separate from
training/model identity, so reports can be regenerated without retraining.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_").replace(":", "_")


def publish_wide_predictions(
    predictions: Mapping[str, Mapping[str, Mapping[str, Any]]],
    target_names: Sequence[str],
    ids_per_split: Mapping[str, np.ndarray],
    output_path: str | Path,
    *,
    id_col_name: str = "spectrum_id",
    splits: Sequence[str] = ("train", "val", "test"),
) -> Path:
    """Publish complete keyed predictions in the shared wide schema.

    Each class/split record must contain ``ids``, ``probs``, ``preds``,
    ``labels`` and ``valid``. IDs may be in any order and are joined back to
    the declared split IDs before publication.
    """
    split_order = tuple(splits)
    if not split_order:
        raise ValueError("Prediction publication requires at least one split.")
    base_parts = []
    for split in split_order:
        if split not in ids_per_split:
            raise ValueError(f"Prediction publication is missing split={split!r}; available={sorted(ids_per_split)!r}.")
        ids = np.asarray(ids_per_split[split], dtype=np.int64)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Prediction publication split={split!r} has duplicate {id_col_name}: rows={len(ids)}, unique={len(np.unique(ids))}.")
        base_parts.append(pl.DataFrame({
            id_col_name: ids,
            "split": pl.Series("split", [split] * len(ids), dtype=pl.String),
        }))
    result = pl.concat(base_parts, how="vertical")
    required = ("probs", "preds", "labels", "valid")
    for class_name in target_names:
        safe = _safe_name(str(class_name))
        pieces = []
        for split in split_order:
            item = predictions.get(class_name, {}).get(split)
            if not isinstance(item, Mapping):
                raise ValueError(f"Prediction publication missing class={class_name!r}, split={split!r}.")
            expected_ids = np.asarray(ids_per_split[split], dtype=np.int64)
            observed_ids = item.get("ids", item.get("spectrum_id"))
            if observed_ids is None:
                raise ValueError(f"Prediction publication class={class_name!r}, split={split!r} lacks keyed IDs; positional publication is forbidden.")
            observed_ids = np.asarray(observed_ids, dtype=np.int64)
            if len(np.unique(observed_ids)) != len(observed_ids):
                raise ValueError(f"Prediction publication class={class_name!r}, split={split!r} has duplicate IDs: rows={len(observed_ids)}, unique={len(np.unique(observed_ids))}.")
            index = {int(value): position for position, value in enumerate(observed_ids.tolist())}
            missing = sorted(set(expected_ids.tolist()) - set(index))
            extra = sorted(set(index) - set(expected_ids.tolist()))
            if missing or extra:
                raise ValueError(f"Prediction publication class={class_name!r}, split={split!r} keyed ID coverage mismatch: missing={missing[:10]!r}, extra={extra[:10]!r}.")
            order = np.asarray([index[int(value)] for value in expected_ids.tolist()], dtype=np.int64)
            values = {}
            for key in required:
                # Older non-MLP backends called the canonical validity mask
                # ``in_bounds``. Accept that exact legacy spelling at this
                # adapter boundary, while publishing only ``valid_*``.
                source_key = key
                if key == "valid" and key not in item and "in_bounds" in item:
                    source_key = "in_bounds"
                if source_key not in item:
                    raise ValueError(f"Prediction publication class={class_name!r}, split={split!r} missing field={key!r} (accepted legacy alias: in_bounds for valid).")
                array = np.asarray(item[source_key])
                if len(array) != len(observed_ids):
                    raise ValueError(f"Prediction publication class={class_name!r}, split={split!r}, field={key!r} has rows={len(array)}, IDs={len(observed_ids)}.")
                values[key] = array[order]
            pieces.append(pl.DataFrame({
                id_col_name: expected_ids,
                "split": pl.Series("split", [split] * len(expected_ids), dtype=pl.String),
                f"prob_{safe}": values["probs"].astype(np.float32),
                f"pred_{safe}": values["preds"].astype(np.int8),
                f"target_{safe}": values["labels"].astype(np.int8),
                f"valid_{safe}": values["valid"].astype(bool),
            }))
        result = result.join(pl.concat(pieces, how="vertical"), on=[id_col_name, "split"], how="left", validate="1:1")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output)
    return output


def report_identity(policy: Mapping[str, Any]) -> str:
    """Return a stable identity for report-only policy/configuration."""
    import hashlib
    import json
    payload = json.dumps(dict(policy), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
