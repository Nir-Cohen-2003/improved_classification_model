"""Canonical keyed spectrum-to-molecule association for token consumers.

LMDB numeric dataset order is the sole ordinal authority.  Annotation tables are
joined by ``spectrum_id`` and are never interpreted positionally.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from .lmdb_token_ops import scan_ordered_spectrum_ids


@dataclass(frozen=True)
class MoleculeProjection:
    split: str
    mol_label: tuple[int, ...]
    base_inchikey: tuple[str, ...] | None = None

    @property
    def group_ids(self) -> tuple[int, ...]:
        return self.mol_label


@dataclass(frozen=True)
class SplitSpectrumAssociation:
    """Exact LMDB ordinal -> keyed spectrum/molecule association."""

    split: str
    spectrum_id: tuple[int, ...]
    mol_label: tuple[int, ...]
    base_inchikey: tuple[str, ...] | None
    digest: str

    @classmethod
    def from_lmdb(
        cls,
        split: str,
        lmdb_path: str | Path,
        split_identity: pl.DataFrame,
    ) -> "SplitSpectrumAssociation":
        required = {"spectrum_id", "mol_label"}
        missing = required - set(split_identity.columns)
        if missing:
            raise ValueError(
                f"Association split={split!r} is missing keyed columns={sorted(missing)!r}; "
                f"available={split_identity.columns!r}."
            )
        if split_identity["spectrum_id"].null_count():
            raise ValueError(f"Association split={split!r} has null spectrum IDs.")
        if split_identity["spectrum_id"].n_unique() != split_identity.height:
            raise ValueError(
                f"Association split={split!r} has duplicate spectrum IDs: "
                f"rows={split_identity.height}, unique={split_identity['spectrum_id'].n_unique()}."
            )
        import lmdb
        env = lmdb.open(str(lmdb_path), map_size=2**40, subdir=False, readonly=True, lock=False)
        try:
            ordered = scan_ordered_spectrum_ids(env)
        finally:
            env.close()
        source_ids = set(int(x) for x in split_identity["spectrum_id"].to_list())
        lmdb_ids = set(ordered)
        if source_ids != lmdb_ids:
            raise ValueError(
                f"Association split={split!r} spectrum-ID coverage mismatch: "
                f"lmdb_count={len(lmdb_ids)}, identity_count={len(source_ids)}, "
                f"missing_from_identity={sorted(lmdb_ids-source_ids)[:10]!r}, "
                f"extra_in_identity={sorted(source_ids-lmdb_ids)[:10]!r}."
            )
        keyed = split_identity.with_columns(pl.col("spectrum_id").cast(pl.Int64)).to_dicts()
        by_sid = {int(row["spectrum_id"]): row for row in keyed}
        labels = tuple(int(by_sid[sid]["mol_label"]) for sid in ordered)
        keys: tuple[str, ...] | None = None
        if "base_inchikey" in split_identity.columns:
            if split_identity["base_inchikey"].null_count():
                raise ValueError(f"Association split={split!r} has null base_inchikey values.")
            key_by_label: dict[int, str] = {}
            label_by_key: dict[str, int] = {}
            for row in keyed:
                label = int(row["mol_label"])
                key = str(row["base_inchikey"])
                prior_key = key_by_label.get(label)
                prior_label = label_by_key.get(key)
                if prior_key is not None and prior_key != key:
                    raise ValueError(
                        f"Association split={split!r} has mol_label={label} mapped to "
                        f"multiple base_inchikey values: {prior_key!r}, {key!r}."
                    )
                if prior_label is not None and prior_label != label:
                    raise ValueError(
                        f"Association split={split!r} has base_inchikey={key!r} mapped to "
                        f"multiple mol_label values: {prior_label}, {label}."
                    )
                key_by_label[label] = key
                label_by_key[key] = label
            keys = tuple(str(by_sid[sid]["base_inchikey"]) for sid in ordered)
        payload = {"version": 1, "split": split, "spectrum_id": ordered, "mol_label": labels, "base_inchikey": keys}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return cls(split, tuple(ordered), labels, keys, digest)

    def projection(self) -> MoleculeProjection:
        return MoleculeProjection(self.split, self.mol_label, self.base_inchikey)

    def validate_ordered_ids(self, ids: Sequence[int], *, context: str = "values") -> None:
        observed = [int(value) for value in ids]
        expected = list(self.spectrum_id)
        if len(observed) != len(expected) or len(set(observed)) != len(observed) or observed != expected:
            missing = sorted(set(expected) - set(observed))
            extra = sorted(set(observed) - set(expected))
            raise ValueError(
                f"Association split={self.split!r} {context} are not in canonical LMDB order: "
                f"observed_count={len(observed)}, expected_count={len(expected)}, "
                f"missing={missing[:10]!r}, extra={extra[:10]!r}, "
                f"observed_head={observed[:5]!r}, expected_head={expected[:5]!r}."
            )

    def align_values(self, values: dict[int, Any]) -> list[Any]:
        missing = [sid for sid in self.spectrum_id if sid not in values]
        extra = sorted(set(values) - set(self.spectrum_id))
        if missing or extra:
            raise ValueError(
                f"Association split={self.split!r} keyed value coverage mismatch: "
                f"missing={missing[:10]!r}, extra={extra[:10]!r}, "
                f"expected_count={len(self.spectrum_id)}, actual_count={len(values)}."
            )
        return [values[sid] for sid in self.spectrum_id]

    def group_plan(self) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        for ordinal, label in enumerate(self.mol_label):
            groups.setdefault(label, []).append(ordinal)
        return groups


__all__ = ["MoleculeProjection", "SplitSpectrumAssociation"]
