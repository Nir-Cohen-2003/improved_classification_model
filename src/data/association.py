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
        # Direct callers may supply wide annotation frames; discard payload columns
        # before any validation/alignment work so identities stay columnar.
        required = {"spectrum_id", "mol_label"}
        missing = required - set(split_identity.columns)
        if missing:
            raise ValueError(
                f"Association split={split!r} is missing keyed columns={sorted(missing)!r}; "
                f"available={split_identity.columns!r}."
            )
        selected = ["spectrum_id", "mol_label"]
        if "base_inchikey" in split_identity.columns:
            selected.append("base_inchikey")
        split_identity = split_identity.select(selected).with_columns(
            pl.col("spectrum_id").cast(pl.Int64), pl.col("mol_label").cast(pl.Int64)
        )
        if split_identity["spectrum_id"].null_count():
            raise ValueError(f"Association split={split!r} has null spectrum IDs.")
        unique_ids = split_identity["spectrum_id"].n_unique()
        if unique_ids != split_identity.height:
            duplicate = split_identity.group_by("spectrum_id").len().filter(pl.col("len") > 1).get_column("spectrum_id").head(10).to_list()
            raise ValueError(
                f"Association split={split!r} has duplicate spectrum IDs: "
                f"rows={split_identity.height}, unique={unique_ids}, duplicate_spectrum_ids={duplicate!r}."
            )
        import lmdb
        env = lmdb.open(str(lmdb_path), map_size=2**40, subdir=False, readonly=True, lock=False)
        try:
            ordered = scan_ordered_spectrum_ids(env)
        finally:
            env.close()
        lmdb_frame = pl.DataFrame({
            "spectrum_id": pl.Series(ordered, dtype=pl.Int64),
            "_ordinal": pl.Series(range(len(ordered)), dtype=pl.Int64),
        })
        missing = lmdb_frame.join(split_identity.select("spectrum_id"), on="spectrum_id", how="anti")
        extra = split_identity.select("spectrum_id").join(lmdb_frame.select("spectrum_id"), on="spectrum_id", how="anti")
        if missing.height or extra.height:
            raise ValueError(
                f"Association split={split!r} spectrum-ID coverage mismatch: "
                f"lmdb_count={len(ordered)}, identity_count={split_identity.height}, "
                f"missing_from_identity={missing.get_column('spectrum_id').head(10).to_list()!r}, "
                f"extra_in_identity={extra.get_column('spectrum_id').head(10).to_list()!r}."
            )
        aligned = lmdb_frame.join(split_identity, on="spectrum_id", how="left", maintain_order="left").sort("_ordinal")
        labels = tuple(int(value) for value in aligned.get_column("mol_label").to_list())
        keys: tuple[str, ...] | None = None
        if "base_inchikey" in split_identity.columns:
            if split_identity["base_inchikey"].null_count():
                raise ValueError(f"Association split={split!r} has null base_inchikey values.")
            conflicts = (
                split_identity.group_by("mol_label")
                .agg(pl.col("base_inchikey").n_unique().alias("key_count"))
                .filter(pl.col("key_count") > 1)
            )
            if conflicts.height:
                label = int(conflicts.get_column("mol_label")[0])
                values = split_identity.filter(pl.col("mol_label") == label).get_column("base_inchikey").unique().head(5).to_list()
                raise ValueError(
                    f"Association split={split!r} has mol_label={label} mapped to multiple "
                    f"base_inchikey values: {values!r}."
                )
            conflicts = (
                split_identity.group_by("base_inchikey")
                .agg(pl.col("mol_label").n_unique().alias("label_count"))
                .filter(pl.col("label_count") > 1)
            )
            if conflicts.height:
                key = conflicts.get_column("base_inchikey")[0]
                values = split_identity.filter(pl.col("base_inchikey") == key).get_column("mol_label").unique().head(5).to_list()
                raise ValueError(
                    f"Association split={split!r} has base_inchikey={key!r} mapped to "
                    f"multiple mol_label values: {values!r}."
                )
            keys = tuple(str(value) for value in aligned.get_column("base_inchikey").to_list())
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
