"""
Thin Python wrapper around the Rust token loader.

The wrapper is intentionally pickle-friendly so that it can be attached to a
``torch.utils.data.Dataset`` and survive pickling into DataLoader worker
processes. The actual Rust ``TokenReader`` is created lazily inside each
worker and cached by PID.

There is no Python fallback. The Rust extension must be built (``pixi run
build-token-loader``); if it is missing, importing this module fails loudly.
"""

from __future__ import annotations

import os
import struct
from typing import Any

import lmdb
import token_loader


def _read_len(lmdb_path: str) -> int:
    """Read the __len__ key from a token LMDB as a little-endian int64."""
    env = lmdb.open(
        lmdb_path,
        map_size=2**40,
        subdir=False,
        readonly=True,
        lock=False,
    )
    try:
        with env.begin() as txn:
            raw = txn.get(b"__len__")
        if raw is None:
            raise ValueError(f"LMDB at '{lmdb_path}' is missing the __len__ key.")
        return int(struct.unpack("<q", raw)[0])
    finally:
        env.close()


class RustTokenReader:
    """High-level reader that is safe to pickle into DataLoader workers."""

    def __init__(self, lmdb_path: str, data_config: Any):
        self.lmdb_path = str(lmdb_path)
        self.formula_length = int(data_config.formula_length)

        # Per-worker cached Rust reader. These are not pickled.
        self._reader: token_loader.TokenReader | None = None
        self._pid: int | None = None

    def __repr__(self) -> str:
        return (
            f"RustTokenReader(path={self.lmdb_path!r}, "
            f"formula_length={self.formula_length})"
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_reader"] = None
        state["_pid"] = None
        return state

    def _get_rust_reader(self) -> token_loader.TokenReader:
        if self._reader is None or self._pid != os.getpid():
            cfg = token_loader.TokenConfig(self.formula_length)
            self._reader = token_loader.TokenReader(self.lmdb_path, cfg)
            self._pid = os.getpid()
        return self._reader

    def read_batch(self, indices: list[int]) -> list[dict[str, Any]]:
        """Read a batch of token records as a list of per-sample dicts.

        Each dict contains variable-length numpy arrays:
        ``formula`` (L, F), ``cont`` (L, 3), ``cls_formula`` (F,),
        ``cls_cont`` (5,), ``lengths`` (int), ``spectrum_id`` (int).
        """
        if not indices:
            raise ValueError("read_batch requires a non-empty list of indices.")
        return self._get_rust_reader().read_batch(indices)
