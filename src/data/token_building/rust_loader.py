"""
Thin Python wrapper around the Rust token loader.

The wrapper is intentionally pickle-friendly so that it can be attached to a
``torch.utils.data.Dataset`` and survive pickling into DataLoader worker
processes. The actual Rust ``TokenReader`` is created lazily inside each
worker and cached by PID.

A pure-Python flat-binary decoder is provided as a fallback when the
``TOKEN_LOADER_BACKEND`` environment variable is set to ``"python"`` or when
the compiled Rust extension is not importable.
"""

from __future__ import annotations

import os
import struct
from typing import Any

import lmdb
import numpy as np

# The Rust extension is optional at import time; we degrade to the Python
# decoder if it is unavailable.
_IMPORT_ERR: Exception | None = None
try:
    import token_loader

    _TOKEN_LOADER = token_loader
except Exception as _import_err:  # pragma: no cover - build failure path
    _TOKEN_LOADER = None
    _IMPORT_ERR = _import_err

_HEADER_FMT = struct.Struct("<4sBBHBBqff")
_HEADER_SIZE = _HEADER_FMT.size
_MAGIC = b"GTTK"
_VERSION = 1


def _choose_backend() -> str:
    env = os.environ.get("TOKEN_LOADER_BACKEND", "").strip().lower()
    if env == "python":
        return "python"
    if _TOKEN_LOADER is None:
        return "python"
    return "rust"


def _python_read_len(env: lmdb.Environment) -> int:
    with env.begin() as txn:
        raw = txn.get(b"__len__")
    if raw is None:
        raise ValueError("LMDB is missing the __len__ key.")
    return int(struct.unpack("<q", raw)[0])


def _python_read_batch(
    lmdb_path: str,
    indices: list[int],
    formula_length: int,
    max_peaks: int,
    with_mask: bool,
) -> dict[str, np.ndarray]:
    """Pure-Python fallback that decodes the same flat-binary records."""
    if not indices:
        raise ValueError("read_batch requires a non-empty list of indices.")

    env = lmdb.open(
        lmdb_path,
        map_size=2**40,
        subdir=False,
        readonly=True,
        lock=False,
    )
    try:
        db_len = _python_read_len(env)
        with env.begin() as txn:
            records: list[tuple[bytes, int]] = []
            headers: list[tuple[int, int, int, int, float, float]] = []
            l_max = 0
            for idx in indices:
                if idx < 0 or idx >= db_len:
                    raise IndexError(
                        f"Index {idx} out of range for LMDB at '{lmdb_path}' "
                        f"(length={db_len})."
                    )
                raw = txn.get(str(idx).encode("ascii"))
                if raw is None:
                    raise IndexError(
                        f"Missing record at index {idx} in '{lmdb_path}'."
                    )
                record = bytes(raw)
                if len(record) < _HEADER_SIZE:
                    raise ValueError(
                        f"Record at index {idx} in '{lmdb_path}' is too short "
                        f"for header: len={len(record)}."
                    )

                (
                    magic,
                    version,
                    rec_f,
                    rec_l,
                    has_mask,
                    ion_mode,
                    sid,
                    precursor_mz,
                    energy,
                ) = _HEADER_FMT.unpack(record[:_HEADER_SIZE])

                if magic != _MAGIC:
                    raise ValueError(
                        f"Invalid magic in record at index {idx} in '{lmdb_path}': "
                        f"{magic!r}"
                    )
                if version != _VERSION:
                    raise ValueError(
                        f"Unsupported version {version} in record at index {idx}."
                    )
                if rec_f != formula_length:
                    raise ValueError(
                        f"Formula length mismatch at index {idx} (spectrum_id={sid}): "
                        f"config={formula_length}, record={rec_f}."
                    )
                if rec_l > max_peaks:
                    raise ValueError(
                        f"Record at index {idx} (spectrum_id={sid}) has L={rec_l}, "
                        f"exceeds max_peaks={max_peaks}."
                    )

                body_size = (
                    formula_length * 4
                    + rec_l * formula_length * 4
                    + rec_l * 3 * 4
                )
                if has_mask == 1 and rec_l > 0:
                    body_size += rec_l * rec_l
                if len(record) < _HEADER_SIZE + body_size:
                    raise ValueError(
                        f"Record at index {idx} (spectrum_id={sid}) is too short "
                        f"for declared body: len={len(record)}, expected "
                        f">= {_HEADER_SIZE + body_size}."
                    )

                if with_mask and has_mask == 0 and rec_l > 0:
                    raise ValueError(
                        f"Mask requested but record at index {idx} "
                        f"(spectrum_id={sid}) has has_mask=0 and L={rec_l}."
                    )

                records.append((record, rec_l))
                headers.append((sid, rec_l, has_mask, ion_mode, precursor_mz, energy))
                l_max = max(l_max, rec_l)

        b = len(indices)
        f = formula_length
        formula = np.zeros((b, l_max, f), dtype=np.int32)
        cont = np.zeros((b, l_max, 3), dtype=np.float32)
        cls_formula = np.zeros((b, f), dtype=np.int32)
        cls_cont = np.zeros((b, 4), dtype=np.float32)
        padding_mask = np.zeros((b, l_max), dtype=bool)
        lengths = np.empty((b,), dtype=np.int64)
        spectrum_id = np.empty((b,), dtype=np.int64)
        mask = np.zeros((b, l_max, l_max), dtype=bool) if with_mask else None

        for i, ((record, rec_l), header) in enumerate(zip(records, headers)):
            sid, l, has_mask, ion_mode, precursor_mz, energy = header
            body = record[_HEADER_SIZE:]
            offset = 0

            cls_formula[i, :] = np.frombuffer(
                body, dtype=np.int32, count=f, offset=offset
            )
            offset += f * 4

            if l > 0:
                formula[i, :l, :] = np.frombuffer(
                    body, dtype=np.int32, count=l * f, offset=offset
                ).reshape(l, f)
                offset += l * f * 4

                cont[i, :l, :] = np.frombuffer(
                    body, dtype=np.float32, count=l * 3, offset=offset
                ).reshape(l, 3)
                offset += l * 3 * 4

                padding_mask[i, :l] = True

                if with_mask and has_mask == 1:
                    mask[i, :l, :l] = (  # type: ignore[index]
                        np.frombuffer(body, dtype=np.uint8, count=l * l, offset=offset)
                        .reshape(l, l)
                        .astype(bool)
                    )
                    offset += l * l

            cls_cont[i, 0] = precursor_mz
            cls_cont[i, 1] = energy
            if ion_mode == 0:
                cls_cont[i, 2] = 1.0
                cls_cont[i, 3] = 0.0
            elif ion_mode == 1:
                cls_cont[i, 2] = 0.0
                cls_cont[i, 3] = 1.0
            else:
                raise ValueError(
                    f"Invalid ion_mode={ion_mode} at index {indices[i]} "
                    f"(spectrum_id={sid})."
                )

            lengths[i] = l
            spectrum_id[i] = sid

        result: dict[str, np.ndarray] = {
            "formula": formula,
            "cont": cont,
            "cls_formula": cls_formula,
            "cls_cont": cls_cont,
            "padding_mask": padding_mask,
            "lengths": lengths,
            "spectrum_id": spectrum_id,
        }
        if with_mask:
            result["mask"] = mask  # type: ignore[assignment]
        return result
    finally:
        env.close()


class RustTokenReader:
    """High-level reader that is safe to pickle into DataLoader workers."""

    def __init__(self, lmdb_path: str, data_config: Any):
        self.lmdb_path = str(lmdb_path)
        self.formula_length = int(data_config.formula_length)
        self.max_peaks = int(data_config.max_peaks)
        self.with_mask = bool(
            getattr(data_config, "store_mask", False)
            and getattr(data_config, "mask_logic", "none") != "none"
        )
        self.backend = _choose_backend()

        if self.backend == "python" and _TOKEN_LOADER is not None:
            # Informative message when the user explicitly forced Python.
            if os.environ.get("TOKEN_LOADER_BACKEND", "").strip().lower() == "python":
                self._backend_msg = "TOKEN_LOADER_BACKEND=python fallback active."
            else:
                self._backend_msg = (
                    f"Rust extension unavailable ({_IMPORT_ERR}); using Python fallback."
                )
        else:
            self._backend_msg = ""

        # Per-worker cached Rust reader. These are not pickled.
        self._reader = None
        self._pid: int | None = None

    def __repr__(self) -> str:
        return (
            f"RustTokenReader(path={self.lmdb_path!r}, "
            f"backend={self.backend!r}, with_mask={self.with_mask})"
        )

    def _get_rust_reader(self):
        import token_loader

        if self._reader is None or os.getpid() != self._pid:
            cfg = token_loader.TokenConfig(
                self.max_peaks, self.formula_length, self.with_mask
            )
            self._reader = token_loader.TokenReader(self.lmdb_path, cfg)
            self._pid = os.getpid()
        return self._reader

    def read_batch(self, indices: list[int]) -> dict[str, np.ndarray]:
        if not indices:
            raise ValueError("read_batch requires a non-empty list of indices.")

        if self.backend == "rust":
            return self._get_rust_reader().read_batch(indices)

        return _python_read_batch(
            self.lmdb_path,
            indices,
            self.formula_length,
            self.max_peaks,
            self.with_mask,
        )
