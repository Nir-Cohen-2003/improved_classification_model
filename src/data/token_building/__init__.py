"""
Token-based spectrum representation — Rust-backed implementation.

This package provides the Rust-powered token reader for training/inference.

Public surface:
- :class:`RustTokenReader` : pickle-safe high-level reader for DataLoader workers
"""

from .rust_loader import RustTokenReader

__all__ = [
    "RustTokenReader",
]
