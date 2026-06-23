"""Logging helpers for the data-preparation pipeline.

Provides:
  * ``setup_data_logging(level)`` — idempotent configuration of root logging
    that streams to ``sys.stdout`` with a timestamped ``[DATA]`` prefix.
  * ``@log_function`` — decorator that logs ``[BEFORE] / [AFTER] / [ERROR]``
    around a function call, including RSS and elapsed time.
  * ``log_call(name, **context)`` — context manager for wrapping external /
    heavy calls (rdkit, polars I/O, process pools, etc.) with the same kind
    of instrumentation.

Only the Python standard library plus already-imported project dependencies
are required. ``psutil`` is optional — when absent, ``resource.getrusage`` is
used as a fallback for RSS sampling.
"""

from __future__ import annotations

import logging
import os
import resource
import sys
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Iterator, Mapping

# ---------------------------------------------------------------------------
# Optional psutil import — fall back to resource.getrusage when not present.
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised indirectly
    import psutil  # type: ignore

    _HAS_PSUTIL = True
except Exception:  # ImportError or environment error
    psutil = None  # type: ignore
    _HAS_PSUTIL = False


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------
_LOG_FORMAT = "%(asctime)s [DATA] %(name)s - %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_DATA_LOGGER_NAME = "src.data"

# Module-level flag so setup_data_logging() can be called multiple times
# (e.g. by tests, sub-commands, or by the package __init__ on first import)
# without re-attaching handlers to the root logger.
_LOGGING_CONFIGURED = False

_logger = logging.getLogger(_DATA_LOGGER_NAME)


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
_MAX_REPR = 80


def _summary(obj: Any) -> str:
    """Return a compact, single-line summary of *obj* suitable for logging.

    DataFrames, numpy arrays, lists/tuples, strings, paths, and ``None`` are
    recognized; everything else falls back to ``type(repr)`` truncated to
    ``_MAX_REPR`` characters.
    """
    if obj is None:
        return "None"

    # Polars DataFrame / LazyFrame (avoid hard import to keep this module light)
    cls_name = type(obj).__name__
    cls_module = getattr(type(obj), "__module__", "")
    if "polars" in cls_module and "DataFrame" in cls_name:
        try:
            n = obj.height
            m = obj.width
            return f"pl.{cls_name}(shape=({n},{m}))"
        except Exception:
            return f"pl.{cls_name}(...)"
    if "polars" in cls_module and "LazyFrame" in cls_name:
        try:
            schema = obj.collect_schema()
            return f"pl.{cls_name}(columns={len(schema.names())})"
        except Exception:
            return f"pl.{cls_name}(...)"

    # numpy ndarray
    if cls_name == "ndarray" or cls_module.startswith("numpy"):
        try:
            shape = obj.shape
            dtype = getattr(obj, "dtype", None)
            return f"ndarray(shape={shape}, dtype={dtype})"
        except Exception:
            return f"ndarray(...)"

    # Mapping (dict, etc.)
    if isinstance(obj, Mapping):
        try:
            return f"{cls_name}(len={len(obj)})"
        except Exception:
            return f"{cls_name}(...)"

    # list / tuple / set
    if isinstance(obj, (list, tuple, set, frozenset)):
        try:
            return f"{cls_name}(len={len(obj)})"
        except Exception:
            return f"{cls_name}(...)"

    # strings
    if isinstance(obj, str):
        return f"str(len={len(obj)})"

    # Path-like
    if isinstance(obj, Path) or cls_name in ("PosixPath", "WindowsPath"):
        return str(obj)

    # bytes
    if isinstance(obj, (bytes, bytearray)):
        return f"{cls_name}(len={len(obj)})"

    # Fallback: type + truncated repr
    try:
        r = repr(obj)
    except Exception:
        r = f"<unrepr {cls_name}>"
    if len(r) > _MAX_REPR:
        r = r[: _MAX_REPR - 1] + "…"
    return f"{cls_name}({r})"


def _summarize_args(args: tuple, kwargs: dict) -> str:
    """Build the ``(arg1, arg2, kw=val)`` style argument summary."""
    parts: list[str] = []
    for a in args:
        parts.append(_summary(a))
    for k, v in kwargs.items():
        parts.append(f"{k}={_summary(v)}")
    return ", ".join(parts)


def _summarize_context(context: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={_summary(v)}" for k, v in context.items())


# ---------------------------------------------------------------------------
# RSS / memory helper
# ---------------------------------------------------------------------------
def _rss_mb() -> str | None:
    """Return current RSS in MB as a string, or ``None`` if unavailable."""
    if _HAS_PSUTIL and psutil is not None:
        try:
            rss_bytes = psutil.Process().memory_info().rss
            return f"{rss_bytes / (1024 * 1024):.1f}"
        except Exception:
            pass
    try:
        # On Linux, ru_maxrss is in kilobytes. On macOS it's in bytes.
        # Assume Linux (KB) — the project targets Linux per the codebase.
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Heuristic: if the value is implausibly small as MB, it must be bytes.
        mb = rss_kb / 1024.0
        if mb < 1.0 and rss_kb > 0:
            mb = rss_kb / (1024.0 * 1024.0)
        return f"{mb:.1f}"
    except Exception:
        return None


def _rss_label() -> str:
    mb = _rss_mb()
    return f" rss={mb}MB" if mb is not None else " rss=?MB"


def _elapsed_label(start: float) -> str:
    return f" elapsed={time.perf_counter() - start:.3f}s"


# ---------------------------------------------------------------------------
# setup_data_logging
# ---------------------------------------------------------------------------
def setup_data_logging(level: int | str | None = None) -> None:
    """Configure the root logger for the data pipeline (idempotent).

    Resolution order for the log level:
      1. ``level`` argument (highest priority)
      2. ``DATA_LOG_LEVEL`` environment variable
      3. ``logging.INFO``

    The function is a no-op after the first successful call (per the
    module-level ``_LOGGING_CONFIGURED`` flag), so importing the package
    multiple times or calling this from several places is safe. The root
    logger's level is only changed when the user has not already configured
    logging (i.e. no handlers are attached).
    """
    global _LOGGING_CONFIGURED

    root = logging.getLogger()
    user_already_configured = bool(root.handlers)

    if not _LOGGING_CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
        # Only attach if the user has not configured logging themselves.
        if not user_already_configured:
            root.addHandler(handler)
        # Tag this handler so we can identify it across calls
        handler._data_pipeline_handler = True  # type: ignore[attr-defined]
        _LOGGING_CONFIGURED = True

    # Determine the desired level
    chosen: int | str | None = level
    if chosen is None:
        env_level = os.environ.get("DATA_LOG_LEVEL")
        if env_level:
            chosen = env_level
    if chosen is None:
        chosen = logging.INFO

    # Only set the root level if the user has not configured logging.
    if not user_already_configured:
        try:
            root.setLevel(chosen)
        except Exception:
            pass

    # Ensure the data logger itself is at least at the chosen level
    try:
        _logger.setLevel(chosen)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# @log_function decorator
# ---------------------------------------------------------------------------
def log_function(func):
    """Decorator: log ``[BEFORE]/[AFTER]/[ERROR]`` around ``func``.

    The fully-qualified ``module.qualname`` of the function is used in the
    message body, so the surrounding logger name does not need to be
    re-derived.
    """
    module = getattr(func, "__module__", "?")
    qualname = getattr(func, "__qualname__", getattr(func, "__name__", "?"))
    fq_name = f"{module}.{qualname}"

    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        _logger.info(
            "[BEFORE] %s(%s)%s",
            fq_name,
            _summarize_args(args, kwargs),
            _rss_label(),
        )
        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            _logger.error(
                "[ERROR] %s raised %s: %s%s%s",
                fq_name,
                type(exc).__name__,
                exc,
                _rss_label(),
                _elapsed_label(t0),
                exc_info=False,
            )
            raise
        _logger.info(
            "[AFTER] %s -> %s%s%s",
            fq_name,
            _summary(result),
            _rss_label(),
            _elapsed_label(t0),
        )
        return result

    return wrapper


# ---------------------------------------------------------------------------
# log_call context manager
# ---------------------------------------------------------------------------
@contextmanager
def log_call(name: str, **context: Any) -> Iterator[None]:
    """Context manager: log ``[BEFORE]/[AFTER]/[ERROR]`` around a heavy call.

    Usage::

        with log_call("rdkit.get_fp_list", n_smiles=len(smiles)):
            fps, _valid = get_fp_list(smiles, params)

    The ``context`` keyword arguments are summarized compactly (length,
    shape, type) — they are not dumped in full.
    """
    t0 = time.perf_counter()
    ctx_repr = _summarize_context(context) if context else ""
    _logger.info(
        "[BEFORE] %s context={%s}%s",
        name,
        ctx_repr,
        _rss_label(),
    )
    try:
        yield
    except BaseException as exc:
        _logger.error(
            "[ERROR] %s raised %s: %s%s%s",
            name,
            type(exc).__name__,
            exc,
            _rss_label(),
            _elapsed_label(t0),
            exc_info=False,
        )
        raise
    _logger.info(
        "[AFTER] %s%s%s",
        name,
        _rss_label(),
        _elapsed_label(t0),
    )


__all__ = [
    "log_call",
    "log_function",
    "setup_data_logging",
]
