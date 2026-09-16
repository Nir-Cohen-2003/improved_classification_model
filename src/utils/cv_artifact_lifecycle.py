"""Small ownership-safe lifecycle helpers for disposable CV stages."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import uuid
from typing import Any, Iterator


@dataclass
class OwnedCVStage:
    path: Path
    artifact_kind: str
    owner: str
    _lock_handle: Any = None
    _entered: bool = False
    _transferred: bool = False

    @classmethod
    def create(cls, parent: str | Path, *, artifact_kind: str, owner: str) -> "OwnedCVStage":
        root = Path(parent).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        path = root / f".cv-{artifact_kind}-{uuid.uuid4().hex}"
        path.mkdir()
        marker = path / "owner.json"
        payload = {
            "schema": "cv-owned-stage-v1",
            "artifact_kind": artifact_kind,
            "owner": owner,
            "path": str(path),
            "status": "active",
        }
        atomic_json(marker, payload)
        return cls(path=path, artifact_kind=artifact_kind, owner=owner)

    def __enter__(self) -> "OwnedCVStage":
        import fcntl
        lock_path = self.path / ".lease"
        self._lock_handle = lock_path.open("a+")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_handle.close()
            self._lock_handle = None
            raise RuntimeError(f"CV owned stage is actively leased: path={self.path}.")
        self._entered = True
        return self

    def release_after_transfer(self) -> None:
        """Release the lease after the stage directory was atomically adopted."""
        if self._lock_handle is not None:
            import fcntl
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None
        self._entered = False
        self._transferred = True

    def __exit__(self, exc_type, exc, tb) -> None:
        cleanup_error = None
        try:
            if self.path.exists() and not self._transferred:
                marker = self.path / "owner.json"
                if marker.exists():
                    payload = json.loads(marker.read_text())
                    payload["status"] = "complete" if exc_type is None else "failed"
                    atomic_json(marker, payload)
                shutil.rmtree(self.path)
        except BaseException as error:
            cleanup_error = error
        finally:
            if self._lock_handle is not None:
                import fcntl
                fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
                self._lock_handle.close()
                self._lock_handle = None
            self._entered = False
        if cleanup_error is not None:
            if exc is None:
                raise cleanup_error
            # Never suppress a cleanup failure merely because another failure
            # is already being propagated: both determine whether retry is
            # safe and must remain visible to the caller.
            raise BaseExceptionGroup("CV stage failed and cleanup also failed", [exc, cleanup_error])



def atomic_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
    with temporary.open("wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def recover_owned_cv_stages(parent: str | Path, *, artifact_kind: str, owner: str | None = None) -> list[Path]:
    """Remove only stale, marker-proven disposable stages."""
    root = Path(parent).expanduser().resolve()
    if not root.exists():
        return []
    removed: list[Path] = []
    for candidate in root.glob(f".cv-{artifact_kind}-*"):
        if candidate.is_symlink() or not candidate.is_dir():
            continue
        marker = candidate / "owner.json"
        try:
            payload = json.loads(marker.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("schema") != "cv-owned-stage-v1" or payload.get("artifact_kind") != artifact_kind:
            continue
        if owner is not None and payload.get("owner") != owner:
            continue
        declared = payload.get("path")
        if not isinstance(declared, str) or Path(declared).expanduser().resolve() != candidate.resolve():
            continue
        lease = candidate / ".lease"
        if candidate.is_symlink() or marker.is_symlink() or lease.is_symlink():
            continue
        try:
            with lease.open("a+") as handle:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(candidate)
                removed.append(candidate)
        except (OSError, RuntimeError):
            continue
    return removed
