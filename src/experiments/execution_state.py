"""Small atomic state primitives shared by experiment executors."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def atomic_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)


def sha256(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {source}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def journal_event(path: str | Path, **event: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": time.time(), **event}
    line = json.dumps(payload, sort_keys=True)
    with destination.open("a") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    def __init__(self, root: str | Path):
        self.path = Path(root) / "journal.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, **event: Any) -> None:
        print(json.dumps(event, sort_keys=True), flush=True)
        journal_event(self.path, **event)
