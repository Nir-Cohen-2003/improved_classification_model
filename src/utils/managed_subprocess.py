"""Run a child in an owned process group and verify group cleanup."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Mapping, Sequence

import psutil


class ProcessGroupCleanupError(RuntimeError):
    """Owned descendants could not be confirmed stopped; backing storage must remain."""


def _group_members(pgid: int) -> list[dict[str, object]]:
    members = []
    for process in psutil.process_iter(("pid", "status", "cmdline")):
        try:
            if os.getpgid(process.pid) == pgid:
                status = process.info["status"]
                if status not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                    members.append({"pid": process.pid, "pgid": pgid, "status": status, "command": process.info["cmdline"]})
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
        except PermissionError as exc:
            members.append({"pid": process.pid, "pgid": "uninspectable", "status": repr(exc), "command": process.info.get("cmdline")})
    return members


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _wait_group_stopped(pgid: int, timeout: float) -> list[dict[str, object]]:
    deadline = time.monotonic() + timeout
    remaining = _group_members(pgid)
    while remaining and time.monotonic() < deadline:
        time.sleep(0.05)
        remaining = _group_members(pgid)
    return remaining


def _tracked_descendants(descendants: dict[int, float]) -> list[dict[str, object]]:
    members: list[dict[str, object]] = []
    for pid, created in descendants.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() != created:
                continue
            status = process.status()
            if status not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                members.append({"pid": pid, "pgid": os.getpgid(pid), "status": status, "command": process.cmdline()})
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
        except PermissionError as exc:
            members.append({"pid": pid, "pgid": "uninspectable", "status": repr(exc), "command": "unknown"})
    return members


def _signal_tracked(descendants: dict[int, float], sig: int) -> None:
    for pid, created in descendants.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == created and process.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                os.kill(pid, sig)
        except (psutil.NoSuchProcess, ProcessLookupError):
            pass


def _remaining(pgid: int, descendants: dict[int, float]) -> list[dict[str, object]]:
    grouped = _group_members(pgid)
    known = {member["pid"] for member in grouped}
    grouped.extend(member for member in _tracked_descendants(descendants) if member["pid"] not in known)
    return grouped


def _wait_owned_stopped(pgid: int, descendants: dict[int, float], timeout: float) -> list[dict[str, object]]:
    deadline = time.monotonic() + timeout
    remaining = _remaining(pgid, descendants)
    while remaining and time.monotonic() < deadline:
        time.sleep(0.05)
        remaining = _remaining(pgid, descendants)
    return remaining


def cleanup_process_group(
    pgid: int, *, term_grace: float = 5.0, kill_grace: float = 5.0,
    owned_descendants: dict[int, float] | None = None,
) -> None:
    """TERM/KILL group members and tracked descendants, then verify termination."""
    descendants = owned_descendants or {}
    try:
        members = _remaining(pgid, descendants)
        if not members:
            return
        _signal_group(pgid, signal.SIGTERM)
        _signal_tracked(descendants, signal.SIGTERM)
        members = _wait_owned_stopped(pgid, descendants, term_grace)
        if members:
            _signal_group(pgid, signal.SIGKILL)
            _signal_tracked(descendants, signal.SIGKILL)
            members = _wait_owned_stopped(pgid, descendants, kill_grace)
        if members:
            raise ProcessGroupCleanupError(
                f"Owned process group pgid={pgid} still has running members after TERM/KILL verification: {members!r}."
            )
    except ProcessGroupCleanupError:
        raise
    except BaseException as exc:
        raise ProcessGroupCleanupError(
            f"Could not inspect, signal, or verify owned process group pgid={pgid}: {exc!r}."
        ) from exc


def run_managed(command: Sequence[str], *, env: Mapping[str, str]) -> subprocess.CompletedProcess:
    """Run with inherited stdio; defer runner signals until group cleanup is verified."""
    process = subprocess.Popen(command, env=dict(env), start_new_session=True)
    pgid = process.pid
    original_error: BaseException | None = None
    returncode: int | None = None
    pending_signal: list[int] = []
    descendants: dict[int, float] = {}
    cleaning = False
    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def interrupt(signum, frame):
        pending_signal.append(signum)
        if not cleaning:
            raise InterruptedError(f"Runner received signal {signum} while child pid={process.pid} was active.")

    installed_handlers: list[int] = []
    try:
        for sig in previous_handlers:
            installed_handlers.append(sig)
            signal.signal(sig, interrupt)
        while process.poll() is None:
            try:
                for child in psutil.Process(process.pid).children(recursive=True):
                    descendants[child.pid] = child.create_time()
            except psutil.NoSuchProcess:
                pass
            time.sleep(0.05)
        returncode = process.returncode
    except BaseException as exc:
        original_error = exc
    finally:
        cleaning = True

    cleanup_error = None
    try:
        if original_error is not None:
            try:
                _signal_group(pgid, signal.SIGTERM)
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _signal_group(pgid, signal.SIGKILL)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired as wait_error:
                    raise ProcessGroupCleanupError(
                        f"Direct child pid={process.pid}, pgid={pgid} did not reap within bounded post-KILL wait; "
                        f"returncode={process.returncode!r}."
                    ) from wait_error
            except ProcessLookupError:
                pass
        cleanup_process_group(pgid, owned_descendants=descendants)
    except BaseException as exc:
        cleanup_error = exc
    finally:
        for sig, handler in previous_handlers.items():
            if signal.getsignal(sig) != handler:
                signal.signal(sig, handler)

    if cleanup_error is not None:
        raise ProcessGroupCleanupError(
            f"Cleanup failed for pgid={pgid} after child returncode={process.returncode!r}, "
            f"original outcome={original_error!r}: {cleanup_error!r}."
        ) from (original_error or cleanup_error)
    if pending_signal:
        signum = pending_signal[0]
        raise InterruptedError(
            f"Runner received signal {signum}; child returncode={process.returncode!r} and process group pgid={pgid} were verified stopped."
        ) from original_error
    if original_error is not None:
        raise original_error
    if returncode is None:
        raise RuntimeError(f"Child pid={process.pid} exited without a return code.")
    return subprocess.CompletedProcess(command, returncode)
