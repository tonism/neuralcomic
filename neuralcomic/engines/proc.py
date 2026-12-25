"""Subprocess calls that stay off the desktop.

The game is a window. The text, image, and voice tools are console
programs, and on Windows each one would otherwise open its own window.
Long-running tools are registered so quit and abort can stop them.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("neuralcomic.proc")


class CatchupDropped(RuntimeError):
    """The player moved on. This page, narration, or loop can stop."""


_lock = threading.Lock()
_live: dict[int, subprocess.Popen] = {}
_cancel = threading.Event()
_closing = threading.Event()
_drop_catchup = threading.Event()
_phase_abort = threading.Event()
_survive: set[int] = set()


def hidden_kwargs() -> dict[str, Any]:
    if os.name != "nt":
        return {}
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": info,
        "creationflags": subprocess.CREATE_NO_WINDOW,
    }


def _child_kwargs() -> dict[str, Any]:
    kwargs = hidden_kwargs()
    if os.name == "nt":
        kwargs["creationflags"] |= subprocess.CREATE_NEW_PROCESS_GROUP
    return kwargs


def cancelled() -> bool:
    return _cancel.is_set()


def phase_aborted() -> bool:
    """True after one scene-media worker has already failed."""
    return _phase_abort.is_set()


def request_phase_abort() -> None:
    """Stop the rest of this scene's media. The failed job reports the error."""
    _phase_abort.set()
    stop_children()


def clear_phase_abort() -> None:
    _phase_abort.clear()


def closing() -> bool:
    """The window is going away. New tools must not start."""
    return _closing.is_set()


def clear_cancel() -> None:
    _cancel.clear()


def request_close() -> None:
    """Stop every tool the window started, and refuse to start another."""
    _closing.set()
    request_cancel()


def register(proc: subprocess.Popen, *, survive_catchup: bool = False) -> None:
    if proc.pid:
        with _lock:
            _live[proc.pid] = proc
            if survive_catchup:
                _survive.add(proc.pid)
            else:
                _survive.discard(proc.pid)


def forget(pid: int, *, child: subprocess.Popen | None = None) -> None:
    with _lock:
        if child is not None and _live.get(pid) is not child:
            return
        _live.pop(pid, None)
        _survive.discard(pid)


def kill_tree(pid: int) -> None:
    if pid <= 0:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
        return
    subprocess.run(["kill", "-9", str(pid)], capture_output=True, timeout=5, check=False)


def stop_process(child: subprocess.Popen | None) -> bool:
    """Reap our child, even if it already exited. Never infer ownership from a port."""
    if child is None:
        return False
    running = child.poll() is None
    if running:
        try:
            kill_tree(child.pid)
            child.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                child.kill()
                child.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                # Keep it registered so a later shutdown can try again.
                log.warning("could not stop child %s", child.pid, exc_info=True)
                return False
    forget(child.pid, child=child)
    return running


def stop_children() -> None:
    with _lock:
        procs = list(_live.values())
    for proc in procs:
        stop_process(proc)


def request_cancel() -> None:
    _cancel.set()
    stop_children()


def catchup_dropped() -> bool:
    return _drop_catchup.is_set()


def request_catchup_drop() -> None:
    """Stop a page or narration the player has already left behind."""
    _drop_catchup.set()


def clear_catchup_drop() -> None:
    _drop_catchup.clear()


def stop_except(keep: set[int]) -> None:
    """Stop tools other than the ones a following scene still needs.

    A music cue is in the survived set and is left running.
    """
    with _lock:
        spared = set(keep) | set(_survive)
        doomed = [proc for pid, proc in _live.items() if pid not in spared]
    for proc in doomed:
        stop_process(proc)


def require_free_port(host: str, port: int) -> None:
    """An existing server may belong to another game, even if it has the same name."""
    with socket.socket() as probe:
        probe.settimeout(0.25)
        if probe.connect_ex((host, port)) == 0:
            raise RuntimeError(f"port {port} is in use by another program. Close it and try again.")


def _check_launch(survive_catchup: bool) -> None:
    if closing() or cancelled() or phase_aborted():
        raise RuntimeError("cancelled")
    if not survive_catchup and catchup_dropped():
        raise CatchupDropped("dropped")


def launch_server(exe: Path, args: list[str], log_path: Path) -> subprocess.Popen:
    """Launch a resident model. Dropping a scene leaves idle servers up."""
    _check_launch(survive_catchup=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.is_file() and log_path.stat().st_size > 2_000_000:
        log_path.replace(log_path.with_suffix(".log.1"))
    log.info("starting %s", exe.stem)
    with log_path.open("a", encoding="utf-8") as handle:
        child = subprocess.Popen(
            args,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(exe.parent),
            **_child_kwargs(),
        )
    register(child, survive_catchup=True)
    if closing() or cancelled():
        stop_process(child)
        raise RuntimeError("cancelled")
    return child


def run(
    args: list[str],
    *,
    timeout: float,
    cwd: str,
    env: dict[str, str] | None = None,
    on_output=None,
    survive_catchup: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a tool and remember it until it exits, so abort can stop it.

    on_output, when set, is called with each line as it arrives. That is how
    a load can be split from the work that follows.
    """
    _check_launch(survive_catchup)
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        cwd=cwd,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_child_kwargs(),
    )
    register(proc, survive_catchup=survive_catchup)
    readers = []
    try:
        _check_launch(survive_catchup)
        if on_output is None:
            stdout, stderr = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        def _read(pipe, parts: list[str]) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    parts.append(line)
                    try:
                        on_output(line)
                    except Exception:
                        # Keep draining the pipe; a failed progress callback must
                        # not block the child on its next write.
                        log.debug("Tool output callback failed", exc_info=True)
            finally:
                pipe.close()

        for pipe, parts in ((proc.stdout, stdout_parts), (proc.stderr, stderr_parts)):
            reader = threading.Thread(target=_read, args=(pipe, parts), daemon=True)
            reader.start()
            readers.append(reader)
        proc.wait(timeout=timeout)
    finally:
        stop_process(proc)
        for reader in readers:
            reader.join(timeout=2)
        # A cancellation or a failed thread start can leave one or both
        # pipes without a reader to close them.
        for pipe in (proc.stdout, proc.stderr)[len(readers) :]:
            pipe.close()
    return subprocess.CompletedProcess(
        args,
        proc.returncode,
        "".join(stdout_parts),
        "".join(stderr_parts),
    )
