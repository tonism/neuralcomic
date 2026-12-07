"""Subprocess calls that stay off the desktop.

The game is a window. The text, image, and voice tools are console
programs, and on Windows each one would otherwise open its own window.
Long-running tools are registered so quit and abort can stop them.
"""

from __future__ import annotations

import os
import subprocess
import threading
from typing import Any

class CatchupDropped(RuntimeError):
    """The player moved on. This page, narration, or loop can stop."""


_lock = threading.Lock()
_live: dict[int, subprocess.Popen] = {}
_cancel = threading.Event()
_closing = threading.Event()
_drop_catchup = threading.Event()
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


def cancelled() -> bool:
    return _cancel.is_set()


def closing() -> bool:
    """The window is going away. New tools must not start."""
    return _closing.is_set()


def clear_cancel() -> None:
    _cancel.clear()


def request_close() -> None:
    """Stop every tool the window started, and refuse to start another."""
    _closing.set()
    request_cancel()


def register(proc: subprocess.Popen) -> None:
    if proc.pid:
        with _lock:
            _live[proc.pid] = proc


def forget(pid: int) -> None:
    with _lock:
        _live.pop(pid, None)


def kill_tree(pid: int) -> None:
    if pid <= 0:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
            **hidden_kwargs(),
        )
        return
    subprocess.run(["kill", "-9", str(pid)], capture_output=True, check=False)


def stop_children() -> None:
    with _lock:
        procs = list(_live.values())
        _live.clear()
    for proc in procs:
        if proc.poll() is None:
            kill_tree(proc.pid)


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
            _live.pop(proc.pid, None)
    for proc in doomed:
        if proc.poll() is None:
            kill_tree(proc.pid)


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
    if closing() or cancelled():
        raise RuntimeError("cancelled")
    windows: dict[str, Any] = {}
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        windows = {
            "creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            "startupinfo": startupinfo,
        }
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
        **windows,
    )
    register(proc)
    if survive_catchup and proc.pid:
        with _lock:
            _survive.add(proc.pid)
    if closing() or cancelled():
        kill_tree(proc.pid)
        forget(proc.pid)
        raise RuntimeError("cancelled")
    try:
        if on_output is None:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                kill_tree(proc.pid)
                stdout, stderr = proc.communicate()
                raise
            return subprocess.CompletedProcess(args, proc.returncode or 0, stdout, stderr)
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []

        def _read(pipe, parts: list[str]) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    parts.append(line)
                    try:
                        on_output(line)
                    except Exception:
                        pass
            finally:
                pipe.close()

        readers = [
            threading.Thread(target=_read, args=(proc.stdout, stdout_parts), daemon=True),
            threading.Thread(target=_read, args=(proc.stderr, stderr_parts), daemon=True),
        ]
        for reader in readers:
            reader.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            proc.wait()
            for reader in readers:
                reader.join(timeout=2)
            raise
        for reader in readers:
            reader.join(timeout=2)
        return subprocess.CompletedProcess(
            args,
            proc.returncode or 0,
            "".join(stdout_parts),
            "".join(stderr_parts),
        )
    finally:
        with _lock:
            _survive.discard(proc.pid)
            _live.pop(proc.pid, None)
