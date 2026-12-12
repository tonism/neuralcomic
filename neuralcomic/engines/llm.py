"""Local text generation through the bundled llama-server."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path

import httpx

from neuralcomic import config, runtime_models, timings
from neuralcomic.engines import proc
from neuralcomic.engines.proc import hidden_kwargs

_LLAMA_NAMES = {"llama-server.exe", "llama-server"}


def _gpu_memory() -> tuple[int, int, int] | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
        line = (completed.stdout or "").strip().splitlines()
        if not line:
            return None
        parts = [int(piece.strip()) for piece in line[0].split(",")]
        if len(parts) < 3:
            return None
        return parts[0], parts[1], parts[2]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def card_ready(free: int, total: int, first_free: int) -> bool:
    """The story model has left, or the card already has room for a page."""
    if total > 0 and free >= int(total * 0.55):
        return True
    return free >= first_free + 512


def _wait_for_card() -> None:
    """Wait until VRAM comes back after the story model exits."""
    deadline = time.monotonic() + 8
    first_free = None
    previous_free = None
    steady = 0
    while time.monotonic() < deadline:
        sample = _gpu_memory()
        if sample is None:
            return
        _used, free, total = sample
        if first_free is None:
            first_free = free
        settled = previous_free is not None and abs(free - previous_free) <= 48
        if settled and card_ready(free, total, first_free):
            steady += 1
            if steady >= 2:
                return
        else:
            steady = 0
        previous_free = free
        time.sleep(0.25)


def executable_name(tasklist_line: str) -> str:
    line = tasklist_line.strip()
    if not line or line.upper().startswith("INFO:"):
        return ""
    if line.startswith('"'):
        end = line.find('"', 1)
        if end > 1:
            return line[1:end]
    return line.split(",")[0].strip().strip('"')


def listener_is_llama(name: str) -> bool:
    return name.casefold() in _LLAMA_NAMES


log = logging.getLogger("neuralcomic.llm")


def _help_text(exe: Path) -> str:
    try:
        completed = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("could not read llama-server help: %s", exc)
        return ""
    return (completed.stdout or "") + (completed.stderr or "")


def _pids_on_port(port: int) -> list[int]:
    if os.name != "nt":
        return []
    try:
        completed = subprocess.run(
            ["netstat", "-ano"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    token = f":{port}"
    found = []
    for line in (completed.stdout or "").splitlines():
        if "LISTENING" not in line or token not in line:
            continue
        parts = line.split()
        try:
            found.append(int(parts[-1]))
        except (ValueError, IndexError):
            continue
    return found


def _image_name(pid: int) -> str:
    if os.name != "nt" or pid <= 0:
        return ""
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    for line in (completed.stdout or "").splitlines():
        name = executable_name(line)
        if name:
            return name
    return ""


class LlmEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._loaded: tuple[str, str] | None = None

    def _base(self) -> str:
        return f"http://{config.LLM_HOST}:{config.LLM_PORT}"

    def running_choice(self) -> tuple[str, str] | None:
        """The story model and placement that are up right now."""
        proc = self._proc
        if proc is None or proc.poll() is not None or not self._loaded:
            return None
        if not self.healthy():
            return None
        return self._loaded

    def healthy(self) -> bool:
        try:
            response = httpx.get(self._base() + "/health", timeout=2)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    def start(self) -> None:
        if proc.closing() or proc.cancelled():
            raise RuntimeError("cancelled")
        choice = runtime_models.active("text")
        device = runtime_models.active_device("text")
        loaded = (choice.id, device)
        # Room is made before the lock, so a page load can stop this model
        # without the two starters waiting on each other.
        from neuralcomic import residency

        already = self.healthy() and (self._loaded is None or self._loaded == loaded)
        if not already and self._proc is not None and self._proc.poll() is None:
            self.stop()
        residency.acquire("text", already_up=already)
        with self._lock:
            if proc.closing() or proc.cancelled():
                raise RuntimeError("cancelled")
            choice = runtime_models.active("text")
            device = runtime_models.active_device("text")
            loaded = (choice.id, device)
            if self.healthy() and (self._loaded is None or self._loaded == loaded):
                self._loaded = loaded
                return
            if self.healthy():
                self._kill_locked()
            exe = config.llama_exe()
            model = choice.paths[0]
            if exe is None or not model.is_file():
                raise RuntimeError(f"{choice.name} is not on this PC")
            self._kill_locked()
            if self._foreign_listener():
                raise RuntimeError(
                    f"port {config.LLM_PORT} is in use by another program. Close it and try again."
                )
            help_text = _help_text(exe)
            table = next((item.path for item in choice.files if not item.resident), None)
            base = self._base_args(
                exe,
                model,
                help_text,
                moe=choice.moe and device != "gpu",
                draft=choice.draft,
                ngram=choice.ngram,
                ple=table,
            )
            started = time.monotonic()
            try:
                if device == "cpu":
                    self._launch(exe, base + ["-ngl", "0"])
                    self._wait_until_healthy()
                elif device == "gpu":
                    first = ["--fit", "on"] if "--fit" in help_text else ["-ngl", "99"]
                    self._launch(exe, base + first)
                    self._wait_until_healthy()
                else:
                    first = ["--fit", "on"] if "--fit" in help_text else ["-ngl", "12"]
                    try:
                        self._launch(exe, base + first)
                        self._wait_until_healthy()
                    except RuntimeError:
                        log.warning("text model did not stay up on the first layout, retrying with partial offload")
                        self._kill_locked()
                        self._launch(exe, base + ["-ngl", "12"])
                        self._wait_until_healthy()
            except RuntimeError:
                self._loaded = None
                raise
            self._loaded = loaded
            timings.remember_load("text", choice.id, device, time.monotonic() - started)
            if self._proc is not None and self._proc.pid:
                residency.note_commit("text", int(self._proc.pid))

    def release(self) -> None:
        """Stop the story model without waiting for the card to settle.

        Closing the window uses this. A model change uses stop(), which waits
        until the card has room for the next program.
        """
        with self._lock:
            self._kill_locked()
            self._loaded = None

    def stop(self) -> None:
        with self._lock:
            self._kill_locked()
            self._loaded = None
            _wait_for_card()

    def interrupt(self) -> None:
        """Stop the text model without waiting for start() to release its lock."""
        current = self._proc
        if current is not None and current.poll() is None:
            proc.kill_tree(current.pid)

    def _base_args(
        self,
        exe: Path,
        model: Path,
        help_text: str,
        *,
        moe: bool = False,
        draft: int = 0,
        ngram: bool = False,
        ple: Path | None = None,
    ) -> list[str]:
        args = [
            str(exe),
            "-m",
            str(model),
            "--host",
            config.LLM_HOST,
            "--port",
            str(config.LLM_PORT),
            "-c",
            "8192",
            "-t",
            "6",
        ]
        if ple is not None and "--ple" in help_text:
            args.extend(["--ple", str(ple)])
        if "--jinja" in help_text:
            args.append("--jinja")
        if "--reasoning-budget" in help_text:
            args.extend(["--reasoning-budget", "0"])
        elif "--reasoning" in help_text:
            args.extend(["--reasoning", "off"])
        if "--no-reasoning-preserve" in help_text:
            args.append("--no-reasoning-preserve")
        if moe and "--cpu-moe" in help_text:
            args.append("--cpu-moe")
        if draft and "--spec-type" in help_text:
            args.extend(["-np", "1", "--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft)])
        elif ngram and "--spec-type" in help_text:
            args.extend(["--spec-type", "ngram-cache"])
        if "--no-mmproj" in help_text:
            args.append("--no-mmproj")
        return args

    def _launch(self, exe: Path, args: list[str]) -> None:
        if proc.closing() or proc.cancelled():
            raise RuntimeError("cancelled")
        log_dir = config.VENDOR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "llama.log"
        if log_path.is_file() and log_path.stat().st_size > 2_000_000:
            backup = log_dir / "llama.log.1"
            backup.unlink(missing_ok=True)
            log_path.replace(backup)
        log_handle = open(log_path, "a", encoding="utf-8")
        log.info("starting llama-server")
        try:
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            self._proc = subprocess.Popen(
                args,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(exe.parent),
                creationflags=flags,
                **({"startupinfo": hidden_kwargs()["startupinfo"]} if os.name == "nt" else {}),
            )
            proc.register(self._proc)
            if proc.closing() or proc.cancelled():
                self._kill_locked()
                raise RuntimeError("cancelled")
        finally:
            log_handle.close()

    def _wait_until_healthy(self) -> None:
        deadline = time.time() + 180
        while time.time() < deadline:
            if proc.closing() or proc.cancelled():
                raise RuntimeError("cancelled")
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError("text model exited while loading. See vendor/logs/llama.log")
            if self.healthy():
                return
            time.sleep(0.4)
        raise RuntimeError("text model did not become ready. See vendor/logs/llama.log")

    def _foreign_listener(self) -> bool:
        for pid in _pids_on_port(config.LLM_PORT):
            name = _image_name(pid)
            if name and not listener_is_llama(name):
                return True
        return False

    def _kill_locked(self) -> None:
        pids = []
        if self._proc is not None and self._proc.poll() is None:
            pids.append(self._proc.pid)
        self._proc = None
        for pid in _pids_on_port(config.LLM_PORT):
            if listener_is_llama(_image_name(pid)):
                pids.append(pid)
        seen = set()
        for pid in pids:
            if pid in seen or pid <= 0:
                continue
            seen.add(pid)
            proc.kill_tree(pid)
            proc.forget(pid)
        if seen:
            time.sleep(0.4)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 3072,
        temperature: float = 0.8,
        presence_penalty: float | None = None,
        response_format: dict | None = None,
        allow_truncated: bool = False,
    ) -> str:
        self.start()
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if presence_penalty:
            payload["presence_penalty"] = presence_penalty
        if response_format is not None:
            payload["response_format"] = response_format
        try:
            response = httpx.post(self._base() + "/v1/chat/completions", json=payload, timeout=300)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError):
                detail = exc.response.text[-500:]
            raise RuntimeError(f"text model request failed: {exc} {detail}") from exc
        body = response.json()
        choice = body["choices"][0]
        content = choice["message"].get("content") or ""
        if choice.get("finish_reason") == "length" and not (allow_truncated and content.strip()):
            if allow_truncated:
                return ""
            raise RuntimeError("text model hit its length limit before finishing the scene")
        if not content.strip():
            if allow_truncated:
                return ""
            raise RuntimeError("text model returned an empty scene")
        return content


engine = LlmEngine()
