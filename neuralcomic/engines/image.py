"""Local panel rendering through the bundled stable-diffusion.cpp.

When the art model fits beside the story model, the page is drawn by
sd-server and those weights stay loaded. Otherwise sd-cli draws one page
and the weights leave.
A page already in flight finishes on the tool it started with.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path

import httpx

from neuralcomic import config, runtime_models, timings
from neuralcomic.director import compose_image_prompt
from neuralcomic.engines import proc
from neuralcomic.engines.proc import hidden_kwargs

_PNG = b"\x89PNG\r\n\x1a\n"


class BlankPage(RuntimeError):
    """The file is one flat color. The draw is tried once more, then reported."""


def page_is_flat(path: Path) -> bool:
    """True when the picture is one color, the way a failed draw comes out white.

    A file that cannot be read is left alone. The PNG check already decided
    whether it is a finished file.
    """
    try:
        from PIL import Image

        with Image.open(path) as image:
            small = image.convert("RGB").resize((32, 32), Image.Resampling.BOX)
            raw = small.tobytes()
    except (OSError, ValueError):
        return False
    if len(raw) < 6:
        return False
    return all(max(raw[offset::3]) - min(raw[offset::3]) <= 16 for offset in range(3))


def _keep_page(path: Path) -> None:
    if not page_is_flat(path):
        return
    path.unlink(missing_ok=True)
    log.warning("image model error: the page came out as one flat color")
    raise BlankPage("The page came out blank.")


def image_ready(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 32:
            return False
        with path.open("rb") as handle:
            if handle.read(8) != _PNG:
                return False
            handle.seek(-12, os.SEEK_END)
            tail = handle.read(12)
        return len(tail) == 12 and tail[4:8] == b"IEND"
    except OSError:
        return False


def partial_image_path(output: Path) -> Path:
    # The image tool appends .png unless the path already ends in an image
    # extension. p0.png.part was saved as p0.png.part.png and then missed.
    return output.with_name(f"{output.stem}.part.png")


def claim_finished_page(output: Path) -> bool:
    """Keep a page that is already on disk, including one saved under the old temporary name.

    A flat page is dropped so the scene draws it again.
    """
    if image_ready(output):
        if page_is_flat(output):
            output.unlink(missing_ok=True)
            return False
        return True
    for path in (
        output.with_name(output.name + ".part.png"),
        partial_image_path(output),
        Path(str(partial_image_path(output)) + ".png"),
    ):
        if path != output and image_ready(path):
            path.replace(output)
            if page_is_flat(output):
                output.unlink(missing_ok=True)
                return False
            return True
    return False


def _discard_partials(partial: Path) -> None:
    partial.unlink(missing_ok=True)
    Path(str(partial) + ".png").unlink(missing_ok=True)

_NEED_MB = re.compile(r"need\s+([0-9]+(?:\.[0-9]+)?)\s*MB", re.IGNORECASE)
_HAVE_MB = re.compile(r"available\s+([0-9]+(?:\.[0-9]+)?)\s*MB", re.IGNORECASE)


def _memory_clause(text: str) -> str | None:
    """How much room the card was short, when the tool reported it."""
    lowered = text.lower()
    if (
        "workspace capacity" not in lowered
        and "cannot make enough memory" not in lowered
        and "out of memory" not in lowered
    ):
        return None
    need = _NEED_MB.search(text)
    have = _HAVE_MB.search(text)
    if need and have:
        needed = int(float(need.group(1)))
        free = int(float(have.group(1)))
        return f"It needed {needed} MB and had {free} MB free."
    return ""


def _failure_phase(text: str) -> str:
    """The step that actually failed: reading, drawing, or finishing."""
    phase = ""
    for line in text.splitlines():
        lowered = line.lower()
        if "failed" not in lowered and "[e]" not in lowered:
            continue
        if any(word in lowered for word in ("sampling", "diffusion model", "flux")):
            phase = "drawing"
        elif any(word in lowered for word in ("qwen", "conditioner", "learned_condition")):
            phase = "reading"
        elif "decode" in lowered or "vae" in lowered:
            phase = "finishing"
    return phase


def image_failure(text: str) -> str:
    """A player-facing line that names the step and the card, when the tool reported them."""
    phase = _failure_phase(text)
    memory = _memory_clause(text)
    if memory is not None and phase == "drawing":
        sentence = "The card ran out of memory while drawing the page."
        return f"{sentence} {memory}" if memory else sentence
    if memory is not None and phase == "reading":
        sentence = "The card ran out of memory while reading the scene for the picture."
        return f"{sentence} {memory}" if memory else sentence
    if memory is not None and phase == "finishing":
        sentence = "The card ran out of memory while finishing the picture."
        return f"{sentence} {memory}" if memory else sentence
    if memory is not None:
        sentence = "The card ran out of memory while making the picture."
        return f"{sentence} {memory}" if memory else sentence
    if phase == "drawing":
        return "The page failed while drawing."
    if phase == "reading":
        return "The page failed while reading the scene for the picture."
    if phase == "finishing":
        return "The page failed while finishing the picture."
    return "The page could not be drawn."


log = logging.getLogger("neuralcomic.image")

_HELP: dict[str, str] = {}
_SERVER_NAMES = {"sd-server.exe", "sd-server"}


def _help_text(exe: Path) -> str:
    cached = _HELP.get(exe.name)
    if cached is not None:
        return cached
    completed = subprocess.run(
        [str(exe), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        **hidden_kwargs(),
    )
    text = (completed.stdout or "") + (completed.stderr or "")
    _HELP[exe.name] = text
    return text


def _has(help_text: str, flag: str) -> bool:
    return flag in help_text


def _free_vram_mib() -> int | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
        line = (completed.stdout or "").strip().splitlines()
        if not line:
            return None
        return int(line[0].split(",")[0].strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _vram_budget(free_mib: int | None) -> str | None:
    """A GiB cap that keeps the card's scratch reserve out of a one-piece plan."""
    if free_mib is None:
        return None
    # The capacity check holds back 512 MiB of scratch on top of the compute
    # buffer. Flux 3's one-piece plan ignores that and then misses by a few
    # dozen megabytes. Sitting the budget under the reserve makes the tool
    # cut the graph into slices when that one piece would not actually fit.
    room = free_mib - 640
    if room < 1024:
        return None
    return f"{room / 1024:.2f}"


def _device_args(help_text: str, device: str, free_mib: int | None = None, *, vae: bool = True) -> list[str]:
    args: list[str] = []
    if device == "cpu":
        if not _has(help_text, "--backend"):
            raise RuntimeError("this image build cannot run entirely on the CPU")
        args.extend(["--backend", "cpu"])
    elif device == "hybrid":
        # Weights stay in RAM. The text encoder stays on the CPU. The diffusion
        # math still runs on the card. A positive --max-vram is what makes this
        # build cut Flux 3 into slices; a negative value turns that cut off
        # while the text encoder is on the CPU.
        if _has(help_text, "--offload-to-cpu"):
            args.append("--offload-to-cpu")
        if _has(help_text, "--backend"):
            args.extend(["--backend", "te=cpu"])
        budget = _vram_budget(free_mib)
        if budget and _has(help_text, "--max-vram"):
            args.extend(["--max-vram", budget])
    if vae and _has(help_text, "--vae-tiling"):
        args.append("--vae-tiling")
    return args


def _cfg(choice) -> float:
    value = getattr(choice, "cfg", None)
    return config.IMAGE_CFG if value is None else float(value)


def _encoder_kind(choice) -> str:
    return getattr(choice, "encoder", "llm") or "llm"


def _sampling_method(choice) -> str:
    return getattr(choice, "sampler", "") or "euler"


def _model_args(choice) -> list[str]:
    """Diffusion file, then the VAE and encoder that family uses.

    A packed file already holds the VAE and the text encoder, so it is one model.
    """
    paths = list(choice.paths)
    if _encoder_kind(choice) == "packed":
        return ["-m", str(paths[0])]
    if _encoder_kind(choice) == "t5":
        diffusion, encoder = paths
        return ["--diffusion-model", str(diffusion), "--t5xxl", str(encoder)]
    diffusion, vae, encoder = paths
    return ["--diffusion-model", str(diffusion), "--vae", str(vae), "--llm", str(encoder)]


def _require_weights(choice) -> None:
    paths = list(choice.paths)
    if _encoder_kind(choice) == "packed":
        pairs = ((paths[0], "image model"),)
    elif _encoder_kind(choice) == "t5":
        pairs = ((paths[0], "image model"), (paths[1], "image text encoder"))
    else:
        pairs = ((paths[0], "image model"), (paths[1], "VAE"), (paths[2], "image text encoder"))
    for path, label in pairs:
        if not path.is_file():
            raise RuntimeError(f"{choice.name} is not on this PC ({label})")


def render_panel(
    bible: dict[str, str],
    image_prompt: str,
    output: Path,
    *,
    reference: Path | None = None,
    seed: int | None = None,
) -> int:
    """Draw the page. A flat color is an error and is drawn once more, quietly."""
    for attempt in range(2):
        try:
            return _draw_panel(
                bible,
                image_prompt,
                output,
                reference=reference,
                seed=seed if attempt == 0 else None,
            )
        except BlankPage:
            if attempt == 0:
                continue
            raise RuntimeError("The page came out blank.") from None
    raise RuntimeError("The page came out blank.")


def _draw_panel(
    bible: dict[str, str],
    image_prompt: str,
    output: Path,
    *,
    reference: Path | None = None,
    seed: int | None = None,
) -> int:
    choice = runtime_models.active("image")
    device = runtime_models.active_device("image")
    _require_weights(choice)

    output.parent.mkdir(parents=True, exist_ok=True)
    if claim_finished_page(output):
        return seed if seed is not None else random.randint(1, 2_000_000_000)
    seed = seed if seed is not None else random.randint(1, 2_000_000_000)
    prompt = compose_image_prompt(bible, image_prompt)
    if runtime_models.scene_schedule().get("keep_image") or resident.holding(choice, device):
        return resident.draw(choice, device, prompt, output, seed, reference=reference)
    from neuralcomic import residency

    resident.stop()
    residency.acquire("image", already_up=False)
    exe = choice.exe if choice.exe is not None and choice.exe.is_file() else config.sd_exe()
    if exe is None:
        raise RuntimeError("the bundled image generator is not installed")
    partial = partial_image_path(output)
    _discard_partials(partial)
    help_text = _help_text(exe)
    args = [
        str(exe),
        *_model_args(choice),
        "-p",
        prompt,
        "--cfg-scale",
        str(_cfg(choice)),
        "--steps",
        str(choice.steps),
        "--sampling-method",
        _sampling_method(choice),
        *list(getattr(choice, "flags", ()) or ()),
        "-W",
        str(runtime_models.page_size()[0]),
        "-H",
        str(runtime_models.page_size()[1]),
        "-o",
        str(partial),
    ]
    if _has(help_text, "--seed"):
        args.extend(["--seed", str(seed)])
    else:
        args.extend(["-s", str(seed)])
    args.extend(_device_args(help_text, device, _free_vram_mib() if device == "hybrid" else None, vae=_encoder_kind(choice) != "t5"))
    if reference is not None and reference.is_file():
        if re.search(r"(?m)^\s*-r[,\s]", help_text):
            args.extend(["-r", str(reference)])
        elif _has(help_text, "--ref-image"):
            args.extend(["--ref-image", str(reference)])

    log.info("drawing %s", output.name)
    watch = timings.ReadyWatch("loading tensors completed")
    try:
        completed = proc.run(args, timeout=600, cwd=str(exe.parent), on_output=watch.on_output)
    except subprocess.TimeoutExpired as exc:
        _discard_partials(partial)
        raise RuntimeError("The page took too long to draw.") from exc
    written = partial if image_ready(partial) else Path(str(partial) + ".png")
    if proc.catchup_dropped() or proc.cancelled() or completed.returncode != 0 or not image_ready(written):
        output_text = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
        tail = output_text[-4000:]
        _discard_partials(partial)
        if proc.catchup_dropped():
            raise proc.CatchupDropped("dropped")
        if proc.cancelled():
            raise RuntimeError("cancelled")
        reason = image_failure(output_text)
        log.error("image generation failed\n%s", tail)
        raise RuntimeError(reason)
    if written != output:
        written.replace(output)
    _discard_partials(partial)
    _keep_page(output)
    watch.finish("image", choice.id, device)
    return seed


def generation_body(
    prompt: str,
    *,
    seed: int,
    width: int,
    height: int,
    reference: bytes | None = None,
) -> dict:
    """The one request sd-server accepts for a page.

    Steps, guidance, and the sampler stay on the server command. The page
    only has to send the words, the frame, the seed, and a reference.
    """
    extra: dict = {"seed": int(seed)}
    if reference:
        encoded = base64.b64encode(reference).decode("ascii")
        extra["ref_images"] = [f"data:image/png;base64,{encoded}"]
    tagged = "<sd_cpp_extra_args>" + json.dumps(extra, separators=(",", ":")) + "</sd_cpp_extra_args>" + prompt
    return {
        "prompt": tagged,
        "size": f"{int(width)}x{int(height)}",
        "n": 1,
        "output_format": "png",
    }


def _png_bytes(payload: dict) -> bytes:
    data = payload.get("data") if isinstance(payload, dict) else None
    item = data[0] if isinstance(data, list) and data else None
    raw = item.get("b64_json") if isinstance(item, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError("The page could not be drawn.")
    try:
        return base64.b64decode(raw)
    except ValueError as exc:
        raise RuntimeError("The page could not be drawn.") from exc


class Resident:
    """sd-server, kept up while the player wants models to stay loaded."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._key: tuple | None = None

    def release(self) -> None:
        """Stop the page server without waiting for the card to settle."""
        with self._lock:
            self._stop_locked()

    def stop(self) -> None:
        with self._lock:
            killed = self._stop_locked()
        if killed:
            from neuralcomic.engines.llm import _wait_for_card

            _wait_for_card()

    def boot(self, choice, device: str) -> None:
        """Start the server again after it stepped aside for another model."""
        self.make_room(choice, device)
        with self._lock:
            self._ensure(choice, device)

    def make_room(self, choice, device: str) -> None:
        """Free whatever the next art model needs, including a different art model."""
        from neuralcomic import residency

        if self.holding(choice, device):
            residency.acquire("image", already_up=True)
            return
        if self.live_pid() is not None:
            self.stop()
        residency.acquire("image", already_up=False)

    def live_pid(self) -> int | None:
        """The server process, when it is still running."""
        current = self._proc
        if current is None or current.poll() is not None or not current.pid:
            return None
        return int(current.pid)

    def holding(self, choice, device: str) -> bool:
        """True when this model and placement are already in the server."""
        with self._lock:
            if self.live_pid() is None or self._key is None:
                return False
            return self._key[0] == choice.id and self._key[1] == device

    def draw(
        self,
        choice,
        device: str,
        prompt: str,
        output: Path,
        seed: int,
        *,
        reference: Path | None = None,
    ) -> int:
        partial = partial_image_path(output)
        _discard_partials(partial)
        width, height = runtime_models.page_size()
        reference_bytes = None
        if reference is not None and reference.is_file():
            reference_bytes = reference.read_bytes()
        body = generation_body(
            prompt,
            seed=seed,
            width=width,
            height=height,
            reference=reference_bytes,
        )
        log.info("drawing %s on the resident image model", output.name)
        from neuralcomic import residency

        self.make_room(choice, device)
        with residency.using("image"), self._lock:
            booted = self._ensure(choice, device)
            drawing = time.monotonic()
            try:
                payload = self._post(body)
            except RuntimeError:
                if self._proc is None or self._proc.poll() is not None:
                    self._key = None
                    self._proc = None
                raise
            raw = _png_bytes(payload)
            partial.write_bytes(raw)
        if proc.cancelled() or not image_ready(partial):
            _discard_partials(partial)
            if proc.cancelled():
                raise RuntimeError("cancelled")
            raise RuntimeError("The page could not be drawn.")
        partial.replace(output)
        _keep_page(output)
        drawn = time.monotonic() - drawing
        if booted is not None:
            timings.remember_parts("image", choice.id, device, booted, drawn)
        else:
            timings.remember_work("image", choice.id, device, drawn)
        return seed

    def _ensure(self, choice, device: str) -> float | None:
        """Start the server when the loaded weights are not this model.

        The returned number is how long a fresh start took. A server that
        was already holding the right weights returns None.
        """
        if proc.closing() or proc.cancelled():
            raise RuntimeError("cancelled")
        key = (choice.id, device, int(choice.steps), _cfg(choice), tuple(getattr(choice, "flags", ()) or ()))
        from neuralcomic import residency

        already = self._proc is not None and self._proc.poll() is None and self._key == key
        if already:
            return None
        killed = self._stop_locked()
        if killed:
            from neuralcomic.engines.llm import _wait_for_card

            _wait_for_card()
        residency.mark_booting("image", True)
        try:
            return self._boot_locked(choice, device, key)
        finally:
            residency.mark_booting("image", False)
            if self._proc is not None and self._proc.pid:
                residency.note_commit("image", int(self._proc.pid))

    def _boot_locked(self, choice, device: str, key: tuple) -> float:
        exe = config.sd_server_exe()
        if exe is None:
            raise RuntimeError("the bundled image generator is not installed")
        _require_weights(choice)
        help_text = _help_text(exe)
        if not _has(help_text, "--listen-port"):
            raise RuntimeError("this image build cannot keep the weights loaded")
        free = _free_vram_mib() if device == "hybrid" else None
        args = [
            str(exe),
            *_model_args(choice),
            "--cfg-scale",
            str(_cfg(choice)),
            "--steps",
            str(choice.steps),
            "--sampling-method",
            _sampling_method(choice),
            *list(getattr(choice, "flags", ()) or ()),
            "--listen-ip",
            config.SD_HOST,
            "--listen-port",
            str(config.SD_PORT),
        ]
        args.extend(_device_args(help_text, device, free, vae=_encoder_kind(choice) != "t5"))
        self._clear_port()
        started = time.monotonic()
        self._launch(exe, args)
        self._wait_until_ready()
        self._key = key
        return time.monotonic() - started

    def _post(self, body: dict) -> dict:
        deadline = time.monotonic() + 600
        holder: dict = {}

        def send() -> None:
            try:
                response = httpx.post(self._url("/v1/images/generations"), json=body, timeout=600)
                holder["response"] = response
            except Exception as exc:
                holder["error"] = exc

        worker = threading.Thread(target=send, name="sd-request", daemon=True)
        worker.start()
        while worker.is_alive():
            if proc.catchup_dropped():
                self._stop_locked()
                raise proc.CatchupDropped("dropped")
            if proc.cancelled():
                self._stop_locked()
                raise RuntimeError("cancelled")
            if time.monotonic() > deadline:
                self._stop_locked()
                raise RuntimeError("The page took too long to draw.")
            worker.join(0.25)
        if "error" in holder:
            if proc.cancelled():
                raise RuntimeError("cancelled")
            log.error("resident image request failed: %s", holder["error"])
            raise RuntimeError(self._failure()) from holder["error"]
        response = holder.get("response")
        if response is None or response.status_code != 200:
            detail = ""
            if response is not None:
                detail = response.text[-1500:]
            log.error("resident image request failed\n%s", detail)
            if proc.cancelled():
                raise RuntimeError("cancelled")
            raise RuntimeError(self._failure(detail))
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError("The page could not be drawn.") from exc

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            from neuralcomic import residency

            if residency.drop_requested("image"):
                self._stop_locked()
                raise residency.Dropped()
            if proc.cancelled():
                self._stop_locked()
                raise RuntimeError("cancelled")
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(self._failure())
            if self._ready():
                return
            time.sleep(0.4)
        self._stop_locked()
        raise RuntimeError("The page took too long to draw.")

    def _ready(self) -> bool:
        try:
            response = httpx.get(self._url("/v1/models"), timeout=2)
        except httpx.HTTPError:
            return False
        if response.status_code != 200:
            return False
        try:
            body = response.json()
        except ValueError:
            return False
        data = body.get("data") if isinstance(body, dict) else None
        return isinstance(data, list) and bool(data)

    def _launch(self, exe: Path, args: list[str]) -> None:
        if proc.closing() or proc.cancelled():
            raise RuntimeError("cancelled")
        log_dir = config.VENDOR / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "sd.log"
        if log_path.is_file() and log_path.stat().st_size > 2_000_000:
            backup = log_dir / "sd.log.1"
            backup.unlink(missing_ok=True)
            log_path.replace(backup)
        handle = open(log_path, "a", encoding="utf-8")
        log.info("starting sd-server")
        try:
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            self._proc = subprocess.Popen(
                args,
                stdout=handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=str(exe.parent),
                creationflags=flags,
                **({"startupinfo": hidden_kwargs()["startupinfo"]} if os.name == "nt" else {}),
            )
            proc.register(self._proc)
            if proc.closing() or proc.cancelled():
                self._stop_locked()
                raise RuntimeError("cancelled")
        finally:
            handle.close()

    def _stop_locked(self) -> bool:
        from neuralcomic.engines.llm import _image_name, _pids_on_port

        killed = False
        pids = []
        if self._proc is not None and self._proc.poll() is None:
            pids.append(self._proc.pid)
        self._proc = None
        self._key = None
        for pid in _pids_on_port(config.SD_PORT):
            if _image_name(pid).casefold() in _SERVER_NAMES:
                pids.append(pid)
        seen = set()
        for pid in pids:
            if pid in seen or pid <= 0:
                continue
            seen.add(pid)
            proc.kill_tree(pid)
            proc.forget(pid)
            killed = True
        if killed:
            time.sleep(0.4)
        return killed

    def _clear_port(self) -> None:
        from neuralcomic.engines.llm import _image_name, _pids_on_port

        for pid in _pids_on_port(config.SD_PORT):
            name = _image_name(pid).casefold()
            if not name:
                continue
            if name in _SERVER_NAMES:
                proc.kill_tree(pid)
                proc.forget(pid)
                continue
            raise RuntimeError(
                f"port {config.SD_PORT} is in use by another program. Close it and try again."
            )

    def _failure(self, detail: str = "") -> str:
        text = detail or self._log_tail()
        reason = image_failure(text)
        if reason == "The page could not be drawn." and detail.strip():
            log.error("resident image model\n%s", detail[-1500:])
        return reason

    def _log_tail(self) -> str:
        path = config.VENDOR / "logs" / "sd.log"
        try:
            return path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            return ""

    def _url(self, path: str) -> str:
        return f"http://{config.SD_HOST}:{config.SD_PORT}{path}"


resident = Resident()
