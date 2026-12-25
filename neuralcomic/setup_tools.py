"""Download the story and page tools named in tools.json.

The file beside the game is written first, when it is missing. A pin edited
there is what this downloads. Story, page, and music models stay in the model
menu. Supertonic brings sherpa and its voice files when that seat is
downloaded. eSpeak is downloaded with its own seat. Chatterbox installs its
own Python when that voice is downloaded. The full and XL music models
install their Python when one of them is downloaded. Q4 fetches its runner
with that model.
A finished tool is left in place, and a partial download continues.
Replacing the story tool removes the previous llama.cpp first, so an older
build's libraries are not left beside the new one.
eSpeak is extracted into vendor and is not installed into Windows.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tarfile
import tempfile
import threading
import zipfile
from pathlib import Path

import httpx

from neuralcomic import __version__, config
from neuralcomic.models import download_file

log = logging.getLogger("neuralcomic.setup")


def _cache_name(url: str) -> str:
    name = url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0].split("#", 1)[0]
    if not name or name in {".", ".."} or "/" in name or "\\" in name or ".." in name:
        raise ValueError("tools.json link needs a file name at the end")
    return name


def _entries(urls: list[str]) -> list[tuple[str, str]]:
    return [(url, _cache_name(url)) for url in urls]


def _identity(urls: list[str]) -> str:
    return "\n".join(urls)


def _same_pin(path: Path, urls: list[str], present: bool, *, adopt: bool) -> bool:
    """True when the files are here and they came from these links.

    The note beside the tool stores the links. An older note that still sits
    inside every current link (the old release tag) is the same build, and is
    rewritten as the links. A voice tool that is already complete, with no
    note, is kept. Llama and the page tool are not: their note is written
    only after every zip has unpacked, so a missing note is unpacked again.
    """
    if not present:
        return False
    wanted = _identity(urls)
    try:
        current = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    except OSError:
        return False
    if current == wanted:
        return True
    if not current and not adopt:
        return False
    if current and not all(current in url for url in urls):
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(wanted, encoding="utf-8")
    except OSError:
        return True
    return True


def espeak_present(root: Path) -> bool:
    folder = root / "tts" / "espeak-ng"
    return (folder / "espeak-ng.exe").is_file() and (folder / "espeak-ng-data" / "phontab").is_file()


def install_espeak(package: Path, dest: Path) -> None:
    """Extract the official Windows package without installing it on the PC."""
    stage = dest.parent / "_espeak_extract"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    completed = subprocess.run(
        ["msiexec", "/a", str(package), "/qn", f"TARGETDIR={stage}\\"],
        check=False,
    )
    found = next(stage.rglob("espeak-ng.exe"), None)
    if completed.returncode != 0 or found is None:
        shutil.rmtree(stage, ignore_errors=True)
        raise RuntimeError("eSpeak package could not be extracted")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(found.parent, dest)
    shutil.rmtree(stage)


def tools_ready(root: Path | None = None) -> bool:
    """The story server and the page tool are the pinned builds."""
    vendor = root or config.VENDOR
    if not isinstance(vendor, Path):
        vendor = Path(vendor)
    try:
        pins = config.load_tools_from(vendor.parent)
    except ValueError:
        return False
    return not any(_needs(vendor, pins).values())


def _needs(vendor: Path, pins: dict) -> dict[str, bool]:
    return {
        "llama": not _llama_ready(vendor, pins),
        "sd": not _sd_ready(vendor, pins),
    }


def _llama_ready(vendor: Path, pins: dict) -> bool:
    """The story server on disk is the llama.cpp build linked in tools.json."""
    return _same_pin(
        vendor / "llama" / "build.txt",
        pins["llama"],
        (vendor / "llama" / "llama-server.exe").is_file(),
        adopt=False,
    )


def _sd_ready(vendor: Path, pins: dict) -> bool:
    return _same_pin(
        vendor / "sd" / "build.txt",
        pins["sd"],
        (vendor / "sd" / "sd-cli.exe").is_file(),
        adopt=False,
    )


def _sherpa_ready(vendor: Path, pins: dict) -> bool:
    return _same_pin(
        vendor / "tts" / "sherpa-build.txt",
        pins["sherpa"],
        (vendor / "tts" / "sherpa-onnx-offline-tts.exe").is_file(),
        adopt=True,
    )


def _supertonic_ready(vendor: Path, pins: dict) -> bool:
    voice = vendor / "tts" / "supertonic"
    present = all((voice / name).is_file() for name in config.SUPERTONIC_FILES)
    return _same_pin(voice / "build.txt", pins["supertonic"], present, adopt=True)


def _espeak_ready(vendor: Path, pins: dict) -> bool:
    return _same_pin(
        vendor / "tts" / "espeak-ng" / "build.txt",
        pins["espeak"],
        espeak_present(vendor),
        adopt=True,
    )


def voice_needed(engine: str, vendor: Path | None = None) -> bool:
    """True when this voice's own program is not on this PC yet."""
    root = vendor or config.VENDOR
    if not isinstance(root, Path):
        root = Path(root)
    try:
        pins = config.load_tools_from(root.parent)
    except ValueError:
        return True
    if engine == "supertonic":
        return not (_sherpa_ready(root, pins) and _supertonic_ready(root, pins))
    if engine == "espeak":
        return not _espeak_ready(root, pins)
    return False


def _voice_plan(engine: str, vendor: Path) -> list[tuple[str, Path]]:
    """Archives this voice still has to fetch, in install order."""
    pins = config.load_tools_from(vendor.parent)
    cache = vendor / "downloads"
    plan: list[tuple[str, Path]] = []
    if engine == "supertonic":
        if not _sherpa_ready(vendor, pins):
            url, name = _entries(pins["sherpa"])[0]
            plan.append((url, cache / name))
        if not _supertonic_ready(vendor, pins):
            url, name = _entries(pins["supertonic"])[0]
            plan.append((url, cache / name))
    elif engine == "espeak" and not _espeak_ready(vendor, pins):
        url, name = _entries(pins["espeak"])[0]
        plan.append((url, cache / name))
    return plan


def voice_archive_urls(engine: str, vendor: Path | None = None) -> list[str]:
    """The program archives this voice still has to fetch."""
    root = vendor or config.VENDOR
    if not isinstance(root, Path):
        root = Path(root)
    try:
        return [url for url, _dest in _voice_plan(engine, root)]
    except ValueError:
        return []


def voice_download_bytes(engine: str, vendor: Path | None = None) -> int:
    """Bytes still to fetch for this voice's program."""
    from neuralcomic.models import remote_lengths

    root = vendor or config.VENDOR
    if not isinstance(root, Path):
        root = Path(root)
    try:
        urls = [url for url, _dest in _voice_plan(engine, root)]
    except ValueError:
        return 0
    if not urls:
        return 0
    sizes = remote_lengths(urls)
    return sum(int(sizes.get(url) or 0) for url in urls)


def _place_voice_archive(engine: str, archive: Path, vendor: Path, pins: dict) -> None:
    if engine == "espeak":
        dest = vendor / "tts" / "espeak-ng"
        install_espeak(archive, dest)
        (dest / "build.txt").write_text(_identity(pins["espeak"]), encoding="utf-8")
        return
    stage = archive.with_name(archive.name + "-stage")
    install_tar(archive, stage)
    try:
        if "supertonic" in archive.name:
            voice = vendor / "tts" / "supertonic"
            install_supertonic(stage, voice)
            (voice / "build.txt").write_text(_identity(pins["supertonic"]), encoding="utf-8")
            return
        dest = vendor / "tts"
        _copy_tool_files(stage, dest)
        (dest / "sherpa-build.txt").write_text(_identity(pins["sherpa"]), encoding="utf-8")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def install_voice(engine: str, vendor: Path | None = None, on_progress=None, should_stop=None) -> None:
    """Fetch and unpack the program for Supertonic or eSpeak."""
    from neuralcomic.models import DownloadCancelled

    root = vendor or config.VENDOR
    if not isinstance(root, Path):
        root = Path(root)
    pins = config.load_tools_from(root.parent)
    plan = _voice_plan(engine, root)
    if not plan:
        return
    from neuralcomic.models import remote_lengths

    urls = [url for url, _dest in plan]
    sizes = remote_lengths(urls)
    total = sum(int(sizes.get(url) or 0) for url in urls)
    done = 0
    label = "Voice" if engine == "espeak" else "Voice tool"
    root.joinpath("downloads").mkdir(parents=True, exist_ok=True)
    for url, dest in plan:
        if should_stop and should_stop():
            raise DownloadCancelled()
        file_total = int(sizes.get(url) or 0)

        def report(received: int, reported: int, base: int = done, step: str = label) -> None:
            if on_progress is None:
                return
            got = base + max(0, received)
            on_progress(step, got, max(total, base + reported) if reported else total)

        if not _archive_ok(dest):
            dest.unlink(missing_ok=True)
            download_file(url, dest, on_progress=report, should_stop=should_stop)
            if not _archive_ok(dest):
                dest.unlink(missing_ok=True)
                raise RuntimeError("download was a web page, not the tool")
        size = dest.stat().st_size if dest.is_file() else file_total
        done += size
        if on_progress is not None:
            on_progress("Unpacking", done, max(total, done))
        _place_voice_archive(engine, dest, root, pins)
        if engine == "supertonic" and "supertonic" in dest.name:
            label = "Voice"


def _player_message(exc: Exception) -> str:
    text = str(exc)
    if text.startswith("tools.json"):
        return text
    text = text.lower()
    if "checksum" in text or "damaged" in text:
        return "A downloaded file was damaged. Try again."
    if "web page" in text:
        return "The download was a web page, not the tool. Try again."
    if "stopped" in text or "download" in text:
        return "The download stopped. Try again."
    if "unpack" in text or "archive" in text or "extract" in text:
        return "The tools could not be unpacked. Try again."
    return "The tools could not be installed. Try again."


def _archive_ok(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            raw = stream.read(16)
    except OSError:
        return False
    if len(raw) < 8 or raw.lstrip().lower().startswith((b"<!", b"<htm")):
        return False
    if path.suffix.lower() == ".zip":
        return raw.startswith(b"PK")
    if path.name.endswith(".bz2"):
        return raw.startswith(b"BZh")
    return True


def _safe_members_zip(archive: zipfile.ZipFile, stage: Path) -> None:
    root = stage.resolve()
    for info in archive.infolist():
        target = (stage / info.filename).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError("archive contains an unsafe path")


def install_zip(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neuralcomic-") as stage_name:
        stage = Path(stage_name)
        with zipfile.ZipFile(archive) as packed:
            _safe_members_zip(packed, stage)
            packed.extractall(stage)
        _copy_tool_files(stage, dest)


def install_tar(archive: Path, stage: Path) -> None:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as packed:
        root = stage.resolve()
        members = []
        for member in packed.getmembers():
            target = (stage / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError("archive contains an unsafe path")
            members.append(member)
        packed.extractall(stage, members=members, filter="data")


def install_supertonic(stage: Path, dest: Path) -> None:
    matches = [path for path in stage.rglob("duration_predictor.int8.onnx") if path.is_file()]
    if not matches:
        raise RuntimeError("Supertonic archive did not contain the narration voice")
    folder = matches[0].parent
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name in config.SUPERTONIC_FILES:
        source = folder / name
        if not source.is_file():
            raise RuntimeError(f"Supertonic archive did not contain {name}")
        shutil.copy2(source, dest / name)


def _copy_tool_files(stage: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    exes = sorted(path for path in stage.rglob("*.exe") if path.is_file())
    if exes:
        for item in exes[0].parent.iterdir():
            if item.is_file():
                shutil.copy2(item, dest / item.name)
    for dll in stage.rglob("*.dll"):
        if dll.is_file():
            shutil.copy2(dll, dest / dll.name)


def _remote_size(url: str) -> int:
    """Bytes published for one tool archive, or 0 when the server does not say."""
    try:
        response = httpx.head(
            url,
            follow_redirects=True,
            timeout=12,
            headers={"User-Agent": f"neuralcomic/{__version__}"},
        )
        response.raise_for_status()
        return int(response.headers.get("content-length") or 0)
    except (httpx.HTTPError, ValueError, OSError):
        return 0


class _Progress:
    """One bar for every archive still to fetch. It moves forward and does not restart."""

    def __init__(self, installer: "Installer", plan: list[dict]) -> None:
        self.installer = installer
        self.plan = plan
        self.index = 0
        self.done = 0
        for item in plan:
            if _archive_ok(item["dest"]):
                item["size"] = item["dest"].stat().st_size
            elif installer.measure is not None:
                item["size"] = installer.measure(item["url"]) or 0
            else:
                item["size"] = 0
        self.bytes = bool(plan) and all(item["size"] > 0 for item in plan)
        self.total = sum(item["size"] for item in plan) if self.bytes else len(plan)

    def start(self) -> None:
        if not self.plan:
            return
        self.installer._set(label=self.plan[0]["label"])
        self._show(0, "Downloading")

    def label(self, text: str) -> None:
        self.installer._set(label=text)
        self._show(self._position(0), "Downloading")

    def on_file(self, received: int, total: int) -> None:
        if self.index >= len(self.plan):
            return
        item = self.plan[self.index]
        if self.bytes and total and total != item["size"]:
            self.total += total - item["size"]
            item["size"] = total
        self._show(self._position(received, total), "Downloading")

    def finish(self) -> None:
        if self.index >= len(self.plan):
            return
        item = self.plan[self.index]
        if self.bytes:
            size = item["dest"].stat().st_size if item["dest"].is_file() else item["size"]
            if size and size != item["size"]:
                self.total += size - item["size"]
                item["size"] = size
            self.done += item["size"]
        else:
            self.done += 1
        self.index += 1
        self._show(self._position(0), "Downloading")

    def hold(self, detail: str) -> None:
        self._show(self._position(0), detail)

    def _position(self, received: int, total: int = 0) -> int:
        if self.bytes:
            return self.done + max(0, received)
        if not self.plan:
            return 0
        fraction = (received / total) if total else 0
        return self.done * 1000 + int(max(0.0, min(1.0, fraction)) * 1000)

    def _show(self, received: int, detail: str) -> None:
        whole = self.total if self.bytes else self.total * 1000
        if whole <= 0:
            return
        self.installer._set(detail=detail, received=max(0, int(received)), total=int(whole))


class Installer:
    def __init__(self, root: Path, fetch=download_file, measure=None) -> None:
        self.root = root
        self.fetch = fetch
        self.measure = measure
        self._bar: _Progress | None = None
        self._lock = threading.Lock()
        self._state = {
            "running": False,
            "error": "",
            "label": "Preparing",
            "detail": "",
            "received": 0,
            "total": 0,
        }

    def status(self) -> dict:
        with self._lock:
            snap = dict(self._state)
        ready = tools_ready(self._vendor())
        snap["needed"] = not ready
        snap["done"] = ready and not snap["running"]
        return snap

    def _vendor(self) -> Path:
        return self.root / "vendor"

    def start(self) -> dict:
        config.ensure_folder_files()
        if tools_ready(self._vendor()):
            return self.status()
        launch = False
        with self._lock:
            if not self._state["running"]:
                self._state.update(running=True, error="", label="Preparing", detail="", received=0, total=0)
                launch = True
        if launch:
            threading.Thread(target=self._run, name="neuralcomic-setup", daemon=True).start()
        return self.status()

    def _set(self, **values) -> None:
        with self._lock:
            self._state.update(values)

    def _run(self) -> None:
        try:
            self._install()
            self._set(running=False, error="", detail="", received=0, total=0)
            log.info("tools are ready in %s", self._vendor())
        except Exception as exc:
            log.exception("tool setup failed")
            self._set(running=False, error=_player_message(exc), detail="", received=0, total=0)

    def _install(self) -> None:
        vendor = self._vendor()
        self._pins = config.load_tools_from(self.root)
        self._needs = _needs(vendor, self._pins)
        cache = vendor / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        plan = self._archive_plan(vendor, cache)
        self._bar = _Progress(self, plan)
        self._bar.start()
        try:
            self._story(vendor, cache)
            self._page(vendor, cache)
        finally:
            self._bar = None
        if not tools_ready(vendor):
            raise RuntimeError("archive did not contain the tools")
        # Other installers share this folder, including resumable model downloads.
        for item in plan:
            try:
                item["dest"].unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove installer archive %s", item["dest"])

    def _archive_plan(self, vendor: Path, cache: Path) -> list[dict]:
        """The archives this run still has to fetch, in the order they download."""
        pins = self._pins
        needs = self._needs
        plan = []
        if needs["llama"]:
            for url, name in _entries(pins["llama"]):
                plan.append(self._archive("Story tools", url, cache / name))
        if needs["sd"]:
            for url, name in _entries(pins["sd"]):
                plan.append(self._archive("Art tools", url, cache / name))
        return plan

    def _archive(self, label: str, url: str, dest: Path) -> dict:
        return {"label": label, "url": url, "dest": dest}

    def _step(self, label: str) -> None:
        if self._bar is not None:
            self._bar.label(label)
        else:
            self._set(label=label, detail="Downloading", received=0, total=0)

    def _hold(self, detail: str) -> None:
        if self._bar is not None:
            self._bar.hold(detail)
        else:
            self._set(detail=detail, received=0, total=0)

    def _ensure(self, url: str, dest: Path) -> None:
        if _archive_ok(dest):
            if self._bar is not None:
                self._bar.finish()
            return
        dest.unlink(missing_ok=True)

        def on_progress(received: int, total: int) -> None:
            if self._bar is not None:
                self._bar.on_file(received, total)

        self.fetch(url, dest, on_progress=on_progress)
        if not _archive_ok(dest):
            dest.unlink(missing_ok=True)
            raise RuntimeError("download was a web page, not the tool")
        if self._bar is not None:
            self._bar.finish()

    def _fetch_all(self, urls: list[str], cache: Path) -> list[Path]:
        saved = []
        for url, name in _entries(urls):
            dest = cache / name
            self._ensure(url, dest)
            saved.append(dest)
        return saved

    def _story(self, vendor: Path, cache: Path) -> None:
        if not self._needs["llama"]:
            return
        self._step("Story tools")
        packed = self._fetch_all(self._pins["llama"], cache)
        self._hold("Unpacking")
        dest = vendor / "llama"
        if dest.exists():
            shutil.rmtree(dest)
        for archive in packed:
            install_zip(archive, dest)
        (dest / "build.txt").write_text(_identity(self._pins["llama"]), encoding="utf-8")

    def _page(self, vendor: Path, cache: Path) -> None:
        if not self._needs["sd"]:
            return
        self._step("Art tools")
        packed = self._fetch_all(self._pins["sd"], cache)
        self._hold("Unpacking")
        dest = vendor / "sd"
        for archive in packed:
            install_zip(archive, dest)
        (dest / "build.txt").write_text(_identity(self._pins["sd"]), encoding="utf-8")


_installer: Installer | None = None
_installer_lock = threading.Lock()


def current() -> Installer:
    global _installer
    with _installer_lock:
        if _installer is None:
            _installer = Installer(config.ROOT, measure=_remote_size)
        return _installer
