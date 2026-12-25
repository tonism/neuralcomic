"""Bootstrap the private Windows interpreters used by voice and music tools.

Each tool owns its package pins and installation order. This module owns the
common download, interpreter, pip, progress and cancellation mechanics.
"""

from __future__ import annotations

import logging
import os
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from neuralcomic.engines.proc import hidden_kwargs
from neuralcomic.models import DownloadCancelled, download_file, watch_process

log = logging.getLogger(__name__)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"


def vendor_path(vendor: Path | None) -> Path:
    if vendor is not None:
        return vendor
    from neuralcomic import config

    return config.VENDOR


def tool_stamp(name: str, pins: dict, requirements: tuple[str, ...]) -> str:
    filename = pins["python"].rstrip("/").rsplit("/", 1)[-1]
    version, separator, _ = filename.removeprefix("python-").partition("-embed-")
    if not (filename.startswith("python-") and version and separator and filename.endswith(".zip")):
        raise ValueError(f"tools.json {name} python link should be the Windows embeddable zip")
    return " ".join((version, pins["package"], *pins["torch"], *requirements))


def installed(marker: Path, stamp: Path, expected: Callable[[], str]) -> bool:
    """An unstamped development install counts; managed installs must match their pins."""
    if not marker.is_file():
        return False
    if not stamp.is_file():
        return True
    try:
        return stamp.read_text(encoding="utf-8").strip() == expected()
    except (OSError, UnicodeError):
        return False


def zip_ok(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(4)
        return len(header) == 4 and header.startswith(b"PK")
    except OSError:
        return False


@dataclass
class PythonSetup:
    root: Path
    label: str
    fetch: Callable | None = None
    command: Callable | None = None
    on_progress: Callable | None = None
    should_stop: Callable[[], bool] | None = None

    @property
    def python(self) -> Path:
        return self.root / "python.exe"

    @property
    def cache(self) -> Path:
        return self.root.parent / "downloads"

    @property
    def tool(self) -> str:
        return "music program" if self.label == "Music tool" else "voice tool"

    def error(self, message: str = "could not be installed") -> RuntimeError:
        return RuntimeError(f"The {self.tool} {message}. Try again.")

    def check_cancelled(self) -> None:
        if self.should_stop and self.should_stop():
            raise DownloadCancelled()

    def progress(self, text: str, received: int = 0, total: int = 0) -> None:
        if self.on_progress:
            self.on_progress(text, received, total)

    def download(self, url: str, path: Path) -> None:
        self.check_cancelled()
        fetch = self.fetch or partial(download_file, should_stop=self.should_stop)
        try:
            fetch(url, path, on_progress=partial(self.progress, self.label))
            # A torch wheel can be several GB. Only read the signature.
            with path.open("rb") as stream:
                header = stream.read(64).lstrip().lower()
        except RuntimeError as exc:
            if "web page" in str(exc).lower():
                raise self.error("download was a web page") from exc
            raise self.error("download stopped") from exc
        except OSError as exc:
            raise self.error("download stopped") from exc
        if not header or header.startswith((b"<!", b"<htm")):
            path.unlink(missing_ok=True)
            raise self.error("download was a web page")

    def _extract(self, archive: Path) -> None:
        root = self.root.resolve()
        try:
            with zipfile.ZipFile(archive) as packed:
                if any(not (root / item.filename).resolve().is_relative_to(root) for item in packed.infolist()):
                    raise self.error("could not be unpacked")
                packed.extractall(root)
        except zipfile.BadZipFile as exc:
            raise self.error("could not be unpacked") from exc

    def _enable_site(self) -> None:
        path = next(self.root.glob("python*._pth"), None)
        if not self.python.is_file() or path is None:
            raise self.error("could not be unpacked")
        lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
        kept = [
            s for s in lines if s and "import site" not in s and "site-packages" not in s and not s.startswith("..")
        ]
        kept.extend([r"Lib\site-packages", "import site"])
        path.write_text("\n".join(kept) + "\n", encoding="ascii")

    def prepare(self, url: str) -> None:
        self.check_cancelled()
        self.cache.mkdir(parents=True, exist_ok=True)
        if not self.python.is_file():
            archive = self.cache / url.rstrip("/").rsplit("/", 1)[-1]
            if not zip_ok(archive):
                self.download(url, archive)
            self.progress(f"Unpacking {self.label.lower()}")
            try:
                self._extract(archive)
            except RuntimeError:
                archive.unlink(missing_ok=True)
                raise
        self._enable_site()
        try:
            self.run("-m", "pip", "--version")
        except RuntimeError:
            script = self.cache / "get-pip.py"
            self.download(GET_PIP_URL, script)
            self.progress(f"Installing {self.label.lower()}")
            self.run(str(script))
            self.run("-m", "pip", "--version")

    def pip(self, *args: str) -> None:
        self.run("-u", "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", *args)

    def run(self, *args: str) -> None:
        self.check_cancelled()
        argv = [str(self.python), *args]
        if self.command is not None:
            self.command(argv)
            return
        env = dict(
            os.environ,
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            PIP_DISABLE_PIP_VERSION_CHECK="1",
            PIP_NO_CACHE_DIR="1",
            PIP_PROGRESS_BAR="off",
        )
        log.info("%s %s", self.tool, " ".join(argv))
        try:
            with subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                **hidden_kwargs(),
            ) as process:
                code = watch_process(process, self.should_stop, lambda line: log.info("%s | %s", self.tool, line))
        except OSError as exc:
            raise self.error() from exc
        if code != 0:
            raise self.error()

    def install(self, marker: Path, stamp: Path, version: str, steps: Callable[[], None]) -> None:
        """Don't mistake a partial pip install for an unstamped development environment."""
        self.check_cancelled()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            stamp.write_text("installing\n", encoding="ascii")
            steps()
            self.check_cancelled()
            if not marker.is_file():
                raise self.error()
            stamp.write_text(version + "\n", encoding="ascii")
        except (RuntimeError, DownloadCancelled):
            raise
        except Exception as exc:
            log.exception("%s install failed", self.tool)
            raise self.error() from exc
