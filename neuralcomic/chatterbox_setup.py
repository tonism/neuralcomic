"""Install the program that speaks Chatterbox.

The weights come from the model menu. This program is a separate Python in
vendor/python, started only when a player downloads that voice and the program
is missing. tools.json names the package, the Python, and the torch build.
The packages that voice needs are listed here, so a package bump does not
have to repeat them. Chatterbox declares torch==2.6.0; the voice runs on the
CUDA build named in tools.json instead, so the package is installed without
that pin.
"""

from __future__ import annotations

import logging
import os
import subprocess
import zipfile
from pathlib import Path

from neuralcomic.engines.proc import hidden_kwargs

log = logging.getLogger("neuralcomic.chatterbox")

GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
RUNTIME_PINS = (
    "numpy==1.26.4",
    "librosa==0.11.0",
    "s3tokenizer==0.3.0",
    "transformers==5.2.0",
    "diffusers==0.29.0",
    "resemble-perth==1.0.1",
    "conformer==0.3.2",
    "safetensors==0.5.3",
    "pyloudnorm==0.2.0",
    "omegaconf==2.4.0",
    "einops==0.8.2",
    "huggingface-hub==1.33.0",
    "scipy==1.17.1",
    "tqdm==4.70.1",
    "tokenizers==0.22.2",
)


def _voice_pins(vendor: Path | None = None) -> dict:
    from neuralcomic import config

    if vendor is None:
        return config.load_tools()["chatterbox"]
    return config.load_tools_from(vendor.parent)["chatterbox"]


def _python_version(url: str) -> str:
    name = url.rstrip("/").rsplit("/", 1)[-1]
    if name.startswith("python-") and "-embed-" in name and name.endswith(".zip"):
        version = name[len("python-"):].split("-embed-", 1)[0]
        if version:
            return version
    raise ValueError("tools.json chatterbox python link should be the Windows embeddable zip")


def tool_stamp(vendor: Path | None = None) -> str:
    voice = _voice_pins(vendor)
    return " ".join((_python_version(voice["python"]), voice["package"], *voice["torch"], *RUNTIME_PINS))


def tool_ready(vendor: Path | None = None) -> bool:
    """True when this Python can import the turbo voice.

    A Python that already has the voice, with no stamp, counts as ready.
    That is the development install. A stamp from this installer has to match
    the pins above.
    """
    root = _vendor(vendor) / "python"
    marker = root / "Lib" / "site-packages" / "chatterbox" / "tts_turbo.py"
    if not marker.is_file():
        return False
    stamp = root / "chatterbox-tool.txt"
    if not stamp.is_file():
        return True
    try:
        text = stamp.read_text(encoding="utf-8")
    except OSError:
        return False
    return text.strip() == tool_stamp(vendor)


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    """Download the pinned Python and install the pinned voice packages."""
    if tool_ready(vendor):
        return
    if fetch is None:
        from neuralcomic.models import download_file

        def fetch(url, dest, on_progress=None, should_stop=should_stop):
            download_file(url, dest, on_progress=on_progress, should_stop=should_stop)
    if command is None:
        command = _command
    if on_progress is None:
        on_progress = lambda *_args: None

    voice = _voice_pins(vendor)
    root = _vendor(vendor)
    dest = root / "python"
    python = dest / "python.exe"
    cache = root / "downloads"
    cache.mkdir(parents=True, exist_ok=True)

    def run(args: list[str]) -> None:
        if should_stop and should_stop():
            from neuralcomic.models import DownloadCancelled

            raise DownloadCancelled()
        if command is _command:
            _command(args, should_stop=should_stop)
            return
        command(args)

    try:
        if should_stop and should_stop():
            from neuralcomic.models import DownloadCancelled

            raise DownloadCancelled()
        if not python.is_file():
            archive = cache / voice["python"].rstrip("/").rsplit("/", 1)[-1]
            if not _zip_ok(archive):
                _fetch_archive(fetch, voice["python"], archive, on_progress, "Voice tool")
            on_progress("Unpacking voice tool", 0, 0)
            try:
                _extract_embed(archive, dest)
            except RuntimeError:
                archive.unlink(missing_ok=True)
                raise
        if not python.is_file():
            raise RuntimeError("The voice tool could not be unpacked. Try again.")
        _enable_site(dest)
        if not _pip_ready(command, python):
            script = cache / "get-pip.py"
            _fetch_script(fetch, GET_PIP_URL, script, on_progress)
            on_progress("Installing voice tool", 0, 0)
            run([str(python), str(script)])
            if not _pip_ready(command, python):
                raise RuntimeError("The voice tool could not be installed. Try again.")
        on_progress("Installing voice tool", 0, 0)
        run(_pip(python, "--index-url", voice["torch_index"], *voice["torch"]))
        run(_pip(python, *RUNTIME_PINS))
        run(_pip(python, "--no-deps", voice["package"]))
    except RuntimeError:
        raise
    except Exception as exc:
        from neuralcomic.models import DownloadCancelled

        if isinstance(exc, DownloadCancelled):
            raise
        log.exception("voice tool install failed")
        raise RuntimeError("The voice tool could not be installed. Try again.") from exc
    if not (dest / "Lib" / "site-packages" / "chatterbox" / "tts_turbo.py").is_file():
        raise RuntimeError("The voice tool could not be installed. Try again.")
    (dest / "chatterbox-tool.txt").write_text(tool_stamp(vendor) + "\n", encoding="ascii")


def _vendor(vendor: Path | None) -> Path:
    if vendor is None:
        from neuralcomic import config

        return config.VENDOR
    return vendor


def _pip(python: Path, *args: str) -> list[str]:
    return [
        str(python),
        "-u",
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-warn-script-location",
        *args,
    ]


def _pip_ready(command, python: Path) -> bool:
    try:
        command([str(python), "-m", "pip", "--version"])
    except RuntimeError:
        return False
    return True


def _fetch_archive(fetch, url: str, dest: Path, on_progress, label: str) -> None:
    def forward(received: int, total: int) -> None:
        on_progress(label, received, total)

    try:
        fetch(url, dest, on_progress=forward)
    except RuntimeError as exc:
        raise _fetch_error(exc) from exc
    if not _zip_ok(dest):
        dest.unlink(missing_ok=True)
        raise RuntimeError("The voice tool download was a web page. Try again.")


def _fetch_script(fetch, url: str, dest: Path, on_progress) -> None:
    def forward(received: int, total: int) -> None:
        on_progress("Voice tool", received, total)

    try:
        fetch(url, dest, on_progress=forward)
    except RuntimeError as exc:
        raise _fetch_error(exc) from exc
    try:
        head = dest.read_bytes()[:64].lstrip().lower()
    except OSError as exc:
        raise RuntimeError("The voice tool download stopped. Try again.") from exc
    if head.startswith(b"<!") or head.startswith(b"<html") or head.startswith(b"<htm"):
        dest.unlink(missing_ok=True)
        raise RuntimeError("The voice tool download was a web page. Try again.")


def _fetch_error(exc: RuntimeError) -> RuntimeError:
    text = str(exc).lower()
    if "web page" in text:
        return RuntimeError("The voice tool download was a web page. Try again.")
    if "stopped" in text or "download" in text:
        return RuntimeError("The voice tool download stopped. Try again.")
    return RuntimeError("The voice tool could not be installed. Try again.")


def _zip_ok(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 4:
            return False
        head = path.read_bytes()[:16].lstrip().lower()
    except OSError:
        return False
    if head.startswith(b"<!") or head.startswith(b"<html") or head.startswith(b"<htm"):
        return False
    return head.startswith(b"pk")


def _extract_embed(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    try:
        with zipfile.ZipFile(archive) as packed:
            for info in packed.infolist():
                target = (dest / info.filename).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError("The voice tool could not be unpacked. Try again.")
            packed.extractall(dest)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("The voice tool could not be unpacked. Try again.") from exc
    _enable_site(dest)


def _enable_site(dest: Path) -> None:
    found = sorted(dest.glob("python*._pth"))
    if not found:
        raise RuntimeError("The voice tool could not be unpacked. Try again.")
    path = found[0]
    kept = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text or "import site" in text or "site-packages" in text or text.startswith(".."):
            continue
        kept.append(text)
    kept.append(r"Lib\site-packages")
    kept.append("import site")
    path.write_text("\n".join(kept) + "\n", encoding="ascii")


def _command(args: list[str], should_stop=None) -> None:
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_CACHE_DIR"] = "1"
    env["PIP_PROGRESS_BAR"] = "off"
    log.info("voice tool %s", " ".join(args))
    try:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **hidden_kwargs(),
        )
    except OSError as exc:
        raise RuntimeError("The voice tool could not be installed. Try again.") from exc
    lines: list[str] = []
    from neuralcomic.models import watch_process

    code = watch_process(proc, should_stop, lambda text: (lines.append(text), log.info("voice tool | %s", text)))
    if code != 0:
        log.error("voice tool failed\n%s", "\n".join(lines[-40:]))
        raise RuntimeError("The voice tool could not be installed. Try again.")
