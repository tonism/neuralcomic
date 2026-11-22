"""Install the program that plays the full and XL music models.

The weights come from the model menu. This program is a separate Python in
vendor/music-python, started when a player downloads either of those models
and the program is missing. Q4 uses a different runner and does not come
here. tools.json names the package, the Python, and the torch build.
The packages the loop needs are listed here. The Gradio app and the training
stack are not.
"""

from __future__ import annotations

import logging
import os
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import quote

from neuralcomic.engines.proc import hidden_kwargs

log = logging.getLogger("neuralcomic.music")

GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
RUNTIME_PINS = (
    "numpy==2.5.4",
    "loguru==0.8.0",
    "soundfile==0.14.0",
    "scipy==1.17.1",
    "safetensors==0.8.0",
    "transformers==4.57.6",
    "diffusers>=0.37.0,<0.38",
    "accelerate==1.15.0",
    "einops==0.8.2",
    "huggingface-hub==0.36.2",
    "vector-quantize-pytorch==1.34.0",
    "pytorch-wavelets==1.3.0",
    "PyWavelets==1.10.0",
    "tqdm==4.70.1",
)


def _pins(vendor: Path | None = None) -> dict:
    from neuralcomic import config

    if vendor is None:
        return config.load_tools()["music"]
    return config.load_tools_from(vendor.parent)["music"]


def _python_version(url: str) -> str:
    name = url.rstrip("/").rsplit("/", 1)[-1]
    if name.startswith("python-") and "-embed-" in name and name.endswith(".zip"):
        version = name[len("python-"):].split("-embed-", 1)[0]
        if version:
            return version
    raise ValueError("tools.json music python link should be the Windows embeddable zip")


def tool_stamp(vendor: Path | None = None) -> str:
    music = _pins(vendor)
    return " ".join((_python_version(music["python"]), music["package"], *music["torch"], *RUNTIME_PINS))


def tool_ready(vendor: Path | None = None) -> bool:
    """True when this Python has the ACE-Step package.

    A Python that already has the package, with no stamp, counts as ready.
    That is the development install. A stamp from this installer has to match.
    """
    root = _vendor(vendor) / "music-python"
    marker = root / "Lib" / "site-packages" / "acestep" / "__init__.py"
    if not marker.is_file():
        return False
    stamp = root / "music-tool.txt"
    if not stamp.is_file():
        return True
    try:
        text = stamp.read_text(encoding="utf-8")
    except OSError:
        return False
    return text.strip() == tool_stamp(vendor)


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    """Download the pinned Python and install the pinned music packages."""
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

    music = _pins(vendor)
    root = _vendor(vendor)
    dest = root / "music-python"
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
            archive = cache / music["python"].rstrip("/").rsplit("/", 1)[-1]
            if not _zip_ok(archive):
                _fetch_archive(fetch, music["python"], archive, on_progress, "Music tool")
            on_progress("Unpacking music tool", 0, 0)
            try:
                _extract_embed(archive, dest)
            except RuntimeError:
                archive.unlink(missing_ok=True)
                raise
        if not python.is_file():
            raise RuntimeError("The music program could not be unpacked. Try again.")
        _enable_site(dest)
        if not _pip_ready(command, python):
            script = cache / "get-pip.py"
            _fetch_script(fetch, GET_PIP_URL, script, on_progress)
            on_progress("Installing music tool", 0, 0)
            run([str(python), str(script)])
            if not _pip_ready(command, python):
                raise RuntimeError("The music program could not be installed. Try again.")
        wheels = []
        for spec in music["torch"]:
            url = wheel_url(music["torch_index"], spec)
            wheel = cache / _wheel_name(spec)
            if not _bytes_ready(wheel, 100_000):
                _fetch_file(fetch, url, wheel, on_progress, "Music tool")
            wheels.append(str(wheel))
        package_name = music["package"].rstrip("/").rsplit("/", 1)[-1]
        package = cache / package_name
        if not _bytes_ready(package, 10_000):
            _fetch_file(fetch, music["package"], package, on_progress, "Music tool")
        on_progress("Installing music tool", 0, 0)
        run(_pip(python, *wheels))
        run(_pip(python, *RUNTIME_PINS))
        run(_pip(python, "hatchling"))
        run(_pip(python, "--no-deps", "--no-build-isolation", str(package)))
        run([str(python), "-c", "import acestep.handler"])
    except RuntimeError:
        raise
    except Exception as exc:
        from neuralcomic.models import DownloadCancelled

        if isinstance(exc, DownloadCancelled):
            raise
        log.exception("music program install failed")
        raise RuntimeError("The music program could not be installed. Try again.") from exc
    if not (dest / "Lib" / "site-packages" / "acestep" / "__init__.py").is_file():
        raise RuntimeError("The music program could not be installed. Try again.")
    (dest / "music-tool.txt").write_text(tool_stamp(vendor) + "\n", encoding="ascii")


def _vendor(vendor: Path | None) -> Path:
    if vendor is None:
        from neuralcomic import config

        return config.VENDOR
    return vendor


def wheel_url(index: str, spec: str) -> str:
    """The Windows wheel for one pinned torch build."""
    name, version = spec.split("==", 1)
    filename = f"{name}-{version}-cp312-cp312-win_amd64.whl"
    return index.rstrip("/") + "/" + quote(filename)


def _wheel_name(spec: str) -> str:
    name, version = spec.split("==", 1)
    return f"{name}-{version}-cp312-cp312-win_amd64.whl"


def _bytes_ready(path: Path, minimum: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= minimum
    except OSError:
        return False


def pending_program_files(vendor: Path | None = None) -> list[tuple[str, Path]]:
    """Files this program still has to fetch, in the order they are installed."""
    music = _pins(vendor)
    root = _vendor(vendor)
    cache = root / "downloads"
    rows: list[tuple[str, Path]] = []
    python_name = music["python"].rstrip("/").rsplit("/", 1)[-1]
    python_zip = cache / python_name
    if not _zip_ok(python_zip):
        rows.append((music["python"], python_zip))
    for spec in music["torch"]:
        wheel = cache / _wheel_name(spec)
        if not _bytes_ready(wheel, 100_000):
            rows.append((wheel_url(music["torch_index"], spec), wheel))
    package_name = music["package"].rstrip("/").rsplit("/", 1)[-1]
    package = cache / package_name
    if not _bytes_ready(package, 10_000):
        rows.append((music["package"], package))
    return rows


def program_download_bytes(vendor: Path | None = None) -> int:
    """How many bytes the music program itself still has to fetch."""
    from neuralcomic.models import remote_lengths

    rows = pending_program_files(vendor)
    sizes = remote_lengths([url for url, _dest in rows])
    return sum(sizes.values())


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
        raise RuntimeError("The music program download was a web page. Try again.")


def _fetch_file(fetch, url: str, dest: Path, on_progress, label: str) -> None:
    def forward(received: int, total: int) -> None:
        on_progress(label, received, total)

    try:
        fetch(url, dest, on_progress=forward)
    except RuntimeError as exc:
        raise _fetch_error(exc) from exc
    try:
        head = dest.read_bytes()[:16].lstrip().lower()
    except OSError as exc:
        raise RuntimeError("The music program download stopped. Try again.") from exc
    if head.startswith(b"<!") or head.startswith(b"<html") or head.startswith(b"<htm"):
        dest.unlink(missing_ok=True)
        raise RuntimeError("The music program download was a web page. Try again.")


def _fetch_script(fetch, url: str, dest: Path, on_progress) -> None:
    def forward(received: int, total: int) -> None:
        on_progress("Music tool", received, total)

    try:
        fetch(url, dest, on_progress=forward)
    except RuntimeError as exc:
        raise _fetch_error(exc) from exc
    try:
        head = dest.read_bytes()[:64].lstrip().lower()
    except OSError as exc:
        raise RuntimeError("The music program download stopped. Try again.") from exc
    if head.startswith(b"<!") or head.startswith(b"<html") or head.startswith(b"<htm"):
        dest.unlink(missing_ok=True)
        raise RuntimeError("The music program download was a web page. Try again.")


def _fetch_error(exc: RuntimeError) -> RuntimeError:
    text = str(exc).lower()
    if "web page" in text:
        return RuntimeError("The music program download was a web page. Try again.")
    if "stopped" in text or "download" in text:
        return RuntimeError("The music program download stopped. Try again.")
    return RuntimeError("The music program could not be installed. Try again.")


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
                    raise RuntimeError("The music program could not be unpacked. Try again.")
            packed.extractall(dest)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("The music program could not be unpacked. Try again.") from exc
    _enable_site(dest)


def _enable_site(dest: Path) -> None:
    found = sorted(dest.glob("python*._pth"))
    if not found:
        raise RuntimeError("The music program could not be unpacked. Try again.")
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
    log.info("music program %s", " ".join(args))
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
        raise RuntimeError("The music program could not be installed. Try again.") from exc
    lines: list[str] = []
    from neuralcomic.models import watch_process

    code = watch_process(proc, should_stop, lambda text: (lines.append(text), log.info("music program | %s", text)))
    if code != 0:
        log.error("music program failed\n%s", "\n".join(lines[-40:]))
        raise RuntimeError("The music program could not be installed. Try again.")
