"""Install the program that plays the full and XL music models.

The weights come from the model menu. This program is a separate Python in
vendor/music-python, started when a player downloads either of those models
and the program is missing. Q4 uses a different runner and does not come
here. tools.json names the package, the Python, and the torch build.
The packages the loop needs are listed here. The Gradio app and the training
stack are not.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from neuralcomic import python_setup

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


def wheel_url(index: str, spec: str) -> str:
    """The Windows wheel for one pinned torch build."""
    return index.rstrip("/") + "/" + quote(_wheel_name(spec))


def _wheel_name(spec: str) -> str:
    name, version = spec.split("==", 1)
    return f"{name}-{version}-cp312-cp312-win_amd64.whl"


def _bytes_ready(path: Path, minimum: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= minimum
    except OSError:
        return False


def tool_stamp(vendor: Path | None = None) -> str:
    return python_setup.tool_stamp("music", _pins(vendor), RUNTIME_PINS)


def _files(root: Path) -> tuple[Path, Path]:
    return root / "Lib/site-packages/acestep/__init__.py", root / "music-tool.txt"


def tool_ready(vendor: Path | None = None) -> bool:
    root = python_setup.vendor_path(vendor) / "music-python"
    return python_setup.installed(*_files(root), lambda: tool_stamp(vendor))


def _packages(music: dict, cache: Path) -> list[tuple[str, Path, int]]:
    wheels = [(wheel_url(music["torch_index"], spec), cache / _wheel_name(spec), 100_000) for spec in music["torch"]]
    package = music["package"]
    return [*wheels, (package, cache / package.rstrip("/").rsplit("/", 1)[-1], 10_000)]


def pending_program_files(vendor: Path | None = None) -> list[tuple[str, Path]]:
    """Files this program still has to fetch, in the order they are installed."""
    music = _pins(vendor)
    root = python_setup.vendor_path(vendor)
    cache = root / "downloads"
    rows: list[tuple[str, Path]] = []
    python_name = music["python"].rstrip("/").rsplit("/", 1)[-1]
    python_zip = cache / python_name
    if not (root / "music-python/python.exe").is_file() and not python_setup.zip_ok(python_zip):
        rows.append((music["python"], python_zip))
    for url, path, minimum in _packages(music, cache):
        if not _bytes_ready(path, minimum):
            rows.append((url, path))
    return rows


def program_download_bytes(vendor: Path | None = None) -> int:
    """How many bytes the music program itself still has to fetch."""
    from neuralcomic.models import remote_lengths

    rows = pending_program_files(vendor)
    sizes = remote_lengths([url for url, _dest in rows])
    return sum(sizes.values())


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    if tool_ready(vendor):
        return
    music = _pins(vendor)
    setup = python_setup.PythonSetup(vendor / "music-python", "Music tool", fetch, command, on_progress, should_stop)

    def steps() -> None:
        setup.prepare(music["python"])
        packages = _packages(music, setup.cache)
        for url, path, minimum in packages:
            if not _bytes_ready(path, minimum):
                setup.download(url, path)
        *wheels, package = [str(path) for _, path, _ in packages]
        setup.progress("Installing music tool")
        setup.pip(*wheels)
        setup.pip(*RUNTIME_PINS)
        setup.pip("hatchling")
        setup.pip("--no-deps", "--no-build-isolation", package)
        setup.run("-c", "import acestep.handler")

    setup.install(*_files(setup.root), tool_stamp(vendor), steps)
