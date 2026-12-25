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

from pathlib import Path

from neuralcomic import python_setup
from neuralcomic.python_setup import GET_PIP_URL as GET_PIP_URL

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


def tool_stamp(vendor: Path | None = None) -> str:
    return python_setup.tool_stamp("chatterbox", _voice_pins(vendor), RUNTIME_PINS)


def _files(root: Path) -> tuple[Path, Path]:
    return root / "Lib/site-packages/chatterbox/tts_turbo.py", root / "chatterbox-tool.txt"


def tool_ready(vendor: Path | None = None) -> bool:
    root = python_setup.vendor_path(vendor) / "python"
    return python_setup.installed(*_files(root), lambda: tool_stamp(vendor))


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    if tool_ready(vendor):
        return
    voice = _voice_pins(vendor)
    setup = python_setup.PythonSetup(vendor / "python", "Voice tool", fetch, command, on_progress, should_stop)

    def steps() -> None:
        setup.prepare(voice["python"])
        setup.progress("Installing voice tool")
        setup.pip("--index-url", voice["torch_index"], *voice["torch"])
        setup.pip(*RUNTIME_PINS)
        setup.pip("--no-deps", voice["package"])

    setup.install(*_files(setup.root), tool_stamp(vendor), steps)
