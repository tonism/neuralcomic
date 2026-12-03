"""Install VoxCPM2 into the voice Python.

The weights come from the model menu. The package is voxcpm, installed
without its own dependency list so it keeps the torch and transformers
build the Chatterbox voice already uses.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("neuralcomic.vox")

PACKAGE = "voxcpm==2.0.3"


def tool_stamp() -> str:
    return PACKAGE


def tool_ready(vendor: Path | None = None) -> bool:
    """True when this Python can import VoxCPM2.

    A Python that already has the package, with no stamp, counts as ready.
    A stamp from this installer has to match the pin above.
    """
    from neuralcomic.chatterbox_setup import _vendor

    root = _vendor(vendor) / "python"
    marker = root / "Lib" / "site-packages" / "voxcpm" / "__init__.py"
    if not marker.is_file():
        return False
    stamp = root / "vox-tool.txt"
    if not stamp.is_file():
        return True
    try:
        text = stamp.read_text(encoding="utf-8")
    except OSError:
        return False
    return text.strip() == tool_stamp()


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    """Install the pinned VoxCPM2 package into the voice Python."""
    if tool_ready(vendor):
        return
    from neuralcomic.chatterbox_setup import _command, _pip, install_runtime as install_voice

    install_voice(
        vendor,
        fetch=fetch,
        command=command,
        on_progress=on_progress,
        should_stop=should_stop,
    )
    if on_progress is None:
        on_progress = lambda *_args: None
    python = vendor / "python" / "python.exe"
    on_progress("Installing voice tool", 0, 0)

    def run(args: list[str]) -> None:
        if command is None:
            _command(args, should_stop=should_stop)
            return
        command(args)

    try:
        run(_pip(python, "--no-deps", PACKAGE))
    except RuntimeError:
        raise
    except Exception as exc:
        from neuralcomic.models import DownloadCancelled

        if isinstance(exc, DownloadCancelled):
            raise
        log.exception("vox tool install failed")
        raise RuntimeError("The voice tool could not be installed. Try again.") from exc
    marker = vendor / "python" / "Lib" / "site-packages" / "voxcpm" / "__init__.py"
    if not marker.is_file():
        raise RuntimeError("The voice tool could not be installed. Try again.")
    (vendor / "python" / "vox-tool.txt").write_text(tool_stamp() + "\n", encoding="ascii")
