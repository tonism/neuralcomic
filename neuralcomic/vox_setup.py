"""Install VoxCPM2 into the voice Python.

The weights come from the model menu. The package is voxcpm, installed
without its own dependency list so it keeps the torch and transformers
build the Chatterbox voice already uses.
"""

from __future__ import annotations

from pathlib import Path

from neuralcomic import chatterbox_setup, python_setup

PACKAGE = "voxcpm==2.0.3"


def tool_stamp() -> str:
    return PACKAGE


def _files(root: Path) -> tuple[Path, Path]:
    return root / "Lib/site-packages/voxcpm/__init__.py", root / "vox-tool.txt"


def tool_ready(vendor: Path | None = None) -> bool:
    root = python_setup.vendor_path(vendor) / "python"
    return python_setup.installed(*_files(root), tool_stamp)


def install_runtime(vendor: Path, *, fetch=None, command=None, on_progress=None, should_stop=None) -> None:
    """Install the pinned VoxCPM2 package into the voice Python."""
    if tool_ready(vendor):
        return
    chatterbox_setup.install_runtime(
        vendor,
        fetch=fetch,
        command=command,
        on_progress=on_progress,
        should_stop=should_stop,
    )
    setup = python_setup.PythonSetup(vendor / "python", "Voice tool", fetch, command, on_progress, should_stop)

    def steps() -> None:
        setup.progress("Installing voice tool")
        setup.pip("--no-deps", PACKAGE)

    setup.install(*_files(setup.root), tool_stamp(), steps)
