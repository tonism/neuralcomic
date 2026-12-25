"""Replace a JSON file without exposing a partially written document."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data: object, *, indent: int | None = None) -> None:
    """Stage next to the destination so the rename stays on the same volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, indent=indent)
            stream.write("\n")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
