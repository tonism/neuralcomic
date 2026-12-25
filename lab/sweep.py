"""Try shorter director lines on the server that is already up.

python lab/sweep.py http://127.0.0.1:8094 qwen4
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.run_chain import WORLDS, install_line, play
from lab.show_chain import report

LINES = (
    ("keep", "Keep the lore."),
    ("story", "Use the backstory."),
    ("specific", "Be specific."),
)


def main() -> None:
    url = sys.argv[1].rstrip("/")
    tag = sys.argv[2]
    folder = Path("lab/runs") / tag
    folder.mkdir(parents=True, exist_ok=True)
    for name, line in LINES:
        print(f"LINE {name}: {line}", flush=True)
        install_line(line)
        worlds = []
        for world in WORLDS:
            print(world["name"], flush=True)
            worlds.append({"name": world["name"], "line": line, **play(url, world)})
        dest = folder / f"{name}.json"
        dest.write_text(json.dumps({"line": line, "worlds": worlds}, indent=2), encoding="utf-8")
        report(dest)


if __name__ == "__main__":
    main()
