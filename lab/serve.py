"""Start one story model with the game's server flags, on a lab port.

python lab/serve.py qwen4-35b
python lab/serve.py qwen35-9b 8094
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuralcomic import config
from neuralcomic.engines.llm import LlmEngine, _help_text


def main() -> None:
    model_id = sys.argv[1]
    port = sys.argv[2] if len(sys.argv) > 2 else "8094"
    story = next(item for item in config.library.catalog() if item.id == model_id)
    exe = config.llama_exe()
    if exe is None or not story.paths or not story.paths[0].is_file():
        raise SystemExit(f"{model_id} is not on this PC")
    help_text = _help_text(exe)
    table = next((item.path for item in story.files if not item.resident and item.path.is_file()), None)
    args = LlmEngine()._base_args(
        exe,
        story.paths[0],
        help_text,
        moe=False,
        draft=story.draft,
        ngram=story.ngram,
        ple=table,
    )
    args[args.index("--port") + 1] = str(port)
    if "--fit" in help_text:
        args.extend(["--fit", "on"])
    print("\n".join(args), flush=True)
    raise SystemExit(subprocess.call(args, cwd=str(exe.parent)))


if __name__ == "__main__":
    main()
