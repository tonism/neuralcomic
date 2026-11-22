"""Speak one narration with Chatterbox Turbo.

The game starts this with its own Python and then waits. The window does
not import the voice. The model directory is the only place weights are read.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import wave
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def chunks(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE.split(cleaned) if part.strip()]
    return parts or [cleaned]


def write_wav(path: Path, audio, sample_rate: int) -> None:
    import numpy as np

    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def speak(model_dir: Path, device: str, text: str, output: Path, pause_ms: int, prompt: Path | None) -> None:
    import numpy as np
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Chatterbox was asked to use the GPU, and CUDA is not available.")
    pieces = chunks(text)
    if not pieces:
        raise RuntimeError("there was nothing to narrate")
    model = ChatterboxTurboTTS.from_local(model_dir, device)
    if prompt is not None and prompt.is_file():
        model.prepare_conditionals(str(prompt))
    print("weights ready", flush=True)
    gap = int(model.sr * pause_ms / 1000)
    audio = None
    for piece in pieces:
        wav = model.generate(piece)
        spoken = wav.squeeze().detach().cpu().numpy()
        if audio is None:
            audio = spoken
            continue
        audio = np.concatenate([audio, np.zeros(gap, dtype=np.float32), spoken])
    write_wav(output, audio, model.sr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pause-ms", type=int, default=420)
    parser.add_argument("--prompt", default="")
    args = parser.parse_args()
    try:
        speak(
            Path(args.model),
            args.device,
            Path(args.text).read_text(encoding="utf-8"),
            Path(args.output),
            args.pause_ms,
            Path(args.prompt) if args.prompt else None,
        )
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
