"""Speak one narration with VoxCPM2.

The game starts this with its own Python and then waits. The window does
not import the voice. The model directory is the only place weights are read.
A game's first line is spoken with no sample, so the narration note can shape
the voice. Later lines copy that recording.
"""

from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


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


def speak(
    model_dir: Path,
    device: str,
    text: str,
    output: Path,
    prompt: Path | None,
    prompt_text: str,
) -> None:
    import torch
    from voxcpm import VoxCPM

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("VoxCPM2 was asked to use the GPU, and CUDA is not available.")
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        raise RuntimeError("there was nothing to narrate")
    if prompt is not None and not prompt.is_file():
        raise RuntimeError("the voice sample is not installed")
    torch.manual_seed(11)
    model = VoxCPM.from_pretrained(str(model_dir), load_denoiser=False, device=device)
    print("weights ready", flush=True)
    if prompt is None:
        wav = model.generate(
            text=cleaned,
            cfg_value=2.0,
            inference_timesteps=10,
        )
    elif prompt_text.strip():
        wav = model.generate(
            text=cleaned,
            reference_wav_path=str(prompt),
            prompt_wav_path=str(prompt),
            prompt_text=prompt_text.strip(),
            cfg_value=2.0,
            inference_timesteps=10,
        )
    else:
        wav = model.generate(
            text=cleaned,
            reference_wav_path=str(prompt),
            cfg_value=2.0,
            inference_timesteps=10,
        )
    write_wav(output, wav, model.tts_model.sample_rate)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompt-text", default="")
    args = parser.parse_args()
    prompt = Path(args.prompt) if args.prompt else None
    spoken = Path(args.prompt_text).read_text(encoding="utf-8") if args.prompt_text else ""
    try:
        speak(
            Path(args.model),
            args.device,
            Path(args.text).read_text(encoding="utf-8"),
            Path(args.output),
            prompt,
            spoken,
        )
    except Exception as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
