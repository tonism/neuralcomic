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

# Speech-body level of tools/narrator.wav, the narration that already sits over the music.
_SPEECH_DB = -24.0
_SILENCE_DB = -45.0
_MAX_BOOST_DB = 12.0
_CEILING_DB = -1.0
_DEESS_HZ = 4500.0
_DEESS_RATIO = 0.45
_DEESS_MAX_DB = 8.0
_DEESS_LOOKAHEAD = 0.004


def _amp(db: float) -> float:
    return 10 ** (db / 20)


def _highpass(rate: int, freq: float) -> tuple[float, float, float, float, float]:
    """Biquad coefficients for a Butterworth highpass, as (b0, b1, b2, a1, a2)."""
    import math

    limited = min(freq, rate * 0.45)
    omega = 2 * math.pi * limited / rate
    cosine = math.cos(omega)
    sine = math.sin(omega)
    alpha = sine / (2 * 0.707)
    a0 = 1 + alpha
    return (
        ((1 + cosine) / 2) / a0,
        (-(1 + cosine)) / a0,
        ((1 + cosine) / 2) / a0,
        (-2 * cosine) / a0,
        (1 - alpha) / a0,
    )


def _filter_high(samples, coeffs: tuple[float, float, float, float, float]):
    """One pass of the highpass. The state stays inside the pass."""
    import numpy as np

    b0, b1, b2, a1, a2 = coeffs
    source = np.asarray(samples, dtype=np.float64)
    high = np.empty(source.shape[0], dtype=np.float64)
    z1 = z2 = 0.0
    for index, sample in enumerate(source):
        value = b0 * float(sample) + z1
        z1 = b1 * float(sample) - a1 * value + z2
        z2 = b2 * float(sample) - a2 * value
        high[index] = value
    return high


def _deess(samples, rate: int):
    """Turn the high band down only while an "s" is louder than the voice.

    The highpass runs forward and back so the band lines up with the voice.
    A few milliseconds of lookahead lets the cut arrive with the spike.
    """
    import math

    import numpy as np

    source = np.asarray(samples, dtype=np.float64)
    coeffs = _highpass(rate, _DEESS_HZ)
    forward = _filter_high(source, coeffs)
    high_band = _filter_high(forward[::-1], coeffs)[::-1]
    attack = math.exp(-1 / (rate * 0.003))
    release = math.exp(-1 / (rate * 0.040))
    count = source.shape[0]
    gain = np.ones(count, dtype=np.float64)
    high_env = 0.0
    full_env = 0.0
    floor = _amp(-50)
    span = 1.0 - _DEESS_RATIO
    for index in range(count):
        high_abs = abs(float(high_band[index]))
        full_abs = abs(float(source[index]))
        high_coeff = attack if high_abs > high_env else release
        full_coeff = attack if full_abs > full_env else release
        high_env = high_coeff * high_env + (1 - high_coeff) * high_abs
        full_env = full_coeff * full_env + (1 - full_coeff) * full_abs
        ratio = high_env / (full_env + 1e-8)
        if ratio <= _DEESS_RATIO or high_env < floor:
            continue
        amount = min(1.0, (ratio - _DEESS_RATIO) / span)
        gain[index] = _amp(-_DEESS_MAX_DB * amount)
    ahead = min(count, max(1, int(rate * _DEESS_LOOKAHEAD)))
    applied = np.ones(count, dtype=np.float64)
    applied[: count - ahead] = gain[ahead:]
    applied[count - ahead :] = gain[-1] if count else 1.0
    return source - (1 - applied) * high_band


def _speech_level(samples, rate: int) -> float:
    """Median RMS of the speaking frames. Silence and breaths do not count."""
    import numpy as np

    source = np.asarray(samples, dtype=np.float64)
    hop = max(1, int(rate * 0.05))
    floor = _amp(_SILENCE_DB)
    found = []
    for start in range(0, source.shape[0] - hop + 1, hop):
        frame = source[start : start + hop]
        level = float(np.sqrt(np.mean(frame * frame)))
        if level > floor:
            found.append(level)
    if not found:
        return 0.0
    return float(np.median(np.asarray(found)))


def _even(samples, rate: int):
    """Lift a quiet phrase and ease a loud one, without touching silence."""
    import math

    import numpy as np

    source = np.asarray(samples, dtype=np.float64)
    target = _amp(_SPEECH_DB)
    quiet = target * _amp(-6)
    loud = target * _amp(6)
    floor = _amp(_SILENCE_DB)
    hop = max(1, int(rate * 0.02))
    settled = np.empty(source.shape[0], dtype=np.float64)
    previous = 1.0
    for start in range(0, source.shape[0], hop):
        block = source[start : start + hop]
        level = float(np.sqrt(np.mean(block * block) + 1e-12))
        if level <= floor or quiet <= level <= loud:
            gain = 1.0
        elif level < quiet:
            halfway = math.sqrt(level * quiet)
            gain = min(_amp(6), halfway / level)
        else:
            halfway = math.sqrt(level * loud)
            gain = max(_amp(-6), halfway / level)
        ramp = np.linspace(previous, gain, block.shape[0], dtype=np.float64)
        settled[start : start + hop] = block * ramp
        previous = gain
    return settled


def settle(audio, sample_rate: int):
    """De-ess a Vox take and bring its speaking level to the narration sample.

    A second pass on a take that is already there barely moves it. Near-silence
    is left alone so a breath is not turned into a voice.
    """
    import numpy as np

    source = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source.size == 0 or sample_rate <= 0:
        return source
    voiced = _deess(source, sample_rate)
    current = _speech_level(voiced, sample_rate)
    if current > 0:
        gain = min(_amp(_SPEECH_DB) / current, _amp(_MAX_BOOST_DB))
        voiced = voiced * gain
        voiced = _even(voiced, sample_rate)
        pinned = _speech_level(voiced, sample_rate)
        if pinned > 0:
            room = _amp(_MAX_BOOST_DB) / gain
            correction = _amp(_SPEECH_DB) / pinned
            if correction > 1:
                correction = min(correction, room)
            voiced = voiced * correction
    ceiling = _amp(_CEILING_DB)
    peak = float(np.max(np.abs(voiced))) if voiced.size else 0.0
    if peak > ceiling:
        voiced = voiced * (ceiling / peak)
    return np.clip(voiced, -1.0, 1.0).astype(np.float32)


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
    rate = model.tts_model.sample_rate
    write_wav(output, settle(wav, rate), rate)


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
