"""Local narration.

eSpeak NG is the instant voice. It speaks the whole line in one pass, American
English, lowest male variant, and it does not need a Windows install.
Supertonic 3 is the fast neural voice, through the bundled sherpa-onnx tool,
using speaker M5. Chatterbox Turbo is the slower voice. It copies a Supertonic
M5 recording shipped beside the tool, on every line. It runs in the game's
Python, in its own process, so the window never loads it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from neuralcomic import config, runtime_models, timings
from neuralcomic.engines import proc


def audio_ready(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 44:
            return False
        with path.open("rb") as handle:
            header = handle.read(12)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return False
        declared = int.from_bytes(header[4:8], "little") + 8
        return path.stat().st_size >= declared
    except OSError:
        return False


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def narration_chunks(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE.split(cleaned) if part.strip()]
    return parts or [cleaned]


def _record_voice(
    choice,
    args: list[str],
    partial: Path,
    output: Path,
    *,
    timeout: int,
    cwd: Path,
    device: str | None = None,
) -> None:
    """Publish only a completed take. Python voices also report when weights load."""
    watch = timings.ReadyWatch("weights ready")
    options = {}
    if device is not None:
        options["on_output"] = watch.on_output
        if device == "cpu":
            options["env"] = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    try:
        completed = proc.run(args, timeout=timeout, cwd=str(cwd), **options)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("narration took too long") from exc
    if proc.cancelled():
        raise RuntimeError("cancelled")
    if proc.catchup_dropped():
        raise proc.CatchupDropped("dropped")
    if completed.returncode != 0 or not audio_ready(partial):
        detail = completed.stderr or completed.stdout or ""
        if choice.engine == "espeak":
            raise RuntimeError(detail[-800:].strip() or "eSpeak wrote no audio")
        raise RuntimeError(f"narration failed:\n{detail[-1500:]}")
    partial.replace(output)
    watch.finish("voice", choice.id, device or "cpu")


def chatterbox_torch_device(device: str) -> str:
    return "cpu" if device == "cpu" else "cuda"


def chatterbox_script() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "tools" / "chatterbox_run.py"
    return config.ROOT / "tools" / "chatterbox_run.py"


def narrator_prompt() -> Path:
    return chatterbox_script().with_name("narrator.wav")


def chatterbox_args(
    python: Path,
    script: Path,
    model: Path,
    device: str,
    text_file: Path,
    output: Path,
    pause_ms: int,
    prompt: Path | None = None,
) -> list[str]:
    args = [
        str(python),
        str(script),
        "--model",
        str(model),
        "--device",
        chatterbox_torch_device(device),
        "--text",
        str(text_file),
        "--output",
        str(output),
        "--pause-ms",
        str(pause_ms),
    ]
    if prompt is not None:
        args.extend(["--prompt", str(prompt)])
    return args


def vox_script() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "tools" / "vox_run.py"
    return config.ROOT / "tools" / "vox_run.py"


def _synthesize_vox(
    text: str,
    output: Path,
    device: str,
    sample: Path | None = None,
    sample_text: str = "",
) -> None:
    choice = runtime_models.active("voice")
    python = config.VENDOR / "python" / "python.exe"
    script = vox_script()
    model = choice.paths[0].parent
    if not python.is_file() or not script.is_file():
        raise RuntimeError("the VoxCPM2 voice tool is not on this PC")
    if not (model / "model.safetensors").is_file():
        raise RuntimeError("VoxCPM2 is not on this PC")
    output.parent.mkdir(parents=True, exist_ok=True)
    text_file = output.with_name(output.name + ".txt")
    transcript_file = output.with_name(output.name + ".sample.txt")
    partial = output.with_name(output.name + ".part.wav")
    try:
        partial.unlink(missing_ok=True)
        text_file.write_text(text, encoding="utf-8")
        args = [
            str(python),
            str(script),
            "--model",
            str(model),
            "--device",
            chatterbox_torch_device(device),
            "--text",
            str(text_file),
            "--output",
            str(partial),
        ]
        if sample is not None:
            if not sample.is_file():
                raise RuntimeError("this game's narrator recording is missing")
            args.extend(["--prompt", str(sample)])
            if sample_text.strip():
                transcript_file.write_text(sample_text, encoding="utf-8")
                args.extend(["--prompt-text", str(transcript_file)])
        _record_voice(choice, args, partial, output, timeout=600, cwd=python.parent, device=device)
    finally:
        text_file.unlink(missing_ok=True)
        transcript_file.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def _synthesize_chatterbox(text: str, output: Path, device: str) -> None:
    choice = runtime_models.active("voice")
    python = config.VENDOR / "python" / "python.exe"
    script = chatterbox_script()
    model = choice.paths[0].parent
    if not python.is_file() or not script.is_file():
        raise RuntimeError("the Chatterbox voice tool is not on this PC")
    if not (model / "t3_turbo_v1.safetensors").is_file():
        raise RuntimeError("Chatterbox is not on this PC")
    output.parent.mkdir(parents=True, exist_ok=True)
    text_file = output.with_name(output.name + ".txt")
    partial = output.with_name(output.name + ".part.wav")
    try:
        partial.unlink(missing_ok=True)
        text_file.write_text(text, encoding="utf-8")
        prompt = narrator_prompt()
        if not prompt.is_file():
            raise RuntimeError("the Chatterbox voice sample is not installed")
        args = chatterbox_args(
            python,
            script,
            model,
            device,
            text_file,
            partial,
            config.NARRATOR_PAUSE_MS,
            prompt,
        )
        _record_voice(choice, args, partial, output, timeout=600, cwd=python.parent, device=device)
    finally:
        text_file.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


_PLAIN_PS = r"""
param([string]$TextFile, [string]$Wave, [string]$Voice)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $match = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Name -eq $Voice })
    if (-not $match) { throw "Windows voice is not installed: $Voice" }
    $synth.SelectVoice($Voice)
    $synth.Rate = 0
    $synth.SetOutputToWaveFile($Wave)
    $spoken = Get-Content -Raw -Encoding UTF8 $TextFile
    $synth.Speak($spoken)
} finally {
    $synth.Dispose()
}
"""


def _synthesize_plain(text: str, output: Path) -> None:
    choice = runtime_models.active("voice")
    powershell = Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe")
    if not powershell.is_file():
        raise RuntimeError(f"{choice.name} is not on this PC")
    output.parent.mkdir(parents=True, exist_ok=True)
    text_file = output.with_name(output.name + ".txt")
    script = output.with_name(output.name + ".ps1")
    partial = output.with_name(output.name + ".part.wav")
    try:
        partial.unlink(missing_ok=True)
        text_file.write_text(text, encoding="utf-8")
        script.write_text(_PLAIN_PS, encoding="utf-8")
        args = [
            str(powershell),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-TextFile",
            str(text_file),
            "-Wave",
            str(partial),
            "-Voice",
            choice.name,
        ]
        _record_voice(choice, args, partial, output, timeout=90, cwd=output.parent)
    finally:
        text_file.unlink(missing_ok=True)
        script.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def _synthesize_supertonic(text: str, output: Path) -> None:
    choice = runtime_models.active("voice")
    exe = config.tts_exe()
    folder = config.supertonic_dir()
    if exe is None or folder is None:
        raise RuntimeError("the bundled narration voice is not installed")
    spoken = re.sub(r"\s+", " ", text).strip()
    if not spoken:
        raise RuntimeError("there was nothing to narrate")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part.wav")
    partial.unlink(missing_ok=True)
    args = [
        str(exe),
        f"--supertonic-duration-predictor={folder / 'duration_predictor.int8.onnx'}",
        f"--supertonic-text-encoder={folder / 'text_encoder.int8.onnx'}",
        f"--supertonic-vector-estimator={folder / 'vector_estimator.int8.onnx'}",
        f"--supertonic-vocoder={folder / 'vocoder.int8.onnx'}",
        f"--supertonic-tts-json={folder / 'tts.json'}",
        f"--supertonic-unicode-indexer={folder / 'unicode_indexer.bin'}",
        f"--supertonic-voice-style={folder / 'voice.bin'}",
        "--num-threads=4",
        f"--sid={config.SUPERTONIC_SID}",
        "--lang=en",
        f"--num-steps={config.SUPERTONIC_STEPS}",
        f"--speed={config.SUPERTONIC_SPEED}",
        f"--output-filename={partial}",
        spoken,
    ]
    try:
        _record_voice(choice, args, partial, output, timeout=180, cwd=exe.parent)
    finally:
        partial.unlink(missing_ok=True)


def _synthesize_espeak(text: str, output: Path) -> None:
    """One eSpeak pass for the whole line. No system install."""
    choice = runtime_models.active("voice")
    folder = config.espeak_dir()
    exe = None if folder is None else folder / "espeak-ng.exe"
    if folder is None or exe is None or not exe.is_file():
        raise RuntimeError("eSpeak NG is not installed.")
    output.parent.mkdir(parents=True, exist_ok=True)
    text_file = output.with_name(output.name + ".txt")
    partial = output.with_name(output.name + ".part.wav")
    args = [
        str(exe),
        "-v",
        config.ESPEAK_VOICE,
        "--path",
        str(folder),
        "-f",
        str(text_file),
        "-w",
        str(partial.resolve()),
    ]
    try:
        partial.unlink(missing_ok=True)
        text_file.write_text(text, encoding="utf-8")
        _record_voice(choice, args, partial, output, timeout=60, cwd=folder)
    finally:
        text_file.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


def delivery_line(text: str, style: str) -> str:
    """The page, with a Vox delivery note in front when the game has one.

    The parentheses are Vox's style control. They are not part of the sentence.
    """
    note = " ".join(style.replace("(", " ").replace(")", " ").split()).strip()
    if not note:
        return text
    return f"({note}){text.lstrip()}"


def synthesize(
    text: str,
    output: Path,
    style: str = "",
    sample: Path | None = None,
    sample_text: str = "",
) -> None:
    from neuralcomic import residency

    residency.acquire("voice", already_up=False)
    choice = runtime_models.active("voice")
    if choice.engine == "none":
        return
    with residency.using("voice"):
        _speak(choice, text, output, style, sample, sample_text)


def _speak(
    choice,
    text: str,
    output: Path,
    style: str = "",
    sample: Path | None = None,
    sample_text: str = "",
) -> None:
    if choice.engine == "espeak":
        _synthesize_espeak(text, output)
        return
    if choice.engine == "sapi":
        _synthesize_plain(text, output)
        return
    if choice.engine == "chatterbox":
        _synthesize_chatterbox(text, output, runtime_models.active_device("voice"))
        return
    if choice.engine == "voxcpm2":
        _synthesize_vox(
            delivery_line(text, style) if sample is None else text,
            output,
            runtime_models.active_device("voice"),
            sample,
            sample_text,
        )
        return
    if choice.engine == "supertonic":
        _synthesize_supertonic(text, output)
        return
    raise RuntimeError("That voice is not installed on this PC.")
