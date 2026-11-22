"""Write one instrumental take with ACE-Step 1.5.

The game starts this with its own Python and then waits. The window does
not import the model. Weights are read only from the folder the menu
downloaded. ACE-Step 1.5 is MIT. The take is written from the caption.
No recording is passed in.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# The same scratch the art tool keeps back before it slices a picture.
_RESERVE_BYTES = 640 * 1024 * 1024


def card_window_gb(free_bytes: int | None) -> float | None:
    """Free card memory after the reserve, in GiB. None when the card was not read."""
    if free_bytes is None:
        return None
    return max(0.0, (int(free_bytes) - _RESERVE_BYTES) / (1024 ** 3))


def _free_vram_bytes() -> int | None:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        line = (completed.stdout or "").strip().splitlines()
        if not line:
            return None
        return int(line[0].split(",")[0].strip()) * 1024 * 1024
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _hybrid_flags(window_gb: float | None) -> tuple[bool, bool, str | None]:
    """ACE-Step's own tier for this much free card.

    A wide window keeps the diffusion model on the card. A narrow one
    leaves the weights in memory, stores them as INT8, and decodes on the CPU.
    """
    from acestep.gpu_config import get_gpu_config

    config = get_gpu_config(window_gb)
    quant = "int8_weight_only" if config.quantization_default else None
    return bool(config.offload_to_cpu_default), bool(config.offload_dit_to_cpu_default), quant


def _torch_device(name: str):
    import torch

    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ACE-Step was asked to use the GPU, and CUDA is not available.")
    return name


def _start_handlers(weights: Path, device: str, config_path: str, placement: str):
    # The weights sit in the folder the menu downloaded. ACE-Step looks
    # for that folder through this variable, not through a checkpoints
    # subdirectory. Thinking is off, so the language model stays unloaded.
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(weights)
    from acestep.handler import AceStepHandler

    dit = AceStepHandler()
    offload = device == "cuda"
    offload_dit = False
    quant = None
    if placement == "hybrid" and device == "cuda":
        window = card_window_gb(_free_vram_bytes())
        offload, offload_dit, quant = _hybrid_flags(window)
        shown = "unread" if window is None else f"{window:.1f} GB"
        print(f"music card window {shown}", flush=True)
        if offload:
            os.environ["ACESTEP_VAE_ON_CPU"] = "1"
    status, ok = dit.initialize_service(
        project_root=str(weights),
        config_path=config_path,
        device=device,
        offload_to_cpu=offload,
        offload_dit_to_cpu=offload_dit,
        quantization=quant,
        use_flash_attention=False,
    )
    if not ok:
        raise RuntimeError(status)
    return dit, None


def _written(result, folder: Path) -> Path:
    if not getattr(result, "success", False):
        raise RuntimeError(getattr(result, "error", None) or "ACE-Step wrote no audio")
    audios = getattr(result, "audios", None) or []
    if not audios:
        raise RuntimeError("ACE-Step wrote no audio")
    first = audios[0]
    raw = first.get("path") if isinstance(first, dict) else getattr(first, "path", "")
    path = Path(str(raw or ""))
    if not path.is_file():
        found = sorted(folder.glob("*.wav")) or sorted(folder.glob("*.flac"))
        if not found:
            raise RuntimeError("ACE-Step wrote no audio")
        path = found[0]
    return path


def _to_wav(source: Path, dest: Path) -> None:
    if source.suffix.lower() == ".wav":
        if source.resolve() != dest.resolve():
            shutil.copyfile(source, dest)
        return
    import torchaudio

    audio, rate = torchaudio.load(str(source))
    dest.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(dest), audio, rate)


def write_take(
    weights: Path,
    device: str,
    caption: str,
    output: Path,
    seconds: float,
    bpm: int,
    reference: Path | None,
    cover_strength: float,
    cover_noise: float,
    config_path: str,
    seed: int | None,
    placement: str,
) -> None:
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    device = _torch_device(device)
    dit, llm = _start_handlers(weights, device, config_path, placement)
    print("weights ready", flush=True)
    task = "text2music"
    src = None
    strength = 1.0
    noise = 0.0
    if reference is not None and reference.is_file():
        task = "cover"
        src = str(reference)
        strength = cover_strength
        noise = cover_noise
    params = GenerationParams(
        task_type=task,
        src_audio=src,
        caption=caption,
        lyrics="[Instrumental]",
        instrumental=True,
        bpm=bpm,
        timesignature="4",
        duration=seconds,
        inference_steps=8,
        shift=3.0,
        audio_cover_strength=strength,
        cover_noise_strength=noise,
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_lyrics=False,
    )
    if seed is None:
        config = GenerationConfig(batch_size=1, use_random_seed=True, audio_format="wav")
    else:
        params.seed = int(seed)
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[int(seed)], audio_format="wav")
    with tempfile.TemporaryDirectory(prefix="neuralcomic-music-") as folder:
        result = generate_music(dit, llm, params, config, save_dir=folder)
        written = _written(result, Path(folder))
        output.parent.mkdir(parents=True, exist_ok=True)
        _to_wav(written, output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", default="acestep-v15-turbo")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--placement", choices=("cpu", "gpu", "hybrid"), default="gpu")
    parser.add_argument("--caption", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seconds", type=float, default=24)
    parser.add_argument("--bpm", type=int, default=90)
    parser.add_argument("--reference", default="")
    parser.add_argument("--cover-strength", type=float, default=0.75)
    parser.add_argument("--cover-noise", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    reference = Path(args.reference) if args.reference else None
    try:
        write_take(
            Path(args.weights),
            args.device,
            args.caption,
            Path(args.output),
            args.seconds,
            args.bpm,
            reference,
            args.cover_strength,
            args.cover_noise,
            args.config,
            args.seed,
            args.placement,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
