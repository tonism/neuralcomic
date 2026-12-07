"""One looping underscore for a scene.

The writer picks hold, lean, or break. hold copies the loop already playing.
A loop that has already lasted five scenes becomes a lean on its own.
lean covers that recording at the same tempo. break starts from the words.
The model writes an ending, so the take is cut to a
few bars and a bar of that ending is folded into the start. The blend hides
the join. A rest inside that bar can still dip.

ACE-Step 1.5 is MIT. The weights stay out of the exe and arrive from the
model menu. The window never imports the model. A separate Python process
loads it, writes one take, and exits.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from neuralcomic import config, runtime_models, timings
from neuralcomic.engines import proc
from neuralcomic.engines.speech import audio_ready

LOOP_BPM = 90
BPM_MIN = 60
BPM_MAX = 160
LOOP_BEATS = 4
TARGET_SECONDS = 16
GENERATE_SECONDS = 24
# How many scenes may share one loop, counting the scene that wrote it.
MUSIC_SAME_LIMIT = 5
VARIATION_CUE = "the same instruments, the same phrase, a small variation"
# Higher cover strength keeps the source's structure. Higher melody keeps its tune.
COVER_STRUCTURE = 0.75
COVER_MELODY = 0.35


def plan_take(mode: str, has_previous: bool) -> str:
    """copy keeps the file. cover writes the next step of it. fresh starts again."""
    if mode == "hold" and has_previous:
        return "copy"
    if mode == "lean" and has_previous:
        return "cover"
    return "fresh"


def same_music_run(previous_scenes: list) -> int:
    """Scenes in a row on the loop now playing, including the take that started it."""
    run = 0
    for scene in reversed(previous_scenes):
        if not isinstance(scene, dict):
            break
        run += 1
        if str(scene.get("music") or "hold") != "hold":
            break
    return run


def vary_held_music(session: dict, scene_index: int) -> None:
    """Turn a hold into a lean once the same loop has already played for five scenes."""
    scenes = session.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        return
    scene = scenes[scene_index]
    if str(scene.get("music") or "hold") != "hold":
        return
    if _previous_file(session, scene_index) is None:
        return
    if same_music_run(scenes[:scene_index]) < MUSIC_SAME_LIMIT:
        return
    scene["music"] = "lean"
    scene["cue"] = VARIATION_CUE
    scene["music_theme"] = ""


def game_bpm(session: dict) -> int:
    """The tempo chosen for this game. An older save stays at the old tempo."""
    bible = session.get("bible") if isinstance(session.get("bible"), dict) else {}
    try:
        bpm = int(bible.get("music_bpm"))
    except (TypeError, ValueError):
        return LOOP_BPM
    if bpm < BPM_MIN or bpm > BPM_MAX:
        return LOOP_BPM
    return bpm


def underscore_caption(theme: str, cue: str, *, bpm: int = LOOP_BPM, continues: bool = False) -> str:
    """One instrumental line. The tempo belongs to this game."""
    detail = ", ".join(part.strip() for part in (theme, cue) if part and part.strip())
    if continues:
        base = (
            f"instrumental, no vocals, the same pulse continuing, "
            f"{bpm} BPM, a small step in that pulse"
        )
    else:
        base = f"instrumental, no vocals, {bpm} BPM, a phrase that can loop"
    if not detail:
        return base
    if continues:
        return f"{base}, {detail}. Keep the tempo."
    return f"{base}, {detail}"


def bar_frames(rate: int, bpm: int = LOOP_BPM) -> int:
    return max(1, int(round(rate * LOOP_BEATS * 60 / bpm)))


def read_wav(path: Path) -> tuple[array.array, int, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        count = handle.getnframes()
        raw = handle.readframes(count)
    if width != 2 or channels < 1 or rate < 1:
        raise RuntimeError("the music take is not 16-bit audio")
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    usable = (len(samples) // channels) * channels
    if usable != len(samples):
        samples = samples[:usable]
    return samples, channels, rate


def write_wav(path: Path, samples: array.array, channels: int, rate: int) -> None:
    raw = array.array("h", samples)
    if sys.byteorder != "little":
        raw.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(raw.tobytes())


def seam_loop(samples: array.array, channels: int, rate: int, bpm: int = LOOP_BPM) -> array.array:
    """Cut a bar-aligned phrase and fold one bar of its tail into the head.

    The sample that follows the last one, back in the take, is the first
    sample of the file. A whole bar of overlap hides the join. A rest in
    that bar can still dip.
    """
    frames = len(samples) // channels
    bar = bar_frames(rate, bpm)
    fade = bar
    if frames <= fade + 1:
        return samples
    tail = min(int(rate * 2), max(0, frames // 5))
    start = min(bar, max(0, frames - bar))
    end = frames - tail
    if end - start < bar:
        start = 0
        end = frames
    span = end - start
    bars = max(1, span // bar)
    want = max(1, int(round(TARGET_SECONDS / (LOOP_BEATS * 60 / bpm))))
    bars = min(bars, want)
    take = min(span, bars * bar)
    if take <= fade:
        return samples
    offset = start + max(0, ((span - take) // 2 // bar) * bar)
    if offset + take > end:
        offset = max(0, end - take)
    segment = samples[offset * channels:(offset + take) * channels]
    fade = min(fade, take // 4)
    if fade < 1:
        return segment
    out_frames = take - fade
    out = array.array("h", segment[:out_frames * channels])
    last = fade - 1
    for index in range(fade):
        theta = 0.0 if last == 0 else (index / last) * (math.pi / 2)
        head_gain = math.sin(theta)
        tail_gain = math.cos(theta)
        for channel in range(channels):
            head = segment[index * channels + channel]
            folded = segment[(out_frames + index) * channels + channel]
            mixed = int(round(head * head_gain + folded * tail_gain))
            if mixed > 32767:
                mixed = 32767
            elif mixed < -32768:
                mixed = -32768
            out[index * channels + channel] = mixed
    return out


def loop_wav(source: Path, dest: Path, bpm: int = LOOP_BPM) -> None:
    samples, channels, rate = read_wav(source)
    write_wav(dest, seam_loop(samples, channels, rate, bpm), channels, rate)


def take_is_audible(path: Path) -> bool:
    """True when the file is a loop, not a silent take with a click in it."""
    try:
        samples, channels, rate = read_wav(path)
    except (OSError, RuntimeError, ValueError):
        return False
    frames = len(samples) // channels
    if rate < 1 or frames < rate:
        return False
    window = max(1, rate // 4)
    loud = 0
    total = 0
    for start in range(0, frames - window + 1, window):
        total += 1
        base = start * channels
        count = window * channels
        acc = 0
        for value in samples[base : base + count]:
            acc += value * value
        if count and (acc / count) ** 0.5 >= 400:
            loud += 1
    return total > 0 and loud / total >= 0.25


def ace_script() -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")) / "tools" / "ace_step_run.py"
    return config.ROOT / "tools" / "ace_step_run.py"


def music_python() -> Path:
    """The interpreter that holds ACE-Step.

    It is separate from the voice interpreter. The two programs want
    different copies of the same libraries.
    """
    for candidate in (
        config.VENDOR / "music-python" / "python.exe",
        config.VENDOR / "music-python" / "Scripts" / "python.exe",
    ):
        if candidate.is_file():
            return candidate
    return config.VENDOR / "python" / "python.exe"


def _acestep_package(python: Path) -> Path:
    root = python.parent.parent if python.parent.name.lower() == "scripts" else python.parent
    return root / "Lib" / "site-packages" / "acestep" / "__init__.py"


def ace_dit(model_id: str) -> str:
    """The diffusion folder for this music seat. XL is the same program, more weights."""
    if model_id == "ace-step-xl":
        return "acestep-v15-xl-turbo"
    return "acestep-v15-turbo"


def ace_kind(model_id: str) -> str:
    """gguf is the smaller turbo. The others are the full-precision program."""
    if model_id == "ace-step-q4":
        return "gguf"
    return "safetensors"


Q4_DIT = "acestep-v15-turbo-Q4_K_M.gguf"
Q4_ENCODER = "Qwen3-Embedding-0.6B-Q8_0.gguf"
Q4_VAE = "vae-BF16.gguf"
Q4_LM = "acestep-5Hz-lm-0.6B-Q8_0.gguf"
_CPP_FILES = (
    "ace-lm.exe",
    "ace-synth.exe",
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cuda.dll",
    "ggml-vulkan.dll",
    "ggml-cpu-x64.dll",
    "ggml-cpu-sse42.dll",
    "ggml-cpu-sandybridge.dll",
    "ggml-cpu-haswell.dll",
    "ggml-cpu-alderlake.dll",
    "ggml-cpu-skylakex.dll",
    "ggml-cpu-icelake.dll",
    "ggml-cpu-cannonlake.dll",
    "ggml-cpu-cascadelake.dll",
)
# The folder tools.json ships. A player who changes that link is not asked
# for hashes, and a different folder is not checked.
_CPP_PIN_BASE = "https://www.serveurperso.com/temp/acestep.cpp-win64/build/Release/"
_CPP_SHA256 = {
    "ace-lm.exe": "8d896dd7134a903fd51bacd85649933fbbabf3f767bd5ad6f5cd6dfff853af63",
    "ace-synth.exe": "086bd633c81512961468e781371265f82b6c951ca19253403275536475db4c2b",
    "ggml.dll": "602b4f20dbf3e83814913f62904c8a727c37b87ad76325032f9aa537f7ad1766",
    "ggml-base.dll": "ebfe12bfc2df7e71add1bb7f520785e1da5bacbc0246e6c08f7af1bf2921f24d",
    "ggml-cuda.dll": "95f1907ffbe5f61152afc688a147837fabed33b172e01100aeef04d500971250",
    "ggml-vulkan.dll": "c7c71852bb03f49e27be3e914c611d5abaa61572831a7fee8b0c688613eceb4d",
    "ggml-cpu-x64.dll": "a7c9bad77da4962adec62092a8fb8230fa8da0dcff2cb34dc17bd854f7b8c559",
    "ggml-cpu-sse42.dll": "2d2dd494eb3e0842abf634f1d39e6074bb96abb0778e0fddd22ed594a141ce5d",
    "ggml-cpu-sandybridge.dll": "c042e3b1b839adedadeead8beb94008178b6cc58d6a2dce3f3030ea672c5f8f1",
    "ggml-cpu-haswell.dll": "f9f704a6ef4b1151773c704aa450cd2dc7cb4fb265b07c6c8107a7827b506bd6",
    "ggml-cpu-alderlake.dll": "833e2dfe8fe560e8ac99e53e10b1968b18d3b20d46b1fb30520519bc859fc3cc",
    "ggml-cpu-skylakex.dll": "29f216b62e4c6721dc1f3f9e03ff6f8937158e6fe7c448ef7b4e24b21abb4f1a",
    "ggml-cpu-icelake.dll": "688264a29e957b3a4685026bed44e546b4592f7e2d9d9d6b60b43defaa9d2365",
    "ggml-cpu-cannonlake.dll": "8ae176f77b859907ce86045cf909070a92995e8707c0b449266858a406bd2ba2",
    "ggml-cpu-cascadelake.dll": "87812bde1ba355ec5df2e1bdae6d624419caf6cbc67437594a07184939c3230d",
}


def gguf_request(caption: str, seconds: float, bpm: int, seed: int | None = None) -> dict:
    """One take. The small planner writes the codes, then the Q4 model renders them."""
    body = {
        "caption": caption,
        "lyrics": "[Instrumental]",
        "duration": seconds,
        "bpm": bpm,
        "timesignature": "4",
        "inference_steps": 8,
        "shift": 3.0,
        "guidance_scale": 1.0,
        "task_type": "text2music",
        "use_cot_caption": False,
        "synth_model": Q4_DIT,
        "lm_model": Q4_LM,
        "vae": Q4_VAE,
        "output_format": "wav16",
        "audio_codes": "",
    }
    if seed is not None:
        body["seed"] = int(seed)
        body["lm_seed"] = int(seed)
    return body


def ace_cpp_dir() -> Path:
    return config.VENDOR / "acestep"


def ace_cpp_ready() -> bool:
    """The Q4 runner is on disk. It belongs to that model, not to every loop."""
    folder = ace_cpp_dir()
    return all(_cpp_present(folder / name) for name in _CPP_FILES)


def _cpp_present(path: Path) -> bool:
    if not path.is_file():
        return False
    minimum = 50_000_000 if path.name == "ggml-cuda.dll" else 10_000
    return path.stat().st_size >= minimum


def runner_sha256(base: str, name: str) -> str:
    """Hash for a file in the shipped runner folder. Another folder has none."""
    if str(base).rstrip("/") != _CPP_PIN_BASE.rstrip("/"):
        return ""
    return _CPP_SHA256.get(name, "")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _cpp_base() -> str:
    """The Q4 runner. tools.json names the folder, so a player can change the link."""
    from neuralcomic import config

    try:
        base = config.load_tools()["music"]["runner"]
    except (OSError, ValueError, KeyError):
        base = "https://www.serveurperso.com/temp/acestep.cpp-win64/build/Release/"
    return base if str(base).endswith("/") else str(base) + "/"


def missing_runner_bytes() -> int:
    """How many bytes the Q4 runner still has to fetch."""
    from neuralcomic.models import remote_lengths

    folder = ace_cpp_dir()
    base = _cpp_base()
    urls = [base + name for name in _CPP_FILES if not _cpp_present(folder / name)]
    return sum(remote_lengths(urls).values())


def ensure_ace_cpp(on_progress=None, should_stop=None) -> Path:
    """The small runner. It arrives with the Q4 model, not on first launch."""
    folder = ace_cpp_dir()
    folder.mkdir(parents=True, exist_ok=True)
    from neuralcomic.models import DownloadCancelled, download_file

    base = _cpp_base()
    for name in _CPP_FILES:
        if should_stop and should_stop():
            raise DownloadCancelled()
        dest = folder / name
        digest = runner_sha256(base, name)
        if _cpp_present(dest) and (not digest or _file_sha256(dest) == digest):
            continue
        dest.unlink(missing_ok=True)

        def forward(received: int, total: int, _report=on_progress) -> None:
            if _report is not None:
                _report("Music tool", received, total)

        download_file(base + name, dest, on_progress=forward, should_stop=should_stop, sha256=digest)
        if not _cpp_present(dest):
            dest.unlink(missing_ok=True)
            raise RuntimeError("The music runner did not download. Try again.")
    return folder


def _dit_ready(folder: Path, dit: str) -> bool:
    root = folder / dit
    return (root / "model.safetensors").is_file() or (root / "model.safetensors.index.json").is_file()


def _q4_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (Q4_DIT, Q4_ENCODER, Q4_VAE, Q4_LM))


def music_program_ready(model_id: str) -> bool:
    """Q4's runner arrives with that model. The others need the Python package."""
    if ace_kind(model_id) == "gguf":
        return True
    return ace_step_tool_ready()


def ace_step_tool_ready() -> bool:
    """True when the music interpreter has the ACE-Step package."""
    python = music_python()
    return python.is_file() and _acestep_package(python).is_file() and ace_script().is_file()


def weights_dir() -> Path | None:
    try:
        choice = runtime_models.active("music")
    except KeyError:
        return None
    for item in choice.files:
        if item.filename == "config.json":
            return item.path.parent
    if not choice.files:
        return None
    return choice.files[0].path.parent


def _previous_file(session: dict, scene_index: int) -> Path | None:
    if scene_index <= 0:
        return None
    from neuralcomic import session_store

    earlier = session["scenes"][scene_index - 1]
    panel = (earlier.get("panels") or [{}])[0]
    relative = str(panel.get("music") or "").replace("\\", "/")
    if not relative or relative.startswith("/") or ".." in relative.split("/"):
        return None
    path = session_store.directory(session["id"]) / relative
    if audio_ready(path):
        return path
    return None


def _remember_theme(session: dict, scene: dict, kind: str) -> None:
    if kind != "fresh":
        return
    theme = str(scene.get("music_theme") or "").strip()
    if not theme:
        return
    bible = session.get("bible")
    if isinstance(bible, dict):
        bible["music_theme"] = theme


def cue_loads_model(session: dict, scene_index: int) -> bool:
    """True when this scene asks the music model to write, rather than copy a loop."""
    vary_held_music(session, scene_index)
    previous = _previous_file(session, scene_index)
    scene = session["scenes"][scene_index]
    return plan_take(str(scene.get("music") or "hold"), previous is not None) != "copy"


def prepare_cue(session: dict, scene_index: int, output: Path) -> None:
    """Write the loop this scene should hand to the player."""
    vary_held_music(session, scene_index)
    scene = session["scenes"][scene_index]
    previous = _previous_file(session, scene_index)
    kind = plan_take(str(scene.get("music") or "hold"), previous is not None)
    output.parent.mkdir(parents=True, exist_ok=True)
    if kind == "copy" and previous is not None:
        if previous.resolve() != output.resolve():
            shutil.copyfile(previous, output)
        return
    bible = session.get("bible") if isinstance(session.get("bible"), dict) else {}
    locked = str(bible.get("music_style") or "").strip()
    theme = locked or str(scene.get("music_theme") or bible.get("music_theme") or "")
    if not locked:
        _remember_theme(session, scene, kind)
    bpm = game_bpm(session)
    caption = underscore_caption(
        theme,
        str(scene.get("cue") or ""),
        bpm=bpm,
        continues=str(scene.get("music") or "") == "lean",
    )
    raw = output.with_name(output.name + ".take.wav")
    raw.unlink(missing_ok=True)
    reference = previous if kind == "cover" else None
    try:
        generate_take(caption, raw, bpm, reference=reference)
        if not audio_ready(raw):
            raise RuntimeError("ACE-Step wrote no audio")
        loop_wav(raw, output, bpm)
        if not take_is_audible(output):
            output.unlink(missing_ok=True)
            raise RuntimeError("The music came out silent.")
    finally:
        raw.unlink(missing_ok=True)


def _cpp_device(placement: str) -> str:
    """The published runner is built for CUDA 13. This game's card uses Vulkan."""
    if placement in {"gpu", "hybrid"}:
        return "Vulkan0"
    return "CPU"


def _generate_gguf(
    caption: str,
    output: Path,
    bpm: int,
    folder: Path,
    placement: str,
    seed: int | None = None,
) -> None:
    folder = folder.resolve()
    if not _q4_ready(folder):
        raise RuntimeError("ACE-Step is not on this PC.")
    runner = ensure_ace_cpp().resolve()
    device = _cpp_device(placement)
    env = os.environ.copy()
    cuda = config.VENDOR / "llama"
    env["PATH"] = str(runner) + os.pathsep + str(cuda) + os.pathsep + env.get("PATH", "")
    body = gguf_request(caption, GENERATE_SECONDS, bpm, seed)
    watch = timings.ReadyWatch("weights ready")

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return proc.run(
                args,
                timeout=900,
                cwd=str(folder),
                env=env,
                on_output=watch.on_output,
                survive_catchup=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("the music took too long") from exc

    with tempfile.TemporaryDirectory(prefix="neuralcomic-music-") as temp:
        request = Path(temp) / "take.json"
        request.write_text(json.dumps(body), encoding="utf-8")
        shared = ["--models", str(folder), "--request", str(request), "--device", device, "--no-fa"]
        planned = _run([str(runner / "ace-lm.exe"), *shared])
        planned_request = Path(temp) / "take0.json"
        if proc.cancelled() or planned.returncode != 0 or not planned_request.is_file():
            tail = (planned.stderr or planned.stdout or "")[-1500:]
            if proc.cancelled():
                raise RuntimeError("cancelled")
            raise RuntimeError(tail.strip() or "ACE-Step wrote no plan")
        rendered = _run([str(runner / "ace-synth.exe"), "--models", str(folder), "--request", str(planned_request), "--device", device, "--no-fa"])
        written = Path(temp) / "take00.wav"
        if proc.cancelled() or rendered.returncode != 0 or not audio_ready(written):
            tail = (rendered.stderr or rendered.stdout or "")[-1500:]
            if proc.cancelled():
                raise RuntimeError("cancelled")
            raise RuntimeError(tail.strip() or "ACE-Step wrote no audio")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(written, output)
    watch.finish("music", "ace-step-q4", placement)


def generate_take(
    caption: str,
    output: Path,
    bpm: int,
    seed: int | None = None,
    reference: Path | None = None,
) -> None:
    """One ACE-Step take. A reference recording is covered at this game's tempo."""
    from neuralcomic import residency

    residency.acquire("music", already_up=False)
    folder = weights_dir()
    device = "cpu"
    placement = "cpu"
    try:
        placement = runtime_models.active_device("music")
        if placement in {"gpu", "hybrid"}:
            device = "cuda"
    except KeyError:
        device = "cuda"
        placement = "gpu"
    try:
        model_id = runtime_models.active("music").id
    except KeyError:
        model_id = "ace-step"
    if ace_kind(model_id) == "gguf":
        if folder is None:
            raise RuntimeError("ACE-Step is not on this PC.")
        with residency.using("music"):
            # The Q4 runner writes from the words and the tempo. The player
            # still lines that loop up with the one already playing.
            _generate_gguf(caption, output, bpm, folder, placement, seed)
        return
    python = music_python()
    script = ace_script()
    if not python.is_file() or not script.is_file() or not ace_step_tool_ready():
        raise RuntimeError("ACE-Step is not installed.")
    dit = ace_dit(model_id)
    if folder is None or not _dit_ready(folder, dit):
        raise RuntimeError("ACE-Step is not on this PC.")
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        str(python),
        str(script),
        "--weights",
        str(folder),
        "--config",
        dit,
        "--device",
        device,
        "--placement",
        placement,
        "--caption",
        caption,
        "--output",
        str(output),
        "--seconds",
        str(GENERATE_SECONDS),
        "--bpm",
        str(bpm),
    ]
    if reference is not None and reference.is_file():
        args.extend(
            [
                "--reference",
                str(reference),
                "--cover-strength",
                str(COVER_STRUCTURE),
                "--cover-noise",
                str(COVER_MELODY),
            ]
        )
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    watch = timings.ReadyWatch("weights ready")
    try:
        with residency.using("music"):
            completed = proc.run(
                args,
                timeout=900,
                cwd=str(folder),
                on_output=watch.on_output,
                survive_catchup=True,
            )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("the music took too long") from exc
    if proc.cancelled() or completed.returncode != 0 or not audio_ready(output):
        tail = (completed.stderr or completed.stdout or "")[-1500:]
        if proc.cancelled():
            raise RuntimeError("cancelled")
        raise RuntimeError(tail.strip() or "ACE-Step wrote no audio")
    watch.finish("music", model_id, placement)
