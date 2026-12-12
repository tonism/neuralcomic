"""Paths and knobs for the bundled, offline stack.

Text:    llama.cpp + Qwen4-35B-A3B (GSQ IQ2_S, draft head, n-gram table on disk, Apache-2.0)
Images:  stable-diffusion.cpp. Steps and guidance come from models.json. An image model that omits them uses 4 steps and guidance 1. reuse false ignores a previous page and draws a new one.
Voice:   eSpeak NG is the instant voice (en-us+m7). sherpa-onnx + Supertonic 3, speaker M5, is the fast neural voice (OpenRAIL-M weights).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from neuralcomic.models import ModelLibrary


def _root() -> Path:
    override = os.environ.get("NEURALCOMIC_ROOT")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def _static() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS")) / "neuralcomic" / "static"
    return Path(__file__).resolve().parent / "static"


def icon_path() -> Path:
    name = Path("neuralcomic") / "assets" / "neuralcomic.ico"
    if getattr(sys, "frozen", False):
        bundled = Path(getattr(sys, "_MEIPASS")) / name
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parent / "assets" / "neuralcomic.ico"


ROOT = _root()
VENDOR = ROOT / "vendor"
SAVES = ROOT / "saves"
STATIC = _static()


def _models_template() -> Path:
    if getattr(sys, "frozen", False):
        bundled = Path(getattr(sys, "_MEIPASS")) / "models.json"
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parents[1] / "models.json"


library = ModelLibrary(ROOT, _models_template())

HOST = "127.0.0.1"
PORT = 7860
LLM_HOST = "127.0.0.1"
LLM_PORT = 8091
SD_HOST = "127.0.0.1"
SD_PORT = 8092

# Comic frame. Multiples of 64, landscape, one page at a time.
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 768
IMAGE_STEPS = 4
IMAGE_CFG = 1.0

# Supertonic 3. voice.bin is sorted F1–F5 then M1–M5, so 9 is M5.
# Eight steps is the setting the sherpa help uses. This sherpa build is CPU only.
# Speed is sherpa's --speed. Larger is faster, and 1.0 is the default pace.
# The pause is silence Chatterbox writes between sentences.
SUPERTONIC_SID = 9
SUPERTONIC_STEPS = 8
SUPERTONIC_SPEED = 1.1
ESPEAK_VOICE = "en-us+m7"
SUPERTONIC_FILES = (
    "duration_predictor.int8.onnx",
    "text_encoder.int8.onnx",
    "vector_estimator.int8.onnx",
    "vocoder.int8.onnx",
    "tts.json",
    "unicode_indexer.bin",
    "voice.bin",
)
NARRATOR_SID = 17
NARRATOR_LENGTH_SCALE = 1.0
NARRATOR_PAUSE_MS = 420

# The last four scenes stay quoted in full. Once four more have slid out of
# that window, those four are folded into story_so_far in one pass while the
# player is choosing. The pauses in between do not summarize. A game therefore
# carries four to seven full scenes, plus the summary of anything older.
KEEP_VERBATIM = 4
FOLD_BATCH = 4

# Written to story.json beside the game. A number the player already set is
# left alone; a knob added later is filled in the next time the game starts.
STORY_DEFAULTS: dict[str, object] = {
    "_comment": (
        "Knobs for the story model. The game fills in any new knob when it starts "
        "and leaves numbers you changed alone. prose_overlap is how much of the "
        "previous scene's wording the next scene may reuse, from 0 to 1. "
        "1 turns that check off. bible_overlap is how much of the opening prose "
        "must come from the bible it just wrote, from 0 to 1. 0 turns that check off. "
        "Later scenes do not use it. presence_penalty applies to a new scene and the "
        "opening, and nudges the model away from words it just used. "
        "opening_temperature is how random the first scene is, from 0 to 2. "
        "scene_temperature is the same knob for each scene after that. "
        "A model can set its own temperature, and that replaces both. "
        "state_aggregate is the aggregation hint, a whole number from 0 to 200. "
        "Once the world state has more lines than this, the next scene is asked to "
        "merge and retire facts. 0 asks whenever a line is already there. "
        "state_max is the most lines the sidebar keeps, from 0 to 200. "
        "Older lines drop off past that. 0 keeps none."
    ),
    "prose_overlap": 0.5,
    "bible_overlap": 0.25,
    "presence_penalty": 0.3,
    "opening_temperature": 0.9,
    "scene_temperature": 0.8,
    "state_aggregate": 10,
    "state_max": 24,
}

MIN_BYTES = {
    "tts_model": 10_000_000,
    "llama_exe": 1024,
    "sd_exe": 100_000,
    "tts_exe": 500_000,
}


def _first(root: Path, name: str) -> Path | None:
    if not root.exists():
        return None
    hits = sorted(root.glob(f"**/{name}"))
    return hits[0] if hits else None


def llama_exe() -> Path | None:
    return _first(VENDOR / "llama", "llama-server.exe")


def sd_exe() -> Path | None:
    return _first(VENDOR / "sd", "sd-cli.exe") or _first(VENDOR / "sd", "sd.exe")


def sd_server_exe() -> Path | None:
    return _first(VENDOR / "sd", "sd-server.exe")


def tts_exe() -> Path | None:
    return _first(VENDOR / "tts", "sherpa-onnx-offline-tts.exe")


def kokoro_dir() -> Path | None:
    try:
        folder = library.path("voice")
    except (KeyError, ValueError):
        folder = None
    if folder is not None and (folder / "model.int8.onnx").is_file():
        return folder
    model = _first(VENDOR / "tts", "model.int8.onnx")
    return model.parent if model else None


def espeak_dir() -> Path | None:
    folder = VENDOR / "tts" / "espeak-ng"
    if (folder / "espeak-ng.exe").is_file() and (folder / "espeak-ng-data" / "phontab").is_file():
        return folder
    return None


def supertonic_dir() -> Path | None:
    try:
        folder = library.path("voice")
    except (KeyError, ValueError):
        folder = None
    if folder is not None and (folder / "voice.bin").is_file():
        return folder
    voice = _first(VENDOR / "tts", "voice.bin")
    return voice.parent if voice else None


def _default_paths(role: str) -> list[Path]:
    return library.default(role).paths


def llm_model() -> Path:
    return _default_paths("text")[0]


def diffusion_model() -> Path:
    return _default_paths("image")[0]


def vae_model() -> Path:
    return _default_paths("image")[1]


def image_llm_model() -> Path:
    return _default_paths("image")[2]


# The menu. Written to models.json beside the game. A model the player added
# stays. These seats are replaced on startup, so the file and the note stay
# the ones in this list.
MODEL_CATALOG: list[dict[str, object]] = [
    {
        "source": "hf",
        "target": "ibm-granite/granite-4.1-3b-GGUF@ab4701481089b58a082ef63cc1cee738887293ff/granite-4.1-3b-Q3_K_M.gguf",
        "comment": "Fast, one plain continuous scene",
        "ngram": True,
        "line": "This is the next moment, not the same one.",
    },
    {
        "source": "hf",
        "target": "bartowski/Mistral-7B-Instruct-v0.3-GGUF@61fd4167fff3ab01ee1cfe0da183fa27a944db48/Mistral-7B-Instruct-v0.3-Q2_K.gguf",
        "comment": "Plain scenes in a continuous world",
        "ngram": True,
        "line": "One thing was left behind.",
    },
    {
        "source": "hf",
        "target": "techwithsergiu/Qwen3.5-text-9B-GGUF@dc190e4e53f03402f514751975e0c26c7f1fe5db/Qwen3.5-text-9B-Q4_K_M.gguf",
        "comment": "Slow, populated scenes in a solid world",
        "line": "Use the backstory. Change one fact. Keep the rest.",
    },
    {
        "source": "hf",
        "target": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "ple": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@5ad37d0645bfce69cab202c1077fad1243e25bed/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "comment": "Quick, tight scenes in a kept world",
        "line": "Use the backstory. Show the wear.",
        "draft": 2,
    },
    {
        "source": "hf",
        "target": "WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K@88dcc6abfaa73cb0277eb717109dc5d96aafb830/Anima-base-v1.0-Turbo-AIO-Q4_K.gguf",
        "name": "Anima AIO",
        "comment": "Fast, simple repeated panels",
        "steps": 8,
        "cfg": 1,
        "reuse": False,
    },
    {
        "source": "hf",
        "target": "Abiray/Anima-turbo-v1.0-GGUF@f54210b8c663552518b2caf01b8132a765e86628/anima-turbo-v1.0-Q4_K_M.gguf",
        "comment": "Fast, drawn pages",
        "steps": 8,
        "cfg": 1,
        "reuse": False,
    },
    {
        "source": "hf",
        "target": "leejet/Z-Image-Turbo-GGUF@c61c0e422dc8b541b7548cf33a4ef8302b0f8085/z_image_turbo-Q4_K.gguf",
        "comment": "Sharp, detailed pages",
        "steps": 8,
        "cfg": 1,
        "reuse": False,
    },
    {
        "source": "hf",
        "target": "DogukanUrker/Qwen-Image-2.1-Turbo-GGUF@fdfe07bb0a774b8071c0e61bcc0cb296a6f2a8ea/qwen-image-2.1-turbo-Q6_K.gguf",
        "comment": "Slow, rich painted pages",
        "steps": 8,
        "cfg": 1,
        "reuse": False,
    },
    {"source": "none", "target": "image"},
    {"source": "espeak", "target": "vendor/tts/espeak-ng", "comment": "Instant, and robotic"},
    {"source": "supertonic", "target": "vendor/tts/supertonic", "comment": "Fast, with the occasional wrong emphasis"},
    {
        "source": "hf",
        "target": "ResembleAI/chatterbox-turbo@749d1c1a46eb10492095d68fbcf55691ccf137cd",
        "comment": "Slow, natural, and even",
    },
    {
        "source": "hf",
        "target": "openbmb/VoxCPM2@7936080b41163874f38610f46f438e2c0757f9fd",
        "name": "VoxCPM2",
        "comment": "Very slow, follows the narration style",
    },
    {"source": "none", "target": "voice"},
    {
        "source": "hf",
        "target": "Serveurperso/ACE-Step-1.5-GGUF@666ac70204440867d8c01ba4b119cc79c95b370a",
        "name": "ACE-Step 1.5 Q4",
        "comment": "Fast, sparse music loops",
    },
    {
        "source": "hf",
        "target": "ACE-Step/Ace-Step1.5@19671f406d603126926c1b7e2adc169acbcade22",
        "name": "ACE-Step 1.5",
        "comment": "Melodic music loops",
    },
    {
        "source": "hf",
        "target": "ACE-Step/acestep-v15-xl-turbo@d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee",
        "name": "ACE-Step 1.5 XL",
        "comment": "Slow, rich music loops",
    },
    {"source": "none", "target": "music"},
]


def ensure_models_file() -> None:
    library.sync_shipped(MODEL_CATALOG)


def tools_path() -> Path:
    return ROOT / "tools.json"


def ensure_tools_file() -> None:
    """Write tools.json beside the game when it is not already there.

    A pin the player changed stays. An official llama.cpp pin older than the
    one this copy ships is rewritten, because that older build cannot load
    the story models. The next launch reads that file and downloads from it.
    """
    write_if_missing(tools_path(), _bundled("tools.json"))
    bring_llama_forward(tools_path())


def _official_llama_build(url: object) -> int | None:
    """The release number in an official llama.cpp link, if this is one."""
    marker = "https://github.com/ggml-org/llama.cpp/releases/download/b"
    if not isinstance(url, str) or not url.startswith(marker):
        return None
    digits = []
    for char in url[len(marker) :]:
        if not char.isdigit():
            if char != "/" or not digits:
                return None
            break
        digits.append(char)
    if not digits:
        return None
    return int("".join(digits))


def bring_llama_forward(path: Path) -> None:
    """Replace an official llama.cpp pin that is older than the one this copy ships.

    A link that does not point at those releases stays, and so does a newer
    official build. Every other pin in the file stays.
    """
    bundled = _bundled("tools.json")
    if not path.is_file() or not bundled.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        fresh = json.loads(bundled.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict) or not isinstance(fresh, dict):
        return
    current = data.get("llama")
    shipped = fresh.get("llama")
    if isinstance(current, str):
        current = [current]
    if not isinstance(current, list) or not isinstance(shipped, list) or not shipped:
        return
    if current == shipped:
        return
    have = [_official_llama_build(item) for item in current]
    need = [_official_llama_build(item) for item in shipped]
    if not have or any(item is None for item in have) or any(item is None for item in need):
        return
    if max(item for item in have if item is not None) >= max(item for item in need if item is not None):
        return
    data["llama"] = list(shipped)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _http_url(value: object) -> bool:
    return isinstance(value, str) and value.startswith(("https://", "http://")) and " " not in value


def _link_list(value: object, name: str) -> list[str]:
    """One link, or a list of them. A second zip is how llama and the page tool ship their runtime."""
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not items or not all(_http_url(item) for item in items):
        raise ValueError(f"tools.json {name} needs a link")
    return [str(item) for item in items]


def load_tools(path: Path | None = None) -> dict:
    """The links in tools.json.

    The file beside the game wins. The built-in copy is only the one written
    out when that file is missing.
    """
    dest = tools_path() if path is None else path
    if not dest.is_file():
        raise ValueError("tools.json is missing and there is no built-in copy")
    try:
        data = json.loads(dest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"tools.json could not be read ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError("tools.json is not an object")
    pins = {}
    for key in ("llama", "sd", "sherpa", "supertonic", "espeak"):
        pins[key] = _link_list(data.get(key), key)
    pins["chatterbox"] = _program_pin(data, "chatterbox")
    pins["music"] = _program_pin(data, "music")
    runner = data["music"].get("runner") if isinstance(data.get("music"), dict) else None
    if not _http_url(runner):
        raise ValueError("tools.json music needs a runner link")
    if not _http_url(pins["music"]["package"]):
        raise ValueError("tools.json music package should be a download link")
    pins["music"]["runner"] = str(runner).rstrip("/") + "/"
    return pins


def _program_pin(data: dict, name: str) -> dict:
    """A separate Python named in tools.json: package, interpreter, torch build."""
    block = data.get(name)
    if not isinstance(block, dict):
        raise ValueError(f"tools.json {name} needs a package, a python link, and a torch build")
    package = block.get("package")
    python = block.get("python")
    index = block.get("torch_index")
    torch = block.get("torch")
    if not isinstance(package, str) or not package.strip():
        raise ValueError(f"tools.json {name} needs a package")
    if not _http_url(python):
        raise ValueError(f"tools.json {name} needs a python link")
    if not _http_url(index):
        raise ValueError(f"tools.json {name} needs a torch link")
    if not isinstance(torch, list) or not torch or not all(isinstance(item, str) and item.strip() for item in torch):
        raise ValueError(f"tools.json {name} needs a torch build")
    return {
        "package": package.strip(),
        "python": str(python),
        "torch_index": str(index),
        "torch": [item.strip() for item in torch],
    }


def load_tools_from(root: Path) -> dict:
    """Pins for one game folder, or the copy beside this install when that folder has none."""
    local = root / "tools.json"
    if local.is_file():
        return load_tools(local)
    bundled = _bundled("tools.json")
    if bundled.is_file():
        return load_tools(bundled)
    return load_tools()


def _bundled(name: str) -> Path:
    if getattr(sys, "frozen", False):
        bundled = Path(getattr(sys, "_MEIPASS")) / name
        if bundled.is_file():
            return bundled
    return Path(__file__).resolve().parents[1] / name


def write_if_missing(dest: Path, source: Path) -> None:
    """Copy source to dest when dest is not already there."""
    if dest.is_file() or not source.is_file():
        return
    try:
        if source.resolve() == dest.resolve():
            return
    except OSError:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    logging.getLogger("neuralcomic").info("wrote %s", dest)


def story_path() -> Path:
    return ROOT / "story.json"


def _story_data(path: Path) -> dict | None:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logging.getLogger("neuralcomic").warning("story.json could not be read (%s); using the built-in knobs", exc)
        return None
    if not isinstance(loaded, dict):
        logging.getLogger("neuralcomic").warning("story.json is not an object; using the built-in knobs")
        return None
    return loaded


def ensure_story_file(path: Path | None = None) -> None:
    """Write story.json if it is missing, and add any knob it does not have yet."""
    dest = story_path() if path is None else path
    loaded = _story_data(dest)
    if loaded is None:
        return
    missing = [key for key in STORY_DEFAULTS if key not in loaded]
    if dest.is_file() and not missing:
        return
    ordered = {key: loaded.get(key, STORY_DEFAULTS[key]) for key in STORY_DEFAULTS}
    for key, value in loaded.items():
        if key not in ordered:
            ordered[key] = value
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    logging.getLogger("neuralcomic").info("wrote %s", dest)


def _story_float(loaded: dict, key: str, low: float, high: float) -> float:
    default = float(STORY_DEFAULTS[key])
    try:
        value = float(loaded.get(key, default))
    except (TypeError, ValueError):
        return default
    return min(high, max(low, value))


def _story_int(loaded: dict, key: str, low: int, high: int) -> int:
    default = int(STORY_DEFAULTS[key])
    try:
        value = int(loaded.get(key, default))
    except (TypeError, ValueError):
        return default
    return min(high, max(low, value))


def story_knobs(path: Path | None = None) -> dict[str, float | int]:
    """The story knobs in story.json, or the built-in numbers when the file cannot be read."""
    dest = story_path() if path is None else path
    loaded = _story_data(dest)
    if loaded is None:
        loaded = {}
    return {
        "prose_overlap": _story_float(loaded, "prose_overlap", 0.0, 1.0),
        "bible_overlap": _story_float(loaded, "bible_overlap", 0.0, 1.0),
        "presence_penalty": _story_float(loaded, "presence_penalty", 0.0, 2.0),
        "opening_temperature": _story_float(loaded, "opening_temperature", 0.0, 2.0),
        "scene_temperature": _story_float(loaded, "scene_temperature", 0.0, 2.0),
        "state_aggregate": _story_int(loaded, "state_aggregate", 0, 200),
        "state_max": _story_int(loaded, "state_max", 0, 200),
    }


def ensure_folder_files() -> None:
    """Write the conf files beside the exe before any download starts.

    tools.json is written only when it is missing, so a pin edited later is
    what the download uses. models.json and story.json follow their own rules.
    """
    ensure_tools_file()
    ensure_models_file()
    ensure_story_file()
    for name in ("PLAYER.txt", "THIRD_PARTY_NOTICES.txt"):
        source = _bundled(name)
        dest = ROOT / name
        if dest.is_file():
            continue
        if not source.is_file():
            logging.getLogger("neuralcomic").error("%s is missing and there is no built-in copy to write", name)
            continue
        write_if_missing(dest, source)


def start_model_fetch(on_ready=None) -> None:
    """Models are downloaded from the menu. This only opens the way for themes."""
    if on_ready is None:
        return

    def run() -> None:
        try:
            on_ready()
        except Exception:
            logging.getLogger("neuralcomic.models").exception("startup step failed")

    threading.Thread(target=run, name="neuralcomic-ready", daemon=True).start()


def model_fetch_status() -> dict:
    return library.status()


def _big_enough(path: Path | None, minimum: int) -> bool:
    return path is not None and path.is_file() and path.stat().st_size >= minimum


def missing_assets() -> list[str]:
    from neuralcomic import runtime_models

    missing = []
    for role, title in (("text", "story model"), ("image", "art model"), ("voice", "voice"), ("music", "music")):
        try:
            option = runtime_models.active(role)
        except KeyError:
            missing.append(title)
            continue
        if not option.present:
            missing.append(f"{title} ({option.name})")
        elif runtime_models.program_missing(option):
            missing.append("Chatterbox voice tool" if option.engine == "chatterbox" else "music program")
    checks = [
        ("llama-server.exe", llama_exe(), MIN_BYTES["llama_exe"]),
    ]
    try:
        voice = runtime_models.active("voice")
    except KeyError:
        voice = None
    try:
        image = runtime_models.active("image")
    except KeyError:
        image = None
    if image is not None and image.engine != "none":
        checks.append(("sd-cli.exe", sd_exe(), MIN_BYTES["sd_exe"]))
    if voice is not None and voice.engine == "espeak":
        folder = espeak_dir() or Path()
        checks.append(("eSpeak NG", folder / "espeak-ng.exe", 10_000))
        checks.append(("eSpeak NG data", folder / "espeak-ng-data" / "phontab", 1_000))
    if voice is not None and voice.engine == "supertonic":
        checks.append(("narration model (Supertonic)", (supertonic_dir() or Path()) / "text_encoder.int8.onnx", MIN_BYTES["tts_model"]))
        checks.append(("sherpa-onnx-offline-tts.exe", tts_exe(), MIN_BYTES["tts_exe"]))
    for label, path, minimum in checks:
        if not _big_enough(path, minimum):
            missing.append(label)
    if voice is not None and voice.engine == "supertonic":
        folder = supertonic_dir()
        if folder is not None:
            for name in SUPERTONIC_FILES:
                if not (folder / name).is_file():
                    missing.append(f"Supertonic file {name}")
    return missing


def configure_logging() -> None:
    path = ROOT / "neuralcomic.log"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root.handlers.clear()
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    file.setFormatter(formatter)
    root.addHandler(stream)
    root.addHandler(file)


def webview2_version_ok(value: str | None) -> bool:
    text = (value or "").strip()
    return bool(text) and text != "0.0.0.0"


def _hidden_run(args: list[str]) -> subprocess.CompletedProcess[str] | None:
    kwargs: dict = {"capture_output": True, "text": True, "timeout": 5, "check": False}
    if os.name == "nt":
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = subprocess.SW_HIDE
        kwargs["startupinfo"] = info
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.run(args, **kwargs)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _nvidia_ok() -> bool:
    commands = [["nvidia-smi", "-L"]]
    if os.name == "nt":
        commands.append([r"C:\Windows\System32\nvidia-smi.exe", "-L"])
    for command in commands:
        completed = _hidden_run(command)
        if completed is not None and completed.returncode == 0 and "GPU" in (completed.stdout or ""):
            return True
    return False


def _webview2_ok() -> bool:
    if os.name != "nt":
        return True
    import winreg

    guid = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    roots = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\EdgeUpdate\Clients"),
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\EdgeUpdate\Clients"),
    ]
    for hive, root in roots:
        try:
            with winreg.OpenKey(hive, root + "\\" + guid) as key:
                value, _ = winreg.QueryValueEx(key, "pv")
        except OSError:
            continue
        if webview2_version_ok(str(value)):
            return True
    return False


_MACHINE: list[str] | None = None


def machine_problems() -> list[str]:
    global _MACHINE
    if _MACHINE is not None:
        return list(_MACHINE)
    found = []
    if not _nvidia_ok():
        found.append("NVIDIA driver (nvidia-smi could not see a GPU)")
    if not _webview2_ok():
        found.append("Microsoft WebView2 Runtime")
    _MACHINE = found
    return list(found)
