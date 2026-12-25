"""Which story, page, and voice the next scene uses, and where it runs.

The choices are the models.json list. The one in use is saved beside the game
and applied on the next scene. A placement is offered when the file is on disk
and the next scene has room for it.
"""

from __future__ import annotations

import contextvars
import ctypes
import json
import logging
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

from neuralcomic import config, timings
from neuralcomic.engines.proc import hidden_kwargs
from neuralcomic.json_store import write_json
from neuralcomic.models import CatalogModel, DownloadCancelled, planned_download_bytes
from neuralcomic.residency import LOW_VRAM

log = logging.getLogger("neuralcomic.runtime")
VRAM_HEADROOM = LOW_VRAM
# Menu requests and completed downloads can change different seats concurrently.
_choice_lock = threading.RLock()
# Set on the scene thread and copied into the page and narration threads.
# A change saved while that scene is running stays in the file for the next one.
_scene_pin: contextvars.ContextVar[dict | None] = contextvars.ContextVar("neuralcomic_scene", default=None)

DEVICES = ("gpu", "hybrid", "cpu")
# Page, narration, and music can open with the scene or catch up. Story cannot.
HOLDS = ("image", "voice", "music")
DEVICE_LABELS = {"gpu": "GPU", "hybrid": "MIXED", "cpu": "RAM"}
_root_override: Path | None = None


def _ram_floor() -> int:
    """The commit the loader keeps free after a model is in system memory."""
    from neuralcomic.residency import LOW_COMMIT

    return LOW_COMMIT


def describe(
    kind: str,
    weight: int,
    device: str,
    free_vram: int,
    free_ram: int,
    *,
    present: bool,
    cpu_only: bool = False,
    builtin: bool = False,
    splits: bool = True,
    peak: tuple[int, int] | None = None,
    role: str = "",
    model_id: str = "",
    total_vram: int = 0,
) -> dict:
    if device not in DEVICES:
        return {
            "ok": False,
            "fits": False,
            "supported": False,
            "reason": "Unknown placement",
            "gpu_bytes": 0,
            "ram_bytes": 0,
        }
    if not splits and device == "hybrid":
        return {
            "ok": False,
            "fits": False,
            "supported": False,
            "reason": "This runs on the GPU or in RAM",
            "gpu_bytes": 0,
            "ram_bytes": 0,
        }
    if builtin or (cpu_only and device != "cpu"):
        cpu = device == "cpu"
        return {
            "ok": cpu or not cpu_only,
            "fits": cpu or not cpu_only,
            "supported": cpu or not cpu_only,
            "reason": "" if cpu or not cpu_only else "This only runs in RAM",
            "gpu_bytes": 0,
            "ram_bytes": 0,
        }
    if weight <= 0 and peak is None and not known_working_set(role, model_id):
        # The size is not known yet, or the file is not here. That is not a
        # memory failure, so the player can still ask for the download.
        return {
            "ok": False,
            "fits": True,
            "supported": True,
            "reason": "Not on this PC",
            "gpu_bytes": 0,
            "ram_bytes": 0,
        }
    from neuralcomic import residency

    verdict = residency.judge(
        weight,
        device,
        free_ram,
        free_vram,
        total_vram,
        peak,
        role=role,
        model_id=model_id,
    )
    fits = verdict["fits"]
    reason = verdict["reason"]
    if fits and not present:
        reason = "Not on this PC"
    return {
        "ok": fits and present,
        "fits": fits,
        "supported": True,
        "reason": reason,
        "gpu_bytes": verdict["gpu_bytes"],
        "ram_bytes": verdict["ram_bytes"],
    }


def known_working_set(role: str, model_id: str) -> int:
    from neuralcomic.residency import known_working_set as shipped

    return shipped(role, model_id)


def placement(
    kind: str,
    weight: int,
    device: str,
    free_vram: int,
    free_ram: int,
    *,
    present: bool,
    cpu_only: bool = False,
    builtin: bool = False,
    splits: bool = True,
    peak: tuple[int, int] | None = None,
    role: str = "",
    model_id: str = "",
    total_vram: int = 0,
) -> tuple[bool, str]:
    item = describe(
        kind,
        weight,
        device,
        free_vram,
        free_ram,
        present=present,
        cpu_only=cpu_only,
        builtin=builtin,
        splits=splits,
        peak=peak,
        role=role,
        model_id=model_id,
        total_vram=total_vram,
    )
    return bool(item["ok"]), str(item["reason"])


def memory_split(total: int, free: int, ours: int) -> tuple[int, int, int]:
    """Ours, other programs, and free space, adding up to the whole device.

    A process can report more than the card has left, so ours is capped by
    whatever is not already free. The remainder is what other programs hold.
    """
    whole = max(0, int(total))
    open_bytes = min(max(0, int(free)), whole)
    held = min(max(0, int(ours)), whole - open_bytes)
    return held, whole - open_bytes - held, open_bytes


def _gb(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.1f} GB"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.0f} MB"
    return f"{count} B"


def _box_gb(count: int) -> str:
    """Capacity as sold. A 6 GiB card and 32 GiB of memory read 6 GB and 32 GB."""
    if count <= 0:
        return "—"
    return f"{round(count / (1024**3))} GB"


def _catalog() -> list[CatalogModel]:
    return config.library.catalog()


class _ModelRead:
    """One poll or scheduling decision, never a cache across requests."""

    @cached_property
    def catalog(self) -> list[CatalogModel]:
        return _catalog()

    @cached_property
    def by_role(self) -> dict[str, dict[str, CatalogModel]]:
        indexed: dict[str, dict[str, CatalogModel]] = {}
        for option in self.catalog:
            indexed.setdefault(option.role, {})[option.id] = option
        return indexed

    @cached_property
    def chosen(self) -> dict[str, dict]:
        return _decode_choices(_read_raw())


_reading: contextvars.ContextVar[_ModelRead | None] = contextvars.ContextVar("model_read", default=None)


@contextmanager
def model_read():
    """Resolve nested lookups against the same catalog and saved choices.

    A scene pin still takes precedence. End the scope before writing choices
    or starting an engine, so the next operation sees any intervening edit.
    """
    current = _reading.get()
    if current is not None:
        yield current
        return
    current = _ModelRead()
    token = _reading.set(current)
    try:
        yield current
    finally:
        _reading.reset(token)


def _cpu_only_model(model: dict) -> bool:
    """True when this model cannot use the graphics card."""
    if model.get("cpu_only"):
        return True
    devices = {item["id"]: item for item in model.get("devices") or []}
    gpu = devices.get("gpu")
    hybrid = devices.get("hybrid")
    if not gpu or not hybrid:
        return False
    return gpu.get("supported") is False and hybrid.get("supported") is False


def _uses_card(model: dict) -> bool:
    """True when a fitting placement actually keeps weights on the card."""
    if _cpu_only_model(model):
        return False
    devices = {item["id"]: item for item in model.get("devices") or []}
    for key in ("gpu", "hybrid"):
        item = devices.get(key)
        if item and item.get("fits") and item.get("supported", True) and int(item.get("gpu_bytes") or 0) > 0:
            return True
    return False


def recommendations(models: list[dict]) -> dict[str, str]:
    """One speed pick and one quality pick, and only a model that fits.

    On the graphics card, speed is the largest model that fits entirely
    there, and quality is the largest that keeps at least half of its
    weights on the card. A model that does not fit is not picked.

    When nothing fits that quality rule, quality is the largest model that
    only runs in memory and still fits there. Speed in that same case is the
    smallest of those. A card model that only fits in memory is left
    unbadged: it can be chosen, but it is not the recommendation. When the
    one card model would be both picks, the smallest memory-only model takes
    speed. A comment is only a note. None is left out.

    A seat shows both badges once any model fits. When only one of the two
    picks exists, that same model wears the other badge too. A seat whose
    models do not fit still has neither.

    If that leaves quality on a smaller file than speed, the badges swap.
    A smaller model that fits on the card keeps quality when the other
    pick only runs in memory.
    """
    card_speed = ""
    card_speed_bytes = -1
    card_quality = ""
    card_quality_bytes = -1
    only_speed = ""
    only_speed_bytes = -1
    only_quality = ""
    only_quality_bytes = -1
    for model in models:
        if model.get("builtin") or model.get("engine") == "none":
            continue
        size = int(model.get("bytes") or 0)
        devices = {item["id"]: item for item in model.get("devices") or []}
        model_id = str(model.get("id") or "")
        cpu = devices.get("cpu")
        if _cpu_only_model(model):
            if not (cpu and cpu.get("fits")):
                continue
            if not only_speed or size < only_speed_bytes:
                only_speed, only_speed_bytes = model_id, size
            if size > only_quality_bytes and size > 0:
                only_quality, only_quality_bytes = model_id, size
            continue
        if size <= 0:
            continue
        gpu = devices.get("gpu")
        hybrid = devices.get("hybrid")
        if gpu and gpu.get("fits") and int(gpu.get("gpu_bytes") or 0) >= size and size > card_speed_bytes:
            card_speed, card_speed_bytes = model_id, size
        on_card = int((hybrid or {}).get("gpu_bytes") or 0)
        if hybrid and hybrid.get("fits") and on_card * 2 >= size and size > card_quality_bytes:
            card_quality, card_quality_bytes = model_id, size
    quality = card_quality or only_quality
    speed = card_speed
    if speed and speed == quality and only_speed and only_speed != quality:
        speed = only_speed
    elif not speed:
        speed = only_speed
        if not speed:
            for model in models:
                if model.get("engine") == "espeak":
                    speed = str(model.get("id") or "")
                    break
    if speed and not quality:
        quality = speed
    elif quality and not speed:
        speed = quality
    return _swap_inverted_badges(models, speed, quality)


def _swap_inverted_badges(models: list[dict], speed: str, quality: str) -> dict[str, str]:
    """Put quality on the larger file when the first pass inverted the two.

    A smaller model that fits on the card keeps quality when the speed
    pick cannot use the card. Size is a guide, not a reason to badge a
    file that only fits in memory over one the machine can run on the card.
    """
    picks = {"speed": speed, "quality": quality}
    if not speed or not quality or speed == quality:
        return picks
    found = {str(model.get("id") or ""): model for model in models}
    speed_model = found.get(speed)
    quality_model = found.get(quality)
    if speed_model is None or quality_model is None:
        return picks
    if int(quality_model.get("bytes") or 0) >= int(speed_model.get("bytes") or 0):
        return picks
    if _uses_card(quality_model) and not _uses_card(speed_model):
        return picks
    return {"speed": quality, "quality": speed}


@model_read()
def text_running() -> bool:
    """The saved story model is already loaded in this placement."""
    from neuralcomic.engines.llm import engine as llm

    try:
        wanted = (active("text").id, active_device("text"))
    except KeyError:
        return False
    return llm.running_choice() == wanted


def _seat_ready(role: str, model_id: str) -> bool:
    """The file and its program are on this PC, so this scene can use the seat."""
    option = _by_id(role).get(model_id)
    if option is None or not option.present:
        return False
    return not program_missing(option)


@model_read()
def scene_choice() -> dict:
    """The models, placements, and packing a scene should keep for itself.

    A page, a voice, or a loop that is still downloading plays as none. The
    saved choice is left alone, so the next scene uses that model once it arrives.
    """
    chosen = _saved()

    def pack(role: str, *, optional: bool) -> dict:
        item = chosen.get(role) or {}
        model_id = str(item.get("id") or "")
        device = str(item.get("device") or "")
        if optional and not _seat_ready(role, model_id):
            model_id, device = "none", "cpu"
        packed = {"id": model_id, "device": device}
        if optional:
            packed["hold"] = item.get("hold") is not False
        return packed

    choice = {
        "text": pack("text", optional=False),
        "image": pack("image", optional=True),
        "voice": pack("voice", optional=True),
        "music": pack("music", optional=True),
        "schedule": {},
    }
    # The packing has to see these seats, including one that is still downloading.
    token = _scene_pin.set(choice)
    try:
        choice["schedule"] = current_schedule()
    finally:
        _scene_pin.reset(token)
    return choice


def pin_scene(choice: dict) -> None:
    """Keep this thread, and threads it starts, on the choice the scene opened with."""
    _scene_pin.set(choice)


def clear_scene_pin() -> None:
    _scene_pin.set(None)


def _pinned() -> dict | None:
    return _scene_pin.get()


def scene_schedule() -> dict:
    """The packing this scene opened with, or the packing of the saved choice."""
    pinned = _pinned()
    if pinned is not None and isinstance(pinned.get("schedule"), dict):
        return pinned["schedule"]
    return current_schedule()


def suggested_setup(roles: list[dict], memory: dict) -> dict:
    """One story, one art model, one voice, one music model, and a place for each.

    Story, art, and music prefer the quality pick, then the speed pick. Voice
    prefers Supertonic. A seat with neither pick takes the smallest model whose
    whole file fits in system RAM, or None when even that does not. A place is
    the fastest one that fits: the graphics card, then the card and memory
    together, then memory only. What stays loaded is decided later, from those
    places.
    """
    picks: dict[str, dict[str, str]] = {}
    for role in roles:
        model = _suggest_model(role)
        picks[role["id"]] = {
            "id": str(model["id"]) if model else "",
            "device": _suggest_device(model) if model else "",
        }
    return {
        "text": picks.get("text") or {"id": "", "device": ""},
        "image": picks.get("image") or {"id": "", "device": ""},
        "voice": picks.get("voice") or {"id": "", "device": ""},
        "music": picks.get("music") or {"id": "", "device": ""},
    }


def _suggest_model(role: dict) -> dict | None:
    models = role.get("models") or []
    by_id = {str(model.get("id") or ""): model for model in models}
    if role.get("id") == "voice" and "supertonic" in by_id:
        return by_id["supertonic"]
    picks = recommendations(models)
    for key in ("quality", "speed"):
        found = by_id.get(picks.get(key) or "")
        if found:
            return found
    smallest = _smallest_in_memory(models)
    if smallest:
        return smallest
    for model in models:
        if model.get("engine") == "none":
            return model
    return None


def _smallest_in_memory(models: list[dict]) -> dict | None:
    """The smallest real file, when that whole file fits in system RAM."""
    ranked = []
    for model in models:
        if model.get("builtin") or model.get("engine") == "none":
            continue
        size = int(model.get("bytes") or 0)
        if size <= 0:
            continue
        ranked.append((size, str(model.get("id") or ""), model))
    if not ranked:
        return None
    _size, _model_id, model = min(ranked)
    devices = {str(item.get("id") or ""): item for item in model.get("devices") or []}
    cpu = devices.get("cpu")
    if cpu and cpu.get("supported", True) and cpu.get("fits"):
        return model
    return None


def _suggest_device(model: dict) -> str:
    devices = {str(item.get("id") or ""): item for item in model.get("devices") or []}
    for key in ("gpu", "hybrid", "cpu"):
        item = devices.get(key)
        if item and item.get("supported", True) and item.get("fits"):
            return key
    for key in ("cpu", "hybrid", "gpu"):
        item = devices.get(key)
        if item and item.get("supported", True):
            return key
    return "cpu"


def _seat_bytes(seats: list[dict]) -> tuple[int, int]:
    gpu = sum(int(seat.get("gpu") or 0) for seat in seats)
    ram = sum(int(seat.get("ram") or 0) for seat in seats)
    return gpu, ram


def _fits(seats: list[dict], vram_room: int, ram_room: int) -> bool:
    gpu, ram = _seat_bytes(seats)
    return gpu <= vram_room and ram <= ram_room


def schedule(seats: dict[str, dict | None], *, vram_room: int, ram_room: int) -> dict:
    """Which models share a moment, and which of the resident ones stay up.

    The story is always first. The page, the voice, and a CPU loop share the
    next moment when those loads fit together. Otherwise the voice waits
    until the page has left. A GPU or MIXED loop is a later moment. A
    resident model stays into that next moment only when its bytes still fit
    beside it. Voice and music are one-shot programs, so only the story
    model and the art model can stay.
    """
    text = seats.get("text")
    image = seats.get("image")
    voice = seats.get("voice")
    music = seats.get("music")
    music_cpu = bool(music and music.get("cpu"))
    music_later = bool(music and not music.get("cpu"))
    together = [seat for seat in (image, voice, music if music_cpu else None) if seat]
    # The page and the narration share the draw only when both fit on the card
    # and in memory at once. Otherwise the narration waits for the page.
    voice_after_page = bool(image and voice) and not _fits(together, vram_room, ram_room)
    draw = [seat for seat in (image, None if voice_after_page else voice, music if music_cpu else None) if seat]
    keep_text = bool(text) and _fits([text, *draw], vram_room, ram_room)
    keep_image = bool(text and image) and _fits([text, image], vram_room, ram_room)
    text_in_score = False
    image_in_score = False
    if music_later and music:
        carried = [text] if keep_text and text else []
        if image and _fits([image, music, *carried], vram_room, ram_room):
            image_in_score = True
            text_in_score = bool(carried)
        elif image and _fits([image, music], vram_room, ram_room):
            image_in_score = True
        elif carried and _fits([text, music], vram_room, ram_room):
            text_in_score = True
    release_text_before_music = bool(keep_text and music_later and not text_in_score)
    stop_image_for_music = bool(music_later and image and not image_in_score)

    def moment(moment_id: str, label: str, included: set[str]) -> dict | None:
        chosen = [role for role in ("text", "image", "voice", "music") if role in included and seats.get(role)]
        if not chosen:
            return None
        gpu, ram = _seat_bytes([seats[role] for role in chosen])
        return {"id": moment_id, "label": label, "roles": chosen, "gpu": gpu, "ram": ram}

    moments = [
        moment("write", "While writing", {"text"} | ({"image"} if keep_image else set())),
        moment(
            "draw",
            "While drawing",
            ({"text"} if keep_text else set())
            | ({"image"} if image else set())
            | ({"voice"} if voice and not voice_after_page else set())
            | ({"music"} if music_cpu else set()),
        ),
        moment("speak", "While narrating", {"voice"} if voice_after_page else set()),
        moment(
            "score",
            "While composing",
            ({"text"} if text_in_score else set())
            | ({"image"} if image_in_score else set())
            | ({"music"} if music_later else set()),
        ),
    ]
    return {
        "keep_text": keep_text,
        "keep_image": keep_image,
        "voice_after_page": voice_after_page,
        "release_text_before_music": release_text_before_music,
        "stop_image_for_music": stop_image_for_music,
        "moments": [item for item in moments if item],
    }


def seats_from_roles(roles: list[dict]) -> dict[str, dict]:
    """Placement bytes already shown on the menu, without reading the card again."""
    found: dict[str, dict] = {}
    for role in roles:
        selected = role.get("selected") or {}
        model = next((item for item in role.get("models") or [] if item.get("id") == selected.get("id")), None)
        if not model or model.get("engine") == "none":
            continue
        device = next((item for item in model.get("devices") or [] if item.get("id") == selected.get("device")), None)
        if not device:
            continue
        found[str(role.get("id") or "")] = {
            "gpu": int(device.get("gpu_bytes") or 0),
            "ram": int(device.get("ram_bytes") or 0),
            "cpu": selected.get("device") == "cpu",
        }
    return found


@model_read()
def live_seats() -> dict[str, dict]:
    """The saved placements, as the GPU and RAM numbers on their buttons."""
    from neuralcomic import residency

    if _SAMPLE_BUDGET is not None:
        _vram, free_vram, _ram, free_ram = _SAMPLE_BUDGET
    else:
        _vram, free_vram, _ram, free_ram = budget_memory()
    card = int((residency.watch_sample() or {}).get("total_vram") or 0)
    found: dict[str, dict] = {}
    for role in ("text", "image", "voice", "music"):
        try:
            option = active(role)
            device = active_device(role)
        except KeyError:
            continue
        if option.engine == "none":
            continue
        info = describe(
            option.kind,
            option.weight,
            device,
            free_vram,
            free_ram,
            present=True,
            cpu_only=option.cpu_only,
            builtin=option.builtin,
            splits=option.splits,
            peak=residency.peak_of(role, option.id, device),
            role=role,
            model_id=option.id,
            total_vram=card,
        )
        found[role] = {
            "gpu": int(info["gpu_bytes"]),
            "ram": int(info["ram_bytes"]),
            "cpu": device == "cpu",
        }
    return found


def current_schedule() -> dict:
    """Pack the saved choice into the free memory on this PC."""
    # live_seats may collect the first reading. Use that picture, not the
    # empty one from before it was collected.
    return _pack(live_seats(), memory_picture())


def _pack(seats: dict[str, dict], picture: dict) -> dict:
    vram = picture.get("vram") or {}
    ram = picture.get("ram") or {}
    return schedule(
        seats,
        vram_room=max(0, int(vram.get("total") or 0) - int(vram.get("others") or 0)),
        ram_room=max(0, int(ram.get("total") or 0) - int(ram.get("others") or 0)),
    )


def _menu_key(engine: str, builtin: bool, weight: int, title: str) -> tuple:
    if engine == "none":
        return (0, 0, "")
    # A download whose size is still unknown sorts after the sized models.
    if weight <= 0 and not builtin:
        return (2, 0, title.casefold())
    return (1, weight, title.casefold())


def menu_order(options: list[CatalogModel]) -> list[CatalogModel]:
    """None first, then every model from the smallest file to the largest."""
    return sorted(options, key=lambda item: _menu_key(item.engine, item.builtin, item.weight, item.title))


def _by_id(role: str) -> dict[str, CatalogModel]:
    with model_read() as read:
        return read.by_role.get(role, {})


def _store() -> Path:
    return (_root_override or config.ROOT) / "runtime-models.json"


def _read_raw() -> dict:
    path = _store()
    try:
        with _choice_lock:
            raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _defaults() -> dict[str, dict]:
    """Nothing is chosen until the player picks it. Hardware only recommends."""
    return {
        "text": {"id": "", "device": ""},
        "image": {"id": "", "device": "", "hold": True},
        "voice": {"id": "", "device": "", "hold": False},
        "music": {"id": "", "device": "", "hold": False},
    }


def _saved() -> dict[str, dict]:
    with model_read() as read:
        return read.chosen


def _decode_choices(raw: dict) -> dict[str, dict]:
    chosen = _defaults()
    for role in chosen:
        item = raw.get(role)
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "")
        device = str(item.get("device") or "")
        if role == "voice" and model_id == "plain":
            model_id = "espeak"
        # Qwen 3.6's seat is now Qwen4. A save from before that still names the old id.
        if role == "text" and model_id == "qwen36-35b" and "qwen4-35b" in _by_id(role):
            model_id = "qwen4-35b"
        if model_id and (model_id not in _by_id(role) or device not in DEVICES):
            continue
        chosen[role].update(id=model_id, device=device if model_id else "")
        if role in HOLDS and "hold" in item:
            chosen[role]["hold"] = bool(item["hold"])
    # Music starts silent. An older save has no music row, and that stays quiet.
    if not chosen["music"].get("id") and "none" in _by_id("music"):
        chosen["music"] = {"id": "none", "device": "cpu", "hold": False}
    return chosen


def page_size() -> tuple[int, int]:
    """The one frame every page is drawn at."""
    return config.IMAGE_WIDTH, config.IMAGE_HEIGHT


def _write(chosen: dict) -> None:
    raw = _read_raw()
    payload = {key: value for key, value in raw.items() if key not in _defaults() and key != "stay"}
    for role in _defaults():
        if role in chosen:
            payload[role] = chosen[role]
        elif role in raw:
            payload[role] = raw[role]
    if "stay" in chosen:
        if chosen["stay"]:
            payload["stay"] = True
    elif raw.get("stay") is True:
        payload["stay"] = True
    write_json(_store(), payload, indent=2)


_QUIET: tuple[int, int] | None = None
_RAM_SCRIPT = r"""
$os = Get-CimInstance Win32_OperatingSystem
$ram = $os.FreePhysicalMemory
$total = $os.TotalVisibleMemorySize
$held = [int64]0
$ids = @()
foreach ($name in 'llama-server','sd-server','sd-cli','sd','ace-lm','ace-synth') {
  Get-Process $name -ErrorAction SilentlyContinue | ForEach-Object {
    $held += [int64]$_.WorkingSet64
    $ids += $_.Id
  }
}
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
  Where-Object { $_.CommandLine -like '*chatterbox_run.py*' -or $_.CommandLine -like '*vox_run.py*' -or $_.CommandLine -like '*ace_step_run.py*' } |
  ForEach-Object {
    $held += [int64]$_.WorkingSetSize
    $ids += $_.ProcessId
  }
$list = ($ids | ForEach-Object { [string]$_ }) -join ';'
try {
  Get-CimInstance Win32_PhysicalMemory -ErrorAction Stop | ForEach-Object {
    $speed = [int64]$_.ConfiguredClockSpeed
    if ($speed -le 0) { $speed = [int64]$_.Speed }
    $bank = (([string]$_.BankLabel) -replace '\|', '/' -replace '[\r\n]', ' ')
    $slot = (([string]$_.DeviceLocator) -replace '\|', '/' -replace '[\r\n]', ' ')
    $kind = [int64]$_.SMBIOSMemoryType
    Write-Output ("mod|{0}|{1}|{2}|{3}|{4}" -f $speed, [int64]$_.DataWidth, $bank, $slot, $kind)
  }
} catch {}
$gpu = [int64]0
$counter = Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue
if ($counter) {
  foreach ($sample in $counter.CounterSamples) {
    if ($sample.InstanceName -match 'pid_(\d+)_' -and $ids -contains [int]$Matches[1]) {
      $gpu += [int64]$sample.CookedValue
    }
  }
}
Write-Output "$ram,$held,$list,$total,$gpu"
"""


_IDLE_OTHERS: dict[str, int] = {}


def claim_ours(total: int, free: int, measured: int, tools_live: bool, kind: str) -> int:
    """Memory that belongs to this game.

    Windows often will not say which process holds the card, so a loaded
    model shows up as just more memory in use. Remember what other programs
    held while our tools were quiet, and treat anything above that as ours
    once those tools are running.
    """
    used = max(0, int(total) - max(0, int(free)))
    measured = max(0, int(measured))
    if used:
        measured = min(measured, used)
    if not tools_live:
        _IDLE_OTHERS[kind] = max(0, used - measured)
        return measured
    baseline = _IDLE_OTHERS.get(kind)
    if baseline is None:
        return measured
    others = min(int(baseline), used)
    # The per-process counter often reports less than the card actually gave
    # up while a model is loading. The drop past the quiet baseline is ours.
    return max(measured, used - others)


def tool_vram_bytes(rows: list[tuple[int, int]], pids: set[int]) -> int:
    """GPU memory our own story, page, and voice processes will give back."""
    return sum(mib * 1024 * 1024 for pid, mib in rows if pid in pids and mib > 0)


def shown_budget(
    live_vram: int,
    live_ram: int,
    quiet: tuple[int, int] | None,
    *,
    busy: bool,
) -> tuple[int, int, tuple[int, int] | None]:
    """The room the next scene can use.

    A scene that is still being made borrows the card and the memory. The
    menu keeps the last quiet reading until that work is finished.
    """
    if busy and quiet is not None:
        return quiet[0], quiet[1], quiet
    if live_vram > 0 or live_ram > 0:
        remembered = (live_vram, live_ram)
        return live_vram, live_ram, remembered
    if quiet is not None:
        return quiet[0], quiet[1], quiet
    return live_vram, live_ram, quiet


def _scene_busy() -> bool:
    from neuralcomic import pipeline

    return pipeline.turn_busy()


def _tools_live(pids: set[int]) -> bool:
    """Our own tools are up, or the story model is on its way up for the worlds."""
    if pids or _scene_busy():
        return True
    from neuralcomic import pipeline

    if pipeline.themes_busy() or pipeline.styles_busy():
        return True
    from neuralcomic.engines.llm import engine as llm

    proc = llm._proc
    return proc is not None and proc.poll() is None


def _parse_hold(text: str) -> tuple[int, int, set[int], int, int]:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    parts = lines[-1].split(",") if lines else []
    if not parts or not parts[0].strip():
        return 0, 0, set(), 0, 0
    ram = int(float(parts[0])) * 1024
    held = int(float(parts[1] or "0")) if len(parts) > 1 else 0
    pids: set[int] = set()
    pid_field = parts[2] if len(parts) > 2 else ""
    for piece in pid_field.split(";"):
        piece = piece.strip()
        if piece.isdigit():
            pids.add(int(piece))
    total = int(float(parts[3])) * 1024 if len(parts) > 3 and parts[3].strip() else 0
    gpu = int(float(parts[4])) if len(parts) > 4 and parts[4].strip() else 0
    return ram, held, pids, total, max(0, gpu)


# NVIDIA's device clock is the real memory frequency. DDR moves twice per tick,
# which is the one factor that matched this card. Windows already stores a
# module's transfer rate, so system memory does not get that factor again.
_NVIDIA_CLOCK = 36
_NVIDIA_BUS = 37
_NVIDIA_INTEGRATED = 18
_NVIDIA_CACHED: tuple[int, int, bool] | None = None
_NVIDIA_NAME = ""
_RATES = {"vram": "", "ram": ""}
_DETAILS = {"vram": "", "ram": ""}
# SMBIOS type codes Windows stores on a memory module. An unknown code stays blank.
_RAM_KINDS = {
    20: "DDR",
    21: "DDR2",
    22: "DDR2",
    24: "DDR3",
    26: "DDR4",
    27: "LPDDR",
    28: "LPDDR2",
    29: "LPDDR3",
    30: "LPDDR4",
    34: "DDR5",
    35: "LPDDR5",
}
_CHANNEL = re.compile(r"CHANNEL\s*([A-Z0-9]+)", re.IGNORECASE)
_SLOT = re.compile(r"(?:DIMM|BANK|SLOT)[\s_]*([A-H])\s*[0-9]", re.IGNORECASE)
_SOCKET = re.compile(r"(?:^|[^A-Z])(?:P|CPU|SOCKET|NODE)\s*(\d+)", re.IGNORECASE)


def _rate_label(gbps: float, low: float, high: float) -> str:
    """A reported peak, or nothing when the figure is not a plausible rate."""
    try:
        value = float(gbps)
    except (TypeError, ValueError):
        return ""
    if value != value or value < low or value > high:
        return ""
    nearest = round(value)
    if abs(value - nearest) < 0.05:
        return f"{nearest:.0f} GB/s"
    return f"{value:.1f} GB/s"


def _channel_name(bank: str, slot: str) -> str | None:
    text = f"{bank} {slot}".upper()
    found = _CHANNEL.search(text)
    if found:
        channel = found.group(1)
    else:
        found = _SLOT.search(text)
        channel = found.group(1) if found else ""
    if not channel:
        return None
    socket = _SOCKET.search(text)
    return f"{socket.group(1) if socket else ''}:{channel}"


def _parse_modules(text: str) -> list[tuple[int, int, str, str]]:
    found: list[tuple[int, int, str, str]] = []
    for line in (text or "").splitlines():
        if not line.startswith("mod|"):
            continue
        parts = line.split("|")
        if len(parts) < 5:
            continue
        try:
            speed = int(parts[1])
            width = int(parts[2])
        except ValueError:
            continue
        found.append((speed, width, parts[3], parts[4]))
    return found


def ram_rate_label(modules: list[tuple[int, int, str, str]]) -> str:
    """Peak GB/s from the configured transfer rate and one width per channel.

    A module that is present but unlabeled, or a speed or width outside the
    DDR range Windows 10 reports, hides the whole figure. Two modules on one
    channel share that channel. Narrow devices on one channel are parts of it.
    """
    channels: dict[str, list[tuple[int, int]]] = {}
    for speed, width, bank, slot in modules:
        if speed == 0 and width == 0:
            continue
        if speed < 200 or speed > 12000 or width not in (8, 16, 32, 64):
            return ""
        key = _channel_name(bank, slot)
        if key is None:
            return ""
        channels.setdefault(key, []).append((speed, width))
    if not channels:
        return ""
    total = 0.0
    for rows in channels.values():
        bits = sum(item[1] for item in rows) if all(item[1] < 64 for item in rows) else max(item[1] for item in rows)
        total += min(item[0] for item in rows) * (bits / 8) / 1000
    return _rate_label(total, 2, 4000)


def vram_rate_label(clock_khz: int, bus_bits: int) -> str:
    """Peak GB/s for a discrete NVIDIA card, or nothing when the tool looks wrong."""
    try:
        clock = int(clock_khz)
        bus = int(bus_bits)
    except (TypeError, ValueError):
        return ""
    if clock < 200_000 or clock > 10_000_000 or bus < 32 or bus > 8192 or bus % 32:
        return ""
    return _rate_label(2.0 * clock * (bus / 8) / 1_000_000, 8, 12000)


def _short_gpu_name(raw: str) -> str:
    """The card people recognise, without the vendor words around it."""
    name = " ".join((raw or "").split())
    if name.upper().startswith("NVIDIA "):
        name = name[7:]
    if name.upper().startswith("GEFORCE "):
        name = name[8:]
    if name.upper().endswith(" LAPTOP GPU"):
        name = name[:-11].rstrip() + " Laptop"
    return name.strip()


def ram_kind_label(report: str) -> str:
    """DDR5-6000 when every present module agrees on type and speed.

    A missing type, a speed outside the DDR range, or two modules that
    disagree hides the line. An empty slot does not count.
    """
    speeds: set[int] = set()
    kinds: set[str] = set()
    for line in (report or "").splitlines():
        if not line.startswith("mod|"):
            continue
        parts = line.split("|")
        if len(parts) < 6:
            continue
        try:
            speed = int(parts[1])
            code = int(parts[5])
        except ValueError:
            return ""
        if speed == 0 and code == 0:
            continue
        name = _RAM_KINDS.get(code, "")
        if not name or speed < 200 or speed > 12000:
            return ""
        speeds.add(speed)
        kinds.add(name)
    if len(speeds) != 1 or len(kinds) != 1:
        return ""
    return f"{next(iter(kinds))}-{next(iter(speeds))}"


def memory_rates(report: str, peak: tuple[int, int, bool] | None) -> tuple[str, str]:
    """System rate, then video rate. Either one is blank when it cannot be trusted.

    An integrated NVIDIA card uses system memory, so it shows that rate.
    Any other card, or a reading that fails, leaves the video rate off.
    """
    try:
        ram = ram_rate_label(_parse_modules(report))
        if not peak:
            return ram, ""
        clock, bus, integrated = peak
        if integrated:
            return ram, ram
        return ram, vram_rate_label(clock, bus)
    except Exception:
        return "", ""


def _nvidia_peak() -> tuple[int, int, bool] | None:
    """Clock in kHz, bus in bits, and whether the first NVIDIA device is integrated.

    The result is cached. A missing driver or a bad reading returns nothing
    and does not disturb the memory sample.
    """
    global _NVIDIA_CACHED, _NVIDIA_NAME
    if _NVIDIA_CACHED is not None:
        return _NVIDIA_CACHED
    try:
        library = ctypes.WinDLL("nvcuda")
        if library.cuInit(0) != 0:
            return None
        device = ctypes.c_int()
        if library.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return None
        _remember_nvidia_name(library, int(device.value))

        def attr(code: int) -> int | None:
            value = ctypes.c_int()
            if library.cuDeviceGetAttribute(ctypes.byref(value), code, device) != 0:
                return None
            return int(value.value)

        integrated = attr(_NVIDIA_INTEGRATED)
        clock = attr(_NVIDIA_CLOCK)
        bus = attr(_NVIDIA_BUS)
    except (OSError, AttributeError, ValueError):
        return None
    if None in (integrated, clock, bus):
        return None
    found = (clock, bus, bool(integrated))
    _NVIDIA_CACHED = found
    return found


def _remember_nvidia_name(library, device: int) -> None:
    """The marketing name, kept beside the clock reading."""
    global _NVIDIA_NAME
    if _NVIDIA_NAME:
        return
    try:
        library.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        library.cuDeviceGetName.restype = ctypes.c_int
        buffer = ctypes.create_string_buffer(128)
        if library.cuDeviceGetName(buffer, 128, device) != 0:
            return
        _NVIDIA_NAME = _short_gpu_name(buffer.value.decode("utf-8", "replace"))
    except (OSError, AttributeError, ValueError):
        return


def _gpu_rows() -> list[tuple[int, int]]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows: list[tuple[int, int]] = []
    for line in (completed.stdout or "").splitlines():
        bits = [piece.strip() for piece in line.split(",")]
        if len(bits) < 2:
            continue
        try:
            rows.append((int(bits[0]), int(float(bits[1]))))
        except ValueError:
            continue
    return rows


_LAST_SAMPLE: dict[str, int] | None = None
_SAMPLE_LOCK = threading.Lock()
_SAMPLE_BUDGET: tuple[int, int, int, int] | None = None
_SAMPLE_GENERATION = 0
_watch_until = 0.0
_sampler: threading.Thread | None = None
# How long the model window counts as open after its last check, and how long
# to wait after a reading finishes before taking the next one.
_WATCH_GRACE = 3.0
_WATCH_PAUSE = 5.0
# Room used before the first reading, so a missing sample is not "doesn't fit".
_UNMEASURED_ROOM = 1 << 60


def _gpu_capacity() -> tuple[int, int]:
    """Total VRAM and free VRAM, in bytes."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_kwargs(),
        )
        line = (completed.stdout or "").strip().splitlines()
        if not line:
            return 0, 0
        bits = [piece.strip() for piece in line[0].split(",")]
        total = int(float(bits[0])) * 1024 * 1024
        free = int(float(bits[1])) * 1024 * 1024 if len(bits) > 1 else 0
        return max(0, total), max(0, free)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0, 0


def free_memory() -> tuple[int, int, int, int]:
    """Free VRAM, VRAM the next scene can use, free RAM, RAM the next scene can use."""
    return _read_memory()


def note_menu_open() -> None:
    """The model window is open, so keep a reading going until it closes."""
    global _watch_until, _sampler
    _watch_until = time.monotonic() + _WATCH_GRACE
    with _SAMPLE_LOCK:
        if _sampler is not None and _sampler.is_alive():
            return
        _sampler = threading.Thread(target=_sample_loop, daemon=True, name="neuralcomic-memory")
        _sampler.start()


def _sample_loop() -> None:
    """Read the card and system memory, then wait, for as long as the window is open."""
    while True:
        if time.monotonic() > _watch_until:
            time.sleep(0.3)
            if time.monotonic() > _watch_until:
                return
        try:
            _publish_sample()
        except Exception:
            log.exception("memory sample failed")
        pause_until = time.monotonic() + _WATCH_PAUSE
        while time.monotonic() < pause_until:
            if time.monotonic() > _watch_until:
                return
            time.sleep(0.25)


def _publish_sample() -> None:
    """Take one reading and leave it where the menu can pick it up."""
    global _QUIET, _SAMPLE_BUDGET, _SAMPLE_GENERATION
    free_vram, next_vram, free_ram, next_ram = _read_memory()
    shown_vram, shown_ram, _QUIET = shown_budget(
        next_vram,
        next_ram,
        _QUIET,
        busy=_scene_busy(),
    )
    _SAMPLE_BUDGET = (free_vram, shown_vram, free_ram, shown_ram)
    _SAMPLE_GENERATION += 1


def _read_memory() -> tuple[int, int, int, int]:
    """One live reading of the card and system memory."""
    global _LAST_SAMPLE, _RATES, _DETAILS
    vram_total, vram_free = _gpu_capacity()
    ram_free = 0
    ram_total = 0
    held_ram = 0
    counter_vram = 0
    pids: set[int] = set()
    report = ""
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", _RAM_SCRIPT],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
            **hidden_kwargs(),
        )
        report = completed.stdout or ""
        ram_free, held_ram, pids, ram_total, counter_vram = _parse_hold(report)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        ram_free = 0
        ram_total = 0
        held_ram = 0
        counter_vram = 0
        pids = set()
    try:
        ram_rate, vram_rate = memory_rates(report, _nvidia_peak())
    except Exception:
        ram_rate, vram_rate = "", ""
    _RATES = {"vram": vram_rate, "ram": ram_rate}
    try:
        _DETAILS = {"vram": _NVIDIA_NAME, "ram": ram_kind_label(report)}
    except Exception:
        _DETAILS = {"vram": "", "ram": ""}
    live = _tools_live(pids)
    held_vram = max(tool_vram_bytes(_gpu_rows(), pids), counter_vram) if pids else counter_vram
    held_vram = claim_ours(vram_total, vram_free, held_vram, live, "vram")
    held_ram = claim_ours(ram_total, ram_free, held_ram, live, "ram")
    _LAST_SAMPLE = {
        "vram_total": vram_total,
        "vram_free": vram_free,
        "vram_ours": held_vram,
        "ram_total": ram_total,
        "ram_free": ram_free,
        "ram_ours": held_ram,
    }
    return vram_free, vram_free + held_vram, ram_free, ram_free + held_ram


def memory_picture() -> dict[str, dict[str, int | str]]:
    """The whole card and the whole system memory, split three ways."""
    sample = _LAST_SAMPLE or {}

    def side(prefix: str) -> dict[str, int | str]:
        ours, others, free = memory_split(
            int(sample.get(f"{prefix}_total") or 0),
            int(sample.get(f"{prefix}_free") or 0),
            int(sample.get(f"{prefix}_ours") or 0),
        )
        total = ours + others + free
        return {
            "total": total,
            "ours": ours,
            "others": others,
            "free": free,
            "label": _box_gb(total),
            "rate": _RATES.get(prefix) or "",
            "detail": _DETAILS.get(prefix) or "",
        }

    return {"vram": side("vram"), "ram": side("ram")}


def _commit_room(watch: dict | None = None) -> int:
    """Commit a new model can still take, including memory this game already holds."""
    from neuralcomic import residency

    room = residency.read_room()
    if room is None:
        return _UNMEASURED_ROOM
    if watch is None:
        watch = residency.watch_sample() or {}
    ours = max(0, int(watch.get("our_commit") or 0))
    return max(0, room.free_commit) + ours


def budget_memory() -> tuple[int, int, int, int]:
    """The same four numbers, with a scene in progress keeping the quiet reading."""
    global _QUIET
    free_vram, next_vram, free_ram, next_ram = free_memory()
    shown_vram, shown_ram, _QUIET = shown_budget(
        next_vram,
        next_ram,
        _QUIET,
        busy=_scene_busy(),
    )
    return free_vram, shown_vram, free_ram, shown_ram


@model_read()
def active(role: str) -> CatalogModel:
    pinned = _pinned()
    if pinned is not None:
        model_id = str((pinned.get(role) or {}).get("id") or "")
    else:
        model_id = str((_saved().get(role) or {}).get("id") or "")
    option = _by_id(role).get(model_id)
    if option is None:
        raise KeyError(role)
    return option


@model_read()
def active_device(role: str) -> str:
    pinned = _pinned()
    if pinned is not None:
        device = str((pinned.get(role) or {}).get("device") or "")
    else:
        device = str((_saved().get(role) or {}).get("device") or "")
    if device not in DEVICES:
        raise KeyError(role)
    if device != "hybrid":
        return device
    try:
        return _device_for(active(role), device)
    except KeyError:
        return device


def _device_for(option: CatalogModel, device: str) -> str:
    return "gpu" if device == "hybrid" and not option.splits else device


def holds(role: str) -> bool:
    """The story always finishes before a scene opens. The other seats can catch up."""
    if role not in HOLDS:
        return True
    pinned = _pinned()
    if pinned is not None:
        return bool((pinned.get(role) or {}).get("hold"))
    return _saved()[role].get("hold") is not False


def chatterbox_tool_ready() -> bool:
    from neuralcomic.chatterbox_setup import tool_ready

    return tool_ready(config.VENDOR)


def ace_step_tool_ready() -> bool:
    from neuralcomic.engines.music import ace_step_tool_ready as ready

    return ready()


def program_missing(option) -> bool:
    """A program that belongs to this model and is not on this PC yet.

    Chatterbox, Supertonic, and eSpeak each bring their own program.
    The music program belongs to the full and XL loops. The Q4 runner
    belongs to that smaller model.
    """
    if option.engine in {"supertonic", "espeak"}:
        from neuralcomic.setup_tools import voice_needed

        return voice_needed(option.engine)
    if option.engine == "chatterbox":
        return not chatterbox_tool_ready()
    if option.engine == "voxcpm2":
        from neuralcomic.vox_setup import tool_ready

        return not tool_ready(config.VENDOR)
    if option.engine != "acestep":
        return False
    from neuralcomic.engines.music import ace_cpp_ready, ace_kind

    if ace_kind(option.id) == "gguf":
        return not ace_cpp_ready()
    from neuralcomic.music_setup import tool_ready

    return not tool_ready(config.VENDOR)


def program_reason(option) -> str:
    if option.role == "music":
        return "The music program is not on this PC."
    return "The voice tool is not on this PC."


_sizes_lock = threading.Lock()
_sizes_running = False


def _ensure_remote_sizes() -> bool:
    """Start a size lookup when a download's size is still unknown. True when every size is known."""
    global _sizes_running
    from neuralcomic.models import prefetch_remote_sizes, remote_sizes_known

    with model_read() as read:
        catalog = read.catalog
    if remote_sizes_known(catalog):
        return True
    with _sizes_lock:
        if _sizes_running:
            return False
        _sizes_running = True

    def run() -> None:
        global _sizes_running
        try:
            prefetch_remote_sizes(catalog)
        finally:
            with _sizes_lock:
                _sizes_running = False

    try:
        threading.Thread(target=run, daemon=True, name="neuralcomic-sizes").start()
    except RuntimeError:
        with _sizes_lock:
            _sizes_running = False
        raise
    return False


def _menu_model(option: CatalogModel, room_vram: int, room_ram: int, card: int) -> dict:
    """Read file-backed properties once for all placements, labels and sorting."""
    from neuralcomic import residency

    weight = option.weight
    present = option.present
    note = "" if present else option.absent_reason()
    needs_tool = program_missing(option)
    size = "" if option.builtin else (_gb(weight) if weight > 0 else "not on this PC")
    label = " · ".join(part for part in (option.name, option.quant, size) if part)
    devices = []
    device_ids = ("cpu",) if option.engine == "none" else DEVICES
    for device in device_ids:
        recorded = residency.peak_of(option.role, option.id, device)
        info = describe(
            option.kind,
            weight,
            device,
            room_vram,
            room_ram,
            present=present,
            cpu_only=option.cpu_only,
            builtin=option.builtin,
            splits=option.splits,
            peak=recorded,
            role=option.role,
            model_id=option.id,
            total_vram=card,
        )
        if info["fits"] and not present:
            info["reason"] = note
        elif present and needs_tool:
            info["ok"] = False
            info["reason"] = program_reason(option)
        need_commit, need_vram = residency.ask_for(
            weight,
            device,
            card or room_vram,
            recorded,
            role=option.role,
            model_id=option.id,
        )
        devices.append(
            {
                "id": device,
                "label": DEVICE_LABELS[device],
                **info,
                "commit_bytes": need_commit,
                "vram_need": need_vram,
                "gpu": _gb(info["gpu_bytes"]) if info["gpu_bytes"] else "",
                "ram": _gb(info["ram_bytes"]) if info["ram_bytes"] else "",
                **timings.clock(option.role, option.id, device),
            }
        )
    return {
        "id": option.id,
        "name": option.name,
        "title": option.title,
        "quant": option.quant,
        "bytes": weight,
        "size": size,
        "label": label,
        "present": present,
        "downloadable": option.downloadable,
        "needs_tool": needs_tool,
        "removable": config.library.can_remove(option),
        "builtin": option.builtin,
        "cpu_only": option.cpu_only,
        "engine": option.engine,
        "note": note,
        "tag": option.tag,
        "devices": devices,
    }


def _menu_roles(catalog: list[CatalogModel], room_vram: int, room_ram: int, card: int) -> list[dict]:
    chosen = _saved()
    roles = []
    for role, title in (("text", "Story"), ("image", "Art"), ("voice", "Voice"), ("music", "Music")):
        current = chosen[role]
        selected = {"id": "", "device": "", "label": "", "hold": holds(role)}
        models = []
        for option in catalog:
            if option.role != role:
                continue
            model = _menu_model(option, room_vram, room_ram, card)
            models.append(model)
            if option.id == current.get("id"):
                device = _device_for(option, str(current.get("device") or ""))
                selected.update(id=option.id, device=device if device in DEVICES else "", label=model["label"])
        models.sort(key=lambda row: _menu_key(row["engine"], row["builtin"], row["bytes"], row["title"]))
        roles.append({"id": role, "title": title, "selected": selected, "models": models})
    return roles


def snapshot() -> dict:
    from neuralcomic import residency

    with model_read() as read:
        sizes_ready = _ensure_remote_sizes()
        budget = _SAMPLE_BUDGET
        generation = _SAMPLE_GENERATION
        picture = memory_picture()
        ready = budget is not None
        vram_next, ram_next = (budget[1], budget[3]) if budget else (0, 0)
        watch = residency.watch_sample()
        card = int((watch or {}).get("total_vram") or 0)
        # The loader is refused on commit, even if physical RAM is available.
        room_ram = _commit_room(watch or {}) if ready else _UNMEASURED_ROOM
        room_vram = vram_next if ready else _UNMEASURED_ROOM
        roles = _menu_roles(read.catalog, room_vram, room_ram, card)
        running = text_running()
    fetch = config.library.status()
    return {
        "vram_next_bytes": vram_next,
        "ram_next_bytes": ram_next,
        "vram_next": _gb(vram_next),
        "ram_next": _gb(ram_next),
        "memory": picture,
        "watch": watch,
        "roles": roles,
        "sizes_ready": sizes_ready,
        "recommend": {
            role["id"]: recommendations(role["models"]) if ready else {"speed": "", "quality": ""} for role in roles
        },
        "schedule": _pack(seats_from_roles(roles), picture),
        "text_running": running,
        "memory_ready": ready,
        "memory_at": generation,
        "setup": suggested_setup(roles, picture),
        "fetch": {
            "downloading": bool(fetch["downloading"]),
            "error": bool(fetch["error"]),
            "message": fetch["message"],
            "received": int(fetch["received"] or 0),
            "total": int(fetch["total"] or 0),
            "role": fetch["role"],
            "model": fetch["model"],
            "models": list(fetch.get("models") or []),
            "jobs": list(fetch.get("jobs") or []),
        },
    }


def require_choice(role: str, model_id: str, device: str) -> None:
    """Raise ValueError when this model and placement cannot be chosen."""
    options = _by_id(role)
    if role not in _defaults() or model_id not in options or device not in DEVICES:
        raise ValueError("That model is not in the list.")
    option = options[model_id]
    from neuralcomic import residency

    watch = residency.watch_sample()
    if _SAMPLE_BUDGET is not None:
        _vram, vram_next, _ram, _ram_next = _SAMPLE_BUDGET
        free_ram = _commit_room(watch or {})
    else:
        _vram, vram_next, _ram, free_ram = budget_memory()
    card = int((watch or {}).get("total_vram") or 0)
    if option.builtin and not option.cpu_only:
        ok, reason = True, ""
    else:
        ok, reason = placement(
            option.kind,
            option.weight,
            device,
            vram_next,
            free_ram,
            present=option.present,
            cpu_only=option.cpu_only,
            builtin=option.builtin,
            splits=option.splits,
            peak=residency.peak_of(role, option.id, device),
            role=role,
            model_id=option.id,
            total_vram=card,
        )
    if option.present and program_missing(option):
        raise ValueError(program_reason(option))
    if not ok:
        if not option.present:
            raise ValueError(option.absent_reason())
        raise ValueError(reason or "That placement does not fit.")


def select(role: str, model_id: str, device: str, *, hold: bool | None = None) -> dict:
    require_choice(role, model_id, device)
    with _choice_lock:
        chosen = _saved()
        entry = {"id": model_id, "device": device}
        if role in HOLDS:
            entry["hold"] = chosen[role].get("hold") is not False if hold is None else hold
        chosen[role] = entry
        _write(chosen)
    log.info("next %s model is %s on %s", role, model_id, device)
    return snapshot()


def delete_model(role: str, model_id: str) -> dict:
    """Delete a weight file the player downloaded, and drop it if it was chosen."""
    options = _by_id(role)
    if model_id not in options:
        raise ValueError("That model is not in the list.")
    option = options[model_id]
    status = config.library.status()
    if status.get("downloading") and status.get("model") == model_id:
        raise ValueError("A download is already running.")
    if role == "text":
        from neuralcomic.engines.llm import engine as llm

        loaded = llm._loaded
        selected = ""
        try:
            selected = active("text").id
        except KeyError:
            selected = ""
        if (loaded and loaded[0] == model_id) or selected == model_id:
            llm.stop()
    config.library.delete_entry(option)
    with _choice_lock:
        chosen = _saved()
        if chosen.get(role, {}).get("id") == model_id:
            blank = {"id": "", "device": ""}
            if role in HOLDS:
                blank["hold"] = chosen[role].get("hold") is not False
            chosen[role] = blank
            _write(chosen)
    log.info("removed %s model %s", role, model_id)
    return snapshot()


def _reject_download(option) -> str | None:
    """Why this download should be refused. None means it can start."""
    if program_missing(option):
        return None
    if option.present:
        return "Already on this PC."
    if not option.downloadable:
        return option.absent_reason()
    return None


def _install_program(option, progress, should_stop=None) -> None:
    """The program for this model. Weights come after it."""
    if option.engine in {"supertonic", "espeak"}:
        from neuralcomic.setup_tools import install_voice

        install_voice(option.engine, config.VENDOR, on_progress=progress, should_stop=should_stop)
        return
    if option.engine == "chatterbox":
        from neuralcomic.chatterbox_setup import install_runtime

        install_runtime(config.VENDOR, on_progress=progress, should_stop=should_stop)
        return
    if option.engine == "voxcpm2":
        from neuralcomic.vox_setup import install_runtime

        install_runtime(config.VENDOR, on_progress=progress, should_stop=should_stop)
        return
    from neuralcomic.engines.music import ace_kind

    if ace_kind(option.id) == "gguf":
        from neuralcomic.engines.music import ensure_ace_cpp

        ensure_ace_cpp(on_progress=progress, should_stop=should_stop)
        return
    from neuralcomic.music_setup import install_runtime

    install_runtime(config.VENDOR, on_progress=progress, should_stop=should_stop)


# One transfer at a time. A later click waits on its own card instead of
# starting a second connection or a second progress dialog.
_fetch_guard = threading.Lock()
_fetch_order: list[tuple[str, str]] = []
_fetch_progress: dict[tuple[str, str], dict] = {}
_fetch_cancel: set[tuple[str, str]] = set()
_fetch_running = False


def _fetch_jobs() -> list[dict]:
    jobs = []
    for key in _fetch_order:
        role, model_id = key
        item = _fetch_progress.get(key) or {}
        state = str(item.get("state") or "")
        if state == "done":
            continue
        jobs.append(
            {
                "role": role,
                "model": model_id,
                "state": state,
                "received": int(item.get("received") or 0),
                "total": int(item.get("total") or 0),
                "message": str(item.get("message") or ""),
            }
        )
    return jobs


def _publish_fetch() -> None:
    """Copy the queue into the status the menu polls. Caller holds the lock."""
    jobs = _fetch_jobs()
    active = next((job for job in jobs if job["state"] == "active"), None)
    failed = next((job for job in jobs if job["state"] == "error"), None)
    waiting = [job for job in jobs if job["state"] in {"waiting", "active"}]
    config.library._set(
        downloading=bool(waiting),
        error=failed is not None,
        message=failed["message"] if failed else "",
        label=(active or failed or {}).get("message") or "",
        received=active["received"] if active else 0,
        total=active["total"] if active else 0,
        role=(active or failed or {}).get("role") or "",
        model=(active or failed or {}).get("model") or "",
        models=[job["model"] for job in waiting],
        jobs=jobs,
    )


class _SeatBar:
    """One byte count for a seat, from the program through the weights.

    A later file continues the same bar. A step that has no size, such as
    unpacking, leaves the bar where it is.
    """

    def __init__(self, key: tuple[str, str] | None, total: int, weights: int = 0) -> None:
        self.key = key
        self.total = max(0, int(total))
        self.weights = max(0, int(weights))
        self.done = 0
        self.phase_total = 0
        self.phase_got = 0

    def _emit(self, got: int) -> None:
        if self.key is None:
            return
        got = max(0, int(got))
        if self.total and got > self.total:
            self.total = got
        _note_fetch(self.key, min(got, self.total) if self.total else got, self.total, "")

    def file(self, received: int, total: int, _message: str = "") -> None:
        received = max(0, int(received or 0))
        total = max(0, int(total or 0))
        if total <= 0:
            self._emit(self.done + self.phase_got)
            return
        if self.phase_total and (total != self.phase_total or received < self.phase_got):
            self.done += self.phase_total
            self.phase_total = 0
            self.phase_got = 0
        if self.phase_total == 0:
            room = self.total - self.weights - self.done
            if total > max(room, 0):
                self.total += total - max(room, 0)
        self.phase_total = total
        self.phase_got = received
        self._emit(self.done + received)

    def close_file(self) -> None:
        if self.phase_total:
            self.done += self.phase_total
            self.phase_total = 0
            self.phase_got = 0
        self._emit(self.done)

    def span(self, received: int, total: int) -> None:
        """Weights already counted across their own files."""
        self.close_file()
        received = max(0, int(received or 0))
        total = max(0, int(total or 0))
        if total and self.done + total > self.total:
            self.total = self.done + total
        self._emit(self.done + received)


def _program_bytes(option) -> int:
    """Bytes of the program that still have to arrive with this model."""
    try:
        if option.engine in {"supertonic", "espeak"}:
            from neuralcomic.setup_tools import voice_download_bytes

            return voice_download_bytes(option.engine)
        if option.engine == "acestep":
            from neuralcomic.engines.music import ace_kind

            if ace_kind(option.id) == "gguf":
                from neuralcomic.engines.music import missing_runner_bytes

                return missing_runner_bytes()
            from neuralcomic.music_setup import program_download_bytes

            return program_download_bytes(config.VENDOR)
    except Exception:
        log.exception("could not measure the program download")
    return 0


def _note_fetch(key: tuple[str, str], received: int, total: int, message: str) -> None:
    with _fetch_guard:
        item = _fetch_progress.get(key)
        if not item or item.get("state") != "active":
            return
        item["received"] = max(int(item.get("received") or 0), max(0, int(received)))
        item["total"] = max(int(item.get("total") or 0), max(0, int(total)))
        if message:
            item["message"] = message
        _publish_fetch()


def _download_stopped(key: tuple[str, str]) -> bool:
    with _fetch_guard:
        return key in _fetch_cancel


def _drop_fetch(key: tuple[str, str]) -> None:
    """Remove one model from the queue. Caller holds the lock."""
    _fetch_cancel.discard(key)
    if key in _fetch_order:
        _fetch_order.remove(key)
    _fetch_progress.pop(key, None)


def _run_one_download(option, key: tuple[str, str] | None = None) -> None:
    current = key or (option.role, option.id)
    stop = (lambda: _download_stopped(current)) if key else None
    if stop and stop():
        raise DownloadCancelled()
    weights = planned_download_bytes([option]) if hasattr(option, "missing_files") else 0
    program = _program_bytes(option) if program_missing(option) and hasattr(option, "files") else 0
    bar = _SeatBar(key, program + weights, weights)
    if key is not None and bar.total:
        with _fetch_guard:
            item = _fetch_progress.get(key)
            if item is not None and item.get("state") == "active":
                item["total"] = bar.total
                item["received"] = 0
                _publish_fetch()
    if program_missing(option):

        def progress(label: str, received: int, total: int, watched=bar) -> None:
            watched.file(received, total, label)

        _install_program(option, progress, should_stop=stop)
        bar.close_file()

    def on_files(received: int, total: int, watched=bar) -> None:
        watched.span(received, total)

    config.library.download_model_files(option, on_files, should_stop=stop)


def _drain_downloads() -> None:
    """Take the next waiting model. A click during this run is already in the queue."""
    global _fetch_running
    while True:
        with _fetch_guard:
            key = next(
                (item for item in _fetch_order if (_fetch_progress.get(item) or {}).get("state") == "waiting"), None
            )
            if key is None:
                _fetch_running = False
                _publish_fetch()
                return
            _fetch_progress[key]["state"] = "active"
            _publish_fetch()
        role, model_id = key
        name = model_id
        try:
            option = _by_id(role)[model_id]
            name = option.name
            _run_one_download(option, key)
        except DownloadCancelled:
            with _fetch_guard:
                _drop_fetch(key)
                _publish_fetch()
            continue
        except Exception as exc:
            log.exception("model download failed")
            message = str(exc).strip() or "The download failed."
            own_line = isinstance(exc, RuntimeError) and "\n" not in message and len(message) <= 180
            if not own_line and not message.endswith("Try again.") and "neuralcomic.log" not in message:
                message = f"Could not download {name}. See neuralcomic.log."
            with _fetch_guard:
                current = _fetch_progress.get(key)
                if current is not None:
                    current["state"] = "error"
                    current["message"] = message
                _fetch_cancel.discard(key)
                _publish_fetch()
            continue
        with _fetch_guard:
            _fetch_cancel.discard(key)
            current = _fetch_progress.get(key)
            if current is not None and current.get("state") == "active":
                current["state"] = "done"
            finished = [item for item in _fetch_order if (_fetch_progress.get(item) or {}).get("state") == "done"]
            device = str((current or {}).get("device") or "")
            for item in finished:
                _fetch_order.remove(item)
                _fetch_progress.pop(item, None)
            _publish_fetch()
        if device:
            try:
                select(role, model_id, device)
            except Exception as exc:
                log.info("downloaded %s stayed unselected: %s", model_id, exc)


def run_model_downloads(options: list) -> None:
    """Install each missing program, then that model's weights, one model at a time."""
    names = ", ".join(option.name for option in options) or "model"
    for option in options:
        try:
            _run_one_download(option)
        except Exception as exc:
            log.exception("model download failed")
            message = str(exc).strip() or "The download failed."
            if not message.endswith("Try again.") and "neuralcomic.log" not in message:
                message = f"Could not download {names}. See neuralcomic.log."
            config.library._set(downloading=False, error=True, message=message, received=0, total=0)
            return


def run_model_download(option) -> None:
    """Install this model's program when it is missing, then the weights."""
    run_model_downloads([option])


def cancel_download(role: str, model_id: str) -> dict:
    """Stop one model. A file already on disk stays. A partial file can resume later.

    A model that is only waiting leaves the queue. The one transferring now
    stops at the next piece, and anything behind it keeps its place.
    """
    with _fetch_guard:
        key = (role, model_id)
        item = _fetch_progress.get(key) or {}
        state = item.get("state")
        if state == "waiting":
            _drop_fetch(key)
            _publish_fetch()
        elif state == "active":
            _fetch_cancel.add(key)
        else:
            raise ValueError("That download is not running.")
    return snapshot()


def start_downloads(picks: list[tuple[str, str]]) -> dict:
    """Download every selected model that is not already on this PC.

    A download that is already running keeps going. These models wait behind
    it, each with its own progress, instead of being refused.
    """
    global _fetch_running
    if not picks:
        raise ValueError("That model is not in the list.")
    chosen = []
    already = []
    seen = set()
    for pick in picks:
        role, model_id, *rest = pick
        device = str(rest[0] or "") if rest else ""
        options = _by_id(role)
        if model_id not in options:
            raise ValueError("That model is not in the list.")
        if (role, model_id) in seen:
            continue
        seen.add((role, model_id))
        option = options[model_id]
        refused = _reject_download(option)
        if refused == "Already on this PC.":
            if device:
                already.append((role, model_id, device))
            continue
        if refused:
            raise ValueError(refused)
        chosen.append((option, device))
    for role, model_id, device in already:
        try:
            select(role, model_id, device)
        except Exception as exc:
            log.info("downloaded %s stayed unselected: %s", model_id, exc)
    if not chosen:
        return snapshot()
    start_thread = False
    with _fetch_guard:
        for option, device in chosen:
            key = (option.role, option.id)
            current = _fetch_progress.get(key) or {}
            if current.get("state") in {"waiting", "active"}:
                continue
            _fetch_progress[key] = {
                "state": "waiting",
                "received": 0,
                "total": planned_download_bytes([option]),
                "message": "",
                "device": device,
            }
            if key not in _fetch_order:
                _fetch_order.append(key)
            else:
                _fetch_order.remove(key)
                _fetch_order.append(key)
        _publish_fetch()
        if not _fetch_running:
            _fetch_running = True
            start_thread = True
    if start_thread:
        threading.Thread(target=_drain_downloads, name="neuralcomic-model", daemon=True).start()
    log.info("download requested for %s", ", ".join(option.id for option, _device in chosen))
    return snapshot()


def start_download(role: str, model_id: str) -> dict:
    return start_downloads([(role, model_id)])


def set_stay(stay: bool) -> dict:
    with _choice_lock:
        _write({"stay": bool(stay)})
    log.info("models %s between writing and drawing", "stay loaded" if stay else "take turns")
    return snapshot()


def set_hold(role: str, hold: bool) -> dict:
    if role not in HOLDS:
        raise ValueError("The story finishes before the scene opens.")
    with _choice_lock:
        chosen = _saved()
        chosen[role]["hold"] = bool(hold)
        _write(chosen)
    log.info("next %s %s the scene", role, "holds" if hold else "catches up with")
    return snapshot()
