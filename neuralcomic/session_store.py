"""Session files are a transcript plus the theme bible.

They are how a story is resumed. They are not a world simulation.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from neuralcomic import config
from neuralcomic.director import readable_phrase

_ID = re.compile(r"^[0-9a-f]{32}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_session(theme: str) -> dict:
    return {
        "id": uuid.uuid4().hex,
        "theme": theme.strip(),
        "created": _now(),
        "updated": _now(),
        "bible": None,
        "story_so_far": "",
        "summarized_through": 0,
        "state": [],
        "scenes": [],
    }


def directory(session_id: str) -> Path:
    if not _ID.match(session_id):
        raise ValueError("invalid session id")
    return config.SAVES / session_id


def note_models(session: dict) -> None:
    """Remember the story, art, and voice that just wrote this scene."""
    from neuralcomic import runtime_models

    cast = dict(session.get("models") or {})
    for role in ("text", "image", "voice", "music"):
        try:
            option = runtime_models.active(role)
        except KeyError:
            continue
        if option.engine == "none":
            cast.pop(role, None)
            continue
        name = (option.title or "").strip()
        if name:
            cast[role] = name
    if cast:
        session["models"] = cast


def save(session: dict) -> None:
    session["updated"] = _now()
    note_models(session)
    folder = directory(session["id"])
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "session.json"
    temporary = folder / "session.json.tmp"
    temporary.write_text(json.dumps(session, indent=2), encoding="utf-8")
    temporary.replace(target)


def load(session_id: str) -> dict:
    path = directory(session_id) / "session.json"
    if not path.is_file():
        raise FileNotFoundError(session_id)
    data = json.loads(path.read_text(encoding="utf-8"))
    state = data.get("state")
    if isinstance(state, list):
        data["state"] = [readable_phrase(item) for item in state if readable_phrase(str(item))]
    return data


def list_sessions() -> list[dict]:
    config.SAVES.mkdir(parents=True, exist_ok=True)
    found = []
    for folder in config.SAVES.iterdir():
        path = folder / "session.json"
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        found.append(session_row(data))
    found.sort(key=lambda item: item.get("updated") or "", reverse=True)
    return found


_MODEL_ORDER = ("text", "image", "voice", "music")
_MODEL_LABELS = {"text": "Story", "image": "Art", "voice": "Voice", "music": "Music"}


def session_row(data: dict) -> dict:
    raw = data.get("models") if isinstance(data.get("models"), dict) else {}
    models = []
    for role in _MODEL_ORDER:
        name = str(raw.get(role) or "").strip()
        if name:
            models.append({"role": _MODEL_LABELS[role], "name": name})
    return {
        "id": data.get("id"),
        "theme": data.get("theme") or "Untitled",
        "updated": data.get("updated"),
        "scenes": len(data.get("scenes") or []),
        "models": models,
    }


def delete_session(session_id: str) -> None:
    folder = directory(session_id)
    if folder.is_dir():
        shutil.rmtree(folder)


def media_names(scene: dict) -> set[str]:
    names = set()
    for panel in scene.get("panels") or []:
        for key in ("image", "audio", "music"):
            relative = str(panel.get(key) or "").replace("\\", "/")
            name = relative.rsplit("/", 1)[-1]
            if name and name not in (".", ".."):
                names.add(name)
    return names


def prune_finished_media(session: dict) -> None:
    """Drop pictures and audio the current scene no longer shows.

    The story text stays in session.json. Only the latest finished scene
    keeps its files, and only the files that scene still points at.
    """
    scenes = session.get("scenes") or []
    if not scenes or not scene_complete(scenes[-1]):
        return
    root = directory(session["id"])
    if not root.is_dir():
        return
    latest = len(scenes) - 1
    for child in list(root.iterdir()):
        if child.name.endswith(".tmp"):
            child.unlink(missing_ok=True)
            continue
        if not child.is_dir() or not re.fullmatch(r"s\d+", child.name):
            continue
        if int(child.name[1:]) != latest:
            shutil.rmtree(child, ignore_errors=True)
    keep = media_names(scenes[-1])
    scene_folder = root / f"s{latest}"
    if not scene_folder.is_dir():
        return
    for item in list(scene_folder.iterdir()):
        if item.is_file() and item.name not in keep:
            item.unlink(missing_ok=True)


def prune_saved_stories() -> None:
    for item in list_sessions():
        session_id = item.get("id")
        if not isinstance(session_id, str):
            continue
        try:
            prune_finished_media(load(session_id))
        except (OSError, FileNotFoundError, ValueError):
            continue


def scene_dir(session_id: str, scene_index: int) -> Path:
    folder = directory(session_id) / f"s{scene_index}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _panel_has(panel: dict, key: str) -> bool:
    if panel.get(f"skip_{key}"):
        return True
    return bool(panel.get(key))


def scene_complete(scene: dict) -> bool:
    panels = scene.get("panels") or []
    return bool(panels) and all(_panel_has(panel, "image") and _panel_has(panel, "audio") for panel in panels)


def scene_playable(session_id: str, scene: dict, index: int) -> bool:
    if not scene_complete(scene):
        return False
    folder = directory(session_id) / f"s{index}"
    from neuralcomic.engines.image import image_ready
    from neuralcomic.engines.speech import audio_ready

    panel = (scene.get("panels") or [{}])[0]
    page = True if panel.get("skip_image") else image_ready(folder / "p0.png")
    voice = True if panel.get("skip_audio") else audio_ready(folder / "p0.wav")
    return page and voice
