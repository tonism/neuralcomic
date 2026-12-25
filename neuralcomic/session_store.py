"""Session files are a transcript plus the theme bible.

They are how a story is resumed. They are not a world simulation.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from neuralcomic import config
from neuralcomic.director import readable_phrases
from neuralcomic.json_store import write_json

log = logging.getLogger(__name__)
_ID = re.compile(r"[0-9a-f]{32}")
# Windows cannot replace a file while a poll still has it open for reading.
_file_lock = threading.Lock()


class InvalidStory(ValueError):
    """The transcript is unreadable or belongs to a different save folder."""


def valid_id(session_id: str) -> bool:
    return _ID.fullmatch(session_id) is not None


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
    if not valid_id(session_id):
        raise ValueError("invalid session id")
    return config.SAVES / session_id


def save(session: dict) -> None:
    path = directory(session["id"]) / "session.json"
    with _file_lock:
        session["updated"] = _now()
        write_json(path, session, indent=2)


def _read(session_id: str) -> dict:
    path = directory(session_id) / "session.json"
    try:
        with _file_lock:
            text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except ValueError as exc:
        raise InvalidStory("This story could not be read.") from exc
    if not isinstance(data, dict) or data.get("id") != session_id:
        raise InvalidStory("This story does not match its save folder.")
    scenes = data.get("scenes", [])
    if not isinstance(scenes, list) or not all(isinstance(scene, dict) for scene in scenes):
        raise InvalidStory("This story has invalid scenes.")
    if scenes:
        panels = scenes[-1].get("panels", [])
        if not isinstance(panels, list) or not all(isinstance(panel, dict) for panel in panels):
            raise InvalidStory("This story has invalid panels.")
    return data


def load(session_id: str) -> dict:
    data = _read(session_id)
    state = data.get("state")
    if isinstance(state, list):
        data["state"] = readable_phrases(state)
    return data


def _saved_stories() -> Iterator[dict]:
    """Ignore broken or moved saves without modifying them or hiding other stories."""
    config.SAVES.mkdir(parents=True, exist_ok=True)
    for folder in config.SAVES.iterdir():
        if not valid_id(folder.name) or not folder.is_dir():
            continue
        try:
            yield _read(folder.name)
        except FileNotFoundError:
            continue
        except (OSError, InvalidStory) as exc:
            log.warning("Skipping story %s: %s", folder.name, exc)


def list_sessions() -> list[dict]:
    found = [session_row(data) for data in _saved_stories()]
    found.sort(key=lambda item: str(item.get("updated") or ""), reverse=True)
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
    with _file_lock:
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
    for session in _saved_stories():
        try:
            prune_finished_media(session)
        except (OSError, ValueError) as exc:
            log.warning("Could not prune story %s: %s", session["id"], exc)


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
