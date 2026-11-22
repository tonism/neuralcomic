"""How long recent scenes took, so a loading bar can follow the clock.

A sample is the scene on the critical path: the story, the page, and the
narration. The summary pass is kept apart. Each sample belongs to the
model and placement that produced it. A selection with no samples has no
estimate. Only finished work is recorded, and the last five are kept.
"""

from __future__ import annotations

import json
import threading
import time

from neuralcomic import config

_LOCK = threading.Lock()
_KEEP = 5


_scene_override = None
_compact_override = None


def _scene_path():
    root = _scene_override or config.SAVES
    return root / "timings.json"


def _compact_path():
    root = _compact_override or config.SAVES
    return root / "compaction.json"


def _numbers(raw) -> list[float]:
    if not isinstance(raw, list):
        return []
    values = []
    for item in raw:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number > 0:
            values.append(number)
    return values[-_KEEP:]


def _read_keyed(path) -> dict[str, list[float]]:
    """Samples grouped by the selection that produced them.

    An older file that is one bare list is not tied to a model or a
    placement, so it is left unused.
    """
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    found: dict[str, list[float]] = {}
    for key, raw in data.items():
        values = _numbers(raw)
        if values:
            found[str(key)] = values
    return found


def _write_keyed(path, data: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def remember(seconds: float, key: str) -> None:
    if seconds <= 1 or not key:
        return
    with _LOCK:
        path = _scene_path()
        data = _read_keyed(path)
        values = data.get(key, [])
        values.append(round(float(seconds), 2))
        data[key] = values[-_KEEP:]
        _write_keyed(path, data)


def average(key: str) -> float | None:
    with _LOCK:
        values = _read_keyed(_scene_path()).get(key, [])
    if not values:
        return None
    return sum(values) / len(values)


def remember_compact(seconds: float, key: str) -> None:
    """How long a finished summary pass took for this text model and placement."""
    if seconds <= 0.05 or not key:
        return
    with _LOCK:
        path = _compact_path()
        data = _read_keyed(path)
        values = data.get(key, [])
        values.append(round(float(seconds), 2))
        data[key] = values[-_KEEP:]
        _write_keyed(path, data)


def compact_average(key: str) -> float | None:
    with _LOCK:
        values = _read_keyed(_compact_path()).get(key, [])
    if not values:
        return None
    return sum(values) / len(values)


_model_override = None


def _model_path():
    root = _model_override or config.SAVES
    return root / "model-timings.json"


def _model_key(role: str, model_id: str, device: str) -> str:
    return f"{role}:{model_id}:{device}"


def _read_models() -> dict[str, list[float]]:
    path = _model_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    found: dict[str, list[float]] = {}
    for key, raw in data.items():
        if not isinstance(raw, list):
            continue
        values = []
        for item in raw:
            try:
                number = float(item)
            except (TypeError, ValueError):
                continue
            if number > 0:
                values.append(number)
        if values:
            found[str(key)] = values[-_KEEP:]
    return found


def _append(key: str, seconds: float) -> None:
    if seconds <= 0.05 or not key:
        return
    with _LOCK:
        data = _read_models()
        values = data.get(key, [])
        values.append(round(float(seconds), 2))
        data[key] = values[-_KEEP:]
        path = _model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")


def _average_of(data: dict[str, list[float]], key: str) -> float | None:
    values = data.get(key, [])
    if not values:
        return None
    return sum(values) / len(values)


def remember_load(role: str, model_id: str, device: str, seconds: float) -> None:
    """Remember one whole run, or a story-model startup. The last five are kept."""
    _append(_model_key(role, model_id, device), seconds)


def remember_work(role: str, model_id: str, device: str, seconds: float) -> None:
    """Remember the result after the weights were ready. The last five are kept."""
    _append(f"{_model_key(role, model_id, device)}:work", seconds)


def remember_parts(role: str, model_id: str, device: str, load: float, work: float) -> None:
    """Remember a run that reported when its weights were ready, then the result."""
    key = _model_key(role, model_id, device)
    _append(f"{key}:load", load)
    _append(f"{key}:work", work)


def load_average(role: str, model_id: str, device: str) -> float | None:
    with _LOCK:
        values = _read_models().get(_model_key(role, model_id, device), [])
    if not values:
        return None
    return sum(values) / len(values)


def clock(role: str, model_id: str, device: str) -> dict:
    """Load, result, and the full step for one model and placement.

    A story startup lives on the plain key. A page or a voice that has been
    split lives on the load and work keys. An older unsplit sample is the
    whole step, so it is not added on top of a new load.
    """
    key = _model_key(role, model_id, device)
    with _LOCK:
        data = _read_models()
    legacy = _average_of(data, key)
    split_load = _average_of(data, f"{key}:load")
    work = _average_of(data, f"{key}:work")
    if role == "text":
        load = legacy
        if load is not None and work is not None:
            step = load + work
        elif work is not None:
            step = work
        else:
            step = load
    else:
        load = split_load
        if load is not None and work is not None:
            step = load + work
        elif work is not None:
            step = work
        else:
            step = legacy
    return {"load_seconds": load, "work_seconds": work, "step_seconds": step}


def step_average(role: str, model_id: str, device: str) -> float | None:
    """The full step: load plus result when both are known, otherwise the one sample we have."""
    return clock(role, model_id, device)["step_seconds"]


class ReadyWatch:
    """Wall clock until a tool says its weights are ready, then until it finishes."""

    def __init__(self, marker: str) -> None:
        self.marker = marker
        self.started = time.monotonic()
        self.ready_at: float | None = None

    def on_output(self, line: str) -> None:
        if self.marker in line:
            self.ready_at = time.monotonic()

    def finish(self, role: str, model_id: str, device: str) -> None:
        total = time.monotonic() - self.started
        if self.ready_at is None:
            remember_load(role, model_id, device, total)
            return
        load = self.ready_at - self.started
        work = total - load
        if load <= 0.05 or work <= 0.05:
            remember_load(role, model_id, device, total)
            return
        remember_parts(role, model_id, device, load, work)
