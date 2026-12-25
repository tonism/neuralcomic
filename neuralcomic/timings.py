"""How long recent scenes took, so a loading bar can follow the clock.

A sample is the scene on the critical path: the story, the page, and the
narration. The summary pass is kept apart. Each sample belongs to the
model and placement that produced it. A selection with no samples has no
estimate. Only finished work is recorded, and the last five are kept.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

from neuralcomic import config
from neuralcomic.json_store import write_json

log = logging.getLogger(__name__)
_LOCK = threading.Lock()
_KEEP = 5

_scene_override: Path | None = None
_compact_override: Path | None = None
_model_override: Path | None = None


def _scene_path() -> Path:
    return (_scene_override or config.SAVES) / "timings.json"


def _compact_path() -> Path:
    return (_compact_override or config.SAVES) / "compaction.json"


def _model_path() -> Path:
    return (_model_override or config.SAVES) / "model-timings.json"


def _numbers(raw) -> list[float]:
    if not isinstance(raw, list):
        return []
    values = []
    for item in raw:
        try:
            number = float(item)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number) and number > 0:
            values.append(number)
    return values[-_KEEP:]


@lru_cache(maxsize=3)
def _samples(path: Path, modified_ns: int, size: int) -> dict[str, list[float]]:
    """Parse once per file revision, not once per placement on every menu poll."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    found: dict[str, list[float]] = {}
    for key, raw in data.items():
        values = _numbers(raw)
        if values:
            found[str(key)] = values
    return found


def _read_keyed(path: Path) -> dict[str, list[float]]:
    try:
        stat = path.stat()
        return _samples(path, stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return {}


def _record(path: Path, samples: dict[str, float], *, minimum: float = 0.05) -> None:
    """Publish related samples together. Timing is optional, even on a full disk."""
    valid = {k: round(v, 2) for k, v in samples.items() if k and math.isfinite(v) and v > minimum}
    if not valid:
        return
    with _LOCK:
        try:
            data = _read_keyed(path).copy()
            for key, seconds in valid.items():
                data[key] = [*data.get(key, []), seconds][-_KEEP:]
            write_json(path, data)
            _samples.cache_clear()
        except OSError:
            log.warning("Could not save %s", path, exc_info=True)


def _history(path: Path) -> dict[str, list[float]]:
    with _LOCK:
        try:
            return _read_keyed(path)
        except OSError:
            return {}


def remember(seconds: float, key: str) -> None:
    _record(_scene_path(), {key: seconds}, minimum=1)


def average(key: str) -> float | None:
    return _average_of(_history(_scene_path()), key)


def remember_compact(seconds: float, key: str) -> None:
    """How long a finished summary pass took for this text model and placement."""
    _record(_compact_path(), {key: seconds})


def compact_average(key: str) -> float | None:
    return _average_of(_history(_compact_path()), key)


def _model_key(role: str, model_id: str, device: str) -> str:
    return f"{role}:{model_id}:{device}"


def _average_of(data: dict[str, list[float]], key: str) -> float | None:
    values = data.get(key, [])
    if not values:
        return None
    return sum(values) / len(values)


def remember_load(role: str, model_id: str, device: str, seconds: float) -> None:
    """Remember one whole run, or a story-model startup. The last five are kept."""
    _record(_model_path(), {_model_key(role, model_id, device): seconds})


def remember_work(role: str, model_id: str, device: str, seconds: float) -> None:
    """Remember the result after the weights were ready. The last five are kept."""
    _record(_model_path(), {f"{_model_key(role, model_id, device)}:work": seconds})


def remember_parts(role: str, model_id: str, device: str, load: float, work: float) -> None:
    """Remember a run that reported when its weights were ready, then the result."""
    key = _model_key(role, model_id, device)
    _record(_model_path(), {f"{key}:load": load, f"{key}:work": work})


def load_average(role: str, model_id: str, device: str) -> float | None:
    return _average_of(_history(_model_path()), _model_key(role, model_id, device))


def clock(role: str, model_id: str, device: str) -> dict:
    """Load, result, and the full step for one model and placement.

    A story startup lives on the plain key. A page or a voice that has been
    split lives on the load and work keys. An older unsplit sample is the
    whole step, so it is not added on top of a new load.
    """
    key = _model_key(role, model_id, device)
    data = _history(_model_path())
    legacy = _average_of(data, key)
    load = legacy if role == "text" else _average_of(data, f"{key}:load")
    work = _average_of(data, f"{key}:work")
    step = legacy if work is None else (load or 0.0) + work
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
        if self.ready_at is None and self.marker in line:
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
