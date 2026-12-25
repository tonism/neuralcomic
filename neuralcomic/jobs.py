"""Thread-safe progress reports for the local game's polling API."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field

_RETENTION_SECONDS = 30 * 60


@dataclass
class Job:
    id: str
    phase: str = "starting"
    detail: str = "Starting"
    done: bool = False
    error: str | None = None
    session_id: str | None = None
    visible: bool = False
    ready_panels: int = 0
    panel_total: int = 0
    started: float = field(default_factory=time.time)
    expected_seconds: float | None = None
    visual_style: str = ""
    styles: dict = field(default_factory=dict)
    lore: str = ""
    tracks: dict = field(default_factory=dict)


class Jobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._completed: deque[tuple[float, str]] = deque()

    def create(
        self, *, session_id: str | None = None, expected_seconds: float | None = None, detail: str = "Starting"
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, session_id=session_id, expected_seconds=expected_seconds, detail=detail)
        with self._lock:
            # A long generation can itself take longer than the retention window.
            cutoff = time.monotonic() - _RETENTION_SECONDS
            while self._completed and self._completed[0][0] <= cutoff:
                _, key = self._completed.popleft()
                del self._jobs[key]
            self._jobs[job.id] = job
        return job

    def update(
        self,
        job: Job,
        phase: str,
        detail: str,
        ready: int = 0,
        total: int = 0,
        *,
        visible: bool = False,
        session_id: str | None = None,
        clock: bool = False,
        visual_style: str = "",
        styles: dict | None = None,
        lore: str | None = None,
        tracks: dict | None = None,
    ) -> None:
        with self._lock:
            if job.done:
                return
            if clock:
                job.started = time.time()
            job.phase = phase
            job.detail = detail
            job.ready_panels = ready
            job.panel_total = total
            if session_id:
                job.session_id = session_id
            if visible:
                job.visible = True
            if visual_style:
                job.visual_style = visual_style
            if styles is not None:
                job.styles = dict(styles)
                art = str(styles.get("art_style") or "")
                if art:
                    job.visual_style = art
            if lore is not None:
                job.lore = lore
            if tracks is not None:
                job.tracks = dict(tracks)

    def complete(self, job: Job, *, error: str | None = None, session_id: str | None = None) -> None:
        with self._lock:
            if job.done:
                return
            if session_id:
                job.session_id = session_id
            job.error = error
            job.done = True
            self._completed.append((time.monotonic(), job.id))
            if error:
                job.phase = "error"
            elif job.phase != "ready":
                job.phase = "ready"
                job.detail = "The scene is ready"

    def snapshot(self, job_id: str) -> dict:
        with self._lock:
            return asdict(self._jobs[job_id])
