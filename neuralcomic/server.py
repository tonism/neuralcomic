"""Local web UI. It only listens on this machine."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neuralcomic import __version__, config, director, pipeline, residency, runtime_models, session_store, setup_tools
from neuralcomic.engines import image as image_engine
from neuralcomic.engines.llm import engine as llm
from neuralcomic.pipeline import PipelineCancelled, TurnBusy

log = logging.getLogger("neuralcomic.server")

_SCENE_DIR = re.compile(r"^s\d+$")
_MEDIA_NAME = re.compile(r"^(?:p\d+\.(?:png|wav)|music\.wav)$")
_SESSION_ID = re.compile(r"^[0-9a-f]{32}$")

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    session_store.prune_saved_stories()
    config.ensure_folder_files()
    residency.start_monitor()
    try:
        text_ready = runtime_models.active("text").present
    except KeyError:
        text_ready = False
    if text_ready:
        config.start_model_fetch(pipeline.roll_themes)
    yield
    residency.stop_monitor()
    image_engine.resident.stop()


app = FastAPI(title="Neural Comic", lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=config.STATIC), name="static")


class RuntimeBody(BaseModel):
    role: str
    model: str
    device: str
    hold: bool | None = None


class StayBody(BaseModel):
    stay: bool


class DownloadPick(BaseModel):
    role: str
    model: str
    device: str = ""


class DownloadBody(BaseModel):
    role: str = ""
    model: str = ""
    models: list[DownloadPick] = Field(default_factory=list)


class StartBody(BaseModel):
    theme: str = Field(min_length=1, max_length=400)
    writing_style: str = Field(default="", max_length=240)
    art_style: str = Field(default="", max_length=240)
    narration_style: str = Field(default="", max_length=240)
    music_style: str = Field(default="", max_length=240)
    music_bpm: int | None = None
    visual_style: str = Field(default="", max_length=240)


class ActBody(BaseModel):
    session_id: str
    action: str = Field(min_length=1, max_length=2000)


class FinishBody(BaseModel):
    session_id: str


class SkipBody(BaseModel):
    session_id: str
    role: str = Field(min_length=1, max_length=16)


class RememberBody(BaseModel):
    session_id: str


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

    def create(self) -> Job:
        job = Job(id=uuid.uuid4().hex)
        with self._lock:
            cutoff = time.time() - 1800
            stale = [key for key, item in self._jobs.items() if item.done and item.started < cutoff]
            for key in stale:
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
            if session_id:
                job.session_id = session_id
            job.error = error
            job.done = True
            if error:
                job.phase = "error"
            elif job.phase != "ready":
                job.phase = "ready"
                job.detail = "The scene is ready"

    def snapshot(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return {
                "id": job.id,
                "phase": job.phase,
                "detail": job.detail,
                "done": job.done,
                "error": job.error,
                "session_id": job.session_id,
                "visible": job.visible,
                "ready_panels": job.ready_panels,
                "panel_total": job.panel_total,
                "started": job.started,
                "expected_seconds": job.expected_seconds,
                "visual_style": job.visual_style,
                "styles": dict(job.styles),
                "lore": job.lore,
                "tracks": dict(job.tracks),
            }


jobs = Jobs()


def _progress(job: Job):
    def report(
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
        jobs.update(
            job,
            phase,
            detail,
            ready,
            total,
            visible=visible,
            session_id=session_id,
            clock=clock,
            visual_style=visual_style,
            styles=styles,
            lore=lore,
            tracks=tracks,
        )

    return report


def _run(job: Job, fn) -> None:
    try:
        session = fn(_progress(job))
        jobs.complete(job, session_id=session["id"])
    except TurnBusy as exc:
        jobs.complete(job, error=str(exc))
    except PipelineCancelled:
        log.info("scene cancelled")
        jobs.complete(job, error="cancelled")
    except Exception as exc:
        if pipeline.cancelled():
            log.info("scene cancelled")
            jobs.complete(job, error="cancelled")
            return
        log.exception("scene failed")
        jobs.complete(job, error=str(exc), session_id=getattr(exc, "session_id", None) or job.session_id)


def _start_thread(job: Job, fn) -> None:
    threading.Thread(target=_run, args=(job, fn), daemon=True).start()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.STATIC / "index.html")


@app.get("/api/themes")
def themes() -> dict:
    return pipeline.theme_status()


@app.post("/api/themes/roll")
def roll_themes() -> dict:
    pipeline.roll_themes()
    return pipeline.theme_status()


@app.get("/api/setup")
def setup_status() -> dict:
    return setup_tools.current().status()


@app.post("/api/setup")
def setup_start() -> dict:
    return setup_tools.current().start()


@app.get("/api/health")
def health() -> dict:
    missing = config.missing_assets()
    machine = config.machine_problems()
    fetch = config.model_fetch_status()
    downloading = bool(fetch["downloading"])
    ready = not missing and not machine and not downloading and not fetch["error"]
    return {
        "ok": ready,
        "missing": missing,
        "machine": machine,
        "download": fetch["message"] or None,
        "downloading": downloading,
        "download_label": fetch.get("label") or "",
        "download_received": int(fetch.get("received") or 0),
        "download_total": int(fetch.get("total") or 0),
        "download_role": fetch.get("role") or "",
        "version": __version__,
    }


@app.get("/api/busy")
def busy() -> dict:
    running = pipeline.turn_busy()
    if not running:
        pipeline.settle_cancel()
    return {"busy": running}


@app.post("/api/cancel")
def cancel() -> dict:
    pipeline.cancel()
    return {"ok": True}


@app.get("/api/sessions")
def sessions() -> dict:
    return {"sessions": session_store.list_sessions()}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if not _SESSION_ID.match(session_id):
        raise HTTPException(404, "No such story")
    if pipeline.blocks_delete(session_id):
        raise HTTPException(409, "This story is still being made.")
    session_store.delete_session(session_id)
    return {"ok": True}


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    if not _SESSION_ID.match(session_id):
        raise HTTPException(404, "No such story")
    try:
        data = session_store.load(session_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "No such story") from exc
    scenes = data.get("scenes") or []
    last = scenes[-1] if scenes else None
    data["complete"] = bool(last) and session_store.scene_playable(session_id, last, len(scenes) - 1)
    return data


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> dict:
    try:
        return jobs.snapshot(job_id)
    except KeyError as exc:
        raise HTTPException(404, "No such job") from exc


def _runtime_view() -> dict:
    snap = runtime_models.snapshot()
    pending = pipeline.queued_text()
    if pending is None:
        return snap
    model_id, device, _refresh = pending
    for role in snap["roles"]:
        if role["id"] != "text":
            continue
        role["selected"]["id"] = model_id
        role["selected"]["device"] = device
        match = next((item for item in role["models"] if item["id"] == model_id), None)
        if match:
            role["selected"]["label"] = match["label"]
    snap["text_queued"] = True
    return snap


@app.get("/api/runtime")
def runtime_status(watch: int = 0) -> dict:
    if watch:
        runtime_models.note_menu_open()
    return _runtime_view()


@app.post("/api/runtime")
def runtime_select(body: RuntimeBody) -> dict:
    try:
        before = (runtime_models.active("text").id, runtime_models.active_device("text"))
    except KeyError:
        before = ("", "")
    with pipeline.model_gate:
        if body.role == "text" and pipeline.text_call_busy():
            try:
                if (body.model, body.device) == before:
                    pipeline.clear_queued_text()
                else:
                    pipeline.queue_text_model(body.model, body.device)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            return _runtime_view()
        try:
            current_id = runtime_models.active(body.role).id
            current_device = runtime_models.active_device(body.role)
        except KeyError:
            current_id, current_device = "", ""
        same_choice = (
            body.role in runtime_models.HOLDS
            and current_id
            and body.model == current_id
            and body.device == current_device
            and body.hold is not None
        )
        try:
            if same_choice:
                snap = runtime_models.set_hold(body.role, bool(body.hold))
            else:
                snap = runtime_models.select(body.role, body.model, body.device)
                if body.hold is not None and body.role in runtime_models.HOLDS:
                    snap = runtime_models.set_hold(body.role, bool(body.hold))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        text_changed = body.role == "text" and (body.model, body.device) != before
        if text_changed:
            pipeline.settle_cancel()
            pipeline.reserve_text_load()
    if text_changed:
        try:
            try:
                llm.stop()
                pipeline.warm_text_model(block=True)
            except Exception as exc:
                raise HTTPException(400, str(exc)) from exc
            pipeline.offer_themes()
        finally:
            pipeline.release_text_load()
    elif body.role == "text":
        pipeline.offer_themes()
    return snap


@app.post("/api/runtime/warm")
def runtime_warm() -> dict:
    if pipeline.turn_busy():
        raise HTTPException(409, "A scene is already being made.")
    if pipeline.text_call_busy():
        return _runtime_view()
    try:
        before = (runtime_models.active("text").id, runtime_models.active_device("text"))
    except KeyError as exc:
        raise HTTPException(400, "Choose a story model.") from exc
    with pipeline.model_gate:
        if pipeline.turn_busy() or pipeline.text_call_busy():
            return _runtime_view()
        if runtime_models.text_running():
            return _runtime_view()
        pipeline.settle_cancel()
        pipeline.reserve_text_load()
    try:
        try:
            pipeline.warm_text_model(block=True)
        except Exception as exc:
            raise HTTPException(400, str(exc)) from exc
        if before:
            pipeline.offer_themes()
    finally:
        pipeline.release_text_load()
    return _runtime_view()


@app.post("/api/runtime/stay")
def runtime_stay(body: StayBody) -> dict:
    # The switch is only read when a scene starts loading. Flipping it,
    # including off and back on, does not close or start a server.
    return runtime_models.set_stay(body.stay)


@app.post("/api/runtime/delete")
def runtime_delete(body: DownloadBody) -> dict:
    if pipeline.turn_busy():
        raise HTTPException(409, "A scene is already being made.")
    try:
        return runtime_models.delete_model(body.role, body.model)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/runtime/download/cancel")
def runtime_download_cancel(body: DownloadBody) -> dict:
    try:
        return runtime_models.cancel_download(body.role, body.model)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/runtime/download")
def runtime_download(body: DownloadBody) -> dict:
    if pipeline.turn_busy():
        raise HTTPException(409, "A scene is already being made.")
    try:
        picks = [(item.role, item.model, item.device) for item in body.models] if body.models else [(body.role, body.model)]
        return runtime_models.start_downloads(picks)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/start")
def start(body: StartBody) -> dict:
    job = jobs.create()
    job.expected_seconds = pipeline.shown_seconds()
    styles = {
        "writing_style": body.writing_style,
        "art_style": body.art_style or body.visual_style,
        "narration_style": body.narration_style,
        "music_style": body.music_style,
        "music_bpm": body.music_bpm,
    }
    # The screen already says this. Leaving the default "Starting" made the line flip away and back.
    given = director.player_styles(styles)
    job.detail = "Writing the styles" if director.missing_styles(given) else "Writing the world"
    _start_thread(job, lambda progress: pipeline.begin_story(body.theme, progress, styles))
    return {"job_id": job.id}


@app.post("/api/act")
def act(body: ActBody) -> dict:
    if not _SESSION_ID.match(body.session_id):
        raise HTTPException(404, "No such story")
    job = jobs.create()
    job.session_id = body.session_id
    dropping = pipeline.catchup_live()
    if dropping:
        pipeline.drop_catchup()
    waiting = pipeline.turn_busy()
    expect = pipeline.scene_expect(body.session_id)
    if waiting and not dropping:
        tail = pipeline.background_remaining()
        if expect is not None and tail > 0:
            expect += tail
        job.detail = "Finishing this scene"
    job.expected_seconds = expect
    _start_thread(
        job,
        lambda progress: pipeline.take_action(body.session_id, body.action, progress, wait=waiting),
    )
    return {"job_id": job.id}


@app.post("/api/remember")
def remember(body: RememberBody) -> dict:
    if not _SESSION_ID.match(body.session_id):
        raise HTTPException(404, "No such story")
    return pipeline.remember_story(body.session_id)


@app.get("/api/remember/{session_id}")
def remember_status(session_id: str) -> dict:
    if not _SESSION_ID.match(session_id):
        raise HTTPException(404, "No such story")
    return pipeline.remembering(session_id)


@app.post("/api/skip")
def skip(body: SkipBody) -> dict:
    if not _SESSION_ID.match(body.session_id):
        raise HTTPException(404, "No such story")
    try:
        session = pipeline.skip_piece(body.session_id, body.role)
    except FileNotFoundError as exc:
        raise HTTPException(404, "No such story") from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"session_id": session["id"]}


@app.post("/api/finish")
def finish(body: FinishBody) -> dict:
    if not _SESSION_ID.match(body.session_id):
        raise HTTPException(404, "No such story")
    job = jobs.create()
    job.session_id = body.session_id
    job.expected_seconds = pipeline.shown_seconds()
    _start_thread(job, lambda progress: pipeline.finish_scene(body.session_id, progress))
    return {"job_id": job.id}


def resolve_media(session_id: str, scene_dir: str, filename: str):
    if not _SESSION_ID.match(session_id) or not _SCENE_DIR.match(scene_dir) or not _MEDIA_NAME.match(filename):
        return None
    root = (config.SAVES / session_id).resolve()
    path = (root / scene_dir / filename).resolve()
    if path.parent != (root / scene_dir).resolve():
        return None
    if not path.is_file():
        return None
    return path


@app.get("/media/{session_id}/{scene_dir}/{filename}")
def media(session_id: str, scene_dir: str, filename: str) -> FileResponse:
    path = resolve_media(session_id, scene_dir, filename)
    if path is None:
        raise HTTPException(404, "Not found")
    media_type = "audio/wav" if filename.endswith(".wav") else "image/png"
    return FileResponse(path, media_type=media_type)
