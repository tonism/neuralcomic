"""Local web UI. It only listens on this machine."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neuralcomic import __version__, config, director, pipeline, residency, runtime_models, session_store, setup_tools
from neuralcomic.engines import image as image_engine
from neuralcomic.engines.llm import engine as llm
from neuralcomic.jobs import Job, Jobs
from neuralcomic.pipeline import PipelineCancelled, TurnBusy

log = logging.getLogger("neuralcomic.server")

_SCENE_DIR = re.compile(r"^s\d+$")
_MEDIA_NAME = re.compile(r"^(?:p\d+\.(?:png|wav)|music\.wav)$")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    session_store.prune_saved_stories()
    config.ensure_folder_files()
    residency.start_monitor()
    try:
        try:
            text_ready = runtime_models.active("text").present
        except KeyError:
            text_ready = False
        if text_ready:
            pipeline.roll_themes()
        yield
    finally:
        residency.stop_monitor()
        image_engine.resident.stop()


app = FastAPI(title="Neural Comic", lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=config.STATIC), name="static")


@app.exception_handler(session_store.InvalidStory)
async def invalid_story(_request: Request, exc: session_store.InvalidStory) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


def _require_story_id(session_id: str) -> None:
    if not session_store.valid_id(session_id):
        raise HTTPException(404, "No such story")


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


class StoryBody(BaseModel):
    session_id: str


class ActBody(StoryBody):
    action: str = Field(min_length=1, max_length=2000)


class SkipBody(StoryBody):
    role: str = Field(min_length=1, max_length=16)


jobs = Jobs()


def _run(job: Job, fn: Callable[[Callable], dict]) -> None:
    try:
        session = fn(partial(jobs.update, job))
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
        jobs.complete(
            job, error=str(exc) or "The scene could not be made.", session_id=getattr(exc, "session_id", None)
        )


def _submit(job: Job, fn: Callable[[Callable], dict]) -> dict:
    threading.Thread(target=_run, args=(job, fn), name=f"turn-{job.id[:8]}", daemon=True).start()
    return {"job_id": job.id}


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
    with runtime_models.model_read():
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
    _require_story_id(session_id)
    with pipeline.model_gate:
        if pipeline.blocks_delete(session_id):
            raise HTTPException(409, "This story is still being made.")
        session_store.delete_session(session_id)
    return {"ok": True}


@app.get("/api/sessions/{session_id}")
def session_detail(session_id: str) -> dict:
    _require_story_id(session_id)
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
    with pipeline.model_gate:
        try:
            with runtime_models.model_read():
                before = (runtime_models.active(body.role).id, runtime_models.active_device(body.role))
        except KeyError:
            before = ("", "")
        changed = (body.model, body.device) != before
        if body.role == "text" and pipeline.text_call_busy():
            try:
                if changed:
                    pipeline.queue_text_model(body.model, body.device)
                else:
                    pipeline.clear_queued_text()
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            return _runtime_view()
        update_hold = body.hold is not None and body.role in runtime_models.HOLDS
        try:
            if update_hold and not changed and before[0]:
                snap = runtime_models.set_hold(body.role, bool(body.hold))
            else:
                snap = runtime_models.select(body.role, body.model, body.device, hold=body.hold)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        text_changed = body.role == "text" and changed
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
        runtime_models.active("text")
        runtime_models.active_device("text")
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
        picks = (
            [(item.role, item.model, item.device) for item in body.models] if body.models else [(body.role, body.model)]
        )
        return runtime_models.start_downloads(picks)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/start")
def start(body: StartBody) -> dict:
    styles = {
        "writing_style": body.writing_style,
        "art_style": body.art_style or body.visual_style,
        "narration_style": body.narration_style,
        "music_style": body.music_style,
        "music_bpm": body.music_bpm,
    }
    # The screen already says this. Leaving the default "Starting" made the line flip away and back.
    given = director.player_styles(styles)
    detail = "Writing the styles" if director.missing_styles(given) else "Writing the world"
    job = jobs.create(detail=detail, expected_seconds=pipeline.shown_seconds())
    return _submit(job, partial(pipeline.begin_story, body.theme, styles=styles))


@app.post("/api/act")
def act(body: ActBody) -> dict:
    _require_story_id(body.session_id)
    detail = "Starting"
    dropping = pipeline.catchup_live()
    if dropping:
        pipeline.drop_catchup()
    waiting = pipeline.turn_busy()
    expect = pipeline.scene_expect(body.session_id)
    if waiting and not dropping:
        tail = pipeline.background_remaining()
        if expect is not None and tail > 0:
            expect += tail
        detail = "Finishing this scene"
    job = jobs.create(session_id=body.session_id, detail=detail, expected_seconds=expect)
    return _submit(job, partial(pipeline.take_action, body.session_id, body.action, wait=waiting))


@app.post("/api/remember")
def remember(body: StoryBody) -> dict:
    _require_story_id(body.session_id)
    return pipeline.remember_story(body.session_id)


@app.get("/api/remember/{session_id}")
def remember_status(session_id: str) -> dict:
    _require_story_id(session_id)
    return pipeline.remembering(session_id)


@app.post("/api/skip")
def skip(body: SkipBody) -> dict:
    _require_story_id(body.session_id)
    try:
        session = pipeline.skip_piece(body.session_id, body.role)
    except FileNotFoundError as exc:
        raise HTTPException(404, "No such story") from exc
    except TurnBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"session_id": session["id"]}


@app.post("/api/finish")
def finish(body: StoryBody) -> dict:
    _require_story_id(body.session_id)
    job = jobs.create(session_id=body.session_id, expected_seconds=pipeline.shown_seconds())
    return _submit(job, partial(pipeline.finish_scene, body.session_id))


def resolve_media(session_id: str, scene_dir: str, filename: str):
    if (
        not session_store.valid_id(session_id)
        or not _SCENE_DIR.fullmatch(scene_dir)
        or not _MEDIA_NAME.fullmatch(filename)
    ):
        return None
    root = config.SAVES.resolve()
    expected = root / session_id / scene_dir / filename
    path = expected.resolve()
    if path != expected:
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
