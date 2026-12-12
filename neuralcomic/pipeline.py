"""One scene: ask the model, then draw one comic page and speak the narrative.

The story is written first. A model stays up while the next one starts only
when the live memory check says both fit. The check stops whichever resident
comes back fastest. A GPU loop runs after the page.

A model the scene waits for runs first. One the scene does not wait for
starts after that, so it does not hold the opening back. A scene keeps the
models, placements, and switch it started with. A change made while it is
running, or while a model is still loading, is saved for the next scene.
"""

from __future__ import annotations

import contextvars
import logging
import secrets
import threading
import time
from pathlib import Path

from neuralcomic import config, director, residency, runtime_models, session_store, timings
from neuralcomic.engines import image as image_engine
from neuralcomic.engines import music as music_engine
from neuralcomic.engines import proc
from neuralcomic.engines import speech as speech_engine
from neuralcomic.engines.llm import engine as llm

log = logging.getLogger("neuralcomic.pipeline")

_turn_lock = threading.Lock()
_llm_lock = threading.Lock()
model_gate = threading.RLock()
_tail_lock = threading.Lock()
_tail_until = 0.0
_catchup_live = False
_text_loading = 0
_themes_guard = threading.Lock()
_themes_state = {"ready": False, "themes": [], "error": None, "busy": False, "styling": False}
_style_ticket = 0

REMEMBERING = "Remembering earlier scenes"


class TurnBusy(RuntimeError):
    pass


def _begin_scene(session_id: str | None, *, fresh: bool, wait: bool = False) -> None:
    """Own the turn and freeze the models this scene will use.

    A choice made while narration or music is still catching up waits for
    that work to finish, then starts. The loading bar already includes it.
    """

    def claim() -> None:
        _enter_turn(session_id, fresh=fresh)
        runtime_models.pin_scene(runtime_models.scene_choice())
        residency.set_phase("write")

    if wait:
        _turn_lock.acquire()
        with model_gate:
            if _text_loading:
                _turn_lock.release()
                raise TurnBusy("The story model is still loading.")
            try:
                claim()
            except Exception:
                _turn_lock.release()
                raise
    else:
        with model_gate:
            if _text_loading:
                raise TurnBusy("The story model is still loading.")
            if not _turn_lock.acquire(blocking=False):
                raise TurnBusy("A scene is already being made.")
            try:
                claim()
            except Exception:
                _turn_lock.release()
                raise
    try:
        _use_scene_tactic()
    except Exception:
        runtime_models.clear_scene_pin()
        _leave_turn()
        _turn_lock.release()
        raise


def _use_scene_tactic() -> None:
    """Keep a server that is already up.

    The memory check decides who leaves, at the moment the next model
    starts. Closing the art server here used to follow a plan made from
    file sizes, and that plan stayed wrong once another program moved.
    """
    return


def _end_scene() -> None:
    """Save choices for the next scene. Leave resident models to that scene."""
    _clear_background()
    residency.set_phase("idle")
    runtime_models.clear_scene_pin()
    try:
        flush_queued_text(ignore_turn=True)
    finally:
        _leave_turn()
        _turn_lock.release()


def reserve_text_load() -> None:
    """Hold the story model until this load finishes. A scene waits its turn."""
    global _text_loading
    with model_gate:
        _text_loading += 1


def release_text_load() -> None:
    """Finish a story-model load, then apply a choice that arrived during it."""
    global _text_loading
    with model_gate:
        _text_loading = max(0, _text_loading - 1)
        settled = _text_loading == 0 and not _turn_lock.locked()
    if settled:
        flush_queued_text()


class PipelineCancelled(RuntimeError):
    pass


_active_id: str | None = None


def _raise_if_cancelled() -> None:
    if proc.cancelled():
        raise PipelineCancelled("cancelled")


def turn_busy() -> bool:
    return _turn_lock.locked()


def spawn(name: str, target, *args) -> threading.Thread:
    """Start work that keeps the models the scene opened with."""
    context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(target, *args), name=name)
    worker.start()
    return worker


def themes_busy() -> bool:
    with _themes_guard:
        return bool(_themes_state["busy"])


def styles_busy() -> bool:
    with _themes_guard:
        return bool(_themes_state["styling"])


_text_queue_lock = threading.Lock()
_queued_text: tuple[str, str, bool] | None = None


def text_call_busy() -> bool:
    """The story model is inside a request, or a scene still owns the turn."""
    if themes_busy() or styles_busy() or turn_busy() or _llm_lock.locked() or _text_loading:
        return True
    return _story_gap.running()


def queue_text_model(model_id: str, device: str) -> None:
    """Keep the next story model until the request that is using this one ends."""
    runtime_models.require_choice("text", model_id, device)
    refresh = themes_busy() or styles_busy()
    global _queued_text
    with _text_queue_lock:
        if _queued_text is not None and _queued_text[2]:
            refresh = True
        _queued_text = (model_id, device, refresh)
    # A world list or a style line can sit inside a slow story model for
    # minutes. The menu has already accepted the next model, so that request
    # has to stop.
    if refresh and not turn_busy():
        _abandon_theme_styles()
        llm.interrupt()


def queued_text() -> tuple[str, str, bool] | None:
    with _text_queue_lock:
        return _queued_text


def clear_queued_text() -> None:
    global _queued_text
    with _text_queue_lock:
        _queued_text = None


def flush_queued_text(*, ignore_turn: bool = False) -> None:
    """Start a story model that was chosen while another request was still running."""
    global _queued_text
    if proc.closing():
        with _text_queue_lock:
            _queued_text = None
        return
    with _text_queue_lock:
        pending = _queued_text
        _queued_text = None
    if pending is None:
        return
    still_busy = themes_busy() or styles_busy() or _llm_lock.locked() or _text_loading
    if not ignore_turn:
        still_busy = still_busy or turn_busy() or _story_gap.running()
    if still_busy:
        with _text_queue_lock:
            if _queued_text is None:
                _queued_text = pending
            elif pending[2]:
                model_id, device, _refresh = _queued_text
                _queued_text = (model_id, device, True)
        return
    model_id, device, refresh = pending
    try:
        current = (runtime_models.active("text").id, runtime_models.active_device("text"))
    except KeyError:
        current = ("", "")
    if (model_id, device) != current:
        try:
            runtime_models.select("text", model_id, device)
        except ValueError:
            log.exception("queued story model was not applied")
            return
        llm.stop()
        reserve_text_load()
        try:
            try:
                warm_text_model(block=True)
            except Exception:
                log.exception("queued story model did not start")
                return
        finally:
            release_text_load()
    if refresh:
        roll_themes()
    else:
        offer_themes()


def warm_text_model(*, block: bool = False) -> None:
    _warm_text_model(block=block)


def cancelled() -> bool:
    return proc.cancelled()


def blocks_delete(session_id: str) -> bool:
    if _turn_lock.locked() and _active_id == session_id:
        return True
    return _story_gap.folding(session_id)


def scene_key() -> str:
    """The story, page, voice, and music models, each with the placement in use.

    A seat with nothing chosen yet counts as none. The opening estimate asks
    before the scene pins that seat, and an empty choice must not refuse the start.
    """
    parts = []
    for role in ("text", "image", "voice", "music"):
        try:
            model_id = runtime_models.active(role).id
            device = runtime_models.active_device(role)
        except KeyError:
            model_id, device = "none", "cpu"
        parts.append(f"{role}:{model_id}:{device}")
    return "|".join(parts)


def until_shown(
    scene: float | None,
    image: float,
    voice: float,
    hold_image: bool,
    hold_audio: bool,
    music: float = 0.0,
    hold_music: bool = False,
    music_after: bool = False,
) -> float | None:
    """How long until the scene opens.

    The page, the narration, and a CPU loop share one moment when the scene
    waits for them. A GPU loop follows a page the scene is waiting for, and
    shares the moment with the narration when the page is not waited for.
    Anything the scene does not wait for starts after the opening, so that
    tail is taken back off the sample.
    """
    if scene is None:
        return None
    image = max(0.0, float(image))
    voice = max(0.0, float(voice))
    music = max(0.0, float(music))
    held_image = image if hold_image else 0.0
    held_voice = voice if hold_audio else 0.0
    held_music = music if hold_music else 0.0
    free_image = 0.0 if hold_image else image
    free_voice = 0.0 if hold_audio else voice
    free_music = 0.0 if hold_music else music
    if music_after and hold_music and hold_image:
        blocking = max(held_voice, held_image + held_music)
    elif music_after and hold_music:
        blocking = max(held_voice, held_music)
    else:
        beside = held_music if not music_after else 0.0
        blocking = max(held_image, held_voice, beside)
    if music_after and not hold_music and not hold_image:
        deferred = max(free_voice, free_image + free_music)
    elif music_after and not hold_music:
        deferred = max(free_voice, free_music)
    else:
        beside = free_music if not music_after else 0.0
        deferred = max(free_image, free_voice, beside)
    opened = float(scene) - deferred
    if opened <= 1:
        return None
    return opened


def _media_seconds(role: str) -> float:
    try:
        option = runtime_models.active(role)
        device = runtime_models.active_device(role)
    except KeyError:
        return 0.0
    if option.engine == "none":
        return 0.0
    clock = timings.clock(role, option.id, device)
    step = clock["step_seconds"] or 0.0
    # A page model that is already up pays the draw. A cold start pays the load too.
    if role == "image" and clock["work_seconds"] and image_engine.resident.holding(option, device):
        return float(clock["work_seconds"])
    return step


def _writing_seconds() -> float | None:
    """How long the story takes once its model is already up."""
    try:
        choice = runtime_models.active("text")
        device = runtime_models.active_device("text")
    except KeyError:
        return None
    work = timings.clock("text", choice.id, device)["work_seconds"]
    if not work or work <= 0:
        return None
    return float(work)


def _held_step(role: str) -> float:
    """Time a seat adds before the next choice. A seat that does not hold the scene adds none."""
    if not runtime_models.holds(role):
        return 0.0
    return _media_seconds(role)


def _blocking_span(image: float, voice: float, music: float, music_after: bool) -> float:
    """How long the held pieces take together, after the story is written.

    Each argument is already zero when that seat does not hold the scene.
    A GPU loop follows the page. A CPU loop shares the page's moment.
    """
    image = max(0.0, float(image))
    voice = max(0.0, float(voice))
    music = max(0.0, float(music))
    if music_after and music and image:
        return max(voice, image + music)
    if music_after and music:
        return max(voice, music)
    beside = music if not music_after else 0.0
    return max(image, voice, beside)


def _music_after_page() -> bool:
    """A GPU loop waits for the page. A CPU loop, or no loop, does not."""
    try:
        option = runtime_models.active("music")
        device = runtime_models.active_device("music")
    except KeyError:
        return False
    return option.engine != "none" and device != "cpu"


def _image_cold_load() -> float:
    """The art startup still ahead when that server is not already up.

    A warm sample never paid this. The schedule can say the art model may
    stay loaded while the process itself has already left.
    """
    try:
        option = runtime_models.active("image")
        device = runtime_models.active_device("image")
    except KeyError:
        return 0.0
    if option.engine == "none":
        return 0.0
    if image_engine.resident.holding(option, device):
        return 0.0
    load = timings.clock("image", option.id, device)["load_seconds"]
    return float(load or 0.0)


def shown_seconds() -> float | None:
    """How long until the next choice can be clicked.

    The story is always on this bar. A page, narration, or loop is on it
    only when the scene waits for that piece. A model that is already in
    memory does not add its startup. Narration and music that keep going
    after the choices appear are not on this bar. A bad estimate leaves the
    bar blank. It must not stop the scene from starting.
    """
    try:
        return _shown_seconds()
    except Exception:
        log.exception("could not estimate the scene")
        return None


def _shown_seconds() -> float | None:
    writing = _writing_seconds()
    held = tuple(role for role in ("image", "voice", "music") if runtime_models.holds(role))
    if writing is not None and all(_media_seconds(role) > 0 for role in held):
        total = writing + _blocking_span(
            _held_step("image"),
            _held_step("voice"),
            _held_step("music"),
            _music_after_page(),
        )
        if total <= 1:
            return None
        return total
    opened = until_shown(
        timings.average(scene_key()),
        _media_seconds("image"),
        _media_seconds("voice"),
        runtime_models.holds("image"),
        runtime_models.holds("voice"),
        _media_seconds("music"),
        runtime_models.holds("music"),
        _music_after_page(),
    )
    if opened is None:
        return None
    extra = _image_cold_load() if runtime_models.holds("image") else 0.0
    total = float(opened) + extra
    if total <= 1:
        return None
    return total


def tail_seconds(image: float, voice: float, music: float, music_after: bool) -> float:
    """How long the pieces still running will take after the choices are up.

    A GPU loop starts once the page and the narration have joined.
    A CPU loop is already running beside them.
    """
    image = max(0.0, float(image))
    voice = max(0.0, float(voice))
    music = max(0.0, float(music))
    if music_after:
        return max(image, voice) + music
    return max(image, voice, music)


def _piece_left(role: str, started: float | None, needed: bool, done: bool) -> float:
    if not needed or done:
        return 0.0
    step = _media_seconds(role)
    if step <= 0 or started is None:
        return float(step)
    return max(0.0, float(step) - (time.monotonic() - started))


def _arm_background(seconds: float) -> None:
    """Remember when the catch-up work should be finished."""
    global _tail_until, _catchup_live
    with _tail_lock:
        _catchup_live = True
        seconds = max(0.0, float(seconds))
        _tail_until = time.monotonic() + seconds if seconds > 0 else 0.0


def _clear_background() -> None:
    global _tail_until, _catchup_live
    with _tail_lock:
        _tail_until = 0.0
        _catchup_live = False
    proc.clear_catchup_drop()


def catchup_live() -> bool:
    """True after the scene has opened and a page, narration, or loop is still running."""
    with _tail_lock:
        return _catchup_live


def drop_catchup() -> None:
    """Stop the page and narration the player left by choosing the next scene.

    The music cue keeps going, and so does the story model. The picture server
    stays up unless it is in the middle of this page, and then that draw stops.
    """
    if not catchup_live():
        return
    proc.request_catchup_drop()
    keep: set[int] = set()
    for holder in (getattr(llm, "_proc", None), getattr(image_engine.resident, "_proc", None)):
        if holder is not None and holder.poll() is None and holder.pid:
            keep.add(int(holder.pid))
    proc.stop_except(keep)


def background_remaining() -> float:
    """Seconds of narration or music still ahead of a choice made during catch-up."""
    with _tail_lock:
        if _tail_until <= 0:
            return 0.0
        return max(0.0, _tail_until - time.monotonic())


def compact_key() -> str:
    """The text model and placement. Compaction does not load the page or the voice."""
    return f"{runtime_models.active('text').id}:{runtime_models.active_device('text')}"


def remembering(session_id: str) -> dict:
    active = _story_gap.folding(session_id)
    return {
        "active": active,
        "detail": REMEMBERING,
        "started": _story_gap.started_at() if active else None,
        "expected_seconds": timings.compact_average(compact_key()),
    }


def _story_reload() -> float:
    """How long the next scene spends starting the story model, when it is not already up."""
    try:
        choice = runtime_models.active("text")
        device = runtime_models.active_device("text")
    except KeyError:
        return 0.0
    if llm.running_choice() == (choice.id, device):
        return 0.0
    return timings.load_average("text", choice.id, device) or 0.0


def _remember_writing(started: float) -> None:
    choice = runtime_models.active("text")
    timings.remember_work(
        "text",
        choice.id,
        runtime_models.active_device("text"),
        time.monotonic() - started,
    )


def scene_expect(session_id: str) -> float | None:
    """How long this action should take for the models and placements in use.

    None means there is no sample for this selection, or a fold is still
    required and that text model has never finished a timed summary.
    The scene sample starts once the story model is up, so a reload is added
    when that model is not already running. The bar's clock is not restarted
    after that reload.
    """
    scene = shown_seconds()
    reload = _story_reload()
    if scene is not None and reload:
        scene += reload
    folding = _story_gap.folding(session_id)
    try:
        session = session_store.load(session_id)
    except FileNotFoundError:
        return None if folding else scene
    batches = _pending_batches(session)
    if batches == 0 and not folding:
        return scene
    if batches == 0:
        batches = 1
    compact = timings.compact_average(compact_key())
    if scene is None or compact is None:
        return None
    return scene + compact * batches


def remember_story(session_id: str) -> dict:
    """Warm the text model, and fold older scenes while the player is choosing."""
    _settle_story(session_id)
    return remembering(session_id)


def cancel() -> None:
    proc.request_cancel()
    llm.interrupt()


def settle_cancel() -> None:
    """An abort applies to the scene that was running, and then ends.

    Leaving the title screen sets the abort so that scene will stop. The
    flag used to stay set, and the next story-model load refused with
    "cancelled".
    """
    if proc.closing() or turn_busy():
        return
    proc.clear_cancel()


def shutdown() -> None:
    """Stop the tools this window started. Closing the window calls this."""
    proc.request_close()
    llm.interrupt()
    llm.release()
    image_engine.resident.release()
    proc.stop_children()


def _enter_turn(session_id: str | None, *, fresh: bool) -> None:
    global _active_id
    if fresh:
        proc.clear_cancel()
    _active_id = session_id


def _leave_turn() -> None:
    global _active_id
    _active_id = None


def _apply_scene_state(session: dict, scene: dict) -> None:
    session["state"] = director.apply_state(
        session.get("state") or [],
        scene.pop("state_add", []),
        scene.pop("state_remove", []),
    )


def _require_assets() -> None:
    missing = config.missing_assets()
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Models are not ready: {joined}. Download them from the model menu. Details are in neuralcomic.log."
        )


def _invoke(parser, data: dict, *, allow_repeat: bool):
    if allow_repeat:
        return parser(data, allow_repeat=True)
    return parser(data)


def _prepared_scene(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    theme: str,
    writing: str = "",
):
    """Use a model's own scene temperature and closing reminder when it has them."""
    try:
        model = runtime_models.active("text")
    except KeyError:
        return messages, temperature
    if model.temperature is not None:
        temperature = model.temperature
    if model.line:
        messages = director.with_line(messages, model.line)
    if model.remind and theme.strip():
        messages = director.with_remind(messages, theme, writing)
    return messages, temperature


def _complete_json(
    messages: list[dict[str, str]],
    parser,
    temperature: float = 0.8,
    schema: dict | None = None,
    schema_name: str = "reply",
    presence_penalty: float | None = None,
):
    last_error = "unreadable reply"
    conversation = messages
    shaped = director.response_format(schema, schema_name) if schema is not None else None
    for attempt in range(2):
        raw = llm.chat(
            conversation,
            temperature=temperature,
            presence_penalty=presence_penalty,
            response_format=shaped,
        )
        try:
            data = director.extract_json(raw)
        except ValueError as exc:
            last_error = str(exc)
            log.warning("scene JSON rejected: %s", last_error)
            conversation = director.repair_messages(conversation, last_error, raw)
            continue
        try:
            return _invoke(parser, data, allow_repeat=False)
        except director.RetryOnce as exc:
            last_error = str(exc)
            log.warning("scene JSON rejected: %s", last_error)
            if attempt == 0:
                conversation = director.repair_messages(conversation, last_error, raw)
                continue
            log.warning("keeping the reply after it failed the same check again")
            return _invoke(parser, data, allow_repeat=True)
        except ValueError as exc:
            last_error = str(exc)
            log.warning("scene JSON rejected: %s", last_error)
            conversation = director.repair_messages(conversation, last_error, raw)
    raise RuntimeError(f"the scene did not come back as usable JSON ({last_error})")


def _pending_batches(session: dict) -> int:
    start = int(session.get("summarized_through") or 0)
    total = len(session.get("scenes") or [])
    count = 0
    while count < 8:
        end = director.fold_end(total, start, config.KEEP_VERBATIM, config.FOLD_BATCH)
        if end is None:
            break
        count += 1
        start = end
    return count


def _needs_fold(session: dict) -> bool:
    return (
        director.fold_end(
            len(session.get("scenes") or []),
            int(session.get("summarized_through") or 0),
            config.KEEP_VERBATIM,
            config.FOLD_BATCH,
        )
        is not None
    )


def _compress_if_needed(session: dict) -> None:
    """Fold one batch of older scenes into story_so_far.

    A short or failed summary leaves those scenes verbatim. Cancelling
    still stops the turn that is waiting on this call.
    """
    start = int(session.get("summarized_through") or 0)
    end = director.fold_end(
        len(session.get("scenes") or []),
        start,
        config.KEEP_VERBATIM,
        config.FOLD_BATCH,
    )
    if end is None:
        return
    chunk = session["scenes"][start:end]
    bible = session.get("bible") or {}
    writing = str(bible.get("writing_style") or bible.get("tone") or "")
    messages = director.summary_messages(session.get("story_so_far") or "", chunk, writing)
    started = time.monotonic()
    try:
        raw = llm.chat(messages, max_tokens=800, temperature=0.3, allow_truncated=True)
    except Exception as exc:
        if _player_cancelled(exc) or proc.cancelled():
            raise PipelineCancelled("cancelled") from exc
        log.exception("story summary failed; older scenes stay in memory for now")
        return
    if not director.store_summary(session, raw, end):
        log.warning("story summary was empty; older scenes stay in memory for now")
        return
    folder = session_store.directory(session["id"])
    if not folder.is_dir():
        return
    timings.remember_compact(time.monotonic() - started, compact_key())
    session_store.save(session)


def _fold_ready_batches(session: dict, *, required: bool = False) -> None:
    """Fold every full batch that is waiting.

    The pause between scenes tries once and retries once. The next action
    tries that same pair again, and a miss there stops the scene.
    """
    while _needs_fold(session):
        before = int(session.get("summarized_through") or 0)
        _story_gap.mark_started()
        for _ in range(2):
            _compress_if_needed(session)
            if int(session.get("summarized_through") or 0) != before:
                break
        if int(session.get("summarized_through") or 0) == before:
            if required:
                raise RuntimeError("The earlier scenes could not be folded into memory.")
            return


class _StoryGap:
    """Text-model work that belongs to the pause after a scene.

    The model stays warm for the next scene. Every four scenes, the four
    that just left the verbatim window are summarized here, while choices
    are still on screen. A scene that is being drawn keeps the GPU, so this
    waits that out.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._thread: threading.Thread | None = None
        self._session_id: str | None = None
        self._folding = False
        self._started: float | None = None

    def mark_started(self) -> None:
        with self._guard:
            self._started = time.time()

    def started_at(self) -> float | None:
        with self._guard:
            return self._started

    def running(self) -> bool:
        with self._guard:
            thread = self._thread
            return thread is not None and thread.is_alive() and thread is not threading.current_thread()

    def folding(self, session_id: str) -> bool:
        with self._guard:
            alive = self._thread is not None and self._thread.is_alive()
            return bool(alive and self._session_id == session_id and self._folding)

    def start(self, session_id: str, *, fold: bool) -> None:
        with self._guard:
            if self._thread is not None and self._thread.is_alive() and self._session_id == session_id:
                if fold:
                    self._folding = True
                return
            self._session_id = session_id
            self._folding = fold
            self._thread = threading.Thread(
                target=self._run,
                args=(session_id,),
                name="remember",
                daemon=True,
            )
            self._thread.start()

    def _run(self, session_id: str) -> None:
        try:
            while True:
                with self._guard:
                    if self._session_id != session_id:
                        return
                if not session_store.directory(session_id).is_dir():
                    return
                with _llm_lock:
                    if _turn_lock.locked():
                        pass
                    else:
                        self._work(session_id)
                        return
                time.sleep(0.05)
        finally:
            with self._guard:
                if self._session_id == session_id:
                    self._folding = False
            flush_queued_text()

    def _work(self, session_id: str) -> None:
        if proc.cancelled():
            return
        try:
            llm.start()
        except Exception:
            log.exception("text model did not warm up for the next scene")
            return
        try:
            session = session_store.load(session_id)
        except FileNotFoundError:
            return
        scenes = session.get("scenes") or []
        if not scenes or scenes[-1].get("ended"):
            return
        try:
            _fold_ready_batches(session)
        except PipelineCancelled:
            log.info("story summary cancelled")


_story_gap = _StoryGap()


def _settle_story(session_id: str) -> None:
    try:
        session = session_store.load(session_id)
    except FileNotFoundError:
        return
    scenes = session.get("scenes") or []
    if not scenes or scenes[-1].get("ended"):
        return
    _story_gap.start(session_id, fold=_needs_fold(session))


def piece_skipped(panel: dict, flag: str, engine_skips: bool) -> bool:
    """True when this piece is off, or the player already left it out."""
    return engine_skips or bool(panel.get(flag))


def phase_work(*, page: bool, narration: bool, music: bool, music_on_card: bool) -> list[tuple[str, list[str]]]:
    """The draw phase, then the score phase.

    The page and the narration share the draw. A loop that needs the card
    is the score, and it starts only after the draw has finished. A CPU
    loop stays in the draw.
    """
    draw: list[str] = []
    if page:
        draw.append("page")
    if narration:
        draw.append("narration")
    if music and not music_on_card:
        draw.append("music")
    steps: list[tuple[str, list[str]]] = []
    if draw:
        steps.append(("draw", draw))
    if music and music_on_card:
        steps.append(("score", ["music"]))
    return steps


def scene_waits(
    need_image: bool,
    need_audio: bool,
    hold_image: bool,
    hold_audio: bool,
    image_done: bool,
    audio_done: bool,
    need_music: bool = False,
    hold_music: bool = False,
    music_done: bool = True,
) -> bool:
    """True while a held page, narration, or loop is still unfinished."""
    if need_image and hold_image and not image_done:
        return True
    if need_audio and hold_audio and not audio_done:
        return True
    if need_music and hold_music and not music_done:
        return True
    return False


def _joined(parts: list[str]) -> str:
    if len(parts) <= 1:
        return parts[0] if parts else ""
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


def catchup_tracks(*, page=None, narration=None, music=None) -> dict:
    """Wall-clock progress for each piece still running after the scene opens.

    A piece is (started unix time or None, expected seconds). None means
    that piece is not running.
    """
    tracks = {}
    for name, piece in (("page", page), ("narration", narration), ("music", music)):
        if piece is None:
            continue
        started, expected = piece
        seconds = float(expected) if expected and float(expected) > 1 else None
        tracks[name] = {"started": started, "expected_seconds": seconds}
    return tracks


def _catchup_detail(
    need_image: bool,
    need_audio: bool,
    image_done: bool,
    audio_done: bool,
    need_music: bool = False,
    music_done: bool = True,
) -> str:
    """What is still running after the scene has opened."""
    parts = []
    if need_image and not image_done:
        parts.append("the page")
    if need_audio and not audio_done:
        parts.append("the narration")
    if need_music and not music_done:
        parts.append("the music")
    if parts == ["the page"]:
        return "The scene is open. The page is still being drawn."
    if parts == ["the narration"]:
        return "The scene is open. The narration is still being recorded."
    if parts == ["the music"]:
        return "The scene is open. The music is still being composed."
    if not parts:
        return "The scene is ready"
    return f"The scene is open. {_joined(parts)} are still on their way."


def _media_detail(need_image: bool, need_audio: bool, need_music: bool = False, *, done: bool) -> str:
    """The work sharing this moment. A GPU loop is a later moment, so it is named on its own."""
    if done:
        if need_image and need_audio and need_music:
            return "The page, narration, and music are ready"
        if need_image and need_audio:
            return "The page and narration are ready"
        if need_image and need_music:
            return "The page and music are ready"
        if need_audio and need_music:
            return "The narration and music are ready"
        if need_image:
            return "The page is ready"
        if need_audio:
            return "The narration is ready"
        if need_music:
            return "The music is ready"
        return "The scene is ready"
    parts = []
    if need_image:
        parts.append("drawing the page")
    if need_audio:
        parts.append("recording the narration")
    if need_music:
        parts.append("composing the music")
    if not parts:
        return "The scene is ready"
    line = _joined(parts)
    return line[0].upper() + line[1:]


def _player_cancelled(exc: BaseException) -> bool:
    return isinstance(exc, PipelineCancelled) or str(exc) == "cancelled"


# The first narration can be a whole page. Later scenes only need a short
# piece of that voice. Twelve seconds is the length the shared sample used.
NARRATOR_SAMPLE_SECONDS = 12


def _game_narrator(session: dict) -> tuple[Path, Path]:
    root = session_store.directory(session["id"])
    return root / "narrator.wav", root / "narrator.txt"


def _wav_seconds(path: Path) -> float:
    import wave

    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate() or 1
        return handle.getnframes() / rate


def _clip_wav(source: Path, dest: Path, seconds: float) -> None:
    import wave

    with wave.open(str(source), "rb") as handle:
        rate = handle.getframerate() or 1
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        take = min(handle.getnframes(), int(seconds * rate))
        frames = handle.readframes(take)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(frames)


def _stored_narrator(session: dict) -> tuple[Path, str] | None:
    wav, _text_path = _game_narrator(session)
    if not speech_engine.audio_ready(wav):
        return None
    if _wav_seconds(wav) > NARRATOR_SAMPLE_SECONDS + 0.05:
        _clip_wav(wav, wav, NARRATOR_SAMPLE_SECONDS)
    return wav, ""


def _heard_narrator(session: dict) -> tuple[Path, str] | None:
    """A narration this game already played, when the saved voice clip is gone."""
    root = session_store.directory(session["id"])
    for index, scene in enumerate(session.get("scenes") or []):
        prose = str(scene.get("prose") or "").strip()
        wav = root / f"s{index}" / "p0.wav"
        if prose and speech_engine.audio_ready(wav):
            return wav, prose
    return None


def _remember_narrator(session: dict, wav: Path, prose: str) -> None:
    dest, _text_path = _game_narrator(session)
    _clip_wav(wav, dest, NARRATOR_SAMPLE_SECONDS)


def _render(session: dict, scene_index: int, progress, *, start_clock: bool = False) -> None:
    residency.set_phase("draw")
    scene = session["scenes"][scene_index]
    bible = session["bible"]
    folder = session_store.scene_dir(session["id"], scene_index)
    panel = scene["panels"][0]
    image_path = folder / "p0.png"
    audio_path = folder / "p0.wav"
    relative_image = f"s{scene_index}/p0.png"
    relative_audio = f"s{scene_index}/p0.wav"
    reference = None
    image_choice = runtime_models.active("image")
    if image_choice.carries and director.should_carry_page(session["scenes"][:scene_index], bool(scene.get("fresh_page"))):
        earlier = session_store.scene_dir(session["id"], scene_index - 1) / "p0.png"
        if image_engine.image_ready(earlier):
            reference = earlier
    scene["page_carry"] = reference is not None
    _raise_if_cancelled()
    # The story is already written. The page, the narration, and a CPU loop
    # share the wait when the scene is held for them. A piece that is not
    # held starts after that wait, so it does not slow the opening. A GPU
    # loop still needs the card to itself. None skips that piece.
    music_path = folder / "music.wav"
    relative_music = f"s{scene_index}/music.wav"
    skip_image = piece_skipped(panel, "skip_image", runtime_models.active("image").engine == "none")
    skip_audio = piece_skipped(panel, "skip_audio", runtime_models.active("voice").engine == "none")
    music_choice = runtime_models.active("music")
    # The weights can be chosen before the generator program is installed.
    # A scene still opens. It keeps whatever loop is already playing.
    skip_music = piece_skipped(
        panel,
        "skip_music",
        music_choice.engine == "none" or (
            music_choice.engine == "acestep" and not music_engine.music_program_ready(music_choice.id)
        ),
    )
    if music_choice.engine == "acestep" and skip_music:
        log.warning("music model is selected, and the ACE-Step program is not installed")
    if skip_image:
        panel["skip_image"] = True
        panel.pop("image", None)
    if skip_audio:
        panel["skip_audio"] = True
        panel.pop("audio", None)
    if skip_music:
        panel["skip_music"] = True
        panel.pop("music", None)
    if skip_image or skip_audio or skip_music:
        session_store.save(session)
    changed = False
    if not skip_image and image_engine.claim_finished_page(image_path):
        if panel.get("image") != relative_image:
            panel["image"] = relative_image
            changed = True
        need_image = False
    else:
        need_image = not skip_image
    if not skip_audio and speech_engine.audio_ready(audio_path):
        if panel.get("audio") != relative_audio:
            panel["audio"] = relative_audio
            changed = True
        need_audio = False
    else:
        need_audio = not skip_audio
    if not skip_music and speech_engine.audio_ready(music_path) and music_engine.take_is_audible(music_path):
        if panel.get("music") != relative_music:
            panel["music"] = relative_music
            changed = True
        need_music = False
    else:
        if not skip_music and music_path.is_file() and not music_engine.take_is_audible(music_path):
            music_path.unlink(missing_ok=True)
        need_music = not skip_music
    if changed:
        session_store.save(session)
    hold_image = runtime_models.holds("image")
    hold_audio = runtime_models.holds("voice")
    hold_music = runtime_models.holds("music")
    try:
        music_device = runtime_models.active_device("music")
    except KeyError:
        music_device = "gpu"
    # The page and the narration are the draw phase. A GPU or mixed loop is
    # the score phase after that. A CPU loop stays in the draw.
    music_on_card = music_device != "cpu"
    music_after_page = need_music and music_on_card
    told = False
    opened = False
    outcome: dict[str, dict] = {}
    starts = {"image": None, "audio": None, "music": None}
    walls = {"image": None, "audio": None, "music": None}

    def mark(slot: str) -> None:
        if starts[slot] is None:
            starts[slot] = time.monotonic()
            walls[slot] = time.time()

    def live_tracks() -> dict:
        page_done_now = not need_image or "image" in outcome
        audio_done_now = not need_audio or "audio" in outcome
        music_done_now = not need_music or "music" in outcome
        return catchup_tracks(
            page=None if page_done_now else (walls["image"], _media_seconds("image")),
            narration=None if audio_done_now else (walls["audio"], _media_seconds("voice")),
            music=None if music_done_now else (walls["music"], _media_seconds("music")),
        )

    def open_detail() -> str:
        return _catchup_detail(
            need_image,
            need_audio,
            not need_image or "image" in outcome,
            not need_audio or "audio" in outcome,
            need_music,
            not need_music or "music" in outcome,
        )

    def announce(detail: str) -> None:
        nonlocal told
        if opened:
            progress(
                "reading",
                open_detail(),
                0,
                1,
                visible=True,
                session_id=session["id"],
                tracks=live_tracks(),
            )
            return
        progress("frame", detail, 0, 1, clock=start_clock and not told, tracks=live_tracks())
        told = True

    if need_image or need_audio or (need_music and not music_after_page):
        announce(_media_detail(need_image, need_audio, need_music and not music_after_page, done=False))
    errors: list[BaseException] = []
    gate = threading.Lock()

    def arm_tail() -> None:
        _arm_background(
            tail_seconds(
                _piece_left("image", starts["image"], need_image, not need_image or "image" in outcome),
                _piece_left("voice", starts["audio"], need_audio, not need_audio or "audio" in outcome),
                _piece_left("music", starts["music"], need_music, not need_music or "music" in outcome),
                music_after_page,
            )
        )

    def publish(name: str, result: dict) -> None:
        nonlocal opened
        with gate:
            outcome[name] = result
            if result.get("skip"):
                flag = {"image": "skip_image", "audio": "skip_audio", "music": "skip_music"}[name]
                key = {"image": "image", "audio": "audio", "music": "music"}[name]
                panel[flag] = True
                panel.pop(key, None)
                if name == "image":
                    image_engine._discard_partials(image_engine.partial_image_path(image_path))
                elif name == "music":
                    music_path.unlink(missing_ok=True)
                else:
                    audio_path.unlink(missing_ok=True)
            elif name == "image":
                panel["image"] = result["image"]
                if result.get("seed") is not None:
                    panel["seed"] = result["seed"]
            elif name == "music":
                panel["music"] = result["music"]
            else:
                panel["audio"] = result["audio"]
                if "narration" in result:
                    panel["narration"] = result["narration"]
            session_store.save(session)
            image_done = not need_image or "image" in outcome
            audio_done = not need_audio or "audio" in outcome
            music_done = not need_music or "music" in outcome
            waiting = scene_waits(
                need_image,
                need_audio,
                hold_image,
                hold_audio,
                image_done,
                audio_done,
                need_music,
                hold_music,
                music_done,
            )
            if waiting:
                return
            if not opened:
                opened = True
                if not (image_done and audio_done and music_done):
                    arm_tail()
            if image_done and audio_done and music_done:
                return
            progress(
                "reading",
                open_detail(),
                0,
                1,
                visible=True,
                session_id=session["id"],
                tracks=live_tracks(),
            )

    def remember(name: str, work) -> None:
        try:
            result = work()
        except proc.CatchupDropped:
            if name != "music" and name not in outcome:
                publish(name, {"skip": True})
            return
        except BaseException as exc:
            if name != "music" and proc.catchup_dropped() and not proc.cancelled():
                if name not in outcome:
                    publish(name, {"skip": True})
                return
            errors.append(exc)
            # Stop the other worker without marking the scene as a player cancel.
            # A player cancel is the only case the loading screen should stay quiet.
            if not proc.cancelled():
                proc.stop_children()
            return
        publish(name, result)

    def draw() -> dict:
        mark("image")
        if proc.catchup_dropped():
            raise proc.CatchupDropped()
        if image_engine.claim_finished_page(image_path):
            return {"image": relative_image, "seed": panel.get("seed")}
        _raise_if_cancelled()
        seed = image_engine.render_panel(
            bible,
            panel["image_prompt"],
            image_path,
            reference=reference,
        )
        return {"image": relative_image, "seed": seed}

    def speak() -> dict:
        mark("audio")
        if proc.catchup_dropped():
            raise proc.CatchupDropped()
        if speech_engine.audio_ready(audio_path):
            return {"audio": relative_audio}
        _raise_if_cancelled()
        style = str(bible.get("narration_style") or "")
        sample = None
        sample_text = ""
        invented = False
        if runtime_models.active("voice").engine == "voxcpm2":
            carried = _stored_narrator(session)
            if carried is None:
                heard = _heard_narrator(session)
                if heard is None:
                    invented = True
                else:
                    _remember_narrator(session, heard[0], heard[1])
                    carried = _stored_narrator(session)
            if carried is not None:
                sample, sample_text = carried
                style = ""
        speech_engine.synthesize(
            scene["prose"],
            audio_path,
            style=style,
            sample=sample,
            sample_text=sample_text,
        )
        if invented:
            _remember_narrator(session, audio_path, scene["prose"])
        return {"audio": relative_audio, "narration": scene["prose"]}

    def score() -> dict:
        mark("music")
        if speech_engine.audio_ready(music_path) and music_engine.take_is_audible(music_path):
            return {"music": relative_music}
        if music_path.is_file():
            music_path.unlink(missing_ok=True)
        if music_after_page:
            announce("Composing the music")
        _raise_if_cancelled()
        if music_after_page and music_engine.cue_loads_model(session, scene_index):
            residency.set_phase("score")
        try:
            music_engine.prepare_cue(session, scene_index, music_path)
        except RuntimeError as exc:
            text = str(exc)
            if text in {"cancelled", "The music came out silent."}:
                raise
            raise RuntimeError("The music could not be composed.") from exc
        return {"music": relative_music}

    image_done = not need_image
    audio_done = not need_audio
    music_done = not need_music
    if not scene_waits(
        need_image,
        need_audio,
        hold_image,
        hold_audio,
        image_done,
        audio_done,
        need_music,
        hold_music,
        music_done,
    ) and (need_image or need_audio or need_music):
        opened = True
        if need_image:
            mark("image")
        if need_audio:
            mark("audio")
        if need_music and not music_after_page:
            mark("music")
        arm_tail()
        progress(
            "reading",
            _catchup_detail(need_image, need_audio, image_done, audio_done, need_music, music_done),
            0,
            1,
            visible=True,
            session_id=session["id"],
            tracks=live_tracks(),
        )
    def launch(thread_name: str, slot: str, fn) -> threading.Thread:
        return spawn(thread_name, remember, slot, fn)

    def finish(workers: list[threading.Thread]) -> None:
        for worker in workers:
            worker.join()

    jobs = {
        "page": ("page", "image", draw),
        "narration": ("narration", "audio", speak),
        "music": ("music", "music", score),
    }
    for phase_name, roles in phase_work(
        page=need_image,
        narration=need_audio,
        music=need_music,
        music_on_card=music_on_card,
    ):
        if phase_name == "score":
            if errors:
                break
            residency.set_phase("score")
            remember("music", score)
            continue
        workers: list[threading.Thread] = []
        for role in roles:
            thread_name, slot, work = jobs[role]
            workers.append(launch(thread_name, slot, work))
        finish(workers)
    if "image" in outcome or "audio" in outcome or "music" in outcome:
        session_store.save(session)
    if errors:
        real = [exc for exc in errors if not _player_cancelled(exc)]
        if real:
            raise real[0]
        if isinstance(errors[0], PipelineCancelled):
            raise errors[0]
        raise PipelineCancelled("cancelled")
    progress(
        "frame",
        _media_detail(
            need_image and "image" in outcome,
            need_audio and "audio" in outcome,
            need_music and "music" in outcome,
            done=True,
        ),
        1,
        1,
    )


def _theme_card(item: dict) -> dict:
    return {
        "theme": item["theme"],
        "writing_style": "",
        "art_style": "",
        "narration_style": "",
        "music_style": "",
        "music_bpm": None,
    }


def _style_live(ticket: int) -> bool:
    if turn_busy():
        return False
    pending = queued_text()
    if pending is not None and pending[2]:
        return False
    with _themes_guard:
        return ticket == _style_ticket


def _abandon_theme_styles() -> None:
    """Stop filling style lines. The names already on the title stay."""
    global _style_ticket
    with _themes_guard:
        _style_ticket += 1
        _themes_state["styling"] = False


def _needs_style(card: dict) -> bool:
    return bool(director.missing_styles(card)) and not card.get("style_tried")


def theme_status() -> dict:
    # The title keeps asking while the spinner is up. A download can select the
    # story model before that screen asks for it, and that ask then sees no
    # change and never starts the worlds. Start them from here instead.
    if not turn_busy():
        try:
            option = runtime_models.active("text")
        except KeyError:
            option = None
        if option is not None and option.present:
            offer_themes()
    with _themes_guard:
        snapshot = {
            "ready": _themes_state["ready"],
            "themes": [dict(item) for item in _themes_state["themes"]],
            "error": _themes_state["error"],
            "styling": bool(_themes_state["styling"]),
        }
    _resume_styles()
    return snapshot


def _require_text() -> None:
    try:
        option = runtime_models.active("text")
    except KeyError as exc:
        raise RuntimeError("Choose a story model before a world can be imagined.") from exc
    if not option.present:
        raise RuntimeError("Choose a story model before a world can be imagined.")


def offer_themes() -> None:
    """Imagine worlds once a story model is on disk, and not again after that."""
    with _themes_guard:
        if _themes_state["busy"]:
            return
        if _themes_state["ready"] and _themes_state["themes"]:
            return
    roll_themes()


def _mark_style_tried(ticket: int, index: int, name: str) -> None:
    with _themes_guard:
        if ticket != _style_ticket:
            return
        current = _themes_state["themes"]
        if index >= len(current) or current[index].get("theme") != name:
            return
        card = dict(current[index])
        card["style_tried"] = True
        current[index] = card
        _themes_state["themes"] = list(current)


def _fill_theme_styles(ticket: int) -> None:
    """One short call per world, after its name is already on the title."""
    try:
        with _themes_guard:
            cards = [dict(item) for item in _themes_state["themes"]]
        for index, card in enumerate(cards):
            if not _style_live(ticket):
                return
            needed = director.missing_styles(card)
            if not needed or card.get("style_tried"):
                continue
            try:
                with _llm_lock:
                    if not _style_live(ticket):
                        return
                    filled = _complete_json(
                        director.style_messages(card["theme"], needed, card),
                        lambda data, needed=needed: director.parse_styles(data, needed),
                        temperature=0.9,
                        schema=director.styles_schema(needed),
                        schema_name="styles",
                    )
            except Exception as exc:
                stopped = (
                    proc.cancelled()
                    or isinstance(exc, PipelineCancelled)
                    or not _style_live(ticket)
                )
                if stopped:
                    log.info("style lines cancelled")
                    return
                log.exception("style lines failed for %s", card.get("theme"))
                _mark_style_tried(ticket, index, card["theme"])
                continue
            with _themes_guard:
                if ticket != _style_ticket:
                    return
                current = _themes_state["themes"]
                if index >= len(current) or current[index].get("theme") != card["theme"]:
                    return
                updated = director.apply_styles(dict(current[index]), filled)
                updated.pop("style_tried", None)
                current[index] = updated
                _themes_state["themes"] = list(current)
    finally:
        with _themes_guard:
            if ticket == _style_ticket:
                _themes_state["styling"] = False
        flush_queued_text()


def _resume_styles() -> None:
    """Fill any world whose lines never arrived. A failed line is not asked again."""
    global _style_ticket
    if turn_busy() or _llm_lock.locked():
        return
    with _themes_guard:
        if _themes_state["busy"] or _themes_state["styling"] or not _themes_state["ready"]:
            return
        if not any(_needs_style(item) for item in _themes_state["themes"]):
            return
        _style_ticket += 1
        ticket = _style_ticket
        _themes_state["styling"] = True
    threading.Thread(target=_fill_theme_styles, args=(ticket,), name="styles", daemon=True).start()


def prepare_themes(avoid: list[str] | None = None, ticket: int = 0) -> None:
    published = False
    try:
        _require_text()
        with _llm_lock:
            if not _style_live(ticket):
                return
            themes = _complete_json(
                director.theme_messages(avoid, secrets.token_hex(3)),
                director.parse_themes,
                temperature=1.15,
                schema=director.THEME_SCHEMA,
                schema_name="themes",
            )
        with _themes_guard:
            pending = queued_text()
            replaced = ticket != _style_ticket or (pending is not None and pending[2])
            if replaced:
                _themes_state["ready"] = False
                _themes_state["themes"] = []
                _themes_state["error"] = None
                _themes_state["styling"] = False
            else:
                _themes_state["ready"] = True
                _themes_state["themes"] = [_theme_card(item) for item in themes]
                _themes_state["error"] = None
                _themes_state["styling"] = True
                published = True
    except Exception as exc:
        cancelled = proc.cancelled() or isinstance(exc, PipelineCancelled)
        if cancelled:
            log.info("theme suggestions cancelled")
        else:
            log.exception("theme suggestions failed")
        with _themes_guard:
            waiting = queued_text()
            waiting = waiting is not None and waiting[2]
            if ticket == _style_ticket:
                _themes_state["ready"] = not waiting
                _themes_state["themes"] = []
                _themes_state["error"] = None if cancelled or waiting else str(exc)
                _themes_state["styling"] = False
    finally:
        with _themes_guard:
            _themes_state["busy"] = False
        if not published:
            flush_queued_text()
            return
    _fill_theme_styles(ticket)


def roll_themes() -> None:
    global _style_ticket
    with _themes_guard:
        if _themes_state["busy"]:
            return
        avoid = list(_themes_state["themes"])
        _style_ticket += 1
        ticket = _style_ticket
        _themes_state["busy"] = True
        _themes_state["ready"] = False
        _themes_state["styling"] = False
        _themes_state["error"] = None
    threading.Thread(target=prepare_themes, args=(avoid, ticket), name="themes", daemon=True).start()


def _warm_text_model(*, block: bool = False) -> None:
    if block:
        llm.start()
        return

    def _target() -> None:
        reserve_text_load()
        try:
            try:
                llm.start()
            except Exception:
                log.exception("text model did not warm up for the next scene")
        finally:
            release_text_load()

    threading.Thread(target=_target, name="llm-warm", daemon=True).start()


def _opening_styles(styles: dict) -> dict:
    """The style lines the opening screen can show. Blank lines stay blank."""
    known = {
        "writing_style": styles.get("writing_style") or "",
        "art_style": styles.get("art_style") or "",
        "narration_style": styles.get("narration_style") or "",
        "music_style": styles.get("music_style") or "",
    }
    if director.bpm_present(styles.get("music_bpm")):
        known["music_bpm"] = int(styles["music_bpm"])
    return known


def begin_story(theme: str, progress, styles: dict | str | None = None) -> dict:
    theme = theme.strip()
    if not theme:
        raise RuntimeError("Enter a theme first.")
    if len(theme) > 400:
        raise RuntimeError("Keep the theme under 400 characters.")
    if isinstance(styles, str):
        styles = {"art_style": styles}
    _begin_scene(None, fresh=True)
    _abandon_theme_styles()
    session = None
    saved = False
    try:
        _require_assets()
        started = time.monotonic()
        session = session_store.new_session(theme)
        _enter_turn(session["id"], fresh=False)
        given = director.player_styles(styles)
        missing = director.missing_styles(given)
        look = given.get("art_style") or ""
        known = _opening_styles(given)
        if missing:
            progress("world", "Writing the styles", 0, 0, visual_style=look, styles=known)
        else:
            progress("world", "Writing the world", 0, 0, visual_style=look, styles=known)
        with _llm_lock:
            llm.start()
            writing = time.monotonic()
            if missing:
                filled = _complete_json(
                    director.style_messages(theme, missing, given),
                    lambda data, needed=missing: director.parse_styles(data, needed),
                    temperature=0.9,
                    schema=director.styles_schema(missing),
                    schema_name="styles",
                )
                _raise_if_cancelled()
                given = director.apply_styles(given, filled)
                look = given.get("art_style") or look
                progress("world", "Writing the world", 0, 0, visual_style=look, styles=_opening_styles(given))
            opening, temperature = _prepared_scene(
                director.opening_messages(theme, given),
                temperature=config.story_knobs()["opening_temperature"],
                theme=theme,
                writing=str(given.get("writing_style") or ""),
            )
            bible, scene = _complete_json(
                opening,
                director.parse_opening,
                temperature=temperature,
                schema=director.OPENING_SCHEMA,
                schema_name="opening",
                presence_penalty=config.story_knobs()["presence_penalty"],
            )
            director.install_styles(bible, given)
            _remember_writing(writing)
            progress(
                "world",
                "Writing the world",
                0,
                0,
                styles=_opening_styles(given),
                lore=str(bible.get("lore") or "").strip(),
            )
        _raise_if_cancelled()
        scene["action"] = None
        session["bible"] = bible
        _apply_scene_state(session, scene)
        session["scenes"].append(scene)
        session_store.save(session)
        saved = True
        _render(session, 0, progress)
        session_store.prune_finished_media(session)
        timings.remember(time.monotonic() - started, scene_key())
        residency.set_phase("idle")
        _settle_story(session["id"])
        progress("ready", "The scene is ready", len(scene["panels"]), len(scene["panels"]))
        return session
    except Exception as exc:
        if saved and session is not None:
            exc.session_id = session["id"]
        raise
    finally:
        _end_scene()


def take_action(session_id: str, action: str, progress, *, wait: bool = False) -> dict:
    action = action.strip()
    if not action:
        raise RuntimeError("Write an action, or pick one.")
    if len(action) > 2000:
        raise RuntimeError("Keep the action under 2000 characters.")
    _begin_scene(session_id, fresh=True, wait=wait)
    try:
        _require_assets()
        session = session_store.load(session_id)
        if not session.get("scenes"):
            raise RuntimeError("This story has no opening scene yet.")
        last = session["scenes"][-1]
        if last.get("ended"):
            raise RuntimeError("This story has already ended.")
        if not session_store.scene_playable(session_id, last, len(session["scenes"]) - 1):
            raise RuntimeError("The current scene is still unfinished.")
        include_compact = _story_gap.folding(session_id) or _needs_fold(session)
        progress("scene", "Compacting" if include_compact else "Writing the next scene", 0, 0)
        scene_started = None
        with _llm_lock:
            llm.start()
            _raise_if_cancelled()
            session = session_store.load(session_id)
            if _needs_fold(session):
                _fold_ready_batches(session, required=True)
            _raise_if_cancelled()
            scene_started = time.monotonic()
            progress("scene", "Writing the next scene", 0, 0)
            previous = str(session["scenes"][-1].get("prose") or "")
            bible = session.get("bible") or {}
            follow, temperature = _prepared_scene(
                director.next_messages(session, action),
                temperature=config.story_knobs()["scene_temperature"],
                theme=str(session.get("theme") or ""),
                writing=str(bible.get("writing_style") or bible.get("tone") or ""),
            )
            scene = _complete_json(
                follow,
                lambda data, allow_repeat=False: director.parse_scene(
                    data,
                    allow_end=True,
                    previous=previous,
                    allow_repeat=allow_repeat,
                ),
                temperature=temperature,
                schema=director.SCENE_SCHEMA,
                schema_name="scene",
                presence_penalty=config.story_knobs()["presence_penalty"],
            )
            _remember_writing(scene_started)
        _raise_if_cancelled()
        scene["action"] = action
        _apply_scene_state(session, scene)
        session["scenes"].append(scene)
        session_store.save(session)
        _render(session, len(session["scenes"]) - 1, progress)
        session_store.prune_finished_media(session)
        if scene_started is not None:
            timings.remember(time.monotonic() - scene_started, scene_key())
        if not scene.get("ended"):
            residency.set_phase("idle")
            _settle_story(session["id"])
        progress("ready", "The scene is ready", len(scene["panels"]), len(scene["panels"]))
        return session
    finally:
        _end_scene()


def skip_piece(session_id: str, role: str) -> dict:
    """Leave this optional piece out and keep the scene.

    The story cannot be skipped. Art, narration, and music can. A silent or
    failed loop is removed so the previous one keeps playing.
    """
    flags = {"image": "skip_image", "voice": "skip_audio", "music": "skip_music"}
    keys = {"image": "image", "voice": "audio", "music": "music"}
    if role not in flags:
        raise RuntimeError("That piece cannot be skipped.")
    session = session_store.load(session_id)
    scenes = session.get("scenes") or []
    if not scenes:
        raise RuntimeError("This story has no scene to finish.")
    panel = scenes[-1]["panels"][0]
    panel[flags[role]] = True
    panel.pop(keys[role], None)
    if role == "music":
        music = session_store.scene_dir(session_id, len(scenes) - 1) / "music.wav"
        music.unlink(missing_ok=True)
    session_store.save(session)
    return session


def _music_still_due(session: dict, index: int) -> bool:
    """True when this scene still owes a loop the player did not skip.

    The page and the narration can already be saved. A missing loop is
    still this scene, so a retry composes it instead of writing another.
    """
    panel = ((session.get("scenes") or [{}])[index].get("panels") or [{}])[0]
    if panel.get("skip_music") or panel.get("music"):
        return False
    try:
        choice = runtime_models.active("music")
    except KeyError:
        return False
    if choice.engine == "none":
        return False
    if choice.engine == "acestep" and not music_engine.music_program_ready(choice.id):
        return False
    return True


def finish_scene(session_id: str, progress) -> dict:
    _begin_scene(session_id, fresh=True)
    try:
        _require_assets()
        session = session_store.load(session_id)
        if not session.get("scenes"):
            raise RuntimeError("This story has no scene to finish.")
        index = len(session["scenes"]) - 1
        if session_store.scene_playable(session_id, session["scenes"][index], index) and not _music_still_due(session, index):
            return session
        _raise_if_cancelled()
        started = time.monotonic()
        _render(session, index, progress)
        session_store.prune_finished_media(session)
        timings.remember(time.monotonic() - started, scene_key())
        if not session["scenes"][index].get("ended"):
            residency.set_phase("idle")
            _settle_story(session_id)
        progress("ready", "The scene is ready", len(session["scenes"][index]["panels"]), len(session["scenes"][index]["panels"]))
        return session
    finally:
        _end_scene()
