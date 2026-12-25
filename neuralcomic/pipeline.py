"""One scene: ask the model, then draw one comic page and speak the narrative.

The story is written first. A model stays up while the next one starts only
when the live memory check says both fit. The check stops whichever resident
comes back fastest. A GPU loop runs after the page.

Media generation is coordinated by scene_media. A scene keeps the models,
placements, and switches it started with. A change made while it is running
or while a model is still loading is saved for the next scene.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from contextlib import contextmanager

from neuralcomic import config, director, residency, runtime_models, scene_media, session_store, timings
from neuralcomic.engines import image as image_engine
from neuralcomic.engines import proc
from neuralcomic.engines.llm import engine as llm
from neuralcomic.scene_media import PipelineCancelled, check_cancelled, player_cancelled

log = logging.getLogger("neuralcomic.pipeline")

_turn_lock = threading.Lock()
_active_id: str | None = None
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


@contextmanager
def _turn(session_id: str, *, wait: bool = False):
    """One owner from model selection through the last media checkpoint.

    Never wait for a previous turn while holding model_gate: the previous
    owner may need it to apply a queued choice before releasing the turn.
    """
    global _active_id
    if not _turn_lock.acquire(blocking=wait):
        raise TurnBusy("A scene is already being made.")
    try:
        with model_gate:
            if _text_loading:
                raise TurnBusy("The story model is still loading.")
            if proc.closing() or (wait and proc.cancelled()):
                raise PipelineCancelled("cancelled")
            _active_id = session_id
            proc.clear_cancel()
            with runtime_models.model_read():
                runtime_models.pin_scene(runtime_models.scene_choice())
            # Eviction belongs to residency at load time, not the UI's forecast.
            residency.set_phase("write")
        yield
    finally:
        try:
            runtime_models.clear_scene_pin()
            _clear_background()
            residency.set_phase("idle")
            flush_queued_text(ignore_turn=True)
        finally:
            _active_id = None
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


def turn_busy() -> bool:
    return _turn_lock.locked()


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
    with model_gate:
        if proc.closing():
            clear_queued_text()
            return
        if themes_busy() or styles_busy() or _llm_lock.locked() or _text_loading:
            return
        if not ignore_turn and (turn_busy() or _story_gap.running()):
            return
        with _text_queue_lock:
            pending = _queued_text
            _queued_text = None
        if pending is None:
            return
        model_id, device, refresh = pending
        try:
            current = (runtime_models.active("text").id, runtime_models.active_device("text"))
        except KeyError:
            current = ("", "")
        changed = (model_id, device) != current
        if changed:
            try:
                runtime_models.select("text", model_id, device)
            except ValueError:
                log.exception("queued story model was not applied")
                return
            reserve_text_load()
    if changed:
        try:
            llm.stop()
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


def cancelled() -> bool:
    return proc.cancelled()


def blocks_delete(session_id: str) -> bool:
    if _turn_lock.locked() and _active_id == session_id:
        return True
    return _story_gap.folding(session_id)


@runtime_models.model_read()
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
    voice_after_page: bool = False,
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
    free_image = 0.0 if hold_image else image
    free_voice = 0.0 if hold_audio else voice
    free_music = 0.0 if hold_music else music
    deferred = _blocking_span(free_image, free_voice, free_music, music_after, voice_after_page)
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


def _blocking_span(
    image: float,
    voice: float,
    music: float,
    music_after: bool,
    voice_after_page: bool = False,
) -> float:
    """How long the held pieces take together, after the story is written.

    Each argument is already zero when that seat does not hold the scene.
    A GPU loop follows the page. A CPU loop shares the page's moment.
    Narration that does not fit beside the page follows the page.
    """
    image = max(0.0, float(image))
    voice = max(0.0, float(voice))
    music = max(0.0, float(music))
    draw = image + voice if voice_after_page else max(image, voice)
    if music_after:
        return draw + music if voice_after_page else max(voice, image + music)
    return max(draw, music)


def _music_after_page() -> bool:
    """A GPU loop waits for the page. A CPU loop, or no loop, does not."""
    try:
        option = runtime_models.active("music")
        device = runtime_models.active_device("music")
    except KeyError:
        return False
    return option.engine != "none" and device != "cpu"


def _voice_after_page() -> bool:
    """True when the page and the narration do not fit on the card together."""
    try:
        return bool(runtime_models.scene_schedule().get("voice_after_page"))
    except Exception:
        return False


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
        with runtime_models.model_read():
            return _shown_seconds()
    except Exception:
        log.exception("could not estimate the scene")
        return None


def _shown_seconds() -> float | None:
    writing = _writing_seconds()
    held = {role: _media_seconds(role) for role in runtime_models.HOLDS if runtime_models.holds(role)}
    if writing is not None and all(seconds > 0 for seconds in held.values()):
        total = writing + _blocking_span(
            held.get("image", 0),
            held.get("voice", 0),
            held.get("music", 0),
            _music_after_page(),
            _voice_after_page(),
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
        _voice_after_page(),
    )
    if opened is None:
        return None
    extra = _image_cold_load() if runtime_models.holds("image") else 0.0
    total = float(opened) + extra
    if total <= 1:
        return None
    return total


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


def _apply_scene_state(session: dict, scene: dict) -> None:
    session["state"] = director.apply_state(
        session.get("state") or [],
        scene.pop("state_add", []),
        scene.pop("state_remove", []),
    )


def _require_assets() -> None:
    with runtime_models.model_read():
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
        if player_cancelled(exc) or proc.cancelled():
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
                    if self._thread is not threading.current_thread():
                        return
                if not session_store.directory(session_id).is_dir():
                    return
                with _llm_lock:
                    if not turn_busy():
                        with self._guard:
                            if self._thread is not threading.current_thread():
                                return
                        self._work(session_id)
                        return
                time.sleep(0.05)
        finally:
            with self._guard:
                if self._thread is threading.current_thread():
                    self._folding = False
                    self._thread = None
                    self._started = None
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
                stopped = proc.cancelled() or isinstance(exc, PipelineCancelled) or not _style_live(ticket)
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
    if published:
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


def warm_text_model(*, block: bool = False) -> None:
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


@runtime_models.model_read()
def _checkpoint_scene(session: dict, scene: dict, action: str | None) -> None:
    """Commit the writing before media starts. Retrying never repeats the action."""
    scene["action"] = action
    _apply_scene_state(session, scene)
    session["scenes"].append(scene)
    # Record this turn's models once. A subsequent summary or skip should not
    # relabel the story with whatever is selected in the menu at that point.
    models = {}
    for role in ("text", *runtime_models.HOLDS):
        try:
            choice = runtime_models.active(role)
        except KeyError:
            continue
        if choice.engine != "none" and choice.title:
            models[role] = choice.title
    session["models"] = models
    session_store.save(session)


def _finish(session: dict, progress, started: float | None = None) -> dict:
    index = len(session["scenes"]) - 1
    scene = session["scenes"][index]
    scene_media.render(session, index, progress, media_seconds=_media_seconds, arm_background=_arm_background)
    session_store.prune_finished_media(session)
    # A repair only times missing media, not a whole turn.
    if started is not None:
        timings.remember(time.monotonic() - started, scene_key())
    if not scene.get("ended"):
        _story_gap.start(session["id"], fold=_needs_fold(session))
    count = len(scene["panels"])
    progress("ready", "The scene is ready", count, count)
    return session


def begin_story(theme: str, progress, styles: dict | str | None = None) -> dict:
    theme = theme.strip()
    if not theme:
        raise RuntimeError("Enter a theme first.")
    if len(theme) > 400:
        raise RuntimeError("Keep the theme under 400 characters.")
    if isinstance(styles, str):
        styles = {"art_style": styles}
    session = session_store.new_session(theme)
    with _turn(session["id"]):
        _abandon_theme_styles()
        _require_assets()
        started = time.monotonic()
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
                check_cancelled()
                given = director.apply_styles(given, filled)
                look = given.get("art_style") or look
                progress("world", "Writing the world", 0, 0, visual_style=look, styles=_opening_styles(given))
            knobs = config.story_knobs()
            opening, temperature = _prepared_scene(
                director.opening_messages(theme, given),
                temperature=knobs["opening_temperature"],
                theme=theme,
                writing=str(given.get("writing_style") or ""),
            )
            bible, scene = _complete_json(
                opening,
                director.parse_opening,
                temperature=temperature,
                schema=director.OPENING_SCHEMA,
                schema_name="opening",
                presence_penalty=knobs["presence_penalty"],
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
        check_cancelled()
        session["bible"] = bible
        _checkpoint_scene(session, scene, None)
        try:
            return _finish(session, progress, started)
        except Exception as exc:
            exc.session_id = session["id"]
            raise


def take_action(session_id: str, action: str, progress, *, wait: bool = False) -> dict:
    action = action.strip()
    if not action:
        raise RuntimeError("Write an action, or pick one.")
    if len(action) > 2000:
        raise RuntimeError("Keep the action under 2000 characters.")
    with _turn(session_id, wait=wait):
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
        with _llm_lock:
            llm.start()
            check_cancelled()
            session = session_store.load(session_id)
            if _needs_fold(session):
                _fold_ready_batches(session, required=True)
            check_cancelled()
            scene_started = time.monotonic()
            progress("scene", "Writing the next scene", 0, 0)
            previous = str(session["scenes"][-1].get("prose") or "")
            bible = session.get("bible") or {}
            knobs = config.story_knobs()
            follow, temperature = _prepared_scene(
                director.next_messages(session, action),
                temperature=knobs["scene_temperature"],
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
                    overlap=knobs["prose_overlap"],
                ),
                temperature=temperature,
                schema=director.SCENE_SCHEMA,
                schema_name="scene",
                presence_penalty=knobs["presence_penalty"],
            )
            _remember_writing(scene_started)
        check_cancelled()
        _checkpoint_scene(session, scene, action)
        return _finish(session, progress, scene_started)


def skip_piece(session_id: str, role: str) -> dict:
    """Leave this optional piece out and keep the scene.

    The story cannot be skipped. Art, narration, and music can. A silent or
    failed loop is removed so the previous one keeps playing.
    """
    piece = next((item for item in scene_media.PIECES.values() if item.role == role), None)
    if piece is None:
        raise RuntimeError("That piece cannot be skipped.")
    with model_gate:
        if blocks_delete(session_id):
            raise TurnBusy("This story is still being made.")
        session = session_store.load(session_id)
        scenes = session.get("scenes") or []
        if not scenes:
            raise RuntimeError("This story has no scene to finish.")
        panel = scenes[-1]["panels"][0]
        panel[f"skip_{piece.field}"] = True
        panel.pop(piece.field, None)
        session_store.save(session)
        if role == "music":
            music = session_store.scene_dir(session_id, len(scenes) - 1) / piece.filename
            music.unlink(missing_ok=True)
        return session


def finish_scene(session_id: str, progress) -> dict:
    with _turn(session_id):
        _require_assets()
        # A summary already in flight must commit before we load for repair.
        with _llm_lock:
            session = session_store.load(session_id)
        if not session.get("scenes"):
            raise RuntimeError("This story has no scene to finish.")
        index = len(session["scenes"]) - 1
        if session_store.scene_playable(
            session_id, session["scenes"][index], index
        ) and not scene_media.music_still_due(session, index):
            return session
        return _finish(session, progress)
