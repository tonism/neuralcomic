"""Render optional media for a single, already-written scene.

Workers inherit the turn's pinned models. Only the coordinator publishes
results to the transcript, including recoverable partial progress.
"""

from __future__ import annotations

import contextvars
import logging
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from neuralcomic import director, residency, runtime_models, session_store
from neuralcomic.engines import image as image_engine
from neuralcomic.engines import music as music_engine
from neuralcomic.engines import proc
from neuralcomic.engines import speech as speech_engine

log = logging.getLogger(__name__)


class PipelineCancelled(RuntimeError):
    pass


def check_cancelled() -> None:
    if proc.cancelled() or proc.phase_aborted():
        raise PipelineCancelled("cancelled")


def tail_seconds(
    image: float,
    voice: float,
    music: float,
    music_after: bool,
    narration_after_page: bool = False,
) -> float:
    """How long the pieces still running will take after the choices are up.

    A GPU loop starts once the page and the narration have joined.
    A CPU loop is already running beside them. Narration that does not
    fit beside the page waits until the page has left.
    """
    image = max(0.0, float(image))
    voice = max(0.0, float(voice))
    music = max(0.0, float(music))
    draw = image + voice if narration_after_page else max(image, voice)
    if music_after:
        return draw + music
    return max(draw, music)


def piece_skipped(panel: dict, flag: str, engine_skips: bool) -> bool:
    """True when this piece is off, or the player already left it out."""
    return engine_skips or bool(panel.get(flag))


def phase_work(
    *,
    page: bool,
    narration: bool,
    music: bool,
    music_on_card: bool,
    narration_after_page: bool = False,
) -> list[tuple[str, list[str]]]:
    """The draw phase, then the score phase.

    The page and the narration share the draw when they fit together.
    Otherwise the narration waits until the page has left. A loop that
    needs the card is the score, and it starts only after the draw has
    finished. A CPU loop stays in the draw.
    """
    draw: list[str] = []
    if page:
        draw.append("page")
    speak_after = bool(narration and narration_after_page and page)
    if narration and not speak_after:
        draw.append("narration")
    if music and not music_on_card:
        draw.append("music")
    steps: list[tuple[str, list[str]]] = []
    if draw:
        steps.append(("draw", draw))
    if speak_after:
        steps.append(("speak", ["narration"]))
    if music and music_on_card:
        steps.append(("score", ["music"]))
    return steps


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


def _catchup_detail(pending: set[str]) -> str:
    """What is still running after the scene has opened."""
    parts = [f"the {name}" for name in PIECES if name in pending]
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
        flags = (need_image, need_audio, need_music)
        parts = [name for name, needed in zip(PIECES, flags) if needed]
        verb = "are" if len(parts) > 1 else "is"
        return f"The {_joined(parts) or 'scene'} {verb} ready"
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


def player_cancelled(exc: BaseException) -> bool:
    return isinstance(exc, PipelineCancelled) or str(exc) == "cancelled"


# The first narration can be a whole page. Later scenes only need a short
# piece of that voice. Twelve seconds is the length the shared sample used.
NARRATOR_SAMPLE_SECONDS = 12


def _game_narrator(session: dict) -> Path:
    return session_store.directory(session["id"]) / "narrator.wav"


def _wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate() or 1
        return handle.getnframes() / rate


def _clip_wav(source: Path, dest: Path, seconds: float) -> None:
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
    wav = _game_narrator(session)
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


def _remember_narrator(session: dict, wav: Path) -> None:
    _clip_wav(wav, _game_narrator(session), NARRATOR_SAMPLE_SECONDS)


def music_still_due(session: dict, index: int) -> bool:
    """True when this scene still owes a loop the player did not skip.

    The page and the narration can already be saved. A missing loop is
    still this scene, so a retry composes it instead of writing another.
    """
    panel = session["scenes"][index]["panels"][0]
    if panel.get("skip_music"):
        return False
    if panel.get("music") and speech_engine.audio_ready(session_store.directory(session["id"]) / f"s{index}/music.wav"):
        return False
    return _music_available()


def _music_available() -> bool:
    try:
        choice = runtime_models.active("music")
    except KeyError:
        return False
    if choice.engine == "none":
        return False
    if choice.engine == "acestep" and not music_engine.music_program_ready(choice.id):
        return False
    return True


# Track names belong to the polling API. Roles belong to the model menu;
# fields and filenames belong to the on-disk transcript.
@dataclass(frozen=True)
class Piece:
    role: str
    field: str
    filename: str


PIECES = {
    "page": Piece("image", "image", "p0.png"),
    "narration": Piece("voice", "audio", "p0.wav"),
    "music": Piece("music", "music", "music.wav"),
}


@dataclass
class Result:
    panel: dict = field(default_factory=dict)
    scene: dict = field(default_factory=dict)
    bible: dict = field(default_factory=dict)


class SceneMedia:
    """Prepare existing files, run missing pieces and checkpoint each result."""

    def __init__(self, session: dict, index: int):
        self.session = session
        self.index = index
        self.scene = session["scenes"][index]
        self.bible = session["bible"]
        self.panel = self.scene["panels"][0]
        self.folder = session_store.scene_dir(session["id"], index)
        self.reference: Path | None = None

    def _relative(self, name: str) -> str:
        return f"s{self.index}/{PIECES[name].filename}"

    def _ready(self, name: str) -> bool:
        path = self.folder / PIECES[name].filename
        if name == "page":
            return image_engine.claim_finished_page(path)
        if not speech_engine.audio_ready(path):
            return False
        return name != "music" or music_engine.take_is_audible(path)

    @runtime_models.model_read()
    def prepare(self) -> set[str]:
        """Resume from completed files even if the game closed before their save."""
        image = runtime_models.active("image")
        if image.carries and director.should_carry_page(
            self.session["scenes"][: self.index], bool(self.scene.get("fresh_page"))
        ):
            previous = self.folder.parent / f"s{self.index - 1}/p0.png"
            if image_engine.image_ready(previous):
                self.reference = previous
        previous_panel = self.panel.copy()
        previous_carry = self.scene.get("page_carry")
        self.scene["page_carry"] = self.reference is not None
        enabled = {
            "page": image.engine != "none",
            "narration": runtime_models.active("voice").engine != "none",
            "music": _music_available(),
        }
        if enabled["music"]:
            music_engine.keep_held_loop(self.session, self.index)
        needed = set()
        for name, piece in PIECES.items():
            flag = f"skip_{piece.field}"
            if piece_skipped(self.panel, flag, not enabled[name]):
                self.panel[flag] = True
                self.panel.pop(piece.field, None)
            elif self._ready(name):
                self.panel[piece.field] = self._relative(name)
            else:
                self.panel.pop(piece.field, None)
                needed.add(name)
        if self.panel != previous_panel or previous_carry != self.scene["page_carry"]:
            session_store.save(self.session)
        return needed

    def draw(self) -> Result:
        seed = image_engine.render_panel(
            self.bible, self.panel["image_prompt"], self.folder / "p0.png", reference=self.reference
        )
        return Result(panel={"image": self._relative("page"), "seed": seed})

    def speak(self) -> Result:
        path = self.folder / "p0.wav"
        style = str(self.bible.get("narration_style") or "")
        sample, sample_text = None, ""
        keep_sample = runtime_models.active("voice").engine == "voxcpm2"
        if keep_sample:
            carried = _stored_narrator(self.session)
            if carried is None and (heard := _heard_narrator(self.session)):
                _remember_narrator(self.session, heard[0])
                carried = _stored_narrator(self.session)
            if carried:
                sample, sample_text = carried
                style = ""
        speech_engine.synthesize(self.scene["prose"], path, style=style, sample=sample, sample_text=sample_text)
        if keep_sample and sample is None:
            _remember_narrator(self.session, path)
        return Result(panel={"audio": self._relative("narration"), "narration": self.scene["prose"]})

    def score(self) -> Result:
        path = self.folder / "music.wav"
        path.unlink(missing_ok=True)
        # The composer can change the cue and theme. Isolate those edits while
        # a parallel page or voice is being saved by the coordinator.
        scenes = list(self.session["scenes"])
        scenes[self.index] = self.scene.copy()
        draft = dict(self.session, scenes=scenes, bible=self.bible.copy())
        try:
            music_engine.prepare_cue(draft, self.index, path)
        except RuntimeError as exc:
            if str(exc) in {"cancelled", "The music came out silent."}:
                raise
            raise RuntimeError("The music could not be composed.") from exc
        return Result(
            panel={"music": self._relative("music")},
            scene={k: v for k, v in scenes[self.index].items() if k in ("music", "cue", "music_theme")},
            bible=draft["bible"],
        )

    def generate(self, name: str) -> Result | None:
        """Leaving an open scene may drop a page or voice, but never its music."""
        check_cancelled()
        try:
            if name != "music" and proc.catchup_dropped():
                return None
            return {"page": self.draw, "narration": self.speak, "music": self.score}[name]()
        except Exception as exc:
            if proc.phase_aborted() and not proc.cancelled():
                return None
            if (
                name != "music"
                and not proc.cancelled()
                and (isinstance(exc, proc.CatchupDropped) or proc.catchup_dropped())
            ):
                return None
            raise

    def publish(self, name: str, result: Result | None) -> None:
        if result is None:
            piece = PIECES[name]
            self.panel[f"skip_{piece.field}"] = True
            self.panel.pop(piece.field, None)
            path = self.folder / piece.filename
            if name == "page":
                image_engine._discard_partials(image_engine.partial_image_path(path))
            else:
                path.unlink(missing_ok=True)
        else:
            self.panel.update(result.panel)
            self.scene.update(result.scene)
            self.bible.update(result.bible)
        session_store.save(self.session)


def _run_phase(media: SceneMedia, names: list[str], completed: Callable[[str], None]) -> None:
    """Collect worker exceptions on the turn thread, including failures to publish."""
    if len(names) == 1:
        name = names[0]
        media.publish(name, media.generate(name))
        completed(name)
        return
    workers = ThreadPoolExecutor(max_workers=len(names), thread_name_prefix="scene")
    pending = {workers.submit(contextvars.copy_context().run, media.generate, name): name for name in names}
    try:
        for future in as_completed(pending):
            name = pending[future]
            media.publish(name, future.result())
            completed(name)
    except BaseException:
        # Report the failure now. Waiting for the other worker is what left
        # the clocks running after the narration had already been refused.
        if not proc.cancelled():
            proc.request_phase_abort()
        raise
    finally:
        workers.shutdown(wait=False, cancel_futures=True)


def render(
    session: dict,
    index: int,
    progress: Callable,
    *,
    media_seconds: Callable[[str], float],
    arm_background: Callable[[float], None],
) -> None:
    """Open as soon as the held pieces are published, then finish catch-up."""
    proc.clear_phase_abort()
    check_cancelled()
    residency.set_phase("draw")
    media = SceneMedia(session, index)
    needed = media.prepare()
    pending = needed.copy()
    with runtime_models.model_read():
        held = {name for name in needed if runtime_models.holds(PIECES[name].role)}
        estimates = {name: media_seconds(PIECES[name].role) for name in needed}
        try:
            music_after = "music" in needed and runtime_models.active_device("music") != "cpu"
            narration_after_page = (
                "page" in needed
                and "narration" in needed
                and bool(runtime_models.scene_schedule().get("voice_after_page"))
            )
        except KeyError:
            music_after = True
            narration_after_page = "page" in needed and "narration" in needed
    opened = False
    starts: dict[str, float] = {}
    walls: dict[str, float] = {}

    def remaining(name: str) -> float:
        if name not in pending:
            return 0.0
        elapsed = time.monotonic() - starts[name] if name in starts else 0.0
        return max(0.0, estimates[name] - elapsed)

    def report(detail: str = "") -> None:
        nonlocal opened
        if not pending:
            return
        tracks = catchup_tracks(**{name: (walls.get(name), estimates[name]) for name in pending})
        if pending & held:
            if detail:
                progress("frame", detail, 0, 1, tracks=tracks)
            return
        if not opened:
            opened = True
            arm_background(
                tail_seconds(
                    remaining("page"),
                    remaining("narration"),
                    remaining("music"),
                    music_after,
                    narration_after_page,
                )
            )
        progress("reading", _catchup_detail(pending), 0, 1, visible=True, session_id=session["id"], tracks=tracks)

    def completed(name: str) -> None:
        pending.remove(name)
        report()

    phases = phase_work(
        page="page" in needed,
        narration="narration" in needed,
        music="music" in needed,
        music_on_card=music_after,
        narration_after_page=narration_after_page,
    )
    for phase, names in phases:
        check_cancelled()
        if phase in {"speak", "score"}:
            # The page is finished. The art model can leave so narration or the loop can load.
            residency.set_phase("score")
        for name in names:
            starts[name] = time.monotonic()
            walls[name] = time.time()
        report(_media_detail("page" in names, "narration" in names, "music" in names, done=False))
        _run_phase(media, names, completed)
    check_cancelled()
    detail = _media_detail("page" in needed, "narration" in needed, "music" in needed, done=True)
    progress("frame", detail, 1, 1, tracks={})
