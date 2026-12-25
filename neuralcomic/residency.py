"""Which models stay up, and which one steps aside when the room moves.

The story model and the art model can stay. Voice and music run once and
leave. A load looks at free commit and free card memory, then stops the
resident that comes back fastest until the load fits. The check repeats
every two seconds while the player is between scenes. One sample never
starts or stops a model. Stopping takes two tight samples. Starting again
takes a higher line, held longer, and a wait after the last stop so the
memory just given back is not mistaken for room another program returned.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from dataclasses import dataclass, field

from neuralcomic import config, timings
from neuralcomic.json_store import write_json

log = logging.getLogger("neuralcomic.residency")

# Free space that should remain after a model is in. The card figure is the
# headroom the menu already leaves.
LOW_COMMIT = 1_500_000_000
LOW_VRAM = 1_200_000_000
# Extra room a reload has to see, past that floor, so a stop is not undone
# by the bytes the stop itself just returned.
BAND_COMMIT = 2_000_000_000
BAND_VRAM = 800_000_000
SAMPLE_SECONDS = 2.0
SHED_STREAK = 2
EASY_STREAK = 2
RELOAD_STREAK = {"text": 2, "image": 8}
COOLDOWN = {"text": 8.0, "image": 30.0}
# After the page, the narration, or the loop, their process is gone but
# Windows still holds the memory. A preload during that gap is what filled
# the machine. Ten seconds is enough for that memory to come back. Five is
# tight for a multi-gigabyte exit, and waiting past fifteen does not free
# anything further.
SETTLE = 10.0
# Until a model has been timed, keep the story model ahead of the art model.
DEFAULT_LOAD = {"text": 5.0, "image": 60.0, "voice": 10.0, "music": 20.0}
RESIDENTS = ("text", "image")
PHASES = ("idle", "write", "draw", "score")

_peaks_override = None
_peak_lock = threading.Lock()
_peaks: dict[str, list[int]] | None = None


class RoomError(RuntimeError):
    """The model does not fit, even with every waiting model stopped."""


class Dropped(Exception):
    """A preload was stopped while it was still coming up."""


# The folder ACE-Step downloads is about twice the weights it loads.
# These measured working sets stand in until a run records its own mark.
_KNOWN_SET = {
    ("music", "ace-step"): 5_000_000_000,
    ("music", "ace-step-xl"): 12_000_000_000,
}


def known_working_set(role: str, model_id: str) -> int:
    """A shipped model's measured size, or zero when the file is the only guess."""
    return _KNOWN_SET.get((role, model_id), 0)


def working_set(
    weight: int,
    device: str,
    peak: tuple[int, int] | None,
    *,
    role: str = "",
    model_id: str = "",
) -> int:
    """Bytes this placement holds.

    A run's high-water mark replaces the file. A GPU mark only raises that
    number: a partial reading must not make the card load look smaller than
    the file. Mixed and RAM marks can be smaller, because those runners do
    not hold the whole file.
    """
    prior = _KNOWN_SET.get((role, model_id), max(0, int(weight)))
    if peak is None:
        return prior
    measured = max(0, int(peak[0]), int(peak[1]))
    if measured <= 0:
        return prior
    if device == "gpu":
        return max(prior, measured)
    return measured


def placement_ask(
    weight: int,
    device: str,
    total_vram: int,
    peak: tuple[int, int] | None,
    *,
    role: str = "",
    model_id: str = "",
) -> tuple[int, int]:
    """Commit and card bytes to hand to fits().

    fits() keeps LOW_COMMIT free after the commit number. A GPU ask already
    includes LOW_VRAM, so the card must hold the working set plus that
    cushion. Mixed spills onto whatever card is free, so it only needs the
    cushion itself; the working set still has to fit in commit.
    """
    held = working_set(weight, device, peak, role=role, model_id=model_id)
    if held <= 0:
        return 0, 0
    if device == "cpu" or total_vram <= 0:
        return held, 0
    if device == "gpu":
        return held, held + LOW_VRAM
    return held, LOW_VRAM


def judge(
    weight: int,
    device: str,
    free_commit: int,
    free_vram: int,
    total_vram: int,
    peak: tuple[int, int] | None,
    *,
    role: str = "",
    model_id: str = "",
) -> dict:
    """The menu and the loader share this answer.

    gpu_bytes and ram_bytes are the bar. ask_commit and ask_vram are what
    fits() checks. A short card is reported before a short commit.
    """
    card = max(0, int(total_vram), int(free_vram))
    ask_commit, ask_vram = placement_ask(
        weight,
        device,
        card,
        peak,
        role=role,
        model_id=model_id,
    )
    held = ask_commit
    ok = fits(free_commit, free_vram, ask_commit, ask_vram, card, strict=False)
    if device == "gpu" and card > 0:
        gpu, ram = held, 0
    elif device == "cpu" or card <= 0:
        gpu, ram = 0, held
    else:
        room = max(0, int(free_vram) - LOW_VRAM)
        gpu = min(held, room)
        ram = held - gpu
    reason = ""
    if device == "gpu" and (card <= 0 or free_vram < held + LOW_VRAM):
        reason = "Needs more GPU memory"
    elif device == "hybrid" and free_vram < LOW_VRAM:
        reason = "Needs a little free GPU memory"
    elif not ok:
        reason = "Needs more RAM"
    return {
        "fits": not reason,
        "reason": reason,
        "gpu_bytes": gpu,
        "ram_bytes": ram,
        "ask_commit": ask_commit,
        "ask_vram": ask_vram,
    }


def ask_for(
    weight: int,
    device: str,
    total_vram: int,
    peak: tuple[int, int] | None,
    *,
    role: str = "",
    model_id: str = "",
) -> tuple[int, int]:
    """Commit and card memory this placement needs. The menu uses judge()."""
    return placement_ask(weight, device, total_vram, peak, role=role, model_id=model_id)


def shown_peak(role: str, peak: tuple[int, int] | None) -> tuple[int, int] | None:
    """A card drop with no commit is not this model's own mark.

    Voice and music run in the same stretch. The free-memory drop during
    that stretch belongs to both, so each stored number is too big to
    demand on the next take.
    """
    if peak is None or role not in {"voice", "music"}:
        return peak
    if int(peak[0]) <= 0:
        return None
    return peak


def start_ask(
    role: str,
    weight: int,
    device: str,
    total_vram: int,
    peak: tuple[int, int] | None,
    model_id: str = "",
) -> tuple[int, int]:
    """What a start is allowed to insist on. The same ask the menu judges."""
    return placement_ask(weight, device, total_vram, peak, role=role, model_id=model_id)


def load_ask(
    weight: int,
    device: str,
    total_vram: int,
    peak: tuple[int, int] | None,
    *,
    role: str = "",
    model_id: str = "",
) -> tuple[int, int]:
    """Commit and card memory a start is allowed to insist on."""
    return placement_ask(weight, device, total_vram, peak, role=role, model_id=model_id)


def room_low(free_commit: int, free_vram: int, total_vram: int) -> bool:
    """True when the floor is gone. A missing card does not count as tight."""
    if free_commit < LOW_COMMIT:
        return True
    return total_vram > 0 and free_vram < LOW_VRAM


def fits(
    free_commit: int,
    free_vram: int,
    ask_commit: int,
    ask_vram: int,
    total_vram: int,
    *,
    strict: bool,
) -> bool:
    """True when this ask would still leave the floor, plus the band when strict.

    A model bigger than the card plus the cushion fits when the rest of
    the card is free. The band is what keeps a reload from following a stop.
    """
    band_commit = BAND_COMMIT if strict else 0
    band_vram = BAND_VRAM if strict else 0
    if free_commit < ask_commit + LOW_COMMIT + band_commit:
        return False
    if ask_vram <= 0 or total_vram <= 0:
        return True
    # A mixed model already asks for the card minus the floor. Other programs
    # may sit in that floor. The higher line still wants the band, so the
    # bytes a stop just returned are not treated as room to load again.
    if not strict:
        return free_vram >= ask_vram
    spare = max(0, total_vram - ask_vram)
    cushion = min(LOW_VRAM + band_vram, spare)
    return free_vram >= ask_vram + cushion


@dataclass
class Seat:
    role: str
    up: bool = False
    working: bool = False
    pinned: bool = False
    preload: bool = False
    booting: bool = False
    load_seconds: float = 0.0
    shed_at: float | None = None
    fit_run: int = 0
    strict_run: int = 0
    ask_commit: int = 0
    ask_vram: int = 0
    held_commit: int = 0
    held_vram: int = 0
    enabled: bool = True


@dataclass
class Room:
    free_commit: int
    free_vram: int
    total_vram: int
    total_commit: int = 0


@dataclass
class Mind:
    """The streaks the live check remembers between samples."""

    low_run: int = 0
    seats: dict[str, Seat] = field(default_factory=dict)

    def seat(self, role: str) -> Seat:
        found = self.seats.get(role)
        if found is None:
            found = Seat(role=role, load_seconds=DEFAULT_LOAD.get(role, 30.0))
            self.seats[role] = found
        return found

    def tick(self, room: Room, phase: str, now: float, *, settle_until: float = 0.0) -> tuple[str, str] | None:
        """One sample. A stop or a start, or nothing.

        The caller performs the action and updates the seat. The next sample
        sees that result.
        """
        low = room_low(room.free_commit, room.free_vram, room.total_vram)
        self.low_run = self.low_run + 1 if low else 0
        for seat in self.seats.values():
            if low or not seat.enabled:
                seat.fit_run = 0
                seat.strict_run = 0
                continue
            easy = fits(
                room.free_commit,
                room.free_vram,
                seat.ask_commit,
                seat.ask_vram,
                room.total_vram,
                strict=False,
            )
            hard = fits(
                room.free_commit,
                room.free_vram,
                seat.ask_commit,
                seat.ask_vram,
                room.total_vram,
                strict=True,
            )
            seat.fit_run = seat.fit_run + 1 if easy else 0
            seat.strict_run = seat.strict_run + 1 if hard else 0
        if self.low_run >= SHED_STREAK:
            victim = _cheapest(self.seats, exclude="")
            if victim is not None:
                return ("stop", victim.role)
            return None
        if phase != "idle" or now < settle_until:
            return None
        text = self.seats.get("text")
        image = self.seats.get("image")
        if text is not None and _wants_start(text, now):
            return ("start", "text")
        if text is not None and text.up and image is not None and _wants_start(image, now):
            return ("start", "image")
        return None


def gate_plan(
    seats: list[Seat],
    role: str,
    ask_commit: int,
    ask_vram: int,
    room: Room,
    *,
    already_up: bool,
) -> tuple[list[str], bool]:
    """Who must stop, in order, before this model can be up.

    The second value is false when the model still does not fit after every
    waiting model is gone. Bytes are added back from what each seat holds.
    The live check stops one model and reads the machine again.
    """
    free_commit = room.free_commit
    free_vram = room.free_vram
    stopped: list[str] = []

    def ok() -> bool:
        # Already serving. The next question does not load it again, so the
        # leftover floor is not a reason to refuse it or to stop someone else.
        if already_up:
            return True
        return fits(free_commit, free_vram, ask_commit, ask_vram, room.total_vram, strict=False)

    while not ok():
        victim = _cheapest(
            {seat.role: seat for seat in seats if seat.role not in stopped},
            exclude=role,
        )
        if victim is None:
            return stopped, False
        stopped.append(victim.role)
        free_commit += max(0, victim.held_commit)
        free_vram += max(0, victim.held_vram)
    return stopped, True


def _cheapest(seats: dict[str, Seat], *, exclude: str) -> Seat | None:
    waiting = [
        seat
        for seat in seats.values()
        if seat.role != exclude and (seat.up or seat.booting) and not seat.working and not seat.pinned
    ]
    if not waiting:
        return None
    return min(waiting, key=lambda seat: (seat.load_seconds, seat.role))


def plan_phases(
    seats: dict[str, tuple[int, int, float, bool] | None],
    *,
    usable_commit: int,
    usable_vram: int,
    total_vram: int,
) -> dict:
    """Who shares each phase of a scene, by the same fit rule as a load.

    A seat is commit, card memory, seconds to load it again, and whether it
    runs on the CPU. The story model stays for the writing. The art model
    stays beside it when both fit, and into the page when it is the one
    drawing. A GPU loop keeps the resident that comes back slowest, and
    drops the fast one first.
    """

    def present(role: str) -> bool:
        return bool(seats.get(role))

    def fit(roles: list[str]) -> bool:
        chosen = [seats[role] for role in roles if seats.get(role)]
        commit = sum(int(item[0]) for item in chosen)
        vram = sum(int(item[1]) for item in chosen)
        return fits(usable_commit, usable_vram, commit, vram, total_vram, strict=False)

    text = present("text")
    image = present("image")
    music = seats.get("music")
    music_cpu = bool(music and music[3])
    music_later = bool(music and not music[3])
    image_in_write = bool(text and image and fit(["text", "image"]))
    together = [role for role in ("image", "voice", "music" if music_cpu else "") if role and present(role)]
    voice_after_page = bool(present("image") and present("voice") and not fit(together))
    draw_present = [
        role
        for role in ("image", "voice", "music" if music_cpu else "")
        if role and present(role) and not (role == "voice" and voice_after_page)
    ]
    text_in_draw = bool(text and fit(["text", *draw_present]))
    kept: list[str] = []
    score_over = False
    if music_later:
        kept = [role for role in ("text", "image") if present(role)]
        while kept and not fit(["music", *kept]):
            kept.remove(min(kept, key=lambda role: (float(seats[role][2]), role)))
        score_over = not fit(["music", *kept])
        if score_over:
            kept = []

    def moment(moment_id: str, roles: list[str], over: bool) -> dict | None:
        chosen = [role for role in ("text", "image", "voice", "music") if role in roles and present(role)]
        if not chosen:
            return None
        return {"id": moment_id, "roles": chosen, "over": over}

    moments = [
        moment("write", ["text"] + (["image"] if image_in_write else []), bool(text) and not fit(["text"])),
        moment(
            "draw",
            (["text"] if text_in_draw else []) + draw_present,
            bool(draw_present) and not fit(draw_present),
        ),
        moment("speak", ["voice"], not fit(["voice"])) if voice_after_page else None,
        moment("score", ["music", *kept], score_over) if music_later else None,
    ]
    return {
        "keep_text": text_in_draw,
        "keep_image": image_in_write,
        "voice_after_page": voice_after_page,
        "moments": [item for item in moments if item],
    }


def _wants_start(seat: Seat, now: float) -> bool:
    if not seat.enabled or seat.up or seat.working or seat.booting:
        return False
    wait = COOLDOWN.get(seat.role, 30.0)
    if seat.shed_at is not None and now - seat.shed_at < wait:
        return False
    if seat.shed_at is not None:
        return seat.strict_run >= RELOAD_STREAK.get(seat.role, 8)
    return seat.fit_run >= EASY_STREAK


def _pinned(role: str, phase: str) -> bool:
    if phase in {"idle", "write"} and role == "text":
        return True
    return phase == "draw" and role == "image"


def _key(role: str, model_id: str, device: str) -> str:
    return f"{role}:{model_id}:{device}"


def _peak_path():
    root = _peaks_override or config.SAVES
    return root / "model-peaks.json"


def _read_peaks() -> dict[str, list[int]]:
    global _peaks
    if _peaks is not None:
        return _peaks
    path = _peak_path()
    found: dict[str, list[int]] = {}
    if path.is_file():
        try:
            import json

            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            for key, item in raw.items():
                if isinstance(item, list) and len(item) == 2:
                    try:
                        found[str(key)] = [max(0, int(item[0])), max(0, int(item[1]))]
                    except (TypeError, ValueError):
                        continue
    _peaks = found
    return found


def peak_of(role: str, model_id: str, device: str) -> tuple[int, int] | None:
    with _peak_lock:
        item = _read_peaks().get(_key(role, model_id, device))
    if item is None:
        return None
    return item[0], item[1]


def remember_peak(role: str, model_id: str, device: str, commit: int, vram: int) -> None:
    """Keep the larger high-water mark for this model and placement."""
    commit = max(0, int(commit))
    vram = max(0, int(vram))
    if commit <= 0 and vram <= 0:
        return
    with _peak_lock:
        data = _read_peaks()
        key = _key(role, model_id, device)
        previous = data.get(key, [0, 0])
        updated = [max(previous[0], commit), max(previous[1], vram)]
        if updated == previous and key in data:
            return
        data[key] = updated
        path = _peak_path()
        try:
            write_json(path, data)
        except OSError:
            log.warning("could not save the memory marks")


def load_seconds(role: str, model_id: str, device: str) -> float:
    measured = timings.load_average(role, model_id, device)
    if measured is not None and measured > 0:
        return float(measured)
    return DEFAULT_LOAD.get(role, 30.0)


# Live state. The mind keeps streaks. These flags describe the processes.
_guard = threading.RLock()
_mind = Mind()
_phase = "idle"
_settle_until = 0.0
_last_shed = 0.0
_working: set[str] = set()
_booting: set[str] = set()
_preload: set[str] = set()
_drop: set[str] = set()
_moving = False
_vram_base: dict[str, int] = {}
_vram_min: dict[str, int] = {}
_vram_shared: set[str] = set()
_stop_monitor = threading.Event()
_monitor: threading.Thread | None = None
_watch: dict | None = None
_watch_at = 0
_card = None
_card_device = None
_card_failed = False


def set_phase(phase: str) -> None:
    """Where the scene is. The story stays pinned until the page is drawing."""
    global _phase, _settle_until
    if phase not in PHASES:
        return
    with _guard:
        previous = _phase
        _phase = phase
        if phase == "idle" and previous in {"draw", "score"}:
            _settle_until = time.monotonic() + SETTLE
            log.info("card work finished, waiting %ss before loading a model", int(SETTLE))


def phase() -> str:
    with _guard:
        return _phase


class using:
    """The model inside this block is at work, so the check leaves it up."""

    def __init__(self, role: str) -> None:
        self.role = role

    def __enter__(self) -> None:
        room = read_room()
        with _guard:
            if _working:
                _vram_shared.update(_working)
                _vram_shared.add(self.role)
            _working.add(self.role)
            if self.role in _vram_base or room is None:
                return
            _vram_base[self.role] = room.free_vram
            _vram_min[self.role] = room.free_vram

    def __exit__(self, *_) -> None:
        global _last_shed
        base = None
        low = None
        shared = False
        with _guard:
            _working.discard(self.role)
            shared = self.role in _vram_shared
            _vram_shared.discard(self.role)
            base = _vram_base.pop(self.role, None)
            low = _vram_min.pop(self.role, None)
            if self.role in {"image", "voice", "music"}:
                _last_shed = time.monotonic()
        if shared or base is None or low is None or base <= low:
            return
        choice = _choice(self.role)
        if choice is None:
            return
        remember_peak(self.role, choice[0], choice[1], 0, base - low)


def mark_booting(role: str, on: bool) -> None:
    with _guard:
        if on:
            _booting.add(role)
            _drop.discard(role)
        else:
            _booting.discard(role)


def drop_requested(role: str) -> bool:
    with _guard:
        return role in _drop


def _choice(role: str) -> tuple[str, str, int, str] | None:
    """Id, device, file size, and engine for the model the next scene uses."""
    from neuralcomic import runtime_models

    try:
        with runtime_models.model_read():
            option = runtime_models.active(role)
            device = runtime_models.active_device(role)
    except KeyError:
        return None
    return option.id, device, int(getattr(option, "weight", 0) or 0), getattr(option, "engine", "")


def _live_seat(role: str, room: Room, *, record: bool = False) -> Seat:
    """Sample a resident without altering the monitor's streaks or cooldown."""
    choice = _choice(role)
    model_id, device, weight, engine = choice or ("", "cpu", 0, "none")
    enabled = bool(model_id) and engine != "none"
    pid = _pid(role) if enabled else 0
    commit = _process_commit(pid) if pid else 0
    if record and commit:
        remember_peak(role, model_id, device, commit, 0)
    recorded = peak_of(role, model_id, device) if enabled else None
    ask_commit, ask_vram = ask_for(
        weight,
        device,
        room.total_vram,
        recorded,
        role=role,
        model_id=model_id,
    )
    seat = Seat(
        role=role,
        up=_is_up(role),
        enabled=enabled,
        load_seconds=load_seconds(role, model_id, device) if enabled else DEFAULT_LOAD.get(role, 30.0),
        ask_commit=ask_commit,
        ask_vram=ask_vram,
        held_commit=commit,
        held_vram=ask_vram,
    )
    with _guard:
        _activity(seat)
    return seat


def _activity(seat: Seat) -> None:
    """Refresh the flags that can change while sampling. Caller holds _guard."""
    seat.working = seat.role in _working
    seat.booting = seat.role in _booting
    seat.preload = seat.role in _preload
    seat.pinned = _pinned(seat.role, _phase) or seat.working


def _is_up(role: str) -> bool:
    """The process is alive. Health is the starter's job, not the two-second check."""
    if role == "text":
        from neuralcomic.engines.llm import engine

        proc = engine._proc
        return proc is not None and proc.poll() is None and engine._loaded is not None
    if role == "image":
        from neuralcomic.engines.image import resident

        return resident.live_pid() is not None
    return False


def _pid(role: str) -> int:
    if role == "text":
        from neuralcomic.engines.llm import engine

        proc = engine._proc
        if proc is not None and proc.poll() is None and proc.pid:
            return int(proc.pid)
    if role == "image":
        from neuralcomic.engines.image import resident

        pid = resident.live_pid()
        return int(pid or 0)
    return 0


def acquire(role: str, *, already_up: bool) -> None:
    """Stop waiting models until this one fits. Refuse when it still does not.

    A model that is already up is already the memory. A model that is about
    to start needs its high-water mark, with the floor left over.
    """
    from neuralcomic import runtime_models

    if already_up:
        return
    stopped: set[str] = set()
    while True:
        from neuralcomic.engines import proc

        if proc.cancelled() or proc.phase_aborted():
            raise RuntimeError("cancelled")
        room = read_room()
        if room is None:
            return
        with runtime_models.model_read():
            choice = _choice(role)
            if choice is None or choice[3] == "none":
                return
            model_id, device, weight, _engine = choice
            ask_commit, ask_vram = start_ask(
                role,
                weight,
                device,
                room.total_vram,
                peak_of(role, model_id, device),
                model_id,
            )
            if fits(room.free_commit, room.free_vram, ask_commit, ask_vram, room.total_vram, strict=False):
                return
            waiting = [_live_seat(item, room) for item in RESIDENTS if item != role and item not in stopped]
        # gate_plan's final fit is a projection *after* stops. Only an
        # actual reading can admit a load. Stop one victim and read again.
        victims, _ = gate_plan(waiting, role, ask_commit, ask_vram, room, already_up=False)
        if not victims:
            if _room_pending(role):
                time.sleep(0.25)
                continue
            log.info(
                "%s does not fit: asking %s commit and %s card, %s commit and %s card free",
                role,
                ask_commit,
                ask_vram,
                room.free_commit,
                room.free_vram,
            )
            raise RoomError(_refuse_text(role))
        victim = victims[0]
        log.info("stopping %s to make room for %s", victim, role)
        stopped.add(victim)
        _shed(victim)


def _refuse_text(role: str) -> str:
    if role == "image":
        return "The page could not be drawn."
    if role == "music":
        return "The music could not be composed."
    if role == "voice":
        return "The narration could not be recorded."
    return "There is not enough memory for the story model."


def _stop(role: str) -> None:
    if role == "text":
        from neuralcomic.engines.llm import engine

        engine.stop()
        return
    if role == "image":
        _stop_image()


def _room_pending(role: str) -> bool:
    """True while another model is still using the card, or has just left it."""
    from neuralcomic.engines import proc

    if proc.cancelled() or proc.phase_aborted():
        return False
    with _guard:
        if (_working | _booting) - {role}:
            return True
        # Voice and music start beside the page, often in the moment after the
        # story model or the page has left and before that memory is visible again.
        return role in {"voice", "music"} and time.monotonic() - _last_shed < SETTLE


def _shed(role: str) -> None:
    """Recheck ownership before stopping; never hold the monitor lock over an engine call."""
    global _last_shed
    with _guard:
        if role in _working or _pinned(role, _phase):
            return
        _last_shed = time.monotonic()
    _stop(role)
    with _guard:
        seat = _mind.seat(role)
        seat.shed_at = time.monotonic()
        _last_shed = seat.shed_at
        seat.fit_run = seat.strict_run = 0
        _preload.discard(role)


def _stop_image() -> None:
    from neuralcomic.engines import proc
    from neuralcomic.engines.image import resident

    with _guard:
        booting = "image" in _booting
        if booting:
            _drop.add("image")
    if booting:
        pid = resident.live_pid() or 0
        if pid:
            proc.kill_tree(pid)
        return
    resident.stop()


def note_commit(role: str, pid: int) -> None:
    """Fold a process's own high-water commit into the saved mark."""
    choice = _choice(role)
    if choice is None or pid <= 0:
        return
    remember_peak(role, choice[0], choice[1], _process_commit(pid), 0)


def _sample_vram(room: Room) -> None:
    with _guard:
        for role in _vram_base:
            _vram_min[role] = min(_vram_min.get(role, room.free_vram), room.free_vram)


def _apply(action: tuple[str, str] | None) -> None:
    global _moving
    if action is None:
        return
    kind, role = action
    if kind == "stop":
        log.info("memory is tight, stopping %s", role)
        _shed(role)
        return
    with _guard:
        if _moving or _phase != "idle" or role in _working or role in _booting:
            return
        _moving = True

    def run() -> None:
        global _moving
        try:
            if kind == "start" and role == "text":
                _start_text()
            elif kind == "start" and role == "image":
                _start_image()
        finally:
            with _guard:
                _moving = False

    try:
        threading.Thread(target=run, name=f"residency-{role}", daemon=True).start()
    except RuntimeError:
        with _guard:
            _moving = False
        raise


def _start_text() -> None:
    from neuralcomic.engines.llm import engine

    choice = _choice("text")
    if choice is None or choice[3] == "none":
        with _guard:
            _mind.seat("text").shed_at = time.monotonic()
        return
    try:
        engine.start()
    except RoomError:
        log.info("the story model stayed down, the machine is still tight")
    except Exception:
        log.exception("the story model did not come back")


def _start_image() -> None:
    from neuralcomic import runtime_models
    from neuralcomic.engines.image import resident

    try:
        with runtime_models.model_read():
            choice = runtime_models.active("image")
            device = runtime_models.active_device("image")
    except KeyError:
        return
    if choice.engine == "none":
        return
    with _guard:
        _preload.add("image")
    try:
        resident.boot(choice, device)
    except Dropped:
        log.info("the art model stopped coming up, the machine got tight")
    except RoomError:
        log.info("the art model stayed down, the machine is still tight")
        with _guard:
            _preload.discard("image")
    except Exception:
        log.exception("the art model did not come back")
        with _guard:
            _preload.discard("image")


def _tick_once() -> None:
    from neuralcomic import runtime_models

    room = read_room()
    if room is None:
        return
    _sample_vram(room)
    with runtime_models.model_read():
        seats = [_live_seat(role, room, record=True) for role in RESIDENTS]
    _remember_watch(room, seats)
    with _guard:
        for seat in seats:
            _activity(seat)
            previous = _mind.seat(seat.role)
            seat.shed_at = previous.shed_at
            seat.fit_run = previous.fit_run
            seat.strict_run = previous.strict_run
            _mind.seats[seat.role] = seat
        action = _mind.tick(room, _phase, time.monotonic(), settle_until=_settle_until)
    _apply(action)


def start_monitor() -> None:
    """Read the room every two seconds until the window closes."""
    global _monitor
    with _guard:
        if _monitor is not None and _monitor.is_alive():
            return
        _stop_monitor.clear()
        _monitor = threading.Thread(target=_loop, name="residency", daemon=True)
        _monitor.start()


def stop_monitor() -> None:
    _stop_monitor.set()


def _loop() -> None:
    while not _stop_monitor.is_set():
        try:
            _tick_once()
        except Exception:
            log.exception("memory check failed")
        _stop_monitor.wait(SAMPLE_SECONDS)


def read_room() -> Room | None:
    """Free commit and free card memory. None when the reading fails."""
    levels = _commit_levels()
    if levels is None:
        return None
    total_commit, free_commit = levels
    total, free = _card_memory()
    return Room(
        free_commit=free_commit,
        free_vram=free,
        total_vram=total,
        total_commit=total_commit,
    )


def watch_sample() -> dict | None:
    """The latest two-second reading, including what this game is holding."""
    with _guard:
        if _watch is not None:
            return dict(_watch)
    measured = _measure_watch()
    if measured is None:
        return None
    with _guard:
        return dict(_watch or measured)


def _remember_watch(room: Room, seats: list[Seat]) -> None:
    global _watch, _watch_at
    measured = _watch_values(room, seats)
    with _guard:
        _watch_at += 1
        measured["at"] = _watch_at
        _watch = measured


def _measure_watch() -> dict | None:
    """Only needed before the monitor publishes its first reading."""
    from neuralcomic import runtime_models

    room = read_room()
    if room is None:
        return None
    with runtime_models.model_read():
        seats = [_live_seat(role, room) for role in RESIDENTS if _is_up(role)]
    return _watch_values(room, seats)


def _watch_values(room: Room, seats: list[Seat]) -> dict:
    live = [seat for seat in seats if seat.up and seat.enabled]
    our_commit = sum(seat.held_commit for seat in live)
    our_vram = sum(seat.held_vram for seat in live)
    used_commit = max(0, room.total_commit - room.free_commit)
    used_vram = max(0, room.total_vram - room.free_vram)
    return {
        "free_commit": room.free_commit,
        "total_commit": room.total_commit,
        "free_vram": room.free_vram,
        "total_vram": room.total_vram,
        "our_commit": min(our_commit, used_commit),
        "our_vram": min(our_vram, used_vram),
    }


def _commit_levels() -> tuple[int, int] | None:
    if not hasattr(ctypes, "windll"):
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPageFile), int(status.ullAvailPageFile)


class _CardMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _card_memory() -> tuple[int, int]:
    """Total and free card memory from the driver. Zeros when there is no card."""
    global _card, _card_device, _card_failed
    if _card_failed:
        return 0, 0
    try:
        if _card is None:
            library = ctypes.WinDLL("nvml.dll")
            library.nvmlInit_v2.restype = ctypes.c_int
            if library.nvmlInit_v2() != 0:
                _card_failed = True
                return 0, 0
            device = ctypes.c_void_p()
            library.nvmlDeviceGetHandleByIndex_v2.argtypes = [
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            library.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            if library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)) != 0:
                _card_failed = True
                return 0, 0
            library.nvmlDeviceGetMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_CardMemory),
            ]
            library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            _card = library
            _card_device = device
        info = _CardMemory()
        if _card.nvmlDeviceGetMemoryInfo(_card_device, ctypes.byref(info)) != 0:
            return 0, 0
    except (OSError, AttributeError):
        _card_failed = True
        return 0, 0
    return max(0, int(info.total)), max(0, int(info.free))


def _process_commit(pid: int) -> int:
    """The most commit this process has held. Zero when the pid is gone."""
    if pid <= 0 or not hasattr(ctypes, "windll"):
        return 0

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0
    try:
        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return 0
        return int(counters.PeakPagefileUsage)
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)
