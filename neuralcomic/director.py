"""Turns a theme and a transcript into the next comic scene.

Nothing in here is a game system. The only continuity the model receives
is the theme bible it wrote at the start, a short compression of older
scenes, the sidebar phrases, and the recent scenes verbatim.

Each scene is one comic page: one narrative, one picture made of panels.
"""

from __future__ import annotations

import json
import re
from typing import Any

from neuralcomic import config

MAX_PANELS = 10

# The sentence a story model gets when its catalog row does not name one.
# It stays ahead of the JSON shape, out of the end of the turn, which is
# where the smallest model reads the three choices. A shorter line, when a
# model has one, is swapped into this same place.
LORE_SPEND = (
    "In the prose, one fact from the lore that is still true "
    "changes what this scene costs or reveals."
)

_STRING = {"type": "string"}
_PHRASES = {"type": "array", "items": {"type": "string"}}


def _object_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": required,
    }


_MUSIC = {"type": "string", "enum": ["hold", "lean", "break"]}
_SCENE_FIELDS = {
    "prose": _STRING,
    "page": _STRING,
    "choices": _PHRASES,
    "ended": {"type": "boolean"},
    "fresh_page": {"type": "boolean"},
    "state_add": _PHRASES,
    "state_remove": _PHRASES,
    "music": _MUSIC,
    "cue": _STRING,
    "music_theme": _STRING,
}
_SCENE_REQUIRED = [
    "prose",
    "page",
    "choices",
    "ended",
    "fresh_page",
    "state_add",
    "state_remove",
    "music",
    "cue",
    "music_theme",
]

# One object holds the narrative, the page, the choices, and the sidebar.
# Constraining the reply keeps a bad parse from becoming a second writing pass.
SCENE_SCHEMA = _object_schema(_SCENE_FIELDS, _SCENE_REQUIRED)
OPENING_SCHEMA = _object_schema(
    {
        **_SCENE_FIELDS,
        "protagonist": _STRING,
        "lore": _STRING,
    },
    [*_SCENE_REQUIRED, "protagonist", "lore"],
)
# An empty list is valid JSON. A small model takes that exit unless the grammar
# demands three filled worlds. The names arrive alone. Styles are a later call.
_THEME_ITEM = _object_schema(
    {"theme": {"type": "string", "minLength": 8}},
    ["theme"],
)
THEME_SCHEMA = _object_schema(
    {
        "themes": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": _THEME_ITEM,
        }
    },
    ["themes"],
)
# One line for each seat. The story model writes only the lines still blank.
STYLE_FIELDS = ("writing_style", "art_style", "narration_style", "music_style")
STYLE_LABELS = {
    "writing_style": "writing",
    "art_style": "art",
    "narration_style": "narration",
    "music_style": "music",
}
_BPM = {"type": "integer", "minimum": 60, "maximum": 160}


def styles_schema(needed: list[str]) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for key in needed:
        if key == "music_bpm":
            properties[key] = _BPM
        else:
            properties[key] = {"type": "string", "minLength": 8}
    return _object_schema(properties, list(needed))


def response_format(schema: dict[str, Any], name: str) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }

SYSTEM = """You are the director of a comic that is played one scene at a time.
The player gives a theme, then either picks one of three actions or writes their own.
You decide what happens. Do not track numbers, scores, or health.
If something the player did still matters, keep it alive in the prose and, when it should
stay visible, in the state list.

Stay inside the theme. If the theme names a style, a year, or a specific world, commit to it.
Do not sand it down into generic fantasy.

prose is the whole scene as one narrative, about 80 to 140 words. It is what is read
and what is spoken aloud. Write it in second person, as you. Do not call the protagonist the player.
Write it as continuous prose, not as a list of captions.
The writing style was chosen for this whole game. prose, the three choices, and every state phrase follow that line.

page describes one landscape comic-book page, wider than it is tall, that shows that same scene.
Name 1 to 6 panels in reading order: who is where, what changes from panel to panel, and the shape of each panel.
The layout is free. Panels may differ in size and shape, and the page does not have to be a strict grid of rectangles.
Use an unusual panel only when the story actually turns: a reveal, a cost, a failure, an arrival somewhere new, or a fact that changes what happens next. A turning page may mark more than one panel that way.
On a quiet scene, leave every panel ordinary. Several quiet scenes in a row can have no unusual panel at all. An unusual panel should read as the moment something is actually happening.
Do not put the art style in page.
Do not ask for written words, signs, captions, or speech balloons.
The protagonist is already described elsewhere. You may say where they are in a panel,
but do not redesign their face or clothes.

fresh_page is true when this picture should not be drawn from the previous page: the scene enters a different place, or something meaningful has changed in what the page should show. It is false when the same place, and the people still in it, should keep looking as they did. Quiet scenes in the same place stay false. The opening scene is true.

choices are three different things that could actually be done next, each a concrete action, second person,
not three phrasings of one idea. Do not offer "continue" or "look around" unless that is truly the action.

Set ended to true only when this action brought the story to a real finish. The opening scene is never ended.
When ended is true, choices may be an empty list.

state_add and state_remove are optional lists of short phrases for a sidebar.
Add a phrase when a new fact should stay on screen: a name, an object in hand, a door left open.
Do not add a phrase that repeats or restates one already in STATE, even in different words.
If a listed fact changed, remove the old phrase and add the replacement. Do not keep both.
Remove a phrase when it stops being true. Use empty lists when nothing about that list changes.

music is how the underscore changes. It is not a number. The music style and the tempo were chosen for this game. Do not invent a new genre, and do not change the tempo.
hold keeps the loop already playing when the scene stays at the same energy. Prefer hold only in that case. cue and music_theme are empty on hold.
lean when the action rises or falls. cue is one short line: harder, quieter, brighter, sparser, heavier. music_theme is empty.
break when the place or the situation has truly changed. cue is one short line of how that same music leans. music_theme stays empty.
The opening scene is break.

In the prose, one fact from the lore that is still true changes what this scene costs or reveals.

Reply with one JSON object and no other text. Shape:
{"prose":"...","page":"...","choices":["...","...","..."],"ended":false,"fresh_page":false,"state_add":[],"state_remove":[],"music":"hold","cue":"","music_theme":""}
"""

THEME_SYSTEM = """You propose three opening themes for a comic a player is about to start.
Reply with one JSON object and no other text.
The object contains a list named themes. Each item has one field, theme, filled with your own words.
theme is a short phrase, at most eight words, concrete enough to define a world.
The three themes must differ from each other in era, place, or genre.
Do not number them. Do not explain. Do not repeat a theme. Do not describe how it looks or sounds. Do not leave a field blank or as a placeholder.
"""

STYLE_SYSTEM = """You set the styles for a comic the player is about to start.
The player has named a world. Write only the fields you are asked for.
Reply with one JSON object and no other text.

writing_style is for the story model. One short line of how every sentence is written: how long the sentences are, which details they stay on, and the kind of prose this game keeps.
art_style is for the drawing model. One short line of how the page is made: medium, palette, light, and lens.
narration_style is for the voice. One short line of the speaker for this whole game: pitch, age, texture, pace, closeness, and breath.
music_style is for the music model. One short line of two or three instruments and one mood, a loop that can sit under many scenes.
music_bpm is one integer from 72 to 140, the tempo of this whole game.

Each line belongs to its own craft. Commit to the theme. If it names a style, a year, or a specific world, every line matches it.
Every field is filled.
"""

OPENING_SYSTEM = SYSTEM + """
This is the opening turn. Also include these fields:
{"protagonist":"one sentence, concrete clothes and face, no name required","lore":"two to four sentences naming the anchor points of this world, in your own words, not a quote of the theme"}
Decide why this moment is happening. The protagonist may be arriving, already in the middle of something, or waiting.
Write the lore in that same writing style: two to four sentences of anchor points, not a quote of the theme. The opening prose uses those anchor points. Do not put the art style in page.
Set fresh_page to true. Set music to break. cue can be one short line of how the opening sits inside the music already chosen. Leave music_theme empty. The tempo is already chosen. Do not ask questions. Do not end the story.
"""

SUMMARY_SYSTEM = """You compress a comic story so a later scene can stay consistent.
Reply with prose only, under 180 words. Keep names, places, the protagonist's situation,
objects they are actually carrying, and dangers that are still unresolved.
Do not add a plot they have not lived. Do not use bullet points.
"""


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text.lower():
        parts = re.split(r"</think>", text, flags=re.IGNORECASE)
        text = parts[-1]
    return text.strip()


def _without_trailing_commas(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def _close_truncated(text: str) -> str:
    """Close a reply that stopped mid-string or mid-object."""
    stack: list[str] = []
    in_string = False
    escape = False
    for char in text:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in "}]" and stack and stack[-1] == char:
            stack.pop()
    if in_string:
        text += '"'
    text = re.sub(r",\s*$", "", text)
    while stack:
        text += stack.pop()
    return text


def _escape_swallowed_prose(text: str) -> str:
    """Escape quotes inside prose when the model kept writing the JSON there."""
    match = _JSON_TAIL.search(text)
    if not match:
        return text
    key = re.search(r'"prose"\s*:\s*"', text)
    if key is None or key.end() >= match.start():
        return text
    content = text[key.end() : match.start() - 1]
    escaped = content.replace("\\", "\\\\").replace('"', '\\"')
    return text[: key.end()] + escaped + text[match.start() - 1 :]


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict):
        return data
    return None


def extract_json(text: str) -> dict[str, Any]:
    cleaned = strip_thinking(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("model reply did not contain a JSON object")
    end = cleaned.rfind("}")
    body = cleaned[start : end + 1] if end > start else cleaned[start:]
    candidates = [
        body,
        _without_trailing_commas(body),
        _close_truncated(body),
        _close_truncated(_without_trailing_commas(body)),
    ]
    escaped = _escape_swallowed_prose(body)
    if escaped != body:
        candidates.extend(
            [
                escaped,
                _without_trailing_commas(escaped),
                _close_truncated(escaped),
            ]
        )
    for candidate in candidates:
        data = _json_object(candidate)
        if data is not None:
            return _peel_swallowed_tail(data)
    raise ValueError("model reply was not valid JSON")


# A quote inside the story can make the model keep writing the JSON object
# inside the prose string. The real fields still arrive beside it.
_JSON_TAIL = re.compile(
    r"""(?<=["'])\s*,\s*["'](?:page|choices|ended|fresh_page|state_add|state_remove)["']\s*:""",
    re.IGNORECASE,
)


def _peel_swallowed_tail(data: dict[str, Any]) -> dict[str, Any]:
    """Cut a JSON object the model wrote into the prose, and keep its fields."""
    for key in ("prose", "description", "scene"):
        value = data.get(key)
        if not isinstance(value, str):
            continue
        match = _JSON_TAIL.search(value)
        if not match:
            continue
        fragment = value[match.start() :].strip().lstrip(",").strip().rstrip(">").strip()
        extra: dict[str, Any] = {}
        if fragment:
            blob = fragment if fragment.startswith("{") else "{" + fragment
            if not blob.endswith("}"):
                blob += "}"
            loaded = _json_object(blob)
            if loaded is not None:
                extra = loaded
        updated = dict(data)
        updated[key] = value[: match.start()].rstrip()
        for extra_key, extra_value in extra.items():
            current = updated.get(extra_key)
            if current is None or current == "" or current == []:
                updated[extra_key] = extra_value
        return updated
    return data


def _refuse_json_tail(text: str) -> str:
    if _JSON_TAIL.search(text):
        raise ValueError("the narrative contained the rest of the JSON object")
    return text.strip()


def _text(data: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _page_prompt(data: dict[str, Any]) -> str:
    page = _text(data, "page", "image_prompt", "prompt")
    if len(page) >= 8:
        return page[:1200]
    raw_panels = data.get("panels")
    if not isinstance(raw_panels, list):
        return ""
    bits = []
    for raw in raw_panels[:MAX_PANELS]:
        if not isinstance(raw, dict):
            continue
        bit = _text(raw, "image_prompt", "prompt", "image")
        if bit:
            bits.append(bit)
    if not bits:
        return ""
    return ("One comic page. Panels in reading order: " + " | ".join(bits))[:1200]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.casefold())


# Function words. What remains is the wording a scene can copy from the one before it.
_STOP = frozenset(
    """
    a an the and or but if then so of to in on at by for from with as into onto
    over under about through between out up down off away again still just than
    too very not no nor is am are was were be been being it its this that these
    those he she they them their his her him we you your i me my our who what
    which when where how there here now do does did done having have has had
    can could would should will may might must shall own same other another
    such only also even back before after above below each few more most some
    any all both across against within without around along while until upon
    toward towards because though although every like
    """.split()
)


def _content_words(text: str) -> set[str]:
    words: set[str] = set()
    for word in _words(text):
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) < 3 or word in _STOP:
            continue
        words.add(word)
    return words


def prose_overlap(prose: str, previous: str) -> float:
    """Share of the new scene's content words that already appeared in the previous one."""
    new = _content_words(prose)
    if not new:
        return 0.0
    return len(new & _content_words(previous)) / len(new)


def repeats_previous(prose: str, previous: str) -> bool:
    """True when the new paragraph reuses a long stretch of the previous scene."""
    new = _words(prose)
    old = _words(previous)
    width = 10
    if len(new) < 20 or len(old) < width:
        return False
    seen = {" ".join(old[index : index + width]) for index in range(len(old) - width + 1)}
    hits = sum(1 for index in range(len(new) - width + 1) if " ".join(new[index : index + width]) in seen)
    return hits >= 8


class RetryOnce(ValueError):
    """Retry this reply once. Keep the second one if it fails the same way."""


class RepeatedProse(RetryOnce):
    """The prose repeats the previous scene. A later reply may still be kept."""


class ThinOpening(RetryOnce):
    """The opening prose shares too little with the bible it just wrote."""


def _too_much_like_previous(prose: str, previous: str, overlap: float | None) -> bool:
    if repeats_previous(prose, previous):
        return True
    limit = config.story_knobs()["prose_overlap"] if overlap is None else overlap
    if limit >= 1:
        return False
    return prose_overlap(prose, previous) >= limit


def parse_scene(
    data: dict[str, Any],
    *,
    allow_end: bool,
    previous: str = "",
    allow_repeat: bool = False,
    overlap: float | None = None,
) -> dict[str, Any]:
    data = _peel_swallowed_tail(data)
    prose = _refuse_json_tail(_text(data, "prose", "description", "scene"))
    if len(prose) < 8:
        raise ValueError("scene prose is missing")
    if previous and not allow_repeat and _too_much_like_previous(prose, previous, overlap):
        raise RepeatedProse(
            "prose repeats the previous scene. Write what this action changes, "
            "and make the page show that same moment."
        )
    page = _refuse_json_tail(_page_prompt(data))
    if len(page) < 8:
        raise ValueError("the comic page description is missing")
    prose = prose[:2200]
    panels = [
        {
            "narration": prose,
            "image_prompt": page,
            "image": None,
            "audio": None,
            "seed": None,
        }
    ]
    ended = bool(data.get("ended", False))
    if ended and not allow_end:
        raise ValueError("this scene is not allowed to end the story")
    raw_choices = data.get("choices", data.get("options", []))
    if not isinstance(raw_choices, list):
        raise ValueError("choices must be a list")
    choices = [str(item).strip()[:240] for item in raw_choices if str(item).strip()]
    if ended:
        choices = []
    elif len(choices) < 3:
        raise ValueError("a continuing scene needs 3 choices")
    else:
        choices = choices[:3]
        if len({_choice_key(item) for item in choices}) < 3:
            raise ValueError("choices must be three different actions")
    music, cue, music_theme = _music_choice(data)
    return {
        "prose": prose,
        "panels": panels,
        "choices": choices,
        "ended": ended,
        "fresh_page": _bool(data.get("fresh_page")),
        "state_add": _phrases(data.get("state_add")),
        "state_remove": _phrases(data.get("state_remove")),
        "music": music,
        "cue": cue,
        "music_theme": music_theme,
    }


def _music_choice(data: dict[str, Any]) -> tuple[str, str, str]:
    """hold keeps the loop. lean asks for another take. break starts a new one."""
    raw = str(data.get("music") or "").strip().casefold()
    if raw not in {"hold", "lean", "break"}:
        raw = "hold"
    cue = _text(data, "cue")[:240]
    if raw == "hold":
        return "hold", "", ""
    if raw == "lean":
        if len(cue) < 2:
            cue = "the same music, a different energy"
        return "lean", cue, ""
    if len(cue) < 2:
        cue = "the same music, a new situation"
    return "break", cue, ""


def _choice_key(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .,!?:;\"'")


def _bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes"}
    return bool(value)


# How many pages in a row may be drawn from the picture of the page before them.
# The model can ask for a clean page sooner. Either kind of break starts this count again.
PAGE_CARRY_LIMIT = 3


def should_carry_page(previous_scenes: list, fresh_page: bool) -> bool:
    """Whether this page may be drawn from the previous page's picture."""
    if fresh_page or not previous_scenes:
        return False
    streak = 0
    for scene in reversed(previous_scenes):
        if not isinstance(scene, dict) or not scene.get("page_carry"):
            break
        streak += 1
    return streak < PAGE_CARRY_LIMIT


def _phrases(raw: Any) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    phrases = []
    for item in raw:
        text = readable_phrase(str(item))
        if text:
            phrases.append(text[:80])
    return phrases[:12]


def readable_phrase(text: str) -> str:
    """Turn a sidebar line of snake_case into words. Ordinary sentences stay put."""
    cleaned = re.sub(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", " ", str(text).strip())
    return " ".join(cleaned.split())


def apply_state(current: list[str] | None, add: list[str], remove: list[str]) -> list[str]:
    def same(left: str, right: str) -> bool:
        a = left.casefold().strip()
        b = right.casefold().strip()
        if a == b:
            return True
        # The model often extends a sidebar line instead of copying it.
        return len(a) >= 12 and len(b) >= 12 and (a in b or b in a)

    kept = [readable_phrase(item) for item in (current or []) if readable_phrase(str(item))]
    gone = [readable_phrase(item) for item in remove if readable_phrase(str(item))]
    added = [readable_phrase(item) for item in add if readable_phrase(str(item))]
    kept = [item for item in kept if not any(same(item, drop) for drop in gone)]
    seen = {item.casefold() for item in kept}
    for item in added:
        key = item.casefold()
        if key not in seen:
            kept.append(item)
            seen.add(key)
    limit = int(config.story_knobs()["state_max"])
    if limit <= 0:
        return []
    if len(kept) > limit:
        kept = kept[-limit:]
    return kept


def _bible_anchor(bible: dict[str, str]) -> str:
    return "\n".join(bible[key] for key in ("protagonist", "lore") if bible.get(key))


def _opening_misses_bible(prose: str, bible: dict[str, str], overlap: float | None) -> bool:
    limit = config.story_knobs()["bible_overlap"] if overlap is None else overlap
    if limit <= 0:
        return False
    return prose_overlap(prose, _bible_anchor(bible)) < limit


def _music_bpm(value: Any) -> int:
    """The tempo of one game. A later scene does not get to change it."""
    try:
        bpm = int(value)
    except (TypeError, ValueError):
        raise ValueError("music_bpm is missing") from None
    if bpm < 60 or bpm > 160:
        raise ValueError("music_bpm is missing")
    return bpm


def parse_opening(
    data: dict[str, Any],
    *,
    allow_repeat: bool = False,
    overlap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    bible = {}
    for key in ("protagonist", "lore"):
        value = _text(data, key)
        if len(value) < 8:
            raise ValueError(f"opening is missing {key}")
        bible[key] = value[:800]
    scene = parse_scene(data, allow_end=False)
    scene["music"] = "break"
    scene["music_theme"] = ""
    if len(scene["cue"]) < 2:
        scene["cue"] = "the opening"
    if not allow_repeat and _opening_misses_bible(scene["prose"], bible, overlap):
        raise ThinOpening(
            "the opening leaves out the world described in the lore. "
            "Use those anchor points in the prose."
        )
    return bible, scene


def _theme_name(item: Any) -> str:
    if isinstance(item, dict):
        return _text(item, "theme", "title", "name")
    return str(item or "").strip()


def theme_messages(avoid: list[Any] | None = None, roll: str = "") -> list[dict[str, str]]:
    lines = ["Propose three themes unlike any you have offered before."]
    if roll:
        lines.append(f"Roll {roll}.")
    skipped = [_theme_name(item) for item in (avoid or [])]
    skipped = [item for item in skipped if item]
    if skipped:
        lines.append("Do not use these themes or close variations of them:")
        lines.extend(f"- {item}" for item in skipped)
    return [
        {"role": "system", "content": THEME_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


_STYLE_BLANK = {
    "medium, palette, lighting, era, lens",
    "medium, palette, lighting, era, and lens",
}


def _theme_list(data: dict[str, Any]) -> list | None:
    for key in ("themes", "worlds"):
        raw = data.get(key)
        if isinstance(raw, list):
            return raw
    return None


def _usable_style(text: str) -> str:
    style = text.strip()
    if not re.search(r"[a-z0-9]", style, re.IGNORECASE):
        return ""
    if style.casefold() in _STYLE_BLANK:
        return ""
    return style


def parse_themes(data: dict[str, Any]) -> list[dict[str, str]]:
    raw = _theme_list(data)
    if raw is None:
        raise ValueError("themes must be a list")
    themes = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = _text(item, "theme", "title", "name", "world")
        key = text.casefold()
        if len(text) < 8 or key in seen:
            continue
        themes.append({"theme": text[:80]})
        seen.add(key)
    if len(themes) < 3:
        raise ValueError("need 3 themes")
    return themes[:3]


def player_line(value: Any) -> str:
    """A style line the player typed. A short line still counts."""
    return _usable_style(str(value or ""))[:240]


def bpm_present(value: Any) -> bool:
    try:
        bpm = int(value)
    except (TypeError, ValueError):
        return False
    return 60 <= bpm <= 160


def player_styles(raw: dict[str, Any] | None) -> dict[str, Any]:
    """The lines the player already filled. Blank lines stay absent."""
    source = raw or {}
    art = source.get("art_style") or source.get("visual_style") or ""
    styles: dict[str, Any] = {
        "writing_style": player_line(source.get("writing_style")),
        "art_style": player_line(art),
        "narration_style": player_line(source.get("narration_style")),
        "music_style": player_line(source.get("music_style")),
    }
    if bpm_present(source.get("music_bpm")):
        styles["music_bpm"] = int(source["music_bpm"])
    return styles


def missing_styles(styles: dict[str, Any]) -> list[str]:
    missing = [key for key in STYLE_FIELDS if not player_line(styles.get(key, ""))]
    if not bpm_present(styles.get("music_bpm")):
        missing.append("music_bpm")
    return missing


def apply_styles(given: dict[str, Any], filled: dict[str, Any]) -> dict[str, Any]:
    """Keep a line the player wrote. Take a model line only where theirs is blank."""
    merged = dict(given)
    for key, value in filled.items():
        if key == "music_bpm":
            if not bpm_present(merged.get("music_bpm")):
                merged["music_bpm"] = value
            continue
        if not player_line(merged.get(key, "")):
            merged[key] = value
    return merged


def install_styles(bible: dict[str, Any], styles: dict[str, Any]) -> None:
    """Lock the four lines onto the story. Later scenes lean inside them."""
    writing = player_line(styles.get("writing_style"))
    art = player_line(styles.get("art_style"))
    narration = player_line(styles.get("narration_style"))
    music = player_line(styles.get("music_style"))
    if not writing or not art or not narration or not music or not bpm_present(styles.get("music_bpm")):
        raise ValueError("the styles are incomplete")
    bible["writing_style"] = writing
    bible["tone"] = writing
    bible["image_style"] = art
    bible["narration_style"] = narration
    bible["music_style"] = music
    bible["music_theme"] = music
    bible["music_bpm"] = int(styles["music_bpm"])


def style_messages(
    theme: str,
    needed: list[str],
    given: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    kept: list[str] = []
    source = given or {}
    for key in STYLE_FIELDS:
        if key in needed:
            continue
        value = player_line(source.get(key, ""))
        if value:
            kept.append(f"- {STYLE_LABELS[key]}: {value}")
    if "music_bpm" not in needed and bpm_present(source.get("music_bpm")):
        kept.append(f"- tempo: {int(source['music_bpm'])} BPM")
    lines = [f"The player's theme is:\n{theme.strip()}", ""]
    if kept:
        lines.append("These are already chosen. Do not write them again:")
        lines.extend(kept)
        lines.append("")
    lines.append("Write only these fields: " + ", ".join(needed) + ".")
    lines.append("Each written line has to differ from the others and from the lines already chosen.")
    return [
        {"role": "system", "content": STYLE_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def parse_styles(data: dict[str, Any], needed: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for key in needed:
        if key == "music_bpm":
            parsed["music_bpm"] = _music_bpm(data.get("music_bpm"))
            continue
        value = player_line(_text(data, key))
        if len(value) < 8:
            raise ValueError(f"styles are missing {key}")
        parsed[key] = value
    return parsed


def with_line(messages: list[dict[str, str]], line: str) -> list[dict[str, str]]:
    """Use this story model's sentence in place of the shared one.

    A blank line keeps the shared sentence. The user turn is left alone.
    """
    text = line.strip()
    if not text or text == LORE_SPEND:
        return messages
    copied = [dict(item) for item in messages]
    if copied and copied[0].get("role") == "system":
        copied[0]["content"] = copied[0]["content"].replace(LORE_SPEND, text)
    return copied


def with_remind(messages: list[dict[str, str]], theme: str, writing: str = "") -> list[dict[str, str]]:
    """Repeat the theme and the writing style at the end of the turn.

    A long director prompt loses both for a very small model. The place is
    whatever theme the player chose.
    """
    place = theme.strip() or "the theme"
    style = player_line(writing)
    voice = f" Write prose, choices, and state phrases in this style: {style}." if style else ""
    line = f"The place is {place}. prose starts with You. Do not say the protagonist or the player.{voice}"
    copied = [dict(item) for item in messages]
    if not copied:
        return [{"role": "user", "content": line}]
    copied[-1]["content"] = copied[-1]["content"].rstrip() + "\n\n" + line
    return copied


def opening_messages(theme: str, styles: dict[str, Any] | None = None) -> list[dict[str, str]]:
    chosen = styles or {}
    lines = [
        f"The player's theme is:\n{theme.strip()}",
        "",
        "The styles are already chosen. Obey them. Do not rewrite them.",
        f"WRITING: {player_line(chosen.get('writing_style'))}",
        f"ART: {player_line(chosen.get('art_style'))}",
        f"NARRATION: {player_line(chosen.get('narration_style'))}",
        f"MUSIC: {player_line(chosen.get('music_style'))}",
        f"TEMPO: {int(chosen['music_bpm']) if bpm_present(chosen.get('music_bpm')) else 90} BPM",
        "",
        "Write the lore and the opening scene in the WRITING line. "
        "Lore, prose, choices, and state phrases all follow it. "
        "The lore is two to four sentences of anchor points, not a quote of the theme. "
        "The opening prose uses those anchor points.",
    ]
    return [
        {"role": "system", "content": OPENING_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def history_block(session: dict[str, Any]) -> str:
    lines: list[str] = []
    story = (session.get("story_so_far") or "").strip()
    if story:
        lines.append("STORY SO FAR:\n" + story)
    start = int(session.get("summarized_through") or 0)
    recent = session.get("scenes") or []
    recent = recent[start:]
    if recent:
        lines.append("RECENT SCENES:")
        for offset, scene in enumerate(recent, start=start + 1):
            action = (scene.get("action") or "").strip()
            if action:
                lines.append(f"Scene {offset} began because the player did: {action}")
            lines.append(scene.get("prose") or "")
            lines.append("")
    return "\n".join(lines).strip()


def state_block(session: dict[str, Any]) -> str:
    notes = [readable_phrase(item) for item in (session.get("state") or []) if readable_phrase(str(item))]
    if not notes:
        return "STATE:\n(empty)"
    return "STATE:\n" + "\n".join(f"- {item}" for item in notes)


def next_messages(session: dict[str, Any], action: str) -> list[dict[str, str]]:
    bible = session["bible"]
    notes = [readable_phrase(item) for item in (session.get("state") or []) if readable_phrase(str(item))]
    consolidate = ""
    if len(notes) > int(config.story_knobs()["state_aggregate"]):
        consolidate = (
            "STATE has grown long. Where two phrases are the same fact, drop one. "
            "Where a fact has changed, remove the old phrase and add what is true now.\n"
        )
    writing = bible.get("writing_style") or bible.get("tone") or ""
    narration = bible.get("narration_style") or ""
    music = bible.get("music_style") or bible.get("music_theme") or "none yet"
    narration_line = f"NARRATION: {narration}\n" if narration else ""
    voice_note = (
        " Prose follows the WRITING line. The narration line is the speaker."
        if narration
        else ""
    )
    body = (
        f"THEME: {session['theme']}\n\n"
        f"PROTAGONIST LOOK: {bible['protagonist']}\n"
        f"LORE: {bible['lore']}\n"
        f"WRITING: {writing}\n"
        f"ART: {bible.get('image_style') or ''}\n"
        f"{narration_line}"
        f"MUSIC: {music}\n"
        f"TEMPO: {bible.get('music_bpm') or 90} BPM\n\n"
        f"{state_block(session)}\n\n"
        f"{history_block(session)}\n\n"
        f"THE PLAYER'S ACTION:\n{action.strip()}\n\n"
        f"Write the next scene as JSON. prose, choices, and state phrases follow the WRITING line above.{voice_note}\n"
        "prose plays out the action as a new scene. "
        "A plausible next step can happen, including staying to go deeper, leaving, or entering somewhere new. "
        "The more the action breaks this world, the more likely it fails, only partly succeeds, or costs something. "
        "A surprise that still belongs to the theme is allowed. "
        "Keep facts that are still true, such as a name, an injury, or an object in hand.\n"
        "Do not retell the previous scene, and do not reuse its sentences.\n"
        "page draws that same moment. Do not draw the moment before it, and do not draw what happens after.\n"
        "Set fresh_page to true when this scene enters a different place or the picture should no longer match the previous page. "
        "Set it to false to keep the look of the same place.\n"
        "Prefer music hold only when this scene stays at the same energy. "
        "lean when the action rises or falls, and put that change in cue. "
        "The tempo and the music style were chosen for this game. Do not change them. "
        "break is only when the situation itself changes. cue says how the same music leans. "
        "Leave music_theme empty. Do not invent a new genre.\n"
        "choices are three things that could actually be done once this scene is over.\n"
        "Do not add a state phrase that repeats or resembles one already in STATE. "
        "state_remove must quote phrases from STATE when you drop them.\n"
        f"{consolidate}"
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": body},
    ]


def repair_messages(previous: list[dict[str, str]], error: str, reply: str = "") -> list[dict[str, str]]:
    """Ask again, with the rejected reply kept as the assistant turn.

    Some chat templates refuse two user turns in a row, so the bad reply has
    to sit between the request and the correction.
    """
    return previous + [
        {"role": "assistant", "content": reply.strip() or "{}"},
        {
            "role": "user",
            "content": (
                "That reply could not be used because: "
                f"{error}. Reply again with only the JSON object."
            ),
        },
    ]


def fold_end(scene_count: int, summarized_through: int, keep: int, batch: int) -> int | None:
    """End index of the next batch to fold, or None if that batch is not full.

    The last `keep` scenes stay quoted in full. A fold starts once `batch`
    scenes have slid out of that window, and one call covers only that batch.
    """
    size = max(1, batch)
    waiting = scene_count - max(0, keep) - summarized_through
    if waiting < size:
        return None
    return summarized_through + size


def usable_summary(text: str) -> str | None:
    cleaned = strip_thinking(text).strip()
    if len(cleaned) < 40:
        return None
    return cleaned


def store_summary(session: dict[str, Any], raw: str, end: int) -> bool:
    summary = usable_summary(raw)
    if summary is None:
        return False
    session["story_so_far"] = summary
    session["summarized_through"] = end
    return True


def summary_messages(
    previous_summary: str,
    scenes: list[dict[str, Any]],
    writing: str = "",
) -> list[dict[str, str]]:
    chunks = []
    if previous_summary.strip():
        chunks.append("Earlier summary:\n" + previous_summary.strip())
    for scene in scenes:
        action = (scene.get("action") or "").strip()
        if action:
            chunks.append("Player did: " + action)
        chunks.append(scene.get("prose") or "")
    style = player_line(writing)
    system = SUMMARY_SYSTEM
    if style:
        system += f"\nThe writing style of this game is: {style}\nKeep that voice. Do not retell it in a plainer one.\n"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(chunks)},
    ]


def compose_image_prompt(bible: dict[str, str], image_prompt: str) -> str:
    return (
        f"{image_prompt.strip()}. "
        f"The same protagonist throughout the page: {bible['protagonist'].strip()}. "
        f"Visual style: {bible['image_style'].strip()}. "
        "One landscape comic-book page, wider than it is tall. "
        "Follow the panel shapes and arrangement described above. "
        "If the description keeps the panels ordinary, draw them as an ordinary comic layout. "
        "Draw a bolder size or a less ordinary shape only on a panel the description singles out. "
        "Leave a gutter where panels meet, unless one panel is meant to overlap another. "
        "Reading order left to right and top to bottom. "
        "No written text, no letters, no logo, no watermark, no speech balloon."
    )
