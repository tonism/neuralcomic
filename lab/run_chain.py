"""Five scenes in two worlds, the way the game continues a story.

Opening at 0.9, later scenes at 0.8, presence penalty 0.3, thinking off.
Styles are fixed so every model writes the same kind of page.
Each later scene plays the first choice the model just offered.
Seeds match the old lab: 11, then 23, 37, 41, 53.

python lab/run_chain.py http://127.0.0.1:8094 lab/runs/qwen4.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuralcomic import config, director
from lab.show_chain import report

WORLDS = (
    {
        "name": "doom",
        "theme": "1994 id software's DOOM",
        "styles": {
            "writing_style": "short sentences, no jokes about the dark",
            "art_style": "1994 game-box paint, muddy reds, hard black shadows",
            "narration_style": "close, flat, almost tired",
            "music_style": "distorted guitars, double-kick drums",
            "music_bpm": 132,
        },
    },
    {
        "name": "lighthouse",
        "theme": "a stone lighthouse in a winter storm",
        "styles": {
            "writing_style": "plain, concrete sentences. No jokes.",
            "art_style": "ink and wash, cold grey, lantern yellow, nineteenth century",
            "narration_style": "close and quiet",
            "music_style": "wind, a foghorn, and a slow low pulse",
            "music_bpm": 72,
        },
    },
)
SEEDS = (11, 23, 37, 41, 53)
KNOBS = config.story_knobs()


def complete(url: str, messages, schema, name: str, temperature: float, seed: int) -> tuple[str, str]:
    payload = {
        "messages": messages,
        "temperature": temperature,
        "seed": seed,
        "presence_penalty": KNOBS["presence_penalty"],
        "max_tokens": 3072,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": director.response_format(schema, name),
    }
    response = httpx.post(url + "/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason") or ""


def attempt(url, messages, parser, schema, name, temperature, seed):
    notes = []
    conversation = messages
    raw = ""
    finish = ""
    for try_index in range(2):
        raw, finish = complete(url, conversation, schema, name, temperature, seed + try_index)
        try:
            data = director.extract_json(raw)
        except ValueError as exc:
            notes.append(f"json: {exc}")
            conversation = director.repair_messages(conversation, str(exc), raw)
            continue
        try:
            parsed = parser(data)
        except director.RetryOnce as exc:
            notes.append(str(exc))
            if try_index == 0:
                conversation = director.repair_messages(conversation, str(exc), raw)
                continue
            try:
                parsed = parser(data, allow_repeat=True)
            except ValueError as exc:
                notes.append(f"parse: {exc}")
                return {"ok": False, "tries": try_index + 1, "notes": notes, "raw": raw[:800], "finish": finish}
            notes.append("kept the second failure")
        except ValueError as exc:
            notes.append(f"parse: {exc}")
            conversation = director.repair_messages(conversation, str(exc), raw)
            continue
        return {"ok": True, "tries": try_index + 1, "notes": notes, "parsed": parsed, "finish": finish}
    return {"ok": False, "tries": 2, "notes": notes, "raw": raw[:800], "finish": finish}


def scene_row(scene: dict, notes: list, tries: int, finish: str) -> dict:
    panel = (scene.get("panels") or [{}])[0]
    return {
        "tries": tries,
        "notes": notes,
        "finish": finish,
        "prose": scene.get("prose") or "",
        "page": panel.get("image_prompt") or "",
        "choices": scene.get("choices") or [],
        "ended": bool(scene.get("ended")),
        "cue": scene.get("cue") or "",
    }


def play(url: str, world: dict) -> dict:
    styles = world["styles"]
    opening = attempt(
        url,
        director.opening_messages(world["theme"], styles),
        director.parse_opening,
        director.OPENING_SCHEMA,
        "opening",
        KNOBS["opening_temperature"],
        SEEDS[0],
    )
    record = {"theme": world["theme"], "styles": styles, "scenes": []}
    if not opening["ok"]:
        record["failed"] = opening
        return record
    bible, scene = opening["parsed"]
    director.install_styles(bible, styles)
    session = {
        "theme": world["theme"],
        "bible": bible,
        "state": [],
        "scenes": [],
        "story_so_far": "",
        "summarized_through": 0,
    }
    row = scene_row(scene, opening["notes"], opening["tries"], opening["finish"])
    row["action"] = None
    row["lore"] = bible.get("lore") or ""
    row["protagonist"] = bible.get("protagonist") or ""
    record["scenes"].append(row)
    session["state"] = director.apply_state([], scene.get("state_add") or [], scene.get("state_remove") or [])
    scene["action"] = None
    session["scenes"].append(scene)
    row["state"] = list(session["state"])
    print(f"  {world['name']} 1", flush=True)
    for index in range(1, 5):
        choices = scene.get("choices") or []
        if scene.get("ended") or not choices:
            break
        action = choices[0]
        previous = scene.get("prose") or ""
        follow = attempt(
            url,
            director.next_messages(session, action),
            lambda data, allow_repeat=False, previous=previous: director.parse_scene(
                data, allow_end=True, previous=previous, allow_repeat=allow_repeat
            ),
            director.SCENE_SCHEMA,
            "scene",
            KNOBS["scene_temperature"],
            SEEDS[index],
        )
        if not follow["ok"]:
            record["scenes"].append(
                {"action": action, "ok": False, "notes": follow["notes"], "raw": follow.get("raw", "")}
            )
            print(f"  {world['name']} {index + 1} failed", flush=True)
            break
        scene = follow["parsed"]
        row = scene_row(scene, follow["notes"], follow["tries"], follow["finish"])
        row["action"] = action
        session["state"] = director.apply_state(
            session["state"], scene.get("state_add") or [], scene.get("state_remove") or []
        )
        row["state"] = list(session["state"])
        scene["action"] = action
        session["scenes"].append(scene)
        record["scenes"].append(row)
        print(f"  {world['name']} {index + 1}", flush=True)
    return record


_SYSTEM = director.SYSTEM
_OPENING = director.OPENING_SYSTEM
_LINE = director.LORE_SPEND


def install_line(line: str) -> None:
    """Swap the one director sentence. An empty line removes it."""
    director.SYSTEM = _SYSTEM.replace(_LINE, line)
    director.OPENING_SYSTEM = _OPENING.replace(_LINE, line)
    director.LORE_SPEND = line


def main() -> None:
    url = sys.argv[1].rstrip("/")
    dest = Path(sys.argv[2])
    if len(sys.argv) > 3:
        install_line(sys.argv[3])
    worlds = []
    for world in WORLDS:
        print(world["name"], flush=True)
        worlds.append({"name": world["name"], **play(url, world)})
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"worlds": worlds}, indent=2), encoding="utf-8")
    print(dest, flush=True)
    report(dest)


if __name__ == "__main__":
    main()
