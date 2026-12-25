"""Print a chain the lab wrote, and how much of the opening lore is still in play."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuralcomic import director

SKIP = {
    "You",
    "The",
    "A",
    "An",
    "His",
    "Her",
    "Your",
    "They",
    "It",
    "This",
    "That",
    "Then",
    "But",
    "And",
    "In",
    "On",
    "At",
    "Of",
    "To",
    "For",
    "With",
    "From",
    "When",
    "Where",
    "What",
    "Who",
    "How",
    "No",
    "Yes",
    "He",
    "She",
    "One",
}


def names(text: str) -> set[str]:
    found = set()
    for match in re.finditer(r"\b(?:19|20)\d{2}\b", text):
        if match.group() != "1994":
            found.add(match.group())
    for match in re.finditer(r"\b[A-Z]{2,}\b", text):
        if match.group() not in {"I", "A"}:
            found.add(match.group())
    for match in re.finditer(r"\b[A-Z][a-z]{2,}\b", text):
        if match.group() not in SKIP:
            found.add(match.group())
    return found


def report(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    print("=" * 20, path.name)
    for world in data["worlds"]:
        scenes = world["scenes"]
        print("---", world["name"], "scenes", len(scenes))
        lore = scenes[0].get("lore", "") if scenes else ""
        prot = scenes[0].get("protagonist", "") if scenes else ""
        anchor = lore + "\n" + prot
        named = names(anchor)
        print("LORE:", lore)
        print("WHO:", prot)
        print("NAMES:", ", ".join(sorted(named)) or "(none)")
        words = []
        for index, scene in enumerate(scenes, 1):
            prose = scene.get("prose") or ""
            if not prose:
                print("S", index, "FAILED", scene.get("notes"))
                continue
            count = len(prose.split())
            words.append(count)
            overlap = director.prose_overlap(prose, anchor)
            hit = sorted(name for name in named if re.search(r"\b" + re.escape(name) + r"\b", prose))
            print(
                f"S{index} tries={scene.get('tries')} words={count} overlap={overlap:.2f} "
                f"names={hit or '-'} notes={scene.get('notes')}"
            )
            print("  action:", scene.get("action"))
            print("  prose:", prose)
            print("  choices:", " | ".join(scene.get("choices") or []))
            print("  state:", " || ".join(scene.get("state") or []))
        last = scenes[-1] if scenes else {}
        last_prose = last.get("prose") or ""
        last_overlap = director.prose_overlap(last_prose, anchor) if last_prose else 0.0
        last_names = sorted(
            name for name in named if last_prose and re.search(r"\b" + re.escape(name) + r"\b", last_prose)
        )
        mean = sum(words) / len(words) if words else 0.0
        print(
            f"SCORE scenes={len([item for item in scenes if item.get('prose')])}/5 "
            f"mean_words={mean:.0f} last_overlap={last_overlap:.2f} last_names={last_names or '-'}"
        )
        print()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("python lab/show_chain.py lab/runs/name.json")
    for arg in sys.argv[1:]:
        report(Path(arg))


if __name__ == "__main__":
    main()
