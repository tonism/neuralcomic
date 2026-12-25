import unittest

from neuralcomic.director import (
    OPENING_SCHEMA,
    SCENE_SCHEMA,
    THEME_SCHEMA,
    apply_state,
    compose_image_prompt,
    extract_json,
    fold_end,
    history_block,
    LORE_SPEND,
    next_messages,
    opening_messages,
    with_line,
    with_remind,
    parse_opening,
    parse_scene,
    parse_styles,
    parse_themes,
    strip_thinking,
    style_messages,
)


class DirectorTests(unittest.TestCase):
    def test_a_reminder_restates_the_theme_and_the_voice(self):
        styles = {"art_style": "ink and wash", "music_bpm": 80}
        messages = opening_messages("a stone lighthouse", styles)
        reminded = with_remind(messages, "a stone lighthouse")
        self.assertEqual(messages[1]["content"], opening_messages("a stone lighthouse", styles)[1]["content"])
        self.assertTrue(
            reminded[1]["content"].endswith(
                "The place is a stone lighthouse. prose starts with You. Do not say the protagonist or the player."
            )
        )
        styled = with_remind(messages, "a stone lighthouse", "short sentences, no jokes")
        self.assertTrue(
            styled[1]["content"].endswith(
                "The place is a stone lighthouse. prose starts with You. "
                "Do not say the protagonist or the player. "
                "Write prose, choices, and state phrases in this style: short sentences, no jokes."
            )
        )
        self.assertNotIn("The place is", messages[1]["content"])

    def test_a_shorter_line_replaces_the_shared_sentence_in_the_system_prompt(self):
        messages = opening_messages("a stone lighthouse", {"music_bpm": 80})
        swapped = with_line(messages, "Use the backstory.")
        self.assertIn(LORE_SPEND, messages[0]["content"])
        self.assertIn("Use the backstory.", swapped[0]["content"])
        self.assertNotIn(LORE_SPEND, swapped[0]["content"])
        self.assertNotIn("Use the backstory.", swapped[1]["content"])
        self.assertEqual(with_line(messages, "  ")[0]["content"], messages[0]["content"])
        followed = next_messages(
            {
                "theme": "a dock",
                "bible": {
                    "protagonist": "a keeper in a wool coat",
                    "lore": "The lamp has been dark since the last supply boat.",
                    "writing_style": "plain sentences",
                    "image_style": "ink",
                    "music_style": "a foghorn",
                    "music_bpm": 72,
                },
                "state": [],
                "scenes": [],
                "story_so_far": "",
                "summarized_through": 0,
            },
            "Climb the stair",
        )
        later = with_line(followed, "One thing was left behind.")
        self.assertIn("One thing was left behind.", later[0]["content"])
        self.assertNotIn(LORE_SPEND, later[0]["content"])
        self.assertNotIn("One thing was left behind.", later[1]["content"])

    def test_one_schema_holds_the_story_and_the_sidebar(self):
        self.assertEqual(
            SCENE_SCHEMA["required"],
            [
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
            ],
        )
        self.assertEqual(SCENE_SCHEMA["properties"]["music"]["enum"], ["hold", "lean", "break"])
        for key in ("protagonist", "lore"):
            self.assertIn(key, OPENING_SCHEMA["required"])
            self.assertIn(key, OPENING_SCHEMA["properties"])
        for key in ("image_style", "tone", "music_bpm"):
            self.assertNotIn(key, OPENING_SCHEMA["required"])
        self.assertNotIn("music_bpm", SCENE_SCHEMA["required"])

    def test_theme_schema_demands_three_filled_worlds(self):
        themes = THEME_SCHEMA["properties"]["themes"]
        item = themes["items"]["properties"]
        self.assertEqual(themes["minItems"], 3)
        self.assertEqual(themes["maxItems"], 3)
        self.assertGreaterEqual(item["theme"]["minLength"], 8)
        self.assertNotIn("visual_style", item)

    def test_strip_thinking(self):
        raw = '<think>plan the scene</think>\n{"prose":"ok"}'
        self.assertEqual(strip_thinking(raw), '{"prose":"ok"}')

    def test_a_quote_that_swallows_the_rest_of_the_object_is_cut_out(self):
        scene = parse_scene(
            {
                "prose": (
                    'He slides a keycard across the bar. "Trust nothing else.",'
                    '"page":"Panel 1: a rusted keycard.","choices":["Take the keycard",'
                    '"Ask who leads them","Demand the name"],"ended":false,'
                    '"state_add":["Rusted keycard in hand"],"state_remove":["Inside the bar"]}>'
                ),
                "page": "Panel 1: a rusted keycard on wet wood beside a blue eye.",
                "choices": ["Take the keycard", "Ask who leads them", "Demand the name"],
                "ended": False,
            },
            allow_end=True,
        )
        self.assertEqual(scene["prose"], 'He slides a keycard across the bar. "Trust nothing else."')
        self.assertIn("wet wood", scene["panels"][0]["image_prompt"])

    def test_extract_json_from_fenced_reply(self):
        raw = '```json\n{"prose": "A door.", "panels": [], "choices": []}\n```'
        self.assertEqual(extract_json(raw)["prose"], "A door.")

    def test_extract_json_repairs_a_trailing_comma_and_a_cut_off_reply(self):
        comma = (
            '{"prose": "You find a rusted pipe behind the crate and lift it.", '
            '"page": "Four panels of lifting the pipe.", '
            '"choices": ["Swing", "Drop it", "Listen"], '
            '"ended": false, "state_add": [], "state_remove": [],}'
        )
        self.assertIn("rusted pipe", extract_json(comma)["prose"])
        cut_off = (
            '{"prose": "You find a rusted pipe behind the crate and lift it.", '
            '"page": "Four panels of lifting the pipe.", '
            '"choices": ["Swing", "Drop it", "Listen"], '
            '"ended": false, "state_add": [], "state_remove": ['
        )
        repaired = extract_json(cut_off)
        self.assertEqual(repaired["choices"], ["Swing", "Drop it", "Listen"])
        self.assertEqual(repaired["state_remove"], [])

    def test_extract_json_closes_a_prose_string_that_swallowed_the_object(self):
        raw = (
            '{"prose": "He slides a keycard across the bar. "Trust nothing else.", '
            '"page": "Panel 1: a rusted keycard on wet wood.", '
            '"choices": ["Take the keycard", "Ask who leads them", "Demand the name"], '
            '"ended": false, "state_add": [], "state_remove": []}'
        )
        data = extract_json(raw)
        self.assertIn("keycard", data["prose"])
        self.assertNotIn('"page"', data["prose"])
        self.assertIn("wet wood", data["page"])

    def test_a_scene_that_reuses_half_its_wording_is_rejected(self):
        from neuralcomic.director import prose_overlap

        previous = (
            "The corridor stretches in a dead end, the walls cracked like concrete. "
            "Rain slicks the floor in a slow gray wash. A single flickering light cuts through the haze."
        )
        stalled = (
            "The corridor stretches without end, the walls cracked like concrete, "
            "the floor a mirror of gray wash. A single flickering light cuts through the haze."
        )
        fresh = "You wipe the keycard clean on your thigh and kneel by the pipe the demon dropped beside the crate."
        self.assertGreaterEqual(prose_overlap(stalled, previous), 0.5)
        self.assertLess(prose_overlap(fresh, previous), 0.5)
        with self.assertRaises(ValueError):
            parse_scene(
                {
                    "prose": stalled,
                    "page": "Four panels of the same gray corridor and the same open door.",
                    "choices": ["Press forward", "Linger", "Look at the door"],
                    "ended": False,
                },
                allow_end=True,
                previous=previous,
                overlap=0.5,
            )
        kept = parse_scene(
            {
                "prose": stalled,
                "page": "Four panels of the same gray corridor and the same open door.",
                "choices": ["Press forward", "Linger", "Look at the door"],
                "ended": False,
            },
            allow_end=True,
            previous=previous,
            overlap=0.5,
            allow_repeat=True,
        )
        self.assertIn("gray wash", kept["prose"])
        moved = parse_scene(
            {
                "prose": fresh,
                "page": "Four panels of wiping the card and kneeling by the pipe.",
                "choices": ["Read the card", "Pocket the pipe", "Stand up"],
                "ended": False,
            },
            allow_end=True,
            previous=previous,
            overlap=0.5,
        )
        self.assertIn("keycard", moved["prose"])

    def test_opening_requires_bible_and_three_choices(self):
        data = {
            "protagonist": "a courier in scorched green armor, short black hair, face bare",
            "image_style": "1993 pixel-noir, limited palette, hard flashlight falloff",
            "lore": "Mars is a maze of iron and hell. The company does not answer the radio.",
            "tone": "short, dry, never joking about the dark",
            "music_theme": "low pulse, muted brass, slow and airless",
            "music_bpm": 72,
            "prose": "You wake under a flickering armor lamp in the iron maze of Mars. Hell is already in the corridor, and the company does not answer.",
            "panels": [
                {
                    "narration": "The lamp dies as the corridor breathes.",
                    "image_prompt": "a courier crouched in a steel corridor as the only lamp fails",
                }
            ],
            "choices": ["Check the shotgun", "Back into the dark", "Call the radio again"],
            "ended": False,
        }
        bible, scene = parse_opening(data)
        self.assertIn("courier", bible["protagonist"])
        self.assertIn("Mars", bible["lore"])
        self.assertNotIn("music_theme", bible)
        self.assertEqual(scene["music"], "break")
        self.assertEqual(scene["music_theme"], "")
        self.assertEqual(len(scene["choices"]), 3)
        self.assertFalse(scene["ended"])

    def test_an_opening_that_ignores_its_bible_is_sent_back(self):
        from neuralcomic.director import ThinOpening

        data = {
            "protagonist": "a courier in scorched green armor, short black hair, face bare",
            "image_style": "1993 pixel-noir, limited palette, hard flashlight falloff",
            "lore": "Mars is a maze of iron and hell. The company does not answer the radio.",
            "tone": "short, dry, never joking about the dark",
            "music_theme": "a single piano, slow and spare",
            "music_bpm": 84,
            "prose": "Rain finds a quiet kitchen, and the kettle clicks off by itself.",
            "page": "One wide panel of a quiet kitchen and a kettle.",
            "choices": ["Pour the cup", "Open the window", "Sit down"],
            "ended": False,
        }
        with self.assertRaises(ThinOpening):
            parse_opening(data, overlap=0.25)
        bible, scene = parse_opening(data, overlap=0.25, allow_repeat=True)
        self.assertIn("kitchen", scene["prose"])
        self.assertIn("Mars", bible["lore"])

    def test_opening_cannot_end(self):
        data = {
            "protagonist": "a courier in scorched green armor, short black hair, face bare",
            "image_style": "1993 pixel-noir, limited palette, hard flashlight falloff",
            "lore": "Mars is a maze of iron and hell. The company does not answer the radio.",
            "tone": "short and dry",
            "music_theme": "low pulse, muted brass, slow and airless",
            "music_bpm": 72,
            "prose": "You wake under a flickering armor lamp and the story is somehow over.",
            "panels": [
                {
                    "narration": "Everything stops.",
                    "image_prompt": "a courier standing still in a steel corridor",
                }
            ],
            "choices": [],
            "ended": True,
        }
        with self.assertRaises(ValueError):
            parse_opening(data)

    def test_history_is_transcript_not_stats(self):
        session = {
            "theme": "1993 DOOM",
            "bible": {
                "protagonist": "a courier in scorched green armor",
                "lore": "Mars is a maze.",
                "tone": "dry",
            },
            "story_so_far": "You left the landing bay.",
            "summarized_through": 1,
            "scenes": [
                {"action": None, "prose": "You landed."},
                {"action": "Open the door", "prose": "The door opens onto fire."},
            ],
        }
        block = history_block(session)
        self.assertIn("landing bay", block)
        self.assertIn("Open the door", block)
        self.assertNotIn("hit points", block.lower())
        prompt = next_messages(session, "Step through")[1]["content"]
        self.assertIn("1993 DOOM", prompt)
        self.assertIn("Step through", prompt)
        self.assertIn("WRITING: dry", prompt)
        self.assertIn("prose, choices, and state phrases follow the WRITING line above.", prompt)
        self.assertIn("Leave music_theme empty", prompt)
        self.assertIn("fresh_page", prompt)
        self.assertIn("Prefer music hold", prompt)
        self.assertIn(LORE_SPEND, next_messages(session, "Step through")[0]["content"])
        self.assertNotIn(LORE_SPEND, prompt)
        self.assertNotIn("contradict", prompt.lower())
        self.assertNotIn("grown long", prompt)
        self.assertNotIn("inventory", prompt.lower())
        crowded = dict(session)
        crowded["state"] = [f"fact {index}" for index in range(11)]
        crowded_prompt = next_messages(crowded, "Step through")[1]["content"]
        self.assertIn("STATE has grown long", crowded_prompt)

    def test_image_prompt_locks_style_and_forbids_text(self):
        prompt = compose_image_prompt(
            {
                "protagonist": "a courier in scorched green armor, face bare",
                "image_style": "1993 game-box painting, muddy reds, hard black shadows",
            },
            "the courier aims down a burning corridor",
        )
        self.assertIn("burning corridor", prompt)
        self.assertIn("scorched green armor", prompt)
        self.assertIn("1993 game-box painting", prompt)
        self.assertIn("No written text", prompt)
        self.assertIn("comic-book page", prompt)
        self.assertIn("ordinary comic layout", prompt)
        self.assertIn("only on a panel the description singles out", prompt)
        self.assertNotIn("two rows", prompt)

    def test_state_list_adds_and_removes_phrases(self):
        scene = parse_scene(
            {
                "prose": "You pocket the iron key and leave the gate open behind you.",
                "panels": [
                    {
                        "narration": "The key is cold in your hand.",
                        "image_prompt": "a hand closing around an iron key in a stone gateway",
                    }
                ],
                "choices": ["Climb the stair", "Lock the gate", "Call out"],
                "state_add": ["iron key in hand", "gate left open"],
                "state_remove": ["lost in the yard"],
            },
            allow_end=True,
        )
        updated = apply_state(["lost in the yard", "iron key in hand"], scene["state_add"], scene["state_remove"])
        self.assertEqual(updated, ["iron key in hand", "gate left open"])
        widened = apply_state(
            ["Inside The Rusty Circuit", "Katana on back"],
            [],
            ["Inside The Rusty Circuit Bar"],
        )
        self.assertEqual(widened, ["Katana on back"])

    def test_snake_case_state_becomes_words(self):
        scene = parse_scene(
            {
                "prose": "You keep the shotgun and step onto the red dust.",
                "panels": [
                    {
                        "narration": "The dust is warm under your boots.",
                        "image_prompt": "boots on red dust outside a metal door",
                    }
                ],
                "choices": ["Check the door", "Reload", "Look up"],
                "state_add": ["holding_the_shotgun", "on_mars"],
                "state_remove": ["lost_in_the_yard"],
            },
            allow_end=True,
        )
        self.assertEqual(scene["state_add"], ["holding the shotgun", "on mars"])
        updated = apply_state(
            ["lost_in_the_yard", "holding_the_shotgun"],
            scene["state_add"],
            scene["state_remove"],
        )
        self.assertEqual(updated, ["holding the shotgun", "on mars"])

    def test_next_prompt_quotes_the_state_list(self):
        session = {
            "theme": "medieval",
            "bible": {
                "protagonist": "a mud-stained squire with a dented helm",
                "lore": "The keep is between lords.",
                "tone": "plain",
            },
            "story_so_far": "",
            "summarized_through": 0,
            "state": ["iron key in hand"],
            "scenes": [],
        }
        prompt = next_messages(session, "Try the lock")[1]["content"]
        self.assertIn("iron key in hand", prompt)
        self.assertNotIn("STATE has grown long", prompt)
        crowded = {**session, "state": [f"fact {index}" for index in range(11)]}
        hinted = next_messages(crowded, "Try the lock")[1]["content"]
        self.assertIn("STATE has grown long", hinted)

    def test_a_copied_scene_is_rejected(self):
        previous = (
            "You wait. The Pinky shuffles past, its back exposed, the rusted pipe hanging "
            "uselessly from its claw. You do not fire. Not yet. You let the beast take three "
            "more heavy steps, the sound of its breathing a wet rasp in the fog."
        )
        copied = previous.replace("You wait.", "You hold your fire.", 1)
        with self.assertRaises(ValueError) as caught:
            parse_scene(
                {
                    "prose": copied,
                    "page": "The marine wipes a keycard while the Pinky walks away.",
                    "choices": ["Fire", "Loot the body", "Follow"],
                    "ended": False,
                },
                allow_end=True,
                previous=previous,
            )
        self.assertIn("repeats the previous scene", str(caught.exception))
        fresh = parse_scene(
            {
                "prose": "You wipe the keycard clean on your thigh and kneel by the pipe the Pinky dropped.",
                "page": "Four panels of wiping the card and kneeling by the pipe.",
                "choices": ["Fire", "Loot the body", "Follow"],
                "ended": False,
            },
            allow_end=True,
            previous=previous,
        )
        self.assertIn("wipe the keycard", fresh["prose"])

    def test_three_copies_of_one_action_are_rejected(self):
        body = {
            "prose": "You stand on the dock and the city does not know your name yet.",
            "page": "One wide panel of a dock and a closed gate.",
            "ended": False,
        }
        with self.assertRaisesRegex(ValueError, "three different actions"):
            parse_scene({**body, "choices": ["Action", "Action", "Action"]}, allow_end=True)
        with self.assertRaisesRegex(ValueError, "three different actions"):
            parse_scene({**body, "choices": ["Action", " action ", "Action."]}, allow_end=True)
        scene = parse_scene(
            {**body, "choices": ["Open the gate", "Walk the dock", "Call out"]},
            allow_end=True,
        )
        self.assertEqual(scene["choices"], ["Open the gate", "Walk the dock", "Call out"])

    def test_scene_is_one_comic_page(self):
        scene = parse_scene(
            {
                "prose": "Rain finds the chapel before you do, and the yard keeps what the storm drops.",
                "page": "A page of four panels: the gate, the cloak, the barred door, a hand on the iron.",
                "choices": ["Push the door", "Circle the yard", "Call out"],
            },
            allow_end=True,
        )
        self.assertEqual(len(scene["panels"]), 1)
        self.assertEqual(scene["panels"][0]["narration"], scene["prose"])
        self.assertIn("four panels", scene["panels"][0]["image_prompt"])

    def test_worlds_are_theme_names(self):
        from neuralcomic.director import repair_messages

        themes = parse_themes(
            {
                "worlds": [
                    {"theme": "Ancient Egypt", "visual_style": "limestone, hot gold, hard noon, antiquity"},
                    {"theme": "a cyberpunk pier", "look": "neon rain, cold blue, night, wide lens"},
                    {"name": "an orchard under glass", "style": "ink wash, grey-green, wet dusk"},
                    {"theme": "a blank place", "visual_style": "..."},
                ]
            }
        )
        self.assertEqual(
            [item["theme"] for item in themes],
            ["Ancient Egypt", "a cyberpunk pier", "an orchard under glass"],
        )
        with self.assertRaisesRegex(ValueError, "need 3 themes"):
            parse_themes(
                {
                    "themes": [
                        {"theme": "one", "visual_style": "..."},
                        {"theme": "two", "visual_style": "..."},
                        {"theme": "three", "visual_style": "medium, palette, lighting, era, lens"},
                    ]
                }
            )
        repaired = repair_messages(
            [{"role": "user", "content": "Propose three themes."}],
            "need 3 themes",
            '{"themes":[]}',
        )
        self.assertEqual(repaired[1]["role"], "assistant")
        self.assertEqual(repaired[2]["role"], "user")

    def test_themes_are_three_distinct_phrases(self):
        themes = parse_themes(
            {
                "themes": [
                    {"theme": "a drowned orchard", "visual_style": "ink wash, grey-green, wet dusk"},
                    {"theme": "a drowned orchard", "visual_style": "ink wash, grey-green, wet dusk"},
                    {"theme": "orbital salvage", "visual_style": "hard vacuum light, cold metal, wide lens"},
                    {"theme": "dusk", "visual_style": ""},
                    {"theme": "clockwork paris", "visual_style": "etched brass, gaslight, shallow focus"},
                ]
            }
        )
        self.assertEqual(
            themes,
            [
                {"theme": "a drowned orchard"},
                {"theme": "orbital salvage"},
                {"theme": "clockwork paris"},
            ],
        )

    def test_reroll_asks_for_themes_unlike_the_last_set(self):
        from neuralcomic.director import theme_messages

        message = theme_messages(["a drowned orchard", "orbital salvage"], "ab12")[1]["content"]
        self.assertIn("a drowned orchard", message)
        self.assertIn("orbital salvage", message)
        self.assertIn("ab12", message)

    def test_a_blank_style_is_written_and_a_player_line_stays(self):
        from neuralcomic.director import apply_styles, missing_styles, player_styles

        message = style_messages(
            "1994 id software's doom",
            ["writing_style", "narration_style", "music_style", "music_bpm"],
            {"art_style": "1994 game-box paint, muddy reds"},
        )[1]["content"]
        self.assertIn("1994 id software's doom", message)
        self.assertIn("art: 1994 game-box paint, muddy reds", message)
        self.assertNotIn("Write only these fields: art_style", message)
        self.assertIn("music_style", message)
        filled = parse_styles(
            {
                "writing_style": "short sentences, no jokes about the dark",
                "narration_style": "close, flat, almost tired",
                "music_style": "distorted guitars, double-kick drums",
                "music_bpm": 132,
            },
            ["writing_style", "narration_style", "music_style", "music_bpm"],
        )
        kept = apply_styles(
            player_styles({"art_style": "1994 game-box paint, muddy reds", "music_style": "heavy metal"}),
            {**filled, "music_style": "a piano waltz", "art_style": "watercolor"},
        )
        self.assertEqual(kept["art_style"], "1994 game-box paint, muddy reds")
        self.assertEqual(kept["music_style"], "heavy metal")
        self.assertEqual(kept["music_bpm"], 132)
        self.assertEqual(missing_styles(kept), [])
        with self.assertRaises(ValueError):
            parse_styles({"writing_style": "metal"}, ["writing_style"])

    def test_a_summary_keeps_the_writing_style(self):
        from neuralcomic.director import summary_messages

        messages = summary_messages("", [{"action": "Open the door", "prose": "The door opens."}], "dry, no jokes")
        self.assertIn("The writing style of this game is: dry, no jokes", messages[0]["content"])
        self.assertIn("The door opens.", messages[1]["content"])
        plain = summary_messages("", [{"prose": "The door opens."}])
        self.assertNotIn("writing style", plain[0]["content"])

    def test_opening_message_quotes_the_theme(self):
        messages = opening_messages(
            "high magic fantasy",
            {
                "writing_style": "bright and plain",
                "art_style": "oil paint, candlelight, 1890s lens",
                "narration_style": "warm and unhurried",
                "music_style": "strings and a french horn",
                "music_bpm": 96,
            },
        )
        message = messages[1]["content"]
        system = messages[0]["content"]
        self.assertIn("high magic fantasy", message)
        self.assertIn("bright and plain", message)
        self.assertIn("Lore, prose, choices, and state phrases all follow it.", message)
        self.assertIn("Write the lore in that same writing style", system)
        self.assertIn("prose, the three choices, and every state phrase follow that line.", system)
        self.assertIn("oil paint, candlelight, 1890s lens", message)
        self.assertIn("96 BPM", message)
        self.assertIn("anchor points", system)
        self.assertIn("1 to 6 panels", system)
        self.assertIn("does not have to be a strict grid", system)
        self.assertIn("only when the story actually turns", system)
        self.assertIn("Several quiet scenes in a row can have no unusual panel", system)
        self.assertIn("Set fresh_page to true", system)
        self.assertIn("Set music to break", system)
        self.assertIn("The tempo is already chosen", system)
        self.assertIn("Prefer hold", system)
        self.assertNotIn("just arrived", system)
        self.assertIn("Do not call the protagonist the player", system)
        self.assertIn(LORE_SPEND, system)
        self.assertNotIn(LORE_SPEND, message)

    def test_music_hold_keeps_the_loop_and_lean_keeps_only_the_cue(self):
        base = {
            "prose": "You stay at the table and the lamp does not change.",
            "page": "One wide panel of the same table and the same lamp.",
            "choices": ["Ask again", "Stand up", "Look at the door"],
            "ended": False,
        }
        held = parse_scene(
            {**base, "music": "hold", "cue": "harder", "music_theme": "drums and a shout"}, allow_end=True
        )
        self.assertEqual(held["music"], "hold")
        self.assertEqual(held["cue"], "")
        self.assertEqual(held["music_theme"], "")
        leaned = parse_scene(
            {**base, "music": "lean", "cue": "sparser, almost still", "music_theme": "drums"}, allow_end=True
        )
        self.assertEqual(leaned["music"], "lean")
        self.assertEqual(leaned["cue"], "sparser, almost still")
        self.assertEqual(leaned["music_theme"], "")
        fresh = parse_scene(
            {**base, "music": "break", "cue": "", "music_theme": "solo piano, slow, minor"},
            allow_end=True,
        )
        self.assertEqual(fresh["music"], "break")
        self.assertEqual(fresh["music_theme"], "")
        self.assertEqual(fresh["cue"], "the same music, a new situation")
        missing = parse_scene(base, allow_end=True)
        self.assertEqual(missing["music"], "hold")


class StoryKnobTests(unittest.TestCase):
    def test_a_missing_knob_is_filled_in_and_a_changed_number_stays(self):
        import tempfile
        from pathlib import Path

        from neuralcomic import config

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "story.json"
            path.write_text('{"prose_overlap": 0.42}\n', encoding="utf-8")
            config.ensure_story_file(path)
            saved = __import__("json").loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["prose_overlap"], 0.42)
            self.assertEqual(saved["presence_penalty"], 0.3)
            self.assertEqual(saved["bible_overlap"], 0.25)
            self.assertEqual(saved["opening_temperature"], 0.9)
            self.assertEqual(saved["scene_temperature"], 0.8)
            self.assertEqual(saved["state_aggregate"], 10)
            self.assertEqual(saved["state_max"], 24)
            self.assertIn("aggregation hint", saved["_comment"])
            self.assertEqual(config.story_knobs(path)["prose_overlap"], 0.42)
            self.assertEqual(config.story_knobs(path)["presence_penalty"], 0.3)
            self.assertEqual(config.story_knobs(path)["bible_overlap"], 0.25)
            self.assertEqual(config.story_knobs(path)["opening_temperature"], 0.9)
            self.assertEqual(config.story_knobs(path)["scene_temperature"], 0.8)
            self.assertEqual(config.story_knobs(path)["state_aggregate"], 10)
            self.assertEqual(config.story_knobs(path)["state_max"], 24)

            path.write_text("{", encoding="utf-8")
            config.ensure_story_file(path)
            self.assertEqual(path.read_text(encoding="utf-8"), "{")
            self.assertEqual(config.story_knobs(path)["prose_overlap"], 0.5)


class MemoryWindowTests(unittest.TestCase):
    def test_a_batch_of_four_folds_once_eight_scenes_exist(self):
        from neuralcomic import config

        self.assertEqual(config.KEEP_VERBATIM, 4)
        self.assertEqual(config.FOLD_BATCH, 4)
        self.assertIsNone(fold_end(7, 0, 4, 4))
        self.assertEqual(fold_end(8, 0, 4, 4), 4)
        self.assertIsNone(fold_end(11, 4, 4, 4))
        self.assertEqual(fold_end(12, 4, 4, 4), 8)


class NarrationTests(unittest.TestCase):
    def test_sentences_become_separate_beats(self):
        from pathlib import Path

        from neuralcomic.engines.speech import narration_chunks

        chunks = narration_chunks("The door shuts.  Dust hangs in the air! You wait.")
        from neuralcomic.engines.speech import chatterbox_args, chatterbox_torch_device

        self.assertEqual(chatterbox_torch_device("cpu"), "cpu")
        self.assertEqual(chatterbox_torch_device("hybrid"), "cuda")
        args = chatterbox_args(
            Path("python.exe"),
            Path("chatterbox_run.py"),
            Path("voices/chatterbox"),
            "gpu",
            Path("line.txt"),
            Path("line.wav"),
            420,
            Path("narrator.wav"),
        )
        self.assertIn("--device", args)
        self.assertEqual(args[args.index("--device") + 1], "cuda")
        self.assertEqual(args[args.index("--prompt") + 1], "narrator.wav")
        self.assertEqual(chunks, ["The door shuts.", "Dust hangs in the air!", "You wait."])


class PageCarryTests(unittest.TestCase):
    def test_a_fresh_page_breaks_the_run_and_three_carries_force_the_next_break(self):
        from neuralcomic.director import should_carry_page

        carried = {"page_carry": True}
        clean = {"page_carry": False}
        self.assertFalse(should_carry_page([], False))
        self.assertFalse(should_carry_page([carried, carried], True))
        self.assertTrue(should_carry_page([clean], False))
        self.assertTrue(should_carry_page([carried], False))
        self.assertTrue(should_carry_page([carried, carried], False))
        self.assertFalse(should_carry_page([carried, carried, carried], False))
        self.assertTrue(should_carry_page([carried, carried, clean, carried, carried], False))

    def test_fresh_page_is_kept_from_the_scene(self):
        scene = parse_scene(
            {
                "prose": "You step out of the server room and the street noise takes the hum away.",
                "page": "One wide panel of a sidewalk and a closed door behind you.",
                "choices": ["Walk toward the corner", "Look back at the door", "Ask the officer for directions"],
                "ended": False,
                "fresh_page": "true",
            },
            allow_end=True,
        )
        self.assertTrue(scene["fresh_page"])
        stayed = parse_scene(
            {
                "prose": "You stay by the monitor and the same hum fills the same concrete room.",
                "page": "One wide panel of the same server room and the same monitor.",
                "choices": ["Listen longer", "Unplug the monitor", "Open the far door"],
                "ended": False,
                "fresh_page": "false",
            },
            allow_end=True,
        )
        self.assertFalse(stayed["fresh_page"])


class MediaTests(unittest.TestCase):
    def test_a_continue_row_names_the_models_in_role_order(self):
        from neuralcomic.session_store import session_row

        row = session_row(
            {
                "id": "a" * 32,
                "theme": "a quiet dock",
                "updated": "2026-11-01T09:00:00+00:00",
                "scenes": [{}, {}],
                "models": {"voice": "Kokoro", "text": "Granite 4.1 3B", "image": ""},
            }
        )
        self.assertEqual(row["scenes"], 2)
        self.assertEqual(
            row["models"],
            [
                {"role": "Story", "name": "Granite 4.1 3B"},
                {"role": "Voice", "name": "Kokoro"},
            ],
        )

    def test_only_referenced_files_are_kept(self):
        from neuralcomic.session_store import media_names

        names = media_names(
            {
                "panels": [
                    {"image": "s0/p0.png", "audio": "s0/p0.wav"},
                    {"image": "s0/p1.png", "audio": None},
                ]
            }
        )
        self.assertEqual(names, {"p0.png", "p0.wav", "p1.png"})


if __name__ == "__main__":
    unittest.main()
