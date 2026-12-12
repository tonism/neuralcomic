import json
import unittest
from unittest.mock import patch

from neuralcomic import director, pipeline


class TextQueueTests(unittest.TestCase):
    def tearDown(self):
        pipeline.clear_queued_text()

    def test_a_choice_made_during_a_request_waits_until_that_request_ends(self):
        themes = {"busy": True}

        def themes_busy():
            return themes["busy"]

        with (
            patch.object(pipeline, "themes_busy", side_effect=themes_busy),
            patch.object(pipeline.runtime_models, "require_choice"),
            patch.object(pipeline.runtime_models, "active", side_effect=KeyError),
            patch.object(pipeline.runtime_models, "select") as select,
            patch.object(pipeline.llm, "stop") as stop,
            patch.object(pipeline, "warm_text_model") as warm,
            patch.object(pipeline, "roll_themes") as roll,
            patch.object(pipeline, "offer_themes") as offer,
            patch.object(pipeline, "turn_busy", return_value=False),
            patch.object(pipeline.llm, "interrupt") as interrupt,
            patch.object(pipeline._story_gap, "running", return_value=False),
        ):
            pipeline.queue_text_model("qwen36-35b", "hybrid")
            interrupt.assert_called_once()
            pipeline.flush_queued_text()
            select.assert_not_called()
            self.assertEqual(pipeline.queued_text()[:2], ("qwen36-35b", "hybrid"))
            themes["busy"] = False
            pipeline.flush_queued_text()
        select.assert_called_once_with("text", "qwen36-35b", "hybrid")
        stop.assert_called_once()
        warm.assert_called_once_with(block=True)
        roll.assert_called_once()
        offer.assert_not_called()
        self.assertIsNone(pipeline.queued_text())

    def test_asking_for_worlds_starts_them_when_the_story_model_is_already_chosen(self):
        option = type("Option", (), {"present": True})()
        with (
            patch.object(pipeline.runtime_models, "active", return_value=option),
            patch.object(pipeline, "turn_busy", return_value=False),
            patch.object(pipeline, "offer_themes") as offer,
            patch.object(pipeline, "_resume_styles"),
        ):
            pipeline.theme_status()
        offer.assert_called_once()

    def test_asking_for_worlds_waits_until_a_story_model_is_on_disk(self):
        missing = type("Option", (), {"present": False})()
        with (
            patch.object(pipeline.runtime_models, "active", return_value=missing),
            patch.object(pipeline, "turn_busy", return_value=False),
            patch.object(pipeline, "offer_themes") as offer,
            patch.object(pipeline, "_resume_styles"),
        ):
            pipeline.theme_status()
        offer.assert_not_called()

        with (
            patch.object(pipeline.runtime_models, "active", side_effect=KeyError),
            patch.object(pipeline, "turn_busy", return_value=False),
            patch.object(pipeline, "offer_themes") as offer,
            patch.object(pipeline, "_resume_styles"),
        ):
            pipeline.theme_status()
        offer.assert_not_called()

    def test_a_repeated_scene_is_sent_back_once_and_then_kept(self):
        prose = (
            "The corridor stretches in a dead end and the walls are cracked like concrete. "
            "Rain slicks the floor in a slow gray wash while a single flickering light cuts through."
        )
        stalled = json.dumps(
            {
                "prose": prose,
                "page": "Four panels of the same gray corridor and the same open door.",
                "choices": ["Press forward", "Linger", "Look at the door"],
                "ended": False,
                "state_add": [],
                "state_remove": [],
            }
        )
        fresh = json.dumps(
            {
                "prose": "You wipe the keycard clean on your thigh and kneel by the pipe the demon dropped.",
                "page": "Four panels of wiping the card and kneeling by the pipe.",
                "choices": ["Read the card", "Pocket the pipe", "Stand up"],
                "ended": False,
                "state_add": [],
                "state_remove": [],
            }
        )

        def parse(data, allow_repeat=False):
            return director.parse_scene(
                data,
                allow_end=True,
                previous=prose,
                allow_repeat=allow_repeat,
                overlap=0.5,
            )

        with patch.object(pipeline.llm, "chat", return_value=stalled) as chat:
            scene = pipeline._complete_json([{"role": "user", "content": "next"}], parse, presence_penalty=0.3)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args.kwargs["presence_penalty"], 0.3)
        self.assertIn("corridor", scene["prose"])

        replies = [stalled, fresh]

        def chat_then_change(*args, **kwargs):
            return replies.pop(0)

        with patch.object(pipeline.llm, "chat", side_effect=chat_then_change):
            scene = pipeline._complete_json([{"role": "user", "content": "next"}], parse, presence_penalty=0.3)
        self.assertIn("keycard", scene["prose"])
