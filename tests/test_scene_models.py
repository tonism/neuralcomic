import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from neuralcomic import pipeline, runtime_models
from neuralcomic.engines import image as image_engine
from neuralcomic.engines.image import generation_body


class SceneTacticTests(unittest.TestCase):
    def tearDown(self):
        runtime_models.clear_scene_pin()

    def _pin(self, *, keep_image: bool) -> None:
        runtime_models.pin_scene(
            {
                "schedule": {"keep_image": keep_image, "keep_text": keep_image},
                "text": {"id": "story", "device": "gpu"},
                "image": {"id": "page", "device": "gpu", "hold": True},
                "voice": {"id": "voice", "device": "cpu", "hold": False},
            }
        )

    def test_a_scene_that_still_keeps_models_leaves_the_server_up(self):
        self._pin(keep_image=True)
        with (
            patch.object(pipeline.image_engine.resident, "stop") as image_stop,
            patch.object(pipeline.llm, "stop") as text_stop,
        ):
            pipeline._use_scene_tactic()
        image_stop.assert_not_called()
        text_stop.assert_not_called()

    def test_writing_leaves_an_art_server_that_is_already_up(self):
        self._pin(keep_image=False)
        with patch.object(pipeline.image_engine.resident, "stop") as image_stop:
            pipeline._use_scene_tactic()
        image_stop.assert_not_called()


class ScenePinTests(unittest.TestCase):
    def tearDown(self):
        runtime_models.clear_scene_pin()

    def test_a_scene_keeps_the_choice_it_opened_with(self):
        runtime_models.pin_scene(
            {
                "schedule": {"keep_image": True, "keep_text": True},
                "text": {"id": "story", "device": "gpu"},
                "image": {"id": "page", "device": "hybrid", "hold": True},
                "voice": {"id": "voice", "device": "cpu", "hold": False},
            }
        )
        with patch.object(runtime_models, "_read_raw", return_value={}):
            self.assertTrue(runtime_models.scene_schedule().get("keep_image"))
            self.assertEqual(runtime_models.active_device("image"), "hybrid")
            self.assertFalse(runtime_models.holds("voice"))
            seen = {}

            def on_the_page_thread():
                seen["keep"] = runtime_models.scene_schedule().get("keep_image")
                seen["hold"] = runtime_models.holds("image")

            worker = pipeline.spawn("page", on_the_page_thread)
            worker.join()
            self.assertTrue(seen["keep"])
            self.assertTrue(seen["hold"])
        runtime_models.clear_scene_pin()
        with patch.object(runtime_models, "current_schedule", return_value={"keep_image": False}):
            self.assertFalse(runtime_models.scene_schedule().get("keep_image"))


class ResidentRequestTests(unittest.TestCase):
    def test_the_request_carries_the_seed_the_frame_and_the_reference(self):
        body = generation_body(
            "a quiet street",
            seed=17,
            width=1280,
            height=768,
            reference=b"png-bytes",
        )
        self.assertEqual(body["size"], "1280x768")
        self.assertEqual(body["output_format"], "png")
        self.assertTrue(body["prompt"].endswith("a quiet street"))
        extra = json.loads(body["prompt"].split("</sd_cpp_extra_args>")[0].split("<sd_cpp_extra_args>")[1])
        self.assertEqual(extra["seed"], 17)
        self.assertEqual(extra["ref_images"], ["data:image/png;base64,cG5nLWJ5dGVz"])

    def test_keep_loaded_draws_without_starting_the_one_shot_tool(self):
        choice = SimpleNamespace(
            id="page",
            name="Page",
            exe=Path("sd-cli.exe"),
            paths=(Path("model"), Path("vae"), Path("encoder")),
            steps=4,
        )
        with (
            patch.object(image_engine.runtime_models, "active", return_value=choice),
            patch.object(image_engine.runtime_models, "active_device", return_value="gpu"),
            patch.object(image_engine.runtime_models, "scene_schedule", return_value={"keep_image": True}),
            patch.object(Path, "is_file", return_value=True),
            patch.object(image_engine, "claim_finished_page", return_value=False),
            patch.object(image_engine, "compose_image_prompt", return_value="a street"),
            patch.object(image_engine.resident, "draw", return_value=17) as draw,
            patch.object(image_engine.proc, "run") as run,
            patch("neuralcomic.residency.acquire"),
        ):
            seed = image_engine.render_panel({}, "a street", Path("page.png"))
        self.assertEqual(seed, 17)
        draw.assert_called_once()
        run.assert_not_called()

    def test_the_switch_off_stops_the_resident_model_before_the_one_shot_tool(self):
        choice = SimpleNamespace(
            id="page",
            name="Page",
            exe=None,
            paths=(Path("model"), Path("vae"), Path("encoder")),
            steps=4,
        )
        with (
            patch.object(image_engine.runtime_models, "active", return_value=choice),
            patch.object(image_engine.runtime_models, "active_device", return_value="gpu"),
            patch.object(image_engine.runtime_models, "scene_schedule", return_value={"keep_image": False}),
            patch.object(Path, "is_file", return_value=True),
            patch.object(image_engine, "claim_finished_page", return_value=False),
            patch.object(image_engine, "compose_image_prompt", return_value="a street"),
            patch.object(image_engine.config, "sd_exe", return_value=None),
            patch.object(image_engine.resident, "stop") as stop,
            patch("neuralcomic.residency.acquire"),
        ):
            with self.assertRaises(RuntimeError):
                image_engine.render_panel({}, "a street", Path("page.png"))
        stop.assert_called_once()

    def test_a_long_resident_picture_is_saved_as_the_draw(self):
        """The server answers before the weights are in memory.

        The picture request is the long part. That duration has to land on
        the art card, not only the moment the port opened.
        """
        from neuralcomic import timings

        choice = SimpleNamespace(id="anima-aio", name="Anima", steps=8, flags=())
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20 + b"xxxxIENDyyyy"
        clock = {"t": 10.0}

        def monotonic():
            return clock["t"]

        def post(_body):
            clock["t"] = 384.0
            return {"data": [{"b64_json": base64.b64encode(png).decode("ascii")}]}

        with tempfile.TemporaryDirectory() as folder:
            timings._model_override = Path(folder)
            try:
                with (
                    patch("neuralcomic.residency.acquire"),
                    patch.object(image_engine.resident, "_ensure", return_value=0.7),
                    patch.object(image_engine.resident, "_post", side_effect=post),
                    patch.object(image_engine.time, "monotonic", side_effect=monotonic),
                    patch.object(image_engine.proc, "cancelled", return_value=False),
                    patch.object(image_engine.runtime_models, "page_size", return_value=(1280, 768)),
                ):
                    image_engine.resident.draw(choice, "cpu", "a street", Path(folder) / "p0.png", 1)
                recorded = timings.clock("image", "anima-aio", "cpu")
            finally:
                timings._model_override = None
        self.assertEqual(recorded["load_seconds"], 0.7)
        self.assertEqual(recorded["work_seconds"], 374.0)

    def test_a_flat_color_is_not_a_page(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            white = root / "white.png"
            gray = root / "gray.png"
            drawn = root / "drawn.png"
            Image.new("RGB", (80, 48), (255, 255, 255)).save(white)
            Image.new("RGB", (80, 48), (248, 248, 248)).save(gray)
            picture = Image.new("RGB", (80, 48), (244, 240, 232))
            picture.putpixel((12, 20), (24, 28, 36))
            picture.save(drawn)
            self.assertTrue(image_engine.page_is_flat(white))
            self.assertTrue(image_engine.page_is_flat(gray))
            self.assertFalse(image_engine.page_is_flat(drawn))
            self.assertFalse(image_engine.claim_finished_page(white))
            self.assertFalse(white.exists())

    def test_a_flat_page_is_drawn_once_more_before_it_is_reported(self):
        calls = []

        def draw(*_args, **_kwargs):
            calls.append(1)
            raise image_engine.BlankPage("The page came out blank.")

        with patch.object(image_engine, "_draw_panel", draw):
            with self.assertRaises(RuntimeError) as caught:
                image_engine.render_panel({}, "a street", Path("page.png"), seed=4)
        self.assertEqual(str(caught.exception), "The page came out blank.")
        self.assertEqual(calls, [1, 1])

    def test_the_second_draw_is_kept_when_it_has_a_picture(self):
        calls = []

        def draw(*_args, **_kwargs):
            calls.append(_kwargs.get("seed"))
            if len(calls) == 1:
                raise image_engine.BlankPage("The page came out blank.")
            return 9

        with patch.object(image_engine, "_draw_panel", draw):
            seed = image_engine.render_panel({}, "a street", Path("page.png"), seed=4)
        self.assertEqual(seed, 9)
        self.assertEqual(calls, [4, None])
