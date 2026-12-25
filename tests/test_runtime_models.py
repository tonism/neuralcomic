import json
import unittest
from pathlib import Path
from unittest.mock import patch

from neuralcomic import config, runtime_models
from neuralcomic.models import ModelLibrary


GB = 1_000_000_000


def stand_in_library(root: Path) -> ModelLibrary:
    """A catalog whose weights are tiny files, so a choice does not need the real models."""
    voice = root / "vendor" / "tts" / "supertonic"
    voice.mkdir(parents=True)
    for name in config.SUPERTONIC_FILES:
        (voice / name).write_bytes(b"x" * 1100)
    folder = root / "vendor" / "models" / "llm"
    folder.mkdir(parents=True)
    for name in (
        "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ):
        (folder / name).write_bytes(b"GGUF" + bytes(1_000_000 - 4))
    return ModelLibrary(root, config.ROOT / "models.json")


class PlacementTests(unittest.TestCase):
    def test_moe_stays_off_a_small_gpu(self):
        ok, reason = runtime_models.placement("moe", 20 * GB, "gpu", 4 * GB, 20 * GB, present=True)
        self.assertFalse(ok)
        self.assertIn("GPU", reason)

    def test_moe_hybrid_fits_when_ram_is_free(self):
        ok, _reason = runtime_models.placement("moe", 20 * GB, "hybrid", 4 * GB, 22 * GB, present=True)
        self.assertTrue(ok)

    def test_moe_hybrid_is_disabled_when_ram_is_tight(self):
        ok, reason = runtime_models.placement("moe", 20 * GB, "hybrid", 4 * GB, 8 * GB, present=True)
        self.assertFalse(ok)
        self.assertIn("RAM", reason)

    def test_small_dense_model_can_use_the_gpu(self):
        ok, _reason = runtime_models.placement("dense", 2_740_937_888, "gpu", 4_200_000_000, 20 * GB, present=True)
        self.assertTrue(ok)

    def test_missing_file_is_not_selectable(self):
        ok, reason = runtime_models.placement("voice", 0, "cpu", 4 * GB, 20 * GB, present=False)
        self.assertFalse(ok)
        self.assertEqual(reason, "Not on this PC")

    def test_an_unknown_size_still_counts_as_fitting(self):
        info = runtime_models.describe("voice", 0, "cpu", 4 * GB, 20 * GB, present=False)
        self.assertTrue(info["fits"])
        self.assertFalse(info["ok"])
        self.assertEqual(info["reason"], "Not on this PC")

    def test_a_model_that_cannot_split_has_no_mixed_placement(self):
        mixed = runtime_models.describe("voice", 2 * GB, "hybrid", 4 * GB, 20 * GB, present=True, splits=False)
        gpu = runtime_models.describe("voice", 2 * GB, "gpu", 4 * GB, 20 * GB, present=True, splits=False)
        self.assertFalse(mixed["supported"])
        self.assertIn("GPU", mixed["reason"])
        self.assertTrue(gpu["fits"])
        self.assertTrue(gpu["supported"])

    def test_the_music_window_is_the_free_card_minus_the_art_reserve(self):
        import importlib.util

        path = Path(__file__).resolve().parents[1] / "tools" / "ace_step_run.py"
        spec = importlib.util.spec_from_file_location("ace_step_run_window", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIsNone(module.card_window_gb(None))
        free = 4 * (1024**3)
        self.assertAlmostEqual(module.card_window_gb(free), 4 - (640 / 1024))
        self.assertEqual(module.card_window_gb(100 * 1024 * 1024), 0.0)

    def test_cpu_only_voice_rejects_gpu(self):
        ok, reason = runtime_models.placement("voice", 114_000_000, "gpu", 4 * GB, 20 * GB, present=True, cpu_only=True)
        self.assertFalse(ok)
        self.assertIn("RAM", reason)

    def test_hybrid_and_cpu_split_a_big_model_differently(self):
        weight = 20 * GB
        hybrid = runtime_models.describe("moe", weight, "hybrid", 4 * GB, 24 * GB, present=True)
        cpu = runtime_models.describe("moe", weight, "cpu", 4 * GB, 24 * GB, present=True)
        self.assertTrue(hybrid["ok"])
        self.assertTrue(cpu["ok"])
        self.assertGreater(hybrid["gpu_bytes"], 0)
        self.assertEqual(cpu["gpu_bytes"], 0)
        self.assertGreater(cpu["ram_bytes"], hybrid["ram_bytes"])
        self.assertEqual(hybrid["gpu_bytes"] + hybrid["ram_bytes"], weight)
        self.assertEqual(cpu["ram_bytes"], weight)

    def test_a_small_model_moves_between_the_card_and_memory(self):
        weight = 2_740_000_000
        both = runtime_models.describe("dense", weight, "hybrid", 4_300_000_000, 24 * GB, present=True)
        cpu = runtime_models.describe("dense", weight, "cpu", 4_300_000_000, 24 * GB, present=True)
        self.assertEqual(both["gpu_bytes"], weight)
        self.assertEqual(both["ram_bytes"], 0)
        self.assertEqual(cpu["gpu_bytes"], 0)
        self.assertEqual(cpu["ram_bytes"], weight)

    def test_a_medium_model_splits_across_the_card_and_memory(self):
        weight = 6_500_000_000
        both = runtime_models.describe("dense", weight, "hybrid", 4_300_000_000, 24 * GB, present=True)
        cpu = runtime_models.describe("dense", weight, "cpu", 4_300_000_000, 24 * GB, present=True)
        self.assertGreater(both["gpu_bytes"], 0)
        self.assertGreater(both["ram_bytes"], 0)
        self.assertLess(both["ram_bytes"], cpu["ram_bytes"])
        self.assertEqual(both["gpu_bytes"] + both["ram_bytes"], weight)
        self.assertEqual(cpu["ram_bytes"], weight)

    def test_an_image_file_is_estimated_like_any_other_file(self):
        weight = 8_900_000_000
        room = 6 * GB - runtime_models.VRAM_HEADROOM
        image = runtime_models.describe("image", weight, "hybrid", 6 * GB, 24 * GB, present=True)
        text = runtime_models.describe("dense", weight, "hybrid", 6 * GB, 24 * GB, present=True)
        cpu = runtime_models.describe("image", weight, "cpu", 6 * GB, 24 * GB, present=True)
        self.assertEqual(image["gpu_bytes"], text["gpu_bytes"])
        self.assertEqual(image["ram_bytes"], text["ram_bytes"])
        self.assertEqual(image["gpu_bytes"], room)
        self.assertEqual(image["ram_bytes"], weight - room)
        self.assertEqual(cpu["gpu_bytes"], 0)
        self.assertEqual(cpu["ram_bytes"], weight)

    def test_a_file_larger_than_free_commit_needs_more_ram(self):
        weight = 21_500_000_000
        free_commit = 16_600_000_000
        info = runtime_models.describe("music", weight, "cpu", 19 * GB, free_commit, present=True)
        self.assertFalse(info["fits"])
        self.assertEqual(info["reason"], "Needs more RAM")
        self.assertEqual(info["ram_bytes"], weight)
        clear = runtime_models.describe(
            "music", weight, "cpu", 19 * GB, weight + runtime_models._ram_floor(), present=True
        )
        self.assertTrue(clear["fits"])

    def test_image_stack_does_not_fit_entirely_on_a_6gb_card(self):
        ok, _reason = runtime_models.placement("image", 8_300_000_000, "gpu", 4 * GB, 20 * GB, present=True)
        self.assertFalse(ok)


class HoldTests(unittest.TestCase):
    def test_a_held_page_keeps_the_scene_back(self):
        from neuralcomic import scene_media

        def run(held):
            events = []

            def complete(media, names, completed):
                for name in names:
                    events.append(name)
                    completed(name)

            def progress(phase, detail, *args, **kwargs):
                if kwargs.get("visible"):
                    events.append("open")

            with (
                patch.object(scene_media, "SceneMedia") as media,
                patch.object(scene_media, "_run_phase", side_effect=complete),
                patch.object(runtime_models, "holds", side_effect=held.__contains__),
                patch.object(runtime_models, "active_device", return_value="gpu"),
                patch.object(runtime_models, "scene_schedule", return_value={"voice_after_page": True}),
                patch.object(scene_media.residency, "set_phase"),
            ):
                media.return_value.prepare.return_value = {"page", "narration"}
                scene_media.render(
                    {"id": "story"}, 0, progress, media_seconds=lambda _: 1, arm_background=lambda _: None
                )
            return events

        self.assertEqual(run({"image", "voice"}), ["page", "narration"])
        self.assertEqual(run({"voice"}), ["page", "narration"])
        self.assertEqual(run(set()), ["open", "page", "open", "open", "narration"])
        self.assertEqual(run({"image"}), ["page", "open", "open", "narration"])

    def test_hold_survives_a_model_change(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            runtime_models._root_override = Path(folder)
            original = runtime_models.free_memory
            runtime_models.free_memory = lambda: (4 * GB, 4 * GB, 20 * GB, 20 * GB)
            library = stand_in_library(Path(folder))
            try:
                with (
                    patch.object(config, "library", library),
                    patch("neuralcomic.models._card", return_value=None),
                    patch("neuralcomic.setup_tools.voice_needed", return_value=False),
                ):
                    self.assertTrue(runtime_models.holds("image"))
                    self.assertFalse(runtime_models.holds("voice"))
                    runtime_models.set_hold("voice", False)
                    runtime_models.select("voice", "supertonic", "cpu")
                    self.assertFalse(runtime_models.holds("voice"))
                    self.assertTrue(runtime_models.holds("image"))
            finally:
                runtime_models.free_memory = original
                runtime_models._root_override = None


def packed(roles, setup, memory):
    seats = {}
    for role in roles:
        pick = setup.get(role["id"]) or {}
        model = next((item for item in role["models"] if item["id"] == pick.get("id")), None)
        if not model or model.get("engine") == "none":
            continue
        device = next(item for item in model["devices"] if item["id"] == pick.get("device"))
        seats[role["id"]] = {
            "gpu": device.get("gpu_bytes") or 0,
            "ram": device.get("ram_bytes") or 0,
            "cpu": pick.get("device") == "cpu",
        }
    vram = memory["vram"]
    ram = memory["ram"]
    return runtime_models.schedule(
        seats,
        vram_room=vram["total"] - vram["others"],
        ram_room=ram["total"] - ram["others"],
    )


class ScheduleTests(unittest.TestCase):
    def test_a_large_story_model_and_a_gpu_loop_each_take_a_turn(self):
        plan = runtime_models.schedule(
            {
                "text": {"gpu": 5, "ram": 0},
                "image": {"gpu": 3, "ram": 0},
                "voice": {"gpu": 0, "ram": 1, "cpu": True},
                "music": {"gpu": 4, "ram": 2},
            },
            vram_room=6,
            ram_room=32,
        )
        self.assertFalse(plan["keep_text"])
        self.assertFalse(plan["keep_image"])
        self.assertTrue(plan["stop_image_for_music"])
        self.assertEqual(
            [item["roles"] for item in plan["moments"]],
            [
                ["text"],
                ["image", "voice"],
                ["music"],
            ],
        )

    def test_small_models_stay_up_and_a_cpu_loop_joins_the_page(self):
        plan = runtime_models.schedule(
            {
                "text": {"gpu": 2, "ram": 0},
                "image": {"gpu": 2, "ram": 0},
                "voice": {"gpu": 0, "ram": 1, "cpu": True},
                "music": {"gpu": 0, "ram": 1, "cpu": True},
            },
            vram_room=6,
            ram_room=32,
        )
        self.assertTrue(plan["keep_text"])
        self.assertTrue(plan["keep_image"])
        self.assertFalse(plan["stop_image_for_music"])
        self.assertEqual([item["id"] for item in plan["moments"]], ["write", "draw"])
        self.assertEqual(plan["moments"][0]["roles"], ["text", "image"])
        self.assertEqual(plan["moments"][1]["roles"], ["text", "image", "voice", "music"])

    def test_the_story_model_leaves_before_a_loop_it_does_not_fit_beside(self):
        plan = runtime_models.schedule(
            {
                "text": {"gpu": 4, "ram": 0},
                "image": {"gpu": 2, "ram": 0},
                "music": {"gpu": 4, "ram": 1},
            },
            vram_room=6,
            ram_room=32,
        )
        self.assertTrue(plan["keep_text"])
        self.assertTrue(plan["keep_image"])
        self.assertTrue(plan["release_text_before_music"])
        self.assertFalse(plan["stop_image_for_music"])
        self.assertEqual(plan["moments"][2]["roles"], ["image", "music"])

    def test_narration_waits_when_it_does_not_fit_beside_the_page(self):
        plan = runtime_models.schedule(
            {
                "text": {"gpu": 2, "ram": 0},
                "image": {"gpu": 5, "ram": 0},
                "voice": {"gpu": 4, "ram": 0},
                "music": {"gpu": 4, "ram": 1},
            },
            vram_room=6,
            ram_room=32,
        )
        self.assertTrue(plan["voice_after_page"])
        self.assertEqual(
            [item["roles"] for item in plan["moments"]],
            [["text"], ["image"], ["voice"], ["music"]],
        )


class ShownTimeTests(unittest.TestCase):
    def test_a_skipped_narration_leaves_the_bar_when_the_page_finishes(self):
        from neuralcomic.pipeline import until_shown

        self.assertEqual(until_shown(80, 49, 55, True, True), 80)
        # The narration is not waited on, so its 55s runs after the opening.
        self.assertEqual(until_shown(80, 49, 55, True, False), 25)
        self.assertEqual(until_shown(80, 49, 30, True, False), 50)
        self.assertIsNone(until_shown(None, 49, 55, True, False))

    def test_skipping_both_leaves_the_writing(self):
        from neuralcomic.pipeline import until_shown

        self.assertEqual(until_shown(80, 49, 55, False, False), 25)

    def test_a_gpu_loop_waits_its_turn_and_a_cpu_loop_runs_beside_the_page(self):
        from neuralcomic.pipeline import until_shown

        # Writing 20, held page 20, free voice 10, free GPU loop 40. The loop
        # follows the page and the voice overlaps that loop. The sample is 80.
        self.assertEqual(until_shown(80, 20, 10, True, False, 40, False, True), 40)
        # The loop is held too, so the voice's 10s is the only catch-up.
        self.assertEqual(until_shown(90, 20, 10, True, False, 40, True, True), 80)
        # A free CPU loop shares the catch-up with the voice. Sample is 90.
        self.assertEqual(until_shown(90, 20, 10, True, False, 50, False, False), 40)
        # A held CPU loop shares the page. The voice catches up afterwards.
        self.assertEqual(until_shown(80, 20, 10, True, False, 50, True, False), 70)

    def test_the_bar_ends_when_the_next_choice_can_be_clicked(self):
        from unittest.mock import patch

        from neuralcomic import pipeline

        def media(role):
            return {"image": 28.0, "voice": 55.0, "music": 40.0}[role]

        def holds(role):
            return role == "image"

        with (
            patch.object(pipeline, "_writing_seconds", return_value=20.0),
            patch.object(pipeline, "_media_seconds", side_effect=media),
            patch.object(pipeline.runtime_models, "holds", side_effect=holds),
            patch.object(pipeline, "_music_after_page", return_value=False),
        ):
            # The page is cold, so its load is in the 28s. Voice and music are not held.
            self.assertEqual(pipeline.shown_seconds(), 48.0)

        def warm(role):
            return {"image": 8.0, "voice": 55.0, "music": 40.0}[role]

        with (
            patch.object(pipeline, "_writing_seconds", return_value=20.0),
            patch.object(pipeline, "_media_seconds", side_effect=warm),
            patch.object(pipeline.runtime_models, "holds", side_effect=holds),
            patch.object(pipeline, "_music_after_page", return_value=False),
        ):
            self.assertEqual(pipeline.shown_seconds(), 28.0)

        def held_voice(role):
            return role in {"image", "voice"}

        with (
            patch.object(pipeline, "_writing_seconds", return_value=20.0),
            patch.object(pipeline, "_media_seconds", side_effect=warm),
            patch.object(pipeline.runtime_models, "holds", side_effect=held_voice),
            patch.object(pipeline, "_music_after_page", return_value=True),
            patch.object(pipeline, "_voice_after_page", return_value=False),
        ):
            # Held page 8 and held narration 55 share one moment. The loop is not held.
            self.assertEqual(pipeline.shown_seconds(), 75.0)

        def held_score(role):
            return role in {"image", "music"}

        with (
            patch.object(pipeline, "_writing_seconds", return_value=20.0),
            patch.object(pipeline, "_media_seconds", side_effect=warm),
            patch.object(pipeline.runtime_models, "holds", side_effect=held_score),
            patch.object(pipeline, "_music_after_page", return_value=True),
        ):
            # A held GPU loop follows the page. Narration is not held.
            self.assertEqual(pipeline.shown_seconds(), 68.0)

    def test_a_page_already_in_memory_skips_its_startup(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from neuralcomic import pipeline

        choice = SimpleNamespace(id="anima", engine="sd")
        clock = {"load_seconds": 20.0, "work_seconds": 8.0, "step_seconds": 28.0}
        with (
            patch.object(pipeline.runtime_models, "active", return_value=choice),
            patch.object(pipeline.runtime_models, "active_device", return_value="hybrid"),
            patch.object(pipeline.timings, "clock", return_value=clock),
            patch.object(pipeline.image_engine.resident, "holding", return_value=True),
        ):
            self.assertEqual(pipeline._media_seconds("image"), 8.0)
        with (
            patch.object(pipeline.runtime_models, "active", return_value=choice),
            patch.object(pipeline.runtime_models, "active_device", return_value="hybrid"),
            patch.object(pipeline.timings, "clock", return_value=clock),
            patch.object(pipeline.image_engine.resident, "holding", return_value=False),
        ):
            self.assertEqual(pipeline._media_seconds("image"), 28.0)

    def test_catchup_time_is_what_a_queued_choice_still_waits_for(self):
        from neuralcomic.scene_media import tail_seconds

        # Voice still speaking, then a GPU loop that has not started.
        self.assertEqual(tail_seconds(0, 12, 30, True), 42)
        # A CPU loop is already beside the voice.
        self.assertEqual(tail_seconds(0, 12, 30, False), 30)
        self.assertEqual(tail_seconds(0, 0, 0, True), 0)
        self.assertEqual(tail_seconds(10, 12, 30, True, True), 52)

    def test_held_narration_follows_the_page_when_they_do_not_fit_together(self):
        from neuralcomic.pipeline import until_shown

        # Nothing is held. The page, then the narration, then the loop: 20+30+10.
        self.assertEqual(until_shown(80, 20, 30, False, False, 10, False, True, True), 20)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self._memory = runtime_models.free_memory
        runtime_models.free_memory = lambda: (4 * GB, 4 * GB, 20 * GB, 20 * GB)

    def tearDown(self):
        runtime_models.free_memory = self._memory
        runtime_models._root_override = None

    def test_choice_is_saved_beside_the_game(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            runtime_models._root_override = Path(folder)
            library = stand_in_library(Path(folder))
            with patch.object(config, "library", library), patch("neuralcomic.models._card", return_value=None):
                snap = runtime_models.select("text", "qwen4-35b", "hybrid")
            saved = json.loads((Path(folder) / "runtime-models.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["text"], {"id": "qwen4-35b", "device": "hybrid"})
        self.assertEqual(saved["image"]["id"], "")
        self.assertEqual(saved["voice"]["id"], "")
        text = next(role for role in snap["roles"] if role["id"] == "text")
        image = next(role for role in snap["roles"] if role["id"] == "image")
        self.assertEqual(text["selected"]["id"], "qwen4-35b")
        self.assertEqual(image["selected"]["id"], "")

    def test_downloaded_music_waits_until_its_program_is_installed(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        option = SimpleNamespace(
            id="ace-step",
            role="music",
            kind="music",
            weight=GB,
            present=True,
            cpu_only=False,
            builtin=False,
            engine="acestep",
            splits=True,
            absent_reason=lambda: "Not on this PC.",
        )
        with (
            patch.object(runtime_models, "_by_id", return_value={"ace-step": option}),
            patch.object(runtime_models, "budget_memory", return_value=(8 * GB, 8 * GB, 32 * GB, 32 * GB)),
            patch("neuralcomic.music_setup.tool_ready", return_value=False),
        ):
            with self.assertRaises(ValueError) as caught:
                runtime_models.require_choice("music", "ace-step", "cpu")
        self.assertIn("music program", str(caught.exception))

    def test_a_placement_that_does_not_fit_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            runtime_models._root_override = Path(folder)
            previous = runtime_models._SAMPLE_BUDGET
            runtime_models._SAMPLE_BUDGET = (4 * GB, 4 * GB, 8 * GB, 8 * GB)
            try:
                with patch.object(runtime_models, "_commit_room", return_value=8 * GB):
                    with self.assertRaises(ValueError):
                        runtime_models.select("text", "qwen4-35b", "gpu")
            finally:
                runtime_models._SAMPLE_BUDGET = previous
            self.assertFalse((Path(folder) / "runtime-models.json").exists())


class LoadTimeTests(unittest.TestCase):
    def test_the_average_uses_the_last_five_runs_of_one_setup(self):
        import tempfile

        from neuralcomic import timings

        with tempfile.TemporaryDirectory() as folder:
            timings._model_override = Path(folder)
            try:
                for seconds in (10, 20, 30, 40, 50, 60):
                    timings.remember_load("text", "qwen36-35b", "hybrid", seconds)
                self.assertEqual(timings.load_average("text", "qwen36-35b", "hybrid"), 40)
                self.assertIsNone(timings.load_average("text", "qwen36-35b", "cpu"))
            finally:
                timings._model_override = None

    def test_a_split_run_keeps_load_and_result_apart_from_an_older_whole_sample(self):
        import tempfile

        from neuralcomic import timings

        with tempfile.TemporaryDirectory() as folder:
            timings._model_override = Path(folder)
            try:
                timings.remember_load("image", "flux2-klein", "hybrid", 49)
                whole = timings.clock("image", "flux2-klein", "hybrid")
                self.assertIsNone(whole["load_seconds"])
                self.assertIsNone(whole["work_seconds"])
                self.assertEqual(whole["step_seconds"], 49)
                timings.remember_parts("image", "flux2-klein", "hybrid", 12, 30)
                split = timings.clock("image", "flux2-klein", "hybrid")
                self.assertEqual(split["load_seconds"], 12)
                self.assertEqual(split["work_seconds"], 30)
                self.assertEqual(split["step_seconds"], 42)
                timings.remember_load("text", "gemma4-e4b", "hybrid", 4)
                timings.remember_work("text", "gemma4-e4b", "hybrid", 18)
                story = timings.clock("text", "gemma4-e4b", "hybrid")
                self.assertEqual(story["load_seconds"], 4)
                self.assertEqual(story["work_seconds"], 18)
                self.assertEqual(story["step_seconds"], 22)
                self.assertEqual(timings.step_average("image", "flux2-klein", "hybrid"), 42)
            finally:
                timings._model_override = None


class RecommendationTests(unittest.TestCase):
    def test_speed_is_the_largest_full_gpu_fit_and_quality_keeps_half_on_the_card(self):
        def row(model_id, size, gpu_fits, hybrid_fits, gpu_bytes, tag=""):
            return {
                "id": model_id,
                "bytes": size,
                "tag": tag,
                "devices": [
                    {"id": "gpu", "fits": gpu_fits, "gpu_bytes": size if gpu_fits else 0},
                    {"id": "hybrid", "fits": hybrid_fits, "gpu_bytes": gpu_bytes},
                    {"id": "cpu", "fits": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("tiny", 1 * GB, True, True, 1 * GB, tag="Unfunctional"),
                row("small", 3 * GB, True, True, 3 * GB),
                row("mid", 7 * GB, False, True, 4 * GB),
                row("big", 20 * GB, False, True, 4 * GB),
                row("skip", 2 * GB, True, True, 2 * GB, tag="Not recommended"),
            ]
        )
        self.assertEqual(picks["speed"], "small")
        self.assertEqual(picks["quality"], "mid")

    def test_a_file_larger_than_the_card_is_not_speed_or_quality(self):
        def described(model_id, size):
            devices = []
            for device in ("gpu", "hybrid", "cpu"):
                info = runtime_models.describe(
                    "dense",
                    size,
                    device,
                    6 * GB,
                    32 * GB,
                    present=True,
                )
                devices.append(
                    {
                        "id": device,
                        "fits": info["fits"],
                        "gpu_bytes": info["gpu_bytes"],
                    }
                )
            return {
                "id": model_id,
                "bytes": size,
                "tag": "",
                "builtin": False,
                "engine": "llm",
                "devices": devices,
            }

        picks = runtime_models.recommendations(
            [
                described("huge", 22 * GB),
                described("small", 4 * GB),
            ]
        )
        self.assertEqual(picks["speed"], "small")
        self.assertEqual(picks["quality"], "small")

    def test_the_builtin_voice_is_fast_when_nothing_fits_on_the_card(self):
        def row(model_id, size, gpu_fits, hybrid_fits, gpu_bytes, engine):
            return {
                "id": model_id,
                "bytes": size,
                "tag": "",
                "builtin": engine in {"sapi", "none"},
                "engine": engine,
                "devices": [
                    {"id": "gpu", "fits": gpu_fits, "gpu_bytes": gpu_bytes if gpu_fits else 0},
                    {"id": "hybrid", "fits": hybrid_fits, "gpu_bytes": gpu_bytes},
                    {"id": "cpu", "fits": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("none", 0, False, False, 0, "none"),
                row("espeak", 0, False, False, 0, "espeak"),
                row("supertonic", 1 * GB, False, False, 0, "supertonic"),
                row("chatter", 3 * GB, False, True, 2 * GB, "chatterbox"),
            ]
        )
        self.assertEqual(picks["speed"], "espeak")
        self.assertEqual(picks["quality"], "chatter")

    def test_a_voice_that_only_fits_in_memory_is_still_the_quality_pick(self):
        def row(model_id, size, engine):
            return {
                "id": model_id,
                "bytes": size,
                "tag": "",
                "builtin": engine == "none",
                "engine": engine,
                "devices": [
                    {"id": "gpu", "fits": False, "gpu_bytes": 0},
                    {"id": "hybrid", "fits": False, "gpu_bytes": 0},
                    {"id": "cpu", "fits": True, "gpu_bytes": 0},
                ],
            }

        def cpu_row(model_id, size, engine):
            item = row(model_id, size, engine)
            item["cpu_only"] = engine in {"espeak", "supertonic"}
            return item

        picks = runtime_models.recommendations(
            [
                cpu_row("none", 0, "none"),
                cpu_row("espeak", 8_000_000, "espeak"),
                cpu_row("supertonic", 200_000_000, "supertonic"),
                row("chatter", 3 * GB, "chatterbox"),
            ]
        )
        self.assertEqual(picks["speed"], "espeak")
        self.assertEqual(picks["quality"], "supertonic")
        self.assertNotIn("cpu_speed", picks)
        self.assertNotIn("cpu_quality", picks)

    def test_a_split_card_pair_keeps_speed_when_a_memory_model_is_smaller(self):
        def row(model_id, size, gpu_fits, hybrid_fits, gpu_bytes, cpu_only=False):
            return {
                "id": model_id,
                "bytes": size,
                "cpu_only": cpu_only,
                "builtin": False,
                "engine": "llm",
                "devices": [
                    {
                        "id": "gpu",
                        "fits": gpu_fits and not cpu_only,
                        "supported": not cpu_only,
                        "gpu_bytes": size if gpu_fits and not cpu_only else 0,
                    },
                    {
                        "id": "hybrid",
                        "fits": hybrid_fits and not cpu_only,
                        "supported": not cpu_only,
                        "gpu_bytes": gpu_bytes,
                    },
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("instant", 8_000_000, False, False, 0, cpu_only=True),
                row("small", 3 * GB, True, True, 3 * GB),
                row("mid", 7 * GB, False, True, 4 * GB),
            ]
        )
        self.assertEqual(picks["speed"], "small")
        self.assertEqual(picks["quality"], "mid")

    def test_the_fast_memory_model_takes_speed_when_the_card_pick_is_both(self):
        def row(model_id, size, engine, cpu_only=False):
            blocked = cpu_only
            return {
                "id": model_id,
                "bytes": size,
                "cpu_only": cpu_only,
                "builtin": False,
                "engine": engine,
                "devices": [
                    {
                        "id": "gpu",
                        "fits": not blocked,
                        "supported": not blocked,
                        "gpu_bytes": size if not blocked else 0,
                    },
                    {"id": "hybrid", "fits": True, "supported": not blocked, "gpu_bytes": size // 2},
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("espeak", 8_000_000, "espeak", cpu_only=True),
                row("supertonic", 200_000_000, "supertonic", cpu_only=True),
                row("chatter", 3 * GB, "chatterbox"),
            ]
        )
        self.assertEqual(picks["speed"], "espeak")
        self.assertEqual(picks["quality"], "chatter")

    def test_a_card_model_stays_quality_when_a_larger_memory_model_fits(self):
        def row(model_id, size, cpu_only, gpu_fits, hybrid_fits, gpu_bytes):
            return {
                "id": model_id,
                "bytes": size,
                "cpu_only": cpu_only,
                "builtin": False,
                "engine": "voice",
                "devices": [
                    {"id": "gpu", "fits": gpu_fits, "supported": not cpu_only, "gpu_bytes": size if gpu_fits else 0},
                    {"id": "hybrid", "fits": hybrid_fits, "supported": not cpu_only, "gpu_bytes": gpu_bytes},
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("supertonic", 8 * GB, True, False, False, 0),
                row("chatter", 3 * GB, False, True, True, 3 * GB),
            ]
        )
        self.assertEqual(picks["speed"], "supertonic")
        self.assertEqual(picks["quality"], "chatter")

    def test_a_small_memory_voice_swaps_with_the_larger_card_voice(self):
        def row(model_id, size, engine, *, cpu_only=False, gpu=False):
            return {
                "id": model_id,
                "bytes": size,
                "cpu_only": cpu_only,
                "builtin": False,
                "engine": engine,
                "devices": [
                    {"id": "gpu", "fits": gpu, "supported": not cpu_only, "gpu_bytes": size if gpu else 0},
                    {"id": "hybrid", "fits": False, "supported": False, "gpu_bytes": 0},
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("espeak", 24_000_000, "espeak", cpu_only=True),
                row("supertonic", 145_000_000, "supertonic", cpu_only=True),
                row("chatter", 3 * GB, "chatterbox", gpu=True),
            ]
        )
        self.assertEqual(picks["speed"], "supertonic")
        self.assertEqual(picks["quality"], "chatter")

    def test_a_card_model_that_misses_the_card_is_not_the_quality_pick(self):
        def row(model_id, size, cpu_only=False, cpu_fits=True):
            return {
                "id": model_id,
                "bytes": size,
                "cpu_only": cpu_only,
                "builtin": False,
                "engine": "voice" if cpu_only else "llm",
                "devices": [
                    {"id": "gpu", "fits": False, "supported": not cpu_only, "gpu_bytes": 0},
                    {"id": "hybrid", "fits": False, "supported": not cpu_only, "gpu_bytes": 0},
                    {"id": "cpu", "fits": cpu_fits, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("small", 4 * GB),
                row("mid", 12 * GB),
                row("light", 1 * GB, cpu_only=True),
                row("rich", 2 * GB, cpu_only=True),
            ]
        )
        self.assertEqual(picks["speed"], "light")
        self.assertEqual(picks["quality"], "rich")
        missed = runtime_models.recommendations(
            [
                row("small", 4 * GB),
                row("huge", 40 * GB, cpu_fits=False),
            ]
        )
        self.assertEqual(missed["speed"], "")
        self.assertEqual(missed["quality"], "")

    def test_the_only_music_model_that_meets_a_tier_wears_both_badges(self):
        def row(model_id, size, gpu_fits, hybrid_fits, gpu_bytes, hybrid_supported=True):
            return {
                "id": model_id,
                "bytes": size,
                "builtin": False,
                "engine": "music",
                "devices": [
                    {"id": "gpu", "fits": gpu_fits, "supported": True, "gpu_bytes": size if gpu_fits else 0},
                    {"id": "hybrid", "fits": hybrid_fits, "supported": hybrid_supported, "gpu_bytes": gpu_bytes},
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("q4", 3 * GB, True, False, 0, hybrid_supported=False),
                row("base", 10 * GB, False, True, 4 * GB),
                row("xl", 21 * GB, False, True, 4 * GB),
            ]
        )
        self.assertEqual(picks["speed"], "q4")
        self.assertEqual(picks["quality"], "q4")

    def test_a_lone_quality_pick_also_takes_speed(self):
        def row(model_id, size, gpu_bytes):
            return {
                "id": model_id,
                "bytes": size,
                "builtin": False,
                "engine": "music",
                "devices": [
                    {"id": "gpu", "fits": False, "supported": True, "gpu_bytes": 0},
                    {"id": "hybrid", "fits": True, "supported": True, "gpu_bytes": gpu_bytes},
                    {"id": "cpu", "fits": True, "supported": True, "gpu_bytes": 0},
                ],
            }

        picks = runtime_models.recommendations(
            [
                row("mid", 7 * GB, 4 * GB),
                row("big", 20 * GB, 4 * GB),
            ]
        )
        self.assertEqual(picks["speed"], "mid")
        self.assertEqual(picks["quality"], "mid")

    def test_a_model_that_fits_nowhere_is_not_recommended(self):
        picks = runtime_models.recommendations(
            [
                {
                    "id": "huge",
                    "bytes": 40 * GB,
                    "builtin": False,
                    "engine": "llm",
                    "devices": [
                        {"id": "gpu", "fits": False, "gpu_bytes": 0},
                        {"id": "hybrid", "fits": False, "gpu_bytes": 0},
                        {"id": "cpu", "fits": False, "gpu_bytes": 0},
                    ],
                },
                {
                    "id": "small",
                    "bytes": 4 * GB,
                    "builtin": False,
                    "engine": "llm",
                    "devices": [
                        {"id": "gpu", "fits": True, "gpu_bytes": 4 * GB},
                        {"id": "hybrid", "fits": True, "gpu_bytes": 4 * GB},
                        {"id": "cpu", "fits": True, "gpu_bytes": 0},
                    ],
                },
            ]
        )
        self.assertEqual(picks["speed"], "small")
        self.assertEqual(picks["quality"], "small")

    def test_the_suggestion_names_a_place_and_stays_only_when_the_three_fit(self):
        def model(model_id, engine, devices):
            return {"id": model_id, "engine": engine, "bytes": 1, "tag": "", "devices": devices}

        def device(device_id, fits, gpu, ram):
            return {"id": device_id, "fits": fits, "supported": True, "gpu_bytes": gpu, "ram_bytes": ram}

        text = model(
            "mid",
            "llm",
            [
                device("gpu", False, 7, 0),
                device("hybrid", True, 4, 3),
                device("cpu", True, 0, 7),
            ],
        )
        image = model(
            "page",
            "image",
            [
                device("gpu", True, 2, 0),
                device("hybrid", True, 2, 0),
                device("cpu", True, 0, 2),
            ],
        )
        voice = model(
            "supertonic",
            "supertonic",
            [
                device("gpu", False, 1, 0),
                device("cpu", True, 0, 1),
            ],
        )
        roles = [
            {"id": "text", "models": [text]},
            {"id": "image", "models": [image]},
            {"id": "voice", "models": [voice]},
        ]
        wide = {"vram": {"total": 20, "others": 1}, "ram": {"total": 40, "others": 2}}
        tight = {"vram": {"total": 5, "others": 1}, "ram": {"total": 40, "others": 2}}
        roomy = runtime_models.suggested_setup(roles, wide)
        cramped = runtime_models.suggested_setup(roles, tight)
        self.assertEqual(roomy["text"], {"id": "mid", "device": "hybrid"})
        self.assertEqual(roomy["image"], {"id": "page", "device": "gpu"})
        self.assertEqual(roomy["voice"], {"id": "supertonic", "device": "cpu"})
        self.assertTrue(packed(roles, roomy, wide)["keep_text"])
        self.assertTrue(packed(roles, roomy, wide)["keep_image"])
        self.assertFalse(packed(roles, cramped, tight)["keep_text"])
        self.assertFalse(packed(roles, cramped, tight)["keep_image"])

    def test_music_is_suggested_when_one_fits(self):
        def device(device_id, fits):
            return {"id": device_id, "fits": fits, "supported": True, "gpu_bytes": 1, "ram_bytes": 1}

        def model(model_id, engine, gpu):
            return {
                "id": model_id,
                "engine": engine,
                "bytes": 2,
                "builtin": engine == "none",
                "tag": "",
                "devices": [
                    device("gpu", gpu),
                    device("hybrid", gpu),
                    device("cpu", True),
                ],
            }

        roles = [
            {
                "id": "music",
                "models": [
                    model("none", "none", False),
                    model("ace-step-q4", "acestep", True),
                    model("ace-step", "acestep", False),
                ],
            }
        ]
        wide = {"vram": {"total": 8, "others": 1}, "ram": {"total": 32, "others": 2}}
        pick = runtime_models.suggested_setup(roles, wide)["music"]
        self.assertEqual(pick["id"], "ace-step-q4")
        roles[0]["models"][1]["devices"][0]["fits"] = False
        roles[0]["models"][1]["devices"][1]["fits"] = False
        roles[0]["models"][1]["devices"][2]["fits"] = False
        roles[0]["models"][2]["devices"][2]["fits"] = False
        quiet = runtime_models.suggested_setup(roles, wide)["music"]
        self.assertEqual(quiet["id"], "none")

    def test_a_seat_without_a_pick_takes_the_smallest_file_that_fits_in_memory(self):
        def device(device_id, fits, gpu, ram):
            return {"id": device_id, "fits": fits, "supported": True, "gpu_bytes": gpu, "ram_bytes": ram}

        def art(model_id, size, cpu_fits):
            return {
                "id": model_id,
                "engine": "image",
                "bytes": size,
                "builtin": False,
                "tag": "",
                "devices": [
                    device("gpu", False, 0, 0),
                    device("hybrid", True, 2, size - 2),
                    device("cpu", cpu_fits, 0, size),
                ],
            }

        text = {
            "id": "mid",
            "engine": "llm",
            "bytes": 5,
            "builtin": False,
            "tag": "",
            "devices": [
                device("gpu", False, 0, 0),
                device("hybrid", True, 4, 1),
                device("cpu", True, 0, 5),
            ],
        }
        voice = {
            "id": "supertonic",
            "engine": "supertonic",
            "bytes": 1,
            "builtin": False,
            "tag": "",
            "devices": [device("cpu", True, 0, 1)],
        }
        none = {
            "id": "none",
            "engine": "none",
            "bytes": 0,
            "builtin": True,
            "tag": "",
            "devices": [device("cpu", True, 0, 0)],
        }
        roles = [
            {"id": "text", "models": [text]},
            {"id": "image", "models": [none, art("flux3", 9, True), art("flux2", 7, True)]},
            {"id": "voice", "models": [voice]},
        ]
        wide = {"vram": {"total": 20, "others": 1}, "ram": {"total": 40, "others": 2}}
        tight = {"vram": {"total": 6, "others": 1}, "ram": {"total": 12, "others": 2}}
        fitted = runtime_models.suggested_setup(roles, wide)
        crowded = runtime_models.suggested_setup(roles, tight)
        self.assertEqual(fitted["image"], {"id": "flux2", "device": "hybrid"})
        self.assertEqual(fitted["voice"], {"id": "supertonic", "device": "cpu"})
        self.assertTrue(packed(roles, fitted, wide)["keep_image"])
        self.assertEqual(crowded["image"], {"id": "flux2", "device": "hybrid"})
        self.assertFalse(packed(roles, crowded, tight)["keep_image"])

        roles[1]["models"] = [none, art("flux3", 9, False), art("flux2", 7, False)]
        refused = runtime_models.suggested_setup(roles, wide)
        self.assertEqual(refused["image"], {"id": "none", "device": "cpu"})

    def test_every_page_uses_the_configured_frame(self):
        import tempfile

        from neuralcomic import config

        with tempfile.TemporaryDirectory() as folder:
            runtime_models._root_override = Path(folder)
            try:
                (Path(folder) / "runtime-models.json").write_text(
                    json.dumps({"page": {"width": 768, "height": 512}}),
                    encoding="utf-8",
                )
                self.assertEqual(
                    runtime_models.page_size(),
                    (config.IMAGE_WIDTH, config.IMAGE_HEIGHT),
                )
            finally:
                runtime_models._root_override = None


class QuietMemoryTests(unittest.TestCase):
    def test_the_art_server_counts_as_ours(self):
        self.assertIn("sd-server", runtime_models._RAM_SCRIPT)
        self.assertIn("ace_step_run.py", runtime_models._RAM_SCRIPT)
        self.assertIn("ace-lm", runtime_models._RAM_SCRIPT)
        self.assertIn("ace-synth", runtime_models._RAM_SCRIPT)

    def test_a_scene_in_progress_keeps_the_quiet_reading(self):
        vram, ram, quiet = runtime_models.shown_budget(
            668 * 1024 * 1024,
            13 * GB,
            (4 * GB, 28 * GB),
            busy=True,
        )
        self.assertEqual((vram, ram), (4 * GB, 28 * GB))
        self.assertEqual(quiet, (4 * GB, 28 * GB))

    def test_a_quiet_moment_replaces_the_remembered_reading(self):
        vram, ram, quiet = runtime_models.shown_budget(
            5 * GB,
            30 * GB,
            (4 * GB, 28 * GB),
            busy=False,
        )
        self.assertEqual((vram, ram), (5 * GB, 30 * GB))
        self.assertEqual(quiet, (5 * GB, 30 * GB))

    def test_the_first_sample_during_a_scene_uses_what_the_tools_will_return(self):
        vram, ram, quiet = runtime_models.shown_budget(3 * GB, 24 * GB, None, busy=True)
        self.assertEqual((vram, ram), (3 * GB, 24 * GB))
        self.assertEqual(quiet, (3 * GB, 24 * GB))

    def test_only_our_processes_count_toward_the_card_they_will_return(self):
        pids = {10, 20}
        rows = [(10, 3400), (20, 400), (99, 8000)]
        self.assertEqual(runtime_models.tool_vram_bytes(rows, pids), (3400 + 400) * 1024 * 1024)

    def test_the_memory_sample_keeps_the_process_ids(self):
        ram, held, pids, total, gpu = runtime_models._parse_hold("16000000,9000000000,3772;17964,32000000,2999742464")
        self.assertEqual(ram, 16000000 * 1024)
        self.assertEqual(held, 9000000000)
        self.assertEqual(pids, {3772, 17964})
        self.assertEqual(total, 32000000 * 1024)
        self.assertEqual(gpu, 2999742464)

    def test_a_menu_snapshot_does_not_take_a_new_reading(self):
        original = runtime_models._read_memory

        def boom():
            raise AssertionError("the menu asked for a new reading")

        runtime_models._read_memory = boom
        try:
            snap = runtime_models.snapshot()
        finally:
            runtime_models._read_memory = original
        self.assertIn("memory_ready", snap)
        self.assertIn("memory_at", snap)

    def test_a_loaded_model_is_not_counted_as_another_program(self):
        runtime_models._IDLE_OTHERS.clear()
        self.assertEqual(runtime_models.claim_ours(8 * GB, 6 * GB, 0, False, "vram"), 0)
        # The card drops by 3 GB once our tool is running. That 3 GB is ours.
        self.assertEqual(runtime_models.claim_ours(8 * GB, 3 * GB, 0, True, "vram"), 3 * GB)
        # A counter that only sees 1 GB of that drop still leaves the 3 GB as ours.
        self.assertEqual(runtime_models.claim_ours(8 * GB, 3 * GB, 1 * GB, True, "vram"), 3 * GB)
        runtime_models._IDLE_OTHERS.clear()
        self.assertEqual(runtime_models.claim_ours(8 * GB, 3 * GB, 2 * GB, True, "vram"), 2 * GB)
        runtime_models._IDLE_OTHERS.clear()

    def test_a_device_splits_into_ours_other_programs_and_free(self):
        ours, others, free = runtime_models.memory_split(16 * GB, 4 * GB, 3 * GB)
        self.assertEqual((ours, others, free), (3 * GB, 9 * GB, 4 * GB))
        ours, others, free = runtime_models.memory_split(8 * GB, 14 * 1_000_000, 0)
        self.assertEqual(ours + others + free, 8 * GB)
        self.assertEqual(free, 14 * 1_000_000)

    def test_sold_capacity_is_the_binary_size(self):
        self.assertEqual(runtime_models._box_gb(6 * 1024**3), "6 GB")
        self.assertEqual(runtime_models._box_gb(24 * 1024**3), "24 GB")
        self.assertEqual(runtime_models._box_gb(33202128 * 1024), "32 GB")


class BandwidthTests(unittest.TestCase):
    def test_this_card_and_these_modules_report_their_peaks(self):
        modules = [
            (6000, 64, "P0 CHANNEL A", "DIMM 1"),
            (6000, 64, "P0 CHANNEL B", "DIMM 1"),
        ]
        self.assertEqual(runtime_models.vram_rate_label(7001000, 96), "168 GB/s")
        self.assertEqual(runtime_models.ram_rate_label(modules), "96 GB/s")
        self.assertEqual(runtime_models.memory_rates("", (7001000, 96, False)), ("", "168 GB/s"))

    def test_two_modules_on_one_channel_share_it(self):
        modules = [
            (3200, 64, "", "DIMM_A1"),
            (3200, 64, "", "DIMM_A2"),
            (3200, 64, "", "DIMM_B1"),
        ]
        self.assertEqual(runtime_models.ram_rate_label(modules), "51.2 GB/s")

    def test_narrow_devices_on_one_channel_add_up(self):
        modules = [
            (6400, 32, "CHANNEL A", ""),
            (6400, 32, "CHANNEL A", ""),
        ]
        self.assertEqual(runtime_models.ram_rate_label(modules), "51.2 GB/s")

    def test_an_integrated_card_uses_the_system_rate(self):
        report = "mod|6000|64|P0 CHANNEL A|DIMM 1\nmod|6000|64|P0 CHANNEL B|DIMM 1\n"
        self.assertEqual(runtime_models.memory_rates(report, (0, 0, True)), ("96 GB/s", "96 GB/s"))

    def test_odd_or_missing_readings_leave_that_number_off(self):
        good = [(6000, 64, "P0 CHANNEL A", "DIMM 1"), (6000, 64, "P0 CHANNEL B", "DIMM 1")]
        self.assertEqual(runtime_models.vram_rate_label(0, 96), "")
        self.assertEqual(runtime_models.vram_rate_label(7001000, 13), "")
        self.assertEqual(runtime_models.ram_rate_label([(6000, 64, "", "")]), "")
        self.assertEqual(runtime_models.ram_rate_label([(999999, 64, "CHANNEL A", "")]), "")
        self.assertEqual(runtime_models.memory_rates("mod|nope", None), ("", ""))
        self.assertEqual(runtime_models.memory_rates("garbage", (7001000, 96, False))[0], "")
        held = runtime_models._parse_hold(
            "mod|6000|64|P0 CHANNEL A|DIMM 1\n16000000,9000000000,3772;17964,32000000,2999742464"
        )
        self.assertEqual(held[2], {3772, 17964})
        self.assertEqual(runtime_models.ram_rate_label(good), "96 GB/s")

    def test_one_bar_keeps_counting_through_the_program_and_the_weights(self):
        notes = []
        bar = runtime_models._SeatBar(None, 1000, 500)
        bar._emit = lambda got: notes.append((got, bar.total))
        bar.file(40, 100, "Music tool")
        bar.file(100, 100, "Music tool")
        bar.file(0, 0, "Installing")
        bar.file(25, 400, "Music tool")
        bar.close_file()
        bar.span(250, 500)
        received = [item[0] for item in notes]
        self.assertEqual(received, sorted(received))
        self.assertEqual(notes[-1], (750, 1000))
        self.assertLess(notes[2][0], notes[-1][0])

    def test_the_card_and_the_modules_name_themselves(self):
        report = "mod|6000|64|P0 CHANNEL A|DIMM 1|34\nmod|6000|64|P0 CHANNEL B|DIMM 1|34\n"
        self.assertEqual(runtime_models.ram_kind_label(report), "DDR5-6000")
        self.assertEqual(runtime_models._short_gpu_name("NVIDIA GeForce RTX 3050"), "RTX 3050")
        self.assertEqual(runtime_models._short_gpu_name("NVIDIA GeForce RTX 4090 Laptop GPU"), "RTX 4090 Laptop")
        self.assertEqual(runtime_models._short_gpu_name("NVIDIA RTX A4000"), "RTX A4000")

    def test_mixed_or_unlabeled_modules_leave_the_type_off(self):
        mixed = "mod|6000|64|P0 CHANNEL A|DIMM 1|34\nmod|3200|64|P0 CHANNEL B|DIMM 1|26\n"
        blank = "mod|6000|64|P0 CHANNEL A|DIMM 1|0\n"
        older = "mod|6000|64|P0 CHANNEL A|DIMM 1\n"
        self.assertEqual(runtime_models.ram_kind_label(mixed), "")
        self.assertEqual(runtime_models.ram_kind_label(blank), "")
        self.assertEqual(runtime_models.ram_kind_label(older), "")
        typed = "mod|6000|64|P0 CHANNEL A|DIMM 1|34\nmod|6000|64|P0 CHANNEL B|DIMM 1|34\n"
        self.assertEqual(runtime_models.ram_rate_label(runtime_models._parse_modules(typed)), "96 GB/s")


if __name__ == "__main__":
    unittest.main()
