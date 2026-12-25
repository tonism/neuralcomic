"""Runtime polls and load decisions, without drivers, models or player files."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import call, patch

from neuralcomic import config, models, residency, runtime_models as runtime, timings


GB = 1_000_000_000


class RuntimePollTests(unittest.TestCase):
    def test_one_poll_reads_each_input_once_and_the_next_sees_changes(self):
        class Story:
            id = "qwen4-35b"
            role = "text"
            engine = "llama"
            kind = "moe"
            title = name = "Story"
            quant = "Q4"
            tag = ""
            splits = builtin = cpu_only = downloadable = False
            weight_reads = present_reads = 0

            @property
            def weight(self):
                self.weight_reads += 1
                return self.weight_reads * GB

            @property
            def present(self):
                self.present_reads += 1
                return True

        story = Story()
        saved = {"text": {"id": "qwen36-35b", "device": "hybrid"}}
        with (
            patch.object(runtime, "_catalog", return_value=[story]) as catalog,
            patch.object(runtime, "_read_raw", side_effect=[saved, {}]) as choices,
            patch.object(runtime, "_SAMPLE_BUDGET", (8 * GB, 8 * GB, 16 * GB, 16 * GB)),
            patch.object(runtime, "program_missing", return_value=False) as tool,
            patch.object(models, "remote_sizes_known", return_value=True),
            patch.object(config.library, "can_remove", return_value=False),
            patch.object(residency, "watch_sample", return_value={"total_vram": 8 * GB}) as watch,
            patch.object(residency, "read_room", return_value=residency.Room(16 * GB, 8 * GB, 8 * GB)),
            patch.object(residency, "peak_of", return_value=None),
            patch.object(timings, "clock", return_value={}),
            patch("neuralcomic.engines.llm.engine.running_choice", return_value=(story.id, "gpu")),
        ):
            first = runtime.snapshot()
            second = runtime.snapshot()

        self.assertEqual([mock.call_count for mock in (catalog, choices, tool, watch)], [2, 2, 2, 2])
        self.assertEqual((story.weight_reads, story.present_reads), (2, 2))
        text = first["roles"][0]
        self.assertEqual(
            text["selected"],
            {
                "id": story.id,
                "device": "gpu",
                "label": "Story · Q4 · 1.0 GB",
                "hold": True,
            },
        )
        self.assertTrue(first["text_running"])
        self.assertEqual([device["commit_bytes"] for device in text["models"][0]["devices"]], [GB] * 3)
        self.assertFalse(second["text_running"])
        self.assertEqual(second["roles"][0]["selected"]["id"], "")
        self.assertEqual(second["roles"][0]["models"][0]["bytes"], 2 * GB)

    def test_concurrent_reads_keep_each_model_and_placement_together(self):
        choices = threading.local()
        both_read = threading.Barrier(2, timeout=5)
        catalog = [SimpleNamespace(id=name, role="text") for name in ("first", "second")]

        def reader(model, device):
            choices.saved = {"text": {"id": model, "device": device}}
            with runtime.model_read():
                selected = runtime.active("text").id
                both_read.wait()
                choices.saved = {}
                return selected, runtime.active_device("text")

        with (
            patch.object(runtime, "_catalog", return_value=catalog),
            patch.object(runtime, "_read_raw", side_effect=lambda: choices.saved),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            first = pool.submit(reader, "first", "gpu")
            second = pool.submit(reader, "second", "cpu")
            self.assertEqual(first.result(), ("first", "gpu"))
            self.assertEqual(second.result(), ("second", "cpu"))

    def test_scene_packing_uses_the_same_working_sets_as_the_menu(self):
        def option(role, name):
            return SimpleNamespace(
                role=role,
                id=name,
                kind=role,
                engine=role,
                weight=22 * GB,
                cpu_only=False,
                builtin=False,
                splits=True,
            )

        catalog = [option("image", "page"), option("music", "ace-step")]
        saved = {item.role: {"id": item.id, "device": "cpu"} for item in catalog}
        with (
            patch.object(runtime, "_catalog", return_value=catalog),
            patch.object(runtime, "_read_raw", return_value=saved),
            patch.object(runtime, "_SAMPLE_BUDGET", (0, 0, 20 * GB, 20 * GB)),
            patch.object(residency, "watch_sample", return_value=None),
            patch.object(residency, "peak_of", side_effect=lambda role, *_: (3 * GB, 0) if role == "image" else None),
        ):
            seats = runtime.live_seats()
        self.assertEqual(seats["image"]["ram"], 3 * GB)
        self.assertEqual(seats["music"]["ram"], 5 * GB)


class LiveGateTests(unittest.TestCase):
    def setUp(self):
        from neuralcomic.engines import proc

        proc.clear_phase_abort()
        self.mind = residency.Mind()
        self.enterContext(patch.object(residency, "_mind", self.mind))
        self.enterContext(patch.object(residency, "_phase", "score"))
        self.enterContext(patch.object(residency, "_preload", set()))
        self.enterContext(patch.object(residency, "_working", set()))
        self.enterContext(patch.object(residency, "_booting", set()))
        self.enterContext(patch.object(residency, "_last_shed", 0.0))
        self.enterContext(patch.object(residency, "peak_of", return_value=None))
        self.stop = self.enterContext(patch.object(residency, "_stop"))

    def test_projected_room_requires_an_actual_stop_and_a_fresh_reading(self):
        tight = residency.Room(2 * GB, 0, 0)
        clear = residency.Room(12 * GB, 0, 0)
        text = residency.Seat("text", up=True, load_seconds=3, held_commit=10 * GB)
        image = residency.Seat("image", up=True, load_seconds=60, held_commit=8 * GB)
        with (
            patch.object(residency, "read_room", side_effect=[tight, clear]) as read,
            patch.object(residency, "_choice", return_value=("loop", "cpu", 6 * GB, "music")),
            patch.object(residency, "_live_seat", side_effect=[text, image]),
        ):
            residency.acquire("music", already_up=False)
        self.stop.assert_called_once_with("text")
        self.assertEqual(read.call_count, 2)
        self.assertIsNotNone(self.mind.seat("text").shed_at)

    def test_voice_waits_until_the_page_releases_the_card(self):
        tight = residency.Room(8 * GB, 2 * GB, 8 * GB)
        clear = residency.Room(16 * GB, 8 * GB, 8 * GB)
        working = {"image"}
        reads = {"n": 0}

        def room():
            reads["n"] += 1
            if reads["n"] < 3:
                return tight
            working.clear()
            return clear

        with (
            patch.object(residency, "_working", working),
            patch.object(residency, "_last_shed", 0.0),
            patch.object(residency, "read_room", side_effect=room),
            patch.object(residency, "_choice", return_value=("voxcpm2", "gpu", 6 * GB, "voxcpm2")),
            patch.object(residency, "_live_seat", return_value=residency.Seat("image", pinned=True)),
            patch.object(residency.time, "sleep"),
        ):
            residency.acquire("voice", already_up=False)
        self.assertGreaterEqual(reads["n"], 3)
        self.stop.assert_not_called()

    def test_voice_waits_while_the_page_is_still_taking_the_card(self):
        tight = residency.Room(8 * GB, 2 * GB, 8 * GB)
        clear = residency.Room(16 * GB, 8 * GB, 8 * GB)
        booting = {"image"}
        reads = {"n": 0}

        def room():
            reads["n"] += 1
            if reads["n"] < 3:
                return tight
            booting.clear()
            return clear

        with (
            patch.object(residency, "_booting", booting),
            patch.object(residency, "_last_shed", 0.0),
            patch.object(residency, "read_room", side_effect=room),
            patch.object(residency, "_choice", return_value=("voxcpm2", "gpu", 6 * GB, "voxcpm2")),
            patch.object(residency, "_live_seat", return_value=residency.Seat("image", pinned=True)),
            patch.object(residency.time, "sleep"),
        ):
            residency.acquire("voice", already_up=False)
        self.assertGreaterEqual(reads["n"], 3)
        self.stop.assert_not_called()

    def test_a_stop_that_returns_too_little_memory_does_not_admit_the_load(self):
        image = residency.Seat("image", up=True, held_commit=12 * GB)
        with (
            patch.object(residency, "read_room", return_value=residency.Room(2 * GB, 0, 0)),
            patch.object(residency, "_choice", return_value=("story", "cpu", 6 * GB, "llama")),
            patch.object(residency, "_live_seat", return_value=image),
        ):
            with self.assertRaises(residency.RoomError):
                residency.acquire("text", already_up=False)
        self.stop.assert_called_once_with("image")

    def test_tick_reuses_one_observation_and_skips_disabled_preloads(self):
        room = residency.Room(12 * GB, 4 * GB, 6 * GB, 24 * GB)
        story = SimpleNamespace(role="text", id="story", engine="llama", weight=GB)
        quiet = SimpleNamespace(role="image", id="none", engine="none", weight=0)
        saved = {item.role: {"id": item.id, "device": "cpu"} for item in (story, quiet)}
        with (
            patch.object(runtime, "_catalog", return_value=[story, quiet]) as catalog,
            patch.object(runtime, "_read_raw", return_value=saved) as choices,
            patch.object(residency, "read_room", return_value=room) as read,
            patch.object(residency, "_watch", None),
            patch.object(residency, "_watch_at", 0),
            patch.object(residency, "_pid", side_effect=[42, 0]),
            patch.object(residency, "_is_up", side_effect=[True, False]),
            patch.object(residency, "_process_commit", return_value=2 * GB) as commit,
            patch.object(residency, "remember_peak") as remember,
            patch.object(residency, "load_seconds", return_value=5),
            patch.object(residency, "_apply") as apply,
        ):
            residency._tick_once()
            watch = residency.watch_sample()
        read.assert_called_once_with()
        catalog.assert_called_once_with()
        choices.assert_called_once_with()
        commit.assert_called_once_with(42)
        remember.assert_called_once_with("text", "story", "cpu", 2 * GB, 0)
        self.assertEqual(watch["our_commit"], 2 * GB)
        self.assertEqual(watch["at"], 1)
        self.assertEqual(apply.call_args_list, [call(None)])
        self.assertIsNone(self.mind.tick(room, "idle", 10))
