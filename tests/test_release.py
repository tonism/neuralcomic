import struct
import tempfile
import unittest
from pathlib import Path

from neuralcomic import config, pipeline, scene_media, server, session_store
from neuralcomic.director import apply_state, store_summary
from neuralcomic.engines import proc
from neuralcomic.engines.image import (
    _device_args,
    _vram_budget,
    claim_finished_page,
    image_failure,
    image_ready,
    partial_image_path,
)
from neuralcomic.engines.llm import card_ready
from neuralcomic.engines.llm import executable_name, listener_is_llama
from neuralcomic.engines.speech import _synthesize_espeak, _synthesize_supertonic, audio_ready


def _png(done: bool) -> bytes:
    body = b"\x89PNG\r\n\x1a\n" + b"x" * 20
    if done:
        body += b"\x00\x00\x00\x00IEND\xaeB`\x82"
    return body


def _wav(complete: bool) -> bytes:
    rest = b"WAVE" + b"\x00" * 32
    declared = len(rest) if complete else len(rest) + 100
    return b"RIFF" + struct.pack("<I", declared) + rest


class SceneReadyTests(unittest.TestCase):
    def test_a_skipped_page_and_voice_still_count_as_ready(self):
        scene = {"panels": [{"skip_image": True, "skip_audio": True}]}
        self.assertTrue(session_store.scene_complete(scene))
        story = "a" * 32
        self.assertTrue(session_store.scene_playable(story, scene, 0))
        spoken = {"panels": [{"skip_image": True, "audio": "s0/p0.wav"}]}
        self.assertTrue(session_store.scene_complete(spoken))
        self.assertFalse(session_store.scene_playable(story, spoken, 0))


class SkipFlagTests(unittest.TestCase):
    def test_a_player_skip_stays_skipped_when_the_model_is_still_chosen(self):
        panel = {"skip_audio": True}
        self.assertTrue(scene_media.piece_skipped(panel, "skip_audio", False))
        self.assertFalse(scene_media.piece_skipped(panel, "skip_music", False))
        self.assertTrue(scene_media.piece_skipped({}, "skip_audio", True))

    def test_skipping_narration_leaves_that_piece_out_of_the_scene(self):
        panel = {"image": "s0/p0.png", "skip_audio": True}
        self.assertTrue(scene_media.piece_skipped(panel, "skip_audio", False))
        self.assertFalse(scene_media.piece_skipped(panel, "skip_image", False))

    def test_the_loop_is_the_phase_after_the_page_and_the_narration(self):
        steps = scene_media.phase_work(page=True, narration=True, music=True, music_on_card=True)
        self.assertEqual(steps, [("draw", ["page", "narration"]), ("score", ["music"])])
        skipped = scene_media.phase_work(page=True, narration=False, music=True, music_on_card=True)
        self.assertEqual(skipped, [("draw", ["page"]), ("score", ["music"])])
        shared = scene_media.phase_work(page=True, narration=True, music=True, music_on_card=False)
        self.assertEqual(shared, [("draw", ["page", "narration", "music"])])
        sequenced = scene_media.phase_work(
            page=True, narration=True, music=True, music_on_card=True, narration_after_page=True
        )
        self.assertEqual(sequenced, [("draw", ["page"]), ("speak", ["narration"]), ("score", ["music"])])
        retry = scene_media.phase_work(
            page=False, narration=True, music=True, music_on_card=True, narration_after_page=True
        )
        self.assertEqual(retry, [("draw", ["narration"]), ("score", ["music"])])


class MusicDueTests(unittest.TestCase):
    def test_a_saved_page_still_owes_its_loop(self):
        from unittest.mock import patch

        panel = {"image": "s0/p0.png", "audio": "s0/p0.wav"}
        session = {"id": "a" * 32, "scenes": [{"panels": [panel]}]}
        with (
            patch.object(scene_media.runtime_models, "active") as active,
            patch.object(scene_media.music_engine, "music_program_ready", return_value=True),
            patch.object(scene_media.speech_engine, "audio_ready", return_value=True) as ready,
        ):
            active.return_value.engine = "acestep"
            self.assertTrue(scene_media.music_still_due(session, 0))
            panel["music"] = "s0/music.wav"
            self.assertFalse(scene_media.music_still_due(session, 0))
            ready.return_value = False
            self.assertTrue(scene_media.music_still_due(session, 0))
            panel.pop("music")
            panel["skip_music"] = True
            self.assertFalse(scene_media.music_still_due(session, 0))


class SummaryTests(unittest.TestCase):
    def test_empty_summary_does_not_advance(self):
        session = {"story_so_far": "You left the bay.", "summarized_through": 0}
        self.assertFalse(store_summary(session, "<think>only a plan</think>", 3))
        self.assertEqual(session["story_so_far"], "You left the bay.")
        self.assertEqual(session["summarized_through"], 0)

    def test_real_summary_is_stored(self):
        session = {"story_so_far": "", "summarized_through": 0}
        text = "You crossed the yard with the iron key and left the gate open behind you."
        self.assertTrue(store_summary(session, text, 4))
        self.assertIn("iron key", session["story_so_far"])
        self.assertEqual(session["summarized_through"], 4)

    def test_a_failed_summary_does_not_stop_the_story(self):
        session = {
            "id": "a" * 32,
            "story_so_far": "You left the bay.",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 10,
        }
        original = pipeline.llm.chat

        def boom(*_args, **_kwargs):
            raise RuntimeError("text model hit its length limit")

        pipeline.llm.chat = boom
        try:
            pipeline._compress_if_needed(session)
        finally:
            pipeline.llm.chat = original
        self.assertEqual(session["summarized_through"], 0)
        self.assertEqual(session["story_so_far"], "You left the bay.")

    def test_cancelling_a_summary_still_stops_the_turn(self):
        session = {
            "id": "b" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 10,
        }
        original = pipeline.llm.chat

        def stop(*_args, **_kwargs):
            raise pipeline.PipelineCancelled("cancelled")

        pipeline.llm.chat = stop
        try:
            with self.assertRaises(pipeline.PipelineCancelled):
                pipeline._compress_if_needed(session)
        finally:
            pipeline.llm.chat = original
        self.assertEqual(session["summarized_through"], 0)

    def test_five_scenes_do_not_ask_for_a_summary(self):
        session = {
            "id": "c" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 5,
        }
        original = pipeline.llm.chat
        called = False

        def chat(*_args, **_kwargs):
            nonlocal called
            called = True
            return "x" * 80

        pipeline.llm.chat = chat
        try:
            pipeline._compress_if_needed(session)
        finally:
            pipeline.llm.chat = original
        self.assertFalse(called)

    def test_seven_scenes_wait_for_a_full_batch(self):
        session = {
            "id": "d" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 7,
        }
        original = pipeline.llm.chat
        called = False

        def chat(*_args, **_kwargs):
            nonlocal called
            called = True
            return "x" * 80

        pipeline.llm.chat = chat
        try:
            pipeline._compress_if_needed(session)
        finally:
            pipeline.llm.chat = original
        self.assertFalse(called)

    def test_a_backlog_folds_one_batch_at_a_time(self):
        session = {
            "id": "e" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 20,
        }
        original = pipeline.llm.chat
        calls = []

        def chat(*_args, **_kwargs):
            calls.append(1)
            return "The alley stayed empty and the rain never let up on the street."

        pipeline.llm.chat = chat
        try:
            pipeline._fold_ready_batches(session)
        finally:
            pipeline.llm.chat = original
        self.assertEqual(len(calls), 4)
        self.assertEqual(session["summarized_through"], 16)

    def test_a_failed_batch_is_retried_quietly(self):
        session = {
            "id": "f" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 10,
        }
        original = pipeline.llm.chat
        calls = []

        def chat(*_args, **_kwargs):
            calls.append(1)
            raise RuntimeError("summary missed")

        pipeline.llm.chat = chat
        try:
            pipeline._fold_ready_batches(session)
        finally:
            pipeline.llm.chat = original
        self.assertEqual(len(calls), 2)
        self.assertEqual(session["summarized_through"], 0)

    def test_a_miss_during_scene_load_stops_the_scene(self):
        session = {
            "id": "f" * 32,
            "story_so_far": "",
            "summarized_through": 0,
            "scenes": [{"prose": "The rain kept the alley empty."}] * 10,
        }
        original = pipeline.llm.chat
        calls = []

        def chat(*_args, **_kwargs):
            calls.append(1)
            raise RuntimeError("summary missed")

        pipeline.llm.chat = chat
        try:
            with self.assertRaises(RuntimeError) as caught:
                pipeline._fold_ready_batches(session, required=True)
        finally:
            pipeline.llm.chat = original
        self.assertIn("folded into memory", str(caught.exception))
        self.assertEqual(len(calls), 2)
        self.assertEqual(session["summarized_through"], 0)

    def test_compaction_time_stays_out_of_the_model_menu(self):
        import tempfile
        from pathlib import Path

        from neuralcomic import timings

        with tempfile.TemporaryDirectory() as tmp:
            timings._compact_override = Path(tmp)
            timings._model_override = Path(tmp)
            try:
                timings.remember_compact(12.5, "qwen36-35b:hybrid")
                timings.remember_compact(9.5, "qwen36-35b:hybrid")
                self.assertEqual(timings.compact_average("qwen36-35b:hybrid"), 11)
                self.assertIsNone(timings.compact_average("qwen36-35b:cpu"))
                self.assertIsNone(timings.load_average("text", "qwen36-35b", "hybrid"))
                timings._scene_override = Path(tmp)
                (Path(tmp) / "timings.json").write_text("[40, 50]", encoding="utf-8")
                self.assertIsNone(timings.average("text:qwen36-35b:hybrid|image:flux2-klein:gpu|voice:kokoro:cpu"))
                timings.remember(22, "text:qwen36-35b:hybrid|image:flux2-klein:gpu|voice:kokoro:cpu")
                self.assertEqual(
                    timings.average("text:qwen36-35b:hybrid|image:flux2-klein:gpu|voice:kokoro:cpu"),
                    22,
                )
                self.assertIsNone(timings.average("text:qwen35-9b:cpu|image:none:cpu|voice:plain:cpu"))
            finally:
                timings._compact_override = None
                timings._model_override = None
                timings._scene_override = None


class StateTests(unittest.TestCase):
    def test_new_facts_replace_the_oldest(self):
        current = [f"fact {index}" for index in range(24)]
        updated = apply_state(current, ["newest fact"], [])
        self.assertEqual(len(updated), 24)
        self.assertEqual(updated[-1], "newest fact")
        self.assertNotIn("fact 0", updated)
        self.assertIn("fact 1", updated)


class MediaFileTests(unittest.TestCase):
    def test_png_and_wav_need_a_finished_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_png = root / "good.png"
            bad_png = root / "bad.png"
            good_wav = root / "good.wav"
            bad_wav = root / "bad.wav"
            good_png.write_bytes(_png(True))
            bad_png.write_bytes(_png(False))
            good_wav.write_bytes(_wav(True))
            bad_wav.write_bytes(_wav(False))
            self.assertTrue(image_ready(good_png))
            self.assertFalse(image_ready(bad_png))
            self.assertTrue(audio_ready(good_wav))
            self.assertFalse(audio_ready(bad_wav))

    def test_temporary_page_keeps_a_png_name(self):
        self.assertEqual(partial_image_path(Path("s0") / "p0.png").name, "p0.part.png")

    def test_page_saved_under_the_old_temporary_name_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "p0.png"
            leftover = root / "p0.png.part.png"
            leftover.write_bytes(_png(True))
            self.assertTrue(claim_finished_page(output))
            self.assertTrue(image_ready(output))
            self.assertFalse(leftover.exists())

    def test_parallel_status_names_both_jobs(self):
        self.assertEqual(
            scene_media._media_detail(True, True, done=False),
            "Drawing the page and recording the narration",
        )
        self.assertEqual(
            scene_media._media_detail(True, False, done=False),
            "Drawing the page",
        )
        self.assertEqual(
            scene_media._media_detail(False, True, done=True),
            "The narration is ready",
        )
        self.assertEqual(
            scene_media._media_detail(True, True, True, done=False),
            "Drawing the page, recording the narration, and composing the music",
        )
        self.assertEqual(
            scene_media._media_detail(False, False, True, done=False),
            "Composing the music",
        )
        self.assertEqual(
            scene_media._catchup_detail({"music"}),
            "The scene is open. The music is still being composed.",
        )
        tracks = scene_media.catchup_tracks(page=(900.0, 20.0), narration=(1000.0, 12.0), music=(1004.0, 0.4))
        self.assertEqual(tracks["page"], {"started": 900.0, "expected_seconds": 20.0})
        self.assertEqual(tracks["narration"], {"started": 1000.0, "expected_seconds": 12.0})
        self.assertIsNone(tracks["music"]["expected_seconds"])
        self.assertEqual(tracks["music"]["started"], 1004.0)
        self.assertEqual(scene_media.catchup_tracks(page=None, narration=None, music=None), {})

    def test_a_new_action_drops_the_catchup_and_then_clears_it(self):
        pipeline._arm_background(12)
        try:
            self.assertTrue(pipeline.catchup_live())
            pipeline.drop_catchup()
            self.assertTrue(proc.catchup_dropped())
        finally:
            pipeline._clear_background()
        self.assertFalse(pipeline.catchup_live())
        self.assertFalse(proc.catchup_dropped())


class SaveTests(unittest.TestCase):
    def setUp(self):
        self._saves = config.SAVES
        self.tmp = tempfile.TemporaryDirectory()
        config.SAVES = Path(self.tmp.name)

    def tearDown(self):
        config.SAVES = self._saves
        self.tmp.cleanup()

    def test_prune_drops_older_scenes_and_unreferenced_files(self):
        session_id = "ab" * 16
        folder = config.SAVES / session_id
        (folder / "s0").mkdir(parents=True)
        (folder / "s1").mkdir()
        (folder / "s0" / "p0.png").write_bytes(b"old")
        (folder / "s1" / "p0.png").write_bytes(b"png")
        (folder / "s1" / "p0.wav").write_bytes(b"wav")
        (folder / "s1" / "extra.png").write_bytes(b"x")
        (folder / "notes.tmp").write_text("x", encoding="utf-8")
        session = {
            "id": session_id,
            "scenes": [
                {"panels": [{"image": "s0/p0.png", "audio": "s0/p0.wav"}]},
                {"panels": [{"image": "s1/p0.png", "audio": "s1/p0.wav"}]},
            ],
        }
        session_store.prune_finished_media(session)
        self.assertFalse((folder / "s0").exists())
        self.assertFalse((folder / "s1" / "extra.png").exists())
        self.assertFalse((folder / "notes.tmp").exists())
        self.assertTrue((folder / "s1" / "p0.png").is_file())
        self.assertTrue((folder / "s1" / "p0.wav").is_file())

    def test_unfinished_scene_keeps_its_files(self):
        session_id = "cd" * 16
        folder = config.SAVES / session_id
        (folder / "s0").mkdir(parents=True)
        (folder / "s0" / "p0.png").write_bytes(b"png")
        session = {"id": session_id, "scenes": [{"panels": [{"image": "s0/p0.png", "audio": None}]}]}
        session_store.prune_finished_media(session)
        self.assertTrue((folder / "s0" / "p0.png").is_file())

    def test_media_paths_reject_traversal(self):
        session_id = "ef" * 16
        folder = config.SAVES / session_id / "s0"
        folder.mkdir(parents=True)
        (folder / "p0.png").write_bytes(b"png")
        (folder / "music.wav").write_bytes(b"wav")
        self.assertEqual(server.resolve_media(session_id, "s0", "p0.png"), (folder / "p0.png").resolve())
        self.assertEqual(server.resolve_media(session_id, "s0", "music.wav"), (folder / "music.wav").resolve())
        self.assertIsNone(server.resolve_media("../" + session_id, "s0", "p0.png"))
        self.assertIsNone(server.resolve_media(session_id, "..", "p0.png"))
        self.assertIsNone(server.resolve_media(session_id, "s0", "../session.json"))
        self.assertIsNone(server.resolve_media(session_id, "s0", "p1.png"))


class ProcessTests(unittest.TestCase):
    def test_only_llama_server_is_ours_to_stop(self):
        line = '"llama-server.exe","99","Console","1","12,345 K"'
        self.assertEqual(executable_name(line), "llama-server.exe")
        self.assertTrue(listener_is_llama("Llama-Server.exe"))
        self.assertFalse(listener_is_llama("python.exe"))
        self.assertFalse(listener_is_llama(""))
        self.assertEqual(executable_name("INFO: No tasks are running"), "")

    def test_delete_is_blocked_only_for_the_story_being_made(self):
        session_id = "12" * 16
        other = "34" * 16
        pipeline._turn_lock.acquire()
        pipeline._active_id = session_id
        try:
            self.assertTrue(pipeline.turn_busy())
            self.assertTrue(pipeline.blocks_delete(session_id))
            self.assertFalse(pipeline.blocks_delete(other))
        finally:
            pipeline._active_id = None
            pipeline._turn_lock.release()

    def test_closing_the_window_drops_a_queued_story_model(self):
        from neuralcomic.engines import proc

        pipeline._queued_text = ("qwen36-35b", "cpu", True)
        proc.request_close()
        try:
            pipeline.flush_queued_text(ignore_turn=True)
            self.assertIsNone(pipeline.queued_text())
        finally:
            proc._closing.clear()
            proc.clear_cancel()
            pipeline._queued_text = None

    def test_an_abort_lapses_once_the_scene_has_left(self):
        from neuralcomic.engines import proc

        proc.request_cancel()
        try:
            pipeline.settle_cancel()
            self.assertFalse(proc.cancelled())
            proc.request_cancel()
            pipeline._turn_lock.acquire()
            try:
                pipeline.settle_cancel()
                self.assertTrue(proc.cancelled())
            finally:
                pipeline._turn_lock.release()
        finally:
            proc.clear_cancel()

    def test_the_story_model_stays_down_while_the_window_closes(self):
        from neuralcomic.engines import proc

        proc.request_close()
        try:
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                pipeline.llm.start()
        finally:
            proc._closing.clear()
            proc.clear_cancel()


class MachineTests(unittest.TestCase):
    def test_webview2_version_needs_a_real_build(self):
        self.assertFalse(config.webview2_version_ok(None))
        self.assertFalse(config.webview2_version_ok("0.0.0.0"))
        self.assertTrue(config.webview2_version_ok("131.0.2903.48"))

    def test_build_7_is_release_1_7_0(self):
        from neuralcomic import __build__, __version__

        self.assertEqual(__build__, 7)
        self.assertEqual(__version__, "1.7.0")


class InstantVoiceTests(unittest.TestCase):
    def test_a_missing_program_is_reported_as_missing(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "p0.wav"
            with (
                patch(
                    "neuralcomic.engines.speech.runtime_models.active",
                    return_value=type("Choice", (), {"id": "espeak"})(),
                ),
                patch("neuralcomic.engines.speech.config.espeak_dir", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "not installed"):
                    _synthesize_espeak("Hello.", output)

    def test_supertonic_speaks_a_little_faster_than_the_default(self):
        from unittest.mock import patch

        seen = {}

        def run(args, timeout, cwd):
            seen["args"] = args
            partial = Path(next(item.split("=", 1)[1] for item in args if item.startswith("--output-filename=")))
            partial.write_bytes(_wav(True))
            return type("Done", (), {"returncode": 0, "stderr": "", "stdout": ""})()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch(
                    "neuralcomic.engines.speech.runtime_models.active",
                    return_value=type("Choice", (), {"id": "supertonic"})(),
                ),
                patch("neuralcomic.engines.speech.config.tts_exe", return_value=root / "sherpa.exe"),
                patch("neuralcomic.engines.speech.config.supertonic_dir", return_value=root / "voice"),
                patch("neuralcomic.engines.speech.proc.run", side_effect=run),
                patch("neuralcomic.engines.speech.timings.remember_load"),
            ):
                _synthesize_supertonic("Hello.", root / "p0.wav")
        self.assertIn("--speed=1.1", seen["args"])

    def test_a_narration_line_becomes_vox_delivery_note(self):
        from neuralcomic.engines.speech import delivery_line

        self.assertEqual(
            delivery_line("The road is empty.", "close and whispering"),
            "(close and whispering)The road is empty.",
        )
        self.assertEqual(delivery_line("The road is empty.", "  "), "The road is empty.")
        self.assertEqual(
            delivery_line("The road is empty.", "(close)"),
            "(close)The road is empty.",
        )

    def test_a_game_keeps_the_first_narration_and_reuses_an_old_one(self):
        import wave
        from unittest.mock import patch

        def write_wav(path: Path, seconds: float) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(b"\x00\x00" * int(16000 * seconds))

        def seconds(path: Path) -> float:
            with wave.open(str(path), "rb") as handle:
                return handle.getnframes() / handle.getframerate()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            session = {
                "id": "a" * 32,
                "scenes": [{"prose": "The road is empty."}, {"prose": "The door was shut."}],
            }
            with patch.object(session_store, "directory", return_value=root):
                self.assertIsNone(scene_media._stored_narrator(session))
                self.assertIsNone(scene_media._heard_narrator(session))
                write_wav(root / "s0" / "p0.wav", 20)
                heard = scene_media._heard_narrator(session)
                self.assertEqual(heard[1], "The road is empty.")
                scene_media._remember_narrator(session, heard[0])
                stored = scene_media._stored_narrator(session)
                self.assertEqual(stored[0], root / "narrator.wav")
                self.assertEqual(stored[1], "")
                self.assertAlmostEqual(seconds(root / "narrator.wav"), 12, delta=0.05)
                self.assertAlmostEqual(seconds(root / "s0" / "p0.wav"), 20, delta=0.05)


class ImagePlacementTests(unittest.TestCase):
    def test_both_slices_the_graph_and_keeps_the_text_encoder_on_the_cpu(self):
        help_text = "--offload-to-cpu\n--backend\n--vae-tiling\n"
        args = _device_args(help_text, "hybrid")
        self.assertIn("--offload-to-cpu", args)
        self.assertEqual(args[args.index("--backend") + 1], "te=cpu")
        self.assertNotIn("diffusion=cuda0", args)
        self.assertIn("--vae-tiling", args)
        cpu = _device_args(help_text, "cpu")
        self.assertEqual(cpu[cpu.index("--backend") + 1], "cpu")

    def test_a_tight_card_gets_a_budget_that_cuts_the_graph(self):
        help_text = "--offload-to-cpu\n--backend\n--vae-tiling\n--max-vram\n"
        args = _device_args(help_text, "hybrid", 4200)
        self.assertEqual(args[args.index("--max-vram") + 1], "3.48")
        self.assertEqual(_vram_budget(5600), "4.84")
        self.assertIsNone(_vram_budget(None))
        self.assertNotIn("--max-vram", _device_args(help_text, "hybrid", None))
        self.assertNotIn("--max-vram", _device_args(help_text, "cpu", 4200))

    def test_a_short_card_names_the_drawing_step_and_how_much_memory_it_needed(self):
        drawing = (
            "model manager cannot make enough memory available on CUDA0: "
            "need 1258.02 MB device / 746.02 MB budget, available 1084.62 MB device\n"
            "flux3 segment 1/1 (graph) failed during workspace capacity check\n"
            "Diffusion model sampling failed"
        )
        self.assertEqual(
            image_failure(drawing),
            "The card ran out of memory while drawing the page. It needed 1258 MB and had 1084 MB free.",
        )
        reading = (
            "need 900 MB device, available 400 MB device\n"
            "qwen3 segment 1/1 (graph) failed during workspace capacity check"
        )
        self.assertEqual(
            image_failure(reading),
            "The card ran out of memory while reading the scene for the picture. It needed 900 MB and had 400 MB free.",
        )
        self.assertEqual(image_failure("sampling failed"), "The page failed while drawing.")
        self.assertEqual(image_failure("the prompt was empty"), "The page could not be drawn.")

    def test_the_page_waits_until_the_story_model_has_left_the_card(self):
        self.assertTrue(card_ready(4000, 6144, 4000))
        self.assertFalse(card_ready(1200, 6144, 1100))
        self.assertTrue(card_ready(1800, 6144, 1100))


if __name__ == "__main__":
    unittest.main()
