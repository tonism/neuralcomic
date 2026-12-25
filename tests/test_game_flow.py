"""Exercise real turn, checkpoint and polling boundaries without running models."""

import json
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from neuralcomic import config, director, models, pipeline, runtime_models, scene_media, server, session_store, timings
from neuralcomic.jobs import Jobs


class FirstLaunchTests(unittest.TestCase):
    def test_shipped_story_models_are_identified_from_their_cards(self):
        seen = []

        def card(repo, root):
            seen.append(repo)
            return None

        with tempfile.TemporaryDirectory() as tmp, patch.object(models, "_card", side_effect=card):
            library = models.ModelLibrary(Path(tmp))
            library.sync_shipped(config.MODEL_CATALOG)
            catalog = library.catalog()
            stories = [item for item in catalog if item.role == "text"]
            self.assertEqual({item.role for item in catalog}, set(models.ROLES))
            self.assertEqual(len(catalog), len(config.MODEL_CATALOG))
            self.assertEqual(seen, [item.files[0].repo for item in stories])


class GameFlowTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(config, "SAVES", Path(root)))
        self.enterContext(patch.object(config, "missing_assets", return_value=[]))
        self.enterContext(patch.object(runtime_models, "scene_choice", return_value={}))
        self.enterContext(patch.object(runtime_models, "active_device", return_value="cpu"))
        self.enterContext(patch.object(runtime_models, "holds", return_value=True))
        self.enterContext(patch.object(runtime_models, "scene_schedule", return_value={"voice_after_page": False}))
        scene_media.proc.clear_phase_abort()
        self.enterContext(patch.object(pipeline._story_gap, "start"))
        self.enterContext(patch.object(pipeline.llm, "start"))
        self.enterContext(patch.object(pipeline, "_abandon_theme_styles"))
        self.enterContext(patch.object(pipeline.proc, "stop_children"))
        self.enterContext(patch.object(server, "jobs", Jobs()))
        # Avoid entering the app lifespan, which would start real engines.
        self.client = self.enterContext(closing(TestClient(server.app)))
        self.choices = {
            role: SimpleNamespace(
                id=role, engine=role, title=role.title(), carries=False, temperature=None, line="", remind=False
            )
            for role in ("text", "image", "voice", "music")
        }
        self.choices["music"].engine = "none"
        self.enterContext(patch.object(runtime_models, "active", side_effect=self.choices.__getitem__))
        self.scene = {
            "prose": "You walk out to the old pier.",
            "page": "A long wooden pier at twilight.",
            "choices": ["Walk on", "Go home", "Call out"],
            "ended": "false",
        }

    def test_opening_checkpoint_survives_render_error_then_skip_resume_and_act(self):
        bible = {"protagonist": "A keeper", "lore": "The lamp has gone out."}
        scene = director.parse_scene(self.scene, allow_end=False)
        self.choices["voice"].engine = "none"
        with (
            patch.object(pipeline, "_complete_json", return_value=(bible, scene)) as write,
            patch.object(scene_media.image_engine, "render_panel", side_effect=RuntimeError("bad page")),
            self.assertLogs("neuralcomic.server", "ERROR"),
        ):
            job = server.jobs.create()
            styles = {
                "writing_style": "short",
                "art_style": "ink",
                "narration_style": "quiet",
                "music_style": "piano",
                "music_bpm": 90,
            }
            server._run(job, lambda progress: pipeline.begin_story("A pier", progress, styles))
            write.assert_called_once()
            snapshot = self.client.get(f"/api/jobs/{job.id}").json()
            self.assertEqual(snapshot["error"], "bad page")
            session_id = snapshot["session_id"]
        self.assertFalse(pipeline.turn_busy())
        self.assertFalse(self.client.get(f"/api/sessions/{session_id}").json()["complete"])
        response = self.client.post("/api/skip", json={"session_id": session_id, "role": "image"})
        self.assertEqual(response.status_code, 200)
        with patch.object(pipeline.llm, "chat", side_effect=AssertionError("should not rewrite")):
            repaired = pipeline.finish_scene(session_id, Mock())
            self.assertEqual(len(repaired["scenes"]), 1)
            self.assertTrue(self.client.get(f"/api/sessions/{session_id}").json()["complete"])
        self.choices["image"].engine = "none"
        next_scene = dict(self.scene, prose="Rain sweeps across the harbor and douses your light.")
        with patch.object(pipeline.llm, "chat", return_value=json.dumps(next_scene)):
            pipeline.take_action(session_id, "Walk on", Mock())
        saved = self.client.get(f"/api/sessions/{session_id}").json()
        self.assertEqual([s["action"] for s in saved["scenes"]], [None, "Walk on"])
        self.assertFalse(saved["scenes"][-1]["ended"])
        self.assertEqual(saved["models"], {"text": "Text"})
        self.assertTrue(saved["complete"])

    def test_publish_failure_is_a_job_failure_not_a_ready_scene(self):
        media = Mock()
        media.publish.side_effect = OSError("disk full")
        completed = Mock()
        job = server.jobs.create()
        with self.assertLogs("neuralcomic.server", "ERROR"):
            server._run(job, lambda progress: scene_media._run_phase(media, ["page", "narration"], completed))
        completed.assert_not_called()
        self.assertEqual(server.jobs.snapshot(job.id)["error"], "disk full")
        self.assertEqual(job.phase, "error")
        scene_media.proc.clear_phase_abort()

    def test_a_failed_narration_is_reported_before_the_page_finishes(self):
        started = threading.Event()
        release = threading.Event()

        def generate(name):
            if name == "page":
                started.set()
                release.wait(2)
                return "page"
            started.wait(1)
            raise RuntimeError("The narration could not be recorded.")

        media = Mock(generate=generate)
        began = time.monotonic()
        try:
            with self.assertRaises(RuntimeError):
                scene_media._run_phase(media, ["page", "narration"], Mock())
            self.assertLess(time.monotonic() - began, 1.0)
        finally:
            release.set()
            scene_media.proc.clear_phase_abort()

    def test_cpu_media_runs_concurrently_but_only_the_turn_thread_writes(self):
        session = session_store.new_session("A pier")
        session["bible"] = {"music_style": "quiet"}
        session["scenes"].append(director.parse_scene(self.scene, allow_end=False))
        together = threading.Barrier(3, timeout=5)
        self.choices["music"].engine = "music"
        caller = threading.current_thread()
        saves = []

        def score(draft, index, path):
            draft["bible"]["music_theme"] = "waves"
            draft["scenes"][index]["cue"] = "slow"
            together.wait()

        def save(data):
            self.assertIs(threading.current_thread(), caller)
            saves.append(data["scenes"][0]["panels"][0].copy())

        with (
            patch.object(scene_media.image_engine, "render_panel", side_effect=lambda *a, **kw: together.wait()),
            patch.object(scene_media.speech_engine, "synthesize", side_effect=lambda *a, **kw: together.wait()),
            patch.object(scene_media.music_engine, "prepare_cue", side_effect=score),
            patch.object(session_store, "save", side_effect=save),
            patch.object(scene_media.residency, "set_phase"),
        ):
            scene_media.render(session, 0, Mock(), media_seconds=lambda _: 1, arm_background=Mock())
        self.assertEqual(saves[-1]["image"], "s0/p0.png")
        self.assertEqual(saves[-1]["audio"], "s0/p0.wav")
        self.assertEqual(saves[-1]["music"], "s0/music.wav")
        self.assertEqual(session["bible"]["music_theme"], "waves")
        self.assertEqual(session["scenes"][0]["cue"], "slow")

    def test_busy_turn_rejects_competing_writes(self):
        story = session_store.new_session("Pier")
        session_store.save(story)
        with pipeline._turn(story["id"]):
            response = self.client.post("/api/skip", json={"session_id": story["id"], "role": "voice"})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(self.client.delete(f"/api/sessions/{story['id']}").status_code, 409)
        self.assertEqual(session_store.load(story["id"]), story)

    def test_pruning_reads_once_and_leaves_malformed_saves_alone(self):
        good = session_store.new_session("Pier")
        session_store.save(good)
        broken = [b"[]", b"\xff", b"{", json.dumps(good).encode(), b'{"id": "x", "scenes": 7}']
        for index, raw in enumerate(broken):
            folder = config.SAVES / f"{index:032x}"
            folder.mkdir()
            (folder / "session.json").write_bytes(raw)
        with (
            self.assertLogs("neuralcomic.session_store", "WARNING"),
            patch.object(session_store, "_read", wraps=session_store._read) as read,
        ):
            session_store.prune_saved_stories()
            self.assertEqual(read.call_count, len(broken) + 1)
            self.assertEqual([row["id"] for row in session_store.list_sessions()], [good["id"]])
        self.assertEqual(self.client.get("/api/sessions/" + "0" * 32).status_code, 422)

    def test_failed_save_preserves_the_previous_checkpoint(self):
        session = session_store.new_session("Pier")
        session_store.save(session)
        session["theme"] = "Changed"
        with patch.object(Path, "replace", side_effect=PermissionError("busy")), self.assertRaises(PermissionError):
            session_store.save(session)
        self.assertEqual(session_store.load(session["id"])["theme"], "Pier")
        self.assertFalse(list(config.SAVES.rglob("*.tmp")))


class ProgressTests(unittest.TestCase):
    def test_jobs_expire_from_completion_and_cannot_be_reopened(self):
        jobs = Jobs()
        job = jobs.create()
        job.started -= 3600
        with patch("neuralcomic.jobs.time.monotonic", side_effect=[1, 2, 1802]):
            jobs.complete(job)
            jobs.update(job, "reading", "Late report")
            jobs.create()
            self.assertEqual(jobs.snapshot(job.id)["phase"], "ready")
            jobs.create()
            with self.assertRaises(KeyError):
                jobs.snapshot(job.id)

    def test_one_timing_write_per_run_and_one_parse_per_revision(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(config, "SAVES", Path(root)),
            patch.object(timings, "write_json", wraps=timings.write_json) as write,
            patch.object(timings.json, "loads", wraps=json.loads) as loads,
        ):
            timings.remember_parts("image", "page", "cpu", 4, 9)
            write.assert_called_once()
            for _ in range(20):
                self.assertEqual(timings.step_average("image", "page", "cpu"), 13)
            loads.assert_called_once()
            timings.remember_parts("image", "page", "cpu", 6, 11)
            self.assertEqual(timings.step_average("image", "page", "cpu"), 15)
            self.assertEqual(loads.call_count, 2)
