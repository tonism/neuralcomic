"""Model-free regression tests for child ownership and publication of media."""

import array
import io
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from neuralcomic import config, residency, runtime_models, timings
from neuralcomic.engines import image, llm, music, proc, speech


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(config, "VENDOR", self.root))
        self.enterContext(patch.object(proc, "_live", {}))
        self.enterContext(patch.object(proc, "_survive", set()))
        for flag in ("_cancel", "_closing", "_drop_catchup"):
            self.enterContext(patch.object(proc, flag, threading.Event()))
        self.kill = self.enterContext(patch.object(proc, "kill_tree"))
        self.spawn = self.enterContext(patch.object(subprocess, "Popen"))
        self.child = self.spawn.return_value
        self.child.pid = 17
        self.child.poll.return_value = None
        self.child.stdout = io.StringIO()
        self.child.stderr = io.StringIO()

    def assert_released(self):
        self.assertEqual(proc._live, {})
        self.assertEqual(proc._survive, set())

    def test_cancel_during_music_launch_reaps_child_and_closes_pipes(self):
        def launch(*args, **kwargs):
            proc.request_cancel()
            return self.child

        self.spawn.side_effect = launch
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            proc.run(["music"], cwd=str(self.root), timeout=1, survive_catchup=True)
        self.kill.assert_called_once_with(17)
        self.child.wait.assert_called_once()
        self.assertTrue(self.child.stdout.closed and self.child.stderr.closed)
        self.assert_released()

    def test_catchup_drop_before_and_during_launch(self):
        proc.request_catchup_drop()
        with self.assertRaises(proc.CatchupDropped):
            proc.run(["voice"], cwd=str(self.root), timeout=1)
        self.spawn.assert_not_called()
        proc.clear_catchup_drop()

        def launch(*args, **kwargs):
            proc.request_catchup_drop()
            return self.child

        self.spawn.side_effect = launch
        with self.assertRaises(proc.CatchupDropped):
            proc.run(["voice"], cwd=str(self.root), timeout=1)
        self.kill.assert_called_once_with(17)
        self.assert_released()

    def test_catchup_spares_music_but_shutdown_stops_it(self):
        proc.register(self.child, survive_catchup=True)
        voice = Mock(pid=23)
        voice.poll.return_value = None
        proc.register(voice)
        proc.stop_except(set())
        self.kill.assert_called_once_with(23)
        proc.request_close()
        self.assertEqual(self.kill.call_args_list, [call(23), call(17)])
        self.assert_released()

    def test_timeout_preserves_original_error_if_tree_kill_fails(self):
        error = subprocess.TimeoutExpired(["voice"], 1)
        self.child.communicate.side_effect = error
        self.kill.side_effect = OSError("taskkill unavailable")
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            proc.run(["voice"], cwd=str(self.root), timeout=1)
        self.assertIs(caught.exception, error)
        self.child.kill.assert_called_once()
        self.child.wait.assert_called_once()
        self.assertTrue(self.child.stdout.closed and self.child.stderr.closed)
        self.assert_released()

    def test_streaming_timeout_joins_both_readers(self):
        self.child.stdout = io.StringIO("stdout\n")
        self.child.stderr = io.StringIO("stderr\n")
        self.child.wait.side_effect = [subprocess.TimeoutExpired(["draw"], 1), -1]
        lines = []
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.run(["draw"], cwd=str(self.root), timeout=1, on_output=lines.append)
        self.assertCountEqual(lines, ["stdout\n", "stderr\n"])
        self.assertTrue(self.child.stdout.closed and self.child.stderr.closed)
        self.assert_released()

    def prepare_servers(self):
        model = self.root / "weights"
        model.touch()
        choice = SimpleNamespace(
            id="test",
            paths=(model,),
            files=(),
            moe=False,
            draft=0,
            ngram=False,
            steps=4,
            encoder="packed",
        )
        self.enterContext(patch.object(config, "llama_exe", return_value=self.root / "llama-server.exe"))
        self.enterContext(patch.object(config, "sd_server_exe", return_value=self.root / "sd-server.exe"))
        self.enterContext(patch.object(runtime_models, "active", return_value=choice))
        self.enterContext(patch.object(runtime_models, "active_device", return_value="gpu"))
        self.enterContext(patch.object(llm, "_help_text", return_value=""))
        self.enterContext(patch.object(image, "_help_text", return_value="--listen-port"))
        self.enterContext(patch.object(residency, "acquire"))
        self.enterContext(patch.object(residency, "mark_booting"))
        self.commit = self.enterContext(patch.object(residency, "note_commit"))
        probe = self.enterContext(patch.object(proc.socket, "socket"))
        self.connect = probe.return_value.__enter__.return_value.connect_ex
        self.connect.return_value = 1
        return choice

    def test_unowned_servers_are_neither_adopted_nor_killed(self):
        choice = self.prepare_servers()
        self.connect.return_value = 0
        text, art = llm.LlmEngine(), image.Resident()
        with patch.object(text, "healthy", return_value=True):
            with self.assertRaisesRegex(RuntimeError, str(config.LLM_PORT)):
                text.start()
            with self.assertRaisesRegex(RuntimeError, str(config.SD_PORT)):
                art.boot(choice, "gpu")
        text.release()
        art.release()
        self.spawn.assert_not_called()
        self.kill.assert_not_called()
        self.commit.assert_not_called()

    def test_owned_text_server_is_reused_and_released_once(self):
        self.prepare_servers()
        text = llm.LlmEngine()
        with patch.object(text, "healthy", return_value=True), patch.object(timings, "remember_load"):
            text.start()
            text.start()
            self.assertEqual(text.running_choice(), ("test", "gpu"))
        self.spawn.assert_called_once()
        self.commit.assert_called_once_with("text", 17)
        text.release()
        text.release()
        self.kill.assert_called_once_with(17)
        self.assert_released()

    def test_text_start_timeout_releases_server_and_log(self):
        self.prepare_servers()
        text = llm.LlmEngine()
        with patch.object(text, "_wait_until_healthy", side_effect=RuntimeError("not ready")):
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                text.start()
        self.assertIsNone(text._proc)
        self.assertIsNone(text._loaded)
        self.assertTrue(self.spawn.call_args.kwargs["stdout"].closed)
        self.kill.assert_called_once_with(17)
        self.assert_released()

    def test_image_server_exiting_at_start_is_forgotten_without_recording_load(self):
        choice = self.prepare_servers()
        art = image.Resident()
        self.child.poll.return_value = 1
        with patch.object(residency, "drop_requested", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "could not be drawn"):
                art.boot(choice, "gpu")
        self.assertIsNone(art._proc)
        self.assertIsNone(art._key)
        self.kill.assert_not_called()
        self.commit.assert_not_called()
        self.assert_released()

    def test_voice_timeout_keeps_previous_recording_and_removes_scratch_files(self):
        (self.root / "espeak-ng.exe").touch()
        output = self.root / "scene" / "voice.wav"
        output.parent.mkdir()
        output.write_bytes(b"previous")

        def fail(args, **kwargs):
            Path(args[args.index("-w") + 1]).write_bytes(b"unfinished")
            raise subprocess.TimeoutExpired(args, 60)

        with (
            patch.object(runtime_models, "active", return_value=SimpleNamespace(id="espeak", engine="espeak")),
            patch.object(config, "espeak_dir", return_value=self.root),
            patch.object(proc, "run", side_effect=fail),
            patch.object(timings, "remember_load") as remember,
        ):
            with self.assertRaisesRegex(RuntimeError, "narration took too long"):
                speech._synthesize_espeak("A test.", output)
        self.assertEqual(output.read_bytes(), b"previous")
        self.assertEqual(list(output.parent.iterdir()), [output])
        remember.assert_not_called()

    def test_cpu_voice_publishes_audio_and_cleans_prompt_and_transcript(self):
        (self.root / "python").mkdir()
        (self.root / "python" / "python.exe").touch()
        model = self.root / "model.safetensors"
        model.touch()
        script = self.root / "vox.py"
        script.touch()
        sample = self.root / "sample.wav"
        sample.touch()
        output = self.root / "scene" / "voice.wav"
        choice = SimpleNamespace(id="vox", engine="voxcpm2", paths=(model,))

        def render(args, **kwargs):
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            transcript = Path(args[args.index("--prompt-text") + 1])
            self.assertEqual(transcript.read_text(encoding="utf-8"), "Words.")
            partial = Path(args[args.index("--output") + 1])
            music.write_wav(partial, array.array("h", [500] * 800), 1, 800)
            return subprocess.CompletedProcess(args, 0)

        with (
            patch.object(runtime_models, "active", return_value=choice),
            patch.object(speech, "vox_script", return_value=script),
            patch.object(proc, "run", side_effect=render),
            patch.object(timings.ReadyWatch, "finish") as finish,
        ):
            speech._synthesize_vox("Voice.", output, "cpu", sample, "Words.")
        finish.assert_called_once_with("voice", choice.id, "cpu")
        self.assertTrue(speech.audio_ready(output))
        self.assertEqual(list(output.parent.iterdir()), [output])

    def test_failed_music_take_does_not_replace_a_good_loop(self):
        output = self.root / "music.wav"
        output.write_bytes(b"previous")

        def silent(caption, raw, bpm, *, reference):
            music.write_wav(raw, array.array("h", [0] * 800), 1, 800)

        with patch.object(music, "generate_take", side_effect=silent):
            with self.assertRaisesRegex(RuntimeError, "silent"):
                music.prepare_cue({"scenes": [{"music": "break"}]}, 0, output)
        self.assertEqual(output.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [output])
