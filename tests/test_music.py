import array
import tempfile
import unittest
import wave
from pathlib import Path

from unittest.mock import patch

from neuralcomic.engines.music import (
    _CPP_FILES,
    LOOP_BPM,
    ace_dit,
    ace_kind,
    bar_frames,
    game_bpm,
    gguf_request,
    music_program_ready,
    MUSIC_SAME_LIMIT,
    VARIATION_CUE,
    plan_take,
    read_wav,
    same_music_run,
    seam_loop,
    take_is_audible,
    underscore_caption,
    vary_held_music,
    write_wav,
)


def _ramp(frames: int, channels: int = 1) -> array.array:
    samples = array.array("h")
    for frame in range(frames):
        value = (frame % 20001) - 10000
        for _channel in range(channels):
            samples.append(value)
    return samples


class MusicPlanTests(unittest.TestCase):
    def test_the_larger_music_model_uses_the_same_program(self):
        self.assertEqual(ace_dit("ace-step"), "acestep-v15-turbo")
        self.assertEqual(ace_dit("ace-step-xl"), "acestep-v15-xl-turbo")
        self.assertEqual(ace_kind("ace-step-q4"), "gguf")
        self.assertEqual(ace_kind("ace-step"), "safetensors")
        body = gguf_request("muted brass", 24, 90, 7)
        self.assertEqual(body["lyrics"], "[Instrumental]")
        self.assertEqual(body["audio_codes"], "")
        self.assertEqual(body["synth_model"], "acestep-v15-turbo-Q4_K_M.gguf")
        self.assertEqual(body["lm_model"], "acestep-5Hz-lm-0.6B-Q8_0.gguf")
        self.assertEqual(body["seed"], 7)
        self.assertTrue(music_program_ready("ace-step-q4"))

    def test_hold_copies_and_lean_covers_and_a_break_starts_over(self):
        self.assertEqual(plan_take("hold", True), "copy")
        self.assertEqual(plan_take("hold", False), "fresh")
        self.assertEqual(plan_take("lean", True), "cover")
        self.assertEqual(plan_take("lean", False), "fresh")
        self.assertEqual(plan_take("break", True), "fresh")

    def test_a_hold_moves_the_loop_into_the_new_scene_folder(self):
        from neuralcomic import config, session_store
        from neuralcomic.engines.music import keep_held_loop

        rate = 8000
        samples = array.array("h", [2000] * (rate * 2))
        with tempfile.TemporaryDirectory() as tmp:
            saves = Path(tmp)
            session_id = "ab" * 16
            previous = saves / session_id / "s0" / "music.wav"
            write_wav(previous, samples, 1, rate)
            session = {
                "id": session_id,
                "scenes": [
                    {"music": "break", "panels": [{"music": "s0/music.wav"}]},
                    {"music": "hold", "panels": [{}]},
                ],
            }
            with patch.object(config, "SAVES", saves):
                self.assertTrue(keep_held_loop(session, 1))
                moved = session_store.directory(session_id) / "s1" / "music.wav"
                self.assertTrue(moved.is_file())
                self.assertFalse(previous.exists())
                session["scenes"][1]["music"] = "lean"
                self.assertFalse(keep_held_loop(session, 1))

    def test_the_same_loop_varies_on_the_sixth_scene(self):
        fresh = {"music": "break"}
        held = {"music": "hold"}
        leaned = {"music": "lean"}
        self.assertEqual(same_music_run([]), 0)
        self.assertEqual(same_music_run([fresh]), 1)
        self.assertEqual(same_music_run([fresh, held, held, held]), 4)
        self.assertLess(same_music_run([fresh, held, held, held]), MUSIC_SAME_LIMIT)
        self.assertEqual(same_music_run([fresh, held, held, held, held]), MUSIC_SAME_LIMIT)
        self.assertEqual(same_music_run([fresh, held, leaned, held, held]), 3)

    def test_a_due_hold_becomes_a_lean_of_the_same_phrase(self):
        from unittest.mock import patch

        from neuralcomic.engines import music as music_engine

        scenes = [{"music": "break"}] + [{"music": "hold"}] * (MUSIC_SAME_LIMIT - 1)
        scenes.append({"music": "hold", "cue": "", "music_theme": "solo piano"})
        session = {"id": "story", "scenes": scenes}
        with patch.object(music_engine, "_previous_file", return_value=Path("loop.wav")):
            vary_held_music(session, len(scenes) - 1)
        self.assertEqual(scenes[-1]["music"], "lean")
        self.assertEqual(scenes[-1]["cue"], VARIATION_CUE)
        self.assertEqual(scenes[-1]["music_theme"], "")
        scenes[-1]["music"] = "hold"
        short = [{"music": "break"}, {"music": "hold"}, {"music": "hold", "cue": "keep"}]
        session["scenes"] = short
        with patch.object(music_engine, "_previous_file", return_value=Path("loop.wav")):
            vary_held_music(session, len(short) - 1)
        self.assertEqual(short[-1]["music"], "hold")
        self.assertEqual(short[-1]["cue"], "keep")

    def test_the_caption_stays_instrumental_and_keeps_the_games_tempo(self):
        line = underscore_caption("muted brass, slow", "sparser", bpm=72)
        self.assertIn("instrumental", line)
        self.assertIn("no vocals", line)
        self.assertIn("72 BPM", line)
        self.assertIn("muted brass", line)
        self.assertIn("sparser", line)
        carried = underscore_caption("muted brass, slow", "harder", bpm=72, continues=True)
        self.assertIn("same pulse", carried)
        self.assertIn("72 BPM", carried)
        self.assertIn("Keep the tempo", carried)
        self.assertEqual(game_bpm({"bible": {"music_bpm": 108}}), 108)
        self.assertEqual(game_bpm({"bible": {}}), LOOP_BPM)


class LoopTests(unittest.TestCase):
    def test_the_loop_join_continues_the_take(self):
        rate = 500
        bar = bar_frames(rate, LOOP_BPM)
        frames = bar * 8
        samples = _ramp(frames, 2)
        looped = seam_loop(samples, 2, rate, LOOP_BPM)
        self.assertLess(len(looped), len(samples))
        self.assertEqual(len(looped) % 2, 0)
        # The first frame is the take's sample just after the last frame.
        self.assertEqual(looped[0], looped[-2] + 1)
        self.assertEqual(looped[1], looped[-1] + 1)

    def test_the_overlap_is_a_bar(self):
        rate = 800
        bpm = 120
        bar = bar_frames(rate, bpm)
        looped = seam_loop(_ramp(bar * 14, 1), 1, rate, bpm)
        faded = bar * 8 - len(looped)
        self.assertGreater(faded, bar // 2)
        self.assertLessEqual(faded, bar)

    def test_a_written_loop_can_be_read_back(self):
        rate = 4000
        samples = _ramp(bar_frames(rate) * 4)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "take.wav"
            dest = Path(folder) / "loop.wav"
            write_wav(source, samples, 1, rate)
            from neuralcomic.engines.music import loop_wav

            loop_wav(source, dest)
            restored, channels, read_rate = read_wav(dest)
            self.assertEqual(channels, 1)
            self.assertEqual(read_rate, rate)
            self.assertGreater(len(restored), 0)
            with wave.open(str(dest), "rb") as handle:
                self.assertEqual(handle.getsampwidth(), 2)

    def test_a_silent_take_is_not_music(self):
        rate = 800
        with tempfile.TemporaryDirectory() as folder:
            silent = Path(folder) / "silent.wav"
            loud = Path(folder) / "loud.wav"
            write_wav(silent, array.array("h", [0] * rate * 2), 1, rate)
            click = array.array("h", [0] * rate * 2)
            click[rate] = 20000
            write_wav(Path(folder) / "click.wav", click, 1, rate)
            write_wav(loud, _ramp(rate * 2), 1, rate)
            self.assertFalse(take_is_audible(silent))
            self.assertFalse(take_is_audible(Path(folder) / "click.wav"))
            self.assertTrue(take_is_audible(loud))

    def test_the_runner_download_does_not_require_a_hash(self):
        from neuralcomic.engines.music import ensure_ace_cpp

        calls = []

        def fake_download(url, dest, on_progress=None, should_stop=None, sha256=""):
            calls.append(sha256)
            size = 50_000_000 if dest.name == "ggml-cuda.dll" else 20_000
            with dest.open("wb") as handle:
                handle.seek(size - 1)
                handle.write(b"x")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch("neuralcomic.engines.music.ace_cpp_dir", return_value=root),
                patch("neuralcomic.engines.music._cpp_base", return_value="https://example.com/runner/"),
                patch("neuralcomic.models.download_file", side_effect=fake_download),
            ):
                ensure_ace_cpp()
                self.assertEqual(calls, [""] * len(_CPP_FILES))
                ensure_ace_cpp()
                self.assertEqual(len(calls), len(_CPP_FILES))
