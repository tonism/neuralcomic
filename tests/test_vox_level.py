import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np


def _load():
    path = Path(__file__).resolve().parents[1] / "tools" / "vox_run.py"
    spec = importlib.util.spec_from_file_location("vox_run_level", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tone(rate: int, seconds: float, freq: float, peak_db: float) -> np.ndarray:
    count = int(rate * seconds)
    time = np.arange(count, dtype=np.float64) / rate
    peak = 10 ** (peak_db / 20)
    return (peak * np.sin(2 * math.pi * freq * time)).astype(np.float32)


def _rms_db(samples) -> float:
    level = float(np.sqrt(np.mean(np.square(np.asarray(samples, dtype=np.float64)))))
    return 20 * math.log10(max(level, 1e-12))


class VoxLevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vox = _load()

    def test_quiet_speech_rises_toward_the_sample(self):
        rate = 48000
        source = _tone(rate, 1.0, 200, -30)
        settled = self.vox.settle(source, rate)
        before = _rms_db(source)
        after = _rms_db(settled)
        self.assertGreater(after, before + 6)
        self.assertAlmostEqual(after, -24, delta=1.5)

    def test_a_sharp_burst_drops_against_the_voice(self):
        rate = 48000
        voice = _tone(rate, 1.0, 200, -30)
        burst = _tone(rate, 1.0, 7000, -8)
        start = int(rate * 0.45)
        stop = int(rate * 0.55)
        mixed = voice.copy()
        mixed[start:stop] += burst[start:stop]
        settled = self.vox.settle(mixed, rate)
        voice_at = slice(int(rate * 0.15), int(rate * 0.30))
        before = np.max(np.abs(mixed[start:stop])) / np.max(np.abs(mixed[voice_at]))
        after = np.max(np.abs(settled[start:stop])) / np.max(np.abs(settled[voice_at]))
        drop = 20 * math.log10(before / after)
        self.assertGreater(drop, 4)

    def test_silence_stays_down(self):
        rate = 48000
        quiet = (_tone(rate, 0.5, 200, -70) * 0).astype(np.float32)
        noise = _tone(rate, 0.5, 200, -70)
        self.assertLess(float(np.max(np.abs(self.vox.settle(quiet, rate)))), 1e-4)
        held = self.vox.settle(noise, rate)
        self.assertLess(abs(_rms_db(held) - _rms_db(noise)), 1)

    def test_a_second_pass_does_not_keep_boosting(self):
        rate = 48000
        source = _tone(rate, 1.0, 200, -30)
        once = self.vox.settle(source, rate)
        twice = self.vox.settle(once, rate)
        self.assertLess(abs(_rms_db(twice) - _rms_db(once)), 1)


if __name__ == "__main__":
    unittest.main()
