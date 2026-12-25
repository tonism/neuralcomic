import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from neuralcomic import config
from neuralcomic.setup_tools import Installer, _Progress, install_supertonic, install_zip, tools_ready, voice_needed


def _zip(path: Path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)


def _tar(path: Path, files: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:bz2") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class ToolReadyTests(unittest.TestCase):
    def test_a_fresh_folder_needs_the_tools(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(tools_ready(Path(folder)))

    def test_the_page_tool_has_to_be_the_pinned_build(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            self._plant(vendor)
            self.assertTrue(tools_ready(vendor))
            (vendor / "sd" / "build.txt").write_text("older", encoding="ascii")
            self.assertFalse(tools_ready(vendor))

    def test_a_story_tool_without_a_note_is_not_finished(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            self._plant(vendor)
            note = vendor / "llama" / "build.txt"
            note.unlink()
            self.assertFalse(tools_ready(vendor))
            self.assertFalse(note.is_file())

    def _plant(self, vendor: Path) -> None:
        for relative in (
            "llama/llama-server.exe",
            "sd/sd-cli.exe",
        ):
            path = vendor / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ok")
        (vendor / "sd" / "build.txt").write_text("master-1017-be48649", encoding="ascii")
        (vendor / "llama" / "build.txt").write_text("b13171", encoding="ascii")


class InstallTests(unittest.TestCase):
    def test_a_zip_keeps_the_tool_next_to_its_libraries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            packed = root / "tool.zip"
            _zip(packed, {"bin/sd-cli.exe": b"cli", "bin/one.dll": b"dll", "other/skip.txt": b"no"})
            install_zip(packed, root / "sd")
            self.assertEqual((root / "sd" / "sd-cli.exe").read_bytes(), b"cli")
            self.assertEqual((root / "sd" / "one.dll").read_bytes(), b"dll")
            self.assertFalse((root / "sd" / "skip.txt").exists())

    def test_supertonic_is_copied_from_the_folder_that_holds_the_voice(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root / "stage" / "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
            stage.mkdir(parents=True)
            (stage / "duration_predictor.int8.onnx").write_bytes(b"dur")
            (stage / "text_encoder.int8.onnx").write_bytes(b"text")
            (stage / "vector_estimator.int8.onnx").write_bytes(b"vec")
            (stage / "vocoder.int8.onnx").write_bytes(b"voc")
            (stage / "tts.json").write_bytes(b"json")
            (stage / "unicode_indexer.bin").write_bytes(b"idx")
            (stage / "voice.bin").write_bytes(b"voice")
            (stage / "README.md").write_bytes(b"skip")
            install_supertonic(root / "stage", root / "supertonic")
            self.assertEqual((root / "supertonic" / "voice.bin").read_bytes(), b"voice")
            self.assertEqual((root / "supertonic" / "text_encoder.int8.onnx").read_bytes(), b"text")
            self.assertFalse((root / "supertonic" / "README.md").exists())

    def test_preparing_installs_the_story_and_the_page_and_leaves_the_voices(self):
        with tempfile.TemporaryDirectory() as folder:
            calls = []
            fractions = []

            def fetch(url, dest, on_progress=None):
                calls.append(dest.name)
                if on_progress:
                    on_progress(1, 4)
                    snap = installer.status()
                    fractions.append(snap["received"] / snap["total"])
                    on_progress(4, 4)
                    snap = installer.status()
                    fractions.append(snap["received"] / snap["total"])
                if dest.name.startswith("cudart-llama"):
                    _zip(dest, {"cuda/cudart64_12.dll": b"rt"})
                elif dest.name.startswith("llama-"):
                    _zip(dest, {"bin/llama-server.exe": b"llama", "bin/llama.dll": b"dll"})
                elif dest.name.startswith("cudart-sd"):
                    _zip(dest, {"cuda/cublas64_12.dll": b"blas"})
                elif dest.name.startswith("sd-"):
                    _zip(dest, {"bin/sd-cli.exe": b"sd"})
                else:
                    raise AssertionError(dest.name)

            installer = Installer(Path(folder), fetch=fetch)
            vendor = Path(folder) / "vendor"
            partial = vendor / "downloads" / "voice.whl.part"
            partial.parent.mkdir(parents=True)
            partial.write_bytes(b"resume")
            installer._run()
            self.assertEqual(partial.read_bytes(), b"resume")
            self.assertEqual(list(partial.parent.iterdir()), [partial])
            self.assertTrue(tools_ready(vendor))
            self.assertTrue(voice_needed("supertonic", vendor))
            self.assertTrue(voice_needed("espeak", vendor))
            self.assertEqual(len(calls), 4)
            self.assertEqual(fractions, sorted(fractions))
            self.assertLess(fractions[0], 1 / 4)
            self.assertEqual(fractions[-1], 1)
            installer._install()
            self.assertEqual(len(calls), 4)
            self.assertTrue(installer.status()["done"])
            self.assertFalse(installer.status()["needed"])

    def test_a_pin_in_tools_json_is_the_download(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pins = json.loads(config._bundled("tools.json").read_text(encoding="utf-8"))
            pins["llama"][0] = "https://example.test/llama-b12125.zip"
            (root / "tools.json").write_text(json.dumps(pins), encoding="utf-8")
            seen = []

            def fetch(url, dest, on_progress=None):
                seen.append(url)
                raise RuntimeError("download stopped early")

            installer = Installer(root, fetch=fetch)
            installer._run()
            self.assertEqual(seen, ["https://example.test/llama-b12125.zip"])
            self.assertTrue(installer.status()["error"].startswith("The download stopped"))

    def test_an_older_official_llama_pin_is_brought_forward(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "tools.json"
            pins = json.loads(config._bundled("tools.json").read_text(encoding="utf-8"))
            pins["llama"] = [
                "https://github.com/ggml-org/llama.cpp/releases/download/b12125/llama-b12125-bin-win-cuda-12.4-x64.zip",
                "https://github.com/ggml-org/llama.cpp/releases/download/b12125/cudart-llama-bin-win-cuda-12.4-x64.zip",
            ]
            pins["music"]["package"] = "https://example.test/mine.tar.gz"
            dest.write_text(json.dumps(pins), encoding="utf-8")
            config.bring_llama_forward(dest)
            updated = json.loads(dest.read_text(encoding="utf-8"))
            shipped = json.loads(config._bundled("tools.json").read_text(encoding="utf-8"))
            self.assertEqual(updated["llama"], shipped["llama"])
            self.assertEqual(updated["music"]["package"], "https://example.test/mine.tar.gz")

    def test_a_custom_or_newer_llama_link_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "tools.json"
            pins = json.loads(config._bundled("tools.json").read_text(encoding="utf-8"))
            custom = "https://example.test/llama-b12125.zip"
            pins["llama"] = [custom, pins["llama"][1]]
            dest.write_text(json.dumps(pins), encoding="utf-8")
            config.bring_llama_forward(dest)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["llama"][0], custom)
            newer = [
                "https://github.com/ggml-org/llama.cpp/releases/download/b99999/llama-b99999-bin-win-cuda-12.4-x64.zip",
                "https://github.com/ggml-org/llama.cpp/releases/download/b99999/cudart-llama-bin-win-cuda-12.4-x64.zip",
            ]
            pins["llama"] = newer
            dest.write_text(json.dumps(pins), encoding="utf-8")
            config.bring_llama_forward(dest)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["llama"], newer)
            broken = "{not json"
            dest.write_text(broken, encoding="utf-8")
            config.bring_llama_forward(dest)
            self.assertEqual(dest.read_text(encoding="utf-8"), broken)

    def test_the_shipped_llama_pin_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "tools.json"
            text = config._bundled("tools.json").read_text(encoding="utf-8")
            dest.write_text(text, encoding="utf-8")
            config.bring_llama_forward(dest)
            self.assertEqual(dest.read_text(encoding="utf-8"), text)

    def test_an_edited_tools_file_is_left_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "tools.json"
            dest.write_text('{"llama": {"stamp": "mine"}}\n', encoding="utf-8")
            config.write_if_missing(dest, config._bundled("tools.json"))
            self.assertIn('"mine"', dest.read_text(encoding="utf-8"))

    def test_a_new_story_tool_replaces_the_old_libraries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "vendor" / "llama"
            old.mkdir(parents=True)
            (old / "llama-server.exe").write_bytes(b"old-server")
            (old / "ggml-old.dll").write_bytes(b"old-dll")
            (old / "build.txt").write_text("b12125", encoding="ascii")

            def fetch(url, dest, on_progress=None):
                if dest.name.startswith("cudart-llama"):
                    _zip(dest, {"cuda/cudart64_12.dll": b"rt"})
                elif "llama" in dest.name:
                    _zip(dest, {"bin/llama-server.exe": b"new-server", "bin/llama.dll": b"new-dll"})
                elif dest.name.startswith("cudart-sd"):
                    _zip(dest, {"cuda/cublas64_12.dll": b"blas"})
                else:
                    _zip(dest, {"bin/sd-cli.exe": b"sd"})

            Installer(root, fetch=fetch)._install()
            self.assertEqual((old / "llama-server.exe").read_bytes(), b"new-server")
            self.assertFalse((old / "ggml-old.dll").exists())
            self.assertEqual((old / "llama.dll").read_bytes(), b"new-dll")
            self.assertIn("b13171", (old / "build.txt").read_text(encoding="utf-8"))

    def test_a_stopped_download_stays_on_the_preparing_screen(self):
        with tempfile.TemporaryDirectory() as folder:

            def fetch(url, dest, on_progress=None):
                raise RuntimeError("download stopped early (1 of 9 bytes)")

            installer = Installer(Path(folder), fetch=fetch)
            installer._run()
            status = installer.status()
            self.assertTrue(status["needed"])
            self.assertFalse(status["running"])
            self.assertEqual(status["error"], "The download stopped. Try again.")

    def test_known_archive_sizes_share_one_bar(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)

            def measure(url):
                return 100 if url.endswith("cuda.zip") else 300

            installer = Installer(root, fetch=lambda *args, **kwargs: None, measure=measure)
            plan = [
                {"label": "Story tools", "url": "https://example/cuda.zip", "dest": root / "cuda.zip"},
                {"label": "Art tools", "url": "https://example/page.zip", "dest": root / "page.zip"},
            ]
            bar = _Progress(installer, plan)
            bar.start()
            self.assertEqual(installer.status()["received"], 0)
            self.assertEqual(installer.status()["total"], 400)
            bar.on_file(100, 100)
            bar.finish()
            bar.label("Art tools")
            self.assertEqual(installer.status()["received"], 100)
            bar.on_file(50, 300)
            self.assertEqual(installer.status()["received"], 150)
            self.assertEqual(installer.status()["total"], 400)


if __name__ == "__main__":
    unittest.main()
