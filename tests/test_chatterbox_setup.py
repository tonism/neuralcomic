import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from neuralcomic import config, runtime_models
from neuralcomic.chatterbox_setup import GET_PIP_URL, RUNTIME_PINS, install_runtime, tool_ready, tool_stamp


def _embed_zip(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("python.exe", b"python")
        archive.writestr("python312._pth", "python312.zip\n.\n\n#import site\n")


class ToolReadyTests(unittest.TestCase):
    def test_a_missing_program_is_not_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(tool_ready(Path(folder)))

    def test_an_existing_program_without_a_stamp_is_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            self._plant(vendor)
            self.assertTrue(tool_ready(vendor))

    def test_a_stamp_has_to_match_the_pins(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            self._plant(vendor)
            stamp = vendor / "python" / "chatterbox-tool.txt"
            stamp.write_text("old\n", encoding="ascii")
            self.assertFalse(tool_ready(vendor))
            stamp.write_text(tool_stamp() + "\n", encoding="ascii")
            self.assertTrue(tool_ready(vendor))

    def _plant(self, vendor: Path) -> None:
        marker = vendor / "python" / "Lib" / "site-packages" / "chatterbox" / "tts_turbo.py"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b"voice")


class InstallTests(unittest.TestCase):
    def test_the_pinned_program_installs_before_it_is_left_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            calls = []
            fetches = []
            pip_on = {"ready": False}

            def fetch(url, dest, on_progress=None):
                fetches.append(url)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if str(url).endswith(".zip"):
                    _embed_zip(dest)
                else:
                    dest.write_text("print('pip')\n", encoding="utf-8")
                if on_progress:
                    on_progress(4, 4)

            voice = config.load_tools()["chatterbox"]

            def command(args):
                calls.append(list(args))
                if args[1:4] == ["-m", "pip", "--version"]:
                    if not pip_on["ready"]:
                        raise RuntimeError("The voice tool could not be installed. Try again.")
                    return
                if str(args[-1]).endswith("get-pip.py"):
                    pip_on["ready"] = True
                    return
                if voice["package"] in args:
                    marker = vendor / "python" / "Lib" / "site-packages" / "chatterbox" / "tts_turbo.py"
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_bytes(b"voice")

            progress = []
            install_runtime(vendor, fetch=fetch, command=command, on_progress=lambda *item: progress.append(item))
            self.assertEqual(fetches, [voice["python"], GET_PIP_URL])
            joined = [" ".join(args) for args in calls]
            self.assertIn(
                f"--index-url {voice['torch_index']} {voice['torch'][0]} {voice['torch'][1]}",
                joined[3],
            )
            self.assertNotIn("torch==2.6.0", joined[3])
            for pin in RUNTIME_PINS:
                self.assertIn(pin, joined[4])
            self.assertIn("--no-deps", joined[5])
            self.assertIn(voice["package"], joined[5])
            pth = (vendor / "python" / "python312._pth").read_text(encoding="ascii")
            self.assertEqual(pth, "python312.zip\n.\nLib\\site-packages\nimport site\n")
            self.assertEqual(
                (vendor / "python" / "chatterbox-tool.txt").read_text(encoding="ascii").strip(), tool_stamp()
            )
            self.assertTrue(any(label == "Installing voice tool" for label, _received, _total in progress))
            again = list(fetches)
            install_runtime(vendor, fetch=fetch, command=command, on_progress=lambda *item: progress.append(item))
            self.assertEqual(fetches, again)

    def test_a_web_page_is_not_unpacked(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)

            def fetch(url, dest, on_progress=None):
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"<html>nope</html>")

            with self.assertRaisesRegex(RuntimeError, "web page"):
                install_runtime(vendor, fetch=fetch, command=lambda args: None)

    def test_an_archive_path_cannot_escape_the_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            vendor = Path(folder)
            outside = Path(folder).parent / "escaped-voice.txt"

            def fetch(url, dest, on_progress=None):
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest, "w") as archive:
                    archive.writestr("../escaped-voice.txt", b"no")
                    archive.writestr("python.exe", b"python")

            with self.assertRaisesRegex(RuntimeError, "unpacked"):
                install_runtime(vendor, fetch=fetch, command=lambda args: None)
            self.assertFalse(outside.is_file())
            self.assertFalse((vendor / "escaped-voice.txt").is_file())


class DownloadOrderTests(unittest.TestCase):
    def test_a_missing_tool_is_installed_before_the_weights(self):
        option = SimpleNamespace(engine="chatterbox", role="voice", id="chatterbox", name="Chatterbox Turbo")
        order = []
        with (
            patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=False),
            patch(
                "neuralcomic.chatterbox_setup.install_runtime", side_effect=lambda *args, **kwargs: order.append("tool")
            ),
            patch.object(
                config.library, "download_model_files", side_effect=lambda *args, **kwargs: order.append("weights")
            ),
        ):
            runtime_models.run_model_download(option)
        self.assertEqual(order, ["tool", "weights"])

    def test_a_ready_tool_leaves_the_weights_to_download_alone(self):
        option = SimpleNamespace(engine="chatterbox", role="voice", id="chatterbox", name="Chatterbox Turbo")
        order = []
        with (
            patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=True),
            patch(
                "neuralcomic.chatterbox_setup.install_runtime", side_effect=lambda *args, **kwargs: order.append("tool")
            ),
            patch.object(
                config.library, "download_model_files", side_effect=lambda *args, **kwargs: order.append("weights")
            ),
        ):
            runtime_models.run_model_download(option)
        self.assertEqual(order, ["weights"])

    def test_weights_already_on_disk_still_install_a_missing_tool(self):
        option = SimpleNamespace(
            engine="chatterbox",
            present=True,
            downloadable=False,
            absent_reason=lambda: "There is no download for this model.",
        )
        with patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=False):
            self.assertIsNone(runtime_models._reject_download(option))
        with patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=True):
            self.assertEqual(runtime_models._reject_download(option), "Already on this PC.")
        other = SimpleNamespace(
            engine="kokoro",
            present=False,
            downloadable=False,
            absent_reason=lambda: "There is no download for this model.",
        )
        self.assertEqual(
            runtime_models._reject_download(other),
            "There is no download for this model.",
        )

    def test_a_failed_tool_install_can_be_tried_again(self):
        option = SimpleNamespace(engine="chatterbox", role="voice", id="chatterbox", name="Chatterbox Turbo")

        def boom(*_args, **_kwargs):
            raise RuntimeError("The voice tool could not be installed. Try again.")

        config.library._set(downloading=True, error=False, message="", received=0, total=0)
        try:
            with (
                patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=False),
                patch("neuralcomic.chatterbox_setup.install_runtime", side_effect=boom),
                patch.object(config.library, "download_model_files", side_effect=AssertionError("weights")),
            ):
                runtime_models.run_model_download(option)
            status = config.library.status()
            self.assertFalse(status["downloading"])
            self.assertTrue(status["error"])
            self.assertEqual(status["message"], "The voice tool could not be installed. Try again.")
        finally:
            config.library._set(downloading=False, error=False, message="", received=0, total=0)


if __name__ == "__main__":
    unittest.main()
