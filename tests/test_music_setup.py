import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from neuralcomic import config, runtime_models
from neuralcomic.music_setup import tool_ready, wheel_url


class MusicToolTests(unittest.TestCase):
    def test_a_program_already_on_disk_counts_as_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "music-python" / "Lib" / "site-packages" / "acestep" / "__init__.py"
            marker.parent.mkdir(parents=True)
            marker.write_text("", encoding="utf-8")
            self.assertTrue(tool_ready(root))
            (root / "music-python" / "music-tool.txt").write_text("other build\n", encoding="utf-8")
            self.assertFalse(tool_ready(root))

    def test_the_full_model_installs_its_program_before_the_weights(self):
        option = SimpleNamespace(engine="acestep", role="music", id="ace-step", name="ACE-Step 1.5")
        order = []
        with (
            patch("neuralcomic.music_setup.tool_ready", return_value=False),
            patch("neuralcomic.music_setup.install_runtime", side_effect=lambda *args, **kwargs: order.append("tool")),
            patch.object(
                config.library, "download_model_files", side_effect=lambda *args, **kwargs: order.append("weights")
            ),
        ):
            runtime_models.run_model_download(option)
        self.assertEqual(order, ["tool", "weights"])

    def test_q4_fetches_its_runner_before_the_weights(self):
        option = SimpleNamespace(engine="acestep", role="music", id="ace-step-q4", name="ACE-Step 1.5 Q4")
        order = []
        with (
            patch("neuralcomic.engines.music.ace_cpp_ready", return_value=False),
            patch(
                "neuralcomic.engines.music.ensure_ace_cpp", side_effect=lambda *args, **kwargs: order.append("runner")
            ),
            patch.object(
                config.library, "download_model_files", side_effect=lambda *args, **kwargs: order.append("weights")
            ),
        ):
            runtime_models.run_model_download(option)
        self.assertEqual(order, ["runner", "weights"])

    def test_a_ready_program_is_not_installed_again(self):
        option = SimpleNamespace(engine="acestep", role="music", id="ace-step-xl", name="ACE-Step 1.5 XL")
        order = []
        with (
            patch("neuralcomic.music_setup.tool_ready", return_value=True),
            patch("neuralcomic.music_setup.install_runtime", side_effect=lambda *args, **kwargs: order.append("tool")),
            patch.object(
                config.library, "download_model_files", side_effect=lambda *args, **kwargs: order.append("weights")
            ),
        ):
            runtime_models.run_model_download(option)
        self.assertEqual(order, ["weights"])

    def test_the_torch_wheel_address_matches_the_pin(self):
        url = wheel_url("https://download.pytorch.org/whl/cu128", "torch==2.11.0+cu128")
        self.assertEqual(
            url,
            "https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl",
        )

    def test_tools_json_names_the_music_program(self):
        pins = config.load_tools()
        self.assertTrue(pins["music"]["package"].startswith("https://github.com/ace-step/ACE-Step-1.5/archive/"))
        self.assertTrue(pins["music"]["package"].endswith(".tar.gz"))
        self.assertTrue(pins["music"]["runner"].startswith("https://"))
        self.assertIn("python", pins["music"])
        self.assertTrue(pins["music"]["torch"])
