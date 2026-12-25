import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from neuralcomic import music_setup, python_setup
from neuralcomic.models import DownloadCancelled
from neuralcomic.setup_tools import _archive_ok


class PythonSetupTests(unittest.TestCase):
    def setUp(self):
        self.vendor = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_header_checks_never_materialize_a_whole_download(self):
        def fetch(url, dest, on_progress):
            dest.write_bytes(b"PK" + b"x" * 32)

        archive = self.vendor / "torch.zip"
        setup = python_setup.PythonSetup(self.vendor / "python", "Voice tool", fetch=fetch)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
            setup.download("test", archive)
            self.assertTrue(_archive_ok(archive))
            self.assertTrue(python_setup.zip_ok(archive))

    def test_music_install_uses_its_plan_and_retries_an_incomplete_install(self):
        root = self.vendor / "music-python"
        expected = music_setup.pending_program_files(self.vendor)
        downloads = []
        imports = []

        def fetch(url, dest, on_progress):
            downloads.append((url, dest))
            if dest.suffix == ".zip":
                with zipfile.ZipFile(dest, "w") as archive:
                    archive.writestr("python.exe", b"python")
                    archive.writestr("python312._pth", "python312.zip\n.\n#import site\n")
            else:
                dest.write_bytes(b"x" * 100_000)

        def command(args):
            self.assertEqual(Path(args[0]), root / "python.exe")
            if "--no-build-isolation" in args:
                marker = root / "Lib/site-packages/acestep/__init__.py"
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
            if args[-1] == "import acestep.handler":
                imports.append(args[-1])
                if len(imports) == 1:
                    raise RuntimeError("incomplete install")

        with self.assertRaisesRegex(RuntimeError, "incomplete install"):
            music_setup.install_runtime(self.vendor, fetch=fetch, command=command)
        self.assertFalse(music_setup.tool_ready(self.vendor))
        self.assertEqual(music_setup.pending_program_files(self.vendor), [])
        music_setup.install_runtime(self.vendor, fetch=fetch, command=command)
        self.assertEqual(downloads, expected)
        self.assertTrue(music_setup.tool_ready(self.vendor))
        self.assertEqual(len(imports), 2)

    def test_cancellation_stops_before_install_or_download(self):
        with self.assertRaises(DownloadCancelled):
            music_setup.install_runtime(self.vendor, should_stop=lambda: True)
        self.assertEqual(list(self.vendor.iterdir()), [])
