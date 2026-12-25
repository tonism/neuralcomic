import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from neuralcomic import config, runtime_models
from neuralcomic.models import (
    CatalogModel,
    ModelFile,
    ModelLibrary,
    download_file,
    huggingface_url,
    seat_id,
    weight_ready,
)


def _library(root: Path, text: str) -> ModelLibrary:
    template = root / "template.json"
    template.write_text(text, encoding="utf-8")
    library = ModelLibrary(root, template)
    library.ensure_file()
    return library


_SAMPLE = """
{
  "text": [
    {
      "id": "story",
      "name": "Story",
      "quant": "Q4",
      "bytes": 4,
      "path": "models/story.gguf",
      "repo": "owner/Story-GGUF",
      "filename": "story.gguf",
      "revision": "main"
    }
  ],
  "image": [
    {
      "id": "page",
      "name": "Page",
      "quant": "Q8",
      "steps": 4,
      "bytes": 16,
      "part": [
        {"path": "models/image.gguf", "bytes": 4},
        {"path": "models/vae.safetensors", "bytes": 8},
        {"path": "models/encoder.gguf", "bytes": 4}
      ]
    }
  ],
  "voice": [
    {
      "id": "kokoro",
      "name": "Kokoro",
      "quant": "int8",
      "engine": "kokoro",
      "cpu_only": true,
      "folder": true,
      "path": "voices/kokoro"
    }
  ]
}
"""


class ModelConfigTests(unittest.TestCase):
    def test_shipped_defaults_keep_the_baked_in_filenames(self):
        self.assertEqual(config.llm_model().name, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
        self.assertEqual(config.diffusion_model().name, "z_image_turbo-Q4_K.gguf")
        self.assertEqual(config.vae_model().name, "ae.safetensors")
        self.assertEqual(config.image_llm_model().name, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
        self.assertEqual(config.library.path("voice").name, "supertonic")
        titles = {item.id: item.title for item in config.library.catalog()}
        self.assertEqual(titles["qwen4-35b"], "Qwen4 35B A3B GSQ RCO IQ2_S")
        self.assertEqual(titles["z-image-turbo"], "Z-Image Turbo Q4_K")
        self.assertEqual(titles["supertonic"], "Supertonic 3")
        self.assertEqual(titles["chatterbox"], "Chatterbox Turbo")
        self.assertEqual(titles["voxcpm2"], "VoxCPM2")
        self.assertEqual(titles["espeak"], "eSpeak NG")
        espeak = next(item for item in config.library.catalog() if item.id == "espeak")
        self.assertFalse(espeak.builtin)
        self.assertTrue(espeak.cpu_only)
        self.assertEqual(espeak.engine, "espeak")
        if espeak.present:
            self.assertGreater(espeak.weight, 1_000_000)
        story = next(item for item in config.library.catalog() if item.id == "qwen4-35b")
        smaller = next(item for item in config.library.catalog() if item.id == "granite-4.1-3b")
        if story.paths[0].is_file():
            self.assertTrue(story.moe)
        if smaller.paths[0].is_file():
            self.assertFalse(smaller.moe)
        skipped = [item for item in config.library.catalog() if item.id == "none"]
        self.assertEqual([item.role for item in skipped], ["image", "voice", "music"])
        self.assertTrue(all(item.engine == "none" and item.present for item in skipped))
        chatterbox = next(item for item in config.library.catalog() if item.id == "chatterbox")
        names = [path.name for path in chatterbox.paths]
        self.assertIn("t3_turbo_v1.safetensors", names)
        self.assertIn("conds.pt", names)
        self.assertNotIn("s3gen.safetensors", names)
        self.assertTrue(all(item.repo and item.filename for item in chatterbox.files))
        if chatterbox.present or chatterbox.weight:
            self.assertGreater(chatterbox.weight, 2_000_000_000)
        ids = [item.id for item in config.library.catalog()]
        self.assertEqual(
            ids,
            [
                "granite-4.1-3b",
                "mistral-7b-v0.3",
                "qwen35-9b",
                "qwen4-35b",
                "anima-aio",
                "anima-turbo",
                "z-image-turbo",
                "qwen-image-2.1-turbo",
                "none",
                "espeak",
                "supertonic",
                "chatterbox",
                "voxcpm2",
                "none",
                "ace-step-q4",
                "ace-step",
                "ace-step-xl",
                "none",
            ],
        )
        tags = {item.id: item.tag for item in config.library.catalog()}
        self.assertEqual(tags["granite-4.1-3b"], "Fast, one plain continuous scene")
        self.assertEqual(tags["mistral-7b-v0.3"], "Plain scenes in a continuous world")
        self.assertEqual(tags["qwen35-9b"], "Slow, populated scenes in a solid world")
        self.assertEqual(tags["qwen4-35b"], "Quick, tight scenes in a kept world")
        self.assertEqual(story.draft, 2)
        self.assertEqual(story.paths[1].name, "Qwen4-35B-A3B-ngram-Q8_0.gguf")
        self.assertFalse(story.files[1].resident)
        self.assertTrue(all(item.draft == 0 for item in config.library.catalog() if item.id != "qwen4-35b"))
        self.assertEqual(tags["anima-aio"], "Fast, simple repeated panels")
        floor = next(item for item in config.library.catalog() if item.id == "anima-aio")
        self.assertEqual(floor.title, "Anima AIO")
        self.assertEqual(floor.steps, 8)
        self.assertEqual(floor.cfg, 1)
        self.assertFalse(floor.carries)
        self.assertEqual(floor.encoder, "packed")
        self.assertEqual(floor.sampler, "er_sde")
        self.assertEqual(floor.flags, ("--scheduler", "smoothstep"))
        self.assertEqual([path.name for path in floor.paths], ["Anima-base-v1.0-Turbo-AIO-Q4_K.gguf"])
        self.assertEqual(tags["anima-turbo"], "Fast, drawn pages")
        anima = next(item for item in config.library.catalog() if item.id == "anima-turbo")
        self.assertEqual(anima.title, "Anima Turbo v1.0 Q4_K_M")
        self.assertEqual(anima.steps, 8)
        self.assertEqual(anima.cfg, 1)
        self.assertFalse(anima.carries)
        self.assertEqual(anima.sampler, "euler")
        self.assertEqual(
            [path.name for path in anima.paths],
            [
                "anima-turbo-v1.0-Q4_K_M.gguf",
                "Qwen_Image-VAE.safetensors",
                "qwen_3_06b_base.safetensors",
            ],
        )
        self.assertEqual(tags["qwen-image-2.1-turbo"], "Slow, rich painted pages")
        turbo = next(item for item in config.library.catalog() if item.id == "z-image-turbo")
        self.assertEqual(turbo.title, "Z-Image Turbo Q4_K")
        self.assertEqual(turbo.steps, 8)
        self.assertEqual(turbo.cfg, 1)
        self.assertFalse(turbo.carries)
        self.assertEqual(
            [path.name for path in turbo.paths],
            [
                "z_image_turbo-Q4_K.gguf",
                "ae.safetensors",
                "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            ],
        )
        self.assertEqual(tags["z-image-turbo"], "Sharp, detailed pages")
        self.assertEqual(tags["supertonic"], "Fast, with the occasional wrong emphasis")
        self.assertEqual(tags["espeak"], "Instant, and robotic")
        self.assertEqual(tags["chatterbox"], "Slow, natural, and even")
        self.assertEqual(tags["voxcpm2"], "Very slow, follows the narration style")
        vox = next(item for item in config.library.catalog() if item.id == "voxcpm2")
        self.assertEqual(vox.title, "VoxCPM2")
        self.assertEqual(vox.engine, "voxcpm2")
        self.assertIn("model.safetensors", [path.name for path in vox.paths])
        self.assertTrue(all(path.parent.name == "VoxCPM2" for path in vox.paths))
        smaller = next(item for item in config.library.catalog() if item.id == "ace-step-q4")
        self.assertEqual(smaller.engine, "acestep")
        self.assertEqual(smaller.name, "ACE-Step 1.5 Q4")
        dit = next(item for item in smaller.files if item.filename.endswith("Q4_K_M.gguf"))
        self.assertEqual(dit.repo, "Serveurperso/ACE-Step-1.5-GGUF")
        self.assertEqual(dit.path.parent.name, "ace-step-q4")
        self.assertIn("vae-BF16.gguf", [item.filename for item in smaller.files])
        self.assertIn("acestep-5Hz-lm-0.6B-Q8_0.gguf", [item.filename for item in smaller.files])
        music = next(item for item in config.library.catalog() if item.id == "ace-step")
        self.assertEqual(music.role, "music")
        self.assertEqual(music.engine, "acestep")
        self.assertEqual(music.name, "ACE-Step 1.5")
        self.assertIn("acestep-v15-turbo/model.safetensors", [item.filename for item in music.files])
        self.assertFalse(music.cpu_only)
        larger = next(item for item in config.library.catalog() if item.id == "ace-step-xl")
        self.assertEqual(larger.engine, "acestep")
        self.assertEqual(larger.name, "ACE-Step 1.5 XL")
        shard = next(item for item in larger.files if item.filename.startswith("model-00001"))
        self.assertEqual(shard.repo, "ACE-Step/acestep-v15-xl-turbo")
        self.assertEqual(shard.path.parent.name, "acestep-v15-xl-turbo")
        shared = next(item for item in larger.files if item.filename == "vae/diffusion_pytorch_model.safetensors")
        self.assertEqual(shared.repo, "ACE-Step/Ace-Step1.5")
        self.assertEqual(shared.path.parent.name, "vae")
        qwen = next(item for item in config.library.catalog() if item.id == "qwen-image-2.1-turbo")
        self.assertEqual(qwen.title, "Qwen-Image 2.1 Turbo Q6_K")
        self.assertEqual(qwen.steps, 8)
        self.assertEqual(qwen.cfg, 1)
        self.assertFalse(qwen.carries)
        self.assertEqual(qwen.flags, ("--sigmas", "qwen-image-2.1-turbo"))
        self.assertEqual(
            [path.name for path in qwen.paths],
            [
                "qwen-image-2.1-turbo-Q6_K.gguf",
                "qwen_image_2.1_vae_bf16.safetensors",
                "Qwen3-VL-8B-Instruct-Q4_K_M.gguf",
            ],
        )

    def test_only_the_king_asks_the_server_to_draft(self):
        from neuralcomic.engines.llm import LlmEngine

        story = next(item for item in config.library.catalog() if item.id == "qwen4-35b")
        self.assertEqual(story.paths[0].name, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
        self.assertEqual(story.name, "Qwen4 35B A3B GSQ RCO IQ2_S")
        engine = LlmEngine()
        args = engine._base_args(
            Path("llama-server.exe"), story.paths[0], "--spec-type --ple", draft=story.draft, ple=story.paths[1]
        )
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "2")
        self.assertEqual(args[args.index("-np") + 1], "1")
        self.assertEqual(args[args.index("--ple") + 1], str(story.paths[1]))
        plain = engine._base_args(Path("llama-server.exe"), Path("m.gguf"), "--spec-type", draft=0)
        self.assertNotIn("--spec-type", plain)
        self.assertNotIn("-np", plain)
        self.assertFalse(story.ngram)
        cached = engine._base_args(Path("llama-server.exe"), Path("m.gguf"), "--spec-type", ngram=True)
        self.assertEqual(cached[cached.index("--spec-type") + 1], "ngram-cache")
        self.assertNotIn("-np", cached)
        by_id = {item.id: item for item in config.library.catalog()}
        self.assertTrue(by_id["granite-4.1-3b"].ngram)
        self.assertTrue(by_id["mistral-7b-v0.3"].ngram)
        self.assertFalse(by_id["qwen35-9b"].ngram)

    def test_story_models_share_the_scene_settings(self):
        stories = [item for item in config.library.catalog() if item.role == "text"]
        self.assertTrue(stories)
        self.assertTrue(all(item.temperature is None and item.remind is False for item in stories))
        granite = next(item for item in stories if item.id == "granite-4.1-3b")
        self.assertTrue(granite.ngram)
        self.assertEqual(granite.line, "This is the next moment, not the same one.")
        by_id = {item.id: item.line for item in stories}
        self.assertEqual(by_id["mistral-7b-v0.3"], "One thing was left behind.")
        self.assertEqual(by_id["qwen35-9b"], "Use the backstory. Change one fact. Keep the rest.")
        self.assertEqual(by_id["qwen4-35b"], "Use the backstory. Show the wear.")

    def test_the_loaded_story_model_swaps_its_sentence_before_the_turn(self):
        from neuralcomic import director, pipeline

        messages = director.opening_messages("a dock", {"music_bpm": 80})
        shorter = SimpleNamespace(temperature=None, remind=False, line="Use the backstory.")
        with patch.object(pipeline.runtime_models, "active", return_value=shorter):
            prepared, temperature = pipeline._prepared_scene(messages, temperature=0.9, theme="a dock")
        self.assertEqual(temperature, 0.9)
        self.assertIn("Use the backstory.", prepared[0]["content"])
        self.assertNotIn(director.LORE_SPEND, prepared[0]["content"])
        self.assertIn(director.LORE_SPEND, messages[0]["content"])
        self.assertNotIn("Use the backstory.", prepared[1]["content"])
        shared = SimpleNamespace(temperature=None, remind=False, line="")
        with patch.object(pipeline.runtime_models, "active", return_value=shared):
            kept, _temperature = pipeline._prepared_scene(messages, temperature=0.8, theme="a dock")
        self.assertIn(director.LORE_SPEND, kept[0]["content"])

    def test_models_sort_by_size(self):
        for role in ("text", "image", "voice", "music"):
            ordered = runtime_models.menu_order([item for item in config.library.catalog() if item.role == role])
            if role != "text":
                self.assertEqual(ordered[0].engine, "none")
            sized = [item for item in ordered if item.engine != "none" and (item.weight > 0 or item.builtin)]
            self.assertEqual(
                [item.weight for item in sized],
                sorted(item.weight for item in sized),
            )
            unsized = [item for item in ordered if item.engine != "none" and item.weight <= 0 and not item.builtin]
            self.assertEqual(ordered[-len(unsized) :] if unsized else [], unsized)

    def test_a_missing_download_uses_the_published_size(self):
        def model(model_id, sizes):
            files = [ModelFile(Path("missing") / name, "owner/repo", name, "main", "", size) for name, size in sizes]
            return CatalogModel(
                id=model_id,
                role="image",
                name=model_id,
                quant="",
                kind="image",
                files=files,
                expected=0,
                cpu_only=False,
                steps=4,
                engine="",
                exe=None,
                folder=False,
            )

        small = model("flux2", [("diffusion.gguf", 2_600_000_000), ("vae.safetensors", 300_000_000)])
        incomplete = model("flux3", [("diffusion.gguf", 3_900_000_000), ("encoder.gguf", 0)])
        self.assertEqual(small.weight, 2_900_000_000)
        self.assertEqual(incomplete.weight, 0)
        self.assertFalse(small.present)
        ordered = runtime_models.menu_order([incomplete, small])
        self.assertEqual([item.id for item in ordered], ["flux2", "flux3"])

    def test_a_sidecar_is_part_of_the_download_size(self):
        from neuralcomic import models

        files = [
            ModelFile(Path("missing") / "weights.safetensors", "owner/repo", "weights.safetensors", "main", "", 0),
            ModelFile(Path("missing") / "vocab.json", "owner/repo", "vocab.json", "main", "", 0),
        ]
        option = CatalogModel(
            id="chatter",
            role="voice",
            name="Chatterbox",
            quant="",
            kind="voice",
            files=files,
            expected=0,
            cpu_only=False,
            steps=0,
            engine="chatterbox",
            exe=None,
            folder=False,
        )
        self.assertTrue(models._needs_remote_size(files[1]))
        with patch(
            "neuralcomic.models.cached_remote_size",
            side_effect=lambda item: 100 if item.filename.endswith(".safetensors") else 0,
        ):
            self.assertEqual(option.weight, 0)
        with patch(
            "neuralcomic.models.cached_remote_size",
            side_effect=lambda item: 100 if item.filename.endswith(".safetensors") else 40,
        ):
            self.assertEqual(option.weight, 140)

        def head(url, **kwargs):
            class Response:
                headers = {"content-length": "40" if str(url).endswith("vocab.json") else "100"}

                def raise_for_status(self):
                    return None

            return Response()

        with (
            patch("neuralcomic.models.cached_remote_size", return_value=0),
            patch("neuralcomic.models._tree_sizes", side_effect=OSError("no list")),
            patch("neuralcomic.models.httpx.head", side_effect=head),
            patch("neuralcomic.models.remember_remote_size") as remember,
        ):
            models.prefetch_remote_sizes([option])
        remembered = {call.args[0].filename: call.args[1] for call in remember.call_args_list}
        self.assertEqual(remembered, {"weights.safetensors": 100, "vocab.json": 40})

    def test_huggingface_url_uses_repo_revision_and_filename(self):
        url = huggingface_url("Comfy-Org/Flux-2-Klein-4B", "abc123", "split_files/vae/flux2-vae.safetensors")
        self.assertEqual(
            url,
            "https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/resolve/abc123/split_files/vae/flux2-vae.safetensors",
        )
        with self.assertRaises(ValueError):
            huggingface_url("not a repo", "main", "file.gguf")
        with self.assertRaises(ValueError):
            huggingface_url("owner/name", "main", "../file.gguf")

    def test_a_local_file_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = _library(root, _SAMPLE)
            story = root / "models" / "story.gguf"
            story.parent.mkdir(parents=True)
            story.write_bytes(b"GGUF-local")
            seen = []

            def fake_download(url, dest, on_progress=None, client=None, sha256=""):
                seen.append(url)
                dest.write_bytes(b"GGUF-remote")

            original = __import__("neuralcomic.models", fromlist=["download_file"])
            previous = original.download_file
            original.download_file = fake_download
            try:
                library.download_entry(library.default("text"))
            finally:
                original.download_file = previous
            self.assertEqual(seen, [])
            self.assertEqual(story.read_bytes(), b"GGUF-local")
            self.assertTrue(library.ready("text"))

    def test_a_missing_file_is_downloaded_from_huggingface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = _library(root, _SAMPLE)
            seen = []

            def fake_download(url, dest, on_progress=None, client=None, sha256=""):
                seen.append(url)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"GGUF-remote")

            original = __import__("neuralcomic.models", fromlist=["download_file"])
            previous = original.download_file
            original.download_file = fake_download
            try:
                library.download_entry(library.default("text"))
            finally:
                original.download_file = previous
            self.assertEqual(seen, ["https://huggingface.co/owner/Story-GGUF/resolve/main/story.gguf"])
            self.assertEqual((root / "models" / "story.gguf").read_bytes(), b"GGUF-remote")

    def test_one_download_covers_every_missing_model_and_skips_one_already_here(self):
        catalog = """
        {
          "text": [
            {
              "id": "one", "name": "One", "bytes": 8,
              "path": "models/one.gguf", "repo": "owner/one", "filename": "one.gguf"
            },
            {
              "id": "two", "name": "Two", "bytes": 4,
              "path": "models/two.gguf", "repo": "owner/two", "filename": "two.gguf"
            }
          ]
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = _library(root, catalog)
            ready = root / "models" / "one.gguf"
            ready.parent.mkdir(parents=True)
            ready.write_bytes(b"GGUF-remote")
            seen = []
            totals = []

            def fake_download(url, dest, on_progress=None, client=None, sha256=""):
                seen.append(url)
                payload = b"GGUF-remote"
                if on_progress:
                    on_progress(4, len(payload))
                    on_progress(len(payload), len(payload))
                dest.write_bytes(payload)

            original = __import__("neuralcomic.models", fromlist=["download_file"])
            previous = original.download_file
            original.download_file = fake_download
            real_set = library._set

            def spy(**values):
                if "received" in values and "total" in values:
                    totals.append((values["received"], values["total"]))
                real_set(**values)

            library._set = spy
            try:
                entries = [item for item in library.catalog() if item.role == "text"]
                library.download_entries(entries)
            finally:
                original.download_file = previous
            self.assertEqual(seen, ["https://huggingface.co/owner/two/resolve/main/two.gguf"])
            self.assertEqual((root / "models" / "two.gguf").read_bytes(), b"GGUF-remote")
            self.assertGreaterEqual(totals[0][1], 4)
            received = [item[0] for item in totals]
            self.assertEqual(received, sorted(received))
            self.assertEqual(totals[0][1], 4)
            self.assertEqual(totals[-1], (len(b"GGUF-remote"), len(b"GGUF-remote")))
            self.assertFalse(library.status()["downloading"])

    def test_two_missing_models_share_one_byte_total(self):
        catalog = """
        {
          "text": [
            {
              "id": "one", "name": "One", "bytes": 8,
              "path": "models/one.gguf", "repo": "owner/one", "filename": "one.gguf"
            },
            {
              "id": "two", "name": "Two", "bytes": 4,
              "path": "models/two.gguf", "repo": "owner/two", "filename": "two.gguf"
            }
          ]
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = _library(root, catalog)
            totals = []
            original = __import__("neuralcomic.models", fromlist=["download_file"])
            previous = original.download_file

            def fake_download(url, dest, on_progress=None, client=None, sha256=""):
                payload = b"GGUF-remote"
                if on_progress:
                    on_progress(len(payload), len(payload))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)

            original.download_file = fake_download
            real_set = library._set

            def spy(**values):
                if "received" in values and "total" in values:
                    totals.append((values["received"], values["total"]))
                real_set(**values)

            library._set = spy
            try:
                entries = [item for item in library.catalog() if item.role == "text"]
                library.download_entries(entries)
            finally:
                original.download_file = previous
            self.assertEqual(totals[0], (0, 12))
            self.assertEqual([item[0] for item in totals], sorted(item[0] for item in totals))
            self.assertGreaterEqual(min(item[1] for item in totals), 12)
            self.assertEqual(totals[-1][0], 2 * len(b"GGUF-remote"))
            self.assertFalse(library.status()["downloading"])

    def test_a_batch_leaves_out_a_model_already_on_this_pc(self):
        present = SimpleNamespace(
            id="here",
            role="text",
            name="Here",
            engine="sd",
            present=True,
            downloadable=True,
        )
        missing = SimpleNamespace(
            id="away",
            role="image",
            name="Away",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )

        def by_id(role):
            if role == "text":
                return {"here": present}
            if role == "image":
                return {"away": missing}
            return {}

        class _Now(threading.Thread):
            def start(self):
                self.run()

        seen = []

        def capture(entry, on_progress, should_stop=None):
            seen.append(entry.id)
            config.library._set(downloading=False, error=False, message="")

        config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])
        runtime_models._fetch_order.clear()
        runtime_models._fetch_progress.clear()
        runtime_models._fetch_running = False
        try:
            with (
                patch("neuralcomic.runtime_models._by_id", side_effect=by_id),
                patch("neuralcomic.runtime_models.chatterbox_tool_ready", return_value=True),
                patch("neuralcomic.runtime_models._ensure_remote_sizes", return_value=True),
                patch("neuralcomic.runtime_models.threading.Thread", _Now),
                patch.object(config.library, "download_model_files", side_effect=capture),
            ):
                runtime_models.start_downloads([("text", "here"), ("image", "away")])
                self.assertEqual(seen, ["away"])
                runtime_models.start_downloads([("text", "here")])
                self.assertEqual(seen, ["away"])
        finally:
            runtime_models._fetch_order.clear()
            runtime_models._fetch_progress.clear()
            runtime_models._fetch_running = False
            config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])

    def test_a_second_download_waits_behind_the_first(self):
        first = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        seen = []

        def slow(entry, on_progress, should_stop=None):
            seen.append(entry.id)
            if entry.id == "one":
                first.set()
                self.assertTrue(release.wait(5))
            else:
                finished.set()

        one = SimpleNamespace(
            id="one",
            role="text",
            name="One",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )
        two = SimpleNamespace(
            id="two",
            role="image",
            name="Two",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )

        def by_id(role):
            if role == "text":
                return {"one": one}
            if role == "image":
                return {"two": two}
            return {}

        runtime_models._fetch_order.clear()
        runtime_models._fetch_progress.clear()
        runtime_models._fetch_running = False
        config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])
        try:
            with (
                patch("neuralcomic.runtime_models._by_id", side_effect=by_id),
                patch("neuralcomic.runtime_models._ensure_remote_sizes", return_value=True),
                patch.object(config.library, "download_model_files", side_effect=slow),
            ):
                runtime_models.start_downloads([("text", "one")])
                self.assertTrue(first.wait(3))
                runtime_models.start_downloads([("image", "two")])
                states = {job["model"]: job["state"] for job in config.library.status()["jobs"]}
                self.assertEqual(states, {"one": "active", "two": "waiting"})
                release.set()
                self.assertTrue(finished.wait(3))
                self.assertEqual(seen, ["one", "two"])
                quiet = threading.Event()
                for _ in range(40):
                    if not config.library.status()["downloading"]:
                        break
                    quiet.wait(0.05)
                self.assertFalse(config.library.status()["downloading"])
        finally:
            release.set()
            runtime_models._fetch_order.clear()
            runtime_models._fetch_progress.clear()
            runtime_models._fetch_cancel.clear()
            runtime_models._fetch_running = False
            config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])

    def test_a_failed_download_leaves_the_next_model_running(self):
        first = threading.Event()
        release = threading.Event()
        seen = []

        def slow(entry, on_progress, should_stop=None):
            seen.append(entry.id)
            if entry.id == "one":
                first.set()
                self.assertTrue(release.wait(5))
                raise RuntimeError("checksum mismatch for ace-lm.exe")
            return None

        one = SimpleNamespace(
            id="one",
            role="text",
            name="One",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )
        two = SimpleNamespace(
            id="two",
            role="image",
            name="Two",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )

        def by_id(role):
            if role == "text":
                return {"one": one}
            if role == "image":
                return {"two": two}
            return {}

        runtime_models._fetch_order.clear()
        runtime_models._fetch_progress.clear()
        runtime_models._fetch_cancel.clear()
        runtime_models._fetch_running = False
        config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])
        try:
            with (
                patch("neuralcomic.runtime_models._by_id", side_effect=by_id),
                patch("neuralcomic.runtime_models._ensure_remote_sizes", return_value=True),
                patch("neuralcomic.runtime_models.select") as chosen,
                patch.object(config.library, "download_model_files", side_effect=slow),
            ):
                runtime_models.start_downloads([("text", "one", "gpu"), ("image", "two", "hybrid")])
                self.assertTrue(first.wait(3))
                release.set()
                quiet = threading.Event()
                for _ in range(40):
                    status = config.library.status()
                    if not status["downloading"] and "two" in seen and chosen.called:
                        break
                    quiet.wait(0.05)
                self.assertEqual(seen, ["one", "two"])
                jobs = {job["model"]: job["state"] for job in config.library.status()["jobs"]}
                self.assertEqual(jobs.get("one"), "error")
                self.assertNotIn("two", jobs)
                self.assertTrue(config.library.status()["error"])
                self.assertIn("checksum mismatch", config.library.status()["message"])
                chosen.assert_called_once_with("image", "two", "hybrid")
        finally:
            release.set()
            runtime_models._fetch_order.clear()
            runtime_models._fetch_progress.clear()
            runtime_models._fetch_cancel.clear()
            runtime_models._fetch_running = False
            config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])

    def test_a_model_already_on_disk_is_selected_with_the_one_still_downloading(self):
        one = SimpleNamespace(
            id="one",
            role="image",
            name="One",
            engine="sd",
            present=True,
            downloadable=True,
            missing_files=lambda: [],
        )
        two = SimpleNamespace(
            id="two",
            role="music",
            name="Two",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )

        def by_id(role):
            if role == "image":
                return {"one": one}
            if role == "music":
                return {"two": two}
            return {}

        runtime_models._fetch_order.clear()
        runtime_models._fetch_progress.clear()
        runtime_models._fetch_cancel.clear()
        runtime_models._fetch_running = False
        config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])
        try:
            with (
                patch("neuralcomic.runtime_models._by_id", side_effect=by_id),
                patch("neuralcomic.runtime_models._ensure_remote_sizes", return_value=True),
                patch("neuralcomic.runtime_models.select") as chosen,
                patch.object(config.library, "download_model_files", return_value=None),
            ):
                runtime_models.start_downloads([("image", "one", "gpu"), ("music", "two", "cpu")])
                chosen.assert_any_call("image", "one", "gpu")
                quiet = threading.Event()
                for _ in range(40):
                    status = config.library.status()
                    if not status["downloading"] and any(
                        call.args == ("music", "two", "cpu") for call in chosen.call_args_list
                    ):
                        break
                    quiet.wait(0.05)
                self.assertIn(("music", "two", "cpu"), [call.args for call in chosen.call_args_list])
                self.assertFalse(config.library.status()["downloading"])
        finally:
            runtime_models._fetch_order.clear()
            runtime_models._fetch_progress.clear()
            runtime_models._fetch_cancel.clear()
            runtime_models._fetch_running = False
            config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])

    def test_cancelling_a_waiting_model_leaves_the_one_already_running(self):
        from neuralcomic.models import DownloadCancelled

        first = threading.Event()
        release = threading.Event()
        seen = []

        def slow(entry, on_progress, should_stop=None):
            seen.append(entry.id)
            if entry.id == "one":
                first.set()
                self.assertTrue(release.wait(5))
                if should_stop and should_stop():
                    raise DownloadCancelled()
            return None

        one = SimpleNamespace(
            id="one",
            role="text",
            name="One",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )
        two = SimpleNamespace(
            id="two",
            role="image",
            name="Two",
            engine="sd",
            present=False,
            downloadable=True,
            missing_files=lambda: [],
        )

        def by_id(role):
            if role == "text":
                return {"one": one}
            if role == "image":
                return {"two": two}
            return {}

        runtime_models._fetch_order.clear()
        runtime_models._fetch_progress.clear()
        runtime_models._fetch_cancel.clear()
        runtime_models._fetch_running = False
        config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])
        try:
            with (
                patch("neuralcomic.runtime_models._by_id", side_effect=by_id),
                patch("neuralcomic.runtime_models._ensure_remote_sizes", return_value=True),
                patch.object(config.library, "download_model_files", side_effect=slow),
            ):
                runtime_models.start_downloads([("text", "one")])
                self.assertTrue(first.wait(3))
                runtime_models.start_downloads([("image", "two")])
                runtime_models.cancel_download("image", "two")
                states = {job["model"]: job["state"] for job in config.library.status()["jobs"]}
                self.assertEqual(states, {"one": "active"})
                release.set()
                quiet = threading.Event()
                for _ in range(40):
                    if not config.library.status()["downloading"]:
                        break
                    quiet.wait(0.05)
                self.assertEqual(seen, ["one"])
                self.assertFalse(config.library.status()["downloading"])
        finally:
            release.set()
            runtime_models._fetch_order.clear()
            runtime_models._fetch_progress.clear()
            runtime_models._fetch_cancel.clear()
            runtime_models._fetch_running = False
            config.library._set(downloading=False, error=False, message="", received=0, total=0, models=[], jobs=[])

    def test_a_downloaded_file_can_be_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = _library(root, _SAMPLE)
            story = root / "models" / "story.gguf"
            story.parent.mkdir(parents=True)
            story.write_bytes(b"GGUF-local")
            partial = story.with_name(story.name + ".part")
            partial.write_bytes(b"partial")
            pieces = story.with_name(story.name + ".parts")
            pieces.mkdir()
            (pieces / "00000").write_bytes(b"partial")
            entry = library.default("text")
            self.assertTrue(entry.removable_files())
            library.delete_entry(entry)
            self.assertFalse(story.exists())
            self.assertFalse(partial.exists())
            self.assertFalse(pieces.exists())
            self.assertFalse(library.default("text").present)
            with self.assertRaises(ValueError):
                library.delete_entry(library.default("text"))

    def test_download_rejects_a_web_page_and_keeps_a_gguf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "model.gguf"
            bad = root / "page.gguf"

            def ok(request):
                body = b"GGUFmodel"
                return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

            def page(request):
                body = b"<html>missing</html>"
                return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

            with httpx.Client(transport=httpx.MockTransport(ok)) as client:
                download_file("https://huggingface.co/owner/name/resolve/main/model.gguf", good, client=client)
            self.assertTrue(weight_ready(good, minimum=4))

            with httpx.Client(transport=httpx.MockTransport(page)) as client:
                with self.assertRaises(RuntimeError):
                    download_file("https://huggingface.co/owner/name/resolve/main/page.gguf", bad, client=client)
            self.assertFalse(bad.exists())

    def test_download_checks_a_sha256_while_the_bytes_arrive(self):
        body = b"GGUFmodel"
        digest = hashlib.sha256(body).hexdigest()

        def ok(request):
            return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "model.gguf"
            bad = root / "other.gguf"
            with httpx.Client(transport=httpx.MockTransport(ok)) as client:
                download_file(
                    "https://huggingface.co/owner/name/resolve/main/model.gguf",
                    good,
                    client=client,
                    sha256=digest,
                )
            self.assertEqual(good.read_bytes(), body)
            with httpx.Client(transport=httpx.MockTransport(ok)) as client:
                with self.assertRaises(RuntimeError):
                    download_file(
                        "https://huggingface.co/owner/name/resolve/main/model.gguf",
                        bad,
                        client=client,
                        sha256="0" * 64,
                    )
            self.assertFalse(bad.exists())
            self.assertFalse(bad.with_name(bad.name + ".part").exists())

    def test_a_file_list_keeps_the_lfs_sha256(self):
        from neuralcomic import models

        oid = "ab" * 32
        body = [
            {
                "type": "file",
                "path": "model.gguf",
                "size": 10,
                "oid": "cd" * 20,
                "lfs": {"oid": oid, "size": 10},
                "xetHash": "ef" * 32,
            }
        ]

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return body

        with patch("neuralcomic.models.httpx.get", return_value=Response()):
            found = models._tree_sizes("owner/name", "rev")
        self.assertEqual(found["model.gguf"], (10, oid))

    def test_a_github_release_digest_is_used_and_other_links_are_not(self):
        from neuralcomic import models

        digest = "12" * 32
        payload = {"assets": [{"name": "tool.zip", "digest": f"sha256:{digest}"}]}

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        models._gh_digests.clear()
        with patch("neuralcomic.models.httpx.get", return_value=Response()):
            found = models._published_sha256("https://github.com/ggml-org/llama.cpp/releases/download/b12125/tool.zip")
        self.assertEqual(found, digest)
        self.assertEqual(models._published_sha256("https://example.com/tool.zip"), "")
        models._gh_digests.clear()

    def test_stopping_a_download_keeps_the_partial_file(self):
        from neuralcomic.models import DownloadCancelled

        body = b"GGUF" + (b"x" * 40)

        def ok(request):
            return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

        checks = {"n": 0}

        def stop():
            checks["n"] += 1
            return checks["n"] > 2

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.gguf"
            with patch("neuralcomic.models._CHUNK", 8), httpx.Client(transport=httpx.MockTransport(ok)) as client:
                with self.assertRaises(DownloadCancelled):
                    download_file(
                        "https://huggingface.co/owner/name/resolve/main/model.gguf",
                        dest,
                        client=client,
                        should_stop=stop,
                    )
            partial = dest.with_name(dest.name + ".part")
            self.assertFalse(dest.exists())
            self.assertTrue(partial.is_file())
            self.assertGreater(partial.stat().st_size, 0)
            self.assertLess(partial.stat().st_size, len(body))

    def test_refused_resume_needs_matching_size_or_restarts_without_range(self):
        ranges = []
        for value in ("", "not a range", "bytes */2", "bytes */200"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "tool.zip"
                dest.with_suffix(".zip.part").write_bytes(b"partial")
                ranges.clear()

                def send(request, content_range=value):
                    ranges.append(request.headers.get("range"))
                    if len(ranges) == 1:
                        return httpx.Response(416, headers={"content-range": content_range})
                    return httpx.Response(200, content=b"fresh download")

                with httpx.Client(transport=httpx.MockTransport(send)) as client:
                    download_file("https://example.com/tool.zip", dest, client=client)
                self.assertEqual(ranges, ["bytes=7-", None])
                self.assertEqual(dest.read_bytes(), b"fresh download")

    def test_resume_at_confirmed_eof_still_checks_the_digest(self):
        def send(request):
            self.assertEqual(request.headers["range"], "bytes=8-")
            return httpx.Response(416, headers={"content-range": "bytes */8"})

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(send)) as client:
            dest = Path(tmp) / "tool.zip"
            partial = dest.with_suffix(".zip.part")
            digest = hashlib.sha256(b"complete").hexdigest()
            partial.write_bytes(b"complete")
            download_file("https://example.com/tool.zip", dest, client=client, sha256=digest)
            self.assertEqual(dest.read_bytes(), b"complete")
            partial.write_bytes(b"bad data")
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                download_file("https://example.com/tool.zip", dest, client=client, sha256=digest)
            self.assertFalse(partial.exists())
            self.assertEqual(dest.read_bytes(), b"complete")

    def test_failed_full_retry_keeps_the_partial_and_stops(self):
        requests = []

        def refuse(request):
            requests.append(request.headers.get("range"))
            return httpx.Response(416)

        with tempfile.TemporaryDirectory() as tmp, httpx.Client(transport=httpx.MockTransport(refuse)) as client:
            dest = Path(tmp) / "tool.zip"
            partial = dest.with_suffix(".zip.part")
            partial.write_bytes(b"partial")
            with self.assertRaises(httpx.HTTPStatusError):
                download_file("https://example.com/tool.zip", dest, client=client)
            self.assertEqual(requests, ["bytes=7-", None])
            self.assertEqual(partial.read_bytes(), b"partial")
            self.assertFalse(dest.exists())

    def test_resume_appends_only_the_requested_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "tool.zip"
            partial = dest.with_suffix(".zip.part")
            partial.write_bytes(b"abc")

            def wrong(request):
                return httpx.Response(206, content=b"abc", headers={"content-range": "bytes 0-2/6"})

            with httpx.Client(transport=httpx.MockTransport(wrong)) as client:
                with self.assertRaisesRegex(RuntimeError, "different byte range"):
                    download_file("https://example.com/tool.zip", dest, client=client)
            self.assertEqual(partial.read_bytes(), b"abc")

            def right(request):
                self.assertEqual(request.headers["range"], "bytes=3-")
                return httpx.Response(206, content=b"def", headers={"content-range": "bytes 3-5/6"})

            with httpx.Client(transport=httpx.MockTransport(right)) as client:
                digest = hashlib.sha256(b"abcdef").hexdigest()
                download_file("https://example.com/tool.zip", dest, client=client, sha256=digest)
            self.assertEqual(dest.read_bytes(), b"abcdef")

    def test_a_large_download_fetches_several_ranges(self):
        from neuralcomic import models

        body = b"GGUF" + (b"x" * 28)
        seen: list[str | None] = []
        gate = threading.Lock()

        def send(request):
            with gate:
                header = request.headers.get("range")
                seen.append(header)
                if header is None:
                    return httpx.Response(
                        200,
                        content=b"",
                        headers={"content-length": str(len(body)), "accept-ranges": "bytes"},
                    )
                start_text, end_text = header.split("=", 1)[1].split("-", 1)
                start, end = int(start_text), int(end_text)
                chunk = body[start : end + 1]
                return httpx.Response(
                    206,
                    content=chunk,
                    headers={
                        "content-range": f"bytes {start}-{end}/{len(body)}",
                        "content-length": str(len(chunk)),
                    },
                )

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.gguf"
            with (
                patch.object(models, "_PARALLEL_MIN", len(body)),
                patch.object(models, "_PARALLEL_PIECE", 8),
                patch.object(models, "_PARALLEL_WORKERS", 4),
                httpx.Client(transport=httpx.MockTransport(send)) as client,
            ):
                download_file("https://huggingface.co/owner/name/resolve/main/model.gguf", dest, client=client)
            self.assertEqual(dest.read_bytes(), body)
            self.assertEqual(seen[0], None)
            self.assertEqual(
                sorted(header for header in seen if header),
                ["bytes=0-7", "bytes=16-23", "bytes=24-31", "bytes=8-15"],
            )

    def test_a_large_download_fetches_several_ranges_and_resumes(self):
        from neuralcomic import models

        body = b"GGUF" + (b"x" * 28)
        seen: list[str | None] = []
        gate = threading.Lock()

        def send(request):
            with gate:
                header = request.headers.get("range")
                seen.append(header)
                if header is None:
                    return httpx.Response(
                        200,
                        content=b"",
                        headers={"content-length": str(len(body)), "accept-ranges": "bytes"},
                    )
                start_text, end_text = header.split("=", 1)[1].split("-", 1)
                start, end = int(start_text), int(end_text)
                chunk = body[start : end + 1]
                return httpx.Response(
                    206,
                    content=chunk,
                    headers={
                        "content-range": f"bytes {start}-{end}/{len(body)}",
                        "content-length": str(len(chunk)),
                    },
                )

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.gguf"
            folder = dest.with_name(dest.name + ".parts")
            with (
                patch.object(models, "_PARALLEL_MIN", len(body)),
                patch.object(models, "_PARALLEL_PIECE", 8),
                patch.object(models, "_PARALLEL_WORKERS", 4),
            ):
                folder.mkdir()
                (folder / "meta.json").write_text(json.dumps({"total": len(body), "piece": 8}), encoding="utf-8")
                (folder / "00000").write_bytes(body[:8])
                (folder / "00001").write_bytes(body[8:16])
                with httpx.Client(transport=httpx.MockTransport(send)) as client:
                    download_file(
                        "https://huggingface.co/owner/name/resolve/main/model.gguf",
                        dest,
                        client=client,
                        sha256=hashlib.sha256(body).hexdigest(),
                    )
            self.assertEqual(dest.read_bytes(), body)
            self.assertFalse(folder.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())
            self.assertNotIn(None, seen)
            requested = set(seen)
            self.assertIn("bytes=16-23", requested)
            self.assertIn("bytes=24-31", requested)
            self.assertNotIn("bytes=0-7", requested)

    def test_a_server_without_ranges_stays_on_one_connection(self):
        from neuralcomic import models

        body = b"GGUFmodel-bytes"
        seen: list[str | None] = []

        def send(request):
            seen.append(request.headers.get("range"))
            return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.gguf"
            with patch.object(models, "_PARALLEL_MIN", 4), httpx.Client(transport=httpx.MockTransport(send)) as client:
                download_file("https://huggingface.co/owner/name/resolve/main/model.gguf", dest, client=client)
            self.assertEqual(dest.read_bytes(), body)
            self.assertEqual(seen, [None])

    def test_a_huggingface_file_uses_the_hub_client(self):
        from neuralcomic.models import DownloadCancelled

        body = b"GGUFmodel-bytes"
        digest = hashlib.sha256(body).hexdigest()
        seen = {}
        progress = []

        def fake_download(repo_id, filename, *, revision, local_dir, token, tqdm_class, library_name, library_version):
            seen["repo"] = repo_id
            seen["filename"] = filename
            seen["revision"] = revision
            seen["library"] = library_name
            path = Path(local_dir) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            bar = tqdm_class(total=len(body))
            bar.update(len(body))
            return str(path)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "weights.gguf"
            with patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
                download_file(
                    "https://huggingface.co/owner/name/resolve/abc%2F123/split/weights.gguf",
                    dest,
                    on_progress=lambda received, total: progress.append((received, total)),
                    sha256=digest,
                )
            self.assertEqual(dest.read_bytes(), body)
            self.assertFalse(dest.with_name(dest.name + ".hf").exists())
            self.assertEqual(seen["repo"], "owner/name")
            self.assertEqual(seen["filename"], "split/weights.gguf")
            self.assertEqual(seen["revision"], "abc/123")
            self.assertEqual(seen["library"], "neuralcomic")
            self.assertIn((len(body), len(body)), progress)

            def stop_download(
                repo_id, filename, *, revision, local_dir, token, tqdm_class, library_name, library_version
            ):
                bar = tqdm_class(total=10)
                bar.update(1)
                bar.update(1)
                return str(Path(local_dir) / filename)

            stopped = dest.with_name("stopped.gguf")
            calls = {"n": 0}

            def stop():
                calls["n"] += 1
                return calls["n"] > 1

            with patch("huggingface_hub.hf_hub_download", side_effect=stop_download):
                with self.assertRaises(DownloadCancelled):
                    download_file(
                        "https://huggingface.co/owner/name/resolve/main/model.gguf",
                        stopped,
                        should_stop=stop,
                    )
            self.assertFalse(stopped.exists())
            self.assertFalse(stopped.with_name(stopped.name + ".hf").exists())

    def test_a_non_huggingface_link_stays_on_http(self):
        body = b"GGUFtool-bytes"

        def send(request):
            return httpx.Response(200, content=body, headers={"content-length": str(len(body))})

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "tool.gguf"
            with (
                patch("huggingface_hub.hf_hub_download", side_effect=AssertionError("hub")),
                httpx.Client(transport=httpx.MockTransport(send)) as client,
            ):
                download_file("https://example.com/tool.gguf", dest, client=client)
            self.assertEqual(dest.read_bytes(), body)


class FolderFileTests(unittest.TestCase):
    def test_a_missing_note_is_copied_and_an_existing_one_stays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src" / "PLAYER.txt"
            source.parent.mkdir()
            source.write_text("hello\n", encoding="utf-8")
            dest = root / "out" / "PLAYER.txt"
            config.write_if_missing(dest, source)
            self.assertEqual(dest.read_text(encoding="utf-8"), "hello\n")
            source.write_text("changed\n", encoding="utf-8")
            config.write_if_missing(dest, source)
            self.assertEqual(dest.read_text(encoding="utf-8"), "hello\n")
            config.write_if_missing(source, source)
            self.assertEqual(source.read_text(encoding="utf-8"), "changed\n")

    def test_shipped_catalog_replaces_an_old_king_and_keeps_an_added_model(self):
        for entry in config.MODEL_CATALOG:
            self.assertIsNotNone(seat_id(entry), entry.get("target"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models.json").write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "source": "hf",
                                "target": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ1_M.gguf",
                                "comment": "Quick, with strong scenes",
                                "draft": 2,
                            },
                            {
                                "source": "hf",
                                "target": "tiiuae/Falcon-H1-0.5B-Instruct-GGUF@9bf0c2d4391cf4850aa62bfee1d8fe71afba8be2/Falcon-H1-0.5B-Instruct-Q4_K_M.gguf",
                                "comment": "Very fast, plain scattered scenes",
                                "temperature": 0.3,
                                "remind": True,
                            },
                            {
                                "source": "hf",
                                "target": "someone/Extra-GGUF@abc/extra-Q4_K_M.gguf",
                                "comment": "A model I added",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ModelLibrary(root).sync_shipped(config.MODEL_CATALOG)
            saved = json.loads((root / "models.json").read_text(encoding="utf-8"))
            rows = saved["models"]
            king = [row for row in rows if "35B-A3B" in row["target"]]
            self.assertEqual(len(king), 1)
            self.assertTrue(king[0]["target"].endswith("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"))
            self.assertTrue(king[0]["ple"].endswith("Qwen4-35B-A3B-ngram-Q8_0.gguf"))
            self.assertEqual(king[0]["comment"], "Quick, tight scenes in a kept world")
            self.assertNotIn("name", king[0])
            self.assertEqual(king[0]["draft"], 2)
            self.assertFalse(any("Falcon" in str(row.get("target")) for row in rows))
            added = rows[-1]
            self.assertTrue(added["target"].endswith("extra-Q4_K_M.gguf"))
            self.assertEqual(added["comment"], "A model I added")
            aio = next(row for row in rows if "Anima-v1.0-Turbo-AIO" in str(row["target"]))
            self.assertEqual(seat_id(aio), "anima-aio")
            self.assertEqual(aio["name"], "Anima AIO")
            self.assertEqual(aio["steps"], 8)
            self.assertEqual(aio["cfg"], 1)
            self.assertFalse(aio["reuse"])
            self.assertEqual(
                [
                    row["comment"]
                    for row in rows
                    if row.get("comment") and "35B" not in row["target"] and "extra" not in row["target"]
                ],
                [
                    row["comment"]
                    for row in config.MODEL_CATALOG
                    if row.get("comment") and "35B" not in str(row["target"])
                ],
            )

    def test_a_new_model_keeps_its_published_name(self):
        from neuralcomic.models import parse_catalog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = parse_catalog(
                {
                    "models": [
                        {"source": "hf", "target": "Someone/Odd-Thing@abc/odd-Q4_K_M.gguf"},
                        {"source": "hf", "target": "Other/Thing@abc/model.safetensors"},
                        {
                            "source": "hf",
                            "target": "MiniT2I/MiniT2I@abc/minit2i-b-16/transformer/diffusion_pytorch_model.safetensors",
                        },
                    ]
                },
                root,
            )
            named = parse_catalog(
                {
                    "models": [
                        {"source": "hf", "target": "Someone/Odd-Thing@abc/odd-Q4_K_M.gguf", "name": "My odd model"}
                    ]
                },
                root,
            )
        by_id = {item.id: item for item in models}
        odd = by_id["odd-q4-k-m"]
        self.assertEqual(odd.files[0].path.name, "odd-Q4_K_M.gguf")
        self.assertEqual(odd.title, "Odd Q4_K_M")
        other = by_id["thing"]
        self.assertEqual(other.files[0].path.name, "model.safetensors")
        self.assertEqual(other.files[0].path.parent.name, "Thing")
        self.assertEqual(other.title, "Thing")
        self.assertEqual(named[0].title, "My odd model")
        mini = by_id["minit2i-b"]
        self.assertEqual(mini.files[0].path.name, "diffusion_pytorch_model.safetensors")
        self.assertEqual(mini.files[1].path.name, "model.safetensors")
        self.assertNotEqual(mini.files[1].path, other.files[0].path)


if __name__ == "__main__":
    unittest.main()
