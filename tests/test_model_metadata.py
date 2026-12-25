import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from neuralcomic import model_metadata, models


def response(**kwargs):
    return httpx.Response(200, request=httpx.Request("GET", "https://example.com/"), **kwargs)


class ModelMetadataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        root = patch.object(models, "config_root", return_value=self.root)
        root.start()
        self.addCleanup(root.stop)
        self.cache = self.root / "vendor" / "models" / "hf-cache"
        self.cache.mkdir(parents=True)
        self.item = models.ModelFile(self.root / "model.gguf", "a/b", "model.gguf", "main", "", 0)

    def test_existing_cache_formats_and_separate_roots(self):
        key = "a/b@main/model.gguf"
        (self.cache / "sizes.json").write_text(json.dumps({key: "123", "bad": True}), encoding="utf-8")
        hashes = {key: "sha256:" + "AB" * 32, "bad": "not a digest"}
        (self.cache / "hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
        self.assertEqual(models.cached_remote_size(self.item), 123)
        self.assertEqual(models.cached_remote_hash(self.item), "ab" * 32)
        with patch.object(models, "config_root", return_value=self.root / "other"):
            self.assertEqual(models.cached_remote_size(self.item), 0)
            self.assertEqual(models.cached_remote_hash(self.item), "")
        models.remember_remote_size(self.item, 321)
        models.remember_remote_hash(self.item, "cd" * 32)
        self.assertEqual(json.loads((self.cache / "sizes.json").read_text()), {key: 321})
        self.assertEqual(json.loads((self.cache / "hashes.json").read_text()), {key: "cd" * 32})

    def test_corrupt_metadata_is_a_cache_miss(self):
        (self.cache / "sizes.json").write_bytes(b"\xff")
        (self.cache / "hashes.json").write_bytes(b"[]")
        self.assertEqual(models.cached_remote_size(self.item), 0)
        self.assertEqual(models.cached_remote_hash(self.item), "")
        models.remember_remote_size(self.item, -1)
        models.remember_remote_hash(self.item, "bad")
        self.assertEqual(models.cached_remote_size(self.item), 0)
        self.assertEqual(models.cached_remote_hash(self.item), "")

    def test_failed_replace_keeps_the_previous_file_and_new_in_memory_size(self):
        models.remember_remote_size(self.item, 10)
        with (
            self.assertLogs("neuralcomic.models", "WARNING"),
            patch.object(Path, "replace", side_effect=PermissionError("busy")),
        ):
            models.remember_remote_size(self.item, 20)
        self.assertEqual(models.cached_remote_size(self.item), 20)
        self.assertEqual(list(self.cache.iterdir()), [self.cache / "sizes.json"])
        self.assertEqual(json.loads((self.cache / "sizes.json").read_text()), {"a/b@main/model.gguf": 10})

    def test_tree_writes_once_per_table_and_reuses_the_download_digest(self):
        listing = [
            {"type": "file", "path": f"part {n}.gguf", "size": n + 1, "lfs": {"oid": "ab" * 32}} for n in range(20)
        ]
        url = "https://huggingface.co/a/b/resolve/refs%2Fv1/part%20{}.gguf"
        with (
            patch.object(models.httpx, "get", return_value=response(json=listing)) as get,
            patch.object(model_metadata, "_write_json", wraps=model_metadata._write_json) as write,
        ):
            self.assertEqual(models._published_sha256(url.format(0)), "ab" * 32)
            self.assertEqual(models._published_sha256(url.format(19)), "ab" * 32)
            get.assert_called_once()
            self.assertIn("/tree/refs%2Fv1?", get.call_args.args[0])
            self.assertEqual(write.call_count, 2)
            item = models.ModelFile(self.root / "unused", "a/b", "part 19.gguf", "refs/v1", "", 0)
            self.assertEqual(models.cached_remote_size(item), 20)
            models.remember_remote_size(item, 20)
            models.remember_remote_hash(item, "AB" * 32)
            self.assertEqual(write.call_count, 2)

    def test_shared_files_only_need_one_tree_and_one_missing_sidecar_request(self):
        entries = models.parse_catalog(
            {
                "text": [
                    {"file": ["a/b/model.gguf", "a/b/vocab.json"]},
                    {"file": ["a/b/other.gguf", "a/b/vocab.json"]},
                ]
            },
            self.root,
        )
        listing = {"model.gguf": (50, "ab" * 32), "other.gguf": (60, "")}
        with (
            patch.object(models, "_tree_sizes", return_value=listing) as tree,
            patch.object(models, "_head_size", return_value=10) as head,
        ):
            self.assertTrue(models.prefetch_remote_sizes(entries))
            self.assertTrue(models.remote_sizes_known(entries))
            self.assertTrue(models.prefetch_remote_sizes(entries))
        tree.assert_called_once_with("a/b", "main")
        head.assert_called_once()
        self.assertEqual(head.call_args.args[0].filename, "vocab.json")
        self.assertEqual(models.cached_remote_hash(self.item), "ab" * 32)
        self.assertEqual([entry.weight for entry in entries], [60, 70])

    def test_bad_model_card_is_refreshed_and_malformed_fields_are_ignored(self):
        (self.cache / "a__b.json").write_bytes(b"[]")
        card = {
            "cardData": True,
            "pipeline_tag": "text-to-speech",
            "siblings": [None, {}, {"rfilename": 17}, {"rfilename": "voice.onnx"}],
        }
        with patch.object(models.httpx, "get", return_value=response(json=card)) as get:
            entries = models.parse_catalog({"models": [{"source": "hf", "target": "a/b"}]}, self.root)
            self.assertEqual([item.filename for item in entries[0].files], ["voice.onnx"])
            self.assertEqual(models._card("a/b", self.root), card)
        get.assert_called_once()

    def test_github_failure_does_not_disable_checks_for_the_session(self):
        digest = "cd" * 32
        release = response(json={"assets": [{"name": "tool.zip", "digest": "sha256:" + digest}]})
        url = "https://github.com/a/b/releases/download/v1/tool.zip"
        with (
            patch.object(models, "_gh_digests", {}),
            patch.object(models.httpx, "get", side_effect=[OSError("offline"), release]) as get,
        ):
            self.assertEqual(models._published_sha256(url), "")
            self.assertEqual(models._published_sha256(url), digest)
            self.assertEqual(models._published_sha256(url), digest)
            self.assertEqual(get.call_count, 2)

    def test_picker_and_installer_share_inflight_requests(self):
        url = "https://example.com/archive"
        started = threading.Event()
        release = threading.Event()

        def head(*args, **kwargs):
            started.set()
            release.wait(5)
            return response(headers={"content-length": "123"})

        with (
            patch.object(models, "_lengths", model_metadata.RemoteLengths()),
            patch.object(models.httpx, "head", side_effect=head) as lookup,
        ):
            try:
                self.assertEqual(models.ensure_remote_lengths([url, url]), {url: 0})
                self.assertTrue(started.wait(5))
                self.assertEqual(models.ensure_remote_lengths([url]), {url: 0})
            finally:
                release.set()
            self.assertEqual(models.remote_lengths([url, url, ""]), {url: 123, "": 0})
            self.assertEqual(models.ensure_remote_lengths([url]), {url: 123})
            lookup.assert_called_once()

    def test_failed_length_can_retry_and_use_linked_size(self):
        url = "https://example.com/archive"
        linked = response(headers={"content-length": "-1", "x-linked-size": "456"})
        with (
            patch.object(models, "_lengths", model_metadata.RemoteLengths()),
            patch.object(models.httpx, "head", side_effect=[OSError("offline"), linked]) as head,
        ):
            self.assertEqual(models.remote_lengths([url, url]), {url: 0})
            self.assertEqual(models.remote_lengths([url]), {url: 456})
            self.assertEqual(head.call_count, 2)

    def test_http_fallback_only_sends_hub_token_to_https_huggingface(self):
        seen = []

        def send(request):
            seen.append(request.headers.get("authorization"))
            return httpx.Response(200, content=b"test")

        with (
            patch.dict(os.environ, {"HF_TOKEN": "test-token"}),
            httpx.Client(transport=httpx.MockTransport(send)) as client,
        ):
            for origin in (
                "https://huggingface.co",
                "http://huggingface.co",
                "https://huggingface.co:8443",
                "https://huggingface.co.example.com",
                "https://github.com",
            ):
                models.download_file(origin + "/a/b/resolve/main/file", self.root / "file", client=client)
        self.assertEqual(seen, ["Bearer test-token", None, None, None, None])
