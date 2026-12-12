"""Model list from models.json, and a Hugging Face download after the player confirms."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import httpx

from neuralcomic import __version__

class DownloadCancelled(Exception):
    """The player stopped this download. A partial file stays so it can resume."""


log = logging.getLogger("neuralcomic.models")
_USER_AGENT = f"neuralcomic/{__version__}"

ROLES = ("text", "image", "voice", "music")
# Named files for path lookups. The player starts with nothing selected.
DEFAULT_IDS = {"text": "qwen4-35b", "image": "z-image-turbo", "voice": "supertonic", "music": "ace-step"}
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_REVISION = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_MIN_WEIGHT = 1_000_000
_CHUNK = 1024 * 1024
# One connection to a Hugging Face edge is often stuck near 2 MB/s. A large
# file is split into pieces and several pieces download at once.
_PARALLEL_MIN = 16 * 1024 * 1024
_PARALLEL_PIECE = 8 * 1024 * 1024
_PARALLEL_WORKERS = 8


def huggingface_url(repo: str, revision: str, filename: str) -> str:
    repo = repo.strip().strip("/")
    revision = (revision or "main").strip()
    filename = filename.strip().lstrip("/")
    if not _REPO.fullmatch(repo):
        raise ValueError(f"Hugging Face repo should look like owner/name, not {repo!r}")
    if not _REVISION.fullmatch(revision):
        raise ValueError(f"revision is not a valid Hugging Face revision: {revision!r}")
    parts = filename.split("/")
    if not filename or "\\" in filename or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"model filename is not valid: {filename!r}")
    return f"https://huggingface.co/{repo}/resolve/{quote(revision, safe='')}/{quote(filename, safe='/')}"


_SIZE_LOCK = threading.Lock()
_sizes_loaded = False
_sizes: dict[str, int] = {}


def _size_key(item: ModelFile) -> str:
    return f"{item.repo}@{item.revision}/{item.filename}"


def _size_file(root: Path | None = None) -> Path:
    base = root or config_root()
    return base / "vendor" / "models" / "hf-cache" / "sizes.json"


def config_root() -> Path:
    from neuralcomic import config

    return config.ROOT


def _load_sizes() -> None:
    global _sizes_loaded
    if _sizes_loaded:
        return
    path = _size_file()
    found: dict[str, int] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            for key, value in data.items():
                number = _as_int(value)
                if number > 0:
                    found[str(key)] = number
    _sizes.clear()
    _sizes.update(found)
    _sizes_loaded = True


def cached_remote_size(item: ModelFile) -> int:
    if not item.repo or not item.filename:
        return 0
    with _SIZE_LOCK:
        _load_sizes()
        return _sizes.get(_size_key(item), 0)


def remember_remote_size(item: ModelFile, size: int) -> None:
    if size <= 0 or not item.repo or not item.filename:
        return
    with _SIZE_LOCK:
        _load_sizes()
        _sizes[_size_key(item)] = int(size)
        path = _size_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_sizes), encoding="utf-8")


_HASH_LOCK = threading.Lock()
_hashes_loaded = False
_hashes: dict[str, str] = {}


def _hash_file(root: Path | None = None) -> Path:
    base = root or config_root()
    return base / "vendor" / "models" / "hf-cache" / "hashes.json"


def _load_hashes() -> None:
    global _hashes_loaded
    if _hashes_loaded:
        return
    path = _hash_file()
    found: dict[str, str] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        if isinstance(data, dict):
            for key, value in data.items():
                digest = _normalize_sha256(str(value))
                if digest:
                    found[str(key)] = digest
    _hashes.clear()
    _hashes.update(found)
    _hashes_loaded = True


def cached_remote_hash(item: ModelFile) -> str:
    if not item.repo or not item.filename:
        return ""
    with _HASH_LOCK:
        _load_hashes()
        return _hashes.get(_size_key(item), "")


def remember_remote_hash(item: ModelFile, digest: str) -> None:
    digest = _normalize_sha256(digest)
    if not digest or not item.repo or not item.filename:
        return
    with _HASH_LOCK:
        _load_hashes()
        if _hashes.get(_size_key(item)) == digest:
            return
        _hashes[_size_key(item)] = digest
        path = _hash_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_hashes), encoding="utf-8")


def _normalize_sha256(value: str) -> str:
    text = (value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text.split(":", 1)[1].strip()
    return text if re.fullmatch(r"[0-9a-f]{64}", text) else ""


_WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".onnx"}


def _needs_remote_size(item: ModelFile) -> bool:
    """Every file counts, including a tokenizer or a config next to the weights.

    A missing sidecar used to leave the whole model unsized, so Chatterbox
    and the larger music models showed no download size.
    """
    if item.ready() or cached_remote_size(item) > 0 or not item.repo or not item.filename:
        return False
    return True


def remote_sizes_known(models: list[CatalogModel]) -> bool:
    for option in models:
        if option.builtin or option.folder:
            continue
        for item in option.files:
            if _needs_remote_size(item):
                return False
    return True


def _tree_sizes(repo: str, revision: str) -> dict[str, tuple[int, str]]:
    """File size and content sha256 for one repo revision.

    The sha256 is the LFS oid. Hugging Face's ETag is a different hash, so a
    download is checked against the oid and not against that header. A small
    file with no LFS oid has a size and an empty hash.
    """
    url = (
        "https://huggingface.co/api/models/"
        f"{quote(repo, safe='/')}/tree/{quote(revision or 'main', safe='')}?recursive=1"
    )
    response = httpx.get(url, follow_redirects=True, timeout=20, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, list):
        return {}
    found: dict[str, tuple[int, str]] = {}
    for item in body:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = str(item.get("path") or "")
        size = _as_int(item.get("size"))
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        digest = _normalize_sha256(str(lfs.get("oid") or ""))
        if path and size > 0:
            found[path] = (size, digest)
    return found


def _head_size(item: ModelFile) -> int:
    response = httpx.head(
        huggingface_url(item.repo, item.revision, item.filename),
        follow_redirects=True,
        timeout=12,
        headers={"User-Agent": _USER_AGENT},
    )
    response.raise_for_status()
    return _as_int(response.headers.get("content-length")) or _as_int(response.headers.get("x-linked-size"))


def prefetch_remote_sizes(models: list[CatalogModel]) -> bool:
    """Learn file sizes for models that are not on disk yet.

    One file list per repo covers the weights and the small files beside
    them. A file the list misses is asked for on its own. The picker uses
    those sizes for fit and for the recommendations. Returns True when
    every missing file has a size.
    """
    pending: list[ModelFile] = []
    for option in models:
        if option.builtin or option.folder:
            continue
        for item in option.files:
            if _needs_remote_size(item):
                pending.append(item)
    if not pending:
        return True
    groups: dict[tuple[str, str], list[ModelFile]] = {}
    for item in pending:
        groups.setdefault((item.repo, item.revision or "main"), []).append(item)

    def fetch(key: tuple[str, str], items: list[ModelFile]) -> None:
        repo, revision = key
        try:
            sizes = _tree_sizes(repo, revision)
        except (httpx.HTTPError, ValueError, OSError, TypeError):
            sizes = {}
        for item in items:
            size, digest = sizes.get(item.filename, (0, ""))
            remember_remote_size(item, size)
            remember_remote_hash(item, digest)
        for item in items:
            if cached_remote_size(item) > 0:
                continue
            try:
                remember_remote_size(item, _head_size(item))
            except (httpx.HTTPError, ValueError, OSError):
                log.warning("could not read the size of %s", item.filename)

    workers = []
    for key, items in groups.items():
        worker = threading.Thread(target=fetch, args=(key, items), daemon=True)
        worker.start()
        workers.append(worker)
    for worker in workers:
        worker.join(30)
    return all(cached_remote_size(item) > 0 for item in pending)


_LENGTHS: dict[str, int] = {}
_LENGTHS_STARTED: set[str] = set()
_LENGTHS_LOCK = threading.Lock()


def remote_lengths(urls: list[str]) -> dict[str, int]:
    """Content length for each address, cached. A miss is zero."""
    pending = [url for url in urls if url and url not in _LENGTHS]

    def fetch(url: str) -> None:
        try:
            response = httpx.head(
                url,
                follow_redirects=True,
                timeout=12,
                headers={"User-Agent": _USER_AGENT},
            )
            response.raise_for_status()
            size = _as_int(response.headers.get("content-length")) or _as_int(response.headers.get("x-linked-size"))
        except (httpx.HTTPError, ValueError, OSError):
            size = 0
        if size > 0:
            _LENGTHS[url] = size

    workers = []
    for url in pending:
        worker = threading.Thread(target=fetch, args=(url,), daemon=True)
        worker.start()
        workers.append(worker)
    for worker in workers:
        worker.join(20)
    return {url: _LENGTHS.get(url, 0) for url in urls}


def ensure_remote_lengths(urls: list[str]) -> dict[str, int]:
    """Start a size lookup for any new address and return what is already known."""
    pending: list[str] = []
    with _LENGTHS_LOCK:
        for url in urls:
            if url and url not in _LENGTHS and url not in _LENGTHS_STARTED:
                _LENGTHS_STARTED.add(url)
                pending.append(url)

    def fetch(url: str) -> None:
        try:
            response = httpx.head(
                url,
                follow_redirects=True,
                timeout=12,
                headers={"User-Agent": _USER_AGENT},
            )
            response.raise_for_status()
            size = _as_int(response.headers.get("content-length")) or _as_int(response.headers.get("x-linked-size"))
        except (httpx.HTTPError, ValueError, OSError):
            size = 0
        with _LENGTHS_LOCK:
            if size > 0:
                _LENGTHS[url] = size
            _LENGTHS_STARTED.discard(url)

    for url in pending:
        threading.Thread(target=fetch, args=(url,), daemon=True).start()
    return {url: _LENGTHS.get(url, 0) for url in urls}


def weight_ready(path: Path, *, minimum: int = _MIN_WEIGHT) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < minimum:
            return False
        with path.open("rb") as handle:
            head = handle.read(16)
    except OSError:
        return False
    stripped = head.lstrip().lower()
    if stripped.startswith(b"<!") or stripped.startswith(b"<html") or stripped.startswith(b"<htm"):
        return False
    if path.suffix.lower() == ".gguf":
        return head.startswith(b"GGUF")
    if path.suffix.lower() == ".safetensors":
        if len(head) < 9:
            return False
        header = int.from_bytes(head[:8], "little")
        return 1 <= header <= 100_000_000 and head[8:9] == b"{"
    return True


def _resolve(root: Path, raw: str) -> Path:
    path = Path(raw.strip())
    if not path.is_absolute():
        path = root / path
    return path


def file_ready(path: Path, expected: int = 0) -> bool:
    # A listed size is optional. Large weights need to look like real weights.
    # Sidecars such as a tokenizer are small, and their size is whatever arrived.
    suffix = path.suffix.lower()
    if expected and expected < _MIN_WEIGHT:
        minimum = max(4, expected)
    elif suffix not in {".gguf", ".safetensors", ".onnx"}:
        minimum = 4
    else:
        minimum = _MIN_WEIGHT
    if not weight_ready(path, minimum=minimum):
        return False
    if expected >= _MIN_WEIGHT and path.stat().st_size + 4096 < expected:
        return False
    return True


@dataclass
class ModelFile:
    path: Path
    repo: str
    filename: str
    revision: str
    sha256: str
    expected: int
    # A table that stays on disk, such as Qwen4's n-gram file, is not part of
    # the working set the card is asked to hold.
    resident: bool = True

    def ready(self) -> bool:
        return file_ready(self.path, self.expected)


@dataclass
class CatalogModel:
    id: str
    role: str
    name: str
    quant: str
    kind: str
    files: list[ModelFile]
    expected: int
    cpu_only: bool
    steps: int
    engine: str
    exe: Path | None
    folder: bool
    builtin: bool = False
    tag: str = ""
    temperature: float | None = None
    remind: bool = False
    draft: int = 0
    ngram: bool = False
    cfg: float = 1.0
    encoder: str = "llm"
    label: str = ""
    carries: bool = True
    flags: tuple[str, ...] = ()
    sampler: str = "euler"
    splits: bool = True
    line: str = ""

    @property
    def moe(self) -> bool:
        """True when the weight file itself says it has experts."""
        if self.role != "text" or not self.files:
            return False
        path = self.files[0].path
        if not path.is_file():
            return False
        return gguf_is_moe(path)

    @property
    def paths(self) -> list[Path]:
        return [item.path for item in self.files]

    def weights_ready(self) -> bool:
        if self.builtin:
            return True
        if not self.files:
            return False
        if self.folder:
            root = self.files[0].path
            if self.engine == "supertonic":
                from neuralcomic import config

                return all((root / name).is_file() and (root / name).stat().st_size > 1000 for name in config.SUPERTONIC_FILES)
            if self.engine == "espeak":
                return (root / "espeak-ng.exe").is_file() and (root / "espeak-ng-data" / "phontab").is_file()
            return file_ready(root / "model.int8.onnx", 10_000_000)
        return all(item.ready() for item in self.files)

    @property
    def present(self) -> bool:
        if self.exe is not None and not self.exe.is_file():
            return False
        return self.weights_ready()

    def missing_files(self) -> list[ModelFile]:
        if self.builtin or self.folder:
            return []
        return [item for item in self.files if item.repo and item.filename and not item.ready()]

    def removable_files(self) -> list[Path]:
        """Weight files a player downloaded, including a partial download."""
        if self.builtin or self.folder:
            return []
        found: list[Path] = []
        for item in self.files:
            if not item.repo or not item.filename:
                return []
            names = (item.path, item.path.with_name(item.path.name + ".part"), _parts_dir(item.path))
            for path in names:
                if path.is_file() or path.is_dir():
                    found.append(path)
        return found

    @property
    def downloadable(self) -> bool:
        return bool(self.missing_files())

    def absent_reason(self) -> str:
        if self.exe is not None and not self.exe.is_file() and self.weights_ready():
            return "The image tool for this model is not on this PC."
        if self.engine in {"supertonic", "espeak"} and not self.weights_ready():
            return "Not on this PC"
        if not self.downloadable:
            return "There is no download for this model."
        return "Not on this PC"

    @property
    def title(self) -> str:
        """File name, split into words. A dotted version such as 3.5 stays intact."""
        if self.label:
            return self.label
        if self.builtin or not self.files or self.folder:
            return self.name
        if self.role in ("voice", "music") and len(self.files) > 1:
            return self.name
        first = self.files[0]
        if first.repo and first.filename:
            return _display_name(first.repo, first.filename)
        return _words(_named_stem(first.path)) or self.name

    def part_sizes(self) -> list[int]:
        sizes = []
        for item in self.files:
            if item.path.is_file():
                sizes.append(item.path.stat().st_size)
            else:
                sizes.append(item.expected)
        return sizes

    def _known_bytes(self, item: ModelFile) -> int:
        """Size of one file: what is on disk, or the size published for the download."""
        if item.ready():
            try:
                return item.path.stat().st_size
            except OSError:
                return 0
        return cached_remote_size(item) or item.expected

    @property
    def weight(self) -> int:
        if self.builtin:
            return 0
        if self.folder and self.engine in {"supertonic", "espeak"} and not self.weights_ready():
            from neuralcomic.setup_tools import voice_archive_urls

            return sum(ensure_remote_lengths(voice_archive_urls(self.engine)).values())
        if self.folder and self.weights_ready():
            root = self.files[0].path
            if self.engine == "supertonic":
                from neuralcomic import config

                return sum((root / name).stat().st_size for name in config.SUPERTONIC_FILES)
            if self.engine == "espeak":
                return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
            return (root / "model.int8.onnx").stat().st_size
        held = [item for item in self.files if item.resident]
        if self.weights_ready():
            return sum(item.path.stat().st_size for item in held)
        if not self.files:
            return self.expected
        parts = [self._known_bytes(item) for item in held]
        if any(part <= 0 for part in parts):
            return 0
        return sum(parts)


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _image_steps(entry: dict, fallback: int) -> int:
    if "steps" in entry and entry["steps"] is not None:
        return _as_int(entry["steps"], fallback)
    return fallback


def _image_cfg(entry: dict) -> float:
    """Guidance for one picture model. models.json cfg wins. The default is 1."""
    if "cfg" in entry and entry["cfg"] is not None:
        return _as_float(entry["cfg"], 1.0)
    if "guidance" in entry and entry["guidance"] is not None:
        return _as_float(entry["guidance"], 1.0)
    return 1.0


def _image_reuse(entry: dict, page_repo: str) -> bool:
    """Whether a later scene may start from the previous page.

    models.json reuse wins. False ignores that request and draws a new page.
    An omitted flag allows reuse, except families that only recolor a reference.
    """
    if isinstance(entry.get("reuse"), bool):
        return entry["reuse"]
    return page_repo not in _NO_CARRY


_SOURCE = re.compile(r"^([^/]+/[^/@]+)(?:@([^/]+))?(?:/(.+))?$")
_HF_URL = re.compile(r"^https?://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$")
_PLACE = {
    "text": "vendor/models/llm",
    "image": "vendor/models/image",
    "voice": "vendor/models/voice",
    "music": "vendor/models/music",
}
_VAE = "Comfy-Org/Flux-2-Klein-4B@533c4cbc3d3b89af1743d9466c434e89810391c0/split_files/vae/flux2-vae.safetensors"
_QWEN_ENCODER = "unsloth/Qwen3-4B-GGUF@22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q8_0.gguf"
_VL_ENCODER = "Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86afb9a95c410a6038ab3b40d8b578c892266/Qwen3VL-4B-Instruct-Q8_0.gguf"
_FLAN = "google/flan-t5-large@0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a/model.safetensors"
_ZIMAGE_VAE = "Comfy-Org/Z-Image@94d47a468ec820d29a5dc09d4642539d76d49542/split_files/vae/ae.safetensors"
_ZIMAGE_ENCODER = "unsloth/Qwen3-4B-Instruct-2507-GGUF@a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
_QWEN21_VAE = "Comfy-Org/Qwen-Image-2.1@aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors"
_QWEN21_ENCODER = "unsloth/Qwen3-VL-8B-Instruct-GGUF@b93a7ee713758252c555be4210c00540df954dc2/Qwen3-VL-8B-Instruct-Q4_K_M.gguf"
_ANIMA_VAE = "QuantStack/Qwen-Image-GGUF@257f261fa92593bed760aa6fa3f7921a49fea00f/VAE/Qwen_Image-VAE.safetensors"
_ANIMA_ENCODER = "circlestone-labs/Anima@f973fc41ec7545364ac9776c2440285f43ff2a30/split_files/text_encoders/qwen_3_06b_base.safetensors"
# Hugging Face base-model id → (steps, extra files). The card names the base model.
# The diffusion file in the config is the entry point; these are the other pieces sd.cpp needs.
# models.json steps and cfg override the numbers here. An omitted image model uses these steps and cfg 1.
_PAGE: dict[str, tuple[int, list[str]]] = {
    "WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K": (8, []),
    "Abiray/Anima-turbo-v1.0-GGUF": (8, [_ANIMA_VAE, _ANIMA_ENCODER]),
    "leejet/FLUX.2-klein-4B-GGUF": (4, [_VAE, _QWEN_ENCODER]),
    "unsloth/FLUX.2-klein-4B-GGUF": (4, [_VAE, _QWEN_ENCODER]),
    "black-forest-labs/FLUX.2-klein-4B": (4, [_VAE, _QWEN_ENCODER]),
    "unsloth/flux-3-image-klein-GGUF": (16, [_VAE, _VL_ENCODER]),
    "black-forest-labs/flux-3-image-klein": (16, [_VAE, _VL_ENCODER]),
    "Bedovyy/Anima-GGUF": (20, [_ANIMA_VAE, _ANIMA_ENCODER]),
    "MiniT2I/MiniT2I": (100, [_FLAN]),
    "leejet/Z-Image-Turbo-GGUF": (8, [_ZIMAGE_VAE, _ZIMAGE_ENCODER]),
    "DogukanUrker/Qwen-Image-2.1-Turbo-GGUF": (8, [_QWEN21_VAE, _QWEN21_ENCODER]),
}
# sd.cpp flag for the text encoder. Flux uses --llm. MiniT2I uses --t5xxl and has no VAE.
# packed means the text encoder and VAE are already inside the one file.
_ENCODER = {"MiniT2I/MiniT2I": "t5", "WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K": "packed"}
# A reference picture closes these models, so a carried scene is drawn new.
# Anima's encoder is a text-only 0.6B. A previous page is recolored, not edited.
_NO_CARRY = {
    "leejet/Z-Image-Turbo-GGUF",
    "DogukanUrker/Qwen-Image-2.1-Turbo-GGUF",
    "Bedovyy/Anima-GGUF",
    "WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K",
    "Abiray/Anima-turbo-v1.0-GGUF",
}
# Extra sd.cpp arguments. Qwen-Image 2.1 Turbo uses its published sigma schedule.
_FLAGS = {
    "DogukanUrker/Qwen-Image-2.1-Turbo-GGUF": ("--sigmas", "qwen-image-2.1-turbo"),
    "WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K": ("--scheduler", "smoothstep"),
}
_SAMPLER = {"WeReCooking/Anima-v1.0-Turbo-AIO-Q4_K": "er_sde"}
# A file or folder with one of these names does not say which weights it is.
# The id and the title then come from the nearest specific part of the path.
_GENERIC = {
    "ae",
    "checkpoint",
    "diffusion_pytorch_model",
    "model",
    "onnx",
    "pytorch_model",
    "scheduler",
    "split_files",
    "text_encoder",
    "text_encoders",
    "tokenizer",
    "transformer",
    "unet",
    "vae",
    "weights",
}
_VOICE_FILES = {
    "ResembleAI/chatterbox-turbo": [
        "t3_turbo_v1.safetensors",
        "s3gen_meanflow.safetensors",
        "ve.safetensors",
        "conds.pt",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ],
    "openbmb/VoxCPM2": [
        "model.safetensors",
        "audiovae.pth",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenization_voxcpm2.py",
    ],
}
_VOICE_IDS = {
    "ResembleAI/chatterbox-turbo": "chatterbox",
    "openbmb/VoxCPM2": "voxcpm2",
}
# ACE-Step 1.5 turbo, MIT. Paths stay as published so the runner can load the folder.
_MUSIC_FILES = {
    "ACE-Step/Ace-Step1.5": [
        "config.json",
        "Qwen3-Embedding-0.6B/added_tokens.json",
        "Qwen3-Embedding-0.6B/chat_template.jinja",
        "Qwen3-Embedding-0.6B/config.json",
        "Qwen3-Embedding-0.6B/merges.txt",
        "Qwen3-Embedding-0.6B/model.safetensors",
        "Qwen3-Embedding-0.6B/special_tokens_map.json",
        "Qwen3-Embedding-0.6B/tokenizer.json",
        "Qwen3-Embedding-0.6B/tokenizer_config.json",
        "Qwen3-Embedding-0.6B/vocab.json",
        "acestep-5Hz-lm-1.7B/added_tokens.json",
        "acestep-5Hz-lm-1.7B/chat_template.jinja",
        "acestep-5Hz-lm-1.7B/config.json",
        "acestep-5Hz-lm-1.7B/merges.txt",
        "acestep-5Hz-lm-1.7B/model.safetensors",
        "acestep-5Hz-lm-1.7B/special_tokens_map.json",
        "acestep-5Hz-lm-1.7B/tokenizer.json",
        "acestep-5Hz-lm-1.7B/tokenizer_config.json",
        "acestep-5Hz-lm-1.7B/vocab.json",
        "acestep-v15-turbo/config.json",
        "acestep-v15-turbo/configuration_acestep_v15.py",
        "acestep-v15-turbo/model.safetensors",
        "acestep-v15-turbo/modeling_acestep_v15_turbo.py",
        "acestep-v15-turbo/silence_latent.pt",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ],
}
# The turbo and the XL share the text encoder and the VAE. The XL diffusion
# weights are a second download. Both are MIT.
_ACE_MAIN = "ACE-Step/Ace-Step1.5"
_ACE_MAIN_REVISION = "19671f406d603126926c1b7e2adc169acbcade22"
_ACE_XL = "ACE-Step/acestep-v15-xl-turbo"
_ACE_Q4 = "Serveurperso/ACE-Step-1.5-GGUF"
_Q4_FILES = (
    "acestep-v15-turbo-Q4_K_M.gguf",
    "Qwen3-Embedding-0.6B-Q8_0.gguf",
    "vae-BF16.gguf",
    "acestep-5Hz-lm-0.6B-Q8_0.gguf",
)
_XL_FILES = (
    "config.json",
    "configuration_acestep_v15.py",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
    "model.safetensors.index.json",
    "modeling_acestep_v15_xl_turbo.py",
    "silence_latent.pt",
)


def _ace_shared(name: str) -> bool:
    return name == "config.json" or name.startswith("Qwen3-Embedding-0.6B/") or name.startswith("vae/")


def _music_specs() -> dict[str, dict]:
    turbo_files = tuple((name, _ACE_MAIN, name) for name in _MUSIC_FILES[_ACE_MAIN])
    shared = tuple((name, _ACE_MAIN, name) for name in _MUSIC_FILES[_ACE_MAIN] if _ace_shared(name))
    xl_files = shared + tuple(
        (f"acestep-v15-xl-turbo/{name}", _ACE_XL, name) for name in _XL_FILES
    )
    return {
        _ACE_MAIN: {
            "id": "ace-step",
            "name": "ACE-Step 1.5",
            "files": turbo_files,
        },
        _ACE_XL: {
            "id": "ace-step-xl",
            "name": "ACE-Step 1.5 XL",
            "files": xl_files,
        },
        _ACE_Q4: {
            "id": "ace-step-q4",
            "name": "ACE-Step 1.5 Q4",
            "files": tuple((f"ace-step-q4/{name}", _ACE_Q4, name) for name in _Q4_FILES),
        },
    }
_SKIP_REPO_FILES = {".gitattributes", "README.md", "LICENSE", "LICENSE.md", "NOTICE.md"}
_MOE_CACHE: dict[tuple[str, int, int], bool] = {}
# Ids already saved by the game. A new file gets an id from its filename.
# Older filenames of a seat map to the same id, so a saved list picks up the
# file and the note that the game now ships.
_KNOWN_IDS = {
    # Kept so a saved Falcon row still parses as the retired seat.
    "Falcon-H1-0.5B-Instruct-Q4_K_M.gguf": "falcon-h1-0.5b",
    "granite-4.1-3b-Q3_K_M.gguf": "granite-4.1-3b",
    "LFM2.5-2.6B-Q4_K_M.gguf": "granite-4.1-3b",
    "Mistral-7B-Instruct-v0.3-Q2_K.gguf": "mistral-7b-v0.3",
    "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf": "mistral-7b-v0.3",
    "Qwen3.5-text-9B-Q4_K_M.gguf": "qwen35-9b",
    "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf": "qwen36-35b",
    "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf": "qwen36-35b",
    "Qwen3.6-35B-A3B-UD-IQ1_M.gguf": "qwen36-35b",
    "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf": "qwen4-35b",
    "flux-2-klein-4b-Q8_0.gguf": "flux2-klein",
    "flux-2-klein-4b-Q4_K_M.gguf": "flux2-klein",
    "flux-3-image-klein-UD-Q4_K_XL.gguf": "flux3-klein",
    "anima-preview3-base-Q4_K_M.gguf": "anima",
    "Anima-base-v1.0-Turbo-AIO-Q4_K.gguf": "anima-aio",
    "anima-turbo-v1.0-Q4_K_M.gguf": "anima-turbo",
    "minit2i-b.safetensors": "minit2i-b",
    "minit2i-b-16": "minit2i-b",
    "z_image_turbo-Q4_K.gguf": "z-image-turbo",
    "qwen-image-2.1-turbo-Q3_K.gguf": "qwen-image-2.1-turbo",
    "qwen-image-2.1-turbo-Q6_K.gguf": "qwen-image-2.1-turbo",
    "t3_turbo_v1.safetensors": "chatterbox",
}
# Seats the game used to ship. A saved row with one of these ids is removed.
_RETIRED_IDS = {"falcon-h1-0.5b", "qwen36-35b"}


def parse_source(text: str) -> tuple[str, str, str]:
    """owner/repo@revision/file, owner/repo@revision, or a huggingface.co resolve URL.

    The filename is empty when the entry points at the whole repo.
    """
    text = text.strip()
    web = _HF_URL.fullmatch(text)
    if web:
        return web.group(1), web.group(2), web.group(3)
    match = _SOURCE.fullmatch(text)
    if not match:
        raise ValueError(f"model entry should look like owner/repo@revision/file, not {text!r}")
    repo, revision, filename = match.groups()
    return repo, revision or "main", filename or ""


def gguf_is_moe(path: Path) -> bool:
    """Read the GGUF header. An expert count, or an architecture named moe, means experts."""
    try:
        stat = path.stat()
    except OSError:
        return False
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _MOE_CACHE.get(key)
    if cached is not None:
        return cached
    import struct

    found = False
    try:
        with path.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("not gguf")
            handle.read(4)
            handle.read(8)
            pairs = struct.unpack("<Q", handle.read(8))[0]
            architecture = ""
            for _ in range(pairs):
                if handle.tell() > 8_000_000:
                    break
                length = struct.unpack("<Q", handle.read(8))[0]
                name = handle.read(length).decode("utf-8", "replace")
                kind = struct.unpack("<I", handle.read(4))[0]
                if name == "general.architecture" and kind == 8:
                    architecture = _read_gguf_string(handle)
                elif name.endswith("expert_count") and kind in {4, 5, 10, 11}:
                    raw = handle.read(8 if kind in {10, 11} else 4)
                    count = struct.unpack("<Q" if kind in {10, 11} else "<I", raw)[0]
                    if count > 1:
                        found = True
                else:
                    _skip_gguf_value(handle, kind)
    except (OSError, ValueError, struct.error):
        found = False
    else:
        if not found and architecture.lower().endswith("moe"):
            found = True
    _MOE_CACHE[key] = found
    return found


def _read_gguf_string(handle) -> str:
    import struct

    length = struct.unpack("<Q", handle.read(8))[0]
    return handle.read(length).decode("utf-8", "replace")


def _skip_gguf_value(handle, kind: int) -> None:
    import struct

    if kind == 8:
        length = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(length, 1)
        return
    if kind == 9:
        element = struct.unpack("<I", handle.read(4))[0]
        count = struct.unpack("<Q", handle.read(8))[0]
        for _ in range(count):
            _skip_gguf_value(handle, element)
        return
    widths = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
    width = widths.get(kind)
    if width is None:
        raise ValueError(f"unknown gguf type {kind}")
    handle.seek(width, 1)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _path_parts(filename: str) -> tuple[str, ...]:
    path = Path(filename)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"model path should stay inside its repo, not {filename!r}")
    return path.parts


def _identity_stem(repo: str, filename: str) -> str:
    """The part of a published path that distinguishes this file from another."""
    parts = _path_parts(filename)
    candidates = [Path(parts[-1]).stem, *reversed(parts[:-1]), repo.split("/")[-1]]
    for candidate in candidates:
        if candidate and candidate.lower() not in _GENERIC:
            return candidate
    return repo.split("/")[-1] or Path(parts[-1]).stem


def _model_id(repo: str, filename: str) -> str:
    """Stable id parsed from the published path. A known older name keeps its seat."""
    identity = _identity_stem(repo, filename)
    for key in (Path(filename).name, identity):
        found = _KNOWN_IDS.get(key)
        if found:
            return found
    return _slug(identity)


def _stored_name(repo: str, filename: str) -> str:
    """Where a download sits. The published file name is kept.

    A distinctive file keeps that name. A generic name such as model.safetensors
    keeps the published folders too, so two of them do not overwrite each other.
    """
    parts = _path_parts(filename)
    if repo.split("/")[-1].lower() == "voxcpm2":
        return str(Path("VoxCPM2") / parts[-1])
    if Path(parts[-1]).stem.lower() not in _GENERIC:
        return parts[-1]
    if len(parts) == 1:
        return str(Path(repo.split("/")[-1]) / parts[0])
    return str(Path(*parts))


def _named_stem(path: Path) -> str:
    stem = path.name if path.suffix == "" else path.stem
    cursor = path
    while not stem or stem.lower() in _GENERIC:
        parent = cursor.parent
        if parent == cursor or not parent.name:
            break
        cursor = parent
        stem = cursor.name
    return stem


def _file_from_source(source: str, role: str, root: Path) -> ModelFile:
    repo, revision, filename = parse_source(source)
    folder = _PLACE.get(role, f"vendor/models/{role}")
    return ModelFile(
        path=root / folder / _stored_name(repo, filename),
        repo=repo,
        filename=filename,
        revision=revision,
        sha256="",
        expected=0,
    )


def _words(text: str) -> str:
    """Split a file name into words, and keep version numbers such as 3.5 whole."""
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\0", text)
    tokens = [token for token in re.split(r"[^0-9A-Za-z\0]+", protected) if token]
    words = []
    for token in tokens:
        token = token.replace("\0", ".")
        words.append(token[:1].upper() + token[1:])
    return " ".join(words)


_QUANT = re.compile(r"(?i)(?:IQ|Q)\d+(?:[._]\d+)?(?:_[A-Za-z0-9]+)*")


def _alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _repo_base(repo: str) -> str:
    leaf = repo.split("/")[-1]
    return re.sub(r"(?i)[-_]gguf$", "", leaf)


def _format_token(token: str) -> str:
    if not token or token.lower() == "gguf":
        return ""
    if re.fullmatch(r"\d+(?:\.\d+)?b", token, re.IGNORECASE):
        return token[:-1] + "B"
    if re.fullmatch(r"v\d+(?:\.\d+)*", token, re.IGNORECASE):
        return "v" + token[1:]
    if len(token) == 1 and token.isalpha():
        return token.upper()
    if token.islower() and token.isalpha():
        return token[:1].upper() + token[1:]
    return token


def _keep_hyphen(left: str, right: str) -> bool:
    """Keep a hyphenated name such as Qwen-Image. Split a lowercase word or a size off with a space."""
    if not left or not right:
        return False
    if left[0].isdigit() or right[0].isdigit() or right.islower() or right.isupper():
        return False
    if len(right) == 1 and right.isalpha():
        return False
    return bool(re.search(r"[A-Za-z]", left) and re.search(r"[A-Za-z]", right))


def _pretty(shown: str, quant: str) -> str:
    parts = re.split(r"([_-])", shown)
    words: list[str] = []
    index = 0
    while index < len(parts):
        raw = parts[index]
        separator = parts[index + 1] if index + 1 < len(parts) else ""
        word = _format_token(raw)
        if word:
            if words and separator == "-" and _keep_hyphen(words[-1], raw):
                words[-1] = words[-1] + "-" + word
            else:
                words.append(word)
        index += 2
    if quant:
        words.append(quant.upper().replace("-", "_"))
    return " ".join(words)


def _display_name(repo: str, filename: str) -> str:
    """The name and quant already present in a Hugging Face target.

    A name in models.json overrides this. The published spelling wins when the
    file is the same weights under a different separator, and a quant such as
    Q4_K_M stays in one piece.
    """
    identity = _identity_stem(repo, filename) if filename else _repo_base(repo)
    found = list(_QUANT.finditer(identity))
    if found:
        match = found[-1]
        body = identity[: match.start()].strip("-_")
        quant = identity[match.start() : match.end()]
    else:
        body, quant = identity, ""
    base = _repo_base(repo)
    base_key = _alnum(base)
    body_key = _alnum(body)
    if base_key and body_key.startswith(base_key):
        consumed = 0
        cut = len(body)
        for index, char in enumerate(body):
            if char.isalnum():
                consumed += 1
            if consumed >= len(base_key):
                cut = index + 1
                break
        shown = base + body[cut:]
    else:
        shown = body or base
    return _pretty(shown, quant) or _pretty(base, "")


def _file_from(entry: dict, root: Path) -> ModelFile:
    return ModelFile(
        path=_resolve(root, str(entry.get("path") or "")),
        repo=str(entry.get("repo") or "").strip(),
        filename=str(entry.get("filename") or "").strip(),
        revision=str(entry.get("revision") or "main").strip() or "main",
        sha256=str(entry.get("sha256") or "").strip().lower(),
        expected=_as_int(entry.get("bytes")),
    )


def _sources(entry: dict) -> list[str]:
    raw = entry.get("file")
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def _model_from(role: str, entry: dict, root: Path) -> CatalogModel:
    if not isinstance(entry, dict):
        raise ValueError(f"models.json [[{role}]] entry is not a table")
    sources = _sources(entry)
    parts = entry.get("part")
    if sources:
        files = [_file_from_source(source, role, root) for source in sources]
    elif isinstance(parts, list) and parts:
        files = [_file_from(part, root) for part in parts if isinstance(part, dict)]
    elif str(entry.get("path") or "").strip():
        files = [_file_from(entry, root)]
    else:
        files = []
    engine = str(entry.get("engine") or "").strip()
    if not engine and any("chatterbox" in item.repo.lower() for item in files):
        engine = "chatterbox"
    builtin = bool(entry.get("builtin")) or engine in {"none", "sapi"}
    if builtin:
        files = []
    first = files[0].path.name if files else ""
    model_id = str(entry.get("id") or "").strip()
    if not model_id:
        if engine == "none":
            model_id = "none"
        elif engine == "espeak":
            model_id = "espeak"
        elif engine == "kokoro":
            model_id = "kokoro"
        elif engine == "supertonic":
            model_id = "supertonic"
        elif first:
            model_id = _KNOWN_IDS.get(first) or re.sub(r"[^a-z0-9]+", "-", Path(first).stem.lower()).strip("-")
    name = str(entry.get("name") or "").strip()
    if not name:
        if engine == "none":
            name = "None"
        elif engine == "espeak":
            name = "eSpeak NG"
        elif engine == "kokoro":
            name = "Kokoro"
        elif engine == "supertonic":
            name = "Supertonic 3"
        elif len(files) > 1 and files[0].repo:
            name = _words(files[0].repo.split("/")[-1])
        else:
            name = model_id or "Model"
    if not model_id or not name:
        raise ValueError(f"models.json [[{role}]] needs a file, or a name")
    if not files and not builtin and not str(entry.get("path") or "").strip():
        raise ValueError(f"models.json [[{role}.{model_id}]] needs a file")
    kind = str(entry.get("kind") or "").strip()
    if not kind:
        if role == "image":
            kind = "image"
        elif role == "voice":
            kind = "voice"
        else:
            kind = "dense"
    steps = _as_int(entry.get("steps"), 4 if role == "image" else 0)
    exe_raw = str(entry.get("exe") or "").strip()
    return CatalogModel(
        id=model_id,
        role=role,
        name=name,
        quant=str(entry.get("quant") or "").strip(),
        kind=kind,
        files=files,
        expected=_as_int(entry.get("bytes")),
        cpu_only=bool(entry.get("cpu_only")) or engine in {"kokoro", "supertonic", "espeak"},
        splits=engine != "chatterbox" and model_id != "ace-step-q4",
        steps=steps,
        engine=engine,
        exe=_resolve(root, exe_raw) if exe_raw else None,
        folder=bool(entry.get("folder")) or engine in {"kokoro", "supertonic", "espeak"},
        builtin=builtin,
        tag=_comment(entry),
        temperature=_temperature(entry),
        remind=_remind(entry),
        draft=_draft(entry),
        ngram=_ngram(entry),
        line=_line(entry),
    )


def _comment(entry: dict) -> str:
    return str(entry.get("comment") or "").strip()


def _ngram(entry: dict) -> bool:
    """True when this seat drafts from phrases it has already written."""
    value = entry.get("ngram", False)
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes"}
    return bool(value)


def _line(entry: dict) -> str:
    """A shorter director sentence for this seat. Blank keeps the shared one."""
    return str(entry.get("line") or "").strip()


def _remind(entry: dict) -> bool:
    value = entry.get("remind", False)
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes"}
    return bool(value)


def _draft(entry: dict) -> int:
    """How many tokens the draft head may guess. Zero means the seat has no head."""
    try:
        depth = int(entry.get("draft") or 0)
    except (TypeError, ValueError):
        return 0
    return depth if depth > 0 else 0


def _temperature(entry: dict) -> float | None:
    """A scene temperature for this model. Missing means the temperatures in story.json."""
    if "temperature" not in entry or entry.get("temperature") is None:
        return None
    try:
        value = float(entry["temperature"])
    except (TypeError, ValueError):
        raise ValueError("temperature should be a number") from None
    if not 0 <= value <= 2:
        raise ValueError("temperature should be from 0 to 2")
    return value


def _builtin(role: str, model_id: str, name: str, engine: str, comment: str = "") -> CatalogModel:
    return CatalogModel(
        id=model_id,
        role=role,
        name=name,
        quant="",
        kind=role,
        files=[],
        expected=0,
        cpu_only=engine == "sapi",
        steps=0,
        engine=engine,
        exe=None,
        folder=False,
        builtin=True,
        tag=comment,
    )


def repo_weight_files(names: list[str]) -> list[str]:
    """Files that belong to a voice repo. Prefer the meanflow decoder when both are published."""
    kept = []
    for name in names:
        base = Path(name).name
        if base in _SKIP_REPO_FILES or name.startswith("."):
            continue
        kept.append(name)
    if any(Path(name).name == "s3gen_meanflow.safetensors" for name in kept):
        kept = [name for name in kept if Path(name).name != "s3gen.safetensors"]
    return kept


def _card(repo: str, root: Path) -> dict | None:
    cache = root / "vendor" / "models" / "hf-cache" / (repo.replace("/", "__") + ".json")
    if cache.is_file():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    try:
        response = httpx.get(
            f"https://huggingface.co/api/models/{repo}",
            headers={"User-Agent": _USER_AGENT},
            timeout=15,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, json.JSONDecodeError, ValueError):
        return None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass
    return data


def _base_models(card: dict) -> list[str]:
    raw = (card.get("cardData") or {}).get("base_model") or []
    if isinstance(raw, str):
        raw = [raw]
    return [str(item) for item in raw if str(item).strip()]


_SOURCES = {"hf", "kokoro", "supertonic", "espeak", "windows", "none"}


def _entry_model(entry: dict, root: Path) -> CatalogModel:
    if not isinstance(entry, dict):
        raise ValueError("models.json models entries are objects with source and target")
    kind = str(entry.get("source") or "").strip().lower()
    if kind not in _SOURCES:
        raise ValueError(f"model source should be hf, kokoro, supertonic, espeak, windows, or none, not {kind!r}")
    target = str(entry.get("target") or "").strip()
    if not target:
        raise ValueError(f"a {kind} model needs a target")
    if kind == "windows":
        return _builtin("voice", "plain", target, "sapi", _comment(entry))
    if kind == "none":
        if target not in {"image", "voice", "music"}:
            raise ValueError("none target is image, voice, or music")
        return _builtin(target, "none", "None", "none", _comment(entry))
    if kind == "kokoro":
        path = _resolve(root, target)
        return CatalogModel(
            id="kokoro",
            role="voice",
            name="Kokoro",
            quant="",
            kind="voice",
            files=[ModelFile(path, "", "", "main", "", 0)],
            expected=0,
            cpu_only=True,
            steps=0,
            engine="kokoro",
            exe=None,
            folder=True,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
        )
    if kind == "espeak":
        path = _resolve(root, target)
        return CatalogModel(
            id="espeak",
            role="voice",
            name="eSpeak NG",
            quant="",
            kind="voice",
            files=[ModelFile(path, "", "", "main", "", 0)],
            expected=0,
            cpu_only=True,
            steps=0,
            engine="espeak",
            exe=None,
            folder=True,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
        )
    if kind == "supertonic":
        path = _resolve(root, target)
        return CatalogModel(
            id="supertonic",
            role="voice",
            name="Supertonic 3",
            quant="int8",
            kind="voice",
            files=[ModelFile(path, "", "", "main", "", 0)],
            expected=0,
            cpu_only=True,
            steps=0,
            engine="supertonic",
            exe=None,
            folder=True,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
        )
    repo, revision, filename = parse_source(target)
    page_repo = repo
    page = _PAGE.get(repo)
    card = None
    if page is None and repo not in _VOICE_FILES and repo not in _music_specs():
        card = _card(repo, root)
        if card is not None:
            for base in _base_models(card):
                page = _PAGE.get(base)
                if page is not None:
                    page_repo = base
                    break
    if page is not None and filename:
        steps, extras = page
        files = [_file_from_source(f"{repo}@{revision}/{filename}", "image", root)]
        files.extend(_file_from_source(extra, "image", root) for extra in extras)
        model_id = _model_id(repo, filename)
        label = str(entry.get("name") or "").strip()
        return CatalogModel(
            id=model_id,
            role="image",
            name=label or _display_name(repo, filename),
            quant="",
            kind="image",
            files=files,
            expected=0,
            cpu_only=False,
            steps=_image_steps(entry, steps),
            engine="",
            exe=None,
            folder=False,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
            cfg=_image_cfg(entry),
            encoder=_ENCODER.get(page_repo, "llm"),
            label=label,
            carries=_image_reuse(entry, page_repo),
            flags=_FLAGS.get(page_repo, ()),
            sampler=_SAMPLER.get(page_repo, "euler"),
        )
    music = _music_specs().get(repo)
    if music is not None and not filename:
        files = []
        for local, file_repo, file_name in music["files"]:
            file_rev = revision or "main"
            if file_repo != repo:
                file_rev = _ACE_MAIN_REVISION
            files.append(
                ModelFile(
                    path=root / _PLACE["music"] / local,
                    repo=file_repo,
                    filename=file_name,
                    revision=file_rev,
                    sha256="",
                    expected=0,
                )
            )
        label = str(entry.get("name") or "").strip() or music["name"]
        return CatalogModel(
            id=music["id"],
            role="music",
            name=label,
            quant="",
            kind="music",
            files=files,
            expected=0,
            cpu_only=False,
            steps=0,
            engine="acestep",
            exe=None,
            folder=False,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
            label=label,
            splits=music["id"] != "ace-step-q4",
        )
    voice_names = _VOICE_FILES.get(repo)
    pipeline = str((card or {}).get("pipeline_tag") or "")
    if voice_names is not None or (not filename and pipeline == "text-to-speech"):
        if voice_names is None and card is not None:
            voice_names = repo_weight_files([item.get("rfilename", "") for item in card.get("siblings") or []])
        voice_names = voice_names or []
        files = [
            _file_from_source(f"{repo}@{revision}/{name}", "voice", root)
            for name in voice_names
        ]
        if not files:
            raise ValueError(f"{repo} has no voice files")
        model_id = _KNOWN_IDS.get(files[0].path.name) or re.sub(r"[^a-z0-9]+", "-", repo.split("/")[-1].lower()).strip("-")
        return CatalogModel(
            id=model_id,
            role="voice",
            name=_words(repo.split("/")[-1]),
            quant="",
            kind="voice",
            files=files,
            expected=0,
            cpu_only=False,
            steps=0,
            engine=_VOICE_IDS.get(repo, ""),
            splits=repo not in _VOICE_IDS,
            exe=None,
            folder=False,
            builtin=False,
            tag=_comment(entry),
            temperature=_temperature(entry),
            remind=_remind(entry),
        )
    if not filename:
        raise ValueError(f"{repo} needs a filename")
    files = [_file_from_source(f"{repo}@{revision}/{filename}", "text", root)]
    ple = str(entry.get("ple") or "").strip()
    if ple:
        table = _file_from_source(ple, "text", root)
        table.resident = False
        files.append(table)
    model_id = _model_id(repo, filename)
    label = str(entry.get("name") or "").strip()
    return CatalogModel(
        id=model_id,
        role="text",
        name=label or _display_name(repo, filename),
        quant="",
        kind="dense",
        files=files,
        expected=0,
        cpu_only=False,
        steps=0,
        engine="",
        exe=None,
        folder=False,
        builtin=False,
        tag=_comment(entry),
        temperature=_temperature(entry),
        remind=_remind(entry),
        draft=_draft(entry),
        ngram=_ngram(entry),
        label=label,
        line=_line(entry),
    )


def parse_catalog(data: dict, root: Path) -> list[CatalogModel]:
    if not isinstance(data, dict):
        raise ValueError("models.json is not an object")
    found: list[CatalogModel] = []
    rows = data.get("models")
    if rows is None:
        rows = data.get("modelList")
    if isinstance(rows, list):
        grouped: dict[str, list[CatalogModel]] = {role: [] for role in ROLES}
        for entry in rows:
            if not isinstance(entry, dict):
                raise ValueError("models.json models entries are objects with source and target")
            item = _entry_model(entry, root)
            grouped[item.role].append(item)
        for role in ROLES:
            found.extend(grouped[role])
    for role in ROLES:
        rows = data.get(role)
        if rows is None:
            continue
        if isinstance(rows, dict):
            raise ValueError(f"models.json [{role}] should be a list of [[{role}]] models")
        if not isinstance(rows, list):
            raise ValueError(f"models.json [{role}] could not be read")
        for entry in rows:
            if isinstance(entry, str):
                entry = {"file": entry}
            found.append(_model_from(role, entry, root))
    if not found:
        raise ValueError("models.json has no models")
    return found


def seat_id(entry: dict) -> str | None:
    """The stable id of a shipped seat, or None when the player added this model."""
    if not isinstance(entry, dict):
        return None
    kind = str(entry.get("source") or "").strip().lower()
    target = str(entry.get("target") or "").strip()
    if kind == "windows":
        # The instant seat this file used to ship as Microsoft George.
        return "espeak"
    if kind == "espeak":
        return "espeak"
    if kind == "none":
        return "none:" + target
    if kind == "kokoro":
        # The narration seat this file used to ship. A saved row is the same seat.
        return "supertonic"
    if kind == "supertonic":
        return "supertonic"
    if kind != "hf" or not target:
        return None
    try:
        repo, _revision, filename = parse_source(target)
    except ValueError:
        return None
    music = _music_specs().get(repo)
    if not filename and music is not None:
        return music["id"]
    if filename:
        return _model_id(repo, filename)
    if repo in _VOICE_IDS:
        return _VOICE_IDS[repo]
    return None


def _public_entry(entry: dict) -> dict:
    ordered = {"source": entry["source"], "target": entry["target"]}
    name = str(entry.get("name") or "").strip()
    if name:
        ordered["name"] = name
    comment = str(entry.get("comment") or "").strip()
    if comment:
        ordered["comment"] = comment
    if "steps" in entry and entry["steps"] is not None:
        ordered["steps"] = entry["steps"]
    if "cfg" in entry and entry["cfg"] is not None:
        ordered["cfg"] = entry["cfg"]
    if isinstance(entry.get("reuse"), bool):
        ordered["reuse"] = entry["reuse"]
    if "temperature" in entry:
        ordered["temperature"] = entry["temperature"]
    if entry.get("remind"):
        ordered["remind"] = True
    if entry.get("ngram"):
        ordered["ngram"] = True
    line = str(entry.get("line") or "").strip()
    if line:
        ordered["line"] = line
    if entry.get("draft"):
        ordered["draft"] = int(entry["draft"])
    ple = str(entry.get("ple") or "").strip()
    if ple:
        ordered["ple"] = ple
    return ordered


def _model_list(path: Path) -> list | None:
    """The models list, an empty list when the file is missing, or None when it cannot be read."""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log.warning("models.json could not be read; leaving it alone")
        return None
    if not isinstance(data, dict):
        log.warning("models.json is not an object; leaving it alone")
        return None
    rows = data.get("models")
    if rows is None:
        log.warning("models.json has no models list; leaving it alone")
        return None
    if not isinstance(rows, list):
        log.warning("models.json models is not a list; leaving it alone")
        return None
    return rows


def _merge_catalog(existing: list, baked: list[dict]) -> list[dict]:
    """Shipped seats come from the catalog. A model the player added stays after them.

    A shipped seat is recognized by its parsed id, including an older filename
    of that same seat. A retired seat is dropped. Anything else is the player's
    and is left in place.
    """
    merged: list[dict] = []
    shipped: set[str] = set()
    for entry in baked:
        ident = seat_id(entry)
        if not ident:
            raise ValueError(f"shipped model has no stable id: {entry.get('target')}")
        shipped.add(ident)
        merged.append(entry)
    for entry in existing:
        if not isinstance(entry, dict):
            continue
        ident = seat_id(entry)
        if ident in _RETIRED_IDS:
            continue
        if ident is None or ident not in shipped:
            merged.append(entry)
    return merged


class ModelLibrary:
    def __init__(self, root: Path, template: Path | None = None):
        self.root = root
        self.template = template
        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._state = {
            "downloading": False,
            "error": False,
            "message": "",
            "label": "",
            "received": 0,
            "total": 0,
            "role": "",
            "model": "",
            "models": [],
            "jobs": [],
        }

    def file(self) -> Path:
        return self.root / "models.json"

    def sync_shipped(self, catalog: list[dict]) -> None:
        """Write the shipped seats into models.json.

        A model the player added stays at the end. A shipped seat is replaced,
        including an older filename of that same seat, so the file and the note
        stay the ones in the catalog.
        """
        dest = self.file()
        baked = [_public_entry(item) for item in catalog]
        existing = _model_list(dest)
        if existing is None:
            return
        merged = _merge_catalog(existing, baked)
        text = json.dumps({"models": merged}, indent=2) + "\n"
        try:
            if dest.is_file() and dest.read_text(encoding="utf-8") == text:
                return
        except OSError:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        log.info("wrote %s", dest)

    def ensure_file(self) -> None:
        dest = self.file()
        if dest.is_file():
            return
        if self.template is None or not self.template.is_file():
            log.error("models.json is missing and there is no built-in copy to write")
            return
        if self.template.resolve() == dest.resolve():
            return
        dest.write_text(self.template.read_text(encoding="utf-8"), encoding="utf-8")
        log.info("wrote %s", dest)

    def catalog(self) -> list[CatalogModel]:
        self.ensure_file()
        path = self.file()
        source = path if path.is_file() else self.template
        if source is None or not source.is_file():
            return []
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
            return parse_catalog(data, self.root)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            log.error("models.json: %s", exc)
            self._set(error=True, message="models.json could not be read. See neuralcomic.log.")
            return []

    def default(self, role: str) -> CatalogModel:
        items = [item for item in self.catalog() if item.role == role]
        if not items:
            raise KeyError(role)
        wanted = DEFAULT_IDS.get(role)
        for item in items:
            if item.id == wanted:
                return item
        return items[0]

    def path(self, role: str) -> Path:
        entry = self.default(role)
        if not entry.paths:
            raise ValueError(f"models.json [[{role}]] needs a path")
        return entry.paths[0]

    def ready(self, role: str) -> bool:
        try:
            return self.default(role).present
        except KeyError:
            return False

    def by_id(self, role: str, model_id: str) -> CatalogModel:
        for item in self.catalog():
            if item.role == role and item.id == model_id:
                return item
        raise KeyError(model_id)

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _set(self, **values) -> None:
        with self._lock:
            self._state.update(values)

    def delete_entry(self, entry: CatalogModel) -> None:
        """Remove a downloaded weight file. Leaves bundled tools and voices alone."""
        paths = entry.removable_files()
        if not paths:
            raise ValueError("There is nothing to remove.")
        root = self.root.resolve()
        shared = set()
        for other in self.catalog():
            if other.role == entry.role and other.id == entry.id:
                continue
            for item in other.files:
                if item.path.is_file():
                    shared.add(item.path.resolve())
        removed = False
        for path in paths:
            resolved = path.resolve()
            if root != resolved and root not in resolved.parents:
                raise ValueError("That file is not a downloaded model.")
            if resolved in shared:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed = True
            log.info("removed %s", path)
        if not removed:
            raise ValueError("There is nothing to remove.")

    def can_remove(self, entry: CatalogModel) -> bool:
        paths = entry.removable_files()
        if not paths:
            return False
        shared = set()
        for other in self.catalog():
            if other.role == entry.role and other.id == entry.id:
                continue
            for item in other.files:
                shared.add(item.path.resolve())
        return any(path.resolve() not in shared for path in paths)

    def download_entries(self, entries: list[CatalogModel]) -> None:
        """Download every missing file in one job.

        The bar's total is the size of all of those files, so it does not
        restart when the next model starts.
        """
        jobs = [(entry, item) for entry in entries for item in entry.missing_files()]
        if not jobs:
            self._set(downloading=False, message="")
            return
        planned = planned_download_bytes(entries)
        names = []
        for entry, _item in jobs:
            if entry.name not in names:
                names.append(entry.name)
        label = join_names(names)
        self._set(
            downloading=True,
            error=False,
            role=jobs[0][0].role,
            model=jobs[0][0].id,
            models=[entry.id for entry in entries],
            label=label,
            received=0,
            total=planned,
            message=f"Downloading {label}",
        )
        completed = 0
        try:
            for entry, item in jobs:
                url = huggingface_url(item.repo, item.revision, item.filename)
                log.info("downloading %s from %s", item.path.name, url)

                def on_progress(received: int, total: int, done: int = completed) -> None:
                    overall = done + received
                    overall_total = max(planned, done + total) if total else max(planned, overall)
                    if overall_total:
                        message = f"Downloading {label}, {_size(overall)} of {_size(overall_total)}"
                    else:
                        message = f"Downloading {label}, {_size(overall)}"
                    self._set(
                        downloading=True,
                        error=False,
                        role=entry.role,
                        model=entry.id,
                        label=label,
                        received=overall,
                        total=overall_total,
                        message=message,
                    )

                download_file(url, item.path, on_progress=on_progress, sha256=item.sha256)
                if not item.ready():
                    raise RuntimeError(f"{item.path.name} is not a usable model file")
                completed += item.path.stat().st_size
                log.info("ready %s", item.path)
        except Exception:
            log.exception("download failed for %s", label)
            self._set(downloading=False, error=True, message=f"Could not download {label}. See neuralcomic.log.")
            raise
        finally:
            with self._lock:
                if self._state["downloading"]:
                    self._state["downloading"] = False
                    if not self._state["error"]:
                        self._state["message"] = ""

    def download_model_files(self, entry: CatalogModel, on_progress, should_stop=None) -> None:
        """Download this model's missing files. The caller owns the queue and the bar."""
        if should_stop and should_stop():
            raise DownloadCancelled()
        missing = entry.missing_files()
        if not missing:
            on_progress(0, 0)
            return
        planned = planned_download_bytes([entry])
        completed = 0
        for item in missing:
            if should_stop and should_stop():
                raise DownloadCancelled()
            url = huggingface_url(item.repo, item.revision, item.filename)
            log.info("downloading %s from %s", item.path.name, url)

            def report(received: int, total: int, done: int = completed) -> None:
                overall = done + received
                overall_total = max(planned, done + total) if total else max(planned, overall)
                on_progress(overall, overall_total)

            download_file(url, item.path, on_progress=report, should_stop=should_stop, sha256=item.sha256)
            if not item.ready():
                raise RuntimeError(f"{item.path.name} is not a usable model file")
            completed += item.path.stat().st_size
            log.info("ready %s", item.path)

    def download_entry(self, entry: CatalogModel) -> None:
        missing = entry.missing_files()
        if not missing:
            self._set(downloading=False, message="")
            return
        self._set(
            downloading=True,
            error=False,
            role=entry.role,
            model=entry.id,
            label=entry.name,
            received=0,
            total=0,
            message=f"Downloading {entry.name}",
        )
        completed = 0
        try:
            for item in missing:
                url = huggingface_url(item.repo, item.revision, item.filename)
                log.info("downloading %s from %s", item.path.name, url)

                def on_progress(received: int, total: int, done: int = completed) -> None:
                    overall = done + received
                    overall_total = done + total if total else 0
                    if overall_total:
                        message = f"Downloading {entry.name}, {_size(overall)} of {_size(overall_total)}"
                    else:
                        message = f"Downloading {entry.name}, {_size(overall)}"
                    self._set(
                        downloading=True,
                        error=False,
                        label=entry.name,
                        received=overall,
                        total=overall_total,
                        message=message,
                    )

                download_file(url, item.path, on_progress=on_progress, sha256=item.sha256)
                if not item.ready():
                    raise RuntimeError(f"{item.path.name} is not a usable model file")
                completed += item.path.stat().st_size
                log.info("ready %s", item.path)
        except Exception:
            log.exception("download failed for %s", entry.name)
            self._set(downloading=False, error=True, message=f"Could not download {entry.name}. See neuralcomic.log.")
            raise
        finally:
            with self._lock:
                if self._state["downloading"]:
                    self._state["downloading"] = False
                    if not self._state["error"]:
                        self._state["message"] = ""

def join_names(names: list[str]) -> str:
    if len(names) <= 1:
        return names[0] if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])}, and {names[-1]}"


def planned_download_bytes(entries: list[CatalogModel]) -> int:
    """Published size of every file these models still need."""
    total = 0
    for entry in entries:
        for item in entry.missing_files():
            total += cached_remote_size(item) or item.expected
    return total


_HF_RESOLVE = re.compile(
    r"^https://huggingface\.co/(?P<repo>[^/]+/[^/]+)/resolve/(?P<revision>[^/]+)/(?P<filename>.+)$"
)
_GH_RELEASE = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/releases/download/(?P<tag>[^/]+)/(?P<name>[^/?#]+)$"
)
_GH_LOCK = threading.Lock()
_gh_digests: dict[tuple[str, str, str], dict[str, str] | None] = {}


def _published_sha256(url: str) -> str:
    """Checksum published beside this URL, or empty when the host publishes none.

    A player-supplied link with no published checksum still downloads. A GitHub
    release asset uses the digest on that release. A Hugging Face file uses
    the LFS oid from the file list the size lookup already reads.
    """
    text = (url or "").strip()
    github = _GH_RELEASE.match(text)
    if github:
        return _github_release_sha256(github)
    huggingface = _HF_RESOLVE.match(text.split("?", 1)[0])
    if huggingface:
        return _huggingface_sha256(
            huggingface.group("repo"),
            huggingface.group("revision"),
            huggingface.group("filename"),
        )
    return ""


def _github_release_sha256(match: re.Match[str]) -> str:
    from urllib.parse import unquote

    owner, repo, tag = match.group("owner"), match.group("repo"), unquote(match.group("tag"))
    name = unquote(match.group("name"))
    key = (owner, repo, tag)
    with _GH_LOCK:
        cached = _gh_digests.get(key)
    if cached is None and key not in _gh_digests:
        found: dict[str, str] | None = {}
        api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{quote(tag, safe='')}"
        try:
            response = httpx.get(
                api,
                follow_redirects=True,
                timeout=20,
                headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
            )
            response.raise_for_status()
            body = response.json()
            assets = body.get("assets") if isinstance(body, dict) else None
            if isinstance(assets, list):
                for asset in assets:
                    if not isinstance(asset, dict):
                        continue
                    digest = _normalize_sha256(str(asset.get("digest") or ""))
                    asset_name = str(asset.get("name") or "")
                    if digest and asset_name:
                        found[asset_name] = digest
            else:
                found = None
        except (httpx.HTTPError, ValueError, OSError, TypeError):
            found = None
        with _GH_LOCK:
            _gh_digests[key] = found
        cached = found
    if not cached:
        return ""
    return cached.get(name, "")


def _huggingface_sha256(repo: str, revision: str, filename: str) -> str:
    from urllib.parse import unquote

    filename = unquote(filename)
    item = ModelFile(Path(filename), repo, filename, revision or "main", "", 0)
    cached = cached_remote_hash(item)
    if cached:
        return cached
    try:
        listing = _tree_sizes(repo, revision or "main")
    except (httpx.HTTPError, ValueError, OSError, TypeError):
        return ""
    for path, (size, digest) in listing.items():
        listed = ModelFile(Path(path), repo, path, revision or "main", "", 0)
        remember_remote_size(listed, size)
        remember_remote_hash(listed, digest)
    return cached_remote_hash(item)


class _RangesRefused(Exception):
    """This server sent the whole file when asked for a byte range."""


_owned_xet_cache: Path | None = None


def _prepare_xet_cache() -> None:
    """Keep Xet chunks beside the game, unless the player already chose a folder."""
    global _owned_xet_cache
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if os.environ.get("HF_XET_CACHE"):
        return
    from neuralcomic import config

    folder = config.VENDOR / "hf-xet"
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_CACHE"] = str(folder)
    _owned_xet_cache = folder


def _clear_owned_xet_cache() -> None:
    """The finished file is the copy that stays. Chunks are only for the transfer."""
    if _owned_xet_cache is None or not _owned_xet_cache.is_dir():
        return
    shutil.rmtree(_owned_xet_cache, ignore_errors=True)
    _owned_xet_cache.mkdir(parents=True, exist_ok=True)


def _download_huggingface(
    url: str,
    dest: Path,
    on_progress: Callable[[int, int], None] | None,
    should_stop: Callable[[], bool] | None,
    expected: str,
) -> bool:
    """Fetch one Hugging Face file through their client.

    The client uses Xet when the repo stores the file that way, and ordinary
    HTTP when it does not. A passed-in HTTP client, or any other host, stays
    on the game's own downloader. Returns False when this URL is not handled.
    """
    match = _HF_RESOLVE.match((url or "").strip().split("?", 1)[0])
    if match is None:
        return False
    from urllib.parse import unquote

    _prepare_xet_cache()
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils.tqdm import tqdm as hf_tqdm
    except ImportError:
        log.info("Hugging Face client is missing, using HTTP for %s", dest.name)
        return False
    if should_stop and should_stop():
        raise DownloadCancelled()

    class _FetchBar(hf_tqdm):
        def __init__(self, *args, **kwargs):
            self._received = 0
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            self._emit()

        def update(self, n=1):
            self._received += int(n or 0)
            shown = super().update(n)
            self._emit()
            if should_stop and should_stop():
                raise DownloadCancelled()
            return shown

        def update_transfer(self, n=1):
            return None

        def set_transfer_postfix_str(self, *args, **kwargs):
            return None

        def _emit(self) -> None:
            if on_progress is None:
                return
            total = int(self.total) if self.total else 0
            on_progress(self._received, total)

    repo = match.group("repo")
    revision = unquote(match.group("revision"))
    filename = unquote(match.group("filename"))
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip() or None
    stage = dest.with_name(dest.name + ".hf")
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        try:
            got = Path(hf_hub_download(
                repo,
                filename,
                revision=revision,
                local_dir=stage,
                token=token,
                tqdm_class=_FetchBar,
                library_name="neuralcomic",
                library_version=__version__,
            ))
        except DownloadCancelled:
            raise
        except RuntimeError:
            raise
        except Exception as exc:
            message = str(exc).strip().splitlines()[0] if str(exc).strip() else "The download failed."
            if len(message) > 180:
                message = message[:177] + "..."
            raise RuntimeError(message) from exc
        if should_stop and should_stop():
            raise DownloadCancelled()
        _reject_download(got, dest)
        if expected and _sha256(got) != expected:
            got.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch for {dest.name}")
        dest.unlink(missing_ok=True)
        got.replace(dest)
        _clear_owned_xet_cache()
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return True


def download_file(
    url: str,
    dest: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    client: httpx.Client | None = None,
    should_stop: Callable[[], bool] | None = None,
    sha256: str = "",
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = _normalize_sha256(sha256)
    if not expected and client is None:
        expected = _published_sha256(url)
    # A caller that passes its own client is the HTTP path, including the tests.
    if client is None and _download_huggingface(url, dest, on_progress, should_stop, expected):
        return
    headers = {"User-Agent": _USER_AGENT}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    owns_client = client is None
    if client is None:
        client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(30.0, read=120.0),
            limits=httpx.Limits(max_connections=_PARALLEL_WORKERS, max_keepalive_connections=_PARALLEL_WORKERS),
        )
    try:
        resumed = _parts_state(dest)
        if resumed is not None:
            total, done = resumed
            _download_in_pieces(
                url, dest, total, done, headers, client, on_progress, should_stop, expected, allow_fallback=False,
            )
            return
        folder = _parts_dir(dest)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        split = _download_one_stream(
            url, dest, headers, client, on_progress, should_stop, expected, allow_split=True,
        )
        if split:
            _download_in_pieces(
                url, dest, split, [], headers, client, on_progress, should_stop, expected, allow_fallback=True,
            )
    finally:
        if owns_client:
            client.close()


def _download_one_stream(
    url: str,
    dest: Path,
    headers: dict[str, str],
    client: httpx.Client,
    on_progress: Callable[[int, int], None] | None,
    should_stop: Callable[[], bool] | None,
    expected: str,
    *,
    allow_split: bool,
) -> int:
    """Download on one connection. Returns the file size when it should be split instead."""
    partial = dest.with_name(dest.name + ".part")
    existing = partial.stat().st_size if partial.is_file() else 0
    request_headers = dict(headers)
    if existing:
        request_headers["Range"] = f"bytes={existing}-"
    digest = hashlib.sha256()

    def feed(blob: bytes) -> None:
        if expected:
            digest.update(blob)

    def hash_file(path: Path) -> None:
        with path.open("rb") as handle:
            while True:
                block = handle.read(8 * 1024 * 1024)
                if not block:
                    break
                feed(block)

    with client.stream("GET", url, headers=request_headers) as response:
        if response.status_code == 416 and existing:
            received, total = existing, existing
            if expected:
                hash_file(partial)
        else:
            response.raise_for_status()
            received, total, mode = _resume_state(response, existing)
            if mode == "wb" and partial.exists():
                partial.unlink()
                received = 0
            if allow_split and mode == "wb" and total >= _PARALLEL_MIN and _ranges_ok(response):
                return total
            if mode == "ab" and expected and partial.is_file():
                hash_file(partial)
            with partial.open(mode) as handle:
                if on_progress is not None:
                    on_progress(received, total)
                for chunk in response.iter_bytes(_CHUNK):
                    if should_stop and should_stop():
                        raise DownloadCancelled()
                    if not chunk:
                        continue
                    handle.write(chunk)
                    feed(chunk)
                    if should_stop and should_stop():
                        raise DownloadCancelled()
                    received += len(chunk)
                    if on_progress is not None:
                        on_progress(received, total)
        if total and received != total:
            raise RuntimeError(f"download stopped early ({received} of {total} bytes)")
        if expected and digest.hexdigest() != expected:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch for {dest.name}")
    _reject_download(partial, dest)
    dest.unlink(missing_ok=True)
    partial.replace(dest)
    return 0


def _download_in_pieces(
    url: str,
    dest: Path,
    total: int,
    done: list[int],
    headers: dict[str, str],
    client: httpx.Client,
    on_progress: Callable[[int, int], None] | None,
    should_stop: Callable[[], bool] | None,
    expected: str,
    *,
    allow_fallback: bool,
) -> None:
    """Fetch a large file as several ranged pieces at once."""
    folder = _parts_dir(dest)
    folder.mkdir(parents=True, exist_ok=True)
    count = _piece_count(total)
    finished = {index for index in done if 0 <= index < count}
    _save_parts(folder, total)
    pending = [index for index in range(count) if index not in finished]
    lock = threading.Lock()
    inflight: dict[int, int] = {}
    errors: list[BaseException] = []
    workers = max(1, min(_PARALLEL_WORKERS, len(pending)))
    if pending:
        log.info("downloading %s in %s pieces on %s connections", dest.name, count, workers)

    def report() -> None:
        if on_progress is None:
            return
        received = sum(_piece_length(index, total) for index in finished)
        received += sum(inflight.values())
        on_progress(received, total)

    def take() -> int | None:
        with lock:
            if errors or not pending:
                return None
            return pending.pop()

    def worker() -> None:
        while True:
            if should_stop and should_stop():
                with lock:
                    errors.append(DownloadCancelled())
                return
            index = take()
            if index is None:
                return
            try:
                _fetch_piece(url, folder, total, index, headers, client, lock, inflight, report, should_stop)
            except DownloadCancelled as exc:
                with lock:
                    errors.append(exc)
                return
            except _RangesRefused as exc:
                with lock:
                    errors.append(exc)
                return
            except Exception as exc:
                with lock:
                    errors.append(exc)
                return
            with lock:
                finished.add(index)
                inflight.pop(index, None)
                report()

    if pending:
        threads = [threading.Thread(target=worker, name=f"neuralcomic-download-{index}", daemon=True) for index in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    refused = next((item for item in errors if isinstance(item, _RangesRefused)), None)
    if refused is not None and not finished and allow_fallback:
        shutil.rmtree(folder, ignore_errors=True)
        log.info("ranges were refused for %s, downloading on one connection", dest.name)
        _download_one_stream(url, dest, headers, client, on_progress, should_stop, expected, allow_split=False)
        return
    cancelled = next((item for item in errors if isinstance(item, DownloadCancelled)), None)
    if cancelled is not None:
        raise cancelled
    if errors:
        raise errors[0]
    if len(finished) != count:
        raise RuntimeError(f"download stopped early ({len(finished)} of {count} pieces)")
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        with partial.open("wb") as handle:
            for index in range(count):
                piece = _piece_path(folder, index)
                blob = piece.read_bytes()
                handle.write(blob)
                digest.update(blob)
                piece.unlink()
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    shutil.rmtree(folder, ignore_errors=True)
    try:
        _reject_download(partial, dest)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    if expected and digest.hexdigest() != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {dest.name}")
    dest.unlink(missing_ok=True)
    partial.replace(dest)


def _fetch_piece(
    url: str,
    folder: Path,
    total: int,
    index: int,
    headers: dict[str, str],
    client: httpx.Client,
    lock: threading.Lock,
    inflight: dict[int, int],
    report: Callable[[], None],
    should_stop: Callable[[], bool] | None,
) -> None:
    start, end = _piece_bounds(index, total)
    request_headers = dict(headers)
    request_headers["Range"] = f"bytes={start}-{end - 1}"
    blob = bytearray()
    with client.stream("GET", url, headers=request_headers) as response:
        if response.status_code == 200:
            raise _RangesRefused()
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"download stopped early (HTTP {response.status_code})")
        for chunk in response.iter_bytes(_CHUNK):
            if should_stop and should_stop():
                raise DownloadCancelled()
            if not chunk:
                continue
            blob += chunk
            with lock:
                inflight[index] = len(blob)
                report()
            if should_stop and should_stop():
                raise DownloadCancelled()
    if len(blob) != end - start:
        raise RuntimeError(f"download stopped early ({len(blob)} of {end - start} bytes)")
    temp = folder / f"{index:05d}.tmp"
    temp.write_bytes(blob)
    temp.replace(_piece_path(folder, index))


def _piece_count(total: int) -> int:
    return max(1, (total + _PARALLEL_PIECE - 1) // _PARALLEL_PIECE)


def _piece_bounds(index: int, total: int) -> tuple[int, int]:
    start = index * _PARALLEL_PIECE
    return start, min(start + _PARALLEL_PIECE, total)


def _piece_length(index: int, total: int) -> int:
    start, end = _piece_bounds(index, total)
    return end - start


def _ranges_ok(response: httpx.Response) -> bool:
    return "bytes" in response.headers.get("accept-ranges", "").lower()


def _parts_dir(dest: Path) -> Path:
    return dest.with_name(dest.name + ".parts")


def _piece_path(folder: Path, index: int) -> Path:
    return folder / f"{index:05d}"


def _parts_state(dest: Path) -> tuple[int, list[int]] | None:
    """Pieces already saved for a split download, when the note matches this build."""
    folder = _parts_dir(dest)
    meta = folder / "meta.json"
    if not meta.is_file():
        return None
    try:
        body = json.loads(meta.read_text(encoding="utf-8"))
        total = int(body["total"])
        piece = int(body["piece"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if piece != _PARALLEL_PIECE or total < _PARALLEL_MIN:
        return None
    done = []
    for index in range(_piece_count(total)):
        path = _piece_path(folder, index)
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size == _piece_length(index, total):
            done.append(index)
    return total, done


def _save_parts(folder: Path, total: int) -> None:
    meta = folder / "meta.json"
    payload = json.dumps({"total": total, "piece": _PARALLEL_PIECE})
    temp = meta.with_name(meta.name + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(meta)


def watch_process(proc, should_stop, on_line) -> int:
    """Wait for a program. Stop it when the player cancels, and keep its output."""
    def read() -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                on_line(text)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while proc.poll() is None:
        if should_stop and should_stop():
            proc.kill()
            reader.join(timeout=2)
            raise DownloadCancelled()
        time.sleep(0.2)
    reader.join(timeout=2)
    return int(proc.returncode or 0)


def _resume_state(response: httpx.Response, existing: int) -> tuple[int, int, str]:
    if response.status_code == 206:
        match = re.search(r"/(\d+)\s*$", response.headers.get("content-range", ""))
        total = int(match.group(1)) if match else 0
        return existing, total, "ab"
    length = response.headers.get("content-length")
    total = int(length) if length and length.isdigit() else 0
    return 0, total, "wb"


def _reject_download(partial: Path, dest: Path) -> None:
    with partial.open("rb") as handle:
        head = handle.read(16)
    stripped = head.lstrip().lower()
    if stripped.startswith(b"<!") or stripped.startswith(b"<html") or stripped.startswith(b"<htm"):
        partial.unlink(missing_ok=True)
        raise RuntimeError("Hugging Face returned a web page instead of the model file")
    if dest.suffix.lower() == ".gguf" and not head.startswith(b"GGUF"):
        partial.unlink(missing_ok=True)
        raise RuntimeError("download is not a GGUF file")
    if dest.suffix.lower() == ".safetensors":
        if len(head) < 9 or not (1 <= int.from_bytes(head[:8], "little") <= 100_000_000 and head[8:9] == b"{"):
            partial.unlink(missing_ok=True)
            raise RuntimeError("download is not a safetensors file")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _size(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f} GB"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.0f} MB"
    return f"{value / 1024:.0f} KB"
