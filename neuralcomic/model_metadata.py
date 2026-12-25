"""Best-effort remote metadata for the model picker and downloader."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Callable, Generic, TypeVar
from urllib.parse import quote

import httpx

from neuralcomic import __version__
from neuralcomic.json_store import write_json

log = logging.getLogger("neuralcomic.models")
USER_AGENT = f"neuralcomic/{__version__}"
T = TypeVar("T", int, str)


def cache_dir(root: Path) -> Path:
    return root / "vendor" / "models" / "hf-cache"


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: dict) -> None:
    """A failed cache write must not truncate a good cache or block a download."""
    try:
        write_json(path, data)
    except OSError as exc:
        log.warning("could not save %s: %s", path, exc)


def positive_size(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        return 0


def normalize_sha256(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip().lower().removeprefix("sha256:").strip()
    return text if re.fullmatch(r"[0-9a-f]{64}", text) else ""


class MetadataCache(Generic[T]):
    """One lazy size or hash table. Merge a whole listing under one lock and write once."""

    def __init__(self, normalize: Callable[[object], T], default: T):
        self._normalize = normalize
        self._default = default
        self._lock = threading.Lock()
        self._path: Path | None = None
        self._values: dict[str, T] = {}

    def _load(self, path: Path) -> None:
        if path != self._path:
            raw = _read_json(path) or {}
            self._values = {key: value for key, item in raw.items() if (value := self._normalize(item))}
            self._path = path

    def get(self, path: Path, key: str) -> T:
        with self._lock:
            self._load(path)
            return self._values.get(key, self._default)

    def update(self, path: Path, entries: dict[str, T]) -> None:
        if not entries:
            return
        with self._lock:
            self._load(path)
            changed = False
            for key, item in entries.items():
                value = self._normalize(item)
                if value and self._values.get(key) != value:
                    self._values[key] = value
                    changed = True
            if changed:
                _write_json(path, self._values)


def model_card(repo: str, root: Path) -> dict | None:
    cache = cache_dir(root) / (repo.replace("/", "__") + ".json")
    data = _read_json(cache)
    if data is not None:
        return data
    try:
        response = httpx.get(
            f"https://huggingface.co/api/models/{repo}",
            headers={"User-Agent": USER_AGENT},
            timeout=15,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    _write_json(cache, data)
    return data


def tree_sizes(repo: str, revision: str) -> dict[str, tuple[int, str]]:
    """Read file sizes and LFS content SHA-256s, not the Git oid or Xet hash."""
    url = (
        "https://huggingface.co/api/models/"
        f"{quote(repo, safe='/')}/tree/{quote(revision or 'main', safe='')}?recursive=1"
    )
    response = httpx.get(url, follow_redirects=True, timeout=20, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, list):
        return {}
    found: dict[str, tuple[int, str]] = {}
    for item in body:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        path = item.get("path")
        size = positive_size(item.get("size"))
        if isinstance(path, str) and path and size:
            lfs = item.get("lfs")
            digest = normalize_sha256(lfs.get("oid")) if isinstance(lfs, dict) else ""
            found[path] = (size, digest)
    return found


def head_size(url: str) -> int:
    response = httpx.head(url, follow_redirects=True, timeout=12, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return positive_size(response.headers.get("content-length")) or positive_size(response.headers.get("x-linked-size"))


class RemoteLengths:
    """The picker starts HEAD requests; the installer can wait for those same requests."""

    def __init__(self):
        self._sizes: dict[str, int] = {}
        self._pending: set[str] = set()
        self._condition = threading.Condition()

    def _fetch(self, url: str) -> None:
        size = 0
        try:
            size = head_size(url)
        except (httpx.HTTPError, ValueError, OSError):
            pass
        finally:
            with self._condition:
                if size:
                    self._sizes[url] = size
                self._pending.discard(url)
                self._condition.notify_all()

    def lookup(self, urls: list[str], *, wait: bool) -> dict[str, int]:
        with self._condition:
            for url in dict.fromkeys(urls):
                if not url or url in self._sizes or url in self._pending:
                    continue
                self._pending.add(url)
                try:
                    threading.Thread(target=self._fetch, args=(url,), daemon=True).start()
                except RuntimeError:
                    self._pending.discard(url)
                    raise
            if wait:
                self._condition.wait_for(lambda: self._pending.isdisjoint(urls), timeout=20)
            return {url: self._sizes.get(url, 0) for url in urls}
