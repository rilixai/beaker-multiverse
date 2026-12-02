"""Bootstrap and verify the pinned upstream google-deepmind/MultiVerse runtime."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MULTIVERSE_REPO_URL = "https://github.com/google-deepmind/MultiVerse"
MULTIVERSE_PINNED_COMMIT = "2dbed79133752118d58a3ee367f3fa9f0fbac3c8"
MULTIVERSE_API_VERSION = "v1.1.0"
API_V1_1_0_SHA256 = "a29b7083bfdb5e108b42530b981adf4afeb86a0d485c795f651c323c8a0f17b2"

_MANIFEST_REL = Path("api_runtime") / MULTIVERSE_API_VERSION / "manifest.json"
_SHA256SUMS_REL = Path("api_runtime") / MULTIVERSE_API_VERSION / "SHA256SUMS"


def _verify_checkout(root: Path, *, api_version: str = MULTIVERSE_API_VERSION) -> Path:
    manifest_path = root / "api_runtime" / api_version / "manifest.json"
    sums_path = root / "api_runtime" / api_version / "SHA256SUMS"
    harness_server = root / "multiverse" / "tool_server" / "harness_server.py"
    if not (manifest_path.is_file() and sums_path.is_file() and harness_server.is_file()):
        raise RuntimeError(f"Incomplete MultiVerse checkout at {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if api_version == MULTIVERSE_API_VERSION and manifest.get("sha256") != API_V1_1_0_SHA256:
        raise RuntimeError(
            f"MultiVerse {api_version} manifest sha256 mismatch: "
            f"expected {API_V1_1_0_SHA256}, got {manifest.get('sha256')}"
        )
    return root


def _default_cache_root(commit: str) -> Path:
    override = os.environ.get("BEAKER_MULTIVERSE_CACHE_DIR", "").strip()
    base = Path(override).expanduser() if override else Path(tempfile.gettempdir()) / "beaker-multiverse-cache"
    return base / f"MultiVerse-{commit[:12]}"


def _download_and_extract(commit: str, target_dir: Path) -> None:
    url = f"{MULTIVERSE_REPO_URL}/archive/{commit}.tar.gz"
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="multiverse-dl-", dir=target_dir.parent) as tmp_str:
        tmp = Path(tmp_str)
        archive_path = tmp / "multiverse.tar.gz"
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "beaker-multiverse/0.1.0"},
        )
        with urllib.request.urlopen(request, timeout=300) as response, archive_path.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)

        extract_dir = tmp / "extracted"
        extract_dir.mkdir()
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=extract_dir, filter="data")

        children = [p for p in extract_dir.iterdir() if p.is_dir()]
        if len(children) != 1:
            raise RuntimeError(f"Unexpected archive layout from {url}: {children}")
        extracted_root = children[0]
        _verify_checkout(extracted_root)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(extracted_root), str(target_dir))


def ensure_multiverse_checkout(
    *,
    commit: str = MULTIVERSE_PINNED_COMMIT,
    api_version: str = MULTIVERSE_API_VERSION,
) -> Path:
    """Return a verified local checkout of google-deepmind/MultiVerse at the pinned commit.

    Safe to call concurrently from multiple rollout or controller processes on the same VM.
    Honors BEAKER_MULTIVERSE_UPSTREAM_DIR for local development reuse.
    """
    local_override = os.environ.get("BEAKER_MULTIVERSE_UPSTREAM_DIR", "").strip()
    if local_override:
        return _verify_checkout(Path(local_override).expanduser().resolve(), api_version=api_version)

    target_dir = _default_cache_root(commit)
    marker = target_dir / ".verified.json"
    if marker.is_file():
        return _verify_checkout(target_dir, api_version=api_version)

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir.parent / f".{target_dir.name}.lock"
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        if not marker.is_file():
            _download_and_extract(commit, target_dir)
            marker.write_text(
                json.dumps({"commit": commit, "api_version": api_version, "sha256": API_V1_1_0_SHA256}),
                encoding="utf-8",
            )
    return _verify_checkout(target_dir, api_version=api_version)


def add_multiverse_to_syspath(checkout_dir: Path | None = None) -> Path:
    """Ensure the pinned MultiVerse package and multiverse_cli are importable in-process."""
    root = ensure_multiverse_checkout() if checkout_dir is None else checkout_dir
    for entry in (str(root), str(root / "cli")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    os.environ.setdefault("MULTIVERSE_API_VERSION", MULTIVERSE_API_VERSION)
    return root


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
