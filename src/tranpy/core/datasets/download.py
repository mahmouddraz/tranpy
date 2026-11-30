"""Checksum-verified downloads into a per-user cache directory."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import platformdirs

from tranpy.core.datasets.storage import sha256_file
from tranpy.core.errors import ChecksumError, ConfigurationError, DataError

__all__ = ["RemoteFile", "cache_dir", "fetch"]

logger = logging.getLogger(__name__)

_CACHE_ENV = "TRANPY_CACHE_DIR"


@dataclass(frozen=True)
class RemoteFile:
    """A downloadable file pinned by its checksum."""

    filename: str
    url: str
    sha256: str
    size_bytes: int | None = None

    def __post_init__(self) -> None:
        problems = []
        if not self.filename or "/" in self.filename or self.filename.startswith("."):
            problems.append(f"invalid filename {self.filename!r}")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256.lower()):
            problems.append(f"sha256 must be 64 hex characters, got {self.sha256!r}")
        if not self.url.startswith(("https://", "file://")):
            problems.append(
                f"url must use https:// (or file:// for local mirrors), got {self.url!r}"
            )
        if problems:
            raise ConfigurationError("invalid remote file:", tuple(problems))


_ATTEMPTS = 4


def cache_dir(app_name: str = "tranpy") -> Path:
    """Cache directory, overridden by ``$TRANPY_CACHE_DIR``; not created here."""
    override = os.environ.get(_CACHE_ENV)
    return Path(override) if override else Path(platformdirs.user_cache_dir(app_name))


def fetch(remote: RemoteFile, *, directory: Path | None = None, timeout_s: float = 60.0) -> Path:
    """Return a verified local copy of ``remote``, downloading if needed."""
    target_dir = directory if directory is not None else cache_dir()
    target = target_dir / remote.filename
    if target.exists():
        if sha256_file(target) == remote.sha256.lower():
            return target
        logger.warning("cached %s fails its checksum; downloading it again", target)
    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s", remote.url)
    with tempfile.NamedTemporaryFile(dir=target_dir, prefix=".part-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        for attempt in range(_ATTEMPTS):
            try:
                tmp.seek(0)
                tmp.truncate()
                with urllib.request.urlopen(remote.url, timeout=timeout_s) as response:
                    shutil.copyfileobj(response, tmp)
                break
            except OSError as exc:
                if attempt + 1 < _ATTEMPTS:
                    logger.warning("download of %s failed (%s); retrying", remote.url, exc)
                    time.sleep(2**attempt)
                    continue
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise DataError(f"download of {remote.url} failed: {exc}") from exc
    actual = sha256_file(tmp_path)
    if actual != remote.sha256.lower():
        tmp_path.unlink(missing_ok=True)
        raise ChecksumError(
            f"downloaded {remote.url} has sha256 {actual}, expected {remote.sha256}; file discarded"
        )
    tmp_path.replace(target)
    return target
