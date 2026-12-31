"""Evidence store. Originals are written once, addressed by hash and kept read-only."""
import contextlib
import hashlib
import os
import secrets
import stat
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path

from .config import get_settings
from .detectors.registry import sha256_file


class IntegrityError(RuntimeError):
    """A stored file no longer matches the hash recorded at intake."""


class TooLarge(ValueError):
    """The upload exceeds the configured size limit."""


async def receive(chunks: AsyncIterator[bytes]) -> tuple[Path, str, int]:
    settings = get_settings()
    path = settings.data_dir / "quarantine" / secrets.token_hex(16)
    digest, size, limit = hashlib.sha256(), 0, settings.max_upload_mb << 20
    try:
        with path.open("xb") as handle:
            async for chunk in chunks:
                size += len(chunk)
                if size > limit:
                    raise TooLarge(f"Files can be up to {settings.max_upload_mb} MB.")
                digest.update(chunk)
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, digest.hexdigest(), size


def commit(quarantined: Path, sha256: str) -> str:
    relative = f"{sha256[:2]}/{sha256}"
    target = get_settings().evidence_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        quarantined.unlink()
        if sha256_file(target) != sha256:
            raise IntegrityError("The stored copy of this file has changed since it was first received.")
    else:
        os.replace(quarantined, target)
        os.chmod(target, stat.S_IREAD | stat.S_IRGRP)
    return relative


def discard(quarantined: Path) -> None:
    with contextlib.suppress(OSError):
        quarantined.unlink(missing_ok=True)


def original(relative: str) -> Path:
    return get_settings().evidence_dir / relative


def check(relative: str, sha256: str) -> Path:
    path = original(relative)
    if not path.is_file():
        raise IntegrityError("The original file is missing from the evidence store.")
    if sha256_file(path) != sha256:
        raise IntegrityError("The original no longer matches its intake hash. It has been blocked from use.")
    return path


@lru_cache(maxsize=512)
def _unchanged(path: Path, sha256: str, size: int, modified: int, changed: int) -> bool:
    return sha256_file(path) == sha256


def check_for_viewing(relative: str, sha256: str) -> Path:
    """Like check, but hashes again only when the file on disk has changed, so seeking in a video stays fast."""
    path = original(relative)
    if not path.is_file():
        raise IntegrityError("The original file is missing from the evidence store.")
    now = path.stat()
    if not _unchanged(path, sha256, now.st_size, now.st_mtime_ns, now.st_ctime_ns):
        raise IntegrityError("The original no longer matches its intake hash. It has been blocked from use.")
    return path


def write_artifact(case_id: str, artifact_id: str, suffix: str, data: bytes) -> tuple[str, str]:
    relative = f"{case_id}/{artifact_id}{suffix}"
    target = get_settings().artifact_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return relative, hashlib.sha256(data).hexdigest()


def artifact(relative: str) -> Path:
    return get_settings().artifact_dir / relative
