"""Pinned third-party models. A worker refuses to run a model whose hash does not match this file."""
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ..config import get_settings

MANIFEST = Path(__file__).with_name("models.json")


class ModelUnavailable(RuntimeError):
    """A model file is missing or does not match its pinned hash."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    version: str
    source: str
    revision: str
    licence: str
    trained_on: str
    files: dict[str, str]
    base_url: str
    limitations: list[str] = field(default_factory=list)
    remote: dict[str, str] = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        return get_settings().model_dir / self.key

    def path(self, filename: str) -> Path:
        return self.folder / filename


@lru_cache
def specs() -> dict[str, ModelSpec]:
    raw = json.loads(MANIFEST.read_text("utf-8"))
    return {key: ModelSpec(key=key, **value) for key, value in raw.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@lru_cache
def verify(key: str) -> ModelSpec:
    spec = specs()[key]
    for filename, expected in spec.files.items():
        path = spec.path(filename)
        if not path.is_file():
            raise ModelUnavailable(f"{spec.name} is not installed ({filename} is missing). Run: python -m aletheia fetch-models")
        if sha256_file(path) != expected:
            raise ModelUnavailable(f"{spec.name} failed its integrity check ({filename}). It has been disabled.")
    return spec


def installed(key: str) -> bool:
    spec = specs()[key]
    return all(spec.path(name).is_file() for name in spec.files)
