"""What a check receives and how it saves derived files."""
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass
class Context:
    path: Path
    kind: str
    name: str
    sha256: str
    size: int
    source_type: str
    save: Callable[[str, bytes, str, str, dict], str]
    progress: Callable[[float], None]

    def save_image(self, kind: str, image, recipe: dict, quality: int = 90) -> str:
        buffer = io.BytesIO()
        picture = image if isinstance(image, Image.Image) else Image.fromarray(image)
        picture.convert("RGB").save(buffer, "JPEG", quality=quality)
        return self.save(kind, buffer.getvalue(), ".jpg", "image/jpeg", recipe)


def clock(seconds: float) -> str:
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes):02d}:{rest:04.1f}"


def span(start: float, end: float) -> str:
    return f"{clock(start)}–{clock(end)}"


def merge(ranges: list[tuple[float, float, float]], gap: float = 0.05) -> list[tuple[float, float, float]]:
    """Join overlapping (start, end, score) ranges, keeping the highest score."""
    joined: list[tuple[float, float, float]] = []
    for start, end, score in sorted(ranges):
        if joined and start <= joined[-1][1] + gap:
            last = joined[-1]
            joined[-1] = (last[0], max(last[1], end), max(last[2], score))
        else:
            joined.append((start, end, score))
    return joined
