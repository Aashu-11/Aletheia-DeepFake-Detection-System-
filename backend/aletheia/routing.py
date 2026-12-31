"""Identifies files from their content and plans which checks apply."""
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import get_settings
from .media import MediaError, probe

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

IMAGE_TYPES = {"JPEG": ("image/jpeg", {".jpg", ".jpeg", ".jfif"}), "PNG": ("image/png", {".png"}), "WEBP": ("image/webp", {".webp"}),
               "HEIF": ("image/heif", {".heic", ".heif"}), "AVIF": ("image/avif", {".avif"}), "TIFF": ("image/tiff", {".tif", ".tiff"}),
               "BMP": ("image/bmp", {".bmp"}), "GIF": ("image/gif", {".gif"}), "MPO": ("image/jpeg", {".jpg", ".jpeg"})}
BLOCKED = {b"MZ": "a Windows program", b"\x7fELF": "a Linux program", b"PK\x03\x04": "an archive or Office document", b"Rar!": "an archive",
           b"7z\xbc\xaf": "an archive", b"\x1f\x8b": "a compressed archive", b"%PDF": "a PDF", b"#!": "a script"}
MEDIA_EXTENSIONS = {
    "mov,mp4,m4a,3gp,3g2,mj2": {".mp4", ".m4v", ".mov", ".m4a", ".3gp", ".aac"}, "matroska,webm": {".mkv", ".webm"},
    "ogg": {".ogg", ".opus", ".oga"}, "wav": {".wav"}, "mp3": {".mp3"}, "flac": {".flac"}, "avi": {".avi"}, "aac": {".aac"}, "amr": {".amr"},
}

LANES = {"metadata": "light", "text": "light", "ocr": "light", "voice": "model", "face": "model", "synthetic": "model", "transcript": "model"}
CHECK_ORDER = ["metadata", "voice", "face", "synthetic", "transcript", "ocr", "text"]


class Rejected(ValueError):
    """The file is not something the workspace accepts. The message is shown to the officer."""


@dataclass(frozen=True)
class Identified:
    kind: str
    mime: str
    checks: list[str]
    extension_mismatch: bool


def _text(head: bytes, path: Path) -> str | None:
    if b"\x00" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return None
    return decode_text(path.read_bytes()[: get_settings().max_text_chars * 4])


def decode_text(raw: bytes) -> str | None:
    encodings = ["utf-16"] if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig", "cp1256"]
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as exc:
            if encoding == "utf-8-sig" and exc.start > len(raw) - 4:
                text = raw[: exc.start].decode(encoding)
            else:
                continue
        printable = sum(c.isprintable() or c in "\r\n\t" for c in text)
        if text and printable / len(text) > 0.95:
            return text
    return None


def identify(path: Path, name: str) -> Identified:
    settings, extension = get_settings(), Path(name).suffix.lower()
    with path.open("rb") as handle:
        head = handle.read(4096)
    if not head:
        raise Rejected("The file is empty.")
    for magic, description in BLOCKED.items():
        if head.startswith(magic):
            raise Rejected(f"This is {description}. Upload the audio, video, image or text files themselves.")

    try:
        with Image.open(path) as image:
            fmt, (width, height) = image.format or "", image.size
            if width * height > settings.max_image_pixels:
                raise Rejected("The image is too large to process safely.")
            image.verify()
        if fmt in IMAGE_TYPES:
            mime, extensions = IMAGE_TYPES[fmt]
            return Identified("image", mime, ["metadata", "face", "synthetic", "ocr"], extension not in extensions)
        raise Rejected(f"{fmt or 'This'} images are not supported.")
    except (UnidentifiedImageError, Image.DecompressionBombError):
        pass
    except (OSError, SyntaxError) as exc:
        raise Rejected("The image is damaged and cannot be opened.") from exc

    text = _text(head, path)
    if text is not None:
        return Identified("text", "text/plain", ["metadata", "text"], extension not in {".txt", ".csv", ".json", ".md", ".log", ".eml"})

    try:
        info = probe(path)
    except MediaError as exc:
        raise Rejected("The file type was not recognised, or the file is damaged.") from exc
    if not info["video"] and not info["audio"]:
        raise Rejected("The file contains no audio or video.")
    if (info["duration_s"] or 0) > settings.max_media_seconds:
        raise Rejected(f"Recordings can be up to {settings.max_media_seconds // 60} minutes. Split longer files and upload the parts.")
    mismatch = extension not in MEDIA_EXTENSIONS.get(info["container"], {extension})
    if info["video"]:
        checks = ["metadata", "face"] + (["voice", "transcript"] if info["audio"] else [])
        return Identified("video", "video/webm" if "webm" in info["container"] and extension == ".webm" else "video/mp4", checks, mismatch)
    container = info["container"].split(",")[0]
    mime = {"ogg": "audio/ogg", "wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac", "mov": "audio/mp4", "matroska": "audio/webm"}.get(container, "application/octet-stream")
    return Identified("audio", mime, ["metadata", "voice", "transcript"], mismatch)


def describe(value) -> str:
    return json.dumps(value, ensure_ascii=False) if isinstance(value, dict | list) else str(value)
