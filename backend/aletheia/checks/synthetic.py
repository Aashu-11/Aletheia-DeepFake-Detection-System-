"""Whole-image check for pictures made by an image generator."""
import io

import numpy as np
from PIL import Image, ImageOps

from .. import calibration
from ..detectors import synthetic
from ..schema import CheckResult, Ref
from .base import Context

MIN_EDGE = 200
ONE_TONE_SHARE = 0.4
LIMITATIONS = [
    "Judges the whole picture. It cannot find a small edited area in a real photo.",
    "Screenshots, drawings, strong filters and very small images are outside what it does well.",
    "New image generators may leave traces the model has not learned.",
]


def _shared(image: Image.Image) -> Image.Image:
    copy = image.copy()
    copy.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    copy.save(buffer, "JPEG", quality=70)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def is_graphic(image: Image.Image) -> bool:
    """True for screenshots, documents and drawings, where one flat tone fills much of the picture. The model only learned from photographs."""
    grey = image.convert("L")
    grey.thumbnail((768, 768), Image.Resampling.BILINEAR)
    pixels = np.asarray(grey, np.float32)
    h, w = pixels.shape[0] // 8 * 8, pixels.shape[1] // 8 * 8
    blocks = pixels[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    tones = np.bincount(blocks.mean(1)[blocks.std(1) < 1.0].astype(int), minlength=256)
    return float(np.convolve(tones, np.ones(3), "same").max() / max(len(blocks), 1)) > ONE_TONE_SHARE


def conclude(value: float, again: float) -> tuple[str, bool]:
    """Result after the re-compression test. Any change of result makes the check inconclusive."""
    result = calibration.band("synthetic", value)
    stable = calibration.band("synthetic", again) == result
    return (result if stable else "inconclusive"), stable


def run(ctx: Context) -> CheckResult:
    with Image.open(ctx.path) as picture:
        image = ImageOps.exif_transpose(picture).convert("RGB")
    if min(image.size) < MIN_EDGE:
        return CheckResult(status="unsupported", summary=f"The image is {image.width}×{image.height}. The shorter side must be at least {MIN_EDGE} pixels.", limitations=LIMITATIONS)
    if is_graphic(image):
        return CheckResult(status="not_applicable", summary="This looks like a screenshot, document or drawing. The check only works on photographs, so it was not run.", limitations=LIMITATIONS)
    value, again = (float(v) for v in synthetic.score([image, _shared(image)]))
    result, stable = conclude(value, again)
    warnings = []
    if not stable and calibration.band("synthetic", value) != "inconclusive":
        warnings.append("The result changed when the image was resized and re-compressed the way messaging apps do, so it is reported as inconclusive.")
    summary = {
        "signals_found": "The picture shows signs of having been made by an image generator.",
        "no_signals_found": "No signs of an image generator were found. This does not establish that the picture is genuine.",
        "inconclusive": "This check cannot support a conclusion about how the picture was made.",
    }[result]
    return CheckResult(interpretation=result, summary=summary, scope="The central square of the whole image", score_name="Generated-image score",
                       score_meaning="Raw model output. Higher is more like a generated image. It is not a probability.", calibration=calibration.public("synthetic"),
                       refs=[Ref(id="F", type="whole_file", label="Whole image", score=round(value, 3))], limitations=LIMITATIONS, warnings=warnings,
                       data={"score": round(value, 3), "size": list(image.size), "stability": {"test": "Resize to 1280 px, JPEG quality 70", "stable": stable, "score": round(again, 3)}})
