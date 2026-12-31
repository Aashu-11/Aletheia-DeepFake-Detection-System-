"""Reads text in screenshots and photos, keeping the position of every line."""
import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from ..detectors.registry import verify
from ..entities import direction
from ..schema import CheckResult, Ref
from .base import Context
from .text import counted, entity_refs

LIMITATIONS = [
    "Machine-read text. Check every name, amount and account number against the image.",
    "Reading the text on a receipt does not show that the payment happened. Only the bank can confirm that.",
]


@lru_cache
def _engine(script: str):
    from rapidocr import RapidOCR
    spec = verify("ocr")
    files = {"latin": "latin_rec.onnx", "arabic": "arabic_rec.onnx"}
    params = {"Global.log_level": "error", "Det.model_path": str(spec.path("det.onnx")), "Cls.model_path": str(spec.path("cls.onnx")),
              "Rec.model_path": str(spec.path(files[script]))}
    return RapidOCR(params=params)


def _read(script: str, image: np.ndarray) -> list[tuple[list[int], str, float]]:
    out = _engine(script)(image[..., ::-1].copy())
    if out.boxes is None:
        return []
    rows = []
    for box, text, score in zip(out.boxes, out.txts, out.scores, strict=True):
        points = np.asarray(box)
        rows.append(([int(points[:, 0].min()), int(points[:, 1].min()), int(points[:, 0].max()), int(points[:, 1].max())], re.sub(r"\s+", " ", text).strip(), float(score)))
    return rows


def _same(a, b) -> bool:
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter > 0.5 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _choose(latin, arabic):
    """Both readers see the same boxes; keep the Arabic reading only where it is mostly Arabic letters."""
    chosen = []
    for box, text, score in latin:
        other = next((r for r in arabic if _same(box, r[0])), None)
        letters = re.findall(r"[\u0600-\u06FF]", other[1]) if other else []
        chosen.append(other if other and len(letters) >= max(2, 0.4 * len(other[1].replace(" ", ""))) and other[2] > 0.5 else (box, text, score))
    chosen += [r for r in arabic if not any(_same(r[0], l[0]) for l in latin)]
    return [r for r in chosen if r[1] and r[2] >= 0.5]


def _order(rows):
    rows = sorted(rows, key=lambda r: (r[0][1] + r[0][3]) / 2)
    lines = []
    for row in rows:
        centre, height = (row[0][1] + row[0][3]) / 2, row[0][3] - row[0][1]
        if lines and abs(centre - lines[-1][0]) < 0.5 * height:
            lines[-1][1].append(row)
        else:
            lines.append((centre, [row]))
    return [sorted(items, key=lambda r: r[0][0], reverse=direction(" ".join(i[1] for i in items)) == "rtl") for _, items in lines]


def _join(ordered):
    """Words on a line get one space. Two spaces mark a gap wider than the line is tall, so columns stay apart."""
    text, lines = "", []
    for items in ordered:
        text += "\n" if text else ""
        last = None
        for box, content, score in items:
            if last:
                text += "  " if max(box[0] - last[2], last[0] - box[2]) > box[3] - box[1] else " "
            start = len(text)
            text += content
            lines.append({"text": content, "box": box, "score": round(score, 3), "char_start": start, "char_end": len(text)})
            last = box
    return text, lines


def _around(lines: list[dict], start: int, end: int) -> list[int] | None:
    """The box that covers every word of a quoted detail."""
    boxes = [l["box"] for l in lines if l["char_start"] < end and l["char_end"] > start]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def run(ctx: Context) -> CheckResult:
    with Image.open(ctx.path) as picture:
        image = np.asarray(ImageOps.exif_transpose(picture).convert("RGB"))
    latin = _read("latin", image)
    ctx.progress(0.5)
    rows = _choose(latin, _read("arabic", image))
    if not rows:
        return CheckResult(status="not_applicable", summary="No readable text was found in this image.", limitations=LIMITATIONS)
    text, lines = _join(_order(rows))
    refs, entities = entity_refs(text)
    for ref in refs:
        ref.box = _around(lines, ref.char_start, ref.char_end)
    unsure = sum(l["score"] < 0.8 for l in lines)
    warnings = [f"{unsure} of {len(lines)} text areas were hard to read. Check them against the image."] if unsure else []
    return CheckResult(interpretation="informational", summary=counted(entities), scope=f"{len(lines)} text areas", refs=refs, limitations=LIMITATIONS, warnings=warnings,
                       data={"text": text, "direction": direction(text), "lines": lines, "entities": entities, "size": [image.shape[1], image.shape[0]]})
