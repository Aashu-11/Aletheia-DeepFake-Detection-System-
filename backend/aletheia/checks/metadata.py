"""File details, embedded metadata and Content Credentials. Reports facts; absence of metadata is never a signal."""
import json
import re
from pathlib import Path

from PIL import ExifTags, Image

from ..media import probe
from ..schema import CheckResult, Ref
from .base import Context

LIMITATIONS = [
    "Metadata can be edited or removed, and most messaging apps strip it. Missing metadata is normal.",
    "Dates come from the device that wrote them and may be wrong.",
]
GENERATORS = re.compile(
    r"\b(midjourney|dall[\s·-]?e|stable[\s-]?diffusion|comfyui|automatic1111|adobe firefly|firefly|imagen|nano banana|flux\.?1|ideogram|leonardo\.ai|"
    r"runway|sora|veo|kling|pika|heygen|synthesia|elevenlabs|deepfacelab|faceswap|roop|facefusion|openai|google ai)\b", re.I)
EDITORS = re.compile(r"\b(photoshop|gimp|lightroom|snapseed|picsart|canva|capcut|premiere|after effects|final cut|davinci|inshot|filmora|audacity|audition|lavf|handbrake)\b", re.I)
AI_SOURCES = {"trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia", "algorithmicMedia"}


def _image_fields(path: Path) -> tuple[dict, dict]:
    technical, embedded = {}, {}
    with Image.open(path) as image:
        technical = {"format": image.format, "width": image.width, "height": image.height, "colour_mode": image.mode, "frames": getattr(image, "n_frames", 1)}
        exif = image.getexif()
        blocks = [(exif, ExifTags.TAGS), (exif.get_ifd(ExifTags.IFD.Exif), ExifTags.TAGS)]
        for block, names in blocks:
            for tag, value in block.items():
                name = names.get(tag, f"Tag{tag}")
                if name in {"MakerNote", "PrintImageMatching", "ExifOffset", "GPSInfo", "UserComment"} or isinstance(value, bytes) and len(value) > 64:
                    continue
                embedded[name] = value.decode("latin-1").strip("\x00 ") if isinstance(value, bytes) else str(value).strip("\x00 ")
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        position = _gps(gps)
        if position:
            embedded["GPSPosition"] = position
        for key, value in image.info.items():
            if isinstance(value, str) and key not in {"exif", "XML:com.adobe.xmp"}:
                embedded[f"Text:{key}"] = value[:2000]
        xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
        if xmp:
            raw = xmp.decode("utf-8", "replace") if isinstance(xmp, bytes) else xmp
            for name in ("CreatorTool", "DigitalSourceType", "Credit", "CreateDate", "ModifyDate"):
                match = re.search(rf"{name}(?:=\"|>)([^\"<]+)", raw)
                if match:
                    embedded[f"XMP:{name}"] = match.group(1)[:300]
    return technical, embedded


def _gps(gps: dict) -> str | None:
    try:
        def degrees(values, ref):
            d, m, s = (float(v) for v in values)
            return round((d + m / 60 + s / 3600) * (-1 if ref in ("S", "W") else 1), 6)
        return f"{degrees(gps[2], gps[1])}, {degrees(gps[4], gps[3])}"
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _credentials(path: Path, mime: str) -> dict:
    try:
        import c2pa
    except ImportError:
        return {"status": "unavailable"}
    try:
        with path.open("rb") as handle, c2pa.Reader(mime, handle) as reader:
            store = json.loads(reader.json())
    except Exception as exc:
        text = str(exc)
        absent = any(k in text for k in ("ManifestNotFound", "JumbfNotFound", "no JUMBF", "NotSupported", "UnsupportedType", "unsupported"))
        return {"status": "absent"} if absent else {"status": "unreadable", "detail": text[:300]}
    manifest = store.get("manifests", {}).get(store.get("active_manifest"), {})
    problems = [s.get("code", "") for s in store.get("validation_status") or []]
    actions, sources = [], set()
    for assertion in manifest.get("assertions", []):
        for action in (assertion.get("data") or {}).get("actions", []) if assertion.get("label", "").startswith("c2pa.actions") else []:
            actions.append(action.get("action", ""))
            if action.get("digitalSourceType"):
                sources.add(action["digitalSourceType"].rsplit("/", 1)[-1])
    generator = manifest.get("claim_generator_info") or [{}]
    return {
        "status": "present", "state": store.get("validation_state"), "issuer": (manifest.get("signature_info") or {}).get("issuer"),
        "signed_at": (manifest.get("signature_info") or {}).get("time"), "tool": generator[0].get("name") or manifest.get("claim_generator"),
        "actions": actions[:20], "source_types": sorted(sources), "problems": problems[:20],
        "tampered": any("mismatch" in p.lower() for p in problems),
    }


def run(ctx: Context) -> CheckResult:
    technical, embedded = {}, {}
    if ctx.kind == "image":
        technical, embedded = _image_fields(ctx.path)
    elif ctx.kind in ("audio", "video"):
        info = probe(ctx.path)
        technical = {"container": info["container"], "duration_s": info["duration_s"], "bit_rate": info["bit_rate"]}
        for stream in ("video", "audio"):
            for key, value in (info[stream] or {}).items():
                if key != "tags" and value is not None:
                    technical[f"{stream}_{key}"] = value
        for tags in (info["tags"], (info["video"] or {}).get("tags", {}), (info["audio"] or {}).get("tags", {})):
            for key, value in tags.items():
                embedded.setdefault(key, str(value)[:500])
    ctx.progress(0.5)
    credentials = _credentials(ctx.path, _mime(ctx)) if ctx.kind != "text" else {"status": "absent"}

    refs, facts = [], []

    def fact(field: str, label: str, value: str, important: bool = False):
        refs.append(Ref(id=f"M{len(refs) + 1}", type="metadata_field", label=label, field=field, text=str(value)[:300]))
        facts.append({"ref": refs[-1].id, "label": label, "value": str(value)[:300], "important": important})

    ai_named = False
    for key, value in embedded.items():
        named = GENERATORS.search(value) or (re.search(r"steps: \d+.*sampler", value, re.I | re.S) if key == "Text:parameters" else None)
        if named or any(s in value for s in AI_SOURCES):
            fact(key, "Names a generative AI tool", value, True)
            ai_named = True
        elif EDITORS.search(value):
            fact(key, "Names editing or export software", value)
        elif key in {"DateTimeOriginal", "DateTime", "creation_time", "XMP:CreateDate"}:
            fact(key, "Recorded date", value)
        elif key in {"Model", "com.android.version", "com.apple.quicktime.model"}:
            fact(key, "Device or system", value)
        elif key in {"GPSPosition", "location", "com.apple.quicktime.location.iso6709"}:
            fact(key, "Recorded location", value, True)

    interpretation = "informational"
    if credentials["status"] == "present":
        maker = credentials.get("tool") or credentials.get("issuer") or "an unnamed tool"
        if credentials["tampered"]:
            fact("c2pa", "Content Credentials do not match the file", "The file changed after it was signed", True)
            interpretation = "signals_found"
        elif set(credentials["source_types"]) & AI_SOURCES:
            fact("c2pa", "Content Credentials declare AI generation", maker, True)
            interpretation = "signals_found"
        else:
            fact("c2pa", "Content Credentials present", maker, True)
    if ai_named:
        interpretation = "signals_found"

    summary = {
        "signals_found": "The file's own records point to generative AI or to a change after signing. See the marked fields.",
        "informational": f"{len(facts)} notable fields were recorded." if facts else "No notable embedded fields. This is normal for files sent through messaging apps.",
    }[interpretation]
    return CheckResult(interpretation=interpretation, summary=summary, scope="Container, embedded tags and Content Credentials", refs=refs, limitations=LIMITATIONS,
                       data={"technical": technical, "embedded": dict(list(embedded.items())[:80]), "facts": facts, "credentials": credentials})


def _mime(ctx: Context) -> str:
    from ..routing import identify
    return identify(ctx.path, ctx.name).mime
