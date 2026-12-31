"""Face-manipulation check for images and videos, reported per person and per moment."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from .. import calibration
from ..detectors import face
from ..media import iter_frames, probe
from ..schema import CheckResult, Ref
from .base import Context, clock, merge, span

SAMPLES_PER_S = 4.0
MAX_FRAMES = 240
MIN_TRACK = 4
MIN_JUDGED_PX = 80
MIN_JUDGED_S = 2.0
RECHECKED = 24
MAX_FACES = 12
LIMITATIONS = [
    "Examines faces only. Backgrounds, bodies, text and sound are not covered.",
    "Trained mainly on face swaps and re-enactment. Newer full-video generators may pass unnoticed.",
    "Heavy compression, motion blur, side-on faces and beauty filters can raise or lower the score.",
]


TOO_SMALL = "Not examined because the face is too small or appears too briefly: face {numbers}."
IMAGE_TOO_SMALL = "Not examined because the face is too small: face {numbers}."
IMAGE_LIMIT = "The decision points for this check were measured on video, not on single pictures."
NOTHING_CLEAR = f"No face stays at least {MIN_JUDGED_PX} pixels wide for {MIN_JUDGED_S:.0f} seconds, so this check could not run."


def side(box) -> int:
    return min(box[2] - box[0], box[3] - box[1])


def _overlay(crop: np.ndarray, heat: np.ndarray) -> np.ndarray:
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    alpha = (heat[..., None] * 0.6).clip(0, 0.6)
    return (crop * (1 - alpha) + colour * alpha).astype(np.uint8)


def _patterns(crop: np.ndarray) -> dict:
    """Frequency balance from the original Aletheia pipeline. Descriptive only, never part of the result."""
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(grey)))
    h, w = magnitude.shape
    centre = np.s_[h // 4:h - h // 4, w // 4:w - w // 4]
    inner = np.s_[h // 2 - h // 8:h // 2 + h // 8, w // 2 - w // 8:w // 2 + w // 8]
    total = magnitude.sum()
    return {"high_frequency_share": float(1 - magnitude[centre].sum() / total), "low_frequency_share": float(magnitude[inner].sum() / total)}


def _recompress(crop: np.ndarray) -> np.ndarray:
    small = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
    _, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 50])
    return cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)


def _combine(results: list[str]) -> str:
    if "signals_found" in results:
        return "signals_found"
    return "inconclusive" if "inconclusive" in results or not results else "no_signals_found"


def _image(ctx: Context) -> CheckResult:
    with Image.open(ctx.path) as picture:
        image = np.asarray(ImageOps.exif_transpose(picture).convert("RGB"))
    faces = face.locate(image)
    if not faces:
        return CheckResult(status="not_applicable", summary=f"No face of at least {face.MIN_FACE_PX} pixels was found.", limitations=LIMITATIONS)
    warnings = []
    unjudged = [i for i, f in enumerate(faces, 1) if side(f.box) < MIN_JUDGED_PX]
    if unjudged:
        warnings.append(IMAGE_TOO_SMALL.format(numbers=", ".join(map(str, unjudged))))
    judged = [(i, f) for i, f in enumerate(faces, 1) if i not in unjudged]
    if not judged:
        return CheckResult(status="not_applicable", summary=f"No face is at least {MIN_JUDGED_PX} pixels wide, so this check could not run.", limitations=LIMITATIONS, warnings=warnings)
    ctx.progress(0.4)
    crops = [f.crop for _, f in judged]
    scores, retest = face.score(crops), face.score([_recompress(c) for c in crops])
    refs, results, people = [], [], []
    for (i, found), value, again in zip(judged, scores, retest, strict=True):
        verdict = calibration.band("face", float(value))
        stable = survives(float(value), float(again))
        if not stable:
            verdict = "inconclusive"
            warnings.append(f"Face {i}: the result changed after re-compression, so it is reported as inconclusive.")
        results.append(verdict)
        crop_id = ctx.save_image("face_crop", found.crop, {"tool": "yunet+align", "box": list(found.box)})
        heat_id = ctx.save_image("influence_map", _overlay(found.crop, face.influence_map(found.crop)), {"tool": "occlusion 7x7"}) if verdict != "no_signals_found" else None
        refs.append(Ref(id=f"P{i}", type="image_region", label=f"Face {i}", face=i, box=list(found.box), score=round(float(value), 3), artifact_id=crop_id, heatmap_id=heat_id))
        people.append({"face": i, "result": verdict, "score": round(float(value), 3), "stable": stable, "patterns": _patterns(found.crop)})
        ctx.progress(0.4 + 0.5 * len(results) / len(judged))
    result = _combine(results)
    flagged = results.count("signals_found")
    summary = {
        "signals_found": f"{flagged} of {len(judged)} faces show signs of manipulation." if len(judged) > 1 else "The face shows signs of manipulation.",
        "no_signals_found": "No signs of face manipulation were found. This does not establish that the image is genuine.",
        "inconclusive": "This check cannot support a conclusion about the faces in this image.",
    }[result]
    return CheckResult(interpretation=result, summary=summary, scope=f"{len(judged)} faces" if len(judged) > 1 else "1 face", score_name="Face-manipulation margin",
                       score_meaning="Raw model output. Higher is more like a manipulated face. It is not a probability.", calibration=calibration.public("face"),
                       refs=refs, limitations=[*LIMITATIONS, IMAGE_LIMIT], warnings=warnings, data={"people": people, "size": [image.shape[1], image.shape[0]]})


def survives(level: float, again: float) -> bool:
    """A signal must not vanish when the face is shrunk and re-compressed. Swaps weaken by about 1.3 on average, so a weaker score alone does not cancel it."""
    return calibration.band("face", level) != "signals_found" or calibration.band("face", again) != "no_signals_found"


def decide(times: list[float], values: np.ndarray, step: float) -> tuple[str, float, list[tuple[float, float, float]]]:
    signal_at = calibration.get("face")["signal_at"]
    level = float(np.mean(values))
    smooth = np.convolve(np.pad(values, 1, mode="edge"), np.ones(3) / 3, "valid") if len(values) >= 3 else values
    regions = merge([(t, t + step, float(v)) for t, v, s in zip(times, values, smooth, strict=True) if s >= signal_at], gap=step)
    sustained = [r for r in regions if r[1] - r[0] >= 1.0]
    result = calibration.band("face", level)
    if len(values) < MIN_TRACK:
        result = "inconclusive"
    elif result != "signals_found" and sustained:
        result = "inconclusive"
    return result, level, regions


def conclude(times: list[float], values: np.ndarray, step: float, again: float) -> tuple[str, float, list[tuple[float, float, float]], bool]:
    """Result for one person after the re-compression test."""
    result, level, regions = decide(times, values, step)
    stable = survives(level, again)
    return (result if stable else "inconclusive"), level, regions, stable


def usable(times: list[float], sides: list[int], step: float) -> list[int]:
    """Samples clear enough to judge. Empty when the face is too small or on screen too briefly, since the model over-scores both."""
    large = [i for i, s in enumerate(sides) if s >= MIN_JUDGED_PX]
    return large if len(large) * step >= MIN_JUDGED_S else []


def rechecked(count: int) -> list[int]:
    return np.linspace(0, count - 1, min(RECHECKED, count)).astype(int).tolist()


def _recheck(items: list[dict]) -> float:
    return float(np.mean(face.score([_recompress(items[i]["crop"]) for i in rechecked(len(items))])))


def _sample(path, duration: float, progress=lambda share: None) -> dict:
    """Locate, track and score faces across evenly spaced frames."""
    rate = min(SAMPLES_PER_S, MAX_FRAMES / max(duration, 1))
    tracker, count, frames, pending, size = face.Tracker(max_gap_s=max(1.5, 3 / rate)), 0, 0, [], None

    def flush():
        if pending:
            for sample, value in zip(pending, face.score([s["crop"] for s in pending]), strict=True):
                sample["score"] = float(value)
            pending.clear()

    for frame in iter_frames(path, rate, MAX_FRAMES):
        frames += 1
        size = size or [frame.image.shape[1], frame.image.shape[0]]
        taken: set[int] = set()
        for found in face.locate(frame.image):
            sample = {"frame": frame.index, "time_s": frame.time_s, "box": list(found.box), "crop": found.crop}
            tracker.add(found, frame.time_s, sample, taken)
            count += 1
            pending.append(sample)
        if len(pending) >= 32:
            flush()
        progress(min(1, frame.time_s / max(duration, 0.1)))
    flush()
    tracks = sorted((t for t in tracker.tracks if len(t.items) >= MIN_TRACK), key=lambda t: t.items[0]["time_s"]) or tracker.tracks
    return {"rate": rate, "frames": frames, "samples": count, "size": size, "tracks": tracks}


def measure(path) -> list[dict]:
    """Every tracked face in a labelled clip with its raw scores. Used by scripts/calibrate.py, which then applies the same judge() as the product."""
    found = _sample(path, probe(path)["duration_s"] or 0)
    return [{"times": [s["time_s"] for s in t.items], "values": [s["score"] for s in t.items], "sides": [side(s["box"]) for s in t.items],
             "recompressed": face.score([_recompress(s["crop"]) for s in t.items]).tolist(), "step": 1 / found["rate"]} for t in found["tracks"][:MAX_FACES]]


def _video(ctx: Context) -> CheckResult:
    duration = probe(ctx.path)["duration_s"] or 0
    found = _sample(ctx.path, duration, lambda share: ctx.progress(0.05 + 0.75 * share))
    rate, tracks, frames, size = found["rate"], found["tracks"], found["frames"], found["size"]
    if not tracks:
        return CheckResult(status="not_applicable", summary=f"No face of at least {face.MIN_FACE_PX} pixels was found in {frames} sampled frames.",
                           scope=f"{frames} sampled frames", limitations=LIMITATIONS)

    refs, results, people, warnings, unjudged = [], [], [], [], []
    for number, track in enumerate(tracks[:MAX_FACES], 1):
        kept = [track.items[i] for i in usable([s["time_s"] for s in track.items], [side(s["box"]) for s in track.items], 1 / rate)]
        if not kept:
            unjudged.append(number)
            people.append({"face": number, "result": "not_examined", "score": None, "stable": None, "first_s": round(track.items[0]["time_s"], 2), "last_s": round(track.items[-1]["time_s"], 2), "samples": 0,
                           "timeline": [{"t": round(s["time_s"], 3), "frame": s["frame"], "score": None, "box": s["box"]} for s in track.items]})
            continue
        times, values = [s["time_s"] for s in kept], np.array([s["score"] for s in kept])
        result, level, regions, stable = conclude(times, values, 1 / rate, _recheck(kept))
        if not stable:
            warnings.append(f"Face {number}: the result changed after re-compression, so it is reported as inconclusive.")
        results.append(result)
        shown = sorted(kept, key=lambda s: -s["score"])[:3] if result != "no_signals_found" else [kept[len(kept) // 2]]
        for sample in sorted(shown, key=lambda s: s["time_s"]):
            crop_id = ctx.save_image("face_crop", sample["crop"], {"tool": "yunet+align", "frame": sample["frame"], "time_s": sample["time_s"], "box": sample["box"]})
            heat_id = ctx.save_image("influence_map", _overlay(sample["crop"], face.influence_map(sample["crop"])), {"tool": "occlusion 7x7", "frame": sample["frame"]}) if result != "no_signals_found" else None
            refs.append(Ref(id=f"P{number}.{sample['frame']}", type="video_frame", label=f"Face {number} at {clock(sample['time_s'])}", start_s=round(sample["time_s"], 3),
                            frame=sample["frame"], face=number, box=sample["box"], score=round(sample["score"], 3), artifact_id=crop_id, heatmap_id=heat_id))
        for a, b, top in regions[:8]:
            refs.append(Ref(id=f"P{number}.T{a:.1f}", type="time_range", label=f"Face {number}, {span(a, b)}", start_s=round(a, 2), end_s=round(b, 2), face=number, score=round(top, 3)))
        people.append({"face": number, "result": result, "score": round(level, 3), "stable": stable, "first_s": round(times[0], 2), "last_s": round(times[-1], 2), "samples": len(times),
                       "timeline": [{"t": round(s["time_s"], 3), "frame": s["frame"], "score": round(s["score"], 3), "box": s["box"]} for s in kept]})
        ctx.progress(0.8 + 0.18 * number / len(tracks))

    if unjudged:
        warnings.append(TOO_SMALL.format(numbers=", ".join(map(str, unjudged))))
    if not results:
        return CheckResult(status="not_applicable", summary=NOTHING_CLEAR, scope=f"{frames} sampled frames", limitations=LIMITATIONS, warnings=warnings)
    result = _combine(results)
    flagged = [p["face"] for p in people if p["result"] == "signals_found"]
    unclear = [p["face"] for p in people if p["result"] == "inconclusive"]
    names = ", ".join(str(n) for n in flagged or unclear)
    summary = {
        "signals_found": f"Face {names} shows signs of manipulation." if len(flagged) == 1 else f"Faces {names} show signs of manipulation.",
        "no_signals_found": "No signs of face manipulation were found. This does not establish that the video is genuine.",
        "inconclusive": f"This check cannot support a conclusion about face {names}." if len(unclear) == 1 else "This check cannot support a conclusion about the faces in this video.",
    }[result]
    if rate < SAMPLES_PER_S:
        warnings.append(f"This is a long video, so it was sampled {rate:.1f} times a second instead of {SAMPLES_PER_S:.0f}.")
    if len(tracks) > MAX_FACES:
        warnings.append(f"{len(tracks)} faces were found. The first {MAX_FACES} were examined.")
    return CheckResult(interpretation=result, summary=summary, scope=f"{found['samples']} face samples from {frames} frames, {rate:.1f} per second", score_name="Face-manipulation margin, mean over samples",
                       score_meaning="Raw model output. Higher is more like a manipulated face. It is not a probability.", calibration=calibration.public("face"),
                       refs=refs, limitations=LIMITATIONS, warnings=warnings,
                       data={"people": people, "size": size, "duration_s": round(duration, 2), "sample_rate": round(rate, 2)})


def run(ctx: Context) -> CheckResult:
    return _image(ctx) if ctx.kind == "image" else _video(ctx)
