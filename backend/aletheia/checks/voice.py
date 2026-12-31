"""Synthetic-voice check for audio files and the sound track of videos."""
import io

import numpy as np
from PIL import Image

from .. import calibration
from ..detectors import voice
from ..media import AUDIO_RATE, load_audio, opus_round_trip
from ..schema import CheckResult, Ref
from .base import Context, merge, span

LIMITATIONS = [
    "Looks for traces of speech synthesis and voice conversion. It cannot say who is speaking.",
    "Noise, music, overlapping speakers and repeated forwarding can hide traces or create false ones.",
    "A cloned voice from a tool the model has not seen may pass unnoticed.",
]


def _spectrogram(samples: np.ndarray, width: int = 1200, height: int = 200) -> Image.Image:
    size, hop = 1024, max(256, len(samples) // width)
    if len(samples) < size:
        samples = np.pad(samples, (0, size - len(samples)))
    starts = np.arange(0, len(samples) - size + 1, hop)
    window = np.hanning(size).astype(np.float32)
    power = np.stack([np.abs(np.fft.rfft(samples[s:s + size] * window))[: size // 2] for s in starts], 1)
    db = 20 * np.log10(power + 1e-6)
    top = np.percentile(db, 99.5)
    level = np.clip((db - (top - 70)) / 70, 0, 1)[::-1]
    low, high = np.array([12, 26, 38]), np.array([240, 196, 96])
    mid = np.array([38, 120, 128])
    x = level[..., None]
    colour = np.where(x < 0.5, low + (mid - low) * x * 2, mid + (high - mid) * (x - 0.5) * 2)
    return Image.fromarray(colour.astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR)


def _measurements(samples: np.ndarray) -> dict:
    """Descriptive signal measurements carried over from the original Aletheia audio page. Not used for the result."""
    size, hop = 2048, 512
    if len(samples) < size:
        samples = np.pad(samples, (0, size - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop]
    frames = frames[np.linspace(0, len(frames) - 1, min(len(frames), 2000)).astype(int)]
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) + 1e-10
    freqs = np.fft.rfftfreq(size, 1 / AUDIO_RATE)
    total = spectrum.sum(1)
    cumulative = np.cumsum(spectrum, 1) / total[:, None]
    return {
        "rms": float(np.sqrt(np.mean(samples**2))),
        "spectral_centroid_hz": float(np.mean((spectrum * freqs).sum(1) / total)),
        "spectral_rolloff_hz": float(np.mean(freqs[np.argmax(cumulative >= 0.85, axis=1)])),
        "spectral_flatness": float(np.mean(np.exp(np.mean(np.log(spectrum**2), 1)) / np.mean(spectrum**2, 1))),
        "zero_crossing_rate": float(np.mean(np.abs(np.diff(np.signbit(frames), axis=1)))),
        "bandwidth_99_hz": float(np.mean(freqs[np.argmax(cumulative >= 0.99, axis=1)])),
    }


def combined(score: voice.WindowScore) -> float:
    weights = calibration.get("voice")["weights"]
    return weights["spectral"] * score.spectral + weights["codec"] * score.codec


def decide(scores: list[voice.WindowScore]) -> tuple[str, float, list[tuple[float, float, float]]]:
    """Whole-file result from the median window, plus any sustained run of high windows."""
    signal_at = calibration.get("voice")["signal_at"]
    values = np.array([combined(s) for s in scores])
    level = float(np.median(values))
    high = values >= signal_at
    regions = merge([(s.start_s, s.end_s, float(v)) for s, v, h in zip(scores, values, high, strict=True) if h])
    longest = current = 0
    for flag in high:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    result = calibration.band("voice", level)
    if result != "signals_found" and longest >= 3:
        result = "signals_found"
    elif result == "no_signals_found" and longest >= 1:
        result = "inconclusive"
    return result, level, regions


def conclude(scores: list[voice.WindowScore], recoded: list[voice.WindowScore]) -> tuple[str, bool, float | None]:
    """Final result after the re-compression test. Any change of result makes the check inconclusive."""
    result, _, _ = decide(scores)
    if not recoded:
        return "inconclusive", False, None
    again, level, _ = decide(recoded)
    return (result if again == result else "inconclusive"), again == result, level


def run(ctx: Context) -> CheckResult:
    samples, offset = load_audio(ctx.path)
    duration = len(samples) / AUDIO_RATE
    ctx.progress(0.2)
    if duration < voice.MIN_SPEECH_S:
        return CheckResult(status="unsupported", summary=f"The recording is {duration:.1f} s long. At least {voice.MIN_SPEECH_S:.0f} s is needed.", limitations=LIMITATIONS)
    scores = voice.score_windows(samples)
    if not scores:
        return CheckResult(status="not_applicable", summary="The recording is silent, so there is no voice to examine.", limitations=LIMITATIONS)
    ctx.progress(0.6)
    result, level, regions = decide(scores)

    warnings = []
    first = result
    result, stable, recoded_level = conclude(scores, voice.score_windows(opus_round_trip(samples)))
    if result != first:
        warnings.append("The result changed when the audio was re-compressed the way messaging apps do, so it is reported as inconclusive.")
    if duration < 3:
        warnings.append("This is a very short recording. Short clips give less reliable results.")
    ctx.progress(0.85)

    peaks = np.abs(samples[: len(samples) // 600 * 600]).reshape(600, -1).max(1) if len(samples) >= 600 else np.abs(samples)
    picture = _spectrogram(samples)
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    spectrogram = ctx.save("spectrogram", buffer.getvalue(), ".png", "image/png", {"tool": "numpy", "window": 1024, "range_db": 70})

    refs = [Ref(id=f"T{i}", type="time_range", label=span(offset + a, offset + b), start_s=round(offset + a, 2), end_s=round(offset + b, 2), score=round(s, 3))
            for i, (a, b, s) in enumerate(regions[:20], 1)]
    if not refs:
        refs = [Ref(id="F", type="whole_file", label="Whole recording", score=round(level, 3))]
    total = sum(b - a for a, b, _ in regions)
    summary = {
        "signals_found": f"Traces of synthetic speech in {total:.0f} of {duration:.0f} seconds. Listen to the marked parts first.",
        "no_signals_found": "No traces of synthetic speech were found. This does not establish that the voice is genuine.",
        "inconclusive": "This check cannot support a conclusion about the voice in this recording.",
    }[result]
    return CheckResult(
        interpretation=result, summary=summary, scope=f"{len(scores)} overlapping windows of {voice.WINDOW_S:.1f} s across {duration:.1f} s of sound",
        score_name="Synthetic-speech score, median window", score_meaning="Two model outputs combined with fixed weights. Higher is more like synthetic speech. It is not a probability.",
        calibration=calibration.public("voice"), refs=refs, limitations=LIMITATIONS, warnings=warnings,
        data={
            "score": round(level, 3), "duration_s": round(duration, 2), "offset_s": round(offset, 3),
            "windows": [{"start_s": round(offset + s.start_s, 2), "end_s": round(offset + s.end_s, 2), "score": round(combined(s), 3), "spectral": round(s.spectral, 3), "codec": round(s.codec, 3)} for s in scores],
            "stability": {"test": "Opus 16 kbit/s re-encode", "stable": stable, "score": None if recoded_level is None else round(recoded_level, 3)},
            "peaks": [round(float(p), 3) for p in peaks], "spectrogram_id": spectrogram, "measurements": _measurements(samples),
        },
    )
