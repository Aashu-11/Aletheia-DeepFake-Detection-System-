"""Speech to text with word times, so every quoted phrase can be played back."""
from functools import lru_cache

from ..detectors.registry import verify
from ..detectors.runtime import device
from ..entities import direction
from ..media import AUDIO_RATE, load_audio
from ..schema import CheckResult, Ref
from .base import Context, span
from .text import counted, entity_refs

LIMITATIONS = [
    "A machine transcript. Names, numbers and account details must be checked against the recording.",
    "Speakers are not separated or identified.",
]


@lru_cache
def _model():
    from faster_whisper import WhisperModel
    spec = verify("whisper")
    gpu = device().type == "cuda"
    return WhisperModel(str(spec.folder), device="cuda" if gpu else "cpu", compute_type="int8_float16" if gpu else "int8", local_files_only=True)


def run(ctx: Context) -> CheckResult:
    samples, offset = load_audio(ctx.path)
    duration = len(samples) / AUDIO_RATE
    segments, info = _model().transcribe(samples, beam_size=5, vad_filter=True, word_timestamps=True, condition_on_previous_text=False, temperature=0.0)
    rows, text = [], ""
    for segment in segments:
        content = segment.text.strip()
        if not content or segment.no_speech_prob > 0.8 and segment.avg_logprob < -1:
            continue
        start = len(text) + (1 if text else 0)
        text += ("\n" if text else "") + content
        rows.append({"start_s": round(offset + segment.start, 2), "end_s": round(offset + segment.end, 2), "text": content, "char_start": start, "char_end": len(text),
                     "unsure": segment.avg_logprob < -0.8, "words": [[round(offset + w.start, 2), round(offset + w.end, 2), w.word, round(w.probability, 2)] for w in segment.words or []]})
        ctx.progress(min(0.95, segment.end / max(duration, 0.1)))
    if not rows:
        return CheckResult(status="not_applicable", summary="No speech was recognised in this recording.", limitations=LIMITATIONS)
    refs, entities = entity_refs(text)
    for ref in refs:
        row = next(r for r in rows if r["char_start"] <= ref.char_start < max(r["char_end"], r["char_start"] + 1))
        ref.start_s, ref.end_s = row["start_s"], row["end_s"]
        ref.label += f" ({span(row['start_s'], row['end_s'])})"
    unsure = sum(r["unsure"] for r in rows)
    warnings = [f"{unsure} of {len(rows)} passages were hard to hear. Check them first."] if unsure else []
    if info.language_probability < 0.6:
        warnings.append("The language could not be identified with confidence.")
    if info.language not in ("ar", "en"):
        warnings.append("The speech was not recognised as Arabic or English, so this transcript may be wrong.")
    refs += [Ref(id=f"L{i}", type="time_range", label=span(r["start_s"], r["end_s"]), start_s=r["start_s"], end_s=r["end_s"], text=r["text"][:300]) for i, r in enumerate(rows[:200], 1)]
    return CheckResult(interpretation="informational", summary=counted(entities), scope=f"{duration:.1f} s of sound", refs=refs, limitations=LIMITATIONS, warnings=warnings,
                       data={"text": text, "direction": direction(text), "language": info.language, "language_probability": round(info.language_probability, 3), "segments": rows, "entities": entities})
