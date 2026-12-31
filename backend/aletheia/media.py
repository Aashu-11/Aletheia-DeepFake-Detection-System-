"""Media decoding through PyAV. All times are seconds on the original presentation timeline."""
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

AUDIO_RATE = 16_000


@dataclass(frozen=True)
class Frame:
    index: int
    time_s: float
    image: np.ndarray


class MediaError(ValueError):
    """The file could not be decoded as the media type it claims to be."""


def probe(path: Path) -> dict:
    try:
        with av.open(str(path)) as c:
            duration = float(c.duration / av.time_base) if c.duration else None
            info = {
                "container": c.format.name,
                "duration_s": duration,
                "bit_rate": c.bit_rate or None,
                "tags": {k.lower(): v for k, v in c.metadata.items()},
                "video": None,
                "audio": None,
            }
            videos = [s for s in c.streams.video if not (s.disposition & av.stream.Disposition.attached_pic)]
            if videos:
                s = videos[0]
                average, base = s.average_rate, s.base_rate
                info["video"] = {
                    "codec": s.codec_context.name, "width": s.codec_context.width, "height": s.codec_context.height,
                    "fps": float(average) if average else None, "frames": s.frames or None,
                    "variable_frame_rate": bool(average and base and abs(float(average) - float(base)) > 0.5),
                    "tags": {k.lower(): v for k, v in s.metadata.items()},
                }
            if c.streams.audio:
                s = c.streams.audio[0]
                start = float(s.start_time * s.time_base) if s.start_time is not None else 0.0
                info["audio"] = {
                    "codec": s.codec_context.name, "sample_rate": s.codec_context.sample_rate,
                    "channels": s.codec_context.channels, "bit_rate": s.codec_context.bit_rate or None,
                    "start_s": start, "tags": {k.lower(): v for k, v in s.metadata.items()},
                }
            return info
    except (av.FFmpegError, IndexError, ValueError) as exc:
        raise MediaError(f"The file could not be opened as audio or video: {exc}") from exc


def iter_frames(path: Path, per_second: float, max_frames: int) -> Iterator[Frame]:
    """Yield frames at an even spacing in time, streaming so memory stays flat."""
    try:
        with av.open(str(path)) as c:
            stream = c.streams.video[0]
            stream.thread_type = "AUTO"
            origin = None
            step, due, produced = 1.0 / per_second, 0.0, 0
            for index, frame in enumerate(c.decode(stream)):
                if frame.time is None:
                    continue
                origin = frame.time if origin is None else origin
                if frame.time - origin + 1e-6 < due:
                    continue
                due = frame.time - origin + step
                yield Frame(index, float(frame.time), frame.to_ndarray(format="rgb24"))
                produced += 1
                if produced >= max_frames:
                    return
    except (av.FFmpegError, IndexError) as exc:
        raise MediaError(f"The video stream could not be decoded: {exc}") from exc


def load_audio(path: Path) -> tuple[np.ndarray, float]:
    """Return mono 16 kHz float32 samples and the offset of the first sample on the file timeline."""
    chunks, offset = [], None
    try:
        with av.open(str(path)) as c:
            stream = c.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_RATE)
            for frame in c.decode(stream):
                offset = float(frame.time or 0.0) if offset is None else offset
                chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(frame))
            chunks.extend(out.to_ndarray().reshape(-1) for out in resampler.resample(None))
    except (av.FFmpegError, IndexError) as exc:
        raise MediaError(f"The audio stream could not be decoded: {exc}") from exc
    if not chunks:
        raise MediaError("The audio stream contains no samples.")
    return np.concatenate(chunks).astype(np.float32), offset or 0.0


def opus_round_trip(samples: np.ndarray, bit_rate: int = 16_000) -> np.ndarray:
    """Re-encode the way messaging apps do and decode again, to test how stable a score is."""
    import io

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="ogg") as out:
        stream = out.add_stream("libopus", rate=48_000, layout="mono")
        stream.bit_rate = bit_rate
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48_000, frame_size=960)
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        source = av.AudioFrame.from_ndarray(pcm, format="s16", layout="mono")
        source.sample_rate = AUDIO_RATE
        frames = resampler.resample(source) + resampler.resample(None)
        for frame in frames:
            frame.pts = None
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    buffer.seek(0)
    chunks = []
    with av.open(buffer) as c:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_RATE)
        for frame in c.decode(audio=0):
            chunks.extend(o.to_ndarray().reshape(-1) for o in resampler.resample(frame))
        chunks.extend(o.to_ndarray().reshape(-1) for o in resampler.resample(None))
    return np.concatenate(chunks).astype(np.float32)[: len(samples)]
