"""Synthetic-speech detection on 4.04 s windows, so a result can point at a time range.

Two separately trained models score every window. calibration.json holds the weights that combine them.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2Config, Wav2Vec2ForSequenceClassification

from ..media import AUDIO_RATE
from .registry import verify
from .runtime import device, dtype
from .vendor.ishiki.core import WINDOW, IshikiDetector

WINDOW_S = WINDOW / AUDIO_RATE
HOP_S = 2.0
MIN_SPEECH_S = 1.0
SILENCE_RMS = 0.003


@dataclass(frozen=True)
class WindowScore:
    start_s: float
    end_s: float
    spectral: float
    codec: float


@lru_cache
def _spectral() -> IshikiDetector:
    spec = verify("voice_spectral")
    net = IshikiDetector("86.8M", str(spec.path("model.safetensors")), str(spec.path("config.json")), device=str(device()))
    return net.to(device()).eval()


@lru_cache
def _codec() -> Wav2Vec2ForSequenceClassification:
    spec = verify("voice_codec")
    net = Wav2Vec2ForSequenceClassification(Wav2Vec2Config.from_json_file(str(spec.path("config.json"))))
    net.load_state_dict(load_file(str(spec.path("model.safetensors"))))
    return net.to(device(), dtype()).eval()


def windows(samples: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    n = len(samples)
    if n <= WINDOW:
        return [(0, n, np.tile(samples, WINDOW // max(n, 1) + 1)[:WINDOW])]
    starts = list(range(0, n - WINDOW + 1, int(HOP_S * AUDIO_RATE)))
    if starts[-1] + WINDOW < n:
        starts.append(n - WINDOW)
    return [(s, s + WINDOW, samples[s:s + WINDOW]) for s in starts]


@torch.inference_mode()
def score_batch(batch: np.ndarray, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Raw output of both models. Higher means more like synthetic speech."""
    spectral, codec = [], []
    for i in range(0, len(batch), batch_size):
        x = torch.from_numpy(batch[i:i + batch_size].astype(np.float32)).to(device())
        spectral.append(_spectral()(x).float().cpu().numpy())
        normal = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True, correction=0) + 1e-7)
        logits = _codec()(normal.to(dtype())).logits.float()
        codec.append((logits[:, 0] - logits[:, 1]).cpu().numpy())
    return np.concatenate(spectral), np.concatenate(codec)


def score_windows(samples: np.ndarray) -> list[WindowScore]:
    kept = [(a, b, w) for a, b, w in windows(samples) if float(np.sqrt(np.mean(w**2))) >= SILENCE_RMS]
    if not kept:
        return []
    spectral, codec = score_batch(np.stack([w for *_, w in kept]))
    return [WindowScore(a / AUDIO_RATE, b / AUDIO_RATE, float(s), float(c)) for (a, b, _), s, c in zip(kept, spectral, codec, strict=True)]
