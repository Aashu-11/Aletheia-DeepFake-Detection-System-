"""Face location (YuNet), alignment, tracking and face-manipulation scoring (GenD on CLIP ViT-L/14)."""
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import CLIPVisionConfig, CLIPVisionModel

from .registry import verify
from .runtime import device, dtype

CROP = 224
MIN_FACE_PX = 48
DETECT_LONG_EDGE = 960
_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


@dataclass
class Face:
    box: tuple[int, int, int, int]
    landmarks: np.ndarray
    confidence: float
    crop: np.ndarray


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int]
    last_seen: float
    items: list = field(default_factory=list)


@lru_cache
def _detector() -> cv2.FaceDetectorYN:
    spec = verify("face_locator")
    return cv2.FaceDetectorYN.create(str(spec.path(next(iter(spec.files)))), "", (320, 320), 0.8, 0.3, 50)


def align(image: np.ndarray, landmarks: np.ndarray, size: int = CROP, scale: float = 1.3) -> np.ndarray:
    margin = size * (scale - 1) / 2
    target = (_TEMPLATE * size / 112 + margin) * size / (size + 2 * margin)
    matrix, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), target.astype(np.float32), method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Face alignment failed")
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_AREA if matrix[0, 0] < 1 else cv2.INTER_CUBIC)


def locate(image: np.ndarray) -> list[Face]:
    h, w = image.shape[:2]
    ratio = min(1.0, DETECT_LONG_EDGE / max(h, w))
    small = cv2.resize(image, (max(1, int(w * ratio)), max(1, int(h * ratio))), interpolation=cv2.INTER_AREA) if ratio < 1 else image
    detector = _detector()
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, found = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    faces = []
    for row in found if found is not None else []:
        row = row.astype(np.float64)
        x, y, bw, bh = row[:4] / ratio
        if min(bw, bh) < MIN_FACE_PX:
            continue
        points = (row[4:14] / ratio).reshape(5, 2)
        box = (max(0, int(x)), max(0, int(y)), min(w, int(x + bw)), min(h, int(y + bh)))
        try:
            faces.append(Face(box, points, float(row[14]), align(image, points)))
        except (ValueError, cv2.error):
            continue
    return sorted(faces, key=lambda f: f.box[0])


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area else 0.0


class Tracker:
    """Groups faces across sampled frames by overlap, falling back to centre distance."""

    def __init__(self, max_gap_s: float = 1.5):
        self.tracks: list[Track] = []
        self.max_gap_s = max_gap_s

    def add(self, face: Face, time_s: float, item, taken: set[int]) -> int:
        best, best_value = None, 0.0
        cx, cy, width = (face.box[0] + face.box[2]) / 2, (face.box[1] + face.box[3]) / 2, face.box[2] - face.box[0]
        for track in self.tracks:
            if track.id in taken or time_s - track.last_seen > self.max_gap_s:
                continue
            tx, ty, tw = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2, track.box[2] - track.box[0]
            distance = np.hypot(cx - tx, cy - ty) / max(width, tw, 1)
            similar = 0.5 < width / max(tw, 1) < 2
            value = _iou(face.box, track.box) + (0.5 * (1 - distance) if distance < 1 and similar else 0)
            if value > max(best_value, 0.1):
                best, best_value = track, value
        if best is None:
            best = Track(len(self.tracks), face.box, time_s)
            self.tracks.append(best)
        best.box, best.last_seen = face.box, time_s
        best.items.append(item)
        taken.add(best.id)
        return best.id


class _GenD(nn.Module):
    def __init__(self):
        super().__init__()
        config = CLIPVisionConfig(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
                                  image_size=224, patch_size=14, projection_dim=768, hidden_act="quick_gelu")
        self.vision = CLIPVisionModel(config)
        self.head = nn.Linear(1024, 2)

    def forward(self, pixels):
        pooled = self.vision(pixels).pooler_output
        return self.head(F.normalize(pooled.float(), dim=1).to(self.head.weight.dtype))


@lru_cache
def _model() -> _GenD:
    spec = verify("face_manipulation")
    state = load_file(str(spec.path("model.safetensors")))
    net = _GenD()
    own = set(net.vision.state_dict())
    prefix = "vision_model." if any(k.startswith("vision_model.") for k in own) else ""
    vision = {k.replace("feature_extractor.vision_model.", prefix): v for k, v in state.items() if k.startswith("feature_extractor.vision_model.")}
    missing, unexpected = net.vision.load_state_dict(vision, strict=False)
    if [m for m in missing if "position_ids" not in m] or [u for u in unexpected if "position_ids" not in u]:
        raise RuntimeError(f"Face model layout changed: missing={missing[:3]} unexpected={unexpected[:3]}")
    net.head.load_state_dict({"weight": state["model.linear.weight"], "bias": state["model.linear.bias"]})
    return net.to(device(), dtype()).eval()


def _pixels(crops: list[np.ndarray]) -> torch.Tensor:
    batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255
    return ((batch - _MEAN) / _STD).to(device(), dtype())


@torch.inference_mode()
def score(crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Logit margin, fake minus real. Higher means more like a manipulated face."""
    out = []
    for i in range(0, len(crops), batch_size):
        logits = _model()(_pixels(crops[i:i + batch_size])).float()
        out.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def influence_map(crop: np.ndarray, grid: int = 7) -> np.ndarray:
    """Occlusion map: how far the score drops when each area is hidden. Shows model sensitivity, not proof of editing."""
    cell = CROP // grid
    blurred = cv2.GaussianBlur(crop, (0, 0), 12)
    variants = [crop]
    for gy in range(grid):
        for gx in range(grid):
            masked = crop.copy()
            region = np.s_[gy * cell:(gy + 1) * cell, gx * cell:(gx + 1) * cell]
            masked[region] = blurred[region]
            variants.append(masked)
    scores = score(variants)
    drops = np.clip(scores[0] - scores[1:], 0, None).reshape(grid, grid)
    drops = drops / drops.max() if drops.max() > 1e-6 else drops
    return cv2.resize(drops.astype(np.float32), (CROP, CROP), interpolation=cv2.INTER_CUBIC).clip(0, 1)
