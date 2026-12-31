"""Whole-image synthetic-image detection (Community Forensics ViT-S/16, 384 px)."""
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

from .registry import verify
from .runtime import device

RESIZE, CROP = 440, 384
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, dim * 3), "proj": nn.Linear(dim, dim)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, dim * 4), "fc2": nn.Linear(dim * 4, dim)})

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class _ViT(nn.Module):
    """Minimal ViT-S/16 whose parameter names match the published checkpoint."""

    def __init__(self, dim: int = 384, depth: int = 12, heads: int = 6):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (CROP // 16) ** 2 + 1, dim))
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, 16, 16)})
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0]).squeeze(1)


@lru_cache
def _model() -> _ViT:
    net = _ViT()
    net.load_state_dict(load_file(str(verify("synthetic_image").path("model.safetensors"))))
    return net.to(device()).eval()


def _prepare(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    ratio = RESIZE / min(image.size)
    image = image.resize((max(CROP, round(image.width * ratio)), max(CROP, round(image.height * ratio))), Image.Resampling.BICUBIC)
    left, top = (image.width - CROP) // 2, (image.height - CROP) // 2
    pixels = np.asarray(image.crop((left, top, left + CROP, top + CROP)), np.float32) / 255
    return (torch.from_numpy(pixels).permute(2, 0, 1) - _MEAN) / _STD


@torch.inference_mode()
def score(images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    """Raw logit. Higher means more like a generated image."""
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([_prepare(im) for im in images[i:i + batch_size]]).to(device())
        out.append(_model()(batch).float().cpu().numpy())
    return np.concatenate(out)
