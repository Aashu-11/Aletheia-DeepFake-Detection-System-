"""Device selection and deterministic inference settings."""
from functools import lru_cache

import torch

from ..config import get_settings


@lru_cache
def device() -> torch.device:
    choice = get_settings().device
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    return torch.device(choice)


def dtype() -> torch.dtype:
    return torch.float16 if device().type == "cuda" else torch.float32


def hardware() -> str:
    d = device()
    return torch.cuda.get_device_name(d) if d.type == "cuda" else "CPU"
