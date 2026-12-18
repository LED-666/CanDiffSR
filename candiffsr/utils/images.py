"""Deterministic image preprocessing, filename-derived seeding, and optional color alignment."""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor

from candiffsr.utils.color_fix import adain_color_fix, wavelet_color_fix

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def filename_seed(base_seed: int, filename: str) -> int:
    """Derive a reproducible 32-bit per-image seed from (base_seed, filename)."""
    return int.from_bytes(hashlib.sha256(f"{base_seed}:{filename}".encode("utf-8")).digest()[:4], "little")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def bicubic_resize_back(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    """Exact paper x4 pre-upsampling: FP32 bicubic (align_corners=False, antialias=False) + RGB8 round."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(tensor, size=target_size, mode="bicubic", align_corners=False, antialias=False)
    out = (tensor[0] * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(out)


def reflect_pad_to_size(image: Image.Image, target_h: int, target_w: int) -> tuple[Image.Image, tuple[int, int]]:
    """Reflect-pad a smaller RGB image on bottom/right to (target_w, target_h)."""
    orig_w, orig_h = image.size
    if orig_h > target_h or orig_w > target_w:
        raise ValueError(f"Image size ({orig_w}x{orig_h}) exceeds target ({target_w}x{target_h}).")
    if orig_h == target_h and orig_w == target_w:
        return image, (orig_w, orig_h)
    arr = np.asarray(image.convert("RGB"))
    pad_h, pad_w = target_h - orig_h, target_w - orig_w
    padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    return Image.fromarray(padded), (orig_w, orig_h)


def pil_to_model_tensor(image: Image.Image, device: torch.device) -> torch.Tensor:
    return to_tensor(image.convert("RGB")).unsqueeze(0).to(device) * 2.0 - 1.0


def model_tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    return to_pil_image((tensor[0].float().cpu() * 0.5 + 0.5).clamp(0.0, 1.0))


def apply_color_fix(sr: Image.Image, reference_lq: Image.Image, method: str) -> Image.Image:
    if method == "none":
        return sr
    if method == "adain":
        return adain_color_fix(target=sr, source=reference_lq)
    if method == "wavelet":
        return wavelet_color_fix(target=sr, source=reference_lq)
    raise ValueError(f"Unsupported align_method: {method!r} (expected 'none', 'adain', or 'wavelet').")
