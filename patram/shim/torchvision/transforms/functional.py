from __future__ import annotations

import torch
from torch.nn.functional import interpolate

from . import InterpolationMode

_INT = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def resize(img: torch.Tensor, size, interpolation=InterpolationMode.BILINEAR, max_size=None, antialias=True):
    """torchvision.transforms.functional.resize for tensors [..., C, H, W] with an exact [h, w] size."""
    if not isinstance(img, torch.Tensor):
        raise TypeError("this torchvision stand-in resizes tensors only")
    if isinstance(interpolation, int):
        interpolation = {0: InterpolationMode.NEAREST, 2: InterpolationMode.BILINEAR,
                         3: InterpolationMode.BICUBIC}[interpolation]
    mode = interpolation.value
    if mode not in ("nearest", "nearest-exact", "bilinear", "bicubic"):
        raise ValueError(f"interpolation {mode} is not supported for tensors")
    if isinstance(size, int) or len(size) != 2:
        raise ValueError("this stand-in needs size=[h, w]")
    size = [int(size[0]), int(size[1])]
    squeeze = img.ndim == 3
    if squeeze:
        img = img.unsqueeze(0)
    out_dtype = img.dtype
    cast = out_dtype not in (torch.float32, torch.float64)
    if cast:
        img = img.to(torch.float32)
    align = False if mode in ("bilinear", "bicubic") else None
    img = interpolate(img, size=size, mode=mode, align_corners=align,
                      antialias=bool(antialias) if mode in ("bilinear", "bicubic") else False)
    if mode == "bicubic" and out_dtype == torch.uint8:
        img = img.clamp(min=0, max=255)
    if squeeze:
        img = img.squeeze(0)
    if cast:
        if out_dtype in _INT:
            img = torch.round(img)
        img = img.to(out_dtype)
    return img


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def f(*a, **k):
        raise NotImplementedError(f"torchvision.transforms.functional.{name} is not available in the Patram worker")
    return f
