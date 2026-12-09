"""Minimal pure-Python stand-in for torchvision, used by the Patram worker.

Patram's image processor only needs torchvision.transforms.InterpolationMode and
torchvision.transforms.functional.resize on tensors. The real torchvision ships a
native extension (_C.pyd) that Windows Application Control / Smart App Control can
block ("Bad Image", 0xc0e90002), so the worker uses this stand-in instead. The resize
below follows torchvision 0.25's tensor code path exactly (float interpolate,
align_corners=False, round + cast back for integer images).
"""
__version__ = "0.25.0+shim"

from . import io, transforms  # noqa: E402,F401
