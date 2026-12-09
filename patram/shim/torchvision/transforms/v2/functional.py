"""Only resize is implemented (same code as transforms.functional.resize); anything else
raises when it is called, so a missing piece shows up as a clear error, not a wrong result."""
from .. import InterpolationMode  # noqa: F401
from ..functional import resize  # noqa: F401


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def f(*a, **k):
        raise NotImplementedError(f"torchvision.transforms.v2.functional.{name} is not available in the Patram worker")
    return f
