"""Video reading is not used by the OCR app; these stand-ins only satisfy imports."""


def _missing(name):
    def f(*a, **k):
        raise NotImplementedError(f"torchvision.io.{name} is not available in the Patram worker")
    return f


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _missing(name)
