"""
Scan-quality cleanup before OCR (all offline, OpenCV only; optional UVDoc model).

prepare() first measures the page (blur, noise, contrast, uneven lighting,
text size, whether it is a photo of a sheet on a background) and then applies
only the steps the page needs:

 1. page crop + perspective fix   phone photos: the sheet is found and flattened
 2. dewarp (optional)             curled / folded pages, UVDoc ONNX model
 3. text-size aware resizing      small text is enlarged, big pages are only
                                  shrunk as far as the text stays readable
 4. shadow / lighting removal     the slowly varying light field is divided out
 5. denoise                       strength follows the measured noise level
 6. contrast stretch              faded scans
 7. sharpen                       slightly blurred photos

Each step is skipped on clean pages, so a good scan is passed through
unchanged. Modes: "off" (only the size limit, as before), "auto" (measure,
then apply what is needed) and "on" (same steps with lower thresholds).
The page is never binarised: the AI readers read grey/colour better.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .paths import MODELS

UVDOC = MODELS / "preprocess" / "UVDoc.onnx"
# text sizes are median character-blob heights (about the x-height of the font)
TEXT_TARGET = 18        # wanted size after enlarging small text
TEXT_MIN = 12           # never shrink a page so that text drops below this
UPSCALE_BELOW = 10      # enlarge pages whose text is smaller than this
HARD_MAX_SIDE = 4200    # absolute limit on the page size (memory / time)
BLURRED = 80            # contrast-normalised Laplacian variance below this = blurred


@dataclass
class Quality:
    blur: float = 0.0          # variance of the Laplacian at a fixed scale (low = blurred)
    noise: float = 0.0         # estimated noise sigma (grey levels)
    contrast: float = 0.0      # 1st-99th percentile spread of grey levels
    lighting: float = 0.0      # unevenness of the paper brightness (0 = even)
    text_h: float = 0.0        # median character height in px (0 = unknown)
    quad: Optional[np.ndarray] = None   # page corners when the image is a photo of a sheet
    poor: bool = False         # overall: a poor scan / photo
    issues: list = field(default_factory=list)

    def summary(self) -> str:
        return (f"blur {self.blur:.0f}, noise {self.noise:.1f}, contrast {self.contrast:.0f}, "
                f"lighting {self.lighting:.2f}, text {self.text_h:.0f}px")


# ------------------------------------------------------------------ measuring
def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _resize_max(img: np.ndarray, side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    f = min(1.0, side / max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return img, f


def noise_sigma(gray: np.ndarray) -> float:
    """Noise sigma from Immerkaer's Laplacian-difference filter, with a median
    (robust to text edges, which are sparse) instead of the mean."""
    g = gray.astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    r = np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1])
    return float(np.median(r) / 0.6745 / 6.0)


def ink_contrast(gray: np.ndarray) -> float:
    """Paper brightness minus ink darkness (255 for black ink on white paper)."""
    paper = float(np.percentile(gray, 60))
    dark = gray[gray < paper - 25]
    if dark.size < 0.001 * gray.size:
        return 255.0  # (almost) no ink: nothing to stretch
    return paper - float(np.percentile(dark, 5))


def text_height(gray: np.ndarray) -> float:
    """Median height of character-like connected components (0 when none)."""
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n < 2:
        return 0.0
    w, h, area = stats[1:, 2], stats[1:, 3], stats[1:, 4]
    ok = (h >= 4) & (h <= 300) & (w <= 4 * h) & (w >= 1) & (area >= 8) & (area <= 0.9 * w * h + 1)
    hs = h[ok]
    if hs.size < 15:
        return 0.0
    return float(np.median(hs))


def light_field(gray: np.ndarray, text_h: float) -> np.ndarray:
    """Paper brightness without the ink: grey-level closing (removes dark strokes)
    at a reduced scale, then heavy smoothing so only slow changes remain."""
    small, f = _resize_max(gray, 900)
    k = int(max(9, (text_h or 20) * f * 2.5)) | 1
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, min(k * 2 + 1, 255))
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=max(small.shape) / 40)
    return cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)


def find_page_quad(img: np.ndarray) -> Optional[np.ndarray]:
    """Corners (TL, TR, BR, BL; full-resolution coordinates) of a sheet of paper that
    lies on a darker background, or None for a normal scan."""
    small, f = _resize_max(img, 1000)
    g = cv2.GaussianBlur(_gray(small), (5, 5), 0)
    H, W = g.shape
    # the border of a scan is paper; the border of a photo is the table / background
    border = np.concatenate([g[:8].ravel(), g[-8:].ravel(), g[:, :8].ravel(), g[:, -8:].ravel()])
    best = None
    for mask in _page_masks(g):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            area = cv2.contourArea(c)
            if area < 0.2 * H * W or area > 0.97 * H * W:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            quad = None
            for eps in (0.01, 0.02, 0.03, 0.05):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4:
                    quad = ap.reshape(4, 2).astype(np.float32)
                    break
            if quad is None:
                continue
            if cv2.contourArea(quad) < 0.85 * cv2.contourArea(hull):
                continue
            inside = np.zeros_like(g)
            cv2.fillConvexPoly(inside, quad.astype(np.int32), 255)
            paper = float(np.median(g[inside > 0]))
            back = float(np.median(g[inside == 0])) if (inside == 0).any() else paper
            if paper - back < 25 or paper - float(np.median(border)) < 25:
                continue  # no clear paper/background contrast: not a photographed sheet
            # most of the image border must be background (a shadow across a scan
            # also makes a dark region, but the sheet then touches the edges)
            edge = np.ones_like(g, dtype=bool)
            edge[6:-6, 6:-6] = False
            if (inside[edge] == 0).mean() < 0.6:
                continue
            # the background must be fairly uniform compared with the paper/background step
            if float(np.std(g[inside == 0])) > 0.6 * (paper - back):
                continue
            if best is None or area > best[0]:
                best = (area, quad)
        if best is not None:
            break
    if best is None:
        return None
    return _order(best[1] / f)


def _page_masks(g: np.ndarray):
    """Candidate 'paper' masks: brightness (Otsu) first, then edges."""
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    yield otsu
    edges = cv2.Canny(g, 30, 90)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    filled = edges.copy()
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    yield filled


def _order(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def assess(img: np.ndarray) -> Quality:
    q = Quality()
    g = _gray(img)
    q.text_h = text_height(g)
    # blur at a scale where text has a comparable size on every page
    scale = (24.0 / q.text_h) if q.text_h else min(1.0, 1600 / max(g.shape))
    scale = float(np.clip(scale, 0.2, 2.0))
    gs = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    q.contrast = ink_contrast(g)
    # sharpness relative to the contrast (a faded page is not a blurred page)
    q.blur = float(cv2.Laplacian(gs, cv2.CV_64F).var()) / max(q.contrast / 255.0, 0.1) ** 2
    q.noise = noise_sigma(_resize_max(g, 2000)[0])
    q.quad = find_page_quad(img)
    field_ = light_field(g, q.text_h)
    if q.quad is not None:  # judge the lighting on the sheet only
        mask = np.zeros_like(g)
        cv2.fillConvexPoly(mask, q.quad.astype(np.int32), 255)
        vals = field_[mask > 0]
    else:
        vals = field_.ravel()
    lo, hi = np.percentile(vals, (5, 95))
    q.lighting = float((hi - lo) / max(hi, 1))
    if q.quad is not None:
        q.issues.append("photo of a page")
    if q.lighting > 0.15:
        q.issues.append("uneven lighting / shadow")
    if q.noise > 4:
        q.issues.append("noisy")
    if q.contrast < 140:
        q.issues.append("low contrast")
    if q.blur < BLURRED:
        q.issues.append("blurred")
    if q.text_h and q.text_h < UPSCALE_BELOW:
        q.issues.append("small text")
    q.poor = bool(q.issues)
    return q


# ------------------------------------------------------------------ steps
def warp_page(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def remove_shadows(img: np.ndarray, text_h: float) -> np.ndarray:
    """Divide every channel by its paper-brightness field: shadows, vignetting and
    yellowed paper become white, ink keeps its colour and darkness."""
    out = np.empty_like(img)
    chans = cv2.split(img) if img.ndim == 3 else [img]
    res = []
    for c in chans:
        bg = light_field(c, text_h).astype(np.float32)
        r = c.astype(np.float32) / np.maximum(bg, 1) * 255.0
        # 1st percentile of the ink stays put, so dark text is not washed out
        res.append(np.clip(r * (250.0 / 255.0), 0, 255).astype(np.uint8))
    out = cv2.merge(res) if img.ndim == 3 else res[0]
    return out


def denoise(img: np.ndarray, sigma: float) -> np.ndarray:
    # gentle: stronger filtering smears thin strokes and costs more accuracy than
    # the noise itself (measured with PaddleOCR on a sigma-28 noisy page)
    h = float(np.clip(sigma * 0.45, 3, 6))
    if img.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, h, 7, 21)


def stretch_contrast(img: np.ndarray) -> np.ndarray:
    """Levels: 0.5th percentile -> black, 99.5th -> white (same for every channel)."""
    g = _gray(img)
    lo, hi = np.percentile(g, (0.5, 99.5))
    if hi - lo < 10:
        return img
    lut = np.clip((np.arange(256) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def sharpen(img: np.ndarray, text_h: float, amount: float = 0.8) -> np.ndarray:
    sigma = float(np.clip((text_h or 20) / 18.0, 0.8, 2.5))
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def resize_for_text(img: np.ndarray, text_h: float, max_side: int) -> tuple[np.ndarray, float]:
    """Scale so text is readable: enlarge small text (up to 3x), and when the page is
    larger than max_side only shrink as far as the text stays >= TEXT_MIN px."""
    h, w = img.shape[:2]
    side = max(h, w)
    f = 1.0
    if text_h and text_h < UPSCALE_BELOW:
        f = min(2.0, TEXT_TARGET / text_h)
    elif max_side and side > max_side:
        f = max_side / side
        if text_h and text_h * f < TEXT_MIN:
            f = min(1.0, TEXT_MIN / text_h)
    f = min(f, HARD_MAX_SIDE / side)
    if abs(f - 1.0) < 0.03:
        return img, 1.0
    interp = cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=interp), f


# ------------------------------------------------------------------ dewarp
_uvdoc = None


def dewarp_available() -> bool:
    return UVDOC.exists()


def dewarp(img: np.ndarray) -> Optional[np.ndarray]:
    """Flatten a curled / folded page with the UVDoc model (ONNX). Returns None when
    the model is missing or its outputs are not understood."""
    global _uvdoc
    if not UVDOC.exists():
        return None
    import onnxruntime as ort

    if _uvdoc is None:
        _uvdoc = ort.InferenceSession(str(UVDOC), providers=["CPUExecutionProvider"])
    sess = _uvdoc
    inp = sess.get_inputs()[0]
    shape = inp.shape  # [N, 3, H, W]; H/W may be symbolic
    fixed = all(isinstance(x, int) for x in shape[2:])
    H, W = (shape[2], shape[3]) if fixed else (712, 488)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA) if fixed else rgb
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    outs = sess.run(None, {inp.name: x})
    o = outs[0]
    if o.ndim == 4 and o.shape[1] == 2:  # sampling grid in [-1, 1]: (N, 2, gh, gw)
        grid = np.transpose(o[0], (1, 2, 0))  # gh, gw, 2
        h, w = img.shape[:2]
        gx = cv2.resize(grid[..., 0], (w, h), interpolation=cv2.INTER_CUBIC)
        gy = cv2.resize(grid[..., 1], (w, h), interpolation=cv2.INTER_CUBIC)
        mx = ((gx + 1) * 0.5 * (w - 1)).astype(np.float32)
        my = ((gy + 1) * 0.5 * (h - 1)).astype(np.float32)
        return cv2.remap(img, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if o.ndim == 4 and o.shape[1] == 3:  # unwarped image (N, 3, H, W), 0..1 or 0..255
        im = np.transpose(o[0], (1, 2, 0))
        if im.max() <= 1.5:
            im = im * 255.0
        return cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return None


# ------------------------------------------------------------------ pipeline
def prepare(img: np.ndarray, mode: str = "auto", max_side: int = 2400, use_dewarp: bool = False,
            log: Optional[list] = None, skip: frozenset = frozenset()) -> tuple[np.ndarray, Quality]:
    """Clean a page for OCR. Returns the cleaned image and the measured quality.
    Steps that were applied are appended to `log` (shown in the page notes)."""
    log = log if log is not None else []
    mode = {True: "auto", False: "off"}.get(mode, mode)  # type: ignore[arg-type]
    if mode == "off":
        h, w = img.shape[:2]
        if max_side and max(h, w) > max_side:
            f = max_side / max(h, w)
            img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        return img, Quality()
    force = mode == "on"
    # measure on a working copy no larger than ~3000 px (speed)
    q = assess(_resize_max(img, 3000)[0])
    f0 = min(1.0, 3000 / max(img.shape[:2]))
    if q.quad is not None:
        q.quad = q.quad / f0
    if q.text_h:
        q.text_h /= f0
    done = []
    if "crop" in skip:
        q.quad = None
    if q.quad is not None:
        img = warp_page(img, q.quad)
        done.append("page cropped and flattened")
        small = _resize_max(img, 3000)
        q.text_h = text_height(_gray(small[0])) / small[1] or q.text_h
    if use_dewarp and (q.quad is not None or force):
        try:
            d = dewarp(img)
            if d is not None:
                img = d
                done.append("page dewarped")
        except Exception as e:  # never stop the OCR because of the optional model
            log.append(f"dewarp skipped: {e}")
    if "denoise" not in skip and q.noise > (4.0 if force else 6.0):
        img = denoise(img, q.noise)
        done.append(f"denoised (noise {q.noise:.1f})")
        small = _resize_max(img, 3000)
        q.text_h = text_height(_gray(small[0])) / small[1] or q.text_h  # specks no longer count as text
    img, f = resize_for_text(img, 0 if "upscale" in skip else q.text_h, max_side)
    if f > 1.0:
        done.append(f"enlarged x{f:.1f} (small text)")
    th = q.text_h * f
    if "shadow" not in skip and (q.lighting > (0.08 if force else 0.15) or q.quad is not None):
        img = remove_shadows(img, th)
        done.append("shadows / uneven lighting removed")
    g = _gray(img)
    if "contrast" not in skip and (ink_contrast(g) < (180 if force else 140) or np.percentile(g, 60) < 200):
        img = stretch_contrast(img)
        done.append("contrast stretched")
    if "sharpen" not in skip and q.blur < (BLURRED * 1.5 if force else BLURRED):
        img = sharpen(img, th, 0.8)
        done.append("sharpened")
    if done:
        log.append("cleanup: " + ", ".join(done) + f" [{q.summary()}]")
    return img, q
