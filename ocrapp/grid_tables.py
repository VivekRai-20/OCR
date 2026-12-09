"""
Ruled-table reader: finds tables from their printed lines and rebuilds the grid.

Works for any layout of ruled table (forms, data sheets, logs):
  * horizontal / vertical rules are extracted with morphology,
  * every rule position becomes a grid line (rows / columns),
  * neighbouring grid cells with no rule between them are merged
    (row / column spans, e.g. "Continuous run" over 7 columns),
  * every cell is kept, including empty ones, so the exported Excel / Word table
    has exactly the same shape as the paper form.

Shaded rows / cells (filled headers, alternate shaded rows, printed halftone
dots) are handled by prepare(): it flattens every fill to white and turns
light-on-dark text dark-on-white, so rules and text are found the same way as
on plain paper. In shaded rows that have no vertical rules of their own, the
cells are split again at the table's column lines when the gap there is empty.

Text inside a cell is read separately by the engine (printed text with
PaddleOCR, handwritten entries with the handwriting model).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class GridCell:
    r: int
    c: int
    rowspan: int
    colspan: int
    box: list  # x1, y1, x2, y2 (page pixels, inside the rules)
    text: str = ""
    conf: float = 1.0
    lines: list = field(default_factory=list)


@dataclass
class GridTable:
    bbox: list
    rows: list  # y positions of horizontal rules
    cols: list  # x positions of vertical rules
    cells: list  # GridCell, row-major


def _halftone_mask(gray: np.ndarray) -> np.ndarray:
    """Areas printed as a dot pattern (laser / offset shading): many tiny blobs close together."""
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    dots = np.zeros(gray.shape, np.float32)
    small = (st[1:, 4] <= 14) & (st[1:, 2] <= 5) & (st[1:, 3] <= 5)
    for (cx, cy) in cen[1:][small]:
        dots[int(cy), int(cx)] = 1
    # also light dots on a dark fill
    bw2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -10)
    n2, _, st2, cen2 = cv2.connectedComponentsWithStats(bw2, connectivity=8)
    small2 = (st2[1:, 4] <= 14) & (st2[1:, 2] <= 5) & (st2[1:, 3] <= 5)
    for (cx, cy) in cen2[1:][small2]:
        dots[int(cy), int(cx)] = 1
    dens = cv2.boxFilter(dots, -1, (31, 31), normalize=False)
    mask = (dens >= 10).astype(np.uint8) * 255
    return cv2.dilate(mask, np.ones((9, 9), np.uint8))


def prepare(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(clean BGR image, shaded mask) for table work.

    clean: every fill (grey / coloured / halftone shading, dark header bars) becomes
    white; rules and text, whether darker or lighter than their fill, become dark.
    shaded: where the paper is filled (used to repair shaded rows without rules)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    ht = _halftone_mask(gray)
    if ht.any():
        smooth = cv2.GaussianBlur(gray, (0, 0), 1.8)
        gray = np.where(ht > 0, smooth, gray).astype(np.uint8)
    h, w = gray.shape
    k = int(np.clip(min(h, w) // 40, 21, 61)) | 1
    bg = cv2.medianBlur(gray, k)  # the fill (or paper) around every pixel; edges stay sharp
    diff = cv2.absdiff(gray, bg).astype(np.float32)
    # contrast relative to the fill: a rule on a light fill counts as much as on white paper
    gain = np.where(ht > 0, 1.7, 1.15).astype(np.float32)  # halftone smoothing lowers contrast
    clean = (255 - np.clip(diff * gain, 0, 255)).astype(np.uint8)
    # the edge of a fill is a border too (dark header bars, shaded rows without rules):
    # draw it as a thin line where the fill brightness steps by a lot
    bgf = bg.astype(np.int16)
    step_y = np.zeros_like(bgf)
    step_x = np.zeros_like(bgf)
    step_y[2:-2] = np.abs(bgf[4:] - bgf[:-4])
    step_x[:, 2:-2] = np.abs(bgf[:, 4:] - bgf[:, :-4])
    # keep the strongest row / column of each step so the line is 1-2 px thin
    ey = (step_y > 45) & (step_y >= np.roll(step_y, 1, 0)) & (step_y >= np.roll(step_y, -1, 0))
    ex = (step_x > 45) & (step_x >= np.roll(step_x, 1, 1)) & (step_x >= np.roll(step_x, -1, 1))
    # only long straight steps are fill borders; steps around letters are short
    run = max(25, k)
    ey = cv2.morphologyEx(ey.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1)))
    ex = cv2.morphologyEx(ex.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run)))
    clean[(ey > 0) | (ex > 0)] = 0
    shaded = ((bg < 232) | (ht > 0)).astype(np.uint8) * 255
    if img.ndim == 3:
        b, g, r = cv2.split(cv2.medianBlur(img, k))
        chroma = cv2.max(cv2.max(b, g), r).astype(np.int16) - cv2.min(cv2.min(b, g), r).astype(np.int16)
        shaded[chroma > 20] = 255
    return cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR), shaded


def _binarize(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)


def _line_masks(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = _binarize(gray)
    h, w = bw.shape
    # a rule is a long thin run of ink; handwriting and text are not
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 45), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 45)))
    horiz = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk), np.ones((3, 3), np.uint8))
    vert = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk), np.ones((3, 3), np.uint8))
    return horiz, vert


def _positions(profile: np.ndarray, min_frac: float, min_gap: int) -> list[int]:
    """Centres of runs where a projection profile is high (one per rule)."""
    if profile.max() <= 0:
        return []
    on = profile >= min_frac * profile.max()
    out, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start + i - 1) // 2)
            start = None
    if start is not None:
        out.append((start + len(on) - 1) // 2)
    merged: list[int] = []
    for p in out:
        if merged and p - merged[-1] < min_gap:
            merged[-1] = (merged[-1] + p) // 2
        else:
            merged.append(p)
    return merged


def find_tables(img: np.ndarray, min_rows: int = 2, min_cols: int = 2,
                shaded: np.ndarray | None = None) -> list[GridTable]:
    """img: preferably the clean image from prepare(); shaded: its shaded mask."""
    horiz, vert = _line_masks(img)
    grid = cv2.bitwise_or(horiz, vert)
    # rules broken by a few pixels (e.g. where a shaded header meets the table's
    # white rules) still belong to the same table
    joined = cv2.dilate(grid, np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    H, W = grid.shape
    tables = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < W * 0.08 or h < H * 0.03:
            continue
        sub_h = horiz[y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        # a rule counts if it is at least ~1 cell long: use a low fraction so
        # short rules (sub-columns under a merged header) are still found
        rows = _positions((sub_h > 0).sum(axis=1).astype(float), 0.06, 6)
        if len(rows) < min_rows + 1:
            continue
        # vertical rules can be as short as one row, too short for a morphology
        # kernel that ignores text; find them row band by row band instead: a rule
        # crosses the whole band, letters and handwriting do not
        gray = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img[y:y + h, x:x + w]
        bw = _binarize(gray)
        sub_v = np.zeros_like(bw)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            a, b = r0 + 4, r1 - 4
            if b - a < 4:
                continue
            band = bw[a:b] > 0
            cover = band.mean(axis=0)
            cover = np.maximum(cover, np.maximum(np.roll(cover, 1), np.roll(cover, -1)))  # 1-px slant
            sub_v[a:b, cover >= 0.9] = 255
        cols = _positions((sub_v > 0).sum(axis=0).astype(float), 0.02, 12)
        # the dark edge of a scanned / photographed page is not a table rule
        edge = max(4, int(0.02 * W))
        cols = [c for c in cols if edge <= c + x <= W - edge]
        if len(cols) < min_cols + 1:
            continue
        if not _is_real_table(sub_h, sub_v, rows, cols):
            continue  # e.g. ruled notebook paper: lines run past any "frame"
        sub_s = shaded[y:y + h, x:x + w] if shaded is not None else None
        t = _build(sub_h, sub_v, rows, cols, ink=bw, shaded=sub_s)
        for c in t.cells:  # page coordinates
            c.box = [c.box[0] + x, c.box[1] + y, c.box[2] + x, c.box[3] + y]
        t.rows = [r + y for r in rows]
        t.cols = [c + x for c in cols]
        t.bbox = [int(x), int(y), int(x + w), int(y + h)]
        tables.append(t)
    tables += _open_tables(img, horiz, vert, shaded, tables)
    tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
    return tables


def _open_tables(img: np.ndarray, horiz: np.ndarray, vert: np.ndarray, shaded: np.ndarray | None,
                 found: list) -> list[GridTable]:
    """Tables with a rule (or fill edge) between rows but no vertical rules: the
    columns are the white gutters that run through every row. Common in journals
    (shaded tables with row rules only) and in cropped table screenshots, where the
    table runs to the edges of the image. Only accepted when the table is shaded or
    fills the image from side to side, so ruled notebook paper is not taken for one."""
    H, W = horiz.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = _binarize(gray)
    # vertical rule pixels count as gutter, not as writing
    bw = cv2.bitwise_and(bw, cv2.bitwise_not(vert))
    # long horizontal rules, not inside a table already found
    n, lab, st, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    rules = []
    for i in range(1, n):
        x, y, w, h, _a = st[i]
        if w < 0.5 * W or h > 12:
            continue
        cy = y + h // 2
        if any(t.bbox[1] - 5 <= cy <= t.bbox[3] + 5 for t in found):
            continue
        rules.append((cy, x, x + w))
    if len(rules) < 2:
        return []
    rules.sort()
    x1 = int(np.median([r[1] for r in rules]))
    x2 = int(np.median([r[2] for r in rules]))
    rules = [r for r in rules if abs(r[1] - x1) < 0.05 * W and abs(r[2] - x2) < 0.05 * W]
    if len(rules) < 2:
        return []
    ys = _positions(np.bincount([r[0] for r in rules], minlength=H).astype(float), 0.5, 8)
    edge_to_edge = x1 < 0.03 * W and x2 > 0.97 * W
    # a table cropped at the image edges: the image border closes the first / last row
    ink_rows = np.where((bw[:, max(0, x1):x2] > 0).mean(axis=1) > 0.002)[0]
    if edge_to_edge and len(ink_rows):
        if ink_rows[0] < ys[0] - 10 and ys[0] < 0.4 * H:
            ys = [0] + ys
        if ink_rows[-1] > ys[-1] + 10 and ys[-1] > 0.6 * H:
            ys = ys + [H - 1]
    if len(ys) < 4:  # at least 3 rows (header + 2)
        return []
    y1, y2 = ys[0], ys[-1]
    if shaded is not None:
        is_shaded = shaded[y1:y2, x1:x2].mean() >= 128
    else:
        is_shaded = False
    if not (is_shaded or edge_to_edge):
        return []
    # gutters: x positions with no ink in any body row (the header may span columns)
    body = list(zip(ys[1:-1], ys[2:])) if len(ys) >= 4 else list(zip(ys[:-1], ys[1:]))
    used = np.zeros(x2 - x1, bool)
    for a, b in body:
        if b - a > 10:
            used |= (bw[a + 4:b - 4, x1:x2] > 0).any(axis=0)
    xh = text_xheight(bw[y1:y2, x1:x2])
    min_gap = max(10, int(0.9 * xh))
    cols, run = [x1], 0
    for i, u in enumerate(used):
        if not u:
            run += 1
            continue
        if run >= min_gap and i - run > 4:
            cols.append(x1 + i - run // 2 - 1)
        run = 0
    cols.append(x2)
    if len(cols) < 3:
        return []
    # synthetic rule masks: real row rules + image-edge rows; a column line in every
    # row band that no writing crosses
    sub_h = np.zeros((y2 - y1 + 1, x2 - x1 + 1), np.uint8)
    for y in ys:
        sub_h[max(0, y - y1 - 1):y - y1 + 2, :] = 255
    sub_v = np.zeros_like(sub_h)
    rows_l = [y - y1 for y in ys]
    cols_l = [c - x1 for c in cols]
    for a, b in zip(rows_l[:-1], rows_l[1:]):
        for c in cols_l:
            seg = bw[y1 + a + 4:y1 + b - 4, x1 + max(0, c - 2):x1 + c + 3]
            if seg.size == 0 or (seg > 0).any(axis=1).mean() < 0.05:
                sub_v[a:b, max(0, c - 1):c + 2] = 255
    t = _build(sub_h, sub_v, rows_l, cols_l)
    for c in t.cells:
        c.box = [c.box[0] + x1, c.box[1] + y1, c.box[2] + x1, c.box[3] + y1]
        # a table cropped at the image edge: keep letters that touch the edge
        if c.box[0] <= 3:
            c.box[0] = 0
        if c.box[1] <= 3:
            c.box[1] = 0
        if c.box[2] >= W - 4:
            c.box[2] = W
        if c.box[3] >= H - 4:
            c.box[3] = H
    t.rows, t.cols = list(ys), list(cols)
    t.bbox = [int(x1), int(y1), int(x2), int(y2)]
    return [t]


def text_xheight(bw: np.ndarray) -> float:
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n < 2:
        return 12.0
    h, w = st[1:, 3], st[1:, 2]
    ok = (h >= 4) & (h <= 80) & (w <= 3 * h)
    return float(np.median(h[ok])) if ok.any() else 12.0


def _is_real_table(horiz: np.ndarray, vert: np.ndarray, rows: list[int], cols: list[int]) -> bool:
    """A ruled table is closed by a left and a right border that run down most of
    it, and its horizontal rules stop at those borders. Ruled notebook paper has
    full-width lines with at most a margin line, and handwriting strokes that
    happen to cross one line gap are short."""
    h, w = horiz.shape
    bands = list(zip(rows[:-1], rows[1:]))

    def coverage(x: int) -> float:
        hit = sum(1 for a, b in bands if b - a > 8 and vert[a + 4:b - 4, max(0, x - 3):x + 4].any(axis=1).mean() > 0.8)
        return hit / max(1, len(bands))

    framed = [x for x in cols if coverage(x) >= 0.5]
    if len(framed) < 2:
        return False
    left, right = framed[0], framed[-1]
    if right - left < 0.6 * w:
        return False
    # horizontal rules must not run on well past the borders
    margin = max(15, int(0.02 * w))
    over = 0
    for y in rows:
        seg = horiz[max(0, y - 3):y + 4]
        outside = seg[:, :max(0, left - margin)].any(axis=0).sum() + seg[:, right + margin:].any(axis=0).sum()
        if outside > 0.015 * w:
            over += 1
    return over <= 0.25 * len(rows)


def _has_rule(mask: np.ndarray, horizontal: bool, at: int, a: int, b: int, cover: float = 0.5) -> bool:
    """Is there a rule at row/col `at` between a and b (covering `cover` of it)?"""
    if b <= a:
        return False
    band = 4
    if horizontal:
        seg = mask[max(0, at - band):at + band + 1, a:b]
        return seg.size > 0 and (seg.max(axis=0) > 0).mean() >= cover
    seg = mask[a:b, max(0, at - band):at + band + 1]
    return seg.size > 0 and (seg.max(axis=1) > 0).mean() >= cover


def _shaded_gaps(right: np.ndarray, rows: list[int], cols: list[int], ink: np.ndarray, shaded: np.ndarray) -> None:
    """Shaded rows often have no vertical rules (the fill separates them visually),
    which would merge the whole row into one cell. Where the table has a column line
    in most rows, a shaded row is split there again when no writing crosses the line
    and there is writing on both sides of it."""
    nr, nc = right.shape
    if nc < 2 or nr < 2:
        return
    row_shaded = [shaded[rows[r] + 2:rows[r + 1] - 2, cols[0]:cols[-1]].mean() >= 128 for r in range(nr)]
    plain = [r for r in range(nr) if not row_shaded[r]]
    # a column line is real when most unshaded rows have it (shaded rows may all lack it)
    strong = [bool(right[plain, k].sum() >= max(1, 0.5 * len(plain))) if plain else right[:, k].sum() >= 1
              for k in range(nc - 1)]
    for r in range(nr):
        a, b = rows[r] + 4, rows[r + 1] - 4
        if b - a < 4:
            continue
        band_ink = ink[a:b] > 0
        k = 0
        while k < nc - 1:
            if right[r, k] or not strong[k]:
                k += 1
                continue
            # the run of cells this row would merge: [s, e]
            s = k
            while s > 0 and not right[r, s - 1]:
                s -= 1
            e = k + 1
            while e < nc - 1 and not right[r, e]:
                e += 1
            x = cols[k + 1]
            if shaded[a:b, max(0, cols[s]):cols[e + 1]].mean() < 128:
                k += 1
                continue  # not a shaded row: genuine merged cell
            crossing = band_ink[:, max(0, x - 3):x + 4].any(axis=1).mean()
            left = band_ink[:, cols[s] + 4:max(cols[s] + 5, x - 4)].any()
            rgt = band_ink[:, min(x + 4, cols[e + 1] - 5):cols[e + 1] - 4].any()
            if crossing < 0.05 and left and rgt:
                right[r, k] = True
            k += 1


def _build(horiz: np.ndarray, vert: np.ndarray, rows: list[int], cols: list[int],
           ink: np.ndarray | None = None, shaded: np.ndarray | None = None) -> GridTable:
    nr, nc = len(rows) - 1, len(cols) - 1
    # walls: right wall of (r, c) and bottom wall of (r, c)
    right = np.ones((nr, nc), bool)
    bottom = np.ones((nr, nc), bool)
    for r in range(nr):
        for c in range(nc - 1):
            right[r, c] = _has_rule(vert, False, cols[c + 1], rows[r] + 3, rows[r + 1] - 3)
    if ink is not None and shaded is not None:
        _shaded_gaps(right, rows, cols, ink, shaded)
    for r in range(nr - 1):
        for c in range(nc):
            bottom[r, c] = _has_rule(horiz, True, rows[r + 1], cols[c] + 3, cols[c + 1] - 3)
    # flood-fill cells that are not separated by a rule -> merged cells
    owner = -np.ones((nr, nc), int)
    cells: list[GridCell] = []
    for r in range(nr):
        for c in range(nc):
            if owner[r, c] >= 0:
                continue
            # grow right while no wall, then down while the whole row band has no wall
            c2 = c
            while c2 + 1 < nc and not right[r, c2] and owner[r, c2 + 1] < 0:
                c2 += 1
            r2 = r
            while r2 + 1 < nr and all(not bottom[r2, k] for k in range(c, c2 + 1)) \
                    and all(owner[r2 + 1, k] < 0 for k in range(c, c2 + 1)):
                r2 += 1
            idx = len(cells)
            owner[r:r2 + 1, c:c2 + 1] = idx
            pad = 3
            cells.append(GridCell(r, c, r2 - r + 1, c2 - c + 1,
                                  [cols[c] + pad, rows[r] + pad, cols[c2 + 1] - pad, rows[r2 + 1] - pad]))
    return GridTable(bbox=[0, 0, 0, 0], rows=rows, cols=cols, cells=cells)


def cell_has_ink(img: np.ndarray, box, min_frac: float = 0.004) -> bool:
    """True when a cell holds writing (rules near the border are ignored)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    if x2 - x1 < 6 or y2 - y1 < 6:
        return False
    m = 3
    crop = img[y1 + m:y2 - m, x1 + m:x2 - m]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bw = _binarize(gray)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # specks
    return (bw > 0).mean() >= min_frac and (bw > 0).sum() >= 25


def to_block_cells(t: GridTable) -> list[list[dict]]:
    """Rows of {"text", "rowspan", "colspan"} in HTML order (cells listed in the
    row where they start), the format used by the exporters."""
    rows: list[list[dict]] = [[] for _ in range(len(t.rows) - 1)]
    for c in sorted(t.cells, key=lambda c: (c.r, c.c)):
        rows[c.r].append({"text": c.text, "rowspan": c.rowspan, "colspan": c.colspan})
    return rows
