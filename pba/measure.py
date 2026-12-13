"""Image measurement tools the agents use instead of judging by eye.

diagnose(render, target)
    Overlay image (red = target only, blue = render only, grey = both) plus
    numeric silhouette differences: overall aspect ratio, and the height of the
    building outline in vertical strips across the image ("the target is taller
    on the right"). Tells a critic WHERE the error is and in which direction.

count_windows(image)
    Detects facade windows in a front (orthographic) view and groups them into
    rows (storeys) and columns. Vision-language models count long rows of
    identical windows unreliably; connected-component analysis does not.

wall_directions(image)
    Reads the direction of every wall along the bottom of the building in the
    three-quarter view, from the slope of the silhouette's lower edge and the
    known camera. A rectangle shows only walls square to the front (0 and 90
    degrees); a cut corner, a polygon or a curve shows walls in between.

All positions are normalised to the building's bounding box in the image:
x = 0 at the left edge, 1 at the right; z = 0 at the ground, 1 at the top.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from .metrics import _load, compare_images


# ------------------------------------------------------------------ silhouettes
def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def _profile(mask: np.ndarray, strips: int) -> list[float]:
    """Outline height (fraction of building height) in `strips` vertical strips of the building's bbox."""
    x0, x1, y0, y1 = _bbox(mask)
    sub = mask[y0:y1, x0:x1]
    h, w = sub.shape
    out = []
    for k in range(strips):
        cols = sub[:, int(k * w / strips): max(int((k + 1) * w / strips), int(k * w / strips) + 1)]
        filled = np.nonzero(cols.any(axis=1))[0]
        out.append(0.0 if filled.size == 0 else (h - filled.min()) / h)
    return out


def diagnose(render_path: str | Path, target_path: str | Path, overlay_path: str | Path, strips: int = 8) -> dict:
    with Image.open(render_path) as r:
        size = r.size
    _, m_r = _load(render_path)
    _, m_t = _load(target_path, size=size)
    scores = compare_images(render_path, target_path)

    over = np.full((size[1], size[0], 3), 255, np.uint8)
    over[m_t & m_r] = (170, 170, 170)
    over[m_t & ~m_r] = (220, 40, 40)   # target only: the render is missing this
    over[m_r & ~m_t] = (40, 90, 220)   # render only: the render has extra here
    Image.fromarray(over).save(overlay_path)

    notes: list[str] = []
    if not m_r.any() or not m_t.any():
        return {**scores, "overlay": str(overlay_path), "notes": ["one of the images is empty"], "measurements": {}}

    def aspect(m):
        x0, x1, y0, y1 = _bbox(m)
        return (y1 - y0) / (x1 - x0)

    a_r, a_t = aspect(m_r), aspect(m_t)
    rel = (a_r - a_t) / a_t
    if abs(rel) > 0.05:
        notes.append(
            f"Overall height/width ratio: render {a_r:.2f}, target {a_t:.2f}: the render is "
            f"{'too tall or too narrow' if rel > 0 else 'too short or too wide'} by {abs(rel) * 100:.0f}%."
        )
    p_r, p_t = _profile(m_r, strips), _profile(m_t, strips)
    for k, (pr, pt) in enumerate(zip(p_r, p_t)):
        d = pr - pt
        if abs(d) > 0.06:
            where = f"strip {k + 1}/{strips} from the left (x {k / strips:.2f}-{(k + 1) / strips:.2f})"
            notes.append(f"{where}: outline is {'higher' if d > 0 else 'lower'} than the target "
                         f"by {abs(d) * 100:.0f}% of the building height.")
    miss, extra = (m_t & ~m_r).sum() / m_t.sum(), (m_r & ~m_t).sum() / m_t.sum()
    notes.append(f"Target area missing from the render: {miss * 100:.0f}%; extra area in the render: {extra * 100:.0f}%.")
    return {
        **scores,
        "overlay": str(overlay_path),
        "notes": notes,
        "measurements": {
            "aspect_render": round(a_r, 3), "aspect_target": round(a_t, 3),
            "profile_render": [round(v, 2) for v in p_r], "profile_target": [round(v, 2) for v in p_t],
        },
    }


# ------------------------------------------------------------------ windows
def detect_windows(image_path: str | Path) -> tuple[list[dict], tuple[int, int, int, int]]:
    """Find window panels in a front view. Returns boxes in pixels and the building bbox."""
    rgba = np.asarray(Image.open(image_path).convert("RGBA")).astype(np.float32) / 255.0
    rgb, mask = rgba[..., :3], rgba[..., 3] > 0.5
    if not mask.any():
        return [], (0, 0, 0, 0)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]  # no BLAS call
    r, b = rgb[..., 0], rgb[..., 2]
    wall_lum = float(np.median(lum[mask]))
    # windows: dark relative to the facade and not reddish (that excludes doors and brick)
    cand = mask & (lum < min(0.38, 0.75 * wall_lum + 0.08)) & (b >= r - 0.01)
    labels, n = ndimage.label(cand)
    bx0, bx1, by0, by1 = _bbox(mask)
    total = mask.sum()
    boxes = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        area = (labels[sl] == k).sum()
        if h < 4 or w < 3 or area > 0.03 * total or area / (h * w) < 0.6:
            continue  # noise, roofs and other large dark surfaces, irregular shapes
        boxes.append({"x0": xs.start, "x1": xs.stop, "y0": ys.start, "y1": ys.stop})
    return boxes, (bx0, bx1, by0, by1)


def _cluster(values: list[float], tol: float) -> list[list[int]]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and values[i] - values[groups[-1][-1]] <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def window_layout(image_path: str | Path) -> dict:
    boxes, (bx0, bx1, by0, by1) = detect_windows(image_path)
    if not boxes:
        return {"windows": 0, "rows": [], "columns": [], "signature": []}
    W, H = bx1 - bx0, by1 - by0
    nx = lambda v: (v - bx0) / W
    nz = lambda v: (by1 - v) / H
    for bx in boxes:
        bx["cx"], bx["cz"] = (bx["x0"] + bx["x1"]) / 2, (bx["y0"] + bx["y1"]) / 2
        bx["w"], bx["h"] = bx["x1"] - bx["x0"], bx["y1"] - bx["y0"]
    med_h = float(np.median([b["h"] for b in boxes]))
    med_w = float(np.median([b["w"] for b in boxes]))

    rows = []
    for g in _cluster([b["cz"] for b in boxes], 0.5 * med_h):
        items = sorted((boxes[i] for i in g), key=lambda b: b["cx"])
        # split a row where the gap jumps (door, space between masses) or the window spacing changes
        # (a different mass, e.g. a wing in front of the main body, usually has its own spacing)
        gaps = [items[j + 1]["x0"] - items[j]["x1"] for j in range(len(items) - 1)]
        base = float(np.median(gaps)) if gaps else 0.0
        segs, cur, cur_pitch = [], [items[0]], []
        for j, gap in enumerate(gaps):
            pitch = items[j + 1]["cx"] - items[j]["cx"]
            ref = float(np.median(cur_pitch)) if cur_pitch else None
            if gap > max(1.8 * base, base + 1.5 * med_w) or (ref and abs(pitch - ref) > 0.35 * ref):
                segs.append(cur)
                cur, cur_pitch = [], []
            else:
                cur_pitch.append(pitch)
            cur.append(items[j + 1])
        segs.append(cur)

        def seg_info(sg):
            pitches = [sg[k + 1]["cx"] - sg[k]["cx"] for k in range(len(sg) - 1)]
            return {"count": len(sg), "x": [round(nx(sg[0]["x0"]), 3), round(nx(sg[-1]["x1"]), 3)],
                    "spacing": round(float(np.median(pitches)) / W, 3) if pitches else None}
        wide = sum(b["w"] > 2.2 * med_w for b in items)
        small = float(np.median([b["h"] for b in items])) < 0.65 * med_h
        rows.append({
            "z": round(nz(np.mean([b["cz"] for b in items])), 3),
            "count": len(items),
            "centers": [round(nx(b["cx"]), 4) for b in items],
            "segments": [seg_info(sg) for sg in segs],
            "wide_windows": wide,
            "small_windows": small,
        })
    rows.sort(key=lambda r: r["z"])
    # small windows are dormers only if no regular row sits above them in the same x-range
    for k, r in enumerate(rows):
        if r["small_windows"]:
            x0, x1 = r["segments"][0]["x"][0], r["segments"][-1]["x"][1]
            r["small_windows"] = not any(
                not o["small_windows"] and o["segments"][0]["x"][0] < x1 and o["segments"][-1]["x"][1] > x0
                for o in rows[k + 1:]
            )

    columns = []
    for g in _cluster([b["cx"] for b in boxes], 0.5 * med_w):
        zs = sorted(nz(boxes[i]["cz"]) for i in g)
        columns.append({"x": round(nx(np.mean([boxes[i]["cx"] for i in g])), 3), "windows": len(g),
                        "z_range": [round(zs[0], 3), round(zs[-1], 3)]})
    return {
        "windows": len(boxes),
        "rows": rows,
        "columns": columns,
        "signature": [[s["count"] for s in r["segments"]] for r in rows],
    }


def signature_distance(a: list[list[int]], b: list[list[int]]) -> int:
    """How different two window layouts are: per-row difference in window count (bottom to top),
    plus a penalty per missing or extra row. 0 means the same layout."""
    rows = max(len(a), len(b))
    total = 0
    for k in range(rows):
        if k >= len(a) or k >= len(b):
            total += 5 + sum((a[k] if k < len(a) else b[k]))
        else:
            total += abs(sum(a[k]) - sum(b[k])) + abs(len(a[k]) - len(b[k]))
    return total


def _row_distance(a: list[float], b: list[float], tol: float) -> float:
    """Edit distance between two sorted lists of window centres: a missing or extra window costs 1,
    a matched pair costs its offset in units of `tol` (capped at 1). Monotone alignment by dynamic
    programming, so a window can only match its counterpart in the same left-to-right order."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + min(1.0, abs(a[i - 1] - b[j - 1]) / tol))
    return float(D[n, m])


def layout_distance(render: dict, target: dict) -> float:
    """How different two window layouts (from window_layout) are, using window POSITIONS as well as counts.

    Rows are compared bottom to top. Within a row, windows are aligned left to right: a missing or
    extra window costs 1 and a shifted one costs its offset as a fraction of half the target's window
    spacing (at most 1). A missing or extra row costs 5 plus its windows, as in signature_distance.

    Counts alone cannot tell 10 from 11 windows on a facade that a wing partly hides (both may show
    7), nor which mass a window belongs to; the positions can, because the spacing differs."""
    ra, rb = render.get("rows") or [], target.get("rows") or []
    total = 0.0
    for k in range(max(len(ra), len(rb))):
        if k >= len(ra) or k >= len(rb):
            total += 5 + (ra[k] if k < len(ra) else rb[k])["count"]
            continue
        a, b = ra[k].get("centers"), rb[k].get("centers")
        if a is None or b is None:  # layouts from before centres were recorded: fall back to counts
            total += abs(ra[k]["count"] - rb[k]["count"])
            continue
        pitches = [s["spacing"] for s in rb[k]["segments"] if s["spacing"]]
        tol = 0.5 * float(np.median(pitches)) if pitches else 0.025
        total += _row_distance(a, b, max(tol, 0.005))
    return round(total, 3)


def describe_layout(layout: dict) -> str:
    if not layout["windows"]:
        return "No facade windows detected."
    lines = [f"{layout['windows']} facade windows in {len(layout['rows'])} rows (bottom to top):"]
    for k, r in enumerate(layout["rows"], start=1):
        segs = "; ".join(f"{s['count']} at x {s['x'][0]:.2f}-{s['x'][1]:.2f}"
                         + (f" (spacing {s['spacing']:.3f})" if s["spacing"] else "") for s in r["segments"])
        wide = f" ({r['wide_windows']} wide, likely shop windows)" if r["wide_windows"] else ""
        if r["small_windows"]:
            wide += " (small, likely dormer windows in the roof)"
        lines.append(f"  row {k} at z {r['z']:.2f}: {r['count']} windows{wide}: {segs}")
    stacks: dict[int, list[float]] = {}
    for c in layout["columns"]:
        stacks.setdefault(c["windows"], []).append(c["x"])
    parts = [f"{n} rows at x {min(xs):.2f}-{max(xs):.2f}" for n, xs in sorted(stacks.items(), reverse=True)]
    lines.append("Windows stacked per column: " + "; ".join(parts))
    # flag spacing changes along upper rows: usually separate masses
    shifts = set()
    for r in layout["rows"][1:]:
        sp = [s for s in r["segments"] if s["spacing"]]
        for a, b in zip(sp, sp[1:]):
            if abs(a["spacing"] - b["spacing"]) > 0.35 * min(a["spacing"], b["spacing"]):
                shifts.add(round((a["x"][1] + b["x"][0]) / 2, 2))
    if shifts:
        lines.append("Window spacing changes at x " + ", ".join(f"{x:.2f}" for x in sorted(shifts))
                     + ": this usually marks a separate mass (for example a wing in front of the main body), "
                       "even where the outline shows no step.")
    return "\n".join(lines)


# ------------------------------------------------------------------ detail error
def _on_white(path: str | Path, size: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path).convert("RGBA")
    if size is not None and img.size != size:
        img = img.resize(size, Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float32) / 255.0
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + (1.0 - a), rgba[..., 3] > 0.5


def detail_error(render_path: str | Path, target_path: str | Path, sigma: float = 1.5) -> float:
    """Mean absolute colour difference inside the union of the two silhouettes, after a light blur.

    Lower is better. Unlike SSIM it responds clearly to small features (balconies, cornices, bands,
    pilasters, chimneys), and the blur tolerates the few-pixel misalignment left by the massing stage."""
    with Image.open(render_path) as r:
        size = r.size
    a, ma = _on_white(render_path)
    b, mb = _on_white(target_path, size)
    a = ndimage.gaussian_filter(a, sigma=(sigma, sigma, 0))
    b = ndimage.gaussian_filter(b, sigma=(sigma, sigma, 0))
    union = ma | mb
    if not union.any():
        return 0.0
    return float(np.abs(a - b).mean(axis=-1)[union].mean())


def region_compare(render_path: str | Path, target_path: str | Path, region: np.ndarray,
                   sigma: float = 1.5) -> dict:
    """Silhouette IoU and detail_error restricted to a region (a boolean mask the size of the render).

    Used by the roof search with camera.roof_region_mask: comparing only where one mass's roof can
    appear keeps footprint and wall errors elsewhere in the image from deciding the roof type.
    An empty region (nothing of either image inside it) gives iou 1 and detail_error 0."""
    with Image.open(render_path) as r:
        size = r.size
    a, ma = _on_white(render_path)
    b, mb = _on_white(target_path, size)
    a = ndimage.gaussian_filter(a, sigma=(sigma, sigma, 0))
    b = ndimage.gaussian_filter(b, sigma=(sigma, sigma, 0))
    union, inter = (ma | mb) & region, (ma & mb) & region
    if not union.any():
        return {"iou": 1.0, "detail_error": 0.0}
    return {"iou": float(inter.sum() / union.sum()),
            "detail_error": float(np.abs(a - b).mean(axis=-1)[union].mean())}


# ------------------------------------------------------------------ palette
def material_pixels(render_path: str | Path, swapped_path: str | Path, target_path: str | Path,
                    erode: int = 2) -> np.ndarray:
    """Pixels that show one material: where two renders that differ only in that material's colour
    differ, inside both silhouettes and the target's, away from edges (eroded by `erode` pixels)."""
    with Image.open(render_path) as r:
        size = r.size
    a, ma = _on_white(render_path)
    b, mb = _on_white(swapped_path, size)
    _, mt = _on_white(target_path, size)
    m = (np.abs(a - b).sum(axis=-1) > 0.1) & ma & mb & mt
    return ndimage.binary_erosion(m, iterations=erode) if erode else m


def colour_offset(render_path: str | Path, target_path: str | Path, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Median of the per-pixel colour difference, target minus render (0-255 per channel), over a pixel
    mask, and the number of pixels it was measured on. Per-pixel differences compare each face with
    itself, so faces lit differently do not mix, and windows or trim in the target are outliers."""
    with Image.open(render_path) as r:
        size = r.size
    a, _ = _on_white(render_path)
    b, _ = _on_white(target_path, size)
    n = int(mask.sum())
    if not n:
        return np.zeros(3), 0
    return np.median(b[mask] - a[mask], axis=0) * 255.0, n


# ------------------------------------------------------------------ wall directions
# The lower edge of the silhouette in a perspective view is where the walls meet the ground. Each
# column's local slope there, with the camera known, gives the wall's direction on the ground plane:
# 0 degrees is parallel to the front (along x), 90 degrees a side wall (along y). The building is the
# only thing rendered, on a transparent background, so the edge is clean.
SQUARE_TOL = 10.0      # degrees: walls this close to 0 or 90 count as square to the front
FACET_TOL = 8.0        # degrees: a straight wall's measured direction varies by about this much
POLYGON_SIDES_SEEN = (5, 6, 8, 12)
MIN_STRETCH = 0.08     # share of the building's width: shorter runs of angled wall are ignored


def _ground_vanishing(view: str, res: int, angles: np.ndarray) -> np.ndarray:
    """Homogeneous image vanishing points (N, 3) of ground directions at `angles` (radians from +x)."""
    import math
    from .camera import LENS_MM, PERSPECTIVE_VIEWS, SENSOR_MM
    az, el = (math.radians(a) for a in PERSPECTIVE_VIEWS[view])
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    fwd = -d
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f, c = LENS_MM / SENSOR_MM * res, res / 2
    D = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], 1)
    return np.stack([f * (D @ right) + c * (D @ fwd), -f * (D @ up) + c * (D @ fwd), D @ fwd], 1)


def _column_directions(mask: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    """For each silhouette column: its x and the direction (degrees, in [-45, 135)) of the wall
    standing on the lower edge there, or NaN at steps and where no ground direction fits."""
    res = mask.shape[1]
    cols = np.nonzero(mask.any(axis=0))[0]
    if cols.size < 8:
        return cols, np.full(cols.size, np.nan)
    bottom = mask.shape[0] - np.argmax(mask[::-1, cols], axis=0) - 0.5
    grid = np.radians(np.arange(-45.0, 135.0, 0.5))
    V = _ground_vanishing(view, res, grid)
    half = max(4, res // 85)
    out = np.full(cols.size, np.nan)
    for k in range(cols.size):
        lo, hi = max(0, k - half), min(cols.size, k + half + 1)
        if hi - lo < 5 or cols[hi - 1] - cols[lo] != hi - lo - 1:
            continue   # a gap in the silhouette
        x, y = cols[lo:hi].astype(float), bottom[lo:hi]
        xm = x - x.mean()
        slope = float((xm * (y - y.mean())).sum() / (xm * xm).sum())
        if abs(slope) > 3.0:
            continue   # a vertical step: a wing in front, or the building's own side edge
        p = np.array([cols[k] + 0.5, bottom[k]])
        dirs = V[:, :2] - p[None, :] * V[:, 2:3]
        ang = np.arctan2(dirs[:, 1], dirs[:, 0])
        diff = np.abs((ang - np.arctan(slope) + np.pi / 2) % np.pi - np.pi / 2)
        j = int(np.argmin(diff))
        if diff[j] < np.radians(6.0):
            out[k] = float(np.degrees(grid[j]))
    return cols, out


def _median_run(a: np.ndarray, size: int) -> np.ndarray:
    """Median filter along a run of directions: pilasters, columns and steps at the base bend the
    edge for a few pixels, which would otherwise split one wall into several."""
    return ndimage.median_filter(a, size=size, mode="nearest")


def _square(a: float) -> bool:
    return min(abs(a), abs(a - 90.0)) <= SQUARE_TOL


def _facets(angles: np.ndarray) -> list[tuple[float, int]]:
    """Split a run of directions into straight walls: (direction, columns) for each run that stays
    within FACET_TOL, in order; short transitions between walls are dropped."""
    out: list[list[float]] = []
    for a in angles:
        if out and abs(a - np.median(out[-1])) <= FACET_TOL:
            out[-1].append(a)
        else:
            out.append([a])
    return [(float(np.median(r)), len(r)) for r in out]


def polygon_sides_for(angles: list[float]) -> list[int]:
    """Side counts (of POLYGON_SIDES_SEEN) whose wall directions, k x 360/n with a flat side to the
    front, include every measured angle within FACET_TOL."""
    fits = []
    for n in POLYGON_SIDES_SEEN:
        step = 360.0 / n
        if all(min(a % step, step - a % step) <= FACET_TOL for a in angles):
            fits.append(n)
    return fits


def wall_directions(image_path: str | Path, view: str = "three_quarter") -> dict:
    """Wall directions along the bottom of the building in a perspective render (see the module notes).

    Returns `stretches`: each run of walls that are not square to the front, with its x-range
    (normalised to the building's bounding box, as in count_windows), its straight walls (direction
    in degrees, 0 = parallel to the front, 90 = a side wall; share of the stretch), and a reading:
    `cut` (one straight wall between the front and the side: a chamfered corner, or one side of a
    polygon), `facets` (several straight walls: a polygon), or `curve` (the direction turns steadily:
    a circle or a rounded corner). `square_share` is the share of the measured edge that is square."""
    from .camera import PERSPECTIVE_VIEWS
    if view not in PERSPECTIVE_VIEWS:
        return {"view": view, "stretches": [], "square_share": None, "measured": 0}
    rgba = np.asarray(Image.open(image_path).convert("RGBA"))
    mask = rgba[..., 3] > 127
    cols, ang = _column_directions(mask, view)
    if cols.size == 0:
        return {"view": view, "stretches": [], "square_share": None, "measured": 0}
    x0, span = cols[0], max(1, cols[-1] + 1 - cols[0])
    good = ~np.isnan(ang)
    # narrower stretches are the sides of steps, stoops and bay windows, not the footprint
    min_len = max(10, int(MIN_STRETCH * span))
    stretches = []
    k = 0
    while k < cols.size:
        if not good[k] or _square(ang[k]):
            k += 1
            continue
        j = k
        while j < cols.size and good[j] and not _square(ang[j]):
            j += 1
        # a visible base edge runs between the front (0) and the right side (90); a short run that
        # points outside that range is where two masses meet (a tower against a hall), not a wall
        if j - k >= min_len and not (-5.0 <= float(np.median(ang[k:j])) <= 95.0) and j - k < 3 * min_len:
            k = j
            continue
        if j - k >= min_len:
            seg = _median_run(ang[k:j], max(3, min_len // 2) | 1)
            facets = [(a, n) for a, n in _facets(seg) if n >= max(4, min_len // 3)]
            covered = sum(n for _, n in facets) / (j - k)
            steps = [abs(b[0] - a[0]) for a, b in zip(facets, facets[1:])]
            turn = abs(float(np.median(seg[-max(1, len(seg) // 4):]) - np.median(seg[: max(1, len(seg) // 4)])))
            if len(facets) > 1 and turn < 15.0:
                # one straight wall whose edge is bent by pilasters or columns at its base
                facets, covered = [(float(np.median(seg)), j - k)], 1.0
            if len(facets) == 1 and covered >= 0.6:
                reading = "cut"
            elif len(facets) >= 2 and covered >= 0.6 and min(steps) >= 22.0:
                reading = "facets"
            else:
                reading = "curve"
            stretches.append({
                "x": [round(float((cols[k] - x0) / span), 3), round(float((cols[j - 1] + 1 - x0) / span), 3)],
                "walls": [{"angle": round(a), "share": round(n / (j - k), 2)} for a, n in facets],
                "turn": [round(float(seg[: max(1, len(seg) // 8)].mean())), round(float(seg[-max(1, len(seg) // 8):].mean()))],
                "reading": reading,
                "sides": polygon_sides_for([a for a, _ in facets]) if reading != "curve" and facets else [],
            })
        k = j
    measured = int(good.sum())
    square = int(sum(1 for a in ang[good] if _square(a)))
    return {"view": view, "stretches": stretches,
            "square_share": round(square / measured, 3) if measured else None, "measured": measured}


def describe_wall_directions(cues: dict) -> str:
    """Plain-language summary of wall_directions for the agents."""
    if not cues.get("measured"):
        return "Wall directions: not measured (needs the three-quarter view)."
    if not cues["stretches"]:
        return ("Wall directions along the base (three-quarter view): every wall is square to the front "
                "(0 or 90 degrees), as on rectangular masses. No cut, polygonal or curved walls at ground level.")
    lines = ["Wall directions along the base (three-quarter view; 0 = parallel to the front, 90 = a side wall). "
             "A rectangle shows only 0 and 90. Walls at other angles:"]
    for s in cues["stretches"]:
        where = f"x {s['x'][0]:.2f}-{s['x'][1]:.2f}"
        walls = ", ".join(f"{w['angle']} deg" for w in s["walls"])
        if s["reading"] == "cut":
            if s["sides"]:
                lines.append(f"- {where}: one straight wall at {walls} between the front and the side. On a mass "
                             "about as deep as it is wide, where this wall is a large share of its width, it is a "
                             f"side of a polygon with {' or '.join(map(str, s['sides']))} sides (a tower or "
                             "pavilion); on a long block with a short angled wall, a cut (chamfered) corner.")
            else:
                lines.append(f"- {where}: one straight wall at {walls} between the front and the side: "
                             "a cut (chamfered) corner.")
        elif s["reading"] == "facets":
            sides = (f"; these angles fit a polygon with {' or '.join(map(str, s['sides']))} sides"
                     if s["sides"] else "")
            lines.append(f"- {where}: {len(s['walls'])} straight walls at {walls}: a polygon{sides}.")
        else:
            lines.append(f"- {where}: the wall turns steadily from {s['turn'][0]} to {s['turn'][1]} deg: "
                         "a curve (a circle, or a rounded corner if it turns through less than 90 deg).")
    lines.append("Give the mass standing there that shape (shape.kind); the search then measures its size. "
                 "Masses that stand on another mass's roof are not measured here.")
    return "\n".join(lines)
