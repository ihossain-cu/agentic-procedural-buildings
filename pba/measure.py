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
