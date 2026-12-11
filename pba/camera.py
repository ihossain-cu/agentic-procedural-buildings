"""The render cameras in pure Python, and image regions computed from them.

blender/build_building.py frames every view on the building's bounding box. This module repeats
that framing without Blender, so measurement code can tell where a part of the building lands in a
render: `project` maps world points to pixels. The test renderer (tests/mesh_runner.py) uses the same
cameras and matches Blender's silhouettes at IoU >= 0.999, which checks the two stay in step.

`roof_region_mask` is the image region where one mass's roof can appear: the box over the mass's
footprint (plus overhang) from just below its wall top to above the tallest roof the roof search
tries. The roof search scores roofs inside this region only, so errors in walls and footprints
elsewhere in the image do not decide the roof type.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from .geometry import OVERHANG, build_building, transform_point

LENS_MM, SENSOR_MM = 50.0, 36.0
PERSPECTIVE_VIEWS = {"three_quarter": (35.0, 15.0), "aerial": (30.0, 40.0)}  # azimuth, elevation (degrees)

Projector = Callable[[np.ndarray], np.ndarray]


def camera(bbox, view: str, res: int) -> Projector:
    """project(points (N, 3) in metres) -> pixel coordinates (N, 2), x right and y down, as rendered."""
    x0, x1, y0, y1, _, top = bbox
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, top / 2])
    if view == "front":   # orthographic, looking along +y
        scale = max(x1 - x0, top) * 1.1
        return lambda P: np.stack([res / 2 + (P[:, 0] - c[0]) / scale * res,
                                   res / 2 - (P[:, 2] - c[2]) / scale * res], 1)
    if view == "top":     # orthographic, looking down, +y up in the image
        scale = max(x1 - x0, y1 - y0) * 1.05
        return lambda P: np.stack([res / 2 + (P[:, 0] - c[0]) / scale * res,
                                   res / 2 - (P[:, 1] - c[1]) / scale * res], 1)
    if view not in PERSPECTIVE_VIEWS:
        raise ValueError(f"unknown view {view!r}")
    az, el = (math.radians(a) for a in PERSPECTIVE_VIEWS[view])
    angle = 2 * math.atan(SENSOR_MM / 2 / LENS_MM)
    radius = math.sqrt(((x1 - x0) / 2) ** 2 + ((y1 - y0) / 2) ** 2 + (top / 2) ** 2)
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    eye = c + d * radius / math.sin(angle / 2) * 1.05
    fwd = -d
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = LENS_MM / SENSOR_MM * res

    def project(P: np.ndarray) -> np.ndarray:
        q = P - eye
        z = q @ fwd
        return np.stack([res / 2 + f_px * (q @ right) / z, res / 2 - f_px * (q @ up) / z], 1)
    return project


def view_direction(view: str) -> np.ndarray:
    """Unit vector the camera looks along (used by the test renderer for shading)."""
    if view == "front":
        return np.array([0.0, 1.0, 0.0])
    if view == "top":
        return np.array([0.0, 0.0, -1.0])
    az, el = (math.radians(a) for a in PERSPECTIVE_VIEWS[view])
    return -np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])


def _convex_hull(pts: np.ndarray) -> list[tuple[float, float]]:
    """Monotone-chain convex hull of 2D points, counter-clockwise."""
    p = sorted(set(map(tuple, np.round(pts, 6))))
    if len(p) < 3:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return lower[:-1] + upper[:-1]


# The tallest roof the roof search tries is 0.55 x the smaller footprint side (search.ROOF_HEIGHT_FRACTIONS),
# and height refinement can raise it by 1.25 more; chimneys stand about 1.5 m above that.
ROOF_REGION_HEIGHT = 0.55 * 1.25
ROOF_REGION_EXTRA = 1.5
ROOF_REGION_BELOW = 0.5
ROOF_REGION_PAD = OVERHANG + 0.5


def roof_region_mask(spec, i: int, view: str, res: int) -> np.ndarray:
    """Boolean (res, res) mask of where mass i's roof can appear in `view` of `spec` (a BuildingSpec,
    exactly as rendered: pass spec.massing_only() for a massing render, since details change the framing)."""
    payload = spec.build_payload()
    g, _ = build_building(payload)
    placement = payload.get("placement") or {}
    m = spec.masses[i]
    top = spec.wall_top(i)
    zmax = min(max(ROOF_REGION_HEIGHT * min(m.width, m.depth), 0.5), 12.5) + ROOF_REGION_EXTRA
    xs = (m.x - m.width / 2 - ROOF_REGION_PAD, m.x + m.width / 2 + ROOF_REGION_PAD)
    ys = (m.y - m.depth / 2 - ROOF_REGION_PAD, m.y + m.depth / 2 + ROOF_REGION_PAD)
    zs = (top - ROOF_REGION_BELOW, top + zmax)
    P = np.array([transform_point((x, y, z), placement) for x in xs for y in ys for z in zs], float)
    xy = camera(g.bbox(placement), view, res)(P)
    im = Image.new("L", (res, res), 0)
    ImageDraw.Draw(im).polygon(_convex_hull(xy), fill=1)
    return np.asarray(im).astype(bool)
