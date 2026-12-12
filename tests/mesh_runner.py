"""A Blender stand-in for tests: renders the REAL building mesh (pba.geometry) with a small numpy
z-buffer rasterizer, using the same cameras as blender/build_building.py and Workbench-like flat
colours. Unlike FakeRunner it shows what the search sees in real renders: wing roofs inside the
main body's outline, wings hiding part of a facade, chimneys and rooftop units above the roof.

Checked against the Blender fixtures in tests/data (test_mesh_runner_matches_blender_fixtures):
silhouette IoU >= 0.999 and identical detected window rows. Not a replacement for Blender: lighting
is approximate and there is no anti-aliasing."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from pba.blender_runner import RenderResult
from pba.geometry import MATERIALS, build_building


def _rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def _camera(bbox, view: str, res: int):
    """Returns (project(points) -> (pixel xy, depth), viewing direction), as the Blender cameras."""
    x0, x1, y0, y1, _, top = bbox
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, top / 2])
    if view == "front":  # orthographic, looking along +y
        scale = max(x1 - x0, top) * 1.1

        def project(P):
            xy = np.stack([res / 2 + (P[:, 0] - c[0]) / scale * res, res / 2 - (P[:, 2] - c[2]) / scale * res], 1)
            return xy, P[:, 1] - (y0 - 50.0)
        return project, np.array([0.0, 1.0, 0.0])
    if view != "three_quarter":
        raise ValueError(view)
    az, el = math.radians(35), math.radians(15)
    angle = 2 * math.atan(18 / 50)  # 50 mm lens, 36 mm sensor
    radius = math.sqrt(((x1 - x0) / 2) ** 2 + ((y1 - y0) / 2) ** 2 + (top / 2) ** 2)
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    eye = c + d * radius / math.sin(angle / 2) * 1.05
    fwd = -d
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f_px = 50 / 36 * res

    def project(P):
        q = P - eye
        z = q @ fwd
        return np.stack([res / 2 + f_px * (q @ right) / z, res / 2 - f_px * (q @ up) / z], 1), z
    return project, fwd


def render_payload(payload: dict, view: str, res: int = 512) -> np.ndarray:
    """RGBA uint8 image of a build payload (BuildingSpec.build_payload())."""
    g, _ = build_building(payload)
    V = np.array(g.verts, float)
    colors = {**payload["palette"], "railing": "#2b2b2b"}
    base = [0.51 * _rgb(colors[m]) + 38 for m in MATERIALS]  # Workbench studio light on a front face
    project, fwd = _camera(g.bbox(), view, res)
    S, Z = project(V)
    img = np.zeros((res, res, 3))
    zbuf = np.full((res, res), np.inf)
    alpha = np.zeros((res, res), bool)
    f0, f1, f2 = (np.array([f[k] for f in g.faces]) for k in range(3))
    N = np.cross(V[f1] - V[f0], V[f2] - V[f0])
    N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
    shade = 0.6 + 0.4 * np.maximum(0.0, -(N @ fwd))
    for fi, (face, mi) in enumerate(zip(g.faces, g.face_materials)):
        color = shade[fi] * base[mi]
        for t in range(1, len(face) - 1):
            ids = [face[0], face[t], face[t + 1]]
            p, z = S[ids], Z[ids]
            xa, xb = int(max(0, math.floor(p[:, 0].min()))), int(min(res - 1, math.ceil(p[:, 0].max())))
            ya, yb = int(max(0, math.floor(p[:, 1].min()))), int(min(res - 1, math.ceil(p[:, 1].max())))
            if xa > xb or ya > yb:
                continue
            (ax, ay), (bx, by), (cx, cy) = p.tolist()
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            xs = (np.arange(xa, xb + 1) + 0.5)[None, :] - cx    # broadcast instead of meshgrid
            ys = (np.arange(ya, yb + 1) + 0.5)[:, None] - cy
            w0 = ((by - cy) * xs + (cx - bx) * ys) / den
            w1 = ((cy - ay) * xs + (ax - cx) * ys) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            depth = 1 / (w0 / z[0] + w1 / z[1] + w2 / z[2])  # perspective-correct
            sub = zbuf[ya:yb + 1, xa:xb + 1]
            win = inside & (depth < sub - 1e-4)
            sub[win] = depth[win]
            img[ya:yb + 1, xa:xb + 1][win] = color
            alpha[ya:yb + 1, xa:xb + 1][win] = True
    return np.dstack([np.clip(img, 0, 255), alpha * 255]).astype(np.uint8)


class MeshRunner:
    """Drop-in for BlenderRunner in tests (render, render_many)."""

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)

    def render(self, spec, views=("front",), resolution=512, save_blend=None, run_id=None, massing_only=False):
        if massing_only:
            spec = spec.massing_only()
        out = self.workspace / "runs" / (run_id or uuid.uuid4().hex[:10])
        out.mkdir(parents=True, exist_ok=True)
        payload, renders = spec.build_payload(), {}
        for view in views:
            path = out / f"{view}.png"
            Image.fromarray(render_payload(payload, view, resolution)).save(path)
            renders[view] = str(path)
        if save_blend is not None:
            Path(save_blend).write_bytes(b"fake blend")
        return RenderResult(run_id=out.name, out_dir=out, renders=renders, stats={"renders": renders})

    def render_many(self, specs, views=("front",), resolution=512, massing_only=False):
        return [self.render(s, views=views, resolution=resolution, massing_only=massing_only) for s in specs]
