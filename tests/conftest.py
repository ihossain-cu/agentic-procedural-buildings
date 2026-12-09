"""Test doubles: a fake Blender runner and a scripted LLM, so the MCP server and
agent logic can be tested without Blender or an API key."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pba.blender_runner import RenderResult
from pba.spec import BuildingSpec


class FakeRunner:
    """Draws each mass's front elevation (fixed scale) with a dot per window.

    Silhouette (alpha) depends only on the massing; window dots only change pixel
    values, so IoU measures massing and SSIM also sees details, as with real renders."""

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace).resolve()
        (self.workspace / "runs").mkdir(parents=True, exist_ok=True)
        (self.workspace / "exports").mkdir(parents=True, exist_ok=True)
        self.calls = []

    def render(self, spec: BuildingSpec, views=("front",), resolution=128, save_blend=None, run_id=None,
               massing_only=False):
        self.calls.append({"massing_only": massing_only, "views": list(views)})
        if massing_only:
            spec = spec.massing_only()
        run_id = run_id or uuid.uuid4().hex[:10]
        out = self.workspace / "runs" / run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "spec.json").write_text(spec.model_dump_json())
        px = resolution / 80.0
        renders = {}
        for view in views:
            img = Image.new("RGBA", (resolution, resolution), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            ground = resolution - 4
            for i, (m, det) in enumerate(zip(spec.masses, spec.details)):
                X = lambda v: resolution / 2 + v * px
                Z = lambda v: ground - v * px
                x0, x1 = X(m.x - m.width / 2), X(m.x + m.width / 2)
                zb, zt = spec.base_z(i), spec.wall_top(i)
                d.rectangle([x0, Z(zt), x1, Z(zb)], fill=(200, 180, 150, 255))
                r = m.roof
                if r.type.value == "flat":
                    d.rectangle([x0, Z(zt + r.parapet_height), x1, Z(zt)], fill=(200, 180, 150, 255))
                elif r.type.value == "gable" and r.ridge_axis.value == "x":
                    d.rectangle([x0, Z(zt + r.height), x1, Z(zt)], fill=(110, 80, 60, 255))
                elif r.type.value == "gable":
                    d.polygon([(x0, Z(zt)), (x1, Z(zt)), ((x0 + x1) / 2, Z(zt + r.height))], fill=(110, 80, 60, 255))
                else:
                    inset = (max(m.width - m.depth, 0) / 2 if r.type.value == "hip" else min(2.0, 0.25 * min(m.width, m.depth)))
                    top = (m.width / 2 - inset) * px if r.type.value == "hip" else (m.width / 2 - inset) * px
                    cx_ = (x0 + x1) / 2
                    d.polygon([(x0, Z(zt)), (x1, Z(zt)), (cx_ + top, Z(zt + r.height)), (cx_ - top, Z(zt + r.height))],
                              fill=(110, 80, 60, 255))
                f = det.facade
                n = f.windows_per_floor
                for k, h in enumerate(spec.floor_heights(i)):
                    zf = zb + sum(spec.floor_heights(i)[:k])
                    zc = zf + h / 2
                    if f.floor_bands and k > 0:
                        d.line([x0, Z(zf), x1, Z(zf)], fill=(250, 250, 250, 255), width=2)
                    for j in range(n):
                        cx = x0 + (j + 0.5) * (x1 - x0) / n
                        if k == 0 and f.storefront:
                            d.rectangle([cx - 4, Z(zc) - 4, cx + 4, Z(zc) + 4], fill=(40, 50, 70, 255))
                        else:
                            d.rectangle([cx - 1.5, Z(zc) - 2, cx + 1.5, Z(zc) + 2], fill=(40, 50, 70, 255))
                        if det.has_balconies and k > 0:
                            d.rectangle([cx - 3, Z(zf) - 3, cx + 3, Z(zf)], fill=(40, 40, 40, 255))
                if f.pilasters and n:
                    for j in range(n + 1):
                        xx = x0 + j * (x1 - x0) / n
                        d.line([xx, Z(zt), xx, Z(zb)], fill=(250, 250, 250, 255), width=2)
                if f.cornice:
                    d.rectangle([x0 - 2, Z(zt) - 2, x1 + 2, Z(zt) + 1], fill=(250, 250, 250, 255))
                rt = spec.roof_top(i)
                for j in range(det.chimneys):
                    cx = x0 + (j + 0.3) * (x1 - x0) / max(det.chimneys, 1)
                    d.rectangle([cx - 2, Z(rt + 1), cx + 2, Z(zt)], fill=(230, 230, 220, 255))
                for j in range(det.rooftop_units):
                    cx = x0 + (j + 0.5) * (x1 - x0) / det.rooftop_units
                    d.rectangle([cx - 4, Z(zt + 1.4), cx + 4, Z(zt)], fill=(230, 230, 220, 255))
                for j in range(det.dormers):
                    cx = x0 + (j + 0.5) * (x1 - x0) / det.dormers
                    d.rectangle([cx - 3, Z(zt + 1.2), cx + 3, Z(zt + 0.3)], fill=(200, 180, 150, 255))
            path = out / f"{view}.png"
            img.save(path)
            renders[view] = str(path)
        if save_blend is not None:
            Path(save_blend).write_bytes(b"fake blend")
        return RenderResult(run_id=run_id, out_dir=out, renders=renders, stats={"renders": renders})


    def render_many(self, specs, views=("front",), resolution=128, massing_only=False):
        return [self.render(s, views=views, resolution=resolution, massing_only=massing_only) for s in specs]


class ScriptedLLM:
    """Returns pre-baked outputs in order: each item is a pydantic object or an error string."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, messages, schema):
        self.calls.append((messages, schema))
        assert self.outputs, f"unexpected extra LLM call for {schema.__name__}"
        item = self.outputs.pop(0)
        if isinstance(item, str):
            return None, item
        assert isinstance(item, schema), f"expected {schema.__name__}, got {type(item).__name__}"
        return item, None


@pytest.fixture
def runner(tmp_path):
    return FakeRunner(tmp_path / "ws")
