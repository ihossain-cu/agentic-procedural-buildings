"""pba.camera repeats the Blender cameras without Blender; the roof region comes from it."""

import random

import numpy as np
import pytest

from pba.camera import camera, roof_region_mask
from pba.geometry import build_building
from pba.measure import region_compare
from pba.spec import LAYOUTS, BuildingSpec, sample_spec

from .mesh_runner import MeshRunner, _camera


def spec_of(k: int) -> BuildingSpec:
    rng = random.Random(0)
    for i in range(k + 1):
        spec = sample_spec(rng, LAYOUTS[i % len(LAYOUTS)])
    return spec


@pytest.mark.parametrize("view", ["front", "three_quarter"])
def test_camera_matches_the_test_renderer(view):
    """The test renderer matches Blender's silhouettes (IoU >= 0.999), so agreeing with it ties
    pba.camera to Blender too."""
    g, _ = build_building(spec_of(3).build_payload())
    P = np.array(g.verts, float)
    ours = camera(g.bbox(), view, 512)(P)
    theirs, _ = _camera(g.bbox(), view, 512)[0](P)
    assert np.allclose(ours, theirs, atol=1e-6)


def test_unknown_view_is_refused():
    with pytest.raises(ValueError):
        camera((0, 1, 0, 1, 0, 1), "side", 64)


@pytest.mark.parametrize("k", range(6))   # one building per layout
@pytest.mark.parametrize("view", ["front", "three_quarter"])
def test_roof_region_holds_every_roof_vertex_and_is_deterministic(k, view):
    spec = spec_of(k).massing_only()
    payload = spec.build_payload()
    g, _ = build_building(payload)
    project = camera(g.bbox(), view, 512)
    for i, m in enumerate(spec.masses):
        mask = roof_region_mask(spec, i, view, 512)
        assert mask.shape == (512, 512) and mask.any() and not mask.all()
        assert np.array_equal(mask, roof_region_mask(spec, i, view, 512))
        # the corners of the mass's wall top and the highest point of its roof fall inside the region
        top = spec.wall_top(i)
        h = m.roof.parapet_height if m.roof.type.value == "flat" else m.roof.height
        pts = np.array([(m.x + sx * m.width / 2, m.y + sy * m.depth / 2, top) for sx in (-1, 1) for sy in (-1, 1)]
                       + [(m.x, m.y, top + h)], float)
        for x, y in np.clip(np.round(project(pts)).astype(int), 0, 511):
            assert mask[y, x]
        # ...and the mass's ground-floor corners do not (unless the roof region reaches the ground)
        if top > 6 and m.on_top_of is None and view == "front":
            x, y = np.round(project(np.array([(m.x, m.y - m.depth / 2, 0.5)]))[0]).astype(int)
            assert not mask[min(y, 511), x]


def test_region_compare(tmp_path):
    runner = MeshRunner(tmp_path / "ws")
    spec = spec_of(1).massing_only()
    a = runner.render(spec, views=["front"]).renders["front"]
    full = np.ones((512, 512), bool)
    same = region_compare(a, a, full)
    assert same["iou"] == pytest.approx(1.0) and same["detail_error"] == pytest.approx(0.0)
    assert region_compare(a, a, np.zeros((512, 512), bool)) == {"iou": 1.0, "detail_error": 0.0}
