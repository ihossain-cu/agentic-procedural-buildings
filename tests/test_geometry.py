"""Building geometry, tested in plain Python (pba/geometry.py has no Blender dependency)."""

import math
import random

import pytest

from pba.geometry import MATERIALS, Geometry, _newell, build_building, transform_point
from pba.smoke import EXAMPLES
from pba.spec import BuildingSpec, Placement, sample_spec

SPECS = [BuildingSpec.model_validate(d) for d in EXAMPLES.values()]
RANDOM = [sample_spec(random.Random(k)) for k in range(150)]


def outward_ok(g: Geometry) -> bool:
    for v0, v1, f0, f1 in g.part_ranges:
        pts = g.verts[v0:v1]
        c = [sum(p[k] for p in pts) / len(pts) for k in range(3)]
        for f in g.faces[f0:f1]:
            fp = [g.verts[i] for i in f]
            n = _newell(fp)
            fc = [sum(p[k] for p in fp) / len(fp) for k in range(3)]
            if sum(n[k] * (fc[k] - c[k]) for k in range(3)) <= 0:
                return False
    return True


@pytest.mark.parametrize("spec", SPECS + RANDOM[:40])
def test_mesh_is_well_formed(spec):
    g, stats = build_building(spec.build_payload())
    assert len(g.faces) == len(g.face_materials) and g.parts == len(g.part_ranges)
    assert all(0 <= i < len(g.verts) for f in g.faces for i in f)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-9 for f in g.faces)  # no zero-area faces
    assert outward_ok(g)                                                               # normals point outward
    assert min(v[2] for v in g.verts) >= -0.01                                         # nothing below ground


def test_every_random_building_builds():
    for s in RANDOM:
        g, stats = build_building(s.build_payload())
        assert g.parts > 0 and set(g.material_counts()) == set(MATERIALS)


def test_one_mesh_instead_of_hundreds_of_objects():
    g, stats = build_building(BuildingSpec.model_validate(EXAMPLES["U_civic"]).build_payload())
    assert g.parts > 200                      # formerly one Blender object per part
    window_parts = sum(1 for v0, v1, f0, f1 in g.part_ranges if g.face_materials[f0] == MATERIALS.index("window"))
    assert window_parts == stats["windows"] + stats["dormers"]   # dormer windows are window-material parts too


def test_bbox_matches_spec_and_placement_rotates_it():
    spec = BuildingSpec.model_validate(EXAMPLES["podium_tower"])
    g, _ = build_building(spec.build_payload())
    x0, x1, y0, y1, z0, z1 = g.bbox()
    assert z1 == pytest.approx(spec.wall_top(1) + 1.4)    # rooftop units: 1.4 m on the tower's roof slab
    assert x1 - x0 == pytest.approx(34 + 0.5)              # podium 34 m wide plus its cornice overhang
    r = g.bbox({"x": 100, "y": -50, "rotation_deg": 90})
    assert r[1] - r[0] == pytest.approx(y1 - y0) and r[3] - r[2] == pytest.approx(x1 - x0)
    assert (r[0] + r[1]) / 2 == pytest.approx(100 - (y0 + y1) / 2) and r[5] == pytest.approx(z1)


def test_transform_point():
    assert transform_point((1, 0, 5), {"x": 10, "y": 0, "rotation_deg": 90}) == pytest.approx((10, 1, 5))


def test_placement_defaults_and_instancing_key():
    a = sample_spec(random.Random(3))
    b = a.model_copy(update={"placement": Placement(x=40, rotation_deg=-30)})
    assert a.build_payload()["placement"] == {"x": 0.0, "y": 0.0, "rotation_deg": 0.0}
    assert a.geometry_key() == b.geometry_key()                     # same mesh, different placement
    assert a.geometry_key() != sample_spec(random.Random(4)).geometry_key()
    with pytest.raises(Exception):
        BuildingSpec.model_validate({"placement": {"rotation_deg": 270}})


def test_render_scene_rejects_bad_input(tmp_path):
    from pba.blender_runner import BlenderRunner, render_scene
    runner = BlenderRunner(tmp_path)
    spec = BuildingSpec()
    with pytest.raises(ValueError, match="unknown mesh keys"):
        render_scene(runner, {"a": spec}, [("b", {})])
    with pytest.raises(ValueError, match="unknown views"):
        render_scene(runner, {"a": spec}, [("a", {})], views=("sideways",))


def test_stress_layout_is_rotation_safe():
    from pba.stress import layout
    meshes, instances, spacing = layout(30, 6, seed=1)
    assert len(meshes) == 6 and len(instances) == 30
    for i, (ka, pa) in enumerate(instances):          # rotated footprints never overlap
        for kb, pb in instances[i + 1:]:
            ga, _ = build_building(meshes[ka].build_payload())
            gb, _ = build_building(meshes[kb].build_payload())
            a, b = ga.bbox(pa), gb.bbox(pb)
            assert a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
