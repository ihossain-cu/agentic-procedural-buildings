"""Surface materials and UVs: optional, deterministic, and invisible to everything that measures."""

import json
import math
import random
from pathlib import Path

import pytest

from pba.agent.prompts import DetailPlan
from pba.export import raw_mesh
from pba.geometry import MATERIALS, _newell, build_building, face_uvs
from pba.materials import FIXED, PATTERNS, ROOF, WALL, WEATHERING, material_list
from pba.smoke import EXAMPLES
from pba.spec import BuildingSpec, Finish, sample_spec, validate_spec
from pba.typologies import BUILDING_TYPE, FINISHES, TYPOLOGIES, sample_finish, sample_typology

DATA = Path(__file__).parent / "data"
FIXTURES = sorted(DATA.glob("*_spec.json"))
SPECS = ([BuildingSpec.model_validate(d) for d in EXAMPLES.values()]
         + [sample_spec(random.Random(k)) for k in range(25)]
         + [sample_typology(random.Random(k), t) for t in TYPOLOGIES for k in range(3)])
FINISH = {"wall": "brick", "roof": "tile", "weathering": "old"}


def with_finish(spec, finish=FINISH):
    return BuildingSpec.model_validate({**spec.model_dump(mode="json"), "finish": finish})


# ------------------------------------------------------------------ backward compatibility
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_fixture_payloads_have_no_finish(path):
    spec = BuildingSpec.model_validate(json.loads(path.read_text()))
    assert spec.finish is None
    assert set(spec.build_payload()) == {"palette", "masses", "placement"}


@pytest.mark.parametrize("spec", SPECS[:12])
def test_raw_mesh_without_finish_is_flat(spec):
    m = raw_mesh(spec)
    assert "uvs" not in m
    assert all(set(e) == {"role", "color"} for e in m["materials"])
    assert [e["role"] for e in m["materials"]] == list(MATERIALS)


@pytest.mark.parametrize("spec", SPECS[:12])
def test_finish_changes_no_geometry(spec):
    a, b = raw_mesh(spec), raw_mesh(with_finish(spec))
    for key in ("verts", "faces", "face_materials", "bbox"):
        assert a[key] == b[key]
    assert [e["color"] for e in a["materials"]] == [e["color"] for e in b["materials"]]


# ------------------------------------------------------------------ UVs
@pytest.mark.parametrize("spec", SPECS)
def test_uvs_one_per_corner_finite_and_bounded(spec):
    g, _ = build_building(spec.build_payload())
    uvs = face_uvs(g)
    assert len(uvs) == len(g.faces)
    reach = max(math.sqrt(x * x + y * y + z * z) for x, y, z in g.verts) + 1e-3
    for f, uv in zip(g.faces, uvs):
        assert len(uv) == len(f)
        for u, v in uv:
            assert math.isfinite(u) and math.isfinite(v)
            assert abs(u) <= reach and abs(v) <= reach      # metres, within the building's own extent


@pytest.mark.parametrize("spec", SPECS[:20])
def test_uvs_are_metric_and_upright_on_walls(spec):
    """On vertical faces v is the height, so brick courses line up across every wall and mass; and the
    UVs preserve edge lengths (a projection onto the face's own plane)."""
    g, _ = build_building(spec.build_payload())
    for f, uv in zip(g.faces, face_uvs(g)):
        pts = [g.verts[i] for i in f]
        n = _newell(pts)
        nn = math.sqrt(sum(c * c for c in n))
        if nn < 1e-9:
            continue
        if abs(n[2]) < 1e-9 * nn:
            assert all(abs(v - p[2]) < 1e-3 for (_, v), p in zip(uv, pts))
        for k in range(len(pts)):
            p, q = pts[k], pts[(k + 1) % len(pts)]
            (u0, v0), (u1, v1) = uv[k], uv[(k + 1) % len(uv)]
            assert abs(math.dist(p, q) - math.hypot(u1 - u0, v1 - v0)) < 2e-3


def test_uvs_deterministic():
    spec = with_finish(SPECS[0])
    assert raw_mesh(spec) == raw_mesh(spec)
    assert raw_mesh(spec)["uvs"] == raw_mesh(SPECS[0], uvs=True)["uvs"]


# ------------------------------------------------------------------ descriptors
@pytest.mark.parametrize("wall", list(WALL))
@pytest.mark.parametrize("roof", list(ROOF))
def test_material_list_descriptors(wall, roof):
    colors = {**SPECS[0].palette.model_dump(), "railing": "#2b2b2b"}
    mats = material_list(colors, MATERIALS, {"wall": wall, "roof": roof, "weathering": "lived_in"})
    for m in mats:
        p = m["pbr"]
        assert p["pattern"] in PATTERNS
        assert 0 < p["scale_m"] <= 2 and 0 <= p["roughness"] <= 1 and 0 <= p["metallic"] <= 1
        assert 0 <= p["weathering"] <= 1
        assert len(p["accent"]) == 7 and p["accent"].startswith("#")
    assert mats[MATERIALS.index("wall")]["pbr"]["pattern"] == WALL[wall][0]
    assert mats[MATERIALS.index("roof")]["pbr"]["pattern"] == ROOF[roof][0]


def test_every_role_has_a_look():
    assert set(MATERIALS) == {"wall", "roof"} | set(FIXED)
    assert set(WEATHERING) == set(Finish.model_fields["weathering"].annotation.__args__)


def test_finish_validation_message():
    data = {**SPECS[0].model_dump(mode="json"), "finish": {"wall": "marble"}}
    spec, errs = validate_spec(data)
    assert spec is None and any("finish.wall" in e for e in errs)


# ------------------------------------------------------------------ typologies and agents
def test_sample_finish_is_deterministic_and_valid():
    for t in set(BUILDING_TYPE.values()) | {"generic"}:
        a = [sample_finish(random.Random(k), t) for k in range(20)]
        assert a == [sample_finish(random.Random(k), t) for k in range(20)]
        for f in a:
            Finish.model_validate(f)
            assert (f["wall"], f["roof"]) in FINISHES[t]


def test_typologies_unchanged_by_finishes():
    """sample_finish uses its own rng: a typology seed gives the same building with or without it."""
    a = sample_typology(random.Random(5), "house")
    assert a.finish is None
    assert a == sample_typology(random.Random(5), "house")


def test_detail_plan_offers_finish():
    assert "finish" in DetailPlan.model_json_schema()["properties"]
    assert DetailPlan(rationale="x", details=[]).finish is None


# ------------------------------------------------------------------ Blender (only where bpy imports)
def test_blender_node_trees_build_for_every_pattern():
    bpy = pytest.importorskip("bpy")
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "blender" / "pbr_materials.py"
    spec = importlib.util.spec_from_file_location("pbr_materials", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = mod.Materials()
    for pattern in PATTERNS:
        for style in ("", "furrowed", "plated", "peeling", "ringed", "smooth"):
            pbr = {"pattern": pattern, "scale_m": 0.3, "roughness": 0.7, "metallic": 0.0, "accent": "#555555",
                   "weathering": 0.4, "style": style}
            mat = mats.get("wall", "#a05030", pbr)
            assert tuple(round(c, 4) for c in mat.diffuse_color[:3]) == tuple(round(c, 4) for c in mod.hex_to_rgba("#a05030")[:3])
    flat = mats.get("wall", "#a05030")
    assert len(flat.node_tree.nodes) == 2                # no pbr: the plain material, as before
