"""Shaped footprints (pba/footprint.py, geometry.build_shaped_mass): outlines, meshes, validation, and the
guarantee that every rectangular building is built exactly as before."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import pytest

from pba import footprint as fp
from pba.export import raw_mesh
from pba.geometry import _newell, build_building, circle_window_facets, face_uvs, hip_faces
from pba.smoke import SHAPE_EXAMPLES
from pba.spec import LAYOUTS, BuildingSpec, sample_spec, validate_spec
from pba.typologies import TYPOLOGIES, sample_typology

DATA = Path(__file__).parent / "data"
SHAPES = [
    {"kind": "chamfered", "corner": 0.2}, {"kind": "chamfered", "corner": 0.45, "corners": "front"},
    {"kind": "rounded", "corner": 0.3}, {"kind": "rounded", "corner": 0.1, "corners": "back"},
    {"kind": "polygon", "sides": 5}, {"kind": "polygon", "sides": 6}, {"kind": "polygon", "sides": 8},
    {"kind": "polygon", "sides": 12}, {"kind": "circle"}, {"kind": "courtyard", "court": 0.3},
    {"kind": "courtyard", "court": 0.7},
]


def _spec(shape, w=24.0, d=18.0, **det):
    det = {"facade": {"windows_per_floor": 4, "cornice": True, "floor_bands": True, "pilasters": True}, **det}
    if shape["kind"] in ("circle",) or (shape["kind"] == "polygon" and shape["sides"] > 8):
        det["facade"] = {**det["facade"], "window_width": 0.9}
    return {"masses": [{"name": "main", "width": w, "depth": d, "num_floors": 3, "shape": shape,
                        "roof": {"type": "flat", "parapet_height": 0.8}}],
            "details": [{**det, "chimneys": 1, "rooftop_units": 1}]}


def closed_and_outward(g):
    """Every part is a closed, consistently wound surface with positive volume (outward normals). Unlike
    test_geometry.outward_ok this also holds for rings (courtyards, parapets), which are not convex."""
    for v0, v1, f0, f1 in g.part_ranges:
        edges, vol = Counter(), 0.0
        for f in g.faces[f0:f1]:
            edges.update(zip(f, f[1:] + f[:1]))
            p0 = g.verts[f[0]]
            for a, b in zip(f[1:-1], f[2:]):
                p1, p2 = g.verts[a], g.verts[b]
                vol += (p0[0] * (p1[1] * p2[2] - p1[2] * p2[1]) - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                        + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0])) / 6
        if any(c != 1 or edges.get((b, a)) != 1 for (a, b), c in edges.items()) or vol <= 0:
            return False
    return True


# ------------------------------------------------------------------ outlines
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s['kind']}-{s.get('sides', s.get('corners', ''))}")
def test_outline_is_convex_ccw_and_fills_the_box(shape):
    w, d = 20.0, 14.0
    pts = fp.outline(shape, 3.0, -2.0, w, d)
    assert fp.area(pts) > 0 and fp.is_convex(pts)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    assert min(xs) == pytest.approx(3.0 - w / 2) and max(xs) == pytest.approx(3.0 + w / 2)
    assert min(ys) == pytest.approx(-2.0 - d / 2) and max(ys) == pytest.approx(-2.0 + d / 2)
    assert fp.front_edge(pts) is not None


def test_outline_areas():
    w, d = 20.0, 14.0
    c = 0.2 * d
    assert fp.area(fp.outline({"kind": "chamfered", "corner": 0.2}, 0, 0, w, d)) == pytest.approx(w * d - 2 * c * c)
    rounded = fp.area(fp.outline({"kind": "rounded", "corner": 0.2}, 0, 0, w, d))
    assert rounded == pytest.approx(w * d - (4 - math.pi) * c * c, rel=0.01)     # 4 facets per corner
    circle = fp.area(fp.outline({"kind": "circle"}, 0, 0, w, d))
    assert circle == pytest.approx(math.pi * w * d / 4, rel=0.015)
    court = fp.court_outline({"kind": "courtyard", "court": 0.5}, 0, 0, w, d)
    t = fp.wing_width({"court": 0.5}, w, d)
    assert t == pytest.approx(0.25 * d) and fp.area(court) == pytest.approx((w - 2 * t) * (d - 2 * t))


def test_offset_moves_every_edge():
    pts = fp.outline({"kind": "polygon", "sides": 6}, 0, 0, 12, 12)
    out = fp.offset(pts, 0.5)
    for (p, _, _, (nx, ny)), (q, _, _, _) in zip(fp.edges(pts), fp.edges(out)):
        assert (q[0] - p[0]) * nx + (q[1] - p[1]) * ny == pytest.approx(0.5)


def test_circle_windows_are_symmetric_about_the_front():
    for n in range(1, 13):
        picks = set(circle_window_facets(24, n))
        assert picks == {(-o) % 24 for o in picks}
        assert 0 in picks and len(picks) <= 2 * n


# ------------------------------------------------------------------ meshes
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{s['kind']}-{s.get('sides', s.get('corners', ''))}")
def test_shaped_mesh_is_well_formed(shape):
    door = shape["kind"] != "circle"
    spec, errs = validate_spec(_spec(shape, has_door=door))
    assert not errs, errs
    g, stats = build_building(spec.build_payload())
    assert closed_and_outward(g)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-9 for f in g.faces)
    assert all(math.isfinite(c) for v in g.verts for c in v)
    x0, x1, y0, y1, z0, z1 = g.bbox()
    assert x0 >= -12.35 and x1 <= 12.35 and y0 >= -9.35 and y1 <= 9.35    # cornice (mitred at sharp corners)
    assert z0 >= -0.01 and z1 <= spec.total_height + 1.01                 # chimney 1 m above the parapet
    assert stats["windows"] > 0 and stats["chimneys"] == 1 and stats["rooftop_units"] == 1
    uvs = face_uvs(g)
    assert len(uvs) == len(g.faces) and all(math.isfinite(c) for f in uvs for uv in f for c in uv)
    g2, _ = build_building(spec.build_payload())
    assert g2.verts == g.verts and g2.faces == g.faces                    # deterministic


@pytest.mark.parametrize("name", list(SHAPE_EXAMPLES))
def test_shape_examples_build(name):
    spec = BuildingSpec.model_validate(SHAPE_EXAMPLES[name])
    g, _ = build_building(spec.build_payload())
    assert closed_and_outward(g)
    mesh = raw_mesh(spec, uvs=True)
    assert len(mesh["uvs"]) == len(mesh["faces"]) and mesh["bbox"][4] >= -0.01


def test_front_details_sit_on_the_straight_front():
    spec, errs = validate_spec(_spec({"kind": "chamfered", "corner": 0.3, "corners": "front"}, has_door=True,
                                     front_steps=2, porch={"depth": 2.0}, units=2,
                                     facade={"windows_per_floor": 4, "storefront": True, "canopy": True}))
    assert not errs, errs
    run = spec.masses[0].front_run()
    assert run == pytest.approx((-12 + 5.4, 12 - 5.4))
    assert spec.facade_extent(0)[0] == pytest.approx(24 - 2 * 5.4)
    g, stats = build_building(spec.build_payload())
    assert stats["porches"] == 2 and closed_and_outward(g)


def test_party_walls_drop_side_windows():
    a, _ = validate_spec(_spec({"kind": "chamfered"}))
    b, _ = validate_spec(_spec({"kind": "chamfered"}, party_walls=True))
    assert build_building(b.build_payload())[1]["windows"] < build_building(a.build_payload())[1]["windows"]


# ------------------------------------------------------------------ validation
def _errs(data):
    return " | ".join(validate_spec(data)[1])


def _roofed(shape, roof, w=24.0, d=18.0, **det):
    data = _spec(shape, w, d, **det)
    data["masses"][0]["roof"] = roof
    data["details"][0]["rooftop_units"] = 0
    return data


def test_roof_rules_for_shaped_masses():
    assert "cannot take a gable roof" in _errs(_roofed({"kind": "rounded"}, {"type": "gable", "height": 3}))
    assert "cannot take a mansard roof" in _errs(_roofed({"kind": "chamfered"}, {"type": "mansard", "height": 3}))
    assert "open middle" in _errs(_roofed({"kind": "courtyard"}, {"type": "dome", "height": 5}))
    assert "dormers are not built" in _errs(_roofed({"kind": "chamfered"}, {"type": "hip", "height": 3}, dormers=2))
    assert "profile is for domes only" in _errs(_roofed({"kind": "circle"}, {"type": "spire", "height": 6, "profile": "onion"}))
    assert "roughly square footprint" in _errs(_roofed({"kind": "rect"}, {"type": "dome", "height": 5}, w=24, d=12))
    assert "at most 0.8 x" in _errs(_roofed({"kind": "circle"}, {"type": "dome", "height": 10}, w=10, d=10))
    assert "roof.height >= 0.5" in _errs(_roofed({"kind": "circle"}, {"type": "spire", "height": 0.2}))


ROOFS = [{"type": "flat"}, {"type": "hip", "height": 3.0}, {"type": "dome", "height": 6.0},
         {"type": "dome", "height": 7.0, "profile": "onion"}, {"type": "dome", "height": 7.0, "profile": "pointed"},
         {"type": "spire", "height": 9.5}]


@pytest.mark.parametrize("roof", ROOFS, ids=lambda r: r["type"] + (r.get("profile") or ""))
@pytest.mark.parametrize("shape", SHAPES + [{"kind": "rect"}], ids=lambda s: f"{s['kind']}-{s.get('sides', s.get('corners', ''))}")
def test_every_roof_on_every_shape(shape, roof):
    data = _roofed(shape, roof, w=22.0, d=20.0)
    data["details"][0]["chimneys"] = 0
    data["details"][0]["facade"]["windows_per_floor"] = 2
    spec, errs = validate_spec(data)
    if shape["kind"] == "courtyard" and roof["type"] in ("dome", "spire"):
        assert errs
        return
    assert not errs, errs
    g, _ = build_building(spec.build_payload())
    assert closed_and_outward(g)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-9 for f in g.faces)
    assert g.bbox()[5] == pytest.approx(spec.total_height, abs=1e-6)     # the roof's top is roof.height up
    g2, _ = build_building(spec.build_payload())
    assert g2.verts == g.verts and g2.faces == g.faces


def test_hip_on_a_regular_polygon_is_a_pyramid():
    eave = fp.outline({"kind": "polygon", "sides": 8}, 0.0, 0.0, 10.0, 10.0)
    faces, depth = hip_faces(eave)
    assert len(faces) == 8 and all(len(poly) == 3 for _, poly in faces)
    apexes = {(round(p[0], 6), round(p[1], 6)) for _, poly in faces for p in poly} - {(round(x, 6), round(y, 6)) for x, y in eave}
    assert apexes == {(0.0, 0.0)}


def test_hip_on_a_rectangle_has_the_usual_ridge():
    faces, depth = hip_faces(fp.outline(None, 0.0, 0.0, 20.0, 12.0))
    tops = {(round(p[0], 6), round(p[1], 6)) for k, poly in faces for p in poly if depth(k, p) > 5.999}
    assert tops == {(-4.0, 0.0), (4.0, 0.0)}                               # ridge = width - depth long


def test_courtyard_hip_ridge_runs_round_the_middle_of_the_wings():
    spec, errs = validate_spec(_roofed({"kind": "courtyard", "court": 0.5}, {"type": "hip", "height": 3.0}, w=30, d=24))
    assert not errs, errs
    g, _ = build_building(spec.build_payload())
    v0, v1, _, _ = g.part_ranges[-1] if not spec.details[0].chimneys else g.part_ranges[-2]
    top = spec.wall_top(0) + 3.0
    ridge = sorted({(round(x, 6), round(y, 6)) for x, y, z in g.verts[v0:v1] if abs(z - top) < 1e-9})
    wing = 0.25 * 24
    assert ridge == sorted({(sx * (15 - wing / 2), sy * (12 - wing / 2)) for sx in (-1, 1) for sy in (-1, 1)})


def test_roof_search_offers_domes_and_spires_only_on_shaped_masses():
    from pba.agent.search import roof_type_candidates
    rect, _ = validate_spec({"masses": [{"width": 14, "depth": 14, "num_floors": 2}],
                             "details": [{"facade": {"windows_per_floor": 2}}]})
    kinds = {c["masses"][0]["roof"]["type"] for _, c in roof_type_candidates(rect.model_dump(mode="json"), 0)}
    assert kinds == {"gable", "hip", "mansard"}                          # flat is the current roof
    octo, _ = validate_spec({"masses": [{"width": 14, "depth": 14, "num_floors": 2, "shape": {"kind": "polygon", "sides": 8},
                                         "roof": {"type": "dome", "height": 5, "profile": "onion"}}],
                             "details": [{"facade": {"windows_per_floor": 2}}]})
    cands = [c["masses"][0]["roof"] for _, c in roof_type_candidates(octo.model_dump(mode="json"), 0)]
    assert {r["type"] for r in cands} == {"flat", "hip", "dome", "spire"}
    assert all(r["profile"] == ("onion" if r["type"] == "dome" else None) for r in cands)
    assert max(r["height"] for r in cands if r["type"] == "spire") == 10.0


def test_circle_has_no_front_for_a_door():
    e = _errs(_spec({"kind": "circle"}, has_door=True))
    assert "no straight front wall for has_door" in e and "polygon" in e


def test_circle_window_width_and_count():
    d = _spec({"kind": "circle"}, w=8, d=8)
    d["details"][0]["facade"].update(window_width=1.2)
    assert "wall facets can be at most" in _errs(d)
    d = _spec({"kind": "circle"}, w=40, d=30)
    d["details"][0]["facade"].update(windows_per_floor=14)
    assert "at most 12 windows_per_floor" in _errs(d)


def test_courtyard_needs_room():
    assert "court is only" in _errs(_spec({"kind": "courtyard", "court": 0.3}, w=10, d=8))
    assert "wings are only" in _errs(_spec({"kind": "courtyard", "court": 0.7}, w=14, d=12))


def test_turned_facade_rejected_on_shapes():
    assert "facade_side must be 'front'" in _errs(_spec({"kind": "chamfered"}, facade_side="left"))


def test_tower_on_a_courtyard_stands_on_the_ring():
    base = _spec({"kind": "courtyard", "court": 0.5}, w=30, d=24)
    base["details"][0].update(rooftop_units=0)
    tower = {"name": "tower", "y": 9.0, "width": 5, "depth": 5, "num_floors": 2, "on_top_of": 0}
    ok = {**base, "masses": base["masses"] + [tower], "details": base["details"] + [{"facade": {"windows_per_floor": 1}}]}
    assert validate_spec(ok)[1] == []
    bad = {**ok, "masses": base["masses"] + [{**tower, "y": 0.0}]}
    assert "off the open court" in _errs(bad)


def test_tower_on_a_circle_stays_inside_it():
    base = _spec({"kind": "circle"}, w=16, d=16)
    base["details"][0].update(rooftop_units=0)
    corner = {"name": "lantern", "x": 5.0, "y": 5.0, "width": 4, "depth": 4, "num_floors": 1, "on_top_of": 0}
    bad = {**base, "masses": base["masses"] + [corner], "details": base["details"] + [{"facade": {"windows_per_floor": 0}}]}
    assert "keep it inside that outline" in _errs(bad)
    ok = {**bad, "masses": base["masses"] + [{**corner, "x": 0.0, "y": 0.0}]}
    assert validate_spec(ok)[1] == []


# ------------------------------------------------------------------ nothing else changed
def _hash(spec):
    m = raw_mesh(spec, uvs=True)
    m.pop("source")
    blob = json.dumps(m, sort_keys=True) + json.dumps(spec.build_payload(), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def test_rectangular_buildings_are_unchanged():
    """Meshes and build payloads of the test fixtures, 120 random layouts and 40 building-type samples,
    hashed before shaped footprints were added (pba 0.4). A rectangle must build exactly as it did."""
    want = json.loads((DATA / "legacy_mesh_hashes.json").read_text())
    got = {p.name: _hash(BuildingSpec.model_validate_json(p.read_text())) for p in sorted(DATA.glob("*_spec.json"))}
    rng = random.Random(1234)
    got.update({f"sample_{k}": _hash(sample_spec(rng, LAYOUTS[k % len(LAYOUTS)])) for k in range(120)})
    rng = random.Random(99)
    got.update({f"typology_{k}": _hash(sample_typology(rng, TYPOLOGIES[k % len(TYPOLOGIES)])) for k in range(40)})
    assert got == want


def test_explicit_rect_shape_is_a_plain_rectangle():
    plain, _ = validate_spec(_spec({"kind": "rect"}))
    none = _spec({"kind": "rect"})
    none["masses"][0]["shape"] = None
    assert plain.build_payload() == validate_spec(none)[0].build_payload()
    assert "shape" not in plain.build_payload()["masses"][0]
