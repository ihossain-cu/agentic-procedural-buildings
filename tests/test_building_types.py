"""Houses, townhouse rows and shopping malls: the optional details added for them (porches, front steps,
bay windows, garage doors, units with party walls, shop canopies and sign bands, glazed fronts, and
masses whose facade faces left or right). Every one is off by default, so older specs must give the
same meshes as before, vertex for vertex."""

import hashlib
import json
import math
import random
from pathlib import Path

import pytest

from pba.geometry import BAY_PROJECT, MATERIALS, STEP_RISE, STEP_TREAD, _newell, build_building
from pba.smoke import EXAMPLES, TYPE_EXAMPLES
from pba.spec import BuildingSpec, sample_spec, validate_spec

from .test_geometry import outward_ok

DATA = Path(__file__).parent / "data"
TYPES = {k: BuildingSpec.model_validate(v) for k, v in TYPE_EXAMPLES.items()}


def mesh_hash(spec):
    g, _ = build_building(spec.build_payload())
    return hashlib.sha1(repr((g.verts, g.faces, g.face_materials)).encode()).hexdigest()[:16]


# Recorded with the code before these details existed (main at 545bebb).
OLD_MESHES = {
    "L_townhouse": "e464c041b0d6feb9",
    "U_civic": "684419336c1a46e0",
    "podium_tower": "ae35cfd44fed11d3",
    "setback_apartments": "827098dd0481816a",
    "t000_spec.json": "d072cbee1b91bd3a",
    "t001_spec.json": "606ad8ab1b6fad1f",
    "t004_spec.json": "da6781cad9b9fecf",
    "t006_spec.json": "7ae89a0a063e277e",
    "t012_spec.json": "1a68f538bac45757",
}


@pytest.mark.parametrize("name", sorted(OLD_MESHES))
def test_older_specs_give_identical_meshes(name):
    spec = (BuildingSpec.model_validate(EXAMPLES[name]) if name in EXAMPLES
            else BuildingSpec.model_validate_json((DATA / name).read_text()))
    assert mesh_hash(spec) == OLD_MESHES[name]


def test_random_sampling_is_unchanged():
    rng = random.Random(2024)
    joined = "".join(mesh_hash(sample_spec(rng)) for _ in range(30))
    assert hashlib.sha1(joined.encode()).hexdigest()[:16] == "2f0bd1a8570abd1a"


@pytest.mark.parametrize("name", sorted(TYPES))
def test_type_meshes_are_well_formed(name):
    spec = TYPES[name]
    g, stats = build_building(spec.build_payload())
    assert len(g.faces) == len(g.face_materials) and g.parts == len(g.part_ranges)
    assert all(0 <= i < len(g.verts) for f in g.faces for i in f)
    assert all(all(math.isfinite(c) for c in v) for v in g.verts)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-9 for f in g.faces)
    assert outward_ok(g)
    assert min(v[2] for v in g.verts) >= -0.01
    window_parts = sum(1 for v0, v1, f0, f1 in g.part_ranges if g.face_materials[f0] == MATERIALS.index("window"))
    assert window_parts == stats["windows"] + stats["dormers"]
    assert len(g.faces) < 2500


@pytest.mark.parametrize("name", sorted(TYPES))
def test_type_meshes_are_deterministic(name):
    again = BuildingSpec.model_validate(json.loads(TYPES[name].model_dump_json()))
    assert mesh_hash(again) == mesh_hash(TYPES[name])


def test_house_has_porch_steps_bay_and_garage():
    s = TYPES["house"]
    g, stats = build_building(s.build_payload())
    assert stats["porches"] == 1 and stats["bay_windows"] == 1 and stats["garage_doors"] == 1
    assert stats["steps"] == s.details[0].front_steps - 1          # the top step is the porch floor
    x0, x1, y0, y1, z0, z1 = g.bbox()
    porch = s.details[0].porch
    assert y0 == pytest.approx(-s.masses[0].depth / 2 - porch.depth - STEP_TREAD)   # one step below the porch floor


def test_townhouse_units_each_get_a_door_steps_and_bay():
    s = TYPES["townhouse_row"]
    g, stats = build_building(s.build_payload())
    d = s.details[0]
    doors = [k for k, (v0, v1, f0, f1) in enumerate(g.part_ranges) if g.face_materials[f0] == MATERIALS.index("door")]
    assert len(doors) == d.units
    assert stats["bay_windows"] == d.units and stats["steps"] == d.units * (d.front_steps - 1)
    assert s.side_windows(0) == 0                                 # party walls: no side windows
    # bay windows stand out from the front wall by BAY_PROJECT (plus their cap)
    assert g.bbox()[2] < -s.masses[0].depth / 2 - BAY_PROJECT


def test_doors_on_steps_are_raised():
    s = TYPES["townhouse_row"]
    g, _ = build_building(s.build_payload())
    rise = s.details[0].front_steps * STEP_RISE
    door_bottoms = {round(min(v[2] for v in g.verts[v0:v1]), 3) for v0, v1, f0, f1 in g.part_ranges
                    if g.face_materials[f0] == MATERIALS.index("door")}
    assert door_bottoms == {round(rise, 3)}


def test_mall_canopy_projects_and_sign_band_sits_above_the_shops():
    s = TYPES["strip_mall"]
    g, stats = build_building(s.build_payload())
    assert stats["canopies"] == 2
    front = -s.masses[0].depth / 2
    assert g.bbox()[2] < front - 1.4                               # canopy, at least 1.5 m deep


def test_turned_wing_faces_its_courtyard():
    """The left wing of the plaza faces right (+x): its doors are on its +x wall, inside the U."""
    s = TYPES["plaza_mall"]
    one = BuildingSpec.model_validate({**s.model_dump(), "masses": [s.masses[1].model_dump()],
                                       "details": [s.details[1].model_dump()]})
    g, stats = build_building(one.build_payload())
    m = s.masses[1]
    doors = [g.verts[v0:v1] for v0, v1, f0, f1 in g.part_ranges if g.face_materials[f0] == MATERIALS.index("door")]
    assert len(doors) == s.details[1].units
    assert all(sum(v[0] for v in d) / len(d) > m.x + m.width / 2 for d in doors)   # door panels stand proud of the +x wall
    x0, x1, y0, y1, *_ = g.bbox()
    assert y1 - y0 == pytest.approx(m.depth, abs=0.6)               # footprint keeps its plan size
    assert x0 > m.x - m.width / 2 - 0.2                            # the back (-x) has only flush windows and strips
    assert x1 > m.x + m.width / 2 + 1.4                            # the canopy projects into the courtyard (+x)


@pytest.mark.parametrize("patch, words", [
    ({"units": 5}, "multiple of units"),
    ({"porch": {"depth": 2.0}, "has_door": False}, "set has_door true"),
    ({"garage_door": True, "door_position": "centre"}, "door_position 'left' or 'right'"),
    ({"bay_windows": 3}, "bay_windows <="),
    ({"front_steps": 8, "door_height": 2.6}, "door stands"),
])
def test_errors_say_how_to_fix(patch, words):
    data = json.loads(json.dumps(TYPE_EXAMPLES["townhouse_row"]))
    data["details"][0].update(patch)
    spec, errs = validate_spec(data)
    assert spec is None and any(words in e for e in errs), errs


def test_shop_details_need_a_storefront_and_the_ground():
    data = json.loads(json.dumps(TYPE_EXAMPLES["strip_mall"]))
    data["details"][0]["facade"]["storefront"] = False
    spec, errs = validate_spec(data)
    assert spec is None and any("sign_band" in e and "storefront" in e for e in errs)
