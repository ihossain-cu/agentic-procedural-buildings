"""Porticos, colonnades, box and round bay windows, and oriels (version 12, step 3)."""

import math

import pytest

from pba.agent.search import type_toggles
from pba.geometry import _newell, build_building, column_size
from pba.spec import validate_spec
from tests.test_shapes import closed_and_outward


def F(n, **k):
    return {"windows_per_floor": n, "window_width": 1.2, "window_height": 1.6, "window_sill_height": 0.9, **k}


def house(det, w=20.0, d=12.0, floors=2, shape=None, roof=None, btype="generic"):
    return {"building_type": btype,
            "masses": [{"width": w, "depth": d, "num_floors": floors, "shape": shape,
                        "roof": roof or {"type": "hip", "height": 3.0}}],
            "details": [{"facade": F(5), "has_door": True, **det}]}


def _errs(data):
    return " | ".join(validate_spec(data)[1])


def _mesh(data):
    spec, errs = validate_spec(data)
    assert not errs, errs
    g, stats = build_building(spec.build_payload())
    assert closed_and_outward(g)
    assert all(math.hypot(*_newell([g.verts[i] for i in f])) > 1e-9 for f in g.faces)
    return spec, g, stats


CASES = {
    "portico classical": house({"front_steps": 4, "portico": {"columns": 4, "style": "classical"}}),
    "portico round, flat top": house({"portico": {"columns": 2, "style": "round", "pediment": False, "width_fraction": 0.3}}),
    "portico square, giant": house({"front_steps": 2, "portico": {"columns": 6, "style": "square", "storeys": 2,
                                                                   "width_fraction": 0.7}}),
    "portico on an octagon": house({"facade": F(1), "portico": {"columns": 4, "width_fraction": 1.0}}, w=16, d=16,
                                   shape={"kind": "polygon", "sides": 8}, roof={"type": "dome", "height": 6}),
    "colonnade": house({"facade": F(6, storefront=True), "units": 3, "colonnade": "round"}, w=24, floors=3,
                       roof={"type": "flat"}),
    "colonnade on a chamfered block": house({"colonnade": "classical"}, w=24, shape={"kind": "chamfered", "corners": "back"}),
    "box bays": house({"facade": F(3), "door_position": "left", "bay_windows": 1, "bay_shape": "box",
                       "bay_full_height": True}, w=12, d=10),
    "round bays": house({"facade": F(3), "door_position": "left", "bay_windows": 1, "bay_shape": "round"}, w=12, d=10),
    "oriels over shops": house({"facade": F(4, storefront=True), "bay_windows": 2, "bay_start_floor": 1,
                                "bay_full_height": True}, w=16, floors=4, roof={"type": "flat"}),
    "round oriel": house({"facade": F(4), "bay_windows": 2, "bay_shape": "round", "bay_start_floor": 2}, w=16, floors=3),
}


@pytest.mark.parametrize("name", list(CASES))
def test_meshes_are_closed_and_deterministic(name):
    spec, g, stats = _mesh(CASES[name])
    g2, _ = build_building(spec.build_payload())
    assert g2.verts == g.verts and g2.faces == g.faces
    assert g.bbox()[4] >= -0.01


def test_portico_columns_stand_across_the_door():
    spec, g, stats = _mesh(CASES["portico classical"])
    assert stats["porticos"] == 1 and stats["steps"] == 3
    door = 0.0
    xs = sorted({round(v[0], 3) for v in g.verts})
    assert min(xs) >= -10.4 and max(xs) <= 10.4
    from pba.geometry import portico_plan
    m = spec.build_payload()["masses"][0]
    x0, x1, cols, z_ent, ent = portico_plan(m, door, 20.0, 0.0)
    assert len(cols) == 4 and x0 < cols[0] < cols[-1] < x1
    assert sum(cols) / 4 == pytest.approx(door) and z_ent + ent == pytest.approx(spec.ground_floor_height)
    assert column_size(z_ent) == pytest.approx(0.35)


def test_giant_order_rises_through_its_storeys():
    spec, g, _ = _mesh(CASES["portico square, giant"])
    from pba.geometry import portico_plan
    _, _, _, z_ent, ent = portico_plan(spec.build_payload()["masses"][0], 0.0, 20.0, 0.0)
    assert z_ent + ent == pytest.approx(spec.ground_floor_height + spec.floor_height)


def test_oriels_keep_the_ground_floor():
    spec, g, stats = _mesh(CASES["oriels over shops"])
    assert stats["bay_windows"] == 2
    plain, _ = validate_spec({**CASES["oriels over shops"], "details": [{**CASES["oriels over shops"]["details"][0],
                                                                         "bay_windows": 0, "bay_start_floor": None,
                                                                         "bay_full_height": False}]})
    gp, sp = build_building(plain.build_payload())
    # the shop windows are all still there: the oriels only replace windows from the first floor up
    assert sum(1 for c in g.face_materials if c == 1) > sum(1 for c in gp.face_materials if c == 1) - 6 * 6 * 2


def test_new_details_leave_the_payload_alone_when_unused():
    spec, _ = validate_spec(house({}))
    m = spec.build_payload()["masses"][0]
    assert not {"portico", "colonnade", "bay_shape", "bay_start_floor"} & set(m)


def test_validation_messages():
    pt = {"columns": 4}
    assert "set has_door true" in _errs(house({"has_door": False, "portico": pt}))
    assert "a porch or a portico, not both" in _errs(house({"portico": pt, "porch": {"depth": 2.0}}))
    assert "needs units = 1" in _errs(house({"facade": F(4), "units": 2, "portico": pt}))
    assert "must be at most num_floors" in _errs(house({"portico": {**pt, "storeys": 3}}))
    assert "use at most" in _errs(house({"portico": {"columns": 8, "width_fraction": 0.3}}))
    assert "too narrow for the door" in _errs(house({"door_width": 3.0, "portico": {"columns": 2, "width_fraction": 0.25}}, w=14))
    assert "cannot go with canopy" in _errs(house({"facade": F(5, canopy=True), "colonnade": "round"}))
    assert "front at least 6 m long" in _errs(house({"facade": F(2), "colonnade": "round"}, w=5, d=6))
    assert "need bay_windows >= 1" in _errs(house({"bay_shape": "box"}))
    assert "below the top storey" in _errs(house({"facade": F(4), "bay_windows": 1, "bay_start_floor": 2}))
    assert "storefront" not in _errs(CASES["oriels over shops"])
    assert "no straight front wall for has_door, portico" in _errs(
        house({"portico": pt}, w=14, d=14, shape={"kind": "circle"}, roof={"type": "flat"}))


def test_search_offers_porticos_colonnades_and_bay_shapes_by_building_type():
    def keys(data):
        spec, errs = validate_spec(data)
        assert not errs, errs
        return [label for label, _ in type_toggles(spec.model_dump(mode="json"), 0)]
    assert not any("portico" in k for k in keys(house({})))                         # generic: unchanged
    assert any("portico on" in k for k in keys(house({}, btype="house")))
    bays = keys(house({"facade": F(3), "door_position": "left", "bay_windows": 1}, w=12, d=10, btype="house"))
    assert any("bay_shape angled -> box" in k for k in bays) and any("-> round" in k for k in bays)
    mall = keys(house({"facade": F(6, storefront=True), "units": 3}, w=24, roof={"type": "flat"}, btype="mall"))
    assert any("colonnade on" in k for k in mall)


@pytest.mark.parametrize("name", ["town_hall", "arcade_street", "bay_house"])
def test_column_examples_build(name):
    from pba.smoke import COLUMN_EXAMPLES
    _mesh(COLUMN_EXAMPLES[name])
