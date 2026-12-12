import copy
import random

import pytest

from pba.metrics import compare_images
from pba.spec import (
    LAYOUTS,
    BuildingSpec,
    RoofType,
    blank_details,
    feature_set,
    param_report,
    sample_spec,
    validate_spec,
)

DET = blank_details().model_dump(mode="json")


def tower_spec(**tower) -> dict:
    return copy.deepcopy({
        "ground_floor_height": 4.0, "floor_height": 3.0,
        "masses": [
            {"name": "podium", "width": 30, "depth": 20, "num_floors": 2, "roof": {"type": "flat"}},
            {"name": "tower", "width": 12, "depth": 10, "num_floors": 8, "on_top_of": 0, **tower},
        ],
        "details": [dict(DET, has_door=True), DET],
    })


def errors_of(data: dict) -> str:
    spec, errs = validate_spec(data)
    assert spec is None, "expected validation to fail"
    return " | ".join(errs)


def test_default_spec_is_valid():
    s = BuildingSpec()
    assert len(s.masses) == 1 and s.details[0].has_door
    assert s.wall_top(0) == pytest.approx(3.6 + 2 * 3.0)


def test_tower_derived_geometry():
    s = BuildingSpec.model_validate(tower_spec())
    assert s.base_z(1) == pytest.approx(4.0 + 3.0)
    assert s.floor_heights(1) == [3.0] * 8
    assert s.total_floors(1) == 10
    payload = s.build_payload()["masses"][1]
    assert payload["base_z"] == pytest.approx(7.0) and payload["floor_bottoms"][1] == pytest.approx(10.0)
    assert s.build_payload()["masses"][0]["has_child"] is True


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d["masses"][0].update(roof={"type": "gable", "height": 3}), "must have a flat roof"),
        (lambda d: d["masses"][1].update(x=12), "within the footprint"),
        (lambda d: d["masses"][1].update(on_top_of=1), "earlier mass"),
        (lambda d: d["masses"][1].update(on_top_of=None, x=60), "touch or overlap"),
        (lambda d: d["details"].pop(), "one entry per mass"),
        (lambda d: d["details"][1].update(has_door=True), "only allowed on ground masses"),
        (lambda d: d["details"][0].update(dormers=2), "dormers need"),
        (lambda d: d["details"][0].update(rooftop_units=2), "another mass stands on this roof"),
        (lambda d: d["details"][1].update(facade=dict(DET["facade"], windows_per_floor=12, window_width=1.5)), "does not fit"),
        (lambda d: d["masses"][1].update(roof={"type": "mansard", "height": 9}), "mansard"),
        (lambda d: d["palette"].update(wall="red") if "palette" in d else d.update(palette={"wall": "red"}), "#RRGGBB"),
    ],
)
def test_invalid_specs_give_readable_errors(mutate, fragment):
    data = tower_spec()
    mutate(data)
    assert fragment in errors_of(data)


@pytest.mark.parametrize("kind", LAYOUTS)
def test_sampler_produces_valid_specs_for_every_layout(kind):
    rng = random.Random(kind)
    for _ in range(40):
        s = sample_spec(rng, kind)
        stacked = any(m.on_top_of is not None for m in s.masses)
        assert stacked == (kind in ("podium_tower", "setback"))
        door = [i for i, d in enumerate(s.details) if d.has_door]
        assert len(door) == 1
        front = min(m.y - m.depth / 2 for m in s.masses if m.on_top_of is None)
        assert s.masses[door[0]].y - s.masses[door[0]].depth / 2 == pytest.approx(front, abs=0.01)


def test_sampler_covers_all_roof_types():
    rng = random.Random(0)
    roofs = {m.roof.type for _ in range(300) for m in sample_spec(rng).masses}
    # domes and spires (version 12) are left out on purpose, so the benchmark targets stay as they were
    assert roofs == set(RoofType) - {RoofType.dome, RoofType.spire}


def test_massing_only_and_param_report():
    s = sample_spec(random.Random(5), "U")
    blank = s.massing_only()
    assert all(d.facade.windows_per_floor == 0 and not d.has_door for d in blank.details)
    assert [m.model_dump() for m in blank.masses] == [m.model_dump() for m in s.masses]
    rep = param_report(s, s)
    assert rep["mass_count_correct"] and rep["roof_types_correct"] and rep["feature_accuracy"] == 1.0
    assert param_report(blank, s)["feature_accuracy"] == sum(not v for v in feature_set(s).values()) / 8


def test_metrics_identical_and_different(runner):
    a = runner.render(BuildingSpec(), views=["front"]).renders["front"]
    b = runner.render(BuildingSpec(), views=["front"]).renders["front"]
    c = runner.render(BuildingSpec.model_validate(tower_spec()), views=["front"]).renders["front"]
    same, diff = compare_images(a, b), compare_images(a, c)
    assert same["iou"] == 1.0 and same["score"] == pytest.approx(1.0)
    assert diff["iou"] < 0.5 and diff["score"] < same["score"]


def test_joint_roof_candidates_include_mansard_at_realistic_heights():
    from pba.agent.search import roof_type_candidates
    data = tower_spec()
    data["masses"][1]["roof"] = {"type": "hip", "height": 0.7}
    spec = BuildingSpec.model_validate(data).model_dump(mode="json")
    labels = [label for label, _ in roof_type_candidates(spec, 1)]
    mansards = [l for l in labels if "mansard" in l]
    assert len(mansards) >= 2 and any(float(l.rsplit(" ", 1)[-1]) >= 3.0 for l in mansards)
    assert any("gable end facing front" in l for l in labels) and any("flat" in l for l in labels)


def test_roof_ladder_covers_each_shape_at_several_heights():
    from pba.agent.search import roof_key, roof_type_candidates
    spec = BuildingSpec.model_validate(tower_spec()).model_dump(mode="json")
    shapes = {}
    for _, c in roof_type_candidates(spec, 1):
        shapes.setdefault(roof_key(c["masses"][1]["roof"]), set()).add(c["masses"][1]["roof"]["height"])
    assert set(shapes) == {"gable-x", "gable-y", "hip", "mansard"}   # the current (flat) roof is not repeated
    assert all(len(h) >= 6 for k, h in shapes.items() if k not in ("flat", "mansard"))


def test_roof_attachment_candidates_respect_the_rules():
    from pba.agent.search import roof_attachment_candidates, strip_attachments
    spec = BuildingSpec.model_validate(tower_spec()).model_dump(mode="json")
    # the podium carries the tower: chimneys only, no rooftop units
    assert all(c["details"][0]["rooftop_units"] == 0 for _, c in roof_attachment_candidates(spec, 0))
    flat = roof_attachment_candidates(spec, 1)
    assert {(c["details"][1]["rooftop_units"], c["details"][1]["chimneys"]) for _, c in flat} >= {(1, 0), (3, 2), (0, 1)}
    assert all(strip_attachments(c)["details"][1]["rooftop_units"] == 0 for _, c in flat)
    spec["masses"][1]["roof"] = {"type": "hip", "height": 3.0}
    spec = BuildingSpec.model_validate(spec).model_dump(mode="json")
    assert [c["details"][1]["chimneys"] for _, c in roof_attachment_candidates(spec, 1)] == [1, 2]


def test_mirrored_wing_only_for_a_lone_off_centre_wing():
    from pba.agent.search import mirrored_wing_candidates
    main = {"name": "main", "width": 30, "depth": 12, "num_floors": 3}
    wing = {"name": "right wing", "x": 11, "y": -6, "width": 8, "depth": 12, "num_floors": 3}
    data = lambda masses: BuildingSpec.model_validate(
        {"masses": masses, "details": [{"facade": {"windows_per_floor": 0}}] * len(masses)}).model_dump(mode="json")
    (label, cand), = mirrored_wing_candidates(data([main, wing]))
    assert cand["masses"][2]["x"] == -11 and cand["masses"][2]["name"] == "left wing" and "mirroring mass 1" in label
    assert mirrored_wing_candidates(data([main, wing, {**wing, "name": "left wing", "x": -11}])) == []
    assert mirrored_wing_candidates(data([main, {**wing, "name": "centre wing", "x": 0}])) == []   # T plan
