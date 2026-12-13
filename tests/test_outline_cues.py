"""Wall directions measured on the three-quarter view, and what the agents do with them (version 13):
measure.wall_directions, search.cue_masses / cue_shapes, the MCP tool, the planner's notes and the
outline search starting from a rectangle."""

import random

import numpy as np
import pytest
from PIL import Image

from pba.agent.nodes import _outline_nudge, layout_of, with_blank_details
from pba.agent.search import cue_masses, cue_shapes, shape_candidates
from pba.measure import describe_wall_directions, polygon_sides_for, wall_directions
from pba.shaped import SHAPED_LAYOUTS, sample_shaped
from pba.spec import LAYOUTS, BuildingSpec, sample_spec, validate_spec
from pba.typologies import TYPOLOGIES, sample_typology

from .mesh_runner import MeshRunner, render_payload
from .test_search_real_geometry import both_views, massing_state, run_node

READINGS = {"chamfered": {"cut"}, "rounded": {"curve"}, "circle": {"curve"}, "polygon": {"cut", "facets"}}


@pytest.fixture
def mesh_runner(tmp_path):
    return MeshRunner(tmp_path / "ws")


def three_quarter(spec: BuildingSpec, tmp_path, name="tq") -> str:
    path = tmp_path / f"{name}.png"
    Image.fromarray(render_payload(spec.build_payload(), "three_quarter", 512)).save(path)
    return str(path)


def as_rectangles(spec: BuildingSpec) -> dict:
    """The massing a planner gives when it misses every shape: the same boxes, plain rectangles."""
    s = with_blank_details(layout_of(spec.model_dump(mode="json")))
    for m in s["masses"]:
        m["shape"] = None
        if m["roof"]["type"] != "flat":
            m["roof"] = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6, "profile": None}
    parsed, errs = validate_spec(s)
    assert parsed is not None, errs
    return parsed.model_dump(mode="json")


@pytest.mark.parametrize("kind", [k for k in SHAPED_LAYOUTS if k != "courtyard"])
def test_shaped_bases_are_flagged_with_the_right_reading(kind, tmp_path):
    for seed in range(3):
        spec = sample_shaped(random.Random(seed), kind)
        cues = wall_directions(three_quarter(spec, tmp_path))
        kinds = {m.shape.kind for m in spec.masses if m.on_top_of is None and m.shape and m.shape.kind != "rect"}
        assert cues["stretches"], (kind, seed)
        assert {s["reading"] for s in cues["stretches"]} & set().union(*(READINGS[k] for k in kinds)), (kind, seed)


@pytest.mark.parametrize("kind", [*LAYOUTS, *TYPOLOGIES])
def test_rectangular_bases_are_not_flagged(kind, tmp_path):
    """Wings, setbacks, porches, stoops, steps and bay windows all leave the base square to the front."""
    for seed in range(3):
        rng = random.Random(seed)
        spec = sample_typology(rng, kind) if kind in TYPOLOGIES else sample_spec(rng, kind)
        cues = wall_directions(three_quarter(spec, tmp_path))
        assert cues["stretches"] == [], (kind, seed, cues["stretches"])


def test_courtyards_are_not_visible_to_the_base(tmp_path):
    spec = sample_shaped(random.Random(0), "courtyard")
    assert wall_directions(three_quarter(spec, tmp_path))["stretches"] == []


def test_a_chamfer_reads_as_one_wall_at_45_degrees(tmp_path):
    spec = sample_shaped(random.Random(2), "chamfered_block")
    assert spec.masses[0].shape.kind == "chamfered"
    s = wall_directions(three_quarter(spec, tmp_path))["stretches"]
    assert [x["reading"] for x in s] == ["cut"] and abs(s[0]["walls"][0]["angle"] - 45) <= 6
    assert 8 in s[0]["sides"]


def test_polygon_sides_from_angles():
    assert polygon_sides_for([45]) == [8]
    assert polygon_sides_for([60]) == [6, 12]
    assert polygon_sides_for([72]) == [5]
    assert polygon_sides_for([30, 60]) == [12]
    assert polygon_sides_for([50]) == [8]   # within FACET_TOL of 45


def test_front_view_and_empty_images(tmp_path):
    spec = sample_spec(random.Random(0), "single")
    assert wall_directions(three_quarter(spec, tmp_path), view="front")["measured"] == 0
    blank = tmp_path / "blank.png"
    Image.fromarray(np.zeros((64, 64, 4), np.uint8)).save(blank)
    cues = wall_directions(blank)
    assert cues["stretches"] == [] and cues["measured"] == 0
    assert "not measured" in describe_wall_directions(cues)


def test_the_measurement_is_deterministic(tmp_path):
    spec = sample_shaped(random.Random(1), "corner_tower")
    p = three_quarter(spec, tmp_path)
    assert wall_directions(p) == wall_directions(p)


def test_descriptions_name_the_readings(tmp_path):
    for kind, word in (("chamfered_block", "corner"), ("rotunda", "curve"), ("chapel", "polygon")):
        spec = sample_shaped(random.Random(0), kind)
        text = describe_wall_directions(wall_directions(three_quarter(spec, tmp_path)))
        assert "not square" not in text and word in text, (kind, text)
    rect = describe_wall_directions(wall_directions(three_quarter(sample_spec(random.Random(0), "L"), tmp_path)))
    assert "every wall is square" in rect


@pytest.mark.parametrize("kind,seed", [("corner_tower", 0), ("chapel", 0), ("rotunda", 0), ("chamfered_block", 2)])
def test_cues_go_to_the_mass_that_is_shaped(kind, seed, tmp_path):
    truth = sample_shaped(random.Random(seed), kind)
    shaped = {i for i, m in enumerate(truth.masses) if m.on_top_of is None and m.shape and m.shape.kind != "rect"}
    cues = wall_directions(three_quarter(truth, tmp_path))
    hits = cue_masses(as_rectangles(truth), cues["stretches"])
    assert hits and set(hits) <= shaped, (hits, shaped)


def test_cue_shapes_only_for_rectangles_and_never_gable():
    truth = sample_shaped(random.Random(0), "chapel")
    spec = as_rectangles(truth)
    i = next(i for i, m in enumerate(truth.masses) if m.shape and m.shape.kind == "polygon")
    spec["masses"][i]["roof"] = {"type": "gable", "height": 2.0, "ridge_axis": "y", "parapet_height": 0.0, "profile": None}
    spec = validate_spec(spec)[0].model_dump(mode="json")
    stretch = {"x": [0.2, 0.4], "reading": "cut", "walls": [{"angle": 60, "share": 1.0}], "turn": [30, 70], "sides": [6, 12]}
    labels = [label for label, c in cue_shapes(spec, i, [stretch])]
    cands = [c for label, c in cue_shapes(spec, i, [stretch])]
    assert any("polygon, 6 sides" in lb for lb in labels) and any("chamfered" in lb for lb in labels)
    assert all(c["masses"][i]["roof"]["type"] == "hip" for c in cands)
    assert cue_shapes(spec, i, []) == []
    shaped = cands[0]
    assert cue_shapes(shaped, i, [stretch]) == []                    # already shaped: shape_candidates refines it
    curve = {**stretch, "reading": "curve", "sides": []}
    assert {lb.split("-> ")[1].split(" (")[0] for lb, _ in cue_shapes(spec, i, [curve])} <= {
        "rounded front corners", "rounded all corners", "circle"}
    assert shape_candidates(spec, i) == []                           # rectangles still get nothing without cues


def test_critic_nudge_names_the_rectangle(tmp_path):
    truth = sample_shaped(random.Random(0), "corner_tower")
    cues = wall_directions(three_quarter(truth, tmp_path))
    spec = as_rectangles(truth)
    note = _outline_nudge({"target_outline": {"summary": "", "stretches": cues["stretches"]}}, spec)
    assert note and "rectangle" in note
    assert _outline_nudge({"target_outline": {"summary": "", "stretches": []}}, spec) is None
    assert _outline_nudge({}, spec) is None


def test_mcp_tool(mesh_runner, tmp_path):
    from pba.agent.tools import McpTools
    from pba.mcp_server import create_server
    import asyncio
    spec = sample_shaped(random.Random(0), "chamfered_block")
    path = mesh_runner.render(spec, views=["three_quarter"]).renders["three_quarter"]

    async def main():
        async with McpTools.in_process(create_server(mesh_runner)) as tools:
            return await tools.call("wall_directions", {"image_path": path})
    out = asyncio.run(main())
    assert out["ok"] and out["stretches"] and "three-quarter" in out["summary"]


@pytest.mark.parametrize("kind,seed", [("chamfered_block", 2), ("chapel", 0)])
def test_outline_search_recovers_a_shape_the_planner_drew_as_a_rectangle(mesh_runner, kind, seed):
    """The version 12 LLM run drew a chamfered block and a chapel's hexagonal tower as rectangles. From
    such a massing, the outline search now gives the measured mass its shape."""
    truth = sample_shaped(random.Random(seed), kind)
    targets = both_views(mesh_runner, truth)
    start = as_rectangles(truth)
    state = massing_state(mesh_runner, start, targets)
    up = run_node(mesh_runner, "roof_search", state)
    found = {(m.get("shape") or {}).get("kind", "rect") for m in up["spec"]["masses"]}
    want = {m.shape.kind for m in truth.masses if m.shape and m.shape.kind != "rect"}
    assert found & want, (found, want, up["notes"])
    off = run_node(mesh_runner, "roof_search", state, cue_shape_search=False)
    assert {(m.get("shape") or {}).get("kind", "rect") for m in off.get("spec", start)["masses"]} == {"rect"}


def test_rectangles_are_searched_as_before(mesh_runner):
    """A rectangular building: no cues, so the roof search renders exactly what it did without them."""
    truth = sample_spec(random.Random(3), "L")
    targets = both_views(mesh_runner, truth)
    start = as_rectangles(truth)
    state = massing_state(mesh_runner, start, targets)
    on = run_node(mesh_runner, "roof_search", state)
    off = run_node(mesh_runner, "roof_search", state, cue_shape_search=False, wall_cues=False)
    assert on["search_renders"] == off["search_renders"]
    assert on.get("spec") == off.get("spec")
