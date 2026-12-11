"""The render-and-test searches on the real building mesh (MeshRunner), on benchmark buildings
(eval.make_targets --seed 0) where they used to fail. Front view only, to keep the tests fast."""

import asyncio
import json
import random
from pathlib import Path

import pytest

from pba.agent.nodes import AgentSettings, layout_of, make_nodes, with_blank_details
from pba.agent.tools import McpTools
from pba.mcp_server import create_server
from pba.measure import window_layout
from pba.metrics import compare_images
from pba.spec import LAYOUTS, BuildingSpec, sample_spec

from .mesh_runner import MeshRunner

DATA = Path(__file__).parent / "data"


def benchmark_spec(k: int) -> BuildingSpec:
    """Target tNNN of `python -m eval.make_targets --seed 0` (same draws, same order)."""
    rng = random.Random(0)
    for i in range(k + 1):
        spec = sample_spec(rng, LAYOUTS[i % len(LAYOUTS)])
    return spec


@pytest.fixture
def mesh_runner(tmp_path):
    return MeshRunner(tmp_path / "ws")


def run_node(runner, name, state, **settings):
    async def main():
        async with McpTools.in_process(create_server(runner)) as tools:
            return await make_nodes(None, tools, AgentSettings(**settings), None)[name](state)
    return asyncio.run(main())


def target_of(runner, spec):
    return {"front": runner.render(spec, views=["front"]).renders["front"]}


@pytest.mark.parametrize("tid", ["t000", "t001", "t004", "t006", "t012"])
def test_mesh_runner_matches_blender_fixtures(mesh_runner, tid):
    spec = BuildingSpec.model_validate(json.loads((DATA / f"{tid}_spec.json").read_text()))
    ours = mesh_runner.render(spec, views=["front"]).renders["front"]
    assert compare_images(ours, DATA / f"{tid}_front.png")["iou"] > 0.999
    assert window_layout(ours)["signature"] == window_layout(DATA / f"{tid}_front.png")["signature"]


def massing_state(runner, spec: dict, targets: dict) -> dict:
    r = runner.render(BuildingSpec.model_validate(spec), views=list(targets), massing_only=True)
    iou = sum(compare_images(r.renders[v], t)["iou"] for v, t in targets.items()) / len(targets)
    return {"target_images": targets, "best_massing": {"spec": spec, "score": iou, "renders": r.renders, "iteration": 0}}


def test_roof_search_sees_wing_roofs_and_rooftop_units(mesh_runner):
    """t013: hip-roofed main body, flat-roofed wing in front with 2 rooftop units. Scored by silhouette
    alone, the wing got a mansard (it covers the units, and the wing's roof is inside the main
    body's outline). Starting from flat roofs everywhere, the search must find hip + flat."""
    truth = benchmark_spec(13)
    assert [m.roof.type.value for m in truth.masses] == ["hip", "flat"] and truth.details[1].rooftop_units == 2
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    for m in start["masses"]:
        m["roof"] = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6}
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, target_of(mesh_runner, truth)))
    assert [m["roof"]["type"] for m in up["spec"]["masses"]] == ["hip", "flat"]
    assert all(d["rooftop_units"] == 0 and d["chimneys"] == 0 for d in up["spec"]["details"])  # massing stays bare


def test_window_search_counts_a_facade_partly_hidden_by_a_wing(mesh_runner):
    """t001: the wing hides part of the main facade, so 11 windows per floor show as 7. Counting rows
    alone could not tell 11 from 13; window positions can."""
    truth = benchmark_spec(1)
    start = truth.model_dump(mode="json")
    start["details"][0]["facade"]["windows_per_floor"] = 9
    start["details"][1]["facade"]["windows_per_floor"] = 1
    up = run_node(mesh_runner, "feature_search", {"spec": start, "target_images": target_of(mesh_runner, truth)})
    assert [d["facade"]["windows_per_floor"] for d in up["spec"]["details"]] == [11, 2]


def test_wing_search_restores_the_second_wing_of_a_u_plan(mesh_runner):
    truth = benchmark_spec(3)
    assert [m.name for m in truth.masses] == ["main", "right wing", "left wing"]
    targets = {v: mesh_runner.render(truth, views=[v]).renders[v] for v in ("front", "three_quarter")}
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    start["masses"], start["details"] = start["masses"][:2], start["details"][:2]
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), roof_sweeps=0)
    added = up["spec"]["masses"][2]
    assert added["name"] == "left wing" and added["x"] == pytest.approx(truth.masses[2].x)
    assert any(n.startswith("wing search: add left wing") for n in up["notes"])


def test_wing_search_leaves_an_l_plan_alone(mesh_runner):
    truth = benchmark_spec(1)
    targets = {v: mesh_runner.render(truth, views=[v]).renders[v] for v in ("front", "three_quarter")}
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), roof_sweeps=0)
    assert "spec" not in up or len(up["spec"]["masses"]) == 2


def flat_roofed_massing(truth: BuildingSpec) -> dict:
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    for m in start["masses"]:
        m["roof"] = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6}
    return start


def both_views(runner, spec):
    return {v: runner.render(spec, views=[v]).renders[v] for v in ("front", "three_quarter")}


@pytest.mark.parametrize("k", [8, 19])
def test_roof_region_score_finds_roofs_the_whole_image_score_misses(mesh_runner, k):
    """t008 (mansard + mansard wing) and t019 (gable + flat wing), true massing, every roof flat at the
    start. Scored on the whole image the wing got a hip; scored where each roof can appear, both are right."""
    truth = benchmark_spec(k)
    targets = both_views(mesh_runner, truth)
    start = flat_roofed_massing(truth)
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets))
    assert [m["roof"]["type"] for m in up["spec"]["masses"]] == [m.roof.type.value for m in truth.masses]


@pytest.mark.parametrize("k", [1, 2])
def test_roof_region_score_tolerates_a_too_shallow_wing(mesh_runner, k):
    """The planner often draws a wing too shallow. With the wing at 60% of its true depth (back edge
    kept), the whole-image score picked roofs that fill the missing depth (t001: gable main body;
    t002: hip wing instead of mansard). The region score keeps the true roof types."""
    truth = benchmark_spec(k)
    targets = both_views(mesh_runner, truth)
    start = flat_roofed_massing(truth)
    w = start["masses"][1]
    back = w["y"] + w["depth"] / 2
    w["depth"] = round(w["depth"] * 0.6, 2)
    w["y"] = round(back - w["depth"] / 2, 2)
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets))
    assert [m["roof"]["type"] for m in up["spec"]["masses"]] == [m.roof.type.value for m in truth.masses]


def test_u_plan_candidates_cover_the_footprint_and_need_side_by_side_ground_masses():
    from pba.agent.search import u_plan_candidates
    truth = benchmark_spec(3).model_dump(mode="json")
    two = with_blank_details(layout_of(truth))
    two["masses"], two["details"] = two["masses"][:2], two["details"][:2]
    cands = u_plan_candidates(two)
    assert cands and cands == u_plan_candidates(two)            # deterministic
    ms = two["masses"]
    x0, x1 = min(m["x"] - m["width"] / 2 for m in ms), max(m["x"] + m["width"] / 2 for m in ms)
    for _, c in cands:
        main, left, right = c["masses"]
        assert len(c["details"]) == 3 and main["width"] == pytest.approx(x1 - x0, abs=0.02)
        assert left["x"] == pytest.approx(-right["x"] + 2 * main["x"], abs=0.02)   # symmetric
        assert left["width"] == right["width"] and left["y"] < main["y"]
    single = with_blank_details(layout_of(benchmark_spec(0).model_dump(mode="json")))
    stacked = with_blank_details(layout_of(benchmark_spec(4).model_dump(mode="json")))   # podium + tower
    assert u_plan_candidates(single) == [] and u_plan_candidates(stacked) == []


def test_u_plan_drawn_as_two_blocks_side_by_side_is_rebuilt(mesh_runner):
    """t003 is a U plan. The planner drew it (both quick-benchmark runs) as a main block shifted to one
    side plus one wing; mirroring that wing across the off-centre main block put it outside the building."""
    truth = benchmark_spec(3)
    targets = both_views(mesh_runner, truth)
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    main, wing = start["masses"][0], start["masses"][2]          # keep the left wing, drop the right
    main.update({"x": 3.0, "width": 10.0})                        # main block covers only the right part
    start["masses"], start["details"] = [main, wing], start["details"][:2]
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), roof_sweeps=0)
    assert len(up["spec"]["masses"]) == 3
    assert any(n.startswith("wing search: rebuild as a U plan") for n in up["notes"])


@pytest.mark.parametrize("k", [2, 7])
def test_l_and_t_plans_are_not_rebuilt_as_u_plans(mesh_runner, k):
    truth = benchmark_spec(k)
    targets = both_views(mesh_runner, truth)
    start = with_blank_details(layout_of(truth.model_dump(mode="json")))
    up = run_node(mesh_runner, "roof_search", massing_state(mesh_runner, start, targets), roof_sweeps=0)
    assert "spec" not in up or len(up["spec"]["masses"]) == len(truth.masses)


def test_footprint_candidates_move_one_edge_and_stay_valid():
    from pba.agent.search import footprint_candidates
    spec = with_blank_details(layout_of(benchmark_spec(1).model_dump(mode="json")))
    cands = footprint_candidates(spec, 0.08)
    assert cands and cands == footprint_candidates(spec, 0.08)        # deterministic
    labels = [label for label, _ in cands]
    assert any("whole plan width" in l for l in labels) and any("floor height" in l for l in labels)
    wing = spec["masses"][1]
    for label, c in cands:
        BuildingSpec.model_validate(c)
        if label.startswith("mass 1") and "front edge" in label:    # the back edge stays where it was
            m = c["masses"][1]
            assert m["y"] + m["depth"] / 2 == pytest.approx(wing["y"] + wing["depth"] / 2, abs=0.02)


def test_footprint_search_deepens_a_too_shallow_wing(mesh_runner):
    truth = benchmark_spec(2)                     # T plan: wing 14.7 m deep
    targets = both_views(mesh_runner, truth)
    start = flat_roofed_massing(truth)
    w = start["masses"][1]
    back = w["y"] + w["depth"] / 2
    w["depth"] = round(w["depth"] * 0.6, 2)
    w["y"] = round(back - w["depth"] / 2, 2)
    state = massing_state(mesh_runner, start, targets)
    up = run_node(mesh_runner, "roof_search", state, roof_sweeps=0, footprint_search=True)
    assert up["spec"]["masses"][1]["depth"] > w["depth"] * 1.2
    assert up["best_massing"]["score"] > state["best_massing"]["score"]
    assert any(n.startswith("footprint search: mass 1") for n in up["notes"])
