"""Wing roofs on L, T and U plans: wings recognised with their host and mirror twin, a wing's hidden
back edge searched with its roof, the palette measured from the target, and the roof search on the
benchmark L plan t001 drawn the way the planner draws it (wing only in front of the main body,
colours slightly off)."""

import asyncio
import copy

import numpy as np
import pytest

from pba.agent.nodes import layout_of, with_blank_details
from pba.agent.search import (roof_height_candidates, roof_type_candidates, wing_depth_candidates, wing_host,
                              wing_twins)
from pba.agent.tools import McpTools
from pba.mcp_server import create_server
from pba.spec import BuildingSpec

from .test_search_real_geometry import benchmark_spec, both_views, massing_state, run_node
from .mesh_runner import MeshRunner


def massing(k: int) -> dict:
    return with_blank_details(layout_of(benchmark_spec(k).model_dump(mode="json")))


def call(runner, tool, args):
    async def main():
        async with McpTools.in_process(create_server(runner)) as tools:
            return await tools.call(tool, args)
    return asyncio.run(main())


@pytest.fixture
def mesh_runner(tmp_path):
    return MeshRunner(tmp_path / "ws")


def test_wings_are_found_with_their_host_and_twin():
    single, l_plan, t_plan, u_plan, podium = (massing(k) for k in (0, 1, 2, 3, 4))
    assert wing_host(single, 0) is None and wing_host(podium, 1) is None        # a tower is not a wing
    assert wing_host(l_plan, 0) is None and wing_host(l_plan, 1) == 0 and wing_twins(l_plan, 1) == ()
    assert wing_host(t_plan, 1) == 0 and wing_twins(t_plan, 1) == ()            # centred: no twin
    assert [wing_host(u_plan, i) for i in (1, 2)] == [0, 0]
    assert wing_twins(u_plan, 1) == (2,) and wing_twins(u_plan, 2) == ()
    lop = copy.deepcopy(u_plan)
    lop["masses"][2]["width"] += 2.0                                            # 32% wider: not a twin
    assert wing_twins(lop, 1) == ()
    near = copy.deepcopy(u_plan)
    near["masses"][2].update(width=round(near["masses"][2]["width"] * 0.9, 2), x=near["masses"][2]["x"] + 0.3)
    assert wing_twins(near, 1) == (2,)                                           # drawn 10% off: still twins


def test_twins_get_the_same_roof():
    u = massing(3)
    for _, c in roof_type_candidates(u, 1, (2,)) + roof_height_candidates(roof_type_candidates(u, 1, (2,))[3][1], 1, (2,)):
        assert c["masses"][1]["roof"] == c["masses"][2]["roof"]
        assert c["masses"][0]["roof"] == u["masses"][0]["roof"]
    assert roof_type_candidates(u, 1) == roof_type_candidates(u, 1, ())      # no twins: as before


def test_wing_depth_candidates_keep_the_front_edge_and_stay_in_the_host():
    u = massing(3)
    cands = wing_depth_candidates(u, 1, (2,))
    assert cands and cands == wing_depth_candidates(u, 1, (2,))               # deterministic
    main = u["masses"][0]
    for k in (1, 2):
        front = u["masses"][k]["y"] - u["masses"][k]["depth"] / 2
        for _, c in cands:
            BuildingSpec.model_validate(c)
            m = c["masses"][k]
            assert m["y"] - m["depth"] / 2 == pytest.approx(front, abs=0.02)
            back = m["y"] + m["depth"] / 2
            assert main["y"] - main["depth"] / 2 <= back <= main["y"] + main["depth"] / 2 + 0.06
    assert all(c["masses"][1]["depth"] == c["masses"][2]["depth"] for _, c in cands)
    assert {round(c["masses"][1]["depth"], 1) for _, c in cands} != {round(u["masses"][1]["depth"], 1)}
    assert wing_depth_candidates(massing(0), 0) == []


def test_roof_region_of_several_masses_is_their_union(mesh_runner):
    truth = benchmark_spec(1)
    targets = both_views(mesh_runner, truth)
    spec = massing(1)
    one = call(mesh_runner, "score_variants", {"specs": [spec], "target_images": targets, "roof_region_mass": 1})
    same = call(mesh_runner, "score_variants", {"specs": [spec], "target_images": targets, "roof_region_mass": [1]})
    both = call(mesh_runner, "score_variants", {"specs": [spec], "target_images": targets, "roof_region_mass": [1, 0]})
    bad = call(mesh_runner, "score_variants", {"specs": [spec], "target_images": targets, "roof_region_mass": [1, 7]})
    assert one["results"][0]["roof_iou"] == same["results"][0]["roof_iou"]
    assert both["results"][0]["roof_iou"] != one["results"][0]["roof_iou"]
    assert not bad["results"][0]["ok"]


def _rgb(h):
    return np.array([int(h[k:k + 2], 16) for k in (1, 3, 5)], float)


def test_fit_palette_measures_wall_and_roof_colours(mesh_runner):
    truth = benchmark_spec(1)                                   # L plan, hip main body, mansard wing
    targets = both_views(mesh_runner, truth)
    spec = massing(1)
    spec["palette"] = {**spec["palette"], "wall": "#c9caaf", "roof": "#776553"}   # true #d9cbb0, #6b4f3a
    out = call(mesh_runner, "fit_palette", {"spec": spec, "target_images": targets})
    assert out["ok"] and out["changed"] and out["detail_error_after"] < out["detail_error_before"]
    for k in ("wall", "roof"):
        before = np.abs(_rgb(spec["palette"][k]) - _rgb(truth.palette.model_dump()[k])).max()
        after = np.abs(_rgb(out["palette"][k]) - _rgb(truth.palette.model_dump()[k])).max()
        assert after < before and after <= 8, (k, out)
    flat = copy.deepcopy(spec)
    for m in flat["masses"]:
        m["roof"] = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6}
    out = call(mesh_runner, "fit_palette", {"spec": flat, "target_images": targets})
    assert out["pixels"]["roof"] == 0 and out["palette"]["roof"] == flat["palette"]["roof"]   # nothing to measure
    assert call(mesh_runner, "fit_palette", {"spec": spec, "target_images": targets, "materials": ["window"]})["ok"] is False


def test_planner_style_l_plan_gets_its_mansard_wing(mesh_runner):
    """t001: hip main body, mansard wing 14.1 m deep. Drawn as the planner draws it (the wing only in
    front of the main body, 7.2 m; sizes a few per cent off; wall and roof colours 10-20 levels off), the roof search used to
    put a gable on the wing. Measuring the colours fixes it."""
    truth = benchmark_spec(1)
    targets = both_views(mesh_runner, truth)
    start = massing(1)
    main, wing = start["masses"]
    main.update(width=20.47, depth=14.13)                      # sizes a few % off, as in the benchmark runs
    wing.update(x=6.2, y=-10.6, width=7.13, depth=7.17)       # the wing only in front of the main body
    start["palette"] = {**start["palette"], "wall": "#c9caaf", "roof": "#776553"}
    for m in start["masses"]:
        m["roof"] = {"type": "flat", "height": 0.0, "ridge_axis": "x", "parapet_height": 0.6}
    state = massing_state(mesh_runner, BuildingSpec.model_validate(start).model_dump(mode="json"), targets)
    old = run_node(mesh_runner, "roof_search", state, palette_fit=False, wing_pairs=False)
    assert old["spec"]["masses"][1]["roof"]["type"] != "mansard"          # the failure this fixes
    up = run_node(mesh_runner, "roof_search", state)
    assert [m["roof"]["type"] for m in up["spec"]["masses"]] == ["hip", "mansard"]
    assert any(n.startswith("palette fit:") for n in up["notes"])
